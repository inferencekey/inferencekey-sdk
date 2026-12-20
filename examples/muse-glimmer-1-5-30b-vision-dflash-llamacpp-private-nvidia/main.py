"""Serve Meta's Muse Glimmer 1.5 (30B dense, Apache-2.0) from the authors'
4-bit GGUF with the llama.cpp backend on one private NVIDIA GPU, with the
DFlash-2 drafter, and use it the way a small software team would: turn a UI
screenshot into HTML, fix a failing test suite as a tool-calling agent, watch a
bug-report screen recording, and (optionally) read a whole code base in one
request.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: a quantization-aware-trained INT4 checkpoint (the authors'
GGUF stores the exact trained 4-bit codes in Q4_K) served with its vision and
video projector and a 2.8B DFlash-2 drafter (`--spec-type draft-dflash`), all
on one card.

Muse Glimmer 1.5: 29.6B parameters including a 1.8B ViT-G/14 perception
encoder, 52 layers ([local x3, global] with a 2,048-token sliding window),
1M+ context, text, image and video in, text out. See README.md for what we
measured.

Run:  cp .env.example .env   # fill in real values, then
      python main.py
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

from inferencekey import (
    Backend,
    DataClient,
    ExecutionPolicy,
    InferenceKeyError,
    ManagementClient,
    WorkloadSpec,
)

REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
QUANT = os.environ.get("GLIMMER_QUANT", "Q4_K")
CONTEXT = int(os.environ.get("GLIMMER_CONTEXT", "131072"))
DRAFT_MAX = os.environ.get("GLIMMER_DRAFT_MAX", "15")  # 0 turns DFlash-2 off
EFFORT = os.environ.get("GLIMMER_EFFORT", "high")  # low | medium | high | xhigh
# llama.cpp release with Muse Glimmer 1.5 vision and video (ggml-org/llama.cpp#35153,
# merged 2026-12-18), installed from its prebuilt CUDA 13.5 asset instead of
# compiling on the worker. The asset needs the CUDA 13.5 runtime libraries: with
# an older runtime on the worker llama.cpp finds no GPU and runs on the CPU
# without failing. See README, "Things to know", for the one-line fix.
# Set GLIMMER_LLAMACPP_ASSET= (empty) to build from source instead (needs nvcc on PATH).
LLAMACPP_TAG = os.environ.get("GLIMMER_LLAMACPP_TAG", "b13527")
LLAMACPP_ASSET = os.environ.get("GLIMMER_LLAMACPP_ASSET", "ubuntu-cuda-13.5-x64")

# llama-server launch command, run verbatim by the `llamacpp` backend (the
# worker injects the port; do not hard-code --port).
#   -hf REPO:QUANT                 -> the 15.7 GB model, the 1.7 GB vision/video
#                                     projector and (with draft-dflash) the
#                                     1.9 GB DFlash-2 drafter, all from one repo.
#   -ngl 999 -ngld 999 -fa on      -> model and drafter fully on the GPU, flash attention.
#   --image-max-tokens 4096        -> the authors' value (max visual tokens per image).
#   --spec-type draft-dflash       -> the authors' getting-started flags for the
#   --spec-draft-n-max 15             DFlash-2 drafter.
#   --jinja                        -> the model's chat template (reasoning effort, tools).
#   sampling                       -> the authors' recommended settings.
PINS = f"INFERENCEKEY_LLAMACPP_TAG={LLAMACPP_TAG} "
if LLAMACPP_ASSET:
    PINS += f"INFERENCEKEY_LLAMACPP_ASSET={LLAMACPP_ASSET} "
COMMAND = (
    PINS
    + f"llama-server -hf {REPO}:{QUANT} --alias muse-glimmer-1.5 -ngl 999 -fa on -c {CONTEXT} "
    "--image-max-tokens 4096 --jinja --temp 1.0 --top-p 0.95 --top-k 64"
)
if DRAFT_MAX != "0":
    COMMAND += f" --spec-type draft-dflash --spec-draft-n-max {DRAFT_MAX} -ngld 999"
if os.environ.get("GLIMMER_EXTRA_ARGS"):
    COMMAND += " " + os.environ["GLIMMER_EXTRA_ARGS"]

SLUG = "muse-glimmer-1-5"
HERE = Path(__file__).resolve().parent

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

SCREENSHOT_PROMPT = (
    "Write a single self-contained HTML file (inline CSS, no JavaScript, no external assets) that "
    "reproduces this dashboard screenshot as closely as you can at 1280x720: layout, colours, text, "
    "the three summary cards, the button and the table with its status pills. Reply with the HTML only, "
    "in one ```html code block."
)
VIDEO_PROMPT = (
    "This is a screen recording attached to a bug report from QA on our billing dashboard. "
    "Describe step by step what the user does, what goes wrong on screen, and which part of the "
    "front-end state you would check first. Be concise."
)
AGENT_TASK = (
    "You are working in a small Python repository. The test suite fails. Find out why with the tools, "
    "fix the code (not the tests), and run the tests again until they pass. Keep changes minimal. "
    "When the tests pass, answer with one short paragraph saying what you changed."
)
TOOLS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List every file in the repository.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file of the repository.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Overwrite a text file of the repository with new content.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the test suite with pytest and return its output.",
        "parameters": {"type": "object", "properties": {}}}},
]


def media_message(path: Path, text: str) -> list:
    data = base64.b64encode(path.read_bytes()).decode()
    if path.suffix.lower() in (".mp4", ".webm", ".mov"):
        part = {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{data}"}}
    else:
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
    return [{"role": "user", "content": [part, {"type": "text", "text": text}]}]


def chat(url: str, api_key: str, body: dict) -> dict:
    """Streaming call to the OpenAI-compatible endpoint, reassembled into one
    message, with the time to the first token and the decode speed."""
    msg = {"content": "", "reasoning_content": "", "tool_calls": {}}
    usage, timings, t0, first = {}, {}, time.monotonic(), None
    payload = {"model": "default", "stream": True, "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"reasoning_effort": EFFORT}, **SAMPLING, **body}
    with requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, stream=True, timeout=3600,
                       json=payload) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            line = raw.decode("utf-8")
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if (text or delta.get("tool_calls")) and first is None:
                    first = time.monotonic() - t0
                msg["content"] += delta.get("content") or ""
                msg["reasoning_content"] += delta.get("reasoning_content") or ""
                for tc in delta.get("tool_calls") or []:
                    slot = msg["tool_calls"].setdefault(tc.get("index", 0), {
                        "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
    msg["tool_calls"] = [msg["tool_calls"][i] for i in sorted(msg["tool_calls"])]
    msg["seconds"] = round(time.monotonic() - t0, 2)
    msg["first_token_s"] = round(first, 2) if first is not None else None
    msg["usage"] = usage
    msg["timings"] = timings
    done = (usage or {}).get("completion_tokens") or 0
    if first is not None and done > 1 and msg["seconds"] > first:
        msg["tokens_per_s"] = round((done - 1) / (msg["seconds"] - first), 1)
    return msg


def run_agent(url: str, key: str, workdir: Path, max_turns: int = 16) -> dict:
    """A minimal coding-agent loop: the model calls tools, we run them here, on
    our side, inside a scratch copy of ./repo."""
    def tool(name: str, args: dict) -> str:
        if name == "list_files":
            return "\n".join(str(p.relative_to(workdir)) for p in sorted(workdir.rglob("*.py")))
        if name == "run_tests":
            p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=workdir,
                               capture_output=True, text=True, timeout=120)
            return (p.stdout + p.stderr)[-4000:]
        target = (workdir / args.get("path", "")).resolve()
        if workdir.resolve() not in target.parents:
            return "error: path outside the repository"
        if name == "read_file":
            return target.read_text() if target.is_file() else "error: no such file"
        if name == "write_file":
            target.write_text(args.get("content", ""))
            return f"wrote {len(args.get('content', ''))} characters to {args.get('path')}"
        return f"error: unknown tool {name}"

    messages = [{"role": "user", "content": AGENT_TASK}]
    steps, t0 = [], time.monotonic()
    for _ in range(max_turns):
        r = chat(url, key, {"messages": messages, "tools": TOOLS, "max_tokens": 16384})
        steps.append({k: r.get(k) for k in ("seconds", "first_token_s", "tokens_per_s", "usage")}
                     | {"tool_calls": [c["function"]["name"] for c in r["tool_calls"]]})
        if not r["tool_calls"]:
            messages.append({"role": "assistant", "content": r["content"]})
            break
        messages.append({"role": "assistant", "content": r["content"], "tool_calls": r["tool_calls"]})
        for c in r["tool_calls"]:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            out = tool(c["function"]["name"], args)
            print(f"  tool {c['function']['name']}({', '.join(f'{k}={str(v)[:40]!r}' for k, v in args.items())})"
                  f" -> {out.strip().splitlines()[-1][:90] if out.strip() else ''}")
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": out})
    final = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=workdir,
                           capture_output=True, text=True, timeout=120)
    return {"seconds": round(time.monotonic() - t0, 1), "turns": len(steps), "steps": steps,
            "answer": messages[-1].get("content", ""), "tests_after": final.stdout.strip().splitlines()[-1],
            "passed": final.returncode == 0,
            "diff": subprocess.run(["diff", "-ru", str(HERE / "repo"), str(workdir)], capture_output=True,
                                   text=True).stdout}


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name=f"Muse Glimmer 1.5 30B ({QUANT}, DFlash-2, llama.cpp)",
        slug=SLUG,
        model=REPO,
        backend=Backend.LLAMACPP,
        command=COMMAND,
        task_type="text2text",
        # Pin to your NVIDIA worker (24 GB or more, see README). Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND, "reasoning_effort": EFFORT}
    only = set(filter(None, os.environ.get("GLIMMER_STEPS", "card,screenshot,agent,video,document").split(",")))

    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")

        # 2) Wait until llama-server serves (llama.cpp install, ~19 GB download, load).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]

        # 3a) The model card's widget question, through the SDK (ik_live_).
        if "card" in only:
            ep = DataClient.from_env().endpoint(ref.workload_slug)
            t1 = time.monotonic()
            out = ep.generate_text(
                messages=[{"role": "user", "content": "What is 84 * 3 / 2? Answer with one short sentence."}],
                max_tokens=4096, temperature=SAMPLING["temperature"],
            )
            print(f"\ncard question ({time.monotonic() - t1:.1f} s): {out.text.strip()}")
            results["card_question"] = out.text

        # 3b) Screenshot to HTML.
        if "screenshot" in only:
            shot = Path(os.environ.get("GLIMMER_SCREENSHOT", HERE / "screenshot.png"))
            r = chat(url, key, {"messages": media_message(shot, SCREENSHOT_PROMPT), "max_tokens": 16384})
            html = r["content"].split("```html", 1)[-1].split("```", 1)[0].strip()
            (outputs / "screenshot.html").write_text(html + "\n")
            print(f"\nscreenshot -> HTML ({r['usage'].get('prompt_tokens')} prompt tokens, {r['seconds']} s, "
                  f"{r.get('tokens_per_s')} tok/s, {len(html)} characters) saved to outputs/screenshot.html")
            results["screenshot"] = {k: v for k, v in r.items() if k != "reasoning_content"} | {
                "reasoning_chars": len(r["reasoning_content"])}

        # 3c) Fix a failing test suite as a tool-calling agent (tools run here).
        if "agent" in only:
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp) / "repo"
                shutil.copytree(HERE / "repo", work)
                print("\nagent: fixing ./repo (tests fail at the start)")
                a = run_agent(url, key, work)
            print(f"agent: {a['turns']} turns, {a['seconds']} s, tests after: {a['tests_after']}\n{a['answer'].strip()}")
            results["agent"] = a

        # 3d) Watch a bug-report screen recording (video input).
        if "video" in only:
            clip = Path(os.environ.get("GLIMMER_VIDEO", HERE / "bug-report.mp4"))
            r = chat(url, key, {"messages": media_message(clip, VIDEO_PROMPT), "max_tokens": 8192})
            print(f"\nvideo ({r['usage'].get('prompt_tokens')} prompt tokens, {r['seconds']} s):\n{r['content'].strip()}")
            results["video"] = {k: v for k, v in r.items() if k != "reasoning_content"}

        # 3e) Optional: a long document or code dump in one request (raise GLIMMER_CONTEXT to fit it).
        doc_path = os.environ.get("GLIMMER_DOCUMENT")
        if doc_path and "document" in only:
            doc = Path(doc_path).read_text()
            r = chat(url, key, {"messages": [{"role": "user", "content": doc}], "max_tokens": 8192})
            print(f"\ndocument ({r['usage'].get('prompt_tokens')} prompt tokens, first token after "
                  f"{r['first_token_s']} s, {r.get('tokens_per_s')} tok/s):\n{r['content'].strip()}")
            results["document"] = {k: v for k, v in r.items() if k != "reasoning_content"}

        (outputs / "answers.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nsaved {outputs / 'answers.json'}")
    except (InferenceKeyError, requests.RequestException) as e:
        # Don't print tokens; surface a clean message.
        print(f"error: {e}", file=sys.stderr)
        (outputs / "answers.json").write_text(json.dumps(results, indent=2) + "\n")
        return 1
    finally:
        # 4) Tear down so the reserved GPU stops billing, unless you want to
        #    keep calling it (IK_KEEP_ALIVE=1).
        if os.environ.get("IK_KEEP_ALIVE") != "1":
            print(f"deleted={mgmt.delete(SLUG)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
