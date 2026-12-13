"""Serve Nanbeige4.3-3B (BF16) with the stock vLLM backend on one private 24 GB
NVIDIA GPU and use it the way its authors pitch it: a small agent that calls
your tools, with or without thinking.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: a looped transformer (22 layers, each run twice per token)
served through vLLM's Transformers backend from the authors' own Hub code
(`--trust-remote-code`), on a consumer card.

Nanbeige4.3-3B: 3B non-embedding parameters, 22 physical layers run in 2 loops
(44 layer passes per token, each pass with its own KV cache), 512K context,
distilled on-policy from Nanbeige4.3-33B. Apache-2.0.

Run:  cp .env.example .env   # fill in real values, then
      python main.py
"""

from __future__ import annotations

import json
import os
import sys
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

MODEL = "Nanbeige/Nanbeige4.3-3B"
REVISION = "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12"
CONTEXT = int(os.environ.get("NANBEIGE_CONTEXT", "65536"))
KV_DTYPE = os.environ.get("NANBEIGE_KV_DTYPE", "auto")
GPU_UTIL = os.environ.get("NANBEIGE_GPU_UTIL", "0.92")
VLLM_VERSION = os.environ.get("NANBEIGE_VLLM_VERSION", "0.35.0")
# Thinking on (the card's default) or off (its fast mode). Off is set on the
# server with --default-chat-template-kwargs: a per-request
# `chat_template_kwargs` did not reach vLLM through the endpoint in our test.
THINKING = os.environ.get("NANBEIGE_THINKING", "1") != "0"
PARALLEL = int(os.environ.get("NANBEIGE_PARALLEL", "8"))

# vLLM launch command, run verbatim by the `vllm` backend (the worker injects
# host and port; do not hard-code --port). It is the model card's command plus:
#   --revision               -> the exact weights we measured.
#   --trust-remote-code      -> the loop lives in the authors' modeling code.
#   --max-model-len          -> CONTEXT tokens (65,536 by default; the KV cache
#                               costs 176 KiB per token in BF16 because each of
#                               the 44 layer passes keeps its own K and V).
#   --kv-cache-dtype         -> "fp8" halves that, e.g. for 131,072 on 24 GB.
#   --gpu-memory-utilization -> share of the card for weights + KV cache.
#   --reasoning-parser qwen3 -> thinking in `reasoning_content`, answer in `content`.
#   --enable-auto-tool-choice --tool-call-parser qwen3_coder -> OpenAI `tool_calls`
#                               from the model's XML tool-call format.
COMMAND = (
    f"vllm serve {MODEL} --revision {REVISION} --trust-remote-code "
    f"--max-model-len {CONTEXT} --kv-cache-dtype {KV_DTYPE} --gpu-memory-utilization {GPU_UTIL} "
    "--max-num-seqs 8 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder"
)
if not THINKING:
    COMMAND += """ --default-chat-template-kwargs '{"enable_thinking": false}'"""
if os.environ.get("NANBEIGE_EXTRA_ARGS"):
    COMMAND += " " + os.environ["NANBEIGE_EXTRA_ARGS"]

SLUG = os.environ.get("NANBEIGE_SLUG", "nanbeige43-3b" if THINKING else "nanbeige43-3b-fast")
HERE = Path(__file__).resolve().parent

# The authors' sampling (model card): agents and tools 1.0 / 0.95, chat 0.6 / 0.95, top_k 20.
AGENT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

SYSTEM = ("You are the service desk agent of Fernhill Facilities, a facilities and IT services company with offices in "
          "Leeds, Bristol and Glasgow. Use the tools to look things up and act; never invent asset ids or ticket numbers. "
          "Answer the employee in plain English, briefly.")
USER = ("Hi, this is Marta Ruiz from the Leeds office. My laptop won't boot since last night's BIOS update, it just shows a "
        "black screen. I present to a client at 9am tomorrow. Can you sort it out?")
TOOLS = [
    {"type": "function", "function": {"name": "search_assets", "description": "Find company assets (laptops, phones, printers) by the employee name or a free-text query",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_warranty", "description": "Warranty and support contract status of one asset",
     "parameters": {"type": "object", "properties": {"asset_id": {"type": "string"}}, "required": ["asset_id"]}}},
    {"type": "function", "function": {"name": "check_loaner_stock", "description": "Loaner laptops available today at one office",
     "parameters": {"type": "object", "properties": {"office": {"type": "string", "enum": ["Leeds", "Bristol", "Glasgow"]}}, "required": ["office"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Open a service desk ticket",
     "parameters": {"type": "object", "properties": {
         "asset_id": {"type": "string"}, "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
         "team": {"type": "string", "enum": ["field-it-leeds", "field-it-bristol", "field-it-glasgow", "vendor-repair", "facilities"]},
         "summary": {"type": "string"}, "loaner_asset_id": {"type": "string", "description": "Loaner to hand over, if any"}},
         "required": ["asset_id", "priority", "team", "summary"]}}},
]


def run_tool(name: str, args: dict) -> dict:
    """Your systems answer here. Canned data so the example runs anywhere."""
    if name == "search_assets":
        return {"results": [{"asset_id": "LT-20417", "type": "laptop", "model": "Lenovo ThinkPad T16 Gen 3", "owner": "Marta Ruiz", "office": "Leeds"},
                            {"asset_id": "PH-88102", "type": "phone", "model": "iPhone 15", "owner": "Marta Ruiz", "office": "Leeds"}]}
    if name == "get_warranty":
        return {"asset_id": args.get("asset_id"), "warranty": "active until 2027-08-31",
                "contract": "Lenovo Premier Support, next-business-day on site"}
    if name == "check_loaner_stock":
        return {"office": args.get("office"),
                "available": [{"asset_id": "LN-0093", "model": "Dell Latitude 7450"}] if args.get("office") == "Leeds" else []}
    if name == "create_ticket":
        return {"ticket": "FD-55731", "status": "open", "priority": args.get("priority"), "team": args.get("team")}
    return {"error": f"unknown tool {name}"}


def allow_parallel_requests(base: str, project: str, slug: str, worker_id: str, n: int) -> None:
    """Let the worker hand n requests of this workload to vLLM at once, so it can
    batch them (the assignment starts with one at a time). Needs the SDK
    token's assignment:write scope."""
    sdk = {"Authorization": f"Bearer {os.environ['INFERENCEKEY_SDK_TOKEN']}"}
    r = requests.get(f"{base}/api/projects/{project}/workloads", headers=sdk, timeout=30)
    r.raise_for_status()
    items = r.json()
    items = items.get("items", items) if isinstance(items, dict) else items
    w = next(w for w in items if w.get("slug") == slug)
    r = requests.patch(f"{base}/api/projects/{w['project_id']}/assignments/{w['id']}/{worker_id}",
                       headers=sdk, json={"max_in_flight": n}, timeout=30)
    print(f"max_in_flight={n}: HTTP {r.status_code}" + ("" if r.ok else f" {r.text[:200]}"))


def chat(url: str, api_key: str, body: dict) -> dict:
    """One non-streaming call to the OpenAI-compatible endpoint, timed."""
    t0 = time.monotonic()
    r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=600,
                      json={"model": MODEL, **AGENT_SAMPLING, **body})
    r.raise_for_status()
    out = r.json()
    out["seconds"] = round(time.monotonic() - t0, 2)
    return out


def agent(url: str, api_key: str, extra: dict, max_turns: int = 8) -> dict:
    """The tool loop: call the model, run the tools it asks for, send the results back."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    calls, t0 = [], time.monotonic()
    for _ in range(max_turns):
        out = chat(url, api_key, {"messages": messages, "tools": TOOLS, "max_tokens": 16384, **extra})
        msg = out["choices"][0]["message"]
        if not msg.get("tool_calls"):
            return {"answer": msg.get("content"), "calls": calls, "seconds": round(time.monotonic() - t0, 2)}
        # Pass the whole assistant turn back, thinking included (preserve_thinking for agents, model card).
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
                         "tool_calls": msg["tool_calls"]})
        for c in msg["tool_calls"]:
            args = json.loads(c["function"]["arguments"] or "{}")
            calls.append({"name": c["function"]["name"], "args": args})
            print(f"  -> {c['function']['name']}({json.dumps(args)})")
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                             "content": json.dumps(run_tool(c["function"]["name"], args))})
    return {"answer": None, "calls": calls, "seconds": round(time.monotonic() - t0, 2)}


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="Nanbeige4.3-3B (BF16, vLLM)" + ("" if THINKING else ", fast"),
        slug=SLUG,
        model=MODEL,
        backend=Backend.VLLM,
        command=COMMAND,
        vllm_version=VLLM_VERSION,
        task_type="text2text",
        # Pin to your NVIDIA worker (24 GB). Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND, "vllm_version": VLLM_VERSION}

    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")

        # 2) Wait until vLLM serves (vLLM install, weights download, load, CUDA graphs).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")

        # 3a) The model card's own question, through the SDK (ik_live_).
        ep = DataClient.from_env().endpoint(ref.workload_slug)
        t1 = time.monotonic()
        out = ep.generate_text(messages=[{"role": "user", "content": "Which number is bigger, 9.11 or 9.8?"}],
                               max_tokens=8192, temperature=0.6)
        print(f"\ncard question ({time.monotonic() - t1:.1f} s): {out.text.strip()[-300:]}")
        results["card_question"] = out.text

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]

        # 3b) Up to PARALLEL requests at once go to vLLM (it batches them).
        allow_parallel_requests(base, ref.project_slug, ref.workload_slug, os.environ["IK_WORKER_ID"], PARALLEL)

        # 3c) The service-desk agent: it looks up the laptop, the warranty and a
        #     loaner, opens the ticket and answers the employee.
        mode = "thinking" if THINKING else "no_thinking"
        print(f"\nagent, {mode}:")
        r = agent(url, key, {})
        print(f"answer ({r['seconds']} s, {len(r['calls'])} tool calls): {(r['answer'] or '').strip()}")
        results[f"agent_{mode}"] = r

        (outputs / "answers.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nsaved {outputs / 'answers.json'}")
    except (InferenceKeyError, requests.RequestException) as e:
        # Don't print tokens; surface a clean message.
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        # 4) Tear down so the reserved GPU stops billing, unless you want to
        #    keep calling it (IK_KEEP_ALIVE=1).
        if os.environ.get("IK_KEEP_ALIVE") != "1":
            print(f"deleted={mgmt.delete(SLUG)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
