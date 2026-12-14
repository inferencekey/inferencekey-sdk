"""Serve Salesforce SOV-Omni-1-Mini with the stock vLLM backend on one private
48 GB NVIDIA GPU, then run a voice-agent call: each user turn goes in as audio,
the model answers with text or a tool call.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: an audio-native model (Whisper large-v3-turbo encoder + Gemma 4
31B, 31.4B parameters, BF16 weights of 62.8 GB) quantized to FP8 when vLLM
loads it, so it fits a 48 GB card instead of the 80 GB the model card asks for.

SOV-Omni-1-Mini: Apache-2.0, English, 32K context, text or tool-call output
(no speech out: pair it with your own TTS).

Run:  cp .env.example .env   # fill in real values, then
      python main.py                       # the authors' three-turn example
      python main.py turn1.wav turn2.wav   # your own call, one WAV per user turn
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

from inferencekey import (
    Backend,
    ExecutionPolicy,
    InferenceKeyError,
    ManagementClient,
    WorkloadSpec,
)

MODEL = "salesforce-sovereign-intelligence/SOV-Omni-1-Mini"
REVISION = "7afe5258479f60e3a1f00d44070fd8ced82f3bb4"
CONTEXT = int(os.environ.get("SOV_CONTEXT", "32768"))
QUANT = os.environ.get("SOV_QUANTIZATION", "fp8_per_tensor")   # "none" = BF16 (80 GB card)
GPU_UTIL = os.environ.get("SOV_GPU_UTIL", "0.92")
VLLM_VERSION = os.environ.get("SOV_VLLM_VERSION", "0.35.0")
SLUG = os.environ.get("SOV_SLUG", "sov-omni-1-mini")
HERE = Path(__file__).resolve().parent

# vLLM launch command, run verbatim by the `vllm` backend (the worker injects
# host and port; do not hard-code --port). It is the model card's command plus:
#   --revision                       -> the exact weights we measured.
#   --quantization fp8_per_tensor    -> FP8 weights, quantized while loading
#                                       (vLLM 0.35 renamed online `fp8` to this).
#                                       About 33 GB instead of 62.8 GB.
#   --gpu-memory-utilization         -> share of the card for weights + KV cache.
#   --limit-mm-per-prompt            -> a call carries every past user turn as audio.
COMMAND = (
    f"vllm serve {MODEL} --revision {REVISION} --trust-remote-code --dtype bfloat16 "
    f"--max-model-len {CONTEXT} --gpu-memory-utilization {GPU_UTIL} --max-num-seqs 8 "
    """--limit-mm-per-prompt '{"audio": 16}' """
    "--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4"
)
if QUANT != "none":
    COMMAND += f" --quantization {QUANT}"
if os.environ.get("SOV_EXTRA_ARGS"):
    COMMAND += " " + os.environ["SOV_EXTRA_ARGS"]

# The authors' cookbook agent (prompt.txt and tools.json in the model repo).
SYSTEM = (
    "You are a friendly phone support agent for Acme, an online store. You are speaking with a customer on a voice call.\n\n"
    "- Keep replies short and conversational: one or two sentences, no lists or markdown, since they will be spoken aloud.\n"
    "- To look up an order, you need the customer's email address. Ask them to spell it if you are not sure, then read it "
    "back to confirm before using it.\n"
    "- Use the tools for order information. Never guess order details.\n"
    "- Before cancelling an order, confirm with the customer."
)
TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order", "description": "Look up the customer's most recent order by their email address.",
        "parameters": {"type": "object", "properties": {"email": {"type": "string", "description": "The customer's email address, e.g. john.smith@example.com"}},
                       "required": ["email"]}}},
    {"type": "function", "function": {
        "name": "cancel_order", "description": "Request cancellation of an order. Only call after the customer has confirmed.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
]
ORDERS = {"john.smith@example.com": {"order_id": "W1234567", "status": "shipped", "eta": "Thursday", "items": ["wireless headphones"]}}


def run_tool(name: str, args: dict) -> object:
    """Your systems answer here (the authors' stub)."""
    if name == "lookup_order":
        email = str(args.get("email", "")).strip().lower()
        return ORDERS.get(email, {"error": f"No order found for {email!r}. Ask the customer to spell the email."})
    if name == "cancel_order":
        return {"order_id": args.get("order_id"), "status": "cancellation requested"}
    return {"error": f"unknown tool {name}"}


def authors_turns() -> list[Path]:
    """The cookbook's examples/three_turns.wav, cut into its three user turns."""
    src = hf_hub_download(MODEL, "cookbook/examples/three_turns.wav", revision=REVISION)
    out = Path(tempfile.mkdtemp())
    turns = []
    for i, (a, b) in enumerate([(0.0, 3.6), (6.35, 15.6), (18.4, 20.09)], 1):
        p = out / f"turn{i}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ss", str(a), "-to", str(b),
                        "-ac", "1", "-ar", "16000", str(p)], check=True)
        turns.append(p)
    return turns


def audio_part(path: Path) -> dict:
    """16 kHz mono WAV as an OpenAI `input_audio` content part."""
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(path.read_bytes()).decode(), "format": "wav"}}


def chat(url: str, key: str, messages: list) -> tuple[dict, float]:
    # Greedy decoding, as the model card recommends for agents. Thinking stays
    # off (the card's default). Its per-request switch, `chat_template_kwargs`,
    # does not reach vLLM through the endpoint yet (README, "Things to know").
    body = {"model": MODEL, "messages": messages, "tools": TOOLS, "temperature": 0.0, "max_tokens": 1536}
    t0 = time.monotonic()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"], round(time.monotonic() - t0, 2)


def call(url: str, key: str, turns: list[Path]) -> list[dict]:
    """One voice call: each WAV is a user turn; tools run until the model replies in text."""
    messages = [{"role": "system", "content": SYSTEM}]
    log = []
    for wav in turns:
        messages.append({"role": "user", "content": [audio_part(wav)]})
        print(f"[user turn: {wav.name}]")
        for _ in range(4):
            msg, secs = chat(url, key, messages)
            calls = msg.get("tool_calls") or []
            entry = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                entry["tool_calls"] = [{"id": c["id"], "type": "function", "function": c["function"]} for c in calls]
            messages.append(entry)
            log.append({"turn": wav.name, "seconds": secs, "content": msg.get("content"),
                        "tool_calls": [c["function"] for c in calls]})
            if not calls:
                print(f"  AGENT ({secs} s): {msg.get('content')}")
                break
            for c in calls:
                args = json.loads(c["function"]["arguments"] or "{}")
                result = run_tool(c["function"]["name"], args)
                print(f"  tool {c['function']['name']}({args}) -> {result}  ({secs} s)")
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
    return log


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="SOV-Omni-1-Mini (FP8, vLLM)" if QUANT != "none" else "SOV-Omni-1-Mini (BF16, vLLM)",
        slug=SLUG,
        model=MODEL,
        backend=Backend.VLLM,
        command=COMMAND,
        vllm_version=VLLM_VERSION,
        task_type="text2text",
        # Pin to your NVIDIA worker (48 GB with FP8). Never hard-code the id.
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

        # 2) Wait until vLLM serves (vLLM install, 62.8 GB download, FP8 load, CUDA graphs).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")

        # 3) The call, through the OpenAI-compatible endpoint (ik_live_).
        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        turns = [Path(p) for p in sys.argv[1:]] or authors_turns()
        results["call"] = call(url, os.environ["INFERENCEKEY_API_KEY"], turns)

        (outputs / "call.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nsaved {outputs / 'call.json'}")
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
