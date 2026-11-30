"""Serve Thinking Machines' Inkling 2 Mini (official NVFP4 + MXFP8 checkpoint)
with the sglang backend on one private 32 GB Blackwell GPU (RTX 5090 class),
and use it the way a back office would: read a scanned invoice, check its
arithmetic, and file it through a tool call.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: a looped mixture-of-experts model (24 layers of weights, the 12
middle ones run three times per token) shipped as a single ~20 GB 4-bit
checkpoint, served on a consumer card with native NVFP4.

Inkling 2 Mini: 26.4B total, 3.4B active parameters (5.4B effective with the
three passes), 128 routed experts (8 per token), text and image in, text out,
up to 1M tokens of context (65,536 on a 32 GB card), Apache-2.0.

Before the first run, prepare the worker once with `prepare_worker.sh` (see the
README): Inkling 2 support is merged in sglang main but not in a release yet,
so the script installs sglang from the merge commit into the venv the worker
uses for this workload.

Run:  cp .env.example .env   # fill in real values, then
      python main.py
"""

from __future__ import annotations

import base64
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

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
CONTEXT = int(os.environ.get("INKLING_CONTEXT", "65536"))

# sglang launch command, run verbatim by the `sglang` backend (the worker
# injects host and port; do not hard-code --port). It is the sglang cookbook's
# verified "Balanced" recipe for an RTX 5090:
#   --tp 1 --ep 1                   -> one GPU (the NVFP4 experts cannot be TP-sharded).
#   --attention-backend fa4         -> FlashAttention 4 on Blackwell.
#   --context-length 65536          -> what fits next to the weights on 32 GB.
#   --enable-multimodal             -> accept image inputs.
#   --reasoning-parser inkling      -> thinking in `reasoning_content`, answer in `content`.
#   --tool-call-parser inkling2     -> OpenAI `tool_calls`.
COMMAND = (
    f"sglang serve --model-path {MODEL} --revision {REVISION} --tp 1 --ep 1 "
    f"--attention-backend fa4 --dtype bfloat16 --page-size 128 --context-length {CONTEXT} "
    "--grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2"
)
if os.environ.get("INKLING_EXTRA_ARGS"):
    COMMAND += " " + os.environ["INKLING_EXTRA_ARGS"]

# The sglang build prepare_worker.sh installs (merge commit of sgl-project/sglang#51926).
# The worker sees it already installed and skips its own pip install.
SGLANG_VERSION = os.environ.get("INKLING_SGLANG_VERSION", "0.5.24.dev2310+g481772125")

SLUG = "inkling-2-mini"
HERE = Path(__file__).resolve().parent

# Sampling the authors and Unsloth recommend: temperature 1.0, no truncation.
SAMPLING = {"temperature": 1.0, "top_p": 1.0}

TOOLS = [{"type": "function", "function": {
    "name": "create_payable",
    "description": "Create a supplier invoice (accounts payable entry) in the ERP so it is scheduled for payment",
    "parameters": {"type": "object", "properties": {
        "vendor": {"type": "string"}, "invoice_number": {"type": "string"},
        "invoice_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
        "due_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
        "po_number": {"type": "string"}, "currency": {"type": "string", "description": "ISO 4217 code"},
        "net_amount": {"type": "number"}, "vat_amount": {"type": "number"}, "total_amount": {"type": "number"}},
        "required": ["vendor", "invoice_number", "invoice_date", "due_date", "currency",
                     "net_amount", "vat_amount", "total_amount"]}}}]

EXTRACT = ("This is a scanned supplier invoice. Extract it as JSON with these keys: vendor, invoice_number, "
           "invoice_date, due_date, customer_po, currency, line_items (description, qty, unit_price, amount), "
           "subtotal, vat_rate, vat, total. Then check the arithmetic (each amount, the subtotal, the VAT and "
           "the total) and say in one line whether it adds up.")


def image_message(path: Path, text: str) -> list:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        {"type": "text", "text": text}]}]


def chat(url: str, api_key: str, body: dict) -> dict:
    """Streaming call to the OpenAI-compatible endpoint, reassembled into one
    message, with the time to the first token and the decode speed."""
    msg = {"content": "", "reasoning_content": "", "tool_calls": {}}
    usage, t0, first = {}, time.monotonic(), None
    with requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, stream=True, timeout=3600,
                       json={"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
                             **SAMPLING, **body}) as r:
        r.raise_for_status()
        for raw in r.iter_lines():
            line = raw.decode("utf-8")
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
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
    done = (usage or {}).get("completion_tokens") or 0
    if first is not None and done > 1 and msg["seconds"] > first:
        msg["tokens_per_s"] = round((done - 1) / (msg["seconds"] - first), 1)
    return msg


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="Inkling 2 Mini (NVFP4, sglang)",
        slug=SLUG,
        model=MODEL,
        backend=Backend.SGLANG,
        command=COMMAND,
        task_type="text2text",
        config={"sglang_version": SGLANG_VERSION},
        # Pin to your NVIDIA worker (32 GB Blackwell). Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND}
    invoice = Path(os.environ.get("INKLING_INVOICE", HERE / "invoice.jpg"))

    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")

        # 2) Wait until sglang serves (load, kernel compile, CUDA graphs).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")

        # 3a) The model card's widget question, through the SDK (ik_live_).
        ep = DataClient.from_env().endpoint(ref.workload_slug)
        t1 = time.monotonic()
        out = ep.generate_text(
            messages=[{"role": "user", "content": "What is 84 * 3 / 2? Answer with one short sentence."}],
            max_tokens=4096, temperature=1.0,
        )
        print(f"\nanswer ({time.monotonic() - t1:.1f} s):\n{out.text.strip()}")
        results["card_question"] = out.text

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]

        # 3b) Read a scanned invoice and check its arithmetic.
        r = chat(url, key, {"messages": image_message(invoice, EXTRACT), "max_tokens": 8192})
        print(f"\ninvoice ({r['usage'].get('prompt_tokens')} prompt tokens, {r['seconds']} s, "
              f"{r.get('tokens_per_s')} tok/s):\n{r['content'].strip()}")
        results["invoice"] = r

        # 3c) File it: a tool call, then the final answer with the tool result.
        messages = image_message(invoice, "File this supplier invoice in our ERP for payment. Use the create_payable tool.")
        r = chat(url, key, {"messages": messages, "tools": TOOLS, "max_tokens": 8192})
        print(f"\ntool call ({r['seconds']} s): {json.dumps(r['tool_calls'])}")
        results["tool_call"] = r
        if r["tool_calls"]:
            messages.append({"role": "assistant", "content": r["content"], "tool_calls": r["tool_calls"]})
            for c in r["tool_calls"]:  # your ERP call runs here, on your side
                messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                                 "content": json.dumps({"status": "created", "payable_id": "AP-30918",
                                                        "scheduled_payment": "2026-12-11"})})
            r = chat(url, key, {"messages": messages, "tools": TOOLS, "max_tokens": 4096})
            print(f"final ({r['seconds']} s): {r['content'].strip()}")
            results["tool_answer"] = r

        # 3d) Optional: a long document in one request (up to ~60K tokens on 32 GB).
        doc_path = os.environ.get("INKLING_DOCUMENT")
        if doc_path:
            doc = Path(doc_path).read_text()
            r = chat(url, key, {"messages": [{"role": "user", "content": doc}], "max_tokens": 4096})
            print(f"\ndocument ({r['usage'].get('prompt_tokens')} prompt tokens, first token after "
                  f"{r['first_token_s']} s, {r.get('tokens_per_s')} tok/s):\n{r['content'].strip()}")
            results["document"] = r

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
