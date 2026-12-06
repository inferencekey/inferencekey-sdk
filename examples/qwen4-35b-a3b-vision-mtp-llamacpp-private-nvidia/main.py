"""Serve Alibaba's Qwen4-35B-A3B (Apache-2.0) from Unsloth's 4-bit GGUF with
the llama.cpp backend on one private NVIDIA GPU, and use it the way a back
office would: read a scanned invoice, check its arithmetic, and file it
through a tool call. Optionally, answer questions about a long contract.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: a hybrid linear/sparse-attention MoE whose 20B-value n-gram
embedding table ("engram") stays in system RAM (`-ot per_layer_token_embd=CPU`)
while the rest runs on the GPU, with the built-in MTP head drafting tokens
(`--spec-type draft-mtp`).

Qwen4-35B-A3B: 35B parameters with 3B active (256 experts, 8 routed + 1
shared per token), plus a 20B n-gram embedding table and a 2B MTP layer;
40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), native 1M context,
text, image and video in, text out. See README.md for what we measured.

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

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QUANT = os.environ.get("QWEN4_QUANT", "UD-IQ4_XS")
CONTEXT = int(os.environ.get("QWEN4_CONTEXT", "32768"))
# llama.cpp release with Qwen4 (ggml-org/llama.cpp#33626, merged 2026-12-03),
# installed from its prebuilt CUDA 13.5 asset instead of compiling on the worker.
# It needs a CUDA 13 driver and the CUDA 13 runtime libraries on the worker.
# Set QWEN4_LLAMACPP_ASSET= (empty) to build from source instead (minutes).
LLAMACPP_TAG = os.environ.get("QWEN4_LLAMACPP_TAG", "b13024")
LLAMACPP_ASSET = os.environ.get("QWEN4_LLAMACPP_ASSET", "ubuntu-cuda-13.5-x64")
MTP_DRAFT = os.environ.get("QWEN4_MTP_DRAFT", "2")  # 0 turns MTP off

# llama-server launch command, run verbatim by the `llamacpp` backend (the
# worker injects the port; do not hard-code --port).
#   -hf REPO:QUANT                 -> both files of the quant (the second one is
#                                     the n-gram table) and the vision projector.
#   -ngl 999 -fa on -c CONTEXT     -> every layer on the GPU, flash attention.
#   -ot per_layer_token_embd=CPU   -> the n-gram table stays in system RAM.
#   --load-mode mmap --lazy-mode on-> and is read from disk on demand (Unsloth's flags).
#   --spec-type draft-mtp          -> the model's own MTP head drafts tokens;
#   --spec-draft-n-max 2              depth 2 is Unsloth's recommended default.
#   --jinja                        -> the model's chat template (thinking, tools).
#   sampling                       -> the authors' thinking-mode defaults.
PINS = f"INFERENCEKEY_LLAMACPP_TAG={LLAMACPP_TAG} "
if LLAMACPP_ASSET:
    PINS += f"INFERENCEKEY_LLAMACPP_ASSET={LLAMACPP_ASSET} "
COMMAND = (
    PINS
    + f"llama-server -hf {REPO}:{QUANT} --alias qwen4-35b-a3b -ngl 999 -fa on -c {CONTEXT} "
    "-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on --jinja "
    "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0"
)
if MTP_DRAFT != "0":
    COMMAND += f" --spec-type draft-mtp --spec-draft-n-max {MTP_DRAFT}"
if os.environ.get("QWEN4_EXTRA_ARGS"):
    COMMAND += " " + os.environ["QWEN4_EXTRA_ARGS"]

SLUG = "qwen4-35b-a3b"
HERE = Path(__file__).resolve().parent

# The authors' thinking-mode sampling (model card).
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}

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
                       json={"model": "default", "stream": True, "stream_options": {"include_usage": True},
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
        name=f"Qwen4-35B-A3B ({QUANT}, llama.cpp)",
        slug=SLUG,
        model=REPO,
        backend=Backend.LLAMACPP,
        command=COMMAND,
        task_type="text2text",
        # Pin to your NVIDIA worker (48 GB measured; 24 GB works, see README). Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND}
    invoice = Path(os.environ.get("QWEN4_INVOICE", HERE / "invoice.jpg"))

    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")

        # 2) Wait until llama-server serves (llama.cpp install, ~32 GB download, load).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")

        # 3a) The model card's widget question, through the SDK (ik_live_).
        ep = DataClient.from_env().endpoint(ref.workload_slug)
        t1 = time.monotonic()
        out = ep.generate_text(
            messages=[{"role": "user", "content": "What is 84 * 3 / 2? Answer with one short sentence."}],
            max_tokens=4096, temperature=SAMPLING["temperature"],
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

        # 3d) Optional: a long document in one request (raise QWEN4_CONTEXT to fit it).
        doc_path = os.environ.get("QWEN4_DOCUMENT")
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
