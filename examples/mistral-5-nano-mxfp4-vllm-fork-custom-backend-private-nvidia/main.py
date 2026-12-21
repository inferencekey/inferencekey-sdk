"""**Mistral 5 Nano Preview** (95.2B total, 6.7B active, MXFP4) as a back-office assistant on one private GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> calls -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`mistral-5-nano-vllm-fork`, published with publish.py) that runs
Mistral's own vLLM fork next to it, because stock vLLM does not serve this
model yet. It needs one Hopper or Blackwell GPU with 80 GB or more (H100,
H200, B200) and about 100 GB of free local disk.

The calls are a small back-office project for a logistics company, run against
the workload's OpenAI-compatible endpoint:

  invoice   read a scanned supplier invoice (image) and return its fields as JSON
  agent     answer a customer email with two tools that run on your side
            (look up the order, open a claim ticket)
  contract  answer three questions about a 45K-token services contract
  primes    the authors' own example ("How many primes are there below 100?")

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py        # or: NANO_STEPS=invoice,agent python main.py

Output in ./outputs/answers.json: every answer with its timings and whether it
matched the expected values.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("NANO_WORKLOAD_SLUG", "mistral-5-nano")
BACKEND_SLUG = os.environ.get("NANO_BACKEND_SLUG", "mistral-5-nano-vllm-fork")
OUT_DIR = HERE / "outputs"
SAMPLING = {"temperature": 1.0, "top_p": 1.0}  # Mistral's recommendation; min_p 0.005 goes in extra_body

INVOICE_PROMPT = (
    "This is a scanned supplier invoice. Return only a JSON object with these keys: supplier, invoice_number, "
    "invoice_date (YYYY-MM-DD), due_date (YYYY-MM-DD), purchase_order, lines (a list of {description, qty, "
    "unit_price, amount}), subtotal, vat_rate_percent, vat, total, currency, iban. Numbers as plain numbers "
    "with a dot for decimals. Then check that the lines add up to the subtotal and that subtotal plus VAT is "
    "the total; put the result of that check in a key arithmetic_ok (true or false).")

AGENT_SYSTEM = (
    "You are the customer service assistant of Varlen Freight. Use the tools to look things up; never "
    "invent an order status. If a delivery is late or damaged, open a claim ticket. Then write a short reply to "
    "the customer (3 to 5 sentences) in the language of their email.")
AGENT_EMAIL = (
    "Hola, soy Marta Gil de Ferretería Gil. Nuestro pedido ORD-88412 tenía que llegar el lunes 15 y todavía no "
    "tenemos nada, y el transportista no contesta. Necesito saber dónde está y cuándo llega; si no llega antes "
    "del viernes perdemos una venta. Gracias.")
TOOLS = [
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Look up an order in the transport management system.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "create_claim_ticket",
        "description": "Open a claim ticket for a late, lost or damaged delivery.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string"},
            "reason": {"type": "string", "enum": ["late", "lost", "damaged"]},
            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            "summary": {"type": "string"}},
            "required": ["order_id", "reason", "priority", "summary"]}}},
]
FAKE_ORDERS = {"ORD-88412": {"order_id": "ORD-88412", "customer": "Ferretería Gil", "status": "held at hub",
                             "location": "Zaragoza PLAZA hub", "promised_date": "2026-12-15",
                             "new_eta": "2026-12-22", "reason": "missing customs document for one pallet"}}


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def chat(url: str, key: str, body: Dict[str, Any], timeout: float = 900) -> Dict[str, Any]:
    """One streamed chat call; returns content, reasoning, tool calls, usage and timings."""
    body = {**SAMPLING, **body, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = None
    content, reasoning, calls, usage, finish = [], [], {}, {}, None
    with requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, stream=True, timeout=timeout) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
        for raw in r.iter_lines():
            line = raw.decode() if raw else ""
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"stream error: {chunk['error']}")
            usage = chunk.get("usage") or usage
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning") or d.get("reasoning_content") or d.get("tool_calls")
                if piece and first is None:
                    first = time.time() - t0
                if d.get("content"):
                    content.append(d["content"])
                if d.get("reasoning") or d.get("reasoning_content"):
                    reasoning.append(d.get("reasoning") or d.get("reasoning_content"))
                for c in d.get("tool_calls") or []:
                    slot = calls.setdefault(c.get("index", 0), {"id": None, "type": "function",
                                                                "function": {"name": "", "arguments": ""}})
                    slot["id"] = c.get("id") or slot["id"]
                    fn = c.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    total = time.time() - t0
    out_tok = (usage or {}).get("completion_tokens") or 0
    decode_s = total - (first or 0)
    return {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": list(calls.values()),
            "finish_reason": finish, "usage": usage, "seconds": round(total, 2),
            "first_token_s": round(first, 2) if first else None,
            "tokens_per_s": round(out_tok / decode_s, 1) if out_tok and decode_s > 0 else None}


def _json_block(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def run_invoice(url: str, key: str, effort: str = "low") -> Dict[str, Any]:
    image = base64.b64encode((HERE / "invoice-scan.png").read_bytes()).decode()
    truth = json.loads((HERE / "invoice-truth.json").read_text())
    r = chat(url, key, {"messages": [{"role": "user", "content": [
        {"type": "text", "text": INVOICE_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}]}],
        "max_tokens": 8192, "extra_body": {"reasoning_effort": effort, "min_p": 0.005}})
    try:
        got = _json_block(r["content"])
    except json.JSONDecodeError:
        got = {}
    keys = ["supplier", "invoice_number", "invoice_date", "due_date", "purchase_order", "subtotal", "vat", "total",
            "iban"]
    norm = lambda v: re.sub(r"[\s.,]", "", str(v)).lower().rstrip("0")
    right = [k for k in keys if norm(got.get(k)) == norm(truth[k])]
    lines_ok = sum(1 for a, b in zip(got.get("lines") or [], truth["lines"])
                   if norm(a.get("qty")) == norm(b["qty"]) and norm(a.get("amount")) == norm(b["amount"]))
    r.update(fields_right=f"{len(right) + lines_ok}/{len(keys) + len(truth['lines'])}",
             wrong=[k for k in keys if k not in right], arithmetic_ok=got.get("arithmetic_ok"), parsed=got)
    return r


def run_agent(url: str, key: str, effort: str = "high", max_turns: int = 6) -> Dict[str, Any]:
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": AGENT_EMAIL}]
    trace, t0 = [], time.time()
    for _ in range(max_turns):
        r = chat(url, key, {"messages": msgs, "tools": TOOLS, "tool_choice": "auto", "max_tokens": 8192,
                            "extra_body": {"reasoning_effort": effort, "min_p": 0.005}})
        if not r["tool_calls"]:
            break
        msgs.append({"role": "assistant", "content": r["content"] or None, "tool_calls": r["tool_calls"]})
        for c in r["tool_calls"]:
            args = json.loads(c["function"]["arguments"] or "{}")
            if c["function"]["name"] == "get_order_status":
                result = FAKE_ORDERS.get(args.get("order_id"), {"error": "order not found"})
            elif c["function"]["name"] == "create_claim_ticket":
                result = {"ticket_id": "CLM-20931", "status": "open", **args}
            else:
                result = {"error": "unknown tool"}
            trace.append({"tool": c["function"]["name"], "arguments": args})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                         "content": json.dumps(result, ensure_ascii=False)})
    names = [t["tool"] for t in trace]
    ticket = next((t["arguments"] for t in trace if t["tool"] == "create_claim_ticket"), {})
    return {"reply": r["content"], "tool_trace": trace, "turns": len(names) + 1, "seconds": round(time.time() - t0, 2),
            "looked_up_first": names[:1] == ["get_order_status"], "ticket": ticket,
            "ticket_ok": ticket.get("order_id") == "ORD-88412" and ticket.get("reason") == "late",
            "mentions_new_eta": bool(re.search(r"22", r["content"] or ""))}


def run_contract(url: str, key: str, effort: str = "low") -> Dict[str, Any]:
    text = (HERE / "services-contract.txt").read_text()
    truth = json.loads((HERE / "contract-truth.json").read_text())
    q = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(truth["questions"]))
    r = chat(url, key, {"messages": [{"role": "user", "content":
        f"{text}\n\n---\nAnswer these questions about the agreement above. For each answer, quote the clause "
        f"number.\n{q}"}], "max_tokens": 8192, "extra_body": {"reasoning_effort": effort, "min_p": 0.005}})
    # Each answer has its own number (1,850,000 / 95 days / 0.35 %), so a plain search is enough.
    right = sum(any(e in r["content"] for e in expect) for expect in truth["expect"])
    r["facts_right"] = f"{right}/3"
    return r


def run_primes(url: str, key: str, effort: str = "high") -> Dict[str, Any]:
    r = chat(url, key, {"messages": [{"role": "user", "content": "How many primes are there below 100?"}],
                        "max_tokens": 16384, "extra_body": {"reasoning_effort": effort, "min_p": 0.005}})
    r["right"] = "25" in r["content"]
    return r


def main() -> int:
    _load_dotenv()
    steps = os.environ.get("NANO_STEPS", "invoice,agent,contract,primes").split(",")
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        slug=SLUG,
        name="Mistral 5 Nano back office",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        task_type="text2text",
        worker_id=os.environ["IK_WORKER_ID"],
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
        # The first start installs the vLLM fork and downloads 63 GB: give setup() time.
        # NANO_* variables (see README) pass through to the backend, e.g. NANO_MAX_MODEL_LEN.
        config={"ready_timeout_secs": 2400, "request_timeout_secs": 900,
                "env": {k: v for k, v in os.environ.items() if k.startswith("NANO_") and k not in (
                    "NANO_WORKLOAD_SLUG", "NANO_BACKEND_SLUG", "NANO_STEPS")}},
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    key = os.environ["INFERENCEKEY_API_KEY"]
    answers: Dict[str, Any] = {}
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker (first start installs the vLLM fork and downloads 63 GB of weights)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=2400)
        answers["ready_s"] = round(time.time() - t0, 1)
        print(f"ready after {answers['ready_s']} s")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        OUT_DIR.mkdir(exist_ok=True)
        for step in steps:
            fn = {"invoice": run_invoice, "agent": run_agent, "contract": run_contract, "primes": run_primes}[step]
            r = fn(url, key)
            answers[step] = r
            (OUT_DIR / "answers.json").write_text(json.dumps(answers, indent=1, ensure_ascii=False))
            if step == "invoice":
                print(f"invoice: {r['fields_right']} fields right, arithmetic_ok={r['arithmetic_ok']}, "
                      f"{r['seconds']} s, {r['tokens_per_s']} tok/s (wrong: {r['wrong']})")
            elif step == "agent":
                print(f"agent: tools {[t['tool'] for t in r['tool_trace']]}, ticket_ok={r['ticket_ok']}, "
                      f"{r['seconds']} s\n  reply: {(r['reply'] or '')[:600]}")
            elif step == "contract":
                u = r.get("usage") or {}
                print(f"contract: {u.get('prompt_tokens')} prompt tokens, {r['facts_right']} facts right, first "
                      f"token {r['first_token_s']} s, {r['seconds']} s\n  {r['content'][:700]}")
            else:
                print(f"primes: right={r['right']}, {(r.get('usage') or {}).get('completion_tokens')} tokens, "
                      f"{r['seconds']} s, {r['tokens_per_s']} tok/s\n  {r['content'][:300]}")
    except InferenceKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (requests.RequestException, RuntimeError, KeyError, ValueError) as e:
        print(f"request failed: {e}", file=sys.stderr)
        return 1
    finally:
        # Tear down so the GPU stops being reserved. IK_KEEP_ALIVE=1 keeps the workload.
        if os.environ.get("IK_KEEP_ALIVE") == "1":
            print(f"IK_KEEP_ALIVE=1: keeping {SLUG}; delete it with mgmt.delete('{SLUG}')")
        else:
            print(f"deleted={mgmt.delete(SLUG)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
