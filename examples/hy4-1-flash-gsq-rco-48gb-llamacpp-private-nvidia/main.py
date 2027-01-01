"""Serve Hy4.1 flash (Tencent, 220B parameters, about 12B active) from ONE 48 GB
NVIDIA card with the stock llama.cpp backend, and put it to work on an orders desk.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: the GGUF. ISTA-DASLab's GSQ-RCO build searches a separate quantization
type for every tensor and averages 2.25 bits per weight, so 43.66 GB of weights go to the
card. The model's 63.5B-parameter Engram table is a second file (--ple) that stays on disk.

Run:  cp .env.example .env   # fill in real values, export them, then
      python main.py
"""

from __future__ import annotations

import base64
import json
import os
import re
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

MODEL = "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF"
BUILD = os.environ.get("HY41_BUILD", "IQ2_XXS")
# Where prepare_worker.sh put the files, on the worker.
DIR = os.environ.get("HY41_DIR", "/opt/inferencekey/models/hy41-flash")
TAG = os.environ.get("HY41_LLAMACPP_TAG", "b13880")
CONTEXT = int(os.environ.get("HY41_CONTEXT", "32768"))
PARALLEL = int(os.environ.get("HY41_PARALLEL", "1"))
IMAGES = os.environ.get("HY41_IMAGES", "1") == "1"  # 0 = no vision projector, a bit more free memory
EFFORT = os.environ.get("HY41_EFFORT", "")  # "" = per step: no_think for the board, the template's default (high) for the rest
EXTRA = os.environ.get("HY41_EXTRA_ARGS", "")  # e.g. "--n-cpu-moe 24" keeps the experts of 24 layers in system RAM

# The worker adds host and port; do not hard-code --port.
COMMAND = (
    f"INFERENCEKEY_LLAMACPP_TAG={TAG} INFERENCEKEY_LLAMACPP_ASSET=ubuntu-cuda-13.5-x64 "
    f"llama-server -m {DIR}/Hy4.1-flash-GSQ-RCO-{BUILD}.gguf --ple {DIR}/Hy4.1-flash-Engram-BF16.gguf --lazy-mode on "
    f"--alias hy41-flash -ngl 999 -fit off -fa on -c {CONTEXT} -np {PARALLEL} "
    # -ub 2048: an image is decoded in one micro-batch, and our scan is about 1,600 tokens.
    f"-b 2048 -ub 2048 --jinja --temp 0.9 --top-p 1.0"
)
if IMAGES:
    COMMAND += f" --mmproj {DIR}/mmproj-Hy4.1-flash-Q8_0.gguf"
if EXTRA:
    COMMAND += " " + EXTRA

SLUG = os.environ.get("HY41_SLUG", "hy41-flash")
HERE = Path(__file__).resolve().parent
SAMPLING = {"temperature": 0.9, "top_p": 1.0}  # Tencent's recommended settings

BOARD_PROMPT = (
    "Build one self-contained HTML page, a delivery dashboard for the warehouse team of Halvard Marine Supply, from the CSV below. "
    "Embed every CSV row in the page as a JavaScript array and compute every figure from it in the page. Show: a title; four cards with "
    "total deliveries, on-time rate in percent with one decimal, total goods value in EUR, and the carrier with the worst on-time rate; "
    "a bar chart of the on-time rate of each carrier over the six months, with its value in percent with one decimal; and a line chart of "
    "the total on-time rate per month. Draw the charts with inline SVG, no libraries, no external files. Clean, modern design, readable at "
    "1440 x 900 without scrolling. Reply with the HTML only.\n\n"
)
SCAN_PROMPT = (
    "The image is a scan of a delivery note. Below is our purchase order for the same ten lines. Compare every line on part number, "
    "quantity, unit price and best-before date, and find every place where the note differs from the order. Also add up the quantity "
    "column exactly as printed on the note.\n"
    'Reply with one JSON object and nothing else: {"mismatches": [{"line": "", "field": '
    '"part_number|quantity|unit_price|best_before", "on_note": "", "in_order": ""}], "total_pieces_on_note": 0}\n\n'
)
AGENT_SYSTEM = (
    "You are the orders desk assistant of Halvard Marine Supply. Today is 18 December 2026. Use the tools to look things up and to act. "
    "Follow the agreement exactly, never guess an amount. When everything is done, write a short, friendly reply to the colleague in "
    "plain English that says what you did."
)
# Without this rule, some of our runs kept searching the agreement for a clause on missing items and never acted.
AGENT_RULE = " Search the agreement at most three times: if a search returns a clause you have already read, stop searching and act on what you have."
if os.environ.get("HY41_AGENT_RULE", "1") == "1":
    AGENT_SYSTEM += AGENT_RULE
AGENT_USER = (
    "Hi, Ingrid from the warehouse here. Order PO-5521 from Brenta only turned up yesterday, a week late, and two mooring lines were "
    "missing from the pallet. Can you claim whatever they owe us for the delay and get the missing lines sent?"
)
TOOLS = [
    {"type": "function", "function": {"name": "get_order", "description": "One purchase order: value, dates, what was received",
     "parameters": {"type": "object", "properties": {"order": {"type": "string"}}, "required": ["order"]}}},
    {"type": "function", "function": {"name": "get_agreement_clause", "description": "A clause of the supplier's agreement, by topic",
     "parameters": {"type": "object", "properties": {"supplier": {"type": "string"}, "topic": {"type": "string"}}, "required": ["supplier", "topic"]}}},
    {"type": "function", "function": {"name": "claim_credit", "description": "Claim an amount in EUR from a supplier for one order",
     "parameters": {"type": "object", "properties": {"order": {"type": "string"}, "amount_eur": {"type": "number"}, "reason": {"type": "string"}},
                    "required": ["order", "amount_eur", "reason"]}}},
    {"type": "function", "function": {"name": "request_missing_items", "description": "Ask the supplier to send items missing from a delivery",
     "parameters": {"type": "object", "properties": {"order": {"type": "string"}, "part_number": {"type": "string"}, "quantity": {"type": "integer"}},
                    "required": ["order", "part_number", "quantity"]}}},
]
AGENT_CREDIT = 1391.40  # 7 full days late, 5 beyond the second day, 5 x 1.5 % of EUR 18,552.00


def run_tool(name: str, args: dict) -> dict:
    """Your systems answer here. Canned data so the example runs anywhere."""
    if name == "get_order":
        return {"order": "PO-5521", "supplier": "Brenta Chandlery Wholesale", "order_value_eur": 18552.00, "promised": "2026-12-10", "delivered": "2026-12-17",
                "full_days_late": 7, "cause": "Supplier's own truck broke down", "short_lines": [{"part_number": "HM-62204", "description": "Mooring line 14 mm", "ordered": 75, "received": 73}]}
    if name == "get_agreement_clause":
        return {"clause": "74.1", "title": "Late Delivery", "text": "If a delivery arrives late for reasons within the Supplier's control, the Supplier credits 1.5 percent of the "
                "order value for each full day of delay after the second day, up to a maximum of 12 percent of the order value."}
    if name == "claim_credit":
        return {"claim": "CL-2207", "status": "sent to supplier", "amount_eur": args.get("amount_eur")}
    if name == "request_missing_items":
        return {"request": "RQ-0918", "status": "accepted", "ships": "2026-12-21"}
    return {"error": f"unknown tool {name}"}


def chat(url: str, key: str, messages: list, effort: str = "", **extra) -> dict:
    """One streamed call to the OpenAI-compatible endpoint, timed."""
    body = {"model": "default", "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **SAMPLING, **extra}
    if EFFORT or effort:
        body["chat_template_kwargs"] = {"reasoning_effort": EFFORT or effort}
    out = {"content": "", "reasoning": "", "tool_calls": [], "usage": {}, "finish_reason": None}
    calls: dict = {}
    t0, first = time.monotonic(), None
    with requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, stream=True, timeout=900) as r:
        if not r.ok:
            raise requests.HTTPError(f"{r.status_code}: {r.text[:400]}")
        for raw in r.iter_lines():
            line = raw.decode("utf-8")
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("error"):
                raise requests.HTTPError(f"stream error: {chunk['error']}")
            out["usage"] = chunk.get("usage") or out["usage"]
            for c in chunk.get("choices", []):
                d = c.get("delta", {})
                think = d.get("reasoning_content") or d.get("reasoning") or ""
                if first is None and (think or d.get("content") or d.get("tool_calls")):
                    first = time.monotonic() - t0
                out["reasoning"] += think
                out["content"] += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    e = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    e["id"] = tc.get("id") or e["id"]
                    e["function"]["name"] += (tc.get("function") or {}).get("name") or ""
                    e["function"]["arguments"] += (tc.get("function") or {}).get("arguments") or ""
                out["finish_reason"] = c.get("finish_reason") or out["finish_reason"]
    total = time.monotonic() - t0
    n = (out["usage"] or {}).get("completion_tokens") or 0
    out.update(tool_calls=[calls[i] for i in sorted(calls)], seconds=round(total, 2), first_token_s=round(first or total, 2),
               tok_s=round((n - 1) / (total - first), 1) if first and n > 1 and total > first else None)
    return out


def num(v) -> float | None:
    m = re.search(r"\d[\d,]*\.?\d*", str(v))
    return float(m.group().replace(",", "")) if m else None


def last_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group()) if m else {}
    except json.JSONDecodeError:
        return {}


def grade_scan(text: str) -> dict:
    truth, got = json.loads((HERE / "truth.json").read_text()), last_json(text)
    want = {(x["line"], x["field"]): x for x in truth["mismatches"]}
    found = {(str(x.get("line")), str(x.get("field"))): x for x in got.get("mismatches", []) if isinstance(x, dict)}
    def same(a, b):
        return str(a).strip() == str(b).strip() if isinstance(a, str) else num(a) == num(b)
    right = [k for k in want if k in found and same(want[k]["on_note"], found[k].get("on_note")) and same(want[k]["in_order"], found[k].get("in_order"))]
    return {"planted": len(want), "right": len(right), "false_alarms": sorted("/".join(k) for k in found if k not in want),
            "missed": sorted("/".join(k) for k in want if k not in right),
            "total_right": num(got.get("total_pieces_on_note")) == truth["total_pieces_on_note"], "total": got.get("total_pieces_on_note"), "parsed": bool(got)}


def run_board(url: str, key: str) -> dict:
    """A CSV in, a finished web page out. Open outputs/board.html to see it.
    Thinking is off here, which is much faster. The grade only says the page is complete: look at the charts."""
    r = chat(url, key, [{"role": "user", "content": BOARD_PROMPT + (HERE / "deliveries.csv").read_text()}], effort="no_think", max_tokens=24000)
    m = re.search(r"<!doctype html.*</html>", r["content"], re.S | re.I)
    page = m.group() if m else ""
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "board.html").write_text(page)
    return {**r, "html": page, "grade": {"complete_page": bool(page), "external_files": len(re.findall(r"(?:src|href)=[\"']https?://", page)), "chars": len(page)}}


def run_scan(url: str, key: str) -> dict:
    """Scanned table against a purchase order."""
    img = base64.b64encode((HERE / "delivery-note-scan.png").read_bytes()).decode()
    r = chat(url, key, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
        {"type": "text", "text": SCAN_PROMPT + (HERE / "purchase-order.txt").read_text()}]}], max_tokens=20000)
    return {**r, "grade": grade_scan(r["content"])}


def ask_agreement(url: str, key: str, text: str, t: dict) -> dict:
    qs = "\n".join(f"{i}. {q}" for i, q in enumerate(t["questions"], 1))
    r = chat(url, key, [{"role": "user", "content": text + "\n\n---\nAnswer these questions from the agreement above. One or two sentences each, "
             f"numbered, with the clause number.\n{qs}"}], max_tokens=8000)
    parts = re.split(r"(?m)^\W*[123][.)]", r["content"])[1:]
    ok = [i < len(parts) and all(e in parts[i] for e in exp) and str(c) in parts[i] for i, (exp, c) in enumerate(zip(t["expect"], t["clauses"]))]
    return {**r, "grade": {"right": sum(ok), "of": 3, "each": ok}}


def run_agreement(url: str, key: str) -> dict:
    """Three clauses buried in one long agreement."""
    return ask_agreement(url, key, (HERE / "supply-agreement.txt").read_text(), json.loads((HERE / "truth.json").read_text())["agreement"])


def run_agent(url: str, key: str, max_turns: int = 8, show: bool = True) -> dict:
    """A colleague's message, four tools, and the tool loop on your side."""
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": AGENT_USER}]
    calls, t0, answer = [], time.monotonic(), None
    for _ in range(max_turns):
        r = chat(url, key, messages, tools=TOOLS, max_tokens=8000)
        if not r["tool_calls"]:
            answer = r["content"]
            break
        messages.append({"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"], "tool_calls": r["tool_calls"]})
        for c in r["tool_calls"]:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {"_invalid": c["function"]["arguments"]}
            calls.append({"name": c["function"]["name"], "args": args})
            if show:
                print(f"  -> {c['function']['name']}({json.dumps(args)[:150]})", flush=True)
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": json.dumps(run_tool(c["function"]["name"], args))})
    cr = [c["args"] for c in calls if c["name"] == "claim_credit"]
    rq = [c["args"] for c in calls if c["name"] == "request_missing_items"]
    grade = {"looked_up": {"get_order", "get_agreement_clause"} <= {c["name"] for c in calls},
             "credit": len(cr) == 1 and abs(float(cr[0].get("amount_eur") or 0) - AGENT_CREDIT) < 0.005,
             "missing_items": len(rq) == 1 and rq[0].get("part_number") == "HM-62204" and str(rq[0].get("quantity")) == "2",
             "reply": bool(answer) and "1391.4" in answer.replace(",", "")}
    return {"seconds": round(time.monotonic() - t0, 2), "calls": calls, "content": answer, "grade": {**grade, "all": all(grade.values())}}


STEPS = {"board": run_board, "scan": run_scan, "agreement": run_agreement, "agent": run_agent}


def allow_parallel_requests(base: str, project: str, slug: str, worker_id: str, n: int) -> None:
    """Let the worker hand n requests at once to the engine, so it can batch
    them (an assignment starts with one). Needs the token's assignment:write scope."""
    sdk = {"Authorization": f"Bearer {os.environ['INFERENCEKEY_SDK_TOKEN']}"}
    r = requests.get(f"{base}/api/projects/{project}/workloads", headers=sdk, timeout=30)
    r.raise_for_status()
    items = r.json()
    items = items.get("items", items) if isinstance(items, dict) else items
    w = next(w for w in items if w.get("slug") == slug)
    r = requests.patch(f"{base}/api/projects/{w['project_id']}/assignments/{w['id']}/{worker_id}", headers=sdk, json={"max_in_flight": n}, timeout=30)
    print(f"max_in_flight={n}: HTTP {r.status_code}" + ("" if r.ok else f" {r.text[:200]}"))


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="Hy4.1 flash 220B",
        slug=SLUG,
        model=MODEL,
        backend=Backend.LLAMACPP,
        command=COMMAND,
        task_type="text2text",
        # Pin to your NVIDIA worker. Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND}
    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}", flush=True)

        # 2) Wait until the engine serves (weights download, load).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s", flush=True)

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]
        if PARALLEL > 1:
            allow_parallel_requests(base, ref.project_slug, ref.workload_slug, os.environ["IK_WORKER_ID"], PARALLEL)

        # 3a) One short question through the SDK (ik_live_).
        t1 = time.monotonic()
        out = DataClient.from_env().endpoint(ref.workload_slug).generate_text(
            messages=[{"role": "user", "content": "24 pumps at EUR 61.50 each: what is the total? One short sentence."}], max_tokens=4000)
        print(f"\nshort question ({time.monotonic() - t1:.1f} s): {out.text.strip()[-200:]}", flush=True)

        # 3b) The orders desk: a web page from a CSV, a scan, a long agreement, a request with tools.
        for name in os.environ.get("HY41_STEPS", ",".join(STEPS)).split(","):
            if not (fn := STEPS.get(name)):
                continue
            print(f"\n{name}:", flush=True)
            r = results[name] = fn(url, key)
            print(f"{(r['content'] or '').strip()[:900]}\n[{r['seconds']} s] {json.dumps(r['grade'])}", flush=True)
        (outputs / "answers.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nsaved {outputs / 'answers.json'}")
    except (InferenceKeyError, requests.RequestException) as e:
        print(f"error: {e}", file=sys.stderr)  # never print tokens
        return 1
    finally:
        # 4) Tear down so the reserved GPU is free again, unless you want to
        #    keep calling it (IK_KEEP_ALIVE=1).
        if os.environ.get("IK_KEEP_ALIVE") != "1":
            print(f"deleted={mgmt.delete(SLUG)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
