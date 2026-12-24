"""Serve Ling-3.2-air (124B MoE, 5.5B active) on ONE private 96 GB NVIDIA card
with the stock vLLM backend, and put it to work on a property manager's lease desk.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: a model whose own recipe asks for four large GPUs, served from
one card with a community 4-bit (NVFP4) build of its experts.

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

VARIANT = os.environ.get("LING_VARIANT", "nvfp4")  # nvfp4 (96 GB card, vLLM) | gguf (smaller cards, llama.cpp)
CONTEXT = int(os.environ.get("LING_CONTEXT", "32768"))
EXTRA = os.environ.get("LING_EXTRA_ARGS", "")
PARALLEL = int(os.environ.get("LING_PARALLEL", "32" if VARIANT == "nvfp4" else "1"))

if VARIANT == "nvfp4":
    MODEL = "primitive-ai/Ling-3.2-air-NVFP4A16"
    REVISION = "3a78e58506316b5b9b7d06037910c3f4abdd291f"
    # The vLLM nightly the model card names. It is not on PyPI: run
    # prepare_worker.sh once on the worker host first.
    VLLM_VERSION = "0.33.0rc1.dev806+ga2bcb5657"
    BACKEND = Backend.VLLM
    # The model card's command plus --max-num-seqs. The worker adds host and port;
    # do not hard-code --port. Without the cap, vLLM defaults to 1,024 sequences on
    # a card this size, but each one needs its own linear-attention state block and
    # only 632 fit, so the engine stops at start-up.
    COMMAND = (
        f"vllm serve {MODEL} --revision {REVISION} --trust-remote-code "
        f"--max-model-len {CONTEXT} --gpu-memory-utilization {os.environ.get('LING_GPU_UTIL', '0.92')} "
        f"--max-num-seqs {max(PARALLEL, 64)} "
        "--reasoning-parser ling3 --enable-auto-tool-choice --tool-call-parser ling3"
    )
else:
    MODEL = "bartowski/Ling-3.2-air-GGUF"
    QUANT = os.environ.get("LING_QUANT", "IQ2_XXS")
    VLLM_VERSION = None
    BACKEND = Backend.LLAMACPP
    # LING_EXTRA_ARGS="--n-cpu-moe 25" keeps the experts of the first 25 layers
    # in system RAM, for cards with less than 48 GB.
    COMMAND = (
        f"INFERENCEKEY_LLAMACPP_TAG={os.environ.get('LING_LLAMACPP_TAG', 'b13683')} INFERENCEKEY_LLAMACPP_ASSET=ubuntu-cuda-13.5-x64 "
        f"llama-server -hf {MODEL}:{QUANT} --alias ling-3.2-air -ngl 999 -fa on -c {CONTEXT} -np {PARALLEL} "
        "--jinja --temp 1.0 --top-p 0.95 --top-k 20"
    )
if EXTRA:
    COMMAND += " " + EXTRA

SLUG = os.environ.get("LING_SLUG", "ling-3-2-air" if VARIANT == "nvfp4" else "ling-3-2-air-gguf")
HERE = Path(__file__).resolve().parent
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # inclusionAI's recommended settings

ROLL_PROMPT = (
    "The image is a scan of our rent roll. Below are extracts of the ten signed leases. The lease always wins. "
    "Compare every unit on monthly rent, deposit, index cap and lease end date, and find every place where the scan "
    "differs from the lease. Also add up the monthly rent column exactly as printed on the scan.\n"
    'Reply with one JSON object and nothing else: {"mismatches": [{"unit": "", "field": '
    '"monthly_rent|deposit|index_cap|lease_end", "on_scan": "", "in_lease": ""}], "total_monthly_rent_on_scan": 0}\n\n'
)
AGENT_SYSTEM = (
    "You are the lease desk assistant of Corvane Properties. Today is 23 December 2026. Use the tools to look things up "
    "and to act. Follow the lease exactly, never guess an amount. When everything is done, write a short, friendly reply "
    "to the tenant in plain English that says what you did."
)
AGENT_USER = (
    "Hi, this is Dana from Copper Kettle Cafe, unit 4B, Harbour Court. Our central heating has been out for a whole week and nobody "
    "has come. We are freezing and customers are leaving. Can you get it fixed, and do we get something off the rent?"
)
TOOLS = [
    {"type": "function", "function": {"name": "get_lease_terms", "description": "Key terms of the signed lease of one unit",
     "parameters": {"type": "object", "properties": {"unit": {"type": "string"}}, "required": ["unit"]}}},
    {"type": "function", "function": {"name": "get_maintenance_log", "description": "Maintenance reports and visits of one unit",
     "parameters": {"type": "object", "properties": {"unit": {"type": "string"}}, "required": ["unit"]}}},
    {"type": "function", "function": {"name": "create_work_order", "description": "Send a contractor to a unit",
     "parameters": {"type": "object", "properties": {"unit": {"type": "string"}, "trade": {"type": "string", "enum": ["heating", "plumbing", "electrical", "general"]},
                    "priority": {"type": "string", "enum": ["emergency", "normal", "low"]}, "description": {"type": "string"}},
                    "required": ["unit", "trade", "priority", "description"]}}},
    {"type": "function", "function": {"name": "issue_rent_credit", "description": "Credit an amount in EUR against the unit's next monthly rent",
     "parameters": {"type": "object", "properties": {"unit": {"type": "string"}, "amount_eur": {"type": "number"}, "reason": {"type": "string"}},
                    "required": ["unit", "amount_eur", "reason"]}}},
]
AGENT_CREDIT = 177.20  # 7 full days, 4 beyond the third day, 4 x 2 % of EUR 2,215.00


def run_tool(name: str, args: dict) -> dict:
    """Your systems answer here. Canned data so the example runs anywhere."""
    if name == "get_lease_terms":
        return {"unit": "4B", "tenant": "Copper Kettle Cafe", "monthly_rent_eur": 2215.00,
                "loss_of_heating": "If the central heating fails for reasons outside the Tenant's control, the monthly rent is reduced by 2 percent "
                                   "for each full day of failure after the third day, up to 40 percent of that month's rent."}
    if name == "get_maintenance_log":
        return {"unit": "4B", "entries": [
            {"date": "2026-12-16", "type": "report", "text": "Tenant reports central heating down since this morning, 09:00. Boiler shared with 4A shows error E7."},
            {"date": "2026-12-18", "type": "visit", "text": "Contractor visit cancelled by the contractor. Not rebooked."},
            {"date": "2026-12-23", "type": "check", "text": "09:00: building manager confirms heating still off, 7 full days. Cause: boiler control board, not the tenant."}]}
    if name == "create_work_order":
        return {"work_order": "WO-7741", "status": "booked", "visit": "2026-12-23 15:00"}
    if name == "issue_rent_credit":
        return {"credit_note": "CN-0392", "amount_eur": args.get("amount_eur"), "applied_to": "January 2027 rent"}
    return {"error": f"unknown tool {name}"}


def chat(url: str, key: str, messages: list, **extra) -> dict:
    """One streamed call to the OpenAI-compatible endpoint, timed."""
    body = {"model": "default", "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **SAMPLING, **extra}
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


def grade_roll(text: str) -> dict:
    truth = json.loads((HERE / "truth.json").read_text())
    m = re.search(r"\{.*\}", text, re.S)
    try:
        got = json.loads(m.group()) if m else {}
    except json.JSONDecodeError:
        got = {}
    want = {(x["unit"], x["field"]): x for x in truth["mismatches"]}
    found = {(str(x.get("unit")), str(x.get("field"))): x for x in got.get("mismatches", []) if isinstance(x, dict)}
    def same(a, b):
        return str(a).strip() == str(b).strip() if "/" in str(a) else num(a) == num(b)
    right = [k for k in want if k in found and same(want[k]["on_scan"], found[k].get("on_scan")) and same(want[k]["in_lease"], found[k].get("in_lease"))]
    return {"planted": len(want), "right": len(right), "false_alarms": sorted("/".join(k) for k in found if k not in want),
            "missed": sorted("/".join(k) for k in want if k not in right),
            "total_right": num(got.get("total_monthly_rent_on_scan")) == truth["total_monthly_rent_on_scan"], "total": got.get("total_monthly_rent_on_scan"), "parsed": bool(got)}


def run_roll(url: str, key: str) -> dict:
    """Scanned table against ten lease extracts."""
    img = base64.b64encode((HERE / "rent-roll-scan.png").read_bytes()).decode()
    r = chat(url, key, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
        {"type": "text", "text": ROLL_PROMPT + (HERE / "lease-extracts.txt").read_text()}]}], max_tokens=20000)
    return {**r, "grade": grade_roll(r["content"])}


def run_lease(url: str, key: str) -> dict:
    """Three clauses buried in one long lease."""
    t = json.loads((HERE / "truth.json").read_text())["long_lease"]
    qs = "\n".join(f"{i}. {q}" for i, q in enumerate(t["questions"], 1))
    r = chat(url, key, [{"role": "user", "content": (HERE / "long-lease.txt").read_text() +
             f"\n\n---\nAnswer these questions from the lease above. One or two sentences each, with the clause number.\n{qs}"}], max_tokens=8000)
    parts = re.split(r"(?m)^\W*[123][.)]", r["content"])[1:]
    ok = [i < len(parts) and all(e in parts[i] for e in exp) and str(c) in parts[i] for i, (exp, c) in enumerate(zip(t["expect"], t["clauses"]))]
    return {**r, "grade": {"right": sum(ok), "of": 3, "each": ok}}


def run_agent(url: str, key: str, max_turns: int = 8, show: bool = True) -> dict:
    """A tenant's message, four tools, and the tool loop on your side."""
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
    wo = [c["args"] for c in calls if c["name"] == "create_work_order"]
    cr = [c["args"] for c in calls if c["name"] == "issue_rent_credit"]
    grade = {"looked_up": {"get_lease_terms", "get_maintenance_log"} <= {c["name"] for c in calls},
             "work_order": len(wo) == 1 and wo[0].get("trade") == "heating" and wo[0].get("priority") == "emergency",
             "credit": len(cr) == 1 and abs(float(cr[0].get("amount_eur") or 0) - AGENT_CREDIT) < 0.005,
             "reply": bool(answer) and "177.2" in answer}
    return {"seconds": round(time.monotonic() - t0, 2), "calls": calls, "content": answer, "grade": {**grade, "all": all(grade.values())}}


STEPS = {"roll": run_roll, "lease": run_lease, "agent": run_agent}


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
    pins = {"vllm_version": VLLM_VERSION} if VLLM_VERSION else {}
    spec = WorkloadSpec(
        name="Ling-3.2-air 124B" + ("" if VARIANT == "nvfp4" else " (2-bit GGUF)"),
        slug=SLUG,
        model=MODEL,
        backend=BACKEND,
        command=COMMAND,
        task_type="text2text",
        # Pin to your NVIDIA worker. Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
        **pins,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND}
    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}", flush=True)

        # 2) Wait until the engine serves (weights download, load, kernels).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s", flush=True)

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]
        allow_parallel_requests(base, ref.project_slug, ref.workload_slug, os.environ["IK_WORKER_ID"], PARALLEL)

        # 3a) One short question through the SDK (ik_live_).
        t1 = time.monotonic()
        out = DataClient.from_env().endpoint(ref.workload_slug).generate_text(
            messages=[{"role": "user", "content": "A rent of EUR 2,215 rises 2 percent. What is the new rent? One short sentence."}], max_tokens=4000)
        print(f"\nshort question ({time.monotonic() - t1:.1f} s): {out.text.strip()[-200:]}", flush=True)

        # 3b) The lease desk: scanned table, long lease, tenant request.
        for name in os.environ.get("LING_STEPS", ",".join(STEPS)).split(","):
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
