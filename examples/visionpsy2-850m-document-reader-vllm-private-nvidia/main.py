"""Serve VisionPsy2-850M (Tether AI Research, Apache-2.0) on one small private NVIDIA
card and use it as a document reader: invoices, a receipt and a chart in, a CSV out.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: the same 0.85B model on two stock engines, vLLM with the BF16
weights or llama.cpp with the authors' 4-bit GGUF (VP_ENGINE=llamacpp).

Run:  cp .env.example .env   # fill in real values, export them, then
      python main.py
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

from inferencekey import (
    Backend,
    ExecutionPolicy,
    InferenceKeyError,
    ManagementClient,
    WorkloadSpec,
)

ENGINE = os.environ.get("VP_ENGINE", "vllm")  # vllm | llamacpp
MODEL = os.environ.get("VP_MODEL", "qvac/VisionPsy2-850M" if ENGINE == "vllm" else "qvac/VisionPsy2-850M-GGUF")
REVISION = os.environ.get("VP_REVISION", "f394118eec4441c9a3f3e282402778f550ca8241" if ENGINE == "vllm" else "b5bc085688ccfa7000829ebfdc23dee970940b05")
VLLM_VERSION = os.environ.get("VP_VLLM_VERSION", "0.35.0")
QUANT = os.environ.get("VP_QUANT", "q4_k_m-imat")
TAG = os.environ.get("VP_LLAMACPP_TAG", "b13710")
CONTEXT = int(os.environ.get("VP_CONTEXT", "16384"))
PARALLEL = int(os.environ.get("VP_PARALLEL", "4"))
EXTRA = os.environ.get("VP_EXTRA_ARGS", "")

# The worker adds host and port; do not hard-code --port. Thinking is off on both
# engines: the authors trained and measured the model that way.
NO_THINKING = """'{"enable_thinking": false}'"""
if ENGINE == "vllm":
    COMMAND = (
        f"vllm serve {MODEL} --revision {REVISION} --max-model-len {CONTEXT} --max-num-seqs {PARALLEL} "
        f"--gpu-memory-utilization {os.environ.get('VP_GPU_UTIL', '0.85')} "
        """--limit-mm-per-prompt '{"image": 1, "video": 0}' """
        f"--default-chat-template-kwargs {NO_THINKING}"
    )
else:
    # llama.cpp splits -c between the -np slots, hence the product.
    # -ub: an image is decoded in one micro-batch, so it must hold a full page (about 3,000 tokens here).
    base = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
    COMMAND = (
        f"INFERENCEKEY_LLAMACPP_TAG={TAG} INFERENCEKEY_LLAMACPP_ASSET={os.environ.get('VP_LLAMACPP_ASSET', 'ubuntu-cuda-13.5-x64')} "
        f"llama-server -mu {base}/VisionPsy2-850M-{QUANT}.gguf -mmu {base}/mmproj-VisionPsy2-850M-q8.gguf "
        f"-ngl {os.environ.get('VP_NGL', '99')} -c {CONTEXT * PARALLEL} -np {PARALLEL} -b 4096 -ub 4096 --jinja "
        f"--image-min-tokens 64 --image-max-tokens 16384 --chat-template-kwargs {NO_THINKING}"
    )
if EXTRA:
    COMMAND += " " + EXTRA

SLUG = os.environ.get("VP_SLUG", "visionpsy2-850m")
HERE = Path(__file__).resolve().parent

INVOICE_KEYS = ["supplier", "invoice_number", "invoice_date", "due_date", "po_number", "currency", "subtotal", "vat", "total"]
# Two lines here fix the mistakes we measured with a plainer prompt: who the supplier is (the model
# picked the "Bill to" company), and dates copied as printed (day() converts them, the model may not).
INVOICE_PROMPT = (
    "Read this invoice. Reply with one JSON object and nothing else, with exactly these keys: supplier, invoice_number, "
    "invoice_date, due_date, po_number, currency, subtotal, vat, total. supplier is the company that issued the invoice (its name is in "
    "the largest type at the top), never the company under \"Bill to\". po_number is the customer's order number, printed as "
    "\"Your order\"; use null if it is not printed. Copy the dates exactly as they are printed. currency is the "
    "three-letter code. Write amounts as plain numbers without currency signs or thousands separators."
)
ROWS_PROMPT = (
    "Read the table of line items. Reply with one JSON array and nothing else, one object per row, with the keys description, "
    "quantity, unit_price, amount. Write amounts as plain numbers without thousands separators."
)
RECEIPT_PROMPT = (
    "Read this receipt. Reply with one JSON object and nothing else, with exactly these keys: merchant, date, time, total, "
    "payment_method, items. Copy the date exactly as it is printed. time is HH:MM. payment_method is VISA, "
    "MASTERCARD or CASH. items is the number of products bought, as an integer."
)
SUM_PROMPT = (
    "Add up the Amount column of this invoice step by step and compare your sum with the printed Subtotal. "
    "Finish with one last line that says only ADDS UP or DOES NOT ADD UP."
)


def ask(url: str, key: str, image: Path, prompt: str, max_tokens: int = 1500, **extra) -> dict:
    """One image and one question through the OpenAI-compatible endpoint, timed. The
    image goes first and the temperature is 0, as the authors recommend."""
    mime = "image/png" if image.suffix == ".png" else "image/jpeg"
    data = base64.b64encode(image.read_bytes()).decode()
    body = {"model": "default", "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        {"type": "text", "text": prompt}]}], **extra}
    t0 = time.monotonic()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
    if not r.ok:
        raise requests.HTTPError(f"{r.status_code}: {r.text[:400]}")
    out = r.json()
    return {"text": out["choices"][0]["message"].get("content") or "", "finish_reason": out["choices"][0].get("finish_reason"),
            "usage": out.get("usage") or {}, "seconds": round(time.monotonic() - t0, 2)}


def parse(text: str):
    """The JSON in the answer, or None. The model sometimes writes a bare 1,316.00, which
    is not valid JSON: drop the thousands separators of unquoted numbers first."""
    m = re.search(r"\[.*\]|\{.*\}", text, re.S)
    try:
        return json.loads(re.sub(r"(:\s*)(\d{1,3}(?:,\d{3})+)", lambda n: n[1] + n[2].replace(",", ""), m.group())) if m else None
    except json.JSONDecodeError:
        return None


def number(v) -> float | None:
    m = re.search(r"-?\d[\d,]*\.?\d*", str(v))
    return float(m.group().replace(",", "")) if m else None


def day(v) -> str | None:
    """ISO date from the formats these papers use: the model does not always convert them."""
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(str(v).strip(), f).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def same(key: str, want, got) -> bool:
    if want is None:
        return got in (None, "", "null", "None")
    if key == "currency":
        return {"€": "EUR", "£": "GBP", "$": "USD"}.get(str(got).strip(), got) == want
    if isinstance(want, (int, float)):
        return number(got) is not None and abs(number(got) - want) < 0.005
    if "date" in key:
        return day(got) == want
    return " ".join(str(got).split()).casefold() == str(want).casefold()


def amounts_add_up(invoice: dict) -> bool:
    """subtotal + VAT = total, to the cent. The cheapest way to catch a misread amount:
    in our test it caught €8,584.83 read as 68584.83, the euro sign taken for a 6."""
    a, b, c = (number(invoice.get(k)) for k in ("subtotal", "vat", "total"))
    return None not in (a, b, c) and abs(a + b - c) < 0.015


def grade(want: dict, got) -> dict:
    got = got if isinstance(got, dict) else {}
    wrong = {k: {"printed": v, "read": got.get(k)} for k, v in want.items() if k not in got or not same(k, v, got[k])}
    return {"fields": len(want), "right": len(want) - len(wrong), "wrong": wrong}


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


def read_folder(url: str, key: str) -> dict:
    """Every page in documents/, graded against what is really printed on it."""
    truth = json.loads((HERE / "documents" / "truth.json").read_text())
    results, rows = {}, []
    for name, t in truth.items():
        image = HERE / "documents" / name
        prompt = {"invoice": INVOICE_PROMPT, "receipt": RECEIPT_PROMPT}.get(t["kind"]) or t["question"]
        r = ask(url, key, image, prompt)
        if t["kind"] == "chart":
            ok = number(r["text"]) == t["answer"]
            print(f"{name}: {t['question']} -> {r['text'].strip()} ({'right' if ok else 'wrong'}, {r['seconds']} s)", flush=True)
            results[name] = {**r, "right": ok}
            continue
        got = parse(r["text"])
        g = grade(t["fields"], got)
        print(f"{name}: {g['right']} of {g['fields']} fields right in {r['seconds']} s" + (f"; wrong: {json.dumps(g['wrong'], ensure_ascii=False)}" if g["wrong"] else ""), flush=True)
        results[name] = {**r, "read": got, "grade": g}
        if t["kind"] == "invoice" and isinstance(got, dict):
            rows.append({"file": name, **{k: day(got.get(k)) or got.get(k) if "date" in k else got.get(k) for k in INVOICE_KEYS},
                         "check": "ok" if amounts_add_up(got) else "CHECK BY HAND"})
    with open(HERE / "outputs" / "invoices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["file", *INVOICE_KEYS, "check"])
        w.writeheader()
        w.writerows(rows)
    return results


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name=os.environ.get("VP_NAME", "VisionPsy2-850M" + ("" if ENGINE == "vllm" else " 4-bit")),
        slug=SLUG,
        model=MODEL,
        backend=Backend.VLLM if ENGINE == "vllm" else Backend.LLAMACPP,
        command=COMMAND,
        task_type="text2text",
        # Pin to your NVIDIA worker. Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
        **({"vllm_version": VLLM_VERSION} if ENGINE == "vllm" else {}),
    )
    (HERE / "outputs").mkdir(exist_ok=True)
    results: dict = {"engine": ENGINE, "command": COMMAND}
    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}", flush=True)

        # 2) Wait until the engine serves (first time: engine install and weights download).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s", flush=True)

        # 3) Read the folder.
        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        allow_parallel_requests(base, ref.project_slug, ref.workload_slug, os.environ["IK_WORKER_ID"], PARALLEL)
        results["documents"] = read_folder(url, os.environ["INFERENCEKEY_API_KEY"])
        (HERE / "outputs" / "answers.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print("saved outputs/invoices.csv and outputs/answers.json")
    except (InferenceKeyError, requests.RequestException) as e:
        # Don't print tokens; surface a clean message.
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        # 4) Free the GPU, unless you want to keep calling it (IK_KEEP_ALIVE=1).
        if os.environ.get("IK_KEEP_ALIVE") != "1":
            print(f"deleted={mgmt.delete(SLUG)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
