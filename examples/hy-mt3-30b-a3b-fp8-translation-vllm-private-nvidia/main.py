"""Serve Tencent's Hy-MT3-30B-A3B translation model (official FP8 build) with the
stock vLLM backend on one private 48 GB NVIDIA GPU, and use it the way a game
studio would: translate a JSON string table without breaking its placeholders,
follow a glossary, and push a batch of strings through in parallel.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: a dedicated translation model (no system prompt, no thinking)
driven by its authors' own prompt templates, with the assignment opened to
several requests at once so vLLM can batch them.

Hy-MT3-30B-A3B: a 30B-total, 3B-active mixture-of-experts (48 layers, 128
routed experts, 8 per token, 1 shared) that translates between 102 languages,
Apache-2.0. The FP8 build is 30.6 GB.

Run:  cp .env.example .env   # fill in real values, then
      python main.py
"""

from __future__ import annotations

import concurrent.futures as cf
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

MODEL = "tencent/Hy-MT3-30B-A3B-FP8"
REVISION = "2f9b56b50b9e0697853a625db6766219493fb96d"
CONTEXT = int(os.environ.get("HYMT3_CONTEXT", "8192"))
GPU_UTIL = os.environ.get("HYMT3_GPU_UTIL", "0.92")
MAX_SEQS = int(os.environ.get("HYMT3_MAX_SEQS", "32"))
PARALLEL = int(os.environ.get("HYMT3_PARALLEL", "16"))

# vLLM launch command, run verbatim by the `vllm` backend (the worker injects
# host and port; do not hard-code --port). It is the model card's command for
# one GPU plus:
#   --max-model-len 8192     -> the card's max_context.
#   --gpu-memory-utilization -> weights (about 28.6 GiB) + KV cache on a 48 GB card.
#   --max-num-seqs           -> how many strings vLLM batches at once.
COMMAND = (
    f"vllm serve {MODEL} --revision {REVISION} --tensor-parallel-size 1 "
    f"--max-model-len {CONTEXT} --gpu-memory-utilization {GPU_UTIL} --max-num-seqs {MAX_SEQS}"
)
if os.environ.get("HYMT3_EXTRA_ARGS"):
    COMMAND += " " + os.environ["HYMT3_EXTRA_ARGS"]

# vLLM has served this architecture (hy_v3) since 0.32; 0.34.0 is the release
# this example was measured with. The worker pip-installs it.
VLLM_VERSION = "0.34.0"

SLUG = "hy-mt3-30b"
HERE = Path(__file__).resolve().parent

# The authors' sampling for the 30B-A3B model (model card). No system prompt.
SAMPLING = {"temperature": 0.7, "top_p": 1.0}

# The authors' prompt templates (model card, "Translation Task Instruction Examples").
DEFAULT = ("Translate the following text into {lang}. Note that you should only output the translated "
           "result without any additional explanation:\n\n{src}")
TERMS = ("Reference the following translations:\n{terms}\n\nTranslate the following text into {lang}. Note "
         "that you must ONLY output the translated result without any additional explanation:\n\n{src}")
STRUCTURED = ("### Task\nTranslate the user-facing text within the following JSON data into {lang}.\n\n"
              "### Strict Rules\n1. Structure Preservation: You MUST preserve the original JSON data structure, "
              "nesting, hierarchy, and indentation exactly as they are.\n2. Selective Translation: Translate ONLY "
              "the visible, user-facing text content/values.\n3. Strict Non-Translation: NEVER translate or alter "
              "code tags, keys, properties, object names, or variable placeholders. Leave them exactly in their "
              "original English/code form.\n\n### Source Data\n{src}")

# What a localization pipeline must not break: {vars}, ${vars}, printf, [tokens], <tags>.
PLACEHOLDER = re.compile(r"\{[a-z_]+\}|\$\{[a-z_]+\}|%[ds]|\[[A-Za-z_:]+\]|</?[a-z]+(?:=[^>]*)?>")

GLOSSARY = [("Ember Shard", "Fragmento de Brasa"), ("Tidewardens", "Guardamareas"),
            ("Tidewarden Cloak", "Capa de Guardamareas")]


def translate(url: str, key: str, prompt: str, max_tokens: int = 2048) -> dict:
    """One call to the OpenAI-compatible endpoint, with its timing and usage."""
    t0 = time.monotonic()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, timeout=600,
                      json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens, **SAMPLING})
    r.raise_for_status()
    body = r.json()
    return {"text": body["choices"][0]["message"]["content"].strip(), "seconds": round(time.monotonic() - t0, 2),
            "usage": body.get("usage", {})}


def check_table(src: dict, text: str) -> dict:
    """Valid JSON, same keys, and the same placeholders in every value."""
    text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", text.strip())
    try:
        out = json.loads(text)
    except json.JSONDecodeError as e:
        return {"valid_json": False, "error": str(e)}
    bad = [k for k, v in src.items() if sorted(PLACEHOLDER.findall(v)) != sorted(PLACEHOLDER.findall(str(out.get(k))))]
    return {"valid_json": True, "same_keys": list(out) == list(src), "placeholders_ok": len(src) - len(bad),
            "of": len(src), "broken": bad}


def allow_parallel_requests(base: str, project: str, slug: str, worker_id: str, n: int) -> None:
    """Let the worker hand n requests of this workload to vLLM at once, so it can
    batch them (the assignment starts with fewer). Needs the SDK token's
    assignment:write scope."""
    sdk = {"Authorization": f"Bearer {os.environ['INFERENCEKEY_SDK_TOKEN']}"}
    r = requests.get(f"{base}/api/projects/{project}/workloads", headers=sdk, timeout=30)
    r.raise_for_status()
    items = r.json()
    items = items.get("items", items) if isinstance(items, dict) else items
    w = next(w for w in items if w.get("slug") == slug)
    r = requests.patch(f"{base}/api/projects/{w['project_id']}/assignments/{w['id']}/{worker_id}",
                       headers=sdk, json={"max_in_flight": n}, timeout=30)
    print(f"max_in_flight={n}: HTTP {r.status_code}" + ("" if r.ok else f" {r.text[:200]}"))


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="Hy-MT3-30B-A3B (FP8, vLLM)",
        slug=SLUG,
        model=MODEL,
        backend=Backend.VLLM,
        command=COMMAND,
        vllm_version=VLLM_VERSION,
        task_type="text2text",
        # Pin to your NVIDIA worker (48 GB). Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    results: dict = {"command": COMMAND}
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")

    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")

        # 2) Wait until vLLM serves (weights download, load, CUDA graphs).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")
        allow_parallel_requests(base, ref.project_slug, ref.workload_slug, os.environ["IK_WORKER_ID"], PARALLEL)

        # 3a) The model card's own example, through the SDK (ik_live_).
        ep = DataClient.from_env().endpoint(ref.workload_slug)
        t1 = time.monotonic()
        out = ep.generate_text(
            messages=[{"role": "user", "content": "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好。"}],
            max_tokens=256, temperature=0.7,
        )
        print(f"\ncard example ({time.monotonic() - t1:.1f} s): {out.text.strip()}")
        results["card_example"] = out.text.strip()

        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]
        table = json.loads((HERE / "strings.en.json").read_text())
        lang = os.environ.get("HYMT3_TARGET", "Spanish")

        # 3b) A whole string table in one request, with the authors' structured-data template.
        r = translate(url, key, STRUCTURED.format(lang=lang, src=json.dumps(table, ensure_ascii=False, indent=2)))
        r["check"] = check_table(table, r["text"])
        print(f"\nstring table -> {lang} ({r['seconds']} s, {r['usage'].get('completion_tokens')} tokens): "
              f"{json.dumps(r['check'])}\n{r['text']}")
        results["string_table"] = r

        # 3c) The same quest text with and without a glossary.
        quest = ("Bring the Ember Shard to Captain Ilsa before nightfall. The Tidewardens are watching. "
                 "Reward: 1x Tidewarden Cloak.")
        terms = "\n".join(f"{a} translates to {b}" for a, b in GLOSSARY)
        r = translate(url, key, TERMS.format(terms=terms, lang="Spanish", src=quest), 512)
        r["terms_used"] = {b: b in r["text"] for _, b in GLOSSARY}
        print(f"\nwith glossary ({r['seconds']} s): {r['text']}\n  terms used: {r['terms_used']}")
        results["glossary"] = r

        # 3d) A batch: every string, one request each, PARALLEL at a time.
        jobs = [(k, v, code) for code in ("German", "Japanese", "Basque", "Swahili") for k, v in table.items()]
        t2 = time.monotonic()
        with cf.ThreadPoolExecutor(PARALLEL) as ex:
            batch = list(ex.map(lambda j: (j, translate(url, key, DEFAULT.format(lang=j[2], src=j[1]), 256)), jobs))
        wall = time.monotonic() - t2
        kept = sum(sorted(PLACEHOLDER.findall(j[1])) == sorted(PLACEHOLDER.findall(r["text"])) for j, r in batch)
        tokens = sum(r["usage"].get("completion_tokens", 0) for _, r in batch)
        print(f"\nbatch: {len(jobs)} strings in {wall:.1f} s ({len(jobs) / wall:.1f} strings/s, "
              f"{tokens / wall:.0f} tokens/s), placeholders kept in {kept}/{len(jobs)}")
        results["batch"] = {"strings": len(jobs), "wall_s": round(wall, 2), "tokens": tokens, "placeholders_kept": kept,
                            "items": [{"key": j[0], "lang": j[2], **r} for j, r in batch]}

        (outputs / "answers.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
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
