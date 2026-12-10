"""Search PDF pages, images and videos with **OmniEVIE-4B** on one private NVIDIA GPU, and see where the answer is.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`omnievie`, published with publish.py) because no built-in backend
serves this model, and the calls are retrieval: index documents, then ask.

OmniEVIE-4B (Tencent IMA Product Center and Tencent Youtu Lab, Apache-2.0)
stores every document as at most 128 vectors of 64 int8 numbers (about
9.5 KB) and answers a question with the matching records plus **where** the
match is: a box on the page, or a time span in the video. The script:

  1. indexes a folder (page images .jpg/.png, videos .mp4, text .txt/.md)
     through the endpoint, a few files per request,
  2. saves the compressed vectors to outputs/index.npz (yours to keep: the
     worker's in-memory index is gone when the workload stops),
  3. asks each question and prints the hits with the page box or the video
     span, and draws the box on the page in outputs/,
  4. if `omnievie`, a CPU torch and transformers are installed locally (see README),
     repeats the search on your own CPU from outputs/index.npz.

Turn a PDF into page images first, for example with poppler:
`pdftoppm -r 120 -jpeg report.pdf pages/report`.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py pages/ clips/ -q "Which year does the outlook start?" -q "the crash test dummies"
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("OMNIEVIE_WORKLOAD_SLUG", "omnievie")
BACKEND_SLUG = os.environ.get("OMNIEVIE_BACKEND_SLUG", "omnievie")
OUT_DIR = HERE / "outputs"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv"}
TEXT_EXT = {".txt", ".md"}
REQUEST_BUDGET = 1_450_000  # raw bytes per request: /v1/embeddings takes bodies up to 2 MiB, base64 adds a third


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def call(url: str, key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def collect(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for raw in paths:
        p = Path(raw)
        found = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        files += [x for x in found if x.suffix.lower() in IMAGE_EXT | VIDEO_EXT | TEXT_EXT]
    return files


def batches(files: List[Path]):
    """Group files so each request stays under the body limit (one video per request)."""
    batch: List[Path] = []
    size = 0
    for f in files:
        n = f.stat().st_size
        if f.suffix.lower() in VIDEO_EXT:
            yield [f]
            continue
        if batch and (size + n > REQUEST_BUDGET or len(batch) >= 8):
            yield batch
            batch, size = [], 0
        batch.append(f)
        size += n
    if batch:
        yield batch


def item(f: Path) -> Dict[str, Any]:
    ext = f.suffix.lower()
    if ext in TEXT_EXT:
        return {"id": f.name, "text": f.read_text(errors="replace")}
    kind = "video" if ext in VIDEO_EXT else "image"
    return {"id": f.name, kind: base64.b64encode(f.read_bytes()).decode()}


def draw_box(page: Path, box, out: Path, label: str) -> None:
    from PIL import Image, ImageDraw

    with Image.open(page) as im:
        im = im.convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    d = ImageDraw.Draw(im)
    d.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=(230, 40, 40), width=5)
    d.text((10, 10), label[:90], fill=(230, 40, 40))
    im.save(out, quality=90)


def local_search(npz: Path, questions_vectors: List[Dict[str, Any]]) -> None:
    """Rebuild the same three-stage index from the saved int8 vectors and search on one CPU thread."""
    try:
        import numpy as np
        import torch
        from omnievie.index import ThreeStageIndex
    except ImportError:
        print("local search skipped: install a CPU torch, transformers==5.17.0 and omnievie --no-deps (see README)")
        return
    torch.set_num_threads(1)
    data = np.load(npz, allow_pickle=False)
    index = ThreeStageIndex()
    for doc_id, modality, codes in zip(data["ids"], data["modalities"], data["codes"]):
        k = int((np.abs(codes).sum(axis=1) > 0).sum())
        index.add(str(doc_id), torch.from_numpy(codes[:k].astype(np.float32) / 127.0), str(modality))
    for q in questions_vectors:
        vec = torch.from_numpy(np.frombuffer(base64.b64decode(q["vectors_b64"]), dtype=np.float32).reshape(q["shape"]).copy())
        t = time.perf_counter()
        hits = index.search(vec, weights=torch.tensor(q["weights"]), modality=q.get("target"), topk=3)
        ms = (time.perf_counter() - t) * 1000
        print(f"  local CPU, 1 thread, {len(index)} records: {ms:.1f} ms -> {hits[0][0]} ({hits[0][1]:.2f})")


def main() -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="*", default=[str(HERE / "sample")], help="folders or files to index")
    ap.add_argument("-q", "--question", action="append", default=[], help="a question (repeatable)")
    ap.add_argument("--target", default=None, choices=("image", "video", "text"), help="search one modality only")
    args = ap.parse_args()
    questions = args.question or ["the risk management process drawn as a colored circular diagram",
                                  "table of sky cover contractions: FEW, SCT, BKN, OVC"]

    mgmt = ManagementClient.from_env()
    keys = ("OMNIEVIE_ATTN", "OMNIEVIE_MAX_IMAGE_TOKENS", "OMNIEVIE_VRAM_LIMIT_GIB", "OMNIEVIE_VIDEO_FPS",
            "OMNIEVIE_VIDEO_WINDOWS", "OMNIEVIE_BOX_MAX_AREA")
    config = {"ready_timeout_secs": 2400, "request_timeout_secs": 900,
              "env": {k: os.environ[k] for k in keys if os.environ.get(k)}}
    spec = WorkloadSpec(
        name="OmniEVIE-4B evidence search",
        slug=SLUG,
        model="tencent/OmniEVIE-4B",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        # Must match the backend package; embedding puts it behind /v1/embeddings.
        task_type="embedding",
        worker_id=os.environ["IK_WORKER_ID"],
        config=config,
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    key = os.environ["INFERENCEKEY_API_KEY"]
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker (first start installs torch + flash-attn and downloads 9.1 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=2400)
        print(f"ready after {time.time() - t0:.1f} s")
        url = f"{base}/endpoint/{os.environ['INFERENCEKEY_PROJECT']}/{ref.workload_slug}/v1/embeddings"
        OUT_DIR.mkdir(exist_ok=True)

        files = collect(args.inputs)
        by_name = {f.name: f for f in files}
        ids, mods, codes = [], [], []
        t_index = time.time()
        gpu = 0.0
        for group in batches(files):
            out = call(url, key, {"action": "index", "items": [item(f) for f in group]})
            gpu += out["seconds"]
            for d in out["data"]:
                ids.append(d["id"])
                mods.append(d["modality"])
                codes.append(d["codes_b64"])
            print(f"indexed {out['records']}/{len(files)}: {', '.join(d['id'] for d in out['data'])[:70]} "
                  f"in {out['seconds']} s on the GPU, card peak {out['vram_peak_mib']} MiB")
        print(f"index: {len(ids)} records in {time.time() - t_index:.1f} s ({gpu:.1f} s of GPU time)")
        if ids:
            import numpy as np

            arr = np.zeros((len(ids), 128, 64), dtype=np.int8)
            for i, c in enumerate(codes):
                v = np.frombuffer(base64.b64decode(c), dtype=np.int8).reshape(-1, 64)
                arr[i, : v.shape[0]] = v
            np.savez_compressed(OUT_DIR / "index.npz", ids=np.array(ids), modalities=np.array(mods), codes=arr)
            print(f"saved {OUT_DIR / 'index.npz'} ({arr.shape[0]} records, {sum(len(base64.b64decode(c)) for c in codes)} bytes of vectors)")

        qvecs = []
        for n, question in enumerate(questions):
            t = time.time()
            out = call(url, key, {"action": "search", "query": question, "target": args.target, "top_k": 3,
                                  "localize": True})
            print(f"\nQ: {question}\n  {out['records']} records; query {out['encode_query_seconds']} s on the GPU, "
                  f"search {out['search_ms']} ms on one CPU thread, localize {out['localize_seconds']} s, "
                  f"round trip {time.time() - t:.2f} s")
            for h in out["hits"]:
                where = ""
                if h.get("box"):
                    where = f" box {h['box']}"
                    src = by_name.get(h["id"])
                    if src is not None and src.suffix.lower() in IMAGE_EXT:
                        draw_box(src, h["box"], OUT_DIR / f"q{n + 1}-{src.stem}.jpg", question)
                elif h.get("span_sec"):
                    where = f" span {h['span_sec'][0]:.0f}-{h['span_sec'][1]:.0f} s (peak {h['peak_sec']:.0f} s)"
                print(f"  {h['rank']}. {h['id']} ({h['modality']}, {h['score']}){where}")
            qv = call(url, key, {"action": "query_vectors", "query": question, "target": args.target or "image"})
            qv["target"] = args.target
            qvecs.append(qv)
        if ids:
            print("\nsame questions on your own CPU:")
            local_search(OUT_DIR / "index.npz", qvecs)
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
