"""Turn a grey-box video into a finished one with **PixRenderer** on one private NVIDIA GPU, through a custom backend.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
with a **custom Python backend** (`pixrenderer`, published with publish.py)
because no built-in backend serves this model. The script sends a "structure"
video (grey boxes, depth, coloured masks, lines, skeletons...) and a prompt,
and writes the finished 1280 x 704 video.

With no argument it renders `flat-greybox.mp4`, a 6-second walk through a flat
we built from boxes, with the look described in `flat-prompt.txt`.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py [--structure boxes.mp4 --prompt-file look.txt]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("PIXR_WORKLOAD_SLUG", "pixrenderer")
BACKEND_SLUG = os.environ.get("PIXR_BACKEND_SLUG", "pixrenderer")
OUT_DIR = HERE / "outputs"


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _post(url: str, key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=330)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def render(url: str, key: str, body: Dict[str, Any], out: Path) -> Dict[str, Any]:
    """Start one clip, poll until it is done, fetch every part of the MP4 and check it."""
    t = time.time()
    answer = _post(url, key, body)
    while answer.get("status") == "running":
        print(f"  still rendering ({answer['elapsed_s']:.0f} s)...")
        answer = _post(url, key, {"clip_id": answer["clip_id"]})
    if answer.get("status") != "done":
        raise RuntimeError(f"clip {answer.get('clip_id')} failed: {answer.get('error')}")
    parts = [base64.b64decode(answer["mp4_b64"])]
    for n in range(1, answer["parts"]):
        parts.append(base64.b64decode(_post(url, key, {"clip_id": answer["clip_id"], "part": n})["mp4_b64"]))
    mp4 = b"".join(parts)
    if hashlib.sha256(mp4).hexdigest() != answer["mp4_sha256"]:
        raise RuntimeError("the MP4 arrived corrupted (SHA-256 mismatch)")
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(mp4)
    meta = {k: v for k, v in answer.items() if k not in ("mp4_b64", "data")}
    meta["round_trip_s"] = round(time.time() - t, 2)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(
        f"{out.name}: {meta['frames']} frames ({meta['seconds_of_video']} s of video) in {meta['render_s']} s, "
        f"{meta['fps']} frames per second; prompt {meta['text_s']} s, first block {meta['first_block_s']} s, "
        f"later blocks {meta['block_s']} s; card peak {meta['card_peak_mib']} MiB; round trip {meta['round_trip_s']} s"
    )
    return meta


def main() -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structure", default=str(HERE / "flat-greybox.mp4"), help="the structure video (MP4, under about 1.4 MB)")
    ap.add_argument("--prompt-file", default=str(HERE / "flat-prompt.txt"), help="one paragraph that describes the finished video")
    ap.add_argument("--first-frame", help="an image of frame 0 as it should look")
    ap.add_argument("--reference-image", help="an image with the look, not a frame of the video")
    ap.add_argument("--example", help="one of the authors' own inputs instead, for example coast/morning or walk/bear")
    ap.add_argument("--strength", type=float, default=1.0, help="how strictly to follow the structure, 0.25 to 1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="three steps instead of four, and a shorter memory")
    ap.add_argument("--max-frames", type=int, help="render only the start")
    ap.add_argument("--name", default="finished", help="name of the output file")
    a = ap.parse_args()

    body: Dict[str, Any] = {"strength": a.strength, "seed": a.seed, "fast": a.fast}
    if a.max_frames:
        body["max_frames"] = a.max_frames
    if a.example:
        body["example"] = a.example
    else:
        # Request bodies are limited to 2 MB and base64 adds a third. Flat grey video compresses well.
        body["structure_b64"] = base64.b64encode(Path(a.structure).read_bytes()).decode("ascii")
        body["prompt"] = Path(a.prompt_file).read_text(encoding="utf-8").strip()
    for name in ("first_frame", "reference_image"):
        if getattr(a, name):
            body[f"{name}_b64"] = base64.b64encode(Path(getattr(a, name)).read_bytes()).decode("ascii")

    mgmt = ManagementClient.from_env()
    # These reach the backend as environment variables.
    keys = ("PIXR_LOW_VRAM", "PIXR_INT8", "PIXR_VRAM_LIMIT_GIB", "PYTORCH_CUDA_ALLOC_CONF")
    spec = WorkloadSpec(
        name="PixRenderer grey box to video",
        slug=SLUG,
        model="Enderfga/PixRenderer",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        # Must match the backend package; text2image puts it behind /v1/images/generations.
        task_type="text2image",
        worker_id=os.environ["IK_WORKER_ID"],
        # The first start installs PyTorch and downloads about 22 GB of weights.
        config={
            "ready_timeout_secs": 3600,
            "request_timeout_secs": 330,
            "env": {k: os.environ[k] for k in keys if os.environ.get(k)},
        },
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    project = os.environ["INFERENCEKEY_PROJECT"]
    key = os.environ["INFERENCEKEY_API_KEY"]
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker to become ready (the first start downloads about 22 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")
        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/images/generations"
        render(url, key, body, OUT_DIR / f"{a.name}.mp4")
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
