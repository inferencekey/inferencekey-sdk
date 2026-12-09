"""Remove backgrounds from images and video with **BEN3** on one private NVIDIA GPU, through a custom backend.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`ben3`, published with publish.py) because no built-in backend
serves this model, and the payload is an image (or a short video) in and a
transparent cutout out.

BEN3 (BackgroundErase / Prama LLC, MIT) is a 465 MB foreground segmentation
model. For every image it proposes three candidate masks and keeps the one
its classifier trusts most. The script:

  1. cuts out every image you pass (RGBA PNG) and saves the alpha mask too,
  2. for the first image, also asks for the three candidate masks and the
     classifier scores,
  3. with `--video clip.mp4`, returns a transparent VP9 WebM of the clip.

Input: your own images (`python main.py photo.jpg [more.jpg ...]`, about
1.5 MB each at most) or, with no argument, `sample-input.jpg` (an image we
generated for this example). Outputs land in `outputs/`.

Transport: the backend sits behind the OpenAI images route
(`/v1/images/generations`); the JSON body carries the input as base64 and
the answer is the OpenAI images shape plus timings.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py [image.jpg ...] [--video clip.mp4]
"""

from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("BEN3_WORKLOAD_SLUG", "ben3")
BACKEND_SLUG = os.environ.get("BEN3_BACKEND_SLUG", "ben3")
OUT_DIR = HERE / "outputs"


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def call(url: str, key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def save(item: Dict[str, Any], stem: str) -> Path:
    ext = {"jpeg": "jpg"}.get(item["output_format"], item["output_format"])
    path = OUT_DIR / f"{stem}.{ext}"
    path.write_bytes(base64.b64decode(item["b64_json"]))
    return path


def main() -> int:
    _load_dotenv()
    args = sys.argv[1:]
    video = None
    if "--video" in args:
        i = args.index("--video")
        video = Path(args[i + 1])
        args = args[:i] + args[i + 2:]
    images = [Path(a) for a in args] or [HERE / "sample-input.jpg"]

    mgmt = ManagementClient.from_env()
    # Reaches the backend as env vars, plus how long the worker waits for
    # setup() (venv with torch + 465 MB of weights + one warm-up image) and for one call.
    keys = ("BEN3_DEVICE", "BEN3_FP16", "BEN3_IMAGE_SIZE", "BEN3_COMPILE", "BEN3_VRAM_LIMIT_GIB", "BEN3_VIDEO_BATCH")
    backend_env = {k: os.environ[k] for k in keys if os.environ.get(k)}
    config = {"ready_timeout_secs": 1800, "request_timeout_secs": 600, "env": backend_env}
    spec = WorkloadSpec(
        name="BEN3 background removal",
        slug=SLUG,
        model="PramaLLC/BEN3",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        # Must match the backend package; text2image puts it behind /v1/images/generations.
        task_type="text2image",
        worker_id=os.environ["IK_WORKER_ID"],
        config=config,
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
        print("waiting for the worker to become ready (first start installs torch and downloads 465 MB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=1800)
        print(f"ready after {time.time() - t0:.1f} s")

        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/images/generations"
        OUT_DIR.mkdir(exist_ok=True)
        for n, src in enumerate(images):
            body: Dict[str, Any] = {"image": base64.b64encode(src.read_bytes()).decode(), "return_mask": True}
            if n == 0:
                body["hypotheses"] = True
            t = time.time()
            out = call(url, key, body)
            saved = []
            for item in out["data"]:
                suffix = item["kind"] if item["kind"] != "hypothesis" else f"hypothesis-{item['index']}"
                saved.append(save(item, f"{src.stem}-{suffix}").name)
            line = (
                f"{src.name}: {out['input_width']}x{out['input_height']} in {out['seconds']} s on the GPU, "
                f"card peak {out['vram_peak_mib']} MiB, round trip {time.time() - t:.2f} s -> {', '.join(saved)}"
            )
            if out.get("scores"):
                line += f"; candidate scores {out['scores']}, chose {out['chosen']}"
            print(line)
        if video:
            t = time.time()
            out = call(url, key, {"video": base64.b64encode(video.read_bytes()).decode(), "video_output": "webm"})
            path = save(out["data"][0], f"{video.stem}-foreground")
            print(
                f"{video.name}: {out['frames']} frames {out['input_width']}x{out['input_height']} in {out['seconds']} s "
                f"({out['frames_per_second']} frames/s), card peak {out['vram_peak_mib']} MiB, "
                f"round trip {time.time() - t:.1f} s -> {path.name} ({out['bytes']} bytes)"
            )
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
