"""Upscale images with **Kandinsky ImageSR 2.0** on one private NVIDIA GPU, through a custom backend.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`kandinsky-imagesr`, published with publish.py) because no built-in
backend serves this model, and the payload is an IMAGE in and an image out.

Kandinsky ImageSR 2.0 is a one-step diffusion upscaler: one model does x1
(enhance at the same size), x2 and x4, on 1024-pixel tiles. `creativity`
(0 to 8, default 4) sets how much it may redraw. The script runs three calls
on the same input to show the trade-off:

  1. x4, creativity 4 (the authors' default),
  2. x4, creativity 0 (keeps fine text and edges closest to the input),
  3. x1, creativity 4 (enhance without changing the size).

Input: your own image (`python main.py photo.jpg`, JPEG up to about 2 MB and
2048 x 2048) or, with no argument, `sample-input.jpg` (a public-domain NASA
photo, see README). Outputs land in `outputs/`.

Transport: the backend sits behind the OpenAI images route
(`/v1/images/generations`); the JSON body carries the input image as base64
and the answer is the OpenAI images shape plus timings.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py [image.jpg]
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
SLUG = os.environ.get("KSR_WORKLOAD_SLUG", "kandinsky-imagesr")
BACKEND_SLUG = os.environ.get("KSR_BACKEND_SLUG", "kandinsky-imagesr")
OUT_DIR = HERE / "outputs"

RUNS = [
    {"name": "x4-c4", "upscale_factor": 4, "creativity": 4},
    {"name": "x4-c0", "upscale_factor": 4, "creativity": 0},
    {"name": "x1-c4", "upscale_factor": 1, "creativity": 4},
]


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def upscale(url: str, key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def main() -> int:
    _load_dotenv()
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sample-input.jpg"
    image_b64 = base64.b64encode(src.read_bytes()).decode()

    mgmt = ManagementClient.from_env()
    # Reaches the backend as env vars, plus how long the worker waits for
    # setup() (venv with torch + 8.1 GB of weights + one warm-up tile) and for one image.
    keys = ("KSR_TRANSFORMER", "KSR_OFFLOAD", "KSR_VRAM_LIMIT_GIB", "KSR_COMPILE_VAE_DECODER", "KSR_WARMUP",
            "PYTORCH_CUDA_ALLOC_CONF")
    backend_env = {k: os.environ[k] for k in keys if os.environ.get(k)}
    config = {"ready_timeout_secs": 2400, "request_timeout_secs": 900, "env": backend_env}
    spec = WorkloadSpec(
        name="Kandinsky ImageSR 2.0 upscaler",
        slug=SLUG,
        model="kandinskylab/Kandinsky-ImageSR-2.0",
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
        print("waiting for the worker to become ready (first start installs torch and downloads 8.1 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=2400)
        print(f"ready after {time.time() - t0:.1f} s")

        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/images/generations"
        OUT_DIR.mkdir(exist_ok=True)
        for run in RUNS:
            body = {"image": image_b64, "upscale_factor": run["upscale_factor"], "creativity": run["creativity"]}
            t = time.time()
            out = upscale(url, key, body)
            ext = "jpg" if out["output_format"] == "jpeg" else out["output_format"]
            path = OUT_DIR / f"{src.stem}-{run['name']}.{ext}"
            path.write_bytes(base64.b64decode(out["data"][0]["b64_json"]))
            note = ""
            if out["returned_width"] != out["width"]:
                note = f" (preview {out['returned_width']}x{out['returned_height']}: the full image is too big to return)"
            print(
                f"{run['name']}: {out['input_width']}x{out['input_height']} -> {out['width']}x{out['height']} "
                f"in {out['seconds']} s ({out['tiles']} tiles), card peak {out['vram_peak_mib']} MiB, "
                f"{out['output_format']} q{out['output_quality']}, round trip {time.time() - t:.1f} s -> {path.name}{note}"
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
