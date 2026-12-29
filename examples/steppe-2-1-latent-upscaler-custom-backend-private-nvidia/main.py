"""Enlarge a cutout or a photo with **Steppe 2.1** on one private NVIDIA GPU, through a custom backend.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
with a **custom Python backend** (`steppe-upscaler`, published with publish.py)
because no built-in backend serves this model. Steppe doubles an image per pass
in latent space, in one step, and keeps transparency.

The script enlarges one image 4x with the three sizes of the model (500M, 100M
and 20M) and prints where the time goes. Input: your own file
(`python main.py cutout.png`) or, with no argument, `sample-input.png` (a
512 x 640 transparent product cutout we drew, not a real product).

You can also send the latent of an image generator instead of a file: see
"Send a latent" in the README.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py [image]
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
SLUG = os.environ.get("STEPPE_WORKLOAD_SLUG", "steppe-upscaler")
BACKEND_SLUG = os.environ.get("STEPPE_BACKEND_SLUG", "steppe-upscaler")
OUT_DIR = HERE / "outputs"


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def upscale(url: str, key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def main() -> int:
    _load_dotenv()
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sample-input.png"
    image_b64 = base64.b64encode(src.read_bytes()).decode()

    mgmt = ManagementClient.from_env()
    # These reach the backend as environment variables.
    keys = ("STEPPE_UPSCALERS", "STEPPE_OFFLOAD", "STEPPE_VRAM_LIMIT_GIB", "PYTORCH_CUDA_ALLOC_CONF")
    backend_env = {k: os.environ[k] for k in keys if os.environ.get(k)}
    spec = WorkloadSpec(
        name="Steppe 2.1 upscaler",
        slug=SLUG,
        model="TensorForger/Steppe-AyVAE-2D",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        # Must match the backend package; text2image puts it behind /v1/images/generations.
        task_type="text2image",
        worker_id=os.environ["IK_WORKER_ID"],
        # The first start installs torch and downloads about 1.4 GB of weights.
        config={"ready_timeout_secs": 1800, "request_timeout_secs": 600, "env": backend_env},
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
        print("waiting for the worker to become ready...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=1800)
        print(f"ready after {time.time() - t0:.1f} s")

        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/images/generations"
        OUT_DIR.mkdir(exist_ok=True)
        for size in ("500M", "100M", "20M"):
            body = {"image": image_b64, "upscale_factor": 4, "upscaler": size}
            upscale(url, key, body)  # the first call per size may download it: time the second
            t = time.time()
            out = upscale(url, key, body)
            path = OUT_DIR / f"{src.stem}-4x-{size}.{out['output_format']}"
            path.write_bytes(base64.b64decode(out["data"][0]["b64_json"]))
            note = ""
            if out["returned_width"] != out["width"]:
                note = f" (preview {out['returned_width']}x{out['returned_height']}: too big to return whole)"
            print(
                f"{size}: {out['input_width']}x{out['input_height']} -> {out['width']}x{out['height']} "
                f"in {out['seconds']:.2f} s (encode {out['encode_seconds']:.2f}, upscale {out['upscale_seconds']:.2f}, "
                f"decode {out['decode_seconds']:.2f}), card peak {out['vram_peak_mib']} MiB, "
                f"round trip {time.time() - t:.1f} s -> {path.name}{note}"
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
