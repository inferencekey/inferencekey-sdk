"""Turn one photo of a surface into five PBR maps with **Comfy Tatami** on your own NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete())
with a **custom Python backend** published by publish.py. It sends one
top-down picture and writes basecolor, normal, height, roughness and ambient
occlusion to ./outputs, ready for Blender, Unreal, Unity or three.js.

    cp .env.example .env     # fill in real values
    python publish.py        # once
    python main.py                        # sample-tiles.jpg
    python main.py my-wall.jpg --no-tile  # your own photo, not a repeating tile
    python main.py my-tile.jpg --size 2048
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
SLUG = "comfy-tatami"
MAPS = ("basecolor", "normal", "height", "roughness", "ao")


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def load_photo(path: Path, size: int) -> bytes:
    """Phone photos do not fit one request: shrink to ``size`` and save as JPEG under 1.4 MB."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((size, size), Image.LANCZOS)
    for quality in (97, 95, 92, 88, 82, 75, 60):
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=quality, subsampling=0)
        if buf.tell() < 1_400_000:
            break
    return buf.getvalue()


def make_maps(url: str, key: str, photo: Path, seamless: bool, size: int) -> None:
    body = {"image": base64.b64encode(load_photo(photo, size)).decode(), "seamless": seamless, "resolution": size}
    # One answer carries five maps up to 1024. Above that, ask for one map at a time.
    groups = [list(MAPS)] if size <= 1024 else [[name] for name in MAPS]
    OUT_DIR.mkdir(exist_ok=True)
    t, gpu, count = time.time(), 0.0, 0
    for maps in groups:
        r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json={**body, "maps": maps}, timeout=600)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        out = r.json()
        gpu += out["seconds"]
        for item in out["data"]:
            suffix = "png" if item["mime"] == "image/png" else "jpg"
            path = OUT_DIR / f"{photo.stem}-{item['map']}.{suffix}"
            path.write_bytes(base64.b64decode(item["b64_json"]))
            count += 1
            print(f"  {item['map']:<10} {path.relative_to(HERE)}")
    print(
        f"{photo.name}: {count} maps of {out['width']}x{out['height']}, GPU {gpu:.1f} s, "
        f"round trip {time.time() - t:.1f} s, card peak {out['vram_card_mib']} MiB"
    )


def main() -> int:
    _load_dotenv()
    cli = argparse.ArgumentParser(description="One photo of a surface to five PBR maps.")
    cli.add_argument("photos", nargs="*", type=Path, default=[HERE / "sample-tiles.jpg"])
    cli.add_argument("--no-tile", action="store_true", help="the picture is not a repeating tile")
    cli.add_argument("--size", type=int, default=1024, help="longest side in pixels, 512 to 2048")
    args = cli.parse_args()

    mgmt = ManagementClient.from_env()
    # Reaches the backend as env vars, plus how long the worker waits for
    # setup() (venv + 30 GB of weights) and for one call.
    keys = ("TATAMI_VRAM_LIMIT_GIB", "TATAMI_COMFY_ARGS")
    config = {
        "ready_timeout_secs": 3600, "request_timeout_secs": 300,
        "env": {k: os.environ[k] for k in keys if os.environ.get(k)},
    }
    spec = WorkloadSpec(
        name="Comfy Tatami material maps",
        slug=SLUG,
        model="Comfy-Org/Comfy-Tatami",
        backend=SLUG,  # a custom backend slug instead of a Backend enum
        # Must match the backend package; text2image puts it behind /v1/images/generations.
        task_type="text2image",
        worker_id=os.environ["IK_WORKER_ID"],
        config=config,
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
    )
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker to become ready (first start downloads 30 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{os.environ['INFERENCEKEY_PROJECT']}/{ref.workload_slug}/v1/images/generations"
        for photo in args.photos:
            make_maps(url, os.environ["INFERENCEKEY_API_KEY"], photo, not args.no_tile, args.size)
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
