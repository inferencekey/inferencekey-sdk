"""Split a flat poster into transparent layers with **Ming-Image-0.2-Design-Layer** on your own NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete())
with a **custom Python backend** published by publish.py. Two calls:

1. the whole poster, one line of text per layer: seven RGBA pictures come back;
2. the same poster with boxes: only the boat, the lighthouse and the rest.

It writes every layer to ./outputs, and stacks them again so you can compare
the rebuilt poster with the original.

    cp .env.example .env     # fill in real values
    python publish.py        # once (add --small for a small card)
    python main.py           # add --small if you published the small backend
    python main.py my.png "the logo" "the headline" "the background"
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
from pathlib import Path

import requests
from PIL import Image

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"

#: Front to back. The last layer is always the background.
POSTER = [
    'The poster title in three centered lines: "HARBOUR" in cream, "LANTERN" in yellow and "FESTIVAL" in '
    "letter-spaced cream, bold sans-serif capitals.",
    'The dark event text at the bottom: "SATURDAY 14 JUNE · 7 PM" in bold capitals and "Old Fish Market · '
    'Entry 8 €" in smaller letters below it.',
    "The yellow rounded banner panel at the bottom with cream ribbon tails at its left and right ends, without any text.",
    "The string of nine round paper lanterns in coral, yellow and teal hanging from a dark curved cable along the top edge.",
    "The sailing boat at the lower left with a red hull, a yellow sail and a cream sail on a brown mast.",
    "The red and white striped lighthouse at the right with a yellow lamp room and a red roof, standing on a brown headland.",
    "The background: a purple to orange evening sky with small stars, a large pale yellow moon, dark purple hills and "
    "a blue sea with light wave lines.",
]
#: Boxes are [x0, y0, x1, y1] in 0 to 999 coordinates of the picture.
BOXES = [
    {"description": "The sailing boat.", "bbox": [120, 565, 522, 860]},
    {"description": "The lighthouse.", "bbox": [755, 345, 890, 700]},
    "The remaining background.",
]


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def split(url: str, key: str, image: Path, layers: list, stem: str, resolution: int) -> None:
    body = {"image": base64.b64encode(image.read_bytes()).decode(), "layers": layers, "resolution": resolution}
    t = time.time()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    out = r.json()
    stack = Image.new("RGBA", (out["width"], out["height"]))
    for item in reversed(out["data"]):
        layer = Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).convert("RGBA")
        layer.save(OUT_DIR / f"{stem}-{item['index']:02d}.png")
        stack.alpha_composite(layer)
    stack.save(OUT_DIR / f"{stem}-rebuilt.png")
    memory = f"card at {out['vram_card_mib']} MiB"
    print(
        f"{stem}: {out['layers']} layers of {out['width']}x{out['height']}, GPU {out['seconds']} s, "
        f"round trip {time.time() - t:.1f} s, {memory}"
    )
    for item in out["data"]:
        print(f"  layer {item['index']}: {item['coverage']:.1%} of the picture, bounds {item['bounds']}")


def main() -> int:
    _load_dotenv()
    args = sys.argv[1:]
    small = "--small" in args
    args = [a for a in args if a != "--small"]
    backend = "ming-image-layer-small" if small else "ming-image-layer"
    resolution = int(os.environ.get("MING_RESOLUTION") or 512)

    mgmt = ManagementClient.from_env()
    # Reaches the backend as env vars, plus how long the worker waits for
    # setup() (venv + 65 GB or 19 GB of weights + load) and for one call.
    keys = ("MING_MEMORY_MODE", "MING_VRAM_LIMIT_GIB", "MING_DIT", "MING_TEXT_ENCODER", "MING_COMFY_ARGS")
    config = {
        "ready_timeout_secs": 3600, "request_timeout_secs": 900,
        "env": {k: os.environ[k] for k in keys if os.environ.get(k)},
    }
    spec = WorkloadSpec(
        name="Ming-Image layer splitter",
        slug=backend,
        model="Comfy-Org/Ming-Image" if small else "inclusionAI/Ming-Image-0.2-Design-Layer",
        backend=backend,  # a custom backend slug instead of a Backend enum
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
        print(f"waiting for the worker to become ready (first start downloads {'19' if small else '65'} GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")

        base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
        url = f"{base}/endpoint/{os.environ['INFERENCEKEY_PROJECT']}/{ref.workload_slug}/v1/images/generations"
        key = os.environ["INFERENCEKEY_API_KEY"]
        OUT_DIR.mkdir(exist_ok=True)
        if args:
            split(url, key, Path(args[0]), args[1:], Path(args[0]).stem, resolution)
        else:
            split(url, key, HERE / "sample-poster.png", POSTER, "poster", resolution)
            split(url, key, HERE / "sample-poster.png", BOXES, "boxes", resolution)
    except InferenceKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (requests.RequestException, RuntimeError, KeyError, ValueError) as e:
        print(f"request failed: {e}", file=sys.stderr)
        return 1
    finally:
        # Tear down so the GPU stops being reserved. IK_KEEP_ALIVE=1 keeps the workload.
        if os.environ.get("IK_KEEP_ALIVE") == "1":
            print(f"IK_KEEP_ALIVE=1: keeping {backend}; delete it with mgmt.delete('{backend}')")
        else:
            print(f"deleted={mgmt.delete(backend)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
