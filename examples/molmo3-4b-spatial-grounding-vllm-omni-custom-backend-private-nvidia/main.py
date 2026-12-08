"""Points, depth, 3D boxes and masks from one photo with **Molmo3-4B** on a private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`molmo3-vllm`, published with publish.py) that runs Ai2's own
molmo3-vllm plugin on vLLM-Omni 0.26 next to it, because no built-in backend
serves the model's pointing and segmentation heads.

The workload speaks OpenAI chat. Each answer's `message.content` is Molmo3's
JSON document: `text` with tags such as `<points id="1">pallet</points>` and
`multi_modal` with the grounded elements (pixels, meters, normals, masks as
COCO RLE). The script asks four things about one photo and object name:
  1. point to every <object> (and count them),
  2. the 3D box of the <object> closest to the camera, with the predicted camera,
  3. the metric depth and the surface normal at three pixels you choose,
  4. a segmentation mask of the closest <object>.
Each answer is saved to ./outputs as JSON plus a PNG with the result drawn on
the photo.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py                      # the authors' coffee photo, object "cup"
      python main.py warehouse.jpg pallet # your photo and object
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from PIL import Image, ImageDraw

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

SLUG = os.environ.get("MOLMO3_WORKLOAD_SLUG", "molmo3-4b")
BACKEND_SLUG = os.environ.get("MOLMO3_BACKEND_SLUG", "molmo3-vllm")
OUT_DIR = Path(__file__).resolve().parent / "outputs"
# The photo the Molmo3 model card uses (scikit-image sample data).
DEFAULT_IMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/coffee.png"


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def rle_to_mask(rle: Dict[str, Any]) -> List[List[bool]]:
    """Decode one COCO RLE (compressed `counts` string, column-major) into rows of booleans."""
    h, w = rle["size"]
    s = rle["counts"]
    counts: List[int] = []
    i = 0
    while i < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[i]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            i += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    flat: List[bool] = []
    value = False
    for n in counts:
        flat.extend([value] * n)
        value = not value
    flat.extend([False] * (h * w - len(flat)))
    return [[flat[col * h + row] for col in range(w)] for row in range(h)]


def ask(url: str, key: str, image_url: str, prompt: str, points: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": image_url}},
                                     {"type": "text", "text": prompt}]
    if points:
        # Input points go in as their own text part (molmo3-vllm README, "Input points").
        content.append({"type": "text", "text": json.dumps({"multi_modal": [{"type": "points",
                                                                             "coordinates": points}]})})
    body = {"model": "default", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "vllm_xargs": {"grounding": "json_objects"}}
    t = time.time()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    # The backend's output is the message content: Molmo3's document plus usage and timings.
    document = json.loads(data["choices"][0]["message"]["content"])
    return {"document": document, "seconds": round(time.time() - t, 2), "usage": document.get("usage")}


def draw(image: Image.Image, document: Dict[str, Any], path: Path) -> None:
    """Draw points, depths, normals, 3D boxes and masks on a copy of the photo."""
    im = image.convert("RGB").copy()
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = max(4, im.width // 150)
    for el in document.get("multi_modal") or []:
        kind = el.get("type")
        if kind == "segmentation":
            for rle in el.get("masks") or []:
                mask = rle_to_mask(rle)
                alpha = Image.new("L", (len(mask[0]), len(mask)))
                alpha.putdata([110 if on else 0 for row in mask for on in row])
                tint = Image.new("RGBA", alpha.size, (255, 64, 160, 0))
                tint.putalpha(alpha.resize(im.size))
                overlay.alpha_composite(tint)
        elif kind == "bounding_boxes_3d":
            K = el.get("K")
            for box in el.get("coordinates") or []:
                if not K or box.get("center") is None:
                    continue
                center = box["center"]
                hs = [v / 2 for v in box["size"]]
                R = box["rotation"]
                corners = []
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            o = (sx * hs[0], sy * hs[1], sz * hs[2])
                            p = [center[i] + sum(R[i][j] * o[j] for j in range(3)) for i in range(3)]
                            z = max(p[2], 1e-3)
                            corners.append((K[0][0] * p[0] / z + K[0][2], K[1][1] * p[1] / z + K[1][2]))
                for a in range(8):
                    for b in range(a + 1, 8):
                        if bin(a ^ b).count("1") == 1:
                            d.line([corners[a], corners[b]], fill=(0, 220, 255), width=max(2, r // 2))
                size = " x ".join(f"{v:.2f}" for v in box["size"])
                d.text(corners[0], f"{size} m @ {box['depth']:.1f} m", fill=(0, 220, 255))
        else:
            for c in el.get("coordinates") or []:
                if "x" not in c:
                    continue
                x, y = c["x"], c["y"]
                d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), fill=(255, 64, 160), width=2)
                label = ""
                if c.get("depth") is not None:
                    label = f"{c['depth']:.2f} m"
                if c.get("nx") is not None:
                    d.line([(x, y), (x + 40 * c["nx"], y + 40 * c["ny"])], fill=(255, 220, 0), width=3)
                    label = f"n=({c['nx']:.2f},{c['ny']:.2f},{c['nz']:.2f})"
                if label:
                    d.text((x + r + 3, y - r), label, fill=(255, 255, 255))
    im.paste(overlay, (0, 0), overlay)
    im.save(path)


def main() -> int:
    _load_dotenv()
    source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE
    obj = sys.argv[2] if len(sys.argv) > 2 else "cup"
    if source.startswith("http"):
        raw = urllib.request.urlopen(source, timeout=60).read()
        mime = "image/png"
    else:
        raw = Path(source).read_bytes()
        mime = mimetypes.guess_type(source)[0] or "image/jpeg"
    image = Image.open(io.BytesIO(raw))
    image_url = f"data:{mime};base64,{base64.b64encode(raw).decode()}"

    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        slug=SLUG,
        name="Molmo3-4B spatial grounding",
        model="allenai/Molmo3-4B",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        task_type="text2text",
        worker_id=os.environ["IK_WORKER_ID"],
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
        # The first start builds the vLLM-Omni venv and downloads 20 GB: give setup() time.
        # MOLMO3_* variables (see README) pass through to the backend, e.g. a smaller memory share.
        config={"ready_timeout_secs": 3600, "request_timeout_secs": 600,
                "env": {k: v for k, v in os.environ.items() if k.startswith("MOLMO3_") and k not in (
                    "MOLMO3_WORKLOAD_SLUG", "MOLMO3_BACKEND_SLUG")}},
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    project = os.environ["INFERENCEKEY_PROJECT"]
    key = os.environ["INFERENCEKEY_API_KEY"]
    OUT_DIR.mkdir(exist_ok=True)
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker to become ready (first start installs vLLM-Omni and downloads 20 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")
        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/chat/completions"
        w, h = image.size
        three = [{"mm_ix": 0, "x_norm": 0.50, "y_norm": 0.50}, {"mm_ix": 0, "x_norm": 0.15, "y_norm": 0.85},
                 {"mm_ix": 0, "x_norm": 0.85, "y_norm": 0.10}]
        calls = [
            ("1-point", f"Point to the {obj}s.", None, 2048),
            ("2-box3d", f"Find the 3D boxes for {obj} closest to the camera.", None, 1024),
            ("3-depth", "What is the depth of these points? ", three, 256),
            ("4-normal", "What is the surface normal at each of these points? ", three, 256),
            ("5-segment", f"Segment the {obj} closest to the camera.", None, 256),
        ]
        for name, prompt, points, max_tokens in calls:
            out = ask(url, key, image_url, prompt, points, max_tokens)
            doc = out["document"]
            (OUT_DIR / f"{name}.json").write_text(json.dumps(out, indent=1))
            draw(image, doc, OUT_DIR / f"{name}.png")
            tokens = (out.get("usage") or {}).get("completion_tokens")
            print(f"{name}: {out['seconds']} s, {tokens} tokens: {doc.get('text', '')[:120]}")
            for el in doc.get("multi_modal") or []:
                coords = el.get("coordinates") or []
                if el["type"] == "bounding_boxes_3d":
                    for box in coords:
                        print(f"   3D box {el.get('label')}: size {box['size']} m, center depth {box['depth']:.2f} m")
                elif el["type"] == "camera_intrinsics":
                    print(f"   camera: hfov {coords[0]['hfov']} deg, vfov {coords[0]['vfov']} deg")
                elif el["type"] == "segmentation":
                    pixels = sum(sum(row) for rle in el.get("masks") or [] for row in rle_to_mask(rle))
                    print(f"   mask {el.get('label')}: {pixels} pixels of {w * h}")
                else:
                    print(f"   {el['type']} {el.get('label') or ''}: {len(coords)} found")
                    for c in coords[:5]:
                        extra = {k: c[k] for k in ("depth", "nx", "ny", "nz") if k in c}
                        print(f"     x={c['x']:.0f} y={c['y']:.0f} {extra if extra else ''}")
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
