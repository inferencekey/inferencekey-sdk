"""Serve Baidu's Unlimited-SVG with the vLLM backend on one private NVIDIA GPU
and redraw raster images (logos, plans, charts, photos) as editable SVG code.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: an image-to-code model whose answer is a long (thousands of
tokens) SVG document, streamed back through the OpenAI-compatible endpoint.

Unlimited-SVG (MIT): a 3.3B-total, ~0.5B-active mixture-of-experts decoder on
DeepSeek-OCR's DeepEncoder, which reads a whole 2048 x 2048 image as 1,024
vision tokens. BF16 weights, 6.67 GB. It runs on the authors' vLLM 0.33.0 setup
(their pins and a 2048 x 2048, no-tiling processor setting): run
prepare_worker.sh on the worker once (see the README).

Run:  cp .env.example .env   # fill in real values, then
      python main.py [image ...]   # default: the bundled sample logo
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import requests
from PIL import Image, ImageOps

from inferencekey import (
    Backend,
    ExecutionPolicy,
    InferenceKeyError,
    ManagementClient,
    WorkloadSpec,
)

MODEL = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"  # 2026-12-01
CONTEXT = int(os.environ.get("USVG_CONTEXT", "32768"))
GPU_UTIL = os.environ.get("USVG_GPU_UTIL", "0.80")
# 0 for logos, CAD, diagrams and charts (the authors' advice: 0 to 0.3);
# 0.5 to 0.8 for photos and natural scenes, to avoid repetition loops.
TEMPERATURE = float(os.environ.get("USVG_TEMPERATURE", "0"))
MAX_TOKENS = int(os.environ.get("USVG_MAX_TOKENS", "30000"))

# vLLM launch command, run verbatim by the `vllm` backend (the worker injects
# host and port; do not hard-code --port). It is the model card's command:
#   VLLM_USE_V2_MODEL_RUNNER=0 / TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 -> the card's env.
#   --max-model-len 32768 --max-num-seqs 1 -> one long SVG at a time.
#   --no-enable-prefix-caching --mm-processor-cache-gb 0 -> as on the card.
#   --compilation-config -> CUDA graphs for decode only, batch sizes 1 to 8.
COMMAND = (
    "VLLM_USE_V2_MODEL_RUNNER=0 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 "
    f"vllm serve {MODEL} --revision {REVISION} --served-model-name {MODEL} --trust-remote-code "
    "--no-enable-prefix-caching --mm-processor-cache-gb 0 "
    "--limit-mm-per-prompt '{\"image\":1}' "
    f"--max-model-len {CONTEXT} --max-num-seqs 1 --gpu-memory-utilization {GPU_UTIL} "
    "--compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,4,8]}'"
)
if os.environ.get("USVG_EXTRA_ARGS"):
    COMMAND += " " + os.environ["USVG_EXTRA_ARGS"]

# The authors' setup pins vLLM 0.33.0; prepare_worker.sh installs it (with their
# pins and processor setting) into the venv the worker uses for this version.
VLLM_VERSION = "0.33.0"

SLUG = "unlimited-svg"
HERE = Path(__file__).resolve().parent


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def image_part(path: Path) -> dict:
    """The authors' preprocessing: long edge to 2048, centred on a gray 2048 x 2048 canvas."""
    with Image.open(path) as image:
        padded = ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
                              method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    buf = io.BytesIO()
    padded.save(buf, format="PNG")
    mime = "image/png"
    if buf.tell() > 6_000_000:  # keep the request under the endpoint's body limit
        buf = io.BytesIO()
        padded.save(buf, format="JPEG", quality=95)
        mime = "image/jpeg"
    url = f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def to_svg(url: str, key: str, path: Path) -> dict:
    """Stream one conversion; the answer is the SVG source, often several thousand tokens."""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [image_part(path), {"type": "text", "text": "<image> SVG:"}]}],
        "temperature": TEMPERATURE, "top_p": 1, "top_k": 0, "repetition_penalty": 1,
        "max_tokens": MAX_TOKENS, "stream": True, "stream_options": {"include_usage": True},
    }
    t0 = time.monotonic()
    first, pieces, usage = None, [], {}
    with requests.post(url, json=body, headers={"Authorization": f"Bearer {key}"},
                       stream=True, timeout=(30, 1800)) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece and first is None:
                    first = time.monotonic() - t0
                pieces.append(piece)
    seconds = time.monotonic() - t0
    raw = "".join(pieces)
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    result = {"image": path.name, "seconds": round(seconds, 2),
              "first_token_s": round(first, 2) if first else None,
              "completion_tokens": usage.get("completion_tokens"), "svg": None}
    if usage.get("completion_tokens") and first and seconds > first:
        result["tokens_per_s"] = round((usage["completion_tokens"] - 1) / (seconds - first), 1)
    if match is None:
        result["error"] = "incomplete SVG (raise USVG_MAX_TOKENS, or the temperature for photos)"
        return result
    svg = match.group()
    ElementTree.fromstring(svg)  # raises if the SVG is not well-formed XML
    result["svg"] = svg
    return result


def main() -> int:
    images = [Path(p) for p in sys.argv[1:]] or [HERE / "sample-logo.jpg"]
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="Unlimited-SVG (vLLM)",
        slug=SLUG,
        model=MODEL,
        backend=Backend.VLLM,
        command=COMMAND,
        vllm_version=VLLM_VERSION,
        task_type="text2text",
        # Pin to your NVIDIA worker prepared with prepare_worker.sh. Never hard-code the id.
        worker_id=os.environ["IK_WORKER_ID"],
        execution_policy=ExecutionPolicy.FIXED,
    )
    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    summary: dict = {"command": COMMAND, "temperature": TEMPERATURE, "results": []}

    try:
        # 1) Provision / reconcile. Idempotent by slug.
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")

        # 2) Wait until vLLM serves (weights, load, CUDA graphs).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        summary["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {summary['ready_s']} s")

        # 3) One streamed conversion per image (data plane, ik_live_ key).
        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]
        for path in images:
            r = to_svg(url, key, path)
            if r["svg"]:
                out = outputs / f"{path.stem}.svg"
                out.write_text(r["svg"], encoding="utf-8")
                print(f"{path.name}: {r['completion_tokens']} tokens in {r['seconds']} s "
                      f"(first token {r['first_token_s']} s, {r.get('tokens_per_s')} tok/s) -> {out}")
            else:
                print(f"{path.name}: {r['error']} after {r['seconds']} s", file=sys.stderr)
            summary["results"].append({k: v for k, v in r.items() if k != "svg"})
        (outputs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    except (InferenceKeyError, requests.RequestException, ElementTree.ParseError) as e:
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
