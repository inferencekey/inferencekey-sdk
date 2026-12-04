"""Serve Tencent's WeMM-Video-35B-A3B (official AWQ W4A16 build) with the vLLM
backend on one private 48 GB NVIDIA GPU, and ask it about what is SEEN and what
is HEARD in a video, in one request.

The canonical SDK shape: ensure() -> wait_until_ready() -> calls. The axis this
example varies: an audio-visual model behind the OpenAI-compatible endpoint.
A `video_url` content part carries an MP4 inline (data URL) and the patched
vLLM decodes its frames AND, with `use_audio: true`, its soundtrack.

WeMM-Video-35B-A3B: a 35B-total, 3B-active mixture-of-experts language model
(40 layers, 256 experts, 8 per token) with separate vision and audio encoders,
Apache-2.0. The AWQ build is 22.69 GiB. It needs the authors' patched vLLM
0.18.0: run prepare_worker.sh on the worker once (see the README).

Run:  cp .env.example .env   # fill in real values, then
      python main.py
"""

from __future__ import annotations

import base64
import json
import os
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

MODEL = "tencent/WeMM-Video-35BA3B-AWQ"
REVISION = "862079fef461ce85d5302de4113af692a17ea21a"
CONTEXT = int(os.environ.get("WEMM_CONTEXT", "8192"))
GPU_UTIL = os.environ.get("WEMM_GPU_UTIL", "0.90")

# vLLM launch command, run verbatim by the `vllm` backend (the worker injects
# host and port; do not hard-code --port). It is the model card's AWQ command:
#   --max-model-len 8192           -> the card's context for this build.
#   --mamba-ssm-cache-dtype float32 / --no-enable-prefix-caching -> required by
#                                     the hybrid (linear + full attention) LM.
#   --limit-mm-per-prompt          -> up to 4 images, 2 videos, 2 audio items.
#   --media-io-kwargs              -> the card's video sampling: 2 fps, 4 to 16
#                                     frames, 262,144 pixels in total per clip.
COMMAND = (
    f"vllm serve {MODEL} --revision {REVISION} --served-model-name {MODEL} --trust-remote-code "
    f"--dtype bfloat16 --max-model-len {CONTEXT} --gpu-memory-utilization {GPU_UTIL} "
    "--no-enable-prefix-caching --mamba-ssm-cache-dtype float32 "
    "--limit-mm-per-prompt '{\"image\":4,\"video\":2,\"audio\":2}' "
    "--media-io-kwargs '{\"video\":{\"fps\":2,\"min_frames\":4,\"max_frames\":16,\"total_pixels\":262144}}'"
)
if os.environ.get("WEMM_EXTRA_ARGS"):
    COMMAND += " " + os.environ["WEMM_EXTRA_ARGS"]

# The authors' patched vLLM is built on this release. prepare_worker.sh installs
# it (plus the WeMM overlay) into the venv the worker uses for this version.
VLLM_VERSION = "0.18.0"

SLUG = "wemm-video-35b"
HERE = Path(__file__).resolve().parent

# The authors' sample media (NASA Apollo 11 footage) at a pinned commit.
AUTHORS_MEDIA = "https://raw.githubusercontent.com/Tencent/WeMM-Video/c076ad2b6b58d5233e5d103f5b0d504755898d1c/examples/media/"

# Our own clip: two product slides whose text contradicts the presenter's voice.
CHECK_PROMPT = (
    "This is a product demo video. List every claim it makes about the price, the colours, the shipping "
    "cost and the delivery time. For each claim say whether it is shown on screen, spoken in the "
    "soundtrack, or both, and say whether the screen and the voice agree."
)


def data_url(path_or_url: str, mime: str) -> str:
    """Inline media as a data URL (the request stays under the 8 MiB body limit)."""
    if path_or_url.startswith("http"):
        raw = requests.get(path_or_url, timeout=60)
        raw.raise_for_status()
        data = raw.content
    else:
        data = Path(path_or_url).read_bytes()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def ask(url: str, key: str, parts: list, text: str, max_tokens: int = 800) -> dict:
    """One chat call with media parts first, then the question; greedy like the authors' client."""
    t0 = time.monotonic()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, timeout=900, json={
        "model": MODEL,
        "messages": [{"role": "user", "content": [*parts, {"type": "text", "text": text}]}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    r.raise_for_status()
    body = r.json()
    return {"text": body["choices"][0]["message"]["content"].strip(),
            "seconds": round(time.monotonic() - t0, 2), "usage": body.get("usage", {})}


def video(src: str, use_audio: bool) -> dict:
    return {"type": "video_url", "video_url": {"url": data_url(src, "video/mp4"), "use_audio": use_audio}}


def main() -> int:
    # Control plane (ik_sdk_): reads INFERENCEKEY_SDK_TOKEN / _PROJECT / _BASE_URL.
    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        name="WeMM-Video-35B-A3B (AWQ, vLLM)",
        slug=SLUG,
        model=MODEL,
        backend=Backend.VLLM,
        command=COMMAND,
        vllm_version=VLLM_VERSION,
        task_type="text2text",
        # Pin to your NVIDIA worker (48 GB) prepared with prepare_worker.sh. Never hard-code the id.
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

        # 2) Wait until vLLM serves (weights, load, CUDA graphs).
        t0 = time.monotonic()
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        results["ready_s"] = round(time.monotonic() - t0, 1)
        print(f"ready after {results['ready_s']} s")

        # 3a) The authors' text example, through the SDK (ik_live_).
        ep = DataClient.from_env().endpoint(ref.workload_slug)
        t1 = time.monotonic()
        out = ep.generate_text(
            messages=[{"role": "user", "content": "A 20-minute meeting starts at 09:45. When does it end? Reply in HH:MM."}],
            max_tokens=160, temperature=0,
        )
        results["text_example"] = {"text": out.text.strip(), "seconds": round(time.monotonic() - t1, 2)}
        print(f"\ntext example ({results['text_example']['seconds']} s): {out.text.strip()}")

        url = f"{base}/endpoint/{ref.project_slug}/{ref.workload_slug}/v1/chat/completions"
        key = os.environ["INFERENCEKEY_API_KEY"]

        # 3b) The authors' Apollo 11 clip with its soundtrack (their video-audio case).
        r = ask(url, key, [video(AUTHORS_MEDIA + "apollo-11-first-steps.mp4", True)],
                "Describe what happens on screen and summarize the speech you hear.", 160)
        print(f"\nApollo 11 clip, frames + soundtrack ({r['seconds']} s, {r['usage'].get('prompt_tokens')} prompt tokens):\n{r['text']}")
        results["apollo_video_audio"] = r

        # 3c) Our product demo: the same question, frames only and then frames + soundtrack.
        clip = str(HERE / "product-demo.mp4")
        for use_audio in (False, True):
            r = ask(url, key, [video(clip, use_audio)], CHECK_PROMPT)
            tag = "frames + soundtrack" if use_audio else "frames only"
            print(f"\nproduct demo, {tag} ({r['seconds']} s, {r['usage'].get('prompt_tokens')} prompt tokens):\n{r['text']}")
            results[f"product_demo_{'with' if use_audio else 'without'}_audio"] = r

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
