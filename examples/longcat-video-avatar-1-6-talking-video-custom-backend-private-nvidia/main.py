"""Turn one photo and a speech track into a talking video with **LongCat-Video-Avatar 1.6** (Meituan) on one private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`longcat-avatar-1-6`, published with publish.py) that runs the
authors' own script, and a clip takes minutes, so the script polls a
`clip_id` and then fetches the MP4 in 2 MB parts.

The default inputs ship with this folder and are synthetic: `presenter.jpg`
was made by an image model (no real person) and `speech.wav` by a local
text-to-speech voice. Use photos and voices you have the right to use.

Output in ./outputs: `<name>.mp4` (H.264 + your speech as AAC) and a `.json`
with the timings and GPU memory the backend measured.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py                                  # 3 segments: 10.1 s at 25 fps, 480p
      python main.py --image me.jpg --audio me.wav --segments 1    # your own, 3.7 s
      python main.py --int8                           # the official INT8 DiT (less memory)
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

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("IK_WORKLOAD_SLUG", "longcat-avatar")
BACKEND_SLUG = os.environ.get("IK_BACKEND_SLUG", "longcat-avatar-1-6")  # the slug publish.py registered
OUT_DIR = HERE / "outputs"

PROMPT = (
    "An older fisherman with a white beard and a weathered face, wearing a dark jacket, talks to the camera on a "
    "grey morning by the water. He explains something important in a calm, serious voice, with small nods and "
    "natural hand gestures. Steady framing, soft overcast light."
)


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _post(url: str, key: str, body: dict) -> dict:
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json={"model": "default", **body}, timeout=330)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def generate(url: str, key: str, body: dict, out: Path) -> dict:
    """Start one clip, poll until it is done, fetch every part of the MP4 and check it."""
    t = time.time()
    # One request waits at most about 270 s (the platform's limit is 300 s);
    # a longer clip comes back as {"status": "running", "clip_id": ...}.
    answer = _post(url, key, body)
    while answer.get("status") == "running":
        print(f"  still generating ({answer['elapsed_s']:.0f} s)...")
        answer = _post(url, key, {"clip_id": answer["clip_id"]})
    if answer.get("status") != "done":
        raise RuntimeError(f"clip {answer.get('clip_id')} failed: {answer.get('error')}")
    elapsed = time.time() - t
    parts = [base64.b64decode(answer["mp4_b64"])]
    for n in range(1, answer["parts"]):
        parts.append(base64.b64decode(_post(url, key, {"clip_id": answer["clip_id"], "part": n})["mp4_b64"]))
    mp4 = b"".join(parts)
    if hashlib.sha256(mp4).hexdigest() != answer["mp4_sha256"]:
        raise RuntimeError("the MP4 arrived corrupted (SHA-256 mismatch)")
    out.write_bytes(mp4)
    meta = {k: v for k, v in answer.items() if k not in ("mp4_b64", "data")}
    meta["round_trip_s"] = round(elapsed, 2)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(
        f"wrote {out.name}: {answer.get('width')} x {answer.get('height')}, {answer.get('frames')} frames "
        f"({answer.get('seconds_of_video')} s at {answer.get('fps')} fps); on the GPU {answer['wall_s']} s "
        f"(models {answer.get('load_s')} s, segments {answer.get('seconds_per_segment')}), round trip {elapsed:.0f} s; "
        f"peak {answer.get('peak_reserved_mib')} MiB reserved by PyTorch, {answer.get('card_peak_mib')} MiB on the "
        f"card ({answer.get('card')})"
    )
    return answer


def main() -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(HERE / "presenter.jpg"), help="the person (PNG/JPEG)")
    ap.add_argument("--audio", default=str(HERE / "speech.wav"), help="the speech (WAV/MP3/FLAC)")
    ap.add_argument("--prompt", default=PROMPT, help="describe the person, the setting and the mood")
    ap.add_argument("--segments", type=int, default=3, help="1 = 3.7 s; each extra segment adds 3.2 s")
    ap.add_argument("--resolution", default="480p", choices=["480p", "720p"])
    ap.add_argument("--int8", action="store_true", help="the official INT8 DiT (16 GB instead of 32 GB)")
    ap.add_argument("--name", default="longcat-avatar")
    args = ap.parse_args()

    mgmt = ManagementClient.from_env()
    # Reaches the backend: env vars for its process, how long the worker waits
    # for setup() (venv + about 63 GB of weights) and how long one request may take.
    keys = ("HF_TOKEN", "LONGCAT_HOME", "LONGCAT_DIT")
    backend_env = {k: os.environ[k] for k in keys if os.environ.get(k)}
    config = {"ready_timeout_secs": 3600, "request_timeout_secs": 330, "env": backend_env}
    spec = WorkloadSpec(
        name="LongCat-Video-Avatar 1.6",
        slug=SLUG,
        model="meituan-longcat/LongCat-Video-Avatar-1.6",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        # Must match the backend package; clips are served on the images route.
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
        print("waiting for the worker to become ready (the first start downloads about 63 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.0f} s")

        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/images/generations"
        OUT_DIR.mkdir(exist_ok=True)
        body = {
            "prompt": args.prompt,
            "image_b64": base64.b64encode(Path(args.image).read_bytes()).decode("ascii"),
            "audio_b64": base64.b64encode(Path(args.audio).read_bytes()).decode("ascii"),
            "num_segments": args.segments,
            "resolution": args.resolution,
        }
        if args.int8:
            body["int8"] = True  # otherwise the backend's LONGCAT_DIT default
        # Request bodies are limited to 2 MB and base64 adds a third: keep the
        # photo a JPEG and the speech short (or an MP3).
        generate(url, key, body, OUT_DIR / f"{args.name}.mp4")
    except InferenceKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (requests.RequestException, RuntimeError, OSError) as e:
        print(f"request failed: {e}", file=sys.stderr)
        return 1
    finally:
        # Tear down so the GPU stops being reserved. IK_KEEP_ALIVE=1 keeps the
        # workload (useful to try more clips from the dashboard).
        if os.environ.get("IK_KEEP_ALIVE") == "1":
            print(f"IK_KEEP_ALIVE=1: keeping {SLUG}; delete it with mgmt.delete('{SLUG}')")
        else:
            print(f"deleted={mgmt.delete(SLUG)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
