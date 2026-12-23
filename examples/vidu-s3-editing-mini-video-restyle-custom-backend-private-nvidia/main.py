"""Restyle a recorded video with **Vidu S3 Editing Mini** (ShengShu) on one private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`vidu-s3-editing-mini`, published with publish.py) that runs the
authors' own offline editing pipeline on one card, and an edit takes minutes,
so the script polls a `clip_id` and then fetches the MP4 in 2 MB parts.

The default input ships with this folder and is synthetic: `presenter.mp4`
(6 s) is a clip made by a video model from a generated photo (no real person),
and `edit.txt` is the edit caption in the authors' structured format: new
jacket, new background, same face and motion. Only edit videos of people who
agreed to it.

Output in ./outputs: `<name>.mp4` and a `.json` with the timings, the stages
and the GPU memory the backend measured.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py                                   # presenter.mp4 + edit.txt
      python main.py --example                         # the authors' example, first 4 s
      python main.py --video me.mp4 --prompt-file my-edit.txt --reference jacket.png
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
SLUG = os.environ.get("IK_WORKLOAD_SLUG", "vidu-editing")
BACKEND_SLUG = os.environ.get("IK_BACKEND_SLUG", "vidu-s3-editing-mini")  # the slug publish.py registered
OUT_DIR = HERE / "outputs"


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


def edit(url: str, key: str, body: dict, out: Path) -> dict:
    """Start one edit, poll until it is done, fetch every part of the MP4 and check it."""
    t = time.time()
    # One request waits at most about 270 s (the platform's limit is 300 s);
    # a longer edit comes back as {"status": "running", "clip_id": ...}.
    answer = _post(url, key, body)
    while answer.get("status") == "running":
        print(f"  still editing ({answer['elapsed_s']:.0f} s)...")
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
    stages = ", ".join(f"{s['name']} {s['s']} s" for s in answer.get("stages", []))
    peak = max((s["peak_reserved_mib"] for s in answer.get("stages", [])), default=None)
    print(
        f"wrote {out.name}: {answer.get('width')} x {answer.get('height')}, {answer.get('frames')} frames "
        f"({answer.get('seconds_of_video')} s at {answer.get('fps')} fps); on the GPU {answer['wall_s']} s "
        f"({stages}), round trip {elapsed:.0f} s; peak {peak} MiB reserved by PyTorch, "
        f"{answer.get('card_peak_mib')} MiB on the card ({answer.get('card')})"
    )
    return answer


def main() -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(HERE / "presenter.mp4"), help="the source clip (MP4, at most ~1.4 MB)")
    ap.add_argument("--prompt-file", default=str(HERE / "edit.txt"), help="the edit caption")
    ap.add_argument("--reference", action="append", default=[], help="a reference image (<Image1>, then <Image2>)")
    ap.add_argument("--example", action="store_true", help="the authors' official example instead")
    ap.add_argument("--duration", type=float, help="seconds of the source to edit (default: all; 4 for --example)")
    ap.add_argument("--resolution", default="512", choices=["384", "512", "768"], help="backbone area preset")
    ap.add_argument("--vram-limit-gib", type=float, default=0, help="cap PyTorch memory (emulate a smaller card)")
    ap.add_argument("--text-device", default="cuda", choices=["cuda", "cpu"], help="where T5Gemma runs")
    ap.add_argument("--name", default="vidu-edit")
    args = ap.parse_args()

    mgmt = ManagementClient.from_env()
    # Reaches the backend: env vars for its process, how long the worker waits
    # for setup() (venv + about 48 GB of weights) and how long one request may take.
    keys = ("HF_TOKEN", "VIDU_HOME")
    backend_env = {k: os.environ[k] for k in keys if os.environ.get(k)}
    config = {"ready_timeout_secs": 3600, "request_timeout_secs": 330, "env": backend_env}
    spec = WorkloadSpec(
        name="Vidu S3 Editing Mini",
        slug=SLUG,
        model="GensPI/Vidu-S3",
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
        print("waiting for the worker to become ready (the first start downloads about 48 GB)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.0f} s")

        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/images/generations"
        OUT_DIR.mkdir(exist_ok=True)
        body: dict = {"resolution": args.resolution, "text_device": args.text_device}
        if args.vram_limit_gib:
            body["vram_limit_gib"] = args.vram_limit_gib
        if args.duration:
            body["duration"] = args.duration
        if args.example:
            body["example"] = True
        else:
            # Request bodies are limited to 2 MB and base64 adds a third: keep
            # the clip short and compressed (about 1.4 MB at most).
            body["video_b64"] = base64.b64encode(Path(args.video).read_bytes()).decode("ascii")
            body["prompt"] = Path(args.prompt_file).read_text(encoding="utf-8")
            body["reference_images_b64"] = [base64.b64encode(Path(p).read_bytes()).decode("ascii")
                                            for p in args.reference]
        edit(url, key, body, OUT_DIR / f"{args.name}.mp4")
    except InferenceKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (requests.RequestException, RuntimeError, OSError) as e:
        print(f"request failed: {e}", file=sys.stderr)
        return 1
    finally:
        # Tear down so the GPU stops being reserved. IK_KEEP_ALIVE=1 keeps the
        # workload (useful to try more edits from the dashboard).
        if os.environ.get("IK_KEEP_ALIVE") == "1":
            print(f"IK_KEEP_ALIVE=1: keeping {SLUG}; delete it with mgmt.delete('{SLUG}')")
        else:
            print(f"deleted={mgmt.delete(SLUG)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
