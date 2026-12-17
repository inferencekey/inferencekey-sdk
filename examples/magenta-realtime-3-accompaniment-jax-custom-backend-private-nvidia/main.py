"""A band that plays along with your track: **Magenta RealTime 3** (Google DeepMind) on a private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`magenta-realtime-3`, published with publish.py) that runs the
authors' `magenta-rt` library on its JAX GPU path, because no built-in backend
serves an audio-to-audio music model.

The script sends one input track (default: inputs/guitar-100bpm.flac, a
synthetic guitar strumming Am-F-C-G at 100 BPM, or your own file as the first
argument) and asks the workload for two parts that follow it:
  1. a bass line   (role "bass",  style "electric bass guitar, funk"),
  2. a drum part   (role "drums", style "acoustic drum kit, pop rock").
For each it writes the accompaniment alone and a mix with the input to
./outputs (MP3, 48 kHz stereo) and prints how long each 40 ms frame took on the
GPU: under 40 ms per frame means the card keeps up with live playing.

Magenta RealTime 3 is made by Google DeepMind: code Apache-2.0, weights
CC-BY-4.0. Credit "Magenta RealTime 3 by Google DeepMind" where you use it.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py [your-track.wav]
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("MRT3_WORKLOAD_SLUG", "magenta-rt3")
BACKEND_SLUG = os.environ.get("MRT3_BACKEND_SLUG", "magenta-realtime-3")
OUT_DIR = HERE / "outputs"

PARTS = [
    {"name": "bass", "role": "bass", "prompt": "electric bass guitar, funk"},
    {"name": "drums", "role": "drums", "prompt": "acoustic drum kit, pop rock"},
]


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def enable_chat_route(base: str, project: str, slug: str) -> None:
    """Turn on the workload's `chat` endpoint (text2audio workloads start with audio_speech + jobs)."""
    user_token = os.environ.get("INFERENCEKEY_USER_TOKEN")
    if not user_token:
        print("INFERENCEKEY_USER_TOKEN not set: turn on 'Chat' in Dashboard -> Endpoint settings for this workload.")
        return
    sdk = {"Authorization": f"Bearer {os.environ['INFERENCEKEY_SDK_TOKEN']}"}
    r = requests.get(f"{base}/api/projects/{project}/workloads", headers=sdk, timeout=30)
    r.raise_for_status()
    items = r.json()
    items = items.get("items", items) if isinstance(items, dict) else items
    wid = next(w for w in items if w.get("slug") == slug)["id"]
    r = requests.patch(f"{base}/api/workloads/{wid}/endpoint_settings/chat",
                       headers={"Authorization": f"Bearer {user_token}"}, json={"enabled": True}, timeout=30)
    r.raise_for_status()
    print("chat endpoint enabled")


def accompany(url: str, key: str, track: Path, name: str, role: str, prompt: str) -> dict:
    """One part: the track goes as an input_audio part, the style prompt as text, the role in extra_body."""
    fmt = track.suffix.lstrip(".").lower()
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(track.read_bytes()).decode(),
                                                    "format": fmt}},
            {"type": "text", "text": prompt},
        ]}],
        "extra_body": {"role": role, "audio_format": "mp3", "mix": True},
    }
    t = time.time()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    rt = time.time() - t
    msg = r.json()["choices"][0]["message"]["content"]
    out = msg if isinstance(msg, dict) else json.loads(msg)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{track.stem}-{name}.mp3").write_bytes(base64.b64decode(out.pop("audio_b64")))
    if out.get("mix_b64"):
        (OUT_DIR / f"{track.stem}-{name}-mix.mp3").write_bytes(base64.b64decode(out.pop("mix_b64")))
    out["round_trip_s"] = round(rt, 2)
    (OUT_DIR / f"{track.stem}-{name}.json").write_text(json.dumps(out, indent=1))
    tm = out["timings"]
    print(f"{name}: {tm['seconds']} s of {role} in {tm['generate_s']} s on {out['runtime']['device']} "
          f"({tm['ms_per_frame']} ms per 40 ms frame, p95 {tm.get('frame_ms_p95')} ms, "
          f"{tm.get('frames_over_40ms')} frames over 40 ms), round trip {rt:.1f} s")
    return out


def main() -> int:
    _load_dotenv()
    track = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs" / "guitar-100bpm.flac"
    if not track.is_file() and len(sys.argv) == 1:
        from make_input import make

        make(100.0, 8, track)  # the default test track: synthetic guitar, Am-F-C-G at 100 BPM, 19.2 s
    mgmt = ManagementClient.from_env()
    env = {}
    for extra in ("MRT3_IK_KERNEL_DTYPE", "MRT3_IK_GPU_MEMORY_FRACTION", "MRT3_IK_MAX_SECONDS"):
        if os.environ.get(extra):
            env[extra] = os.environ[extra]
    spec = WorkloadSpec(
        name="Magenta RealTime 3 accompaniment",
        slug=SLUG,
        model="google/magenta-realtime-3",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        task_type="text2audio",
        worker_id=os.environ["IK_WORKER_ID"],
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
        # The first start installs JAX for CUDA and downloads about 10.8 GB of weights.
        config={"ready_timeout_secs": 2400, "request_timeout_secs": 900, "env": env},
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    project = os.environ["INFERENCEKEY_PROJECT"]
    key = os.environ["INFERENCEKEY_API_KEY"]
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker to become ready (first start installs JAX and downloads the weights)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")
        enable_chat_route(base, project, ref.workload_slug)
        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/chat/completions"
        for part in PARTS:
            p = dict(part)
            accompany(url, key, track, p.pop("name"), **p)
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
