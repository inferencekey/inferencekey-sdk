"""Clean a noisy recording with **Inworld Voice Isolator** (offline 64M and realtime 58M) on a private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`inworld-voice-isolator`, published with publish.py) that wraps the
authors' `inworld-voice-isolation` package, because no built-in backend serves
this model. One workload carries both checkpoints:

* offline (`voice-isolator-v1`): every frame sees its whole 8 s chunk, best
  quality, for recordings;
* streaming (`voice-isolator-v1-realtime`): causal with 20 ms of look-ahead; the
  backend pushes the clip 20 ms at a time, like a microphone, and reports how
  long each push took on the GPU (under 20 ms = it keeps up with live audio).

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py noisy.wav            # both modes
      python main.py noisy.wav --mode offline --background

Output in ./outputs: `<name>.offline.flac`, `<name>.streaming.flac` (48 kHz
voice), `<name>.offline.background.flac` with --background (what was removed),
and a JSON per call with the timings.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

SLUG = os.environ.get("VOICE_ISOLATOR_WORKLOAD_SLUG", "voice-isolator")
BACKEND_SLUG = os.environ.get("VOICE_ISOLATOR_BACKEND_SLUG", "inworld-voice-isolator")
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent / ".env"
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


def isolate(url: str, key: str, audio: Path, name: str, **options: Any) -> Dict[str, Any]:
    """One recording in, the isolated voice out (the JSON arrives as the message content)."""
    part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(audio.read_bytes()).decode(),
                                                   "format": audio.suffix.lstrip(".") or "wav"}}
    body = {"model": "default", "messages": [{"role": "user", "content": [part]}], "extra_body": options}
    t = time.time()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    out = json.loads(r.json()["choices"][0]["message"]["content"])
    rt = time.time() - t
    OUT_DIR.mkdir(exist_ok=True)
    ext = out["format"]
    (OUT_DIR / f"{name}.{ext}").write_bytes(base64.b64decode(out.pop("audio_b64")))
    background = out.pop("background_b64")
    if background:
        (OUT_DIR / f"{name}.background.{ext}").write_bytes(base64.b64decode(background))
    out["round_trip_s"] = round(rt, 2)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(out, indent=1))
    t = out["timings"]
    if out["mode"] == "offline":
        print(f"{name}: {out['seconds']} s of audio in {t['compute_s']} s on {out['device']} "
              f"({t['realtime_factor']}x real time), round trip {rt:.1f} s")
    else:
        print(f"{name}: {t['pushes']} pushes of {t['piece_ms']:.0f} ms, {t['push_ms_median']} ms median / "
              f"{t['push_ms_p99']} ms p99 per push on {out['device']} ({t['late_pushes']} late), "
              f"algorithmic latency {t['algorithmic_latency_ms']} ms, round trip {rt:.1f} s")
    return out


def main() -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Clean a noisy recording with Inworld Voice Isolator on your own GPU")
    p.add_argument("audio", type=Path, help="noisy recording (WAV or FLAC, any rate, mono or stereo)")
    p.add_argument("--mode", default="both", choices=["both", "offline", "streaming"])
    p.add_argument("--lookahead-ms", type=int, default=20, choices=[0, 20, 40])
    p.add_argument("--background", action="store_true", help="also return what was removed (input minus voice)")
    args = p.parse_args()

    mgmt = ManagementClient.from_env()
    spec = WorkloadSpec(
        slug=SLUG,
        name="Voice Isolator",
        model="inworld/voice-isolator",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        task_type="text2audio",
        worker_id=os.environ["IK_WORKER_ID"],
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
        # The first start installs PyTorch and downloads 0.5 GB of weights.
        # VOICE_ISOLATOR_* variables (see README) pass through to the backend.
        config={"ready_timeout_secs": 1800, "request_timeout_secs": 300,
                "env": {k: v for k, v in os.environ.items() if k.startswith("VOICE_ISOLATOR_") and k not in (
                    "VOICE_ISOLATOR_WORKLOAD_SLUG", "VOICE_ISOLATOR_BACKEND_SLUG")}},
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    project = os.environ["INFERENCEKEY_PROJECT"]
    key = os.environ["INFERENCEKEY_API_KEY"]
    modes = ["offline", "streaming"] if args.mode == "both" else [args.mode]
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker to become ready (first start installs PyTorch and downloads the weights)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=1800)
        print(f"ready after {time.time() - t0:.1f} s")
        enable_chat_route(base, project, ref.workload_slug)
        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/chat/completions"
        for mode in modes:
            isolate(url, key, args.audio, f"{args.audio.stem}.{mode}", mode=mode,
                    lookahead_ms=args.lookahead_ms, background=args.background)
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
