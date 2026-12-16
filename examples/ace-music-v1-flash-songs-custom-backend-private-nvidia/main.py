"""Whole songs with vocals from a description and lyrics: **ACE Music V1 Flash** on a private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`ace-music-v1-flash`, published with publish.py) that runs the
authors' `acemusic` service next to it, because no built-in backend serves
ACE Music V1 Flash.

The script asks the workload for three songs on its `/v1/audio/speech` route
(enabled by default on a text2audio workload; `input` is the description of the
song, the other fields ride next to it):
  1. an English song with lyrics,
  2. a Spanish song with lyrics,
  3. an instrumental (no lyrics).
The MP3 files (48 kHz stereo, -16 LUFS) land in ./outputs.

ACE Music V1 Flash is made by ACE Music (https://acemusic.ai) and released under
the ACE Music v1 Flash Community License; see README.md before you build on it.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

SLUG = os.environ.get("ACEMUSIC_WORKLOAD_SLUG", "ace-music-flash")
BACKEND_SLUG = os.environ.get("ACEMUSIC_BACKEND_SLUG", "ace-music-v1-flash")
OUT_DIR = Path(__file__).resolve().parent / "outputs"

SONGS = [
    {
        "name": "1-english-lyrics",
        "input": "Upbeat indie rock, bright female vocal, jangly electric guitars, driving drums, 128 BPM, summer road trip",
        "lyrics": "[Verse]\nWindows down on the coastal road\nRadio humming the songs we know\n"
                  "Every mile is a little lighter\nEvery light on the shore burns brighter\n\n"
                  "[Chorus]\nDrive on, drive on, into the evening sun\n"
                  "We are not done, no, we are not done",
        "duration": 60,
        "language": "en",
    },
    {
        "name": "2-spanish-lyrics",
        "input": "Latin pop, warm male vocal, nylon guitar, light percussion, 100 BPM, hopeful",
        "lyrics": "[Verse]\nCamino lento por la ciudad\nLas luces cantan su verdad\n"
                  "Y en cada esquina vuelvo a empezar\n\n"
                  "[Chorus]\nQuédate un poco más\nQue la noche no se va",
        "duration": 60,
        "language": "es",
    },
    {
        "name": "3-instrumental",
        "input": "Instrumental synthwave, analog pads, arpeggiated bass, steady drum machine, 110 BPM, calm game menu music",
        "lyrics": "",
        "duration": 45,
    },
]


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def make_song(url: str, key: str, name: str, seed: int = 7, **fields: Any) -> Path:
    """One song: the description goes in `input`; lyrics, duration and language ride next to it."""
    body = {"model": "default", "response_format": "mp3", "seed": seed, **fields}
    t = time.time()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    elapsed = time.time() - t
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"{name}.mp3"
    path.write_bytes(r.content)
    print(f"wrote {path.name}: {len(r.content) / 1e6:.2f} MB, asked for {fields.get('duration', 'auto')} s of music, "
          f"{elapsed:.1f} s round trip")
    return path


def main() -> int:
    _load_dotenv()
    mgmt = ManagementClient.from_env()
    precision = os.environ.get("ACEMUSIC_IK_PRECISION", "int8")
    env = {"ACEMUSIC_IK_PRECISION": precision}
    for extra in ("ACEMUSIC_IK_STAGED", "ACEMUSIC_IK_EXTRA_SERVE_ARGS", "ACEMUSIC_LOW_VRAM", "ACEMUSIC_DECODER_HALF",
                  "ACEMUSIC_SPLIT_VOCAB"):
        if os.environ.get(extra):
            env[extra] = os.environ[extra]
    spec = WorkloadSpec(
        name="ACE Music V1 Flash songs",
        slug=SLUG,
        model="ACE-Music/ACE-Music-V1-Flash",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        task_type="text2audio",
        worker_id=os.environ["IK_WORKER_ID"],
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
        # The first start installs the acemusic environment (torch + vLLM) and downloads about 9.3 GB.
        config={"ready_timeout_secs": 2400, "request_timeout_secs": 600, "env": env},
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    project = os.environ["INFERENCEKEY_PROJECT"]
    key = os.environ["INFERENCEKEY_API_KEY"]
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug} (language model {precision})")
        print("waiting for the worker to become ready (first start installs acemusic and downloads the weights)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")
        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/audio/speech"
        for song in SONGS:
            fields = dict(song)
            make_song(url, key, fields.pop("name"), **fields)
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
