"""Whose turn is it? **Fish Audio Realtime1-Mini-ATD** turn detection on a private NVIDIA GPU.

The canonical SDK shape (ensure() -> wait_until_ready() -> call -> delete()),
varying one axis vs the other examples: the backend is a **custom Python
backend** (`fish-realtime1-mini-atd`, published with publish.py) that runs the
inference code Fish Audio ships with the weights, plus their multi-call server
engine, because no built-in backend serves a streaming turn detector.

The script makes three calls to the workload:
  1. the authors' own 34.5 s multi-turn example, compared chunk by chunk with
     their reference output (fixture),
  2. inputs/support-call.flac: the caller's side of a 27.5 s phone call to a
     support line (synthetic voice), with the three moments the agent is
     talking, and checks the events against inputs/support-call.json
     (a question ends, "mm-hmm" while the agent talks, a pause in the middle of
     an account number, a barge-in, "yeah" while the agent talks),
  3. the same call as a phone line would carry it (300-3400 Hz, 8 kHz, noise).
`python main.py --callers 8` also replays 8 copies of the call at once, at the
pace of a live line (one chunk every 320 ms), and prints the time per chunk.

Run:  cp .env.example .env  # fill in real values
      python publish.py     # once, uploads the backend to your tenant
      python main.py [--callers N]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import requests

from inferencekey import ExecutionPolicy, InferenceKeyError, ManagementClient, WorkloadSpec

HERE = Path(__file__).resolve().parent
SLUG = os.environ.get("ATD_WORKLOAD_SLUG", "fish-atd")
BACKEND_SLUG = os.environ.get("ATD_BACKEND_SLUG", "fish-realtime1-mini-atd")
OUT_DIR = HERE / "outputs"


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def enable_chat_route(base: str, project: str, slug: str) -> None:
    """Turn on the workload's `chat` endpoint (custom backends start with jobs only)."""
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


def detect(url: str, key: str, name: str, extra: dict, audio: Path | None = None) -> dict:
    """One request: the caller audio as an input_audio part, the options in extra_body."""
    content: list = [{"type": "text", "text": "turn detection"}]
    if audio is not None:
        content.insert(0, {"type": "input_audio", "input_audio": {
            "data": base64.b64encode(audio.read_bytes()).decode(), "format": audio.suffix.lstrip(".")}})
    body = {"model": "default", "messages": [{"role": "user", "content": content}], "extra_body": extra}
    t = time.time()
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    rt = time.time() - t
    msg = r.json()["choices"][0]["message"]["content"]
    out = msg if isinstance(msg, dict) else json.loads(msg)
    out["round_trip_s"] = round(rt, 2)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(out, indent=1))
    return out


def print_call(call: dict) -> None:
    print(f"  {call['name']}: {call['audio_s']} s of audio, {call['chunks']} chunks in {call['wall_s']} s; "
          f"per chunk p50 {call['ms_p50']} ms, p99 {call['ms_p99']} ms, max {call['ms_max']} ms")
    for e in call["events"]:
        extra = {k: v for k, v in e.items() if k not in ("t_s", "type")}
        print(f"    {e['t_s']:6.2f} s  {e['type']:13s} {json.dumps(extra) if extra else ''}")
    if call.get("fixture_check"):
        print(f"    vs the authors' reference output: {json.dumps(call['fixture_check'])}")


def check_expectations(call: dict, truth: dict) -> list[str]:
    """Compare the events with what a voice agent should see in this call."""
    ev, lines = call["events"], []
    starts = [e for e in ev if e["type"] == "turn_start"]
    ends = [e for e in ev if e["type"] == "turn_end"]
    for x in truth["expect"]:
        if "after" in x:
            hit = [e for e in ends if x["after"] <= e["t_s"] <= x["after"] + x["within_s"]]
            ok, note = bool(hit), (f"turn_end at {hit[0]['t_s']} s, {hit[0]['t_s'] - x['after']:.2f} s after speech"
                                   if hit else "no turn_end in time")
        elif "at" in x:
            hit = [e for e in starts if x["at"] <= e["t_s"] <= x["at"] + x["within_s"]]
            ok, note = bool(hit), (f"turn_start ({hit[0].get('how')}) at {hit[0]['t_s']} s" if hit else "missed")
        else:
            a, b = x["window"]
            kind = "turn_end" if x["id"] == "PAUSE" else "turn_start"
            bad = [e for e in ev if e["type"] == kind and a <= e["t_s"] <= b + 0.4]
            ok, note = not bad, (f"unwanted {kind} at {bad[0]['t_s']} s" if bad else "nothing, as it should")
        lines.append(f"    [{'ok' if ok else 'MISS'}] {x['id']}: {x['what']}: {note}")
    return lines


def main() -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--callers", type=int, default=0, help="also replay N copies of the call at once, at live pace")
    args = ap.parse_args()
    mgmt = ManagementClient.from_env()
    env = {k: os.environ[k] for k in ("ATD_IK_ENGINE", "ATD_IK_MAX_CALLS", "ATD_IK_GPU_MEMORY_FRACTION")
           if os.environ.get(k)}
    spec = WorkloadSpec(
        name="Fish Audio Realtime1-Mini-ATD turn detection",
        slug=SLUG,
        model="fishaudio/realtime1-mini-atd",
        backend=BACKEND_SLUG,  # a custom backend slug instead of a Backend enum
        task_type="audio2text",
        worker_id=os.environ["IK_WORKER_ID"],
        # Private + fixed: one always-on replica on your GPU until delete() runs.
        execution_policy=ExecutionPolicy.FIXED,
        # The first start installs PyTorch and downloads about 9.75 GB of weights.
        config={"ready_timeout_secs": 2400, "request_timeout_secs": 900, "env": env},
    )
    base = os.environ.get("INFERENCEKEY_BASE_URL", "https://cloud.inferencekey.com").rstrip("/")
    project = os.environ["INFERENCEKEY_PROJECT"]
    key = os.environ["INFERENCEKEY_API_KEY"]
    try:
        t0 = time.time()
        ref = mgmt.ensure(spec)
        print(f"ensured {ref.project_slug}/{ref.workload_slug}")
        print("waiting for the worker to become ready (first start installs PyTorch and downloads the weights)...")
        mgmt.wait_until_ready(ref.workload_slug, timeout=3600)
        print(f"ready after {time.time() - t0:.1f} s")
        enable_chat_route(base, project, ref.workload_slug)
        url = f"{base}/endpoint/{project}/{ref.workload_slug}/v1/chat/completions"

        out = detect(url, key, "authors-multiturn", {"sample": "multiturn", "ticks": "all"})
        print(f"1. the authors' example (round trip {out['round_trip_s']} s, {out['gpu']['device']}):")
        print_call(out["calls"][0])

        truth = json.loads((HERE / "inputs" / "support-call.json").read_text())
        for n, (name, f) in enumerate((("support-call", "support-call.flac"),
                                       ("support-call-phone", "support-call-phone.flac")), start=2):
            out = detect(url, key, name, {"playing": truth["playing"], "ticks": "all"}, HERE / "inputs" / f)
            print(f"{n}. {name} (round trip {out['round_trip_s']} s):")
            print_call(out["calls"][0])
            print("\n".join(check_expectations(out["calls"][0], truth)))

        if args.callers > 1:
            out = detect(url, key, f"callers-{args.callers}",
                         {"playing": truth["playing"], "copies": args.callers, "pace": "realtime", "ticks": "none"},
                         HERE / "inputs" / "support-call.flac")
            s = out["summary"]
            print(f"{args.callers} callers at once, live pace: median p50 {s['ms_p50_median']} ms per chunk, "
                  f"worst p99 {s['ms_p99_max']} ms, {s['chunks_over_320ms']} chunks over 320 ms; "
                  f"GPU memory peak {out['gpu']['torch_peak_allocated_mib']} MiB (PyTorch)")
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
