"""Fish Audio Realtime1-Mini-ATD (automatic turn detection) as an InferenceKey custom backend.

Realtime1-Mini-ATD listens to the caller's side of a call (16 kHz mono) and, for
every 320 ms chunk, says what the caller is doing: silent, speaking, a third
party in the background, or one of five turn events (turn taken / barge-in,
backchannel such as "mm-hm", eager end of turn, resumed, end of turn). The
agent tells it, per chunk, whether its own reply is playing. A voice agent uses
the events to stop talking when it is interrupted, to ignore "mm-hm", to start
drafting a reply early and to commit it when the turn really ends.

The model is 4.86B parameters in bfloat16 (a 32-layer causal audio encoder and
a 32-layer hybrid Gated DeltaNet + attention backbone, about 9.7 GB). The
authors ship its inference code with the weights (``streaming_engine.py`` with
the log-mel front end, the silent preroll and the decode chain in
``decode_chain.py``) and, in github.com/fishaudio/fish-realtime, a server
module (``realtime/atd_server``) that runs many calls on one loaded model with
CUDA graphs. This backend uses their code as it is:

* ``engine="shared"`` (default): the authors' ``SharedModel`` from
  ``atd_server/engine.py``; up to ``max_calls`` calls share one model, their
  waiting chunks run in one forward pass replayed from CUDA graphs.
* ``engine="reference"``: one ``AtdStreamingEngine`` from the model repository
  (PyTorch SDPA, one call at a time), the path the authors' reference fixtures
  were made with.

``setup()`` downloads the model repository at a pinned revision (and, for the
shared engine, the two server files at a pinned commit), loads the model on the
GPU and warms it up.

``process(job)`` replays one or more recorded calls through the model, chunk by
chunk, exactly as a live call would arrive (the same 5,120 + 240 samples per
chunk), and returns the turn events with their times, one tick per chunk and
the time the model took per chunk.

Request (options at the top level or in ``extra_body``):

* audio: an ``input_audio`` part of the last user message (chat route; one call
  per part), or ``audio_b64``, or ``calls``: a list of
  ``{"audio_b64": ..., "playing": [[from_s, to_s], ...], "name": ...}``.
  WAV, FLAC, OGG or MP3, any rate (resampled to 16 kHz mono). Send the caller's
  audio as recorded: no peak normalisation.
* ``playing``: seconds in which the assistant's reply is playing, e.g.
  ``[[2.0, 5.5]]``.
* ``sample``: ``"speech"`` or ``"multiturn"`` runs the authors' bundled example
  instead (with the assistant spans of their reference fixture) and compares
  every chunk with that fixture.
* ``copies``: run the same call N times at once (shared engine), to measure N
  callers on one card without sending the audio N times.
* ``pace``: ``"fast"`` (default: chunks as fast as the GPU takes them) or
  ``"realtime"`` (one chunk every 320 ms, as on a live line).
* ``ticks``: ``"events"`` (only chunks where something happens), ``"all"`` or
  ``"none"``.

Settings are class attributes; override them with ``ATD_IK_*`` environment
variables or the workload config (keys in lower case): ``engine``,
``max_calls``, ``gpu_memory_fraction`` (0 = no cap; e.g. 0.5 on a 24 GB card
emulates 12 GB), ``hf_revision``.

License: the weights are under the Fish Audio Community License 1.1 (research,
non-commercial and commercial use below USD 500,000 yearly revenue; a hosted
turn-detection API for third parties always needs a written license from Fish
Audio); the inference code that ships with them is Apache-2.0.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result

RATE = 16_000
CHUNK = 5_120          # samples per 320 ms chunk
LOOKAHEAD = 240        # a chunk is complete 15 ms after its end
CHUNK_S = CHUNK / RATE
SAMPLES = {"speech": ("examples/sample_speech.wav", "examples/reference_chunks_preroll4.jsonl"),
           "multiturn": ("examples/sample_multiturn.wav", "examples/reference_chunks_multiturn_reset.jsonl")}
ATTRIBUTION = "Fish Audio Realtime1-Mini-ATD by Fish Audio (Fish Audio Community License 1.1)"


def _log(msg: str) -> None:
    print(f"[fish-atd-backend] {msg}", file=sys.stderr, flush=True)


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def _pct(values: List[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(values), q)), 1) if values else 0.0


def _read_audio(raw: bytes) -> np.ndarray:
    """16 kHz mono float32 in [-1, 1], at the level it was recorded (no normalisation)."""
    import soundfile as sf

    try:
        x, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise InvalidInput(f"could not decode the audio (send WAV, FLAC, OGG or MP3): {e}") from e
    x = x.mean(axis=1)
    if rate != RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(rate), RATE)
        x = resample_poly(x, RATE // g, int(rate) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


class FishAtdBackend(CustomBackend):
    name = "fish-realtime1-mini-atd"
    version = "0.1.0"
    task_type = "audio2text"
    description = "Fish Audio Realtime1-Mini-ATD: turn detection every 320 ms of caller audio (4.9B, bf16)"

    # Pinned upstream: the revisions this example was tested with.
    hf_repo = "fishaudio/realtime1-mini-atd"
    hf_revision = "3fd38d6f911f669452215168e4f97811acee70f7"
    server_commit = "ceea83b62f9d3e9fa6ca435959dae453dea0077c"   # github.com/fishaudio/fish-realtime
    engine = "shared"            # "shared" (authors' multi-call server engine) or "reference"
    max_calls = 8                # calls at once on the shared engine (about 0.6 GB of GPU memory each)
    gpu_memory_fraction = 0.0    # 0 = no cap
    max_seconds = 600.0          # per call

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"ATD_IK_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None:
            return default
        return type(default)(raw)

    def _fetch_server(self, cache: Path) -> Path:
        """The authors' atd_server engine and events modules, at a pinned commit (no aiohttp needed for these two)."""
        pkg = cache / f"fish-realtime-{self.server_commit[:12]}" / "atd_server"
        pkg.mkdir(parents=True, exist_ok=True)
        for name in ("engine.py", "events.py"):
            dst = pkg / name
            if not dst.is_file():
                url = f"https://raw.githubusercontent.com/fishaudio/fish-realtime/{self.server_commit}/realtime/atd_server/{name}"
                with urllib.request.urlopen(url, timeout=60) as r:
                    dst.write_bytes(r.read())
        (pkg / "__init__.py").touch()
        return pkg.parent

    def setup(self, ctx: BackendContext) -> None:
        for key in ("hf_repo", "hf_revision", "server_commit", "engine", "max_calls", "gpu_memory_fraction",
                    "max_seconds"):
            setattr(self, key, self._setting(ctx, key))
        if self.engine not in ("shared", "reference"):
            raise RuntimeError(f"engine must be shared or reference, not {self.engine!r}")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        cache = Path(os.environ.get("ATD_IK_CACHE_DIR", Path.home() / ".cache" / "fish-atd-backend"))
        home = cache / f"realtime1-mini-atd-{self.hf_revision[:12]}"
        self.home = home
        self.timings: Dict[str, Any] = {}
        t_setup = time.time()

        t = time.time()
        from huggingface_hub import snapshot_download

        snapshot_download(self.hf_repo, revision=self.hf_revision, local_dir=str(home))
        server_root = self._fetch_server(cache)
        self.timings["download_s"] = round(time.time() - t, 1)

        import torch

        self.torch = torch
        if self.gpu_memory_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction, 0)
        total = torch.cuda.get_device_properties(0).total_memory
        self.device_name = torch.cuda.get_device_name(0)
        self.cap_gib = round(total * (self.gpu_memory_fraction or 1.0) / 2**30, 1)
        sys.path.insert(0, str(home))
        sys.path.insert(0, str(server_root))
        from atd_server.events import SHORT, VOICE, TurnEvents  # noqa: F401
        from audio_mel import chunk_available_at_samples

        self.SHORT, self.VOICE, self.TurnEvents = SHORT, VOICE, TurnEvents
        self.chunk_available_at_samples = chunk_available_at_samples

        t = time.time()
        if self.engine == "shared":
            from atd_server.engine import SharedModel

            self.shared = SharedModel(str(home), self.max_calls)       # loads, warms up, records CUDA graphs
            self.turn_names = self.shared.engine.turn_names
        else:
            from streaming_engine import AtdStreamingEngine

            self.ref = AtdStreamingEngine(str(home), device="cuda", attn_implementation="sdpa", preroll_chunks=4)
            self.ref.warmup()
            self.turn_names = self.ref.turn_names
            self.max_calls = 1
        torch.cuda.synchronize()
        self.timings["load_s"] = round(time.time() - t, 1)
        self.lock = threading.Lock()
        self.params_b = 4.864
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        self.timings["gpu_used_mib_after_setup"] = _gpu_used_mib()
        self.timings["torch_allocated_mib_after_setup"] = round(torch.cuda.memory_allocated() / 2**20)
        _log(f"ready: engine={self.engine} max_calls={self.max_calls} device={self.device_name} "
             f"cap={self.cap_gib} GiB {json.dumps(self.timings)}")

    # ---------------------------------------------------------------- one call

    def _run_call(self, engine, pcm: np.ndarray, spans: List[Tuple[float, float]], pace: str,
                  keep_probs: bool) -> Dict[str, Any]:
        """Feed one recorded call chunk by chunk, like the authors' quickstart and server do."""
        n_chunks = max(0, (len(pcm) - LOOKAHEAD) // CHUNK)
        turns = self.TurnEvents()
        ticks, events, ms = [], [], []
        fed, t0 = 0, time.perf_counter()
        for k in range(n_chunks):
            need = self.chunk_available_at_samples(k)
            if pace == "realtime":                     # the chunk's audio exists 15 ms after its end
                wait = t0 + need / RATE - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            lo, hi = k * CHUNK_S, (k + 1) * CHUNK_S       # the authors' rule: a span covering >= 160 ms of the chunk
            playing = any(min(hi, b) - max(lo, a) >= 0.16 - 1e-9 for a, b in spans)
            started = time.perf_counter()
            res = engine.step(pcm[fed:need], playing=playing)
            took = (time.perf_counter() - started) * 1000.0
            fed = need
            ms.append(took)
            p = dict(zip((self.SHORT[n] for n in self.turn_names), res.probs))
            token = self.SHORT[res.decoded_token]
            evs = turns.step(k, token, res.state_machine_rule, playing)
            if res.reset_due is not None:
                evs.append(turns.context_reset(res.reset_due.reason, res.reset_due.ctx_chunks))
            tick = {"k": k, "end_s": round((k + 1) * CHUNK_S, 2), "playing": playing,
                    "raw": self.SHORT[res.raw_token], "token": token, "rule": res.state_machine_rule,
                    "p_eot": round(p["eager"] + p["turn_end"], 4), "p_speak": round(sum(p[t] for t in self.VOICE), 4),
                    "ms": round(took, 1)}
            if keep_probs:
                tick["probs"] = dict(zip(self.turn_names, res.probs))
                tick["decoded_full"] = res.decoded_token
                tick["raw_full"] = res.raw_token
            if evs:
                tick["events"] = evs
                for e in evs:
                    events.append({"t_s": tick["end_s"], **e})
            ticks.append(tick)
        wall = time.perf_counter() - t0
        return {"ticks": ticks, "events": events, "chunks": n_chunks, "audio_s": round(n_chunks * CHUNK_S, 2),
                "wall_s": round(wall, 2), "ms_p50": _pct(ms, 50), "ms_p90": _pct(ms, 90), "ms_p99": _pct(ms, 99),
                "ms_max": round(max(ms), 1) if ms else 0.0, "chunks_over_320ms": int(sum(m > 320 for m in ms))}

    # ---------------------------------------------------------------- inputs

    @staticmethod
    def _audio_parts(messages: Any) -> List[str]:
        if not isinstance(messages, list):
            return []
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return [(p.get("input_audio") or {}).get("data") for p in (msg.get("content") or [])
                        if isinstance(p, dict) and p.get("type") == "input_audio"]
        return []

    @staticmethod
    def _spans(raw: Any) -> List[Tuple[float, float]]:
        out = []
        for s in raw or []:
            if not (isinstance(s, (list, tuple)) and len(s) == 2):
                raise InvalidInput("playing must be a list of [from_s, to_s] pairs")
            a, b = float(s[0]), float(s[1])
            if not (0 <= a < b):
                raise InvalidInput(f"bad playing span {s}")
            out.append((a, b))
        return out

    def _decode(self, data: Any) -> np.ndarray:
        if not data or not isinstance(data, str):
            raise InvalidInput("send the caller audio as an input_audio part, as audio_b64, or as calls[].audio_b64")
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        try:
            raw = base64.b64decode(data)
        except Exception as e:  # noqa: BLE001
            raise InvalidInput(f"audio is not valid base64: {e}") from e
        pcm = _read_audio(raw)
        if len(pcm) < CHUNK + LOOKAHEAD:
            raise InvalidInput("the audio is shorter than one 320 ms chunk")
        if len(pcm) / RATE > self.max_seconds:
            raise InvalidInput(f"a call may last at most {self.max_seconds:.0f} s")
        return pcm

    def _parse(self, inp: Dict[str, Any]) -> Dict[str, Any]:
        f: Dict[str, Any] = dict(inp or {})
        f.update(f.pop("extra_body", None) or {})
        calls: List[Dict[str, Any]] = []
        fixture = None
        if f.get("sample"):
            if f["sample"] not in SAMPLES:
                raise InvalidInput(f"sample must be one of {sorted(SAMPLES)}")
            wav, ref = SAMPLES[f["sample"]]
            import soundfile as sf

            pcm, _ = sf.read(str(self.home / wav), dtype="float32")
            fixture = [json.loads(line) for line in (self.home / ref).read_text().splitlines() if line.strip()]
            # The assistant spans of the authors' fixture, rebuilt from its per-chunk state column.
            spans, start = [], None
            for row in fixture:
                on = row["state"] == "<|asst_playing|>"
                if on and start is None:
                    start = row["chunk"] * CHUNK_S
                if not on and start is not None:
                    spans.append((start, row["chunk"] * CHUNK_S)); start = None
            if start is not None:
                spans.append((start, len(fixture) * CHUNK_S))
            calls.append({"name": f"sample_{f['sample']}", "pcm": pcm, "spans": spans})
        elif isinstance(f.get("calls"), list):
            for i, c in enumerate(f["calls"]):
                calls.append({"name": str(c.get("name") or f"call-{i + 1}"), "pcm": self._decode(c.get("audio_b64")),
                              "spans": self._spans(c.get("playing"))})
        else:
            parts = self._audio_parts(f.get("messages")) or [f.get("audio_b64")]
            for i, data in enumerate(parts):
                calls.append({"name": f"call-{i + 1}", "pcm": self._decode(data), "spans": self._spans(f.get("playing"))})
        copies = int(f.get("copies", 1))
        if copies < 1:
            raise InvalidInput("copies must be 1 or more")
        if copies > 1:
            calls = [dict(c, name=f"{c['name']}#{j + 1}") for c in calls for j in range(copies)]
        if len(calls) > self.max_calls and self.engine == "shared":
            raise InvalidInput(f"this workload takes at most {self.max_calls} calls at once (max_calls)")
        pace = str(f.get("pace", "fast"))
        if pace not in ("fast", "realtime"):
            raise InvalidInput("pace must be fast or realtime")
        ticks = str(f.get("ticks", "events"))
        if ticks not in ("events", "all", "none"):
            raise InvalidInput("ticks must be events, all or none")
        return {"calls": calls, "pace": pace, "ticks": ticks, "fixture": fixture}

    # ---------------------------------------------------------------- verify

    @staticmethod
    def _verify(ticks: List[Dict[str, Any]], fixture: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = min(len(ticks), len(fixture))
        raw = sum(ticks[i]["raw_full"] == fixture[i]["raw"] for i in range(n))
        dec = sum(ticks[i]["decoded_full"] == fixture[i]["decoded"] for i in range(n))
        diff = max((abs(ticks[i]["probs"][k] - v) for i in range(n) for k, v in fixture[i]["probs"].items()), default=0.0)
        return {"chunks": n, "fixture_chunks": len(fixture), "raw_match": f"{raw}/{n}", "decoded_match": f"{dec}/{n}",
                "max_prob_abs_diff": round(diff, 5), "pass_default_tolerance": raw == n and dec == n and diff <= 0.05}

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        t0 = time.time()
        req = self._parse(job.input)
        keep = req["fixture"] is not None
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        with self.lock:
            if self.engine == "shared":
                engines = []
                try:
                    for _ in req["calls"]:
                        e = self.shared.open()
                        if e is None:
                            raise InvalidInput("all call places are in use")
                        engines.append(e)

                    def one(i: int) -> Dict[str, Any]:
                        torch.set_num_threads(1)
                        c = req["calls"][i]
                        return self._run_call(engines[i], c["pcm"], c["spans"], req["pace"], keep)

                    with ThreadPoolExecutor(len(engines)) as pool:
                        results = list(pool.map(one, range(len(engines))))
                finally:
                    for e in engines:
                        self.shared.close(e)
            else:
                results = []
                for c in req["calls"]:
                    self.ref.reset()
                    results.append(self._run_call(self.ref, c["pcm"], c["spans"], req["pace"], keep))
        out_calls = []
        for c, r in zip(req["calls"], results):
            item = {"name": c["name"], "playing": [list(s) for s in c["spans"]], **r}
            if req["fixture"] is not None:
                item["fixture_check"] = self._verify(r["ticks"], req["fixture"])
                for t in r["ticks"]:
                    t.pop("probs", None); t.pop("decoded_full", None); t.pop("raw_full", None)
            if req["ticks"] == "events":
                item["ticks"] = [t for t in r["ticks"] if t.get("events") or t["raw"] not in ("silent", "speak")
                                 or t["token"] not in ("silent", "speak")]
            elif req["ticks"] == "none":
                item.pop("ticks")
            out_calls.append(item)
        all_ms_p50 = [c["ms_p50"] for c in out_calls]
        return Result(output={
            "calls": out_calls,
            "summary": {"calls": len(out_calls), "pace": req["pace"], "wall_s": round(time.time() - t0, 2),
                        "ms_p50_median": float(np.median(all_ms_p50)) if all_ms_p50 else 0.0,
                        "ms_p99_max": max((c["ms_p99"] for c in out_calls), default=0.0),
                        "chunks_over_320ms": sum(c["chunks_over_320ms"] for c in out_calls)},
            "gpu": {"device": self.device_name, "cap_gib": self.cap_gib,
                    "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                    "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20),
                    "nvidia_smi_used_mib": _gpu_used_mib()},
            "runtime": {"engine": self.engine, "max_calls": self.max_calls, "setup": self.timings,
                        "params_b": self.params_b},
            "model": f"{self.hf_repo}@{self.hf_revision[:12]}",
            "attribution": ATTRIBUTION,
        })
