"""Inworld Voice Isolator (offline v1 and realtime v1), 48 kHz voice isolation, as an InferenceKey custom backend.

Inworld Voice Isolator v1 is an Apache-2.0 speech denoiser for 48 kHz audio,
released as two checkpoints of one band-split dual-path network (STFT, 46
bands, attention and Mamba blocks, a complex mask per band):

* ``voice-isolator-v1`` (64M parameters), offline: every frame sees its whole
  8 s chunk; for recordings, at the best quality.
* ``voice-isolator-v1-realtime`` (58M parameters), causal, with 0, 20 or 40 ms
  of look-ahead: for live audio, pushed 20 ms at a time.

Both keep the foreground voice and remove what surrounds it (noise, music, other
voices, the late room tail). They do not restore lost bandwidth (the authors
plan that for v2) and they are not speaker selectors: of two voices at similar
levels, both are usually kept.

This backend wraps the authors' package (``inworld-voice-isolation`` on PyPI,
github.com/inworld-ai/voice-isolator):

``setup()`` (once per process)
    loads both checkpoints (they download from Hugging Face at a pinned
    revision and their checksums are verified by the package), optionally caps
    the memory PyTorch may use on the card (to emulate a smaller GPU), and runs
    half a second of silence through both, as the authors' demo does, so the
    first request does not pay for kernel warm-up.

``process(job)`` (per request)
    takes one recording and returns the isolated voice. ``mode`` picks the
    model: ``offline`` (default) or ``streaming``. In streaming mode the clip is
    pushed into a fresh session ``piece_ms`` at a time, exactly as a microphone
    would deliver it, and the backend reports how long each push took to
    compute: under ``piece_ms`` means the model keeps up with live audio.
    ``streams`` (streaming only) runs that many live calls at once in one
    batched session (the same clip in every lane), one GPU step per tick for
    all of them, to see how many live calls one GPU sustains.

The platform forwards HTTP requests, not live audio streams: a streaming
request is a recorded clip fed piece by piece, which measures what a live
deployment would see on the same card.

Request shapes (options at the top level or in ``extra_body``):

* OpenAI chat: the last user message carries an ``input_audio`` part
  ``{"data": <base64 WAV/FLAC>, "format": "wav"}``.
* Plain fields: ``audio_b64``.

Options: ``mode`` (``offline`` | ``streaming``), ``lookahead_ms`` (streaming:
0, 20 or 40; default 20), ``piece_ms`` (streaming: default 20), ``streams``
(streaming: default 1), ``background`` (also return the removed sound, the
input minus the voice; default false), ``output_sample_rate`` (default 48000;
0 keeps the input rate), ``audio_format`` (``flac`` default, or ``wav``).
A result travels in one platform message of at most 8 MB; FLAC keeps about a
minute of 48 kHz voice plus background well under it.

Settings are class attributes; override them with ``VOICE_ISOLATOR_*``
environment variables or the workload config (keys in lower case).
``device`` is ``auto`` (CUDA when available, else CPU), ``cuda`` or ``cpu``;
``gpu_memory_gb`` caps the GiB PyTorch may allocate on the card (0 = no cap);
``precision`` is ``auto`` (bf16 autocast on CUDA, the training precision,
fp32 on CPU), ``fp32``, ``fp16`` or ``bf16``; ``cpu_threads`` (0 = PyTorch
default).
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result

RATE = 48_000
MODES = ("offline", "streaming")
LOOKAHEAD_MS = (0, 20, 40)


def _log(msg: str) -> None:
    print(f"[voice-isolator-backend] {msg}", file=sys.stderr, flush=True)


def _read_audio(raw: bytes) -> Tuple[np.ndarray, int]:
    """Mono float32 samples and their rate from a WAV / FLAC / OGG file."""
    import soundfile as sf

    try:
        x, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise InvalidInput(f"could not decode the audio (send WAV or FLAC): {e}") from e
    return x.mean(axis=1), int(rate)


def _encode(x: np.ndarray, rate: int, fmt: str) -> bytes:
    import soundfile as sf

    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:  # 16-bit cannot hold samples beyond full scale: scale down, as the authors' save_audio does
        x = x / peak
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="FLAC" if fmt == "flac" else "WAV", subtype="PCM_16")
    return buf.getvalue()


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def _pct(values: List[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(values), q)), 3) if values else 0.0


class VoiceIsolatorBackend(CustomBackend):
    name = "inworld-voice-isolator"
    version = "0.1.1"
    task_type = "text2audio"
    description = "Inworld Voice Isolator v1 (Apache-2.0): 48 kHz voice isolation, offline 64M and realtime 58M"

    hf_repo = "inworld/voice-isolator"
    device = "auto"
    precision = "auto"
    # 0 = no cap. A number caps the GiB PyTorch may allocate on the card (emulates a smaller GPU).
    gpu_memory_gb = 0.0
    cpu_threads = 0
    max_input_seconds = 600.0
    max_streams = 64
    # Results travel in one platform message (8 MB); keep a margin for the JSON around the audio.
    max_result_bytes = 7_000_000

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"VOICE_ISOLATOR_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None or raw == "":
            return default
        return type(default)(raw)

    def setup(self, ctx: BackendContext) -> None:
        for key in ("hf_repo", "device", "precision", "gpu_memory_gb", "cpu_threads", "max_input_seconds"):
            setattr(self, key, self._setting(ctx, key))
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        import torch

        if self.cpu_threads > 0:
            torch.set_num_threads(self.cpu_threads)
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device=cuda but no CUDA GPU is visible")
        self.timings: Dict[str, Any] = {}
        self.peak_mib = 0
        t_setup = time.time()
        if self.device == "cuda":
            threading.Thread(target=self._sample_gpu, daemon=True).start()
            total = torch.cuda.get_device_properties(0).total_memory
            if self.gpu_memory_gb > 0:
                fraction = min(1.0, self.gpu_memory_gb * 2**30 / total)
                torch.cuda.set_per_process_memory_fraction(fraction, 0)
                _log(f"memory cap: {self.gpu_memory_gb} GiB of {total / 2**30:.1f} GiB (fraction {fraction:.3f})")

        from inworld import voice_isolation as vi

        self.vi = vi
        t = time.time()
        # The repository id loads the checkpoint of each mode (downloaded at the revision pinned in the package's
        # registry, checksum verified): voice-isolator-v1 offline, voice-isolator-v1-realtime for streaming.
        self.offline = vi.VoiceIsolator(self.hf_repo, device=self.device, precision=self.precision, mode="offline")
        self.realtime = vi.VoiceIsolator(self.hf_repo, device=self.device, precision=self.precision,
                                         mode="streaming", lookahead_frames=2)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.timings["load_s"] = round(time.time() - t, 1)
        self.params_m = {
            "offline": round(sum(p.numel() for p in self.offline.model.parameters()) / 1e6, 1),
            "realtime": round(sum(p.numel() for p in self.realtime.model.parameters()) / 1e6, 1),
        }
        if self.device == "cuda":
            self.timings["weights_mib_on_gpu"] = int(torch.cuda.memory_allocated() / 2**20)
        self.lock = threading.Lock()  # one request at a time on the device

        # Warm-up: half a second of silence through both models, as the authors' demo does at startup.
        t = time.time()
        silence = np.zeros(RATE // 2, dtype=np.float32)
        self.offline.isolate(silence, RATE)
        s = self.realtime.stream()
        for i in range(0, len(silence), 960):
            s.push(silence[i:i + 960])
        s.flush()
        self.timings["warmup_s"] = round(time.time() - t, 2)
        if self.device == "cuda":
            self.timings["torch_peak_reserved_mib"] = int(torch.cuda.max_memory_reserved() / 2**20)
            self.timings["gpu_used_mib_after_setup"] = _gpu_used_mib()
            self.device_name = torch.cuda.get_device_name(0)
        else:
            self.device_name = f"CPU ({torch.get_num_threads()} threads)"
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        _log(f"ready on {self.device_name}, precision {self.offline.precision}, params {self.params_m}, "
             f"package {vi.__version__}: {self.timings}")

    def _sample_gpu(self) -> None:
        while True:
            used = _gpu_used_mib()
            if used is not None and used > self.peak_mib:
                self.peak_mib = used
            time.sleep(0.25)

    # ---------------------------------------------------------------- inputs

    @staticmethod
    def _audio_from_messages(messages: Any) -> Optional[str]:
        if not isinstance(messages, list):
            return None
        for msg in reversed(messages):
            if not isinstance(msg, dict) or msg.get("role") != "user" or isinstance(msg.get("content"), str):
                continue
            for part in msg.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    return (part.get("input_audio") or {}).get("data")
        return None

    def _parse(self, inp: Dict[str, Any]) -> Dict[str, Any]:
        f: Dict[str, Any] = dict(inp or {})
        f.update(f.pop("extra_body", None) or {})
        data = self._audio_from_messages(f.get("messages")) or f.get("audio_b64")
        if not data or not isinstance(data, str):
            raise InvalidInput("send the audio as an input_audio part of the last user message, or as audio_b64")
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        try:
            raw = base64.b64decode(data)
        except Exception as e:  # noqa: BLE001
            raise InvalidInput(f"audio is not valid base64: {e}") from e
        x, rate = _read_audio(raw)
        if x.size == 0:
            raise InvalidInput("the audio is empty")
        if x.size / rate > self.max_input_seconds:
            raise InvalidInput(f"the audio is {x.size / rate:.0f} s; at most {self.max_input_seconds:.0f} s per request")
        mode = str(f.get("mode") or "offline").lower()
        if mode not in MODES:
            raise InvalidInput(f"mode must be one of {MODES}")
        lookahead = int(f.get("lookahead_ms", 20))
        if lookahead not in LOOKAHEAD_MS:
            raise InvalidInput(f"lookahead_ms must be one of {LOOKAHEAD_MS}")
        piece_ms = float(f.get("piece_ms", 20))
        if not 5 <= piece_ms <= 1000:
            raise InvalidInput("piece_ms must be between 5 and 1000")
        streams = int(f.get("streams", 1))
        if not 1 <= streams <= self.max_streams:
            raise InvalidInput(f"streams must be between 1 and {self.max_streams}")
        fmt = str(f.get("audio_format") or "flac").lower()
        if fmt not in ("flac", "wav"):
            raise InvalidInput("audio_format must be flac or wav")
        out_rate = int(f.get("output_sample_rate", RATE))
        return {"audio": x, "rate": rate, "mode": mode, "lookahead_ms": lookahead, "piece_ms": piece_ms,
                "streams": streams, "background": bool(f.get("background", False)), "format": fmt,
                "output_sample_rate": rate if out_rate == 0 else out_rate}

    # ------------------------------------------------------------------- run

    def _sync(self) -> None:
        if self.device == "cuda":
            import torch

            torch.cuda.synchronize()

    def _offline(self, x48: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._sync()
        t = time.time()
        voice = np.asarray(self.offline.isolate(x48, RATE), dtype=np.float32)
        self._sync()
        took = time.time() - t
        seconds = len(x48) / RATE
        return voice, {"compute_s": round(took, 3), "realtime_factor": round(seconds / took, 1) if took else None}

    def _streaming(self, x48: np.ndarray, f: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.realtime.lookahead_frames = f["lookahead_ms"] // 10
        piece = int(round(RATE * f["piece_ms"] / 1000))
        n = f["streams"]
        # Several live calls share ONE session with a batch dimension ([n, samples]): one GPU step serves them all.
        session = self.realtime.stream()
        outs: List[np.ndarray] = []
        ticks: List[float] = []
        first_out_at = None
        self._sync()
        t0 = time.time()
        for start in range(0, len(x48), piece):
            chunk = x48[start:start + piece]
            batch = np.ascontiguousarray(np.broadcast_to(chunk, (n, len(chunk)))) if n > 1 else chunk
            t = time.perf_counter()
            y = np.asarray(session.push(batch), dtype=np.float32)  # returns on the CPU: the GPU work is done
            ticks.append((time.perf_counter() - t) * 1000)
            outs.append(y[0] if n > 1 else y)
            if first_out_at is None and outs[-1].size:
                first_out_at = start + len(chunk)
        tail = np.asarray(session.flush(), dtype=np.float32)
        outs.append(tail[0] if n > 1 else tail)
        total = time.time() - t0
        voice = np.concatenate(outs)
        budget = f["piece_ms"]
        late = sum(1 for v in ticks if v > budget)
        return voice, {
            "lookahead_ms": f["lookahead_ms"], "piece_ms": budget, "streams": f["streams"], "pushes": len(ticks),
            "push_ms_median": _pct(ticks, 50), "push_ms_p95": _pct(ticks, 95), "push_ms_p99": _pct(ticks, 99),
            "push_ms_max": round(max(ticks), 3) if ticks else 0.0,
            "late_pushes": late, "keeps_up": late == 0 or _pct(ticks, 99) <= budget,
            "per_stream_ms_median": round(_pct(ticks, 50) / f["streams"], 3),
            "first_output_after_ms": round(first_out_at / RATE * 1000, 1) if first_out_at else None,
            "algorithmic_latency_ms": round(self.realtime.latency_samples() / RATE * 1000, 1),
            "compute_s": round(total, 3),
            "realtime_factor": round(len(x48) / RATE * f["streams"] / total, 1) if total else None,
        }

    def _resample(self, x: np.ndarray, src: int, dst: int) -> np.ndarray:
        if src == dst:
            return np.asarray(x, dtype=np.float32)
        import torch

        return self.vi.resample(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), src, dst).numpy()

    def process(self, job: Job) -> Result:
        t0 = time.time()
        f = self._parse(job.input)
        x48 = self._resample(f["audio"], f["rate"], RATE)
        if self.device == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats()
        with self.lock:
            if f["mode"] == "offline":
                voice, timings = self._offline(x48)
            else:
                voice, timings = self._streaming(x48, f)
        n = min(len(voice), len(x48))
        voice = voice[:n]
        background = x48[:n] - voice if f["background"] else None
        out_rate = f["output_sample_rate"]
        if out_rate != RATE:
            voice = self._resample(voice, RATE, out_rate)
            if background is not None:
                background = self._resample(background, RATE, out_rate)
        audio = _encode(voice, out_rate, f["format"])
        bg = _encode(background, out_rate, f["format"]) if background is not None else b""
        omitted = None
        if 4 * (len(audio) + len(bg)) / 3 > self.max_result_bytes:
            bg, omitted = b"", "the background would pass the 8 MB message limit: send a shorter clip"
        if 4 * len(audio) / 3 > self.max_result_bytes:
            raise InvalidInput("the result would pass the 8 MB message limit: send a shorter clip or use flac")
        info: Dict[str, Any] = {}
        if self.device == "cuda":
            import torch

            info = {"gpu_used_mib_peak": self.peak_mib,
                    "torch_peak_allocated_mib": int(torch.cuda.max_memory_allocated() / 2**20),
                    "gpu_memory_cap_gb": self.gpu_memory_gb or None}
        result = {
            "audio_b64": base64.b64encode(audio).decode(),
            "background_b64": base64.b64encode(bg).decode() if bg else None,
            "background_omitted": omitted,
            "format": f["format"],
            "sample_rate": out_rate,
            "seconds": round(n / RATE, 3),
            "mode": f["mode"],
            "model": "voice-isolator-v1" if f["mode"] == "offline" else "voice-isolator-v1-realtime",
            "timings": {**timings, "process_s": round(time.time() - t0, 3)},
            "setup_timings": self.timings,
            "device": self.device_name,
            "precision": self.offline.precision,
            "params_m": self.params_m,
            "runtime": f"inworld-voice-isolation {self.vi.__version__}",
            **info,
        }
        return Result(output=result)
