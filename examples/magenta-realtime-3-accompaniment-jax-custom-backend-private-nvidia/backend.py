"""Magenta RealTime 3 (Google DeepMind) audio-to-audio accompaniment as an InferenceKey custom backend.

Magenta RealTime 3 listens to a track and plays along with it: for every 40 ms
frame of input it writes one 40 ms frame of accompaniment (48 kHz stereo), in a
role you choose (bass, drums, other or a mix of them) and a style you describe
in words ("funk bass", "brushed jazz drums"). Three models work together:

* **SpectroStream** turns the input into tokens (8 RVQ levels per frame) and the
  generated tokens back into audio,
* **MusicCoCa** turns the style text into 12 style tokens,
* a **2.3B streaming encoder-decoder** (10-layer encoder and 10-layer temporal
  decoder at 3072 dims, 6-layer depth decoder for the 12 RVQ tokens of each
  output frame) writes the accompaniment, one frame per input frame.

The authors run it live on Apple Silicon (MLX, C++ engine, AU plugin). On NVIDIA
they ship the ``magenta-rt`` Python library with a JAX backend for offline
generation, whose ``generate()`` only takes a fixed conditioning (no input
track). This backend keeps the library's model, checkpoint, conditioning
builder and compiled streaming step, and adds the part the A2A path needs on
JAX: it encodes the input with the library's JAX SpectroStream encoder (weights
from ``resources/spectrostream``) and feeds the input tokens of each frame to
the step, the way the library's MLX ``MagentaRTA2AMlxfn.generate()`` does.

``setup()`` (once per process)
    downloads only what the JAX path loads from Hugging Face at a pinned
    revision (``checkpoints/mrt3_base.safetensors`` 9.5 GB, MusicCoCa 0.96 GB,
    the SpectroStream encoder, quantizer and decoder 0.3 GB; it skips the
    2.9 GB of MLX exports), builds the model, compiles the streaming step, and
    plays one second of silence through it.

``process(job)`` (per request)
    decodes the input (WAV, FLAC, OGG or MP3, any rate, mono or stereo),
    resamples it to 48 kHz stereo, encodes it, embeds the style, and generates
    one output frame per input frame, timing every frame. It returns the
    accompaniment alone and, by default, a mix of input and accompaniment.

Request shapes (options at the top level or in ``extra_body``):

* OpenAI chat: the last user message carries an ``input_audio`` part
  ``{"data": <base64 audio>, "format": "wav"}`` and, optionally, a text part
  with the style prompt.
* Plain fields: ``audio_b64`` and ``prompt``.

Options: ``prompt`` (style text, default "bass guitar"), ``role`` (``bass``,
``drums``, ``other``, ``bass+drums``, ``bass+other``, ``drums+other``,
``bass+drums+other``; empty = masked), ``temperature`` (1.0), ``top_k`` (30),
``cfg_musiccoca`` (1.4), ``cfg_audio`` (0.6), ``cfg_role`` (3.6): the authors'
recommended starting point; ``style_rvq_levels`` (6), ``mix`` (true),
``mix_offset_frames`` (8: the model is trained to play 8 frames,
320 ms, ahead of what it has heard, so offline its frame i belongs 8 frames
after input frame i), ``mix_gain`` (1.0), ``audio_format`` (``mp3``
default, ``flac`` or ``wav``), ``max_seconds`` guard (60 s of input).
An answer travels in one platform message of at most 8 MiB: MP3 keeps a
minute of accompaniment plus mix well under it.

Settings are class attributes; override them with ``MRT3_IK_*`` environment
variables or the workload config (keys in lower case). ``kernel_dtype`` is
``float32`` (the checkpoint as published) or ``bfloat16`` (the 2-D weight
matrices are stored in bf16, half the memory; the model computes in bf16
either way). ``gpu_memory_fraction`` caps the share of the card JAX may use
(0 = no cap, memory grows on demand), to emulate a smaller GPU.

License: the code of magenta-rt is Apache-2.0 and the weights are CC-BY-4.0
(Google LLC); credit "Magenta RealTime 3 by Google DeepMind" where you use it.
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result

RATE = 48_000
FRAME = 1920  # samples per 40 ms frame at 48 kHz (25 frames per second)
ROLES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")
FORMATS = ("mp3", "flac", "wav")
ATTRIBUTION = "Magenta RealTime 3 by Google DeepMind (CC-BY-4.0)"


def _log(msg: str) -> None:
    print(f"[magenta-rt3-backend] {msg}", file=sys.stderr, flush=True)


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def _read_audio(raw: bytes) -> np.ndarray:
    """48 kHz stereo float32 [n, 2] from a WAV / FLAC / OGG / MP3 file, cut to whole 40 ms frames."""
    import soundfile as sf

    try:
        x, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise InvalidInput(f"could not decode the audio (send WAV, FLAC, OGG or MP3): {e}") from e
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    if rate != RATE:
        import librosa

        x = librosa.resample(x.T, orig_sr=rate, target_sr=RATE, res_type="soxr_hq").T
    n = (x.shape[0] // FRAME) * FRAME
    return np.ascontiguousarray(x[:n], dtype=np.float32)


def _encode(x: np.ndarray, fmt: str) -> bytes:
    import soundfile as sf

    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    buf = io.BytesIO()
    if fmt == "mp3":
        sf.write(buf, x, RATE, format="MP3", subtype="MPEG_LAYER_III")
    else:
        sf.write(buf, x, RATE, format="FLAC" if fmt == "flac" else "WAV", subtype="PCM_16")
    return buf.getvalue()


def _pct(values: List[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(values), q)), 2) if values else 0.0


class MagentaRT3Backend(CustomBackend):
    name = "magenta-realtime-3"
    version = "0.1.2"
    task_type = "text2audio"
    description = "Magenta RealTime 3 (Google DeepMind, CC-BY-4.0): live accompaniment, audio in, 48 kHz stereo out (JAX)"

    # Pinned upstream: the Hugging Face revision this example was tested with.
    hf_repo = "google/magenta-realtime-3"
    hf_revision = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"
    # float32 = the checkpoint as published; bfloat16 = 2-D weight matrices kept in bf16 (half the memory).
    kernel_dtype = "float32"
    # Share of the card JAX may use (0 = no cap; memory grows on demand). E.g. 0.5 on a 24 GB card = 12 GB.
    gpu_memory_fraction = 0.0
    # Sampling defaults: the authors' recommended starting point.
    temperature = 1.0
    top_k = 30
    cfg_musiccoca = 1.4
    cfg_audio = 0.6
    cfg_role = 3.6
    style_rvq_levels = 6
    # Input guard: a minute of input per request.
    max_seconds = 60.0

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"MRT3_IK_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None:
            return default
        if isinstance(default, bool):
            return str(raw).lower() in ("1", "true", "yes", "on")
        return type(default)(raw)

    def _download(self, home: Path) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            self.hf_repo, revision=self.hf_revision, local_dir=str(home),
            allow_patterns=["checkpoints/mrt3_base.safetensors", "resources/musiccoca/*",
                            "resources/spectrostream/encoder.safetensors",
                            "resources/spectrostream/quantizer.safetensors",
                            "resources/spectrostream/decoder.safetensors"],
        )

    def setup(self, ctx: BackendContext) -> None:
        for key in ("hf_repo", "hf_revision", "kernel_dtype", "gpu_memory_fraction", "temperature", "top_k",
                    "cfg_musiccoca", "cfg_audio", "cfg_role", "style_rvq_levels", "max_seconds"):
            setattr(self, key, self._setting(ctx, key))
        if self.kernel_dtype not in ("float32", "bfloat16"):
            raise RuntimeError(f"kernel_dtype must be float32 or bfloat16, not {self.kernel_dtype!r}")
        # JAX reads its memory settings when it starts: set them before the first import.
        if self.gpu_memory_fraction > 0:
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{self.gpu_memory_fraction:.3f}"
        else:
            os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        cache = Path(os.environ.get("MRT3_IK_CACHE_DIR", Path.home() / ".cache" / "magenta-rt3-backend"))
        home = cache / f"magenta-rt-v3-{self.hf_revision[:12]}"
        home.mkdir(parents=True, exist_ok=True)
        self.timings: Dict[str, Any] = {}
        t_setup = time.time()

        t = time.time()
        self._download(home)
        self.timings["download_s"] = round(time.time() - t, 1)

        t = time.time()
        import jax
        import jax.numpy as jnp
        import safetensors.numpy as st_np
        import flax.traverse_util as flaxtu
        import sequence_layers.jax as sl
        from magenta_rt import paths
        from magenta_rt.jax import system as mrt_system
        from magenta_rt.jax import spectrostream
        from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE

        self.jax, self.jnp, self.sl = jax, jnp, sl
        self.cfg_keys = (MUSICCOCA, INPUT_SPECTROSTREAM, ROLE)
        paths.set_magenta_home(home)
        self.device_name = str(jax.devices()[0].device_kind)
        kernel_dtype = self.kernel_dtype

        def load_weights(path) -> dict:
            """The checkpoint read on the host; 2-D+ float32 matrices optionally stored as bf16, then sent to the GPU."""
            flat = st_np.load_file(str(path))
            out = {}
            for k, v in flat.items():
                if kernel_dtype == "bfloat16" and v.dtype == np.float32 and v.ndim >= 2:
                    v = jnp.asarray(v, dtype=jnp.bfloat16)
                else:
                    v = jnp.asarray(v)
                out[tuple(k.split("/"))] = v
            return flaxtu.unflatten_dict(out)

        mrt_system._load_jax_weights = load_weights
        # Builds the 2.3B model, loads the checkpoint and compiles init_state + streaming_step (the library's code).
        self.mrt = mrt_system.MagentaRTSystem(
            size="mrt3_base", temperature=self.temperature, top_k=self.top_k,
            cfg_scales={"musiccoca": self.cfg_musiccoca, "audio": self.cfg_audio, "role": self.cfg_role},
        )
        self.timings["model_load_compile_s"] = round(time.time() - t, 1)
        self.params_b = round(sum(v.size for v in jax.tree.leaves(self.mrt._params)) / 1e9, 3)

        # The input encoder: the library's JAX SpectroStream with the published encoder + quantizer weights.
        t = time.time()
        from sequence_layers.jax import simple as sl_simple

        # The STFT's shape check is written for mono [b, t]; the codec is stereo [b, t, 2] (MLX feeds (1, 1920, 2)).
        sl_simple.Lambda._validate_input_spec = lambda self_, spec: None

        def load_tree(name: str) -> dict:
            flat = st_np.load_file(str(home / "resources" / "spectrostream" / f"{name}.safetensors"))
            return flaxtu.unflatten_dict({tuple(k.split("/")): jnp.asarray(v) for k, v in flat.items()})

        enc, quant = load_tree("encoder"), load_tree("quantizer")
        self.ss_params = {"params": {"encoder": enc["params"]["encoder"],
                                     "quantizer": quant["params"]["soundstream"]["quantizer"]}}
        audio_rvq = INPUT_SPECTROSTREAM.rvq_truncation_level
        ss_cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=audio_rvq, encoded_truncation_level=audio_rvq)
        ss = ss_cfg.make()

        @jax.jit
        def encode(params, wav):
            return ss.apply(params, sl.Sequence.from_values(wav), training=False, method=ss.waveform_to_codes).values

        self._encode_fn = encode
        self.encode_frames = int(round(self.max_seconds * RATE / FRAME))
        self.timings["encoder_load_s"] = round(time.time() - t, 1)

        # Warm-up: one second of silence through the encoder, MusicCoCa and 25 steps.
        t = time.time()
        self._generate(np.zeros((RATE, 2), np.float32), "bass guitar", "bass", {}, live_timing=False)
        self.timings["warmup_s"] = round(time.time() - t, 1)
        self.timings["gpu_used_mib_after_setup"] = _gpu_used_mib()
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        self.peak_mib = 0
        threading.Thread(target=self._sample_gpu, daemon=True).start()
        _log(f"ready on {self.device_name}, {self.params_b}B params, kernels {self.kernel_dtype}, "
             f"memory fraction {self.gpu_memory_fraction or 'none'}: {self.timings}")

    def _sample_gpu(self) -> None:
        while True:
            used = _gpu_used_mib()
            if used is not None and used > self.peak_mib:
                self.peak_mib = used
            time.sleep(0.25)

    def _jax_peak_mib(self) -> Optional[int]:
        try:
            stats = self.jax.devices()[0].memory_stats() or {}
            return int(stats.get("peak_bytes_in_use", 0) / 2**20) or None
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------- run

    def _encode_input(self, wav: np.ndarray) -> np.ndarray:
        """[frames, 8] SpectroStream tokens (0..1023) of a 48 kHz stereo track, aligned one per 40 ms frame."""
        frames = wav.shape[0] // FRAME
        # One shape for every request (the longest allowed input): the encoder compiles once, in the warm-up.
        # The encoder is causal (its STFT window reaches half a frame ahead), so the zeros after the track only
        # touch the tokens of its last frame.
        padded = max(self.encode_frames, frames)
        x = np.zeros((1, padded * FRAME, 2), np.float32)
        x[0, :frames * FRAME] = wav[:frames * FRAME]
        codes = np.asarray(self._encode_fn(self.ss_params, self.jnp.asarray(x)))[0]
        return codes[:frames, :self.cfg_keys[1].rvq_truncation_level].astype(np.int64)

    def _generate(self, wav: np.ndarray, prompt: str, role: Optional[str], f: Dict[str, Any],
                  live_timing: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        jax, jnp, sl, mrt = self.jax, self.jnp, self.sl, self.mrt
        musiccoca_cfg, input_cfg, role_cfg = self.cfg_keys
        t0 = time.time()
        tokens = self._encode_input(wav)
        encode_s = time.time() - t0

        t = time.time()
        style = mrt.embed_style(prompt, use_mapper=True)
        style_tokens = [int(v) for v in mrt.tokenize_style(style).tolist()]
        n_style = musiccoca_cfg.rvq_truncation_level
        style_tokens = (style_tokens + [-1] * n_style)[:n_style]
        levels = int(f.get("style_rvq_levels", self.style_rvq_levels))
        style_tokens[levels:] = [-1] * (n_style - levels)
        style_s = time.time() - t

        # One conditioning vector per frame: style + this frame's input tokens + role + guidance tokens,
        # built with the library's own builder (offsets, CFG binning), then stacked for the whole track.
        scales = {"musiccoca": float(f.get("cfg_musiccoca", self.cfg_musiccoca)),
                  "audio": float(f.get("cfg_audio", self.cfg_audio)),
                  "role": float(f.get("cfg_role", self.cfg_role))}
        cond = {musiccoca_cfg.key: style_tokens, role_cfg.key: [-1] if role is None else [ROLES.index(role)],
                input_cfg.key: [0] * input_cfg.rvq_truncation_level}
        block0, constants = mrt._build_conditioning(
            cond, scales, float(f.get("temperature", self.temperature)), int(f.get("top_k", self.top_k)))
        base = np.asarray(block0.values).reshape(-1)
        start = musiccoca_cfg.rvq_truncation_level  # input tokens follow the 12 style tokens
        width = input_cfg.rvq_truncation_level
        blocks = np.repeat(base[None], len(tokens), axis=0)
        blocks[:, start:start + width] = tokens + input_cfg.token_offset
        dev_blocks = jnp.asarray(blocks.astype(np.int32))

        state = mrt._jit_init_state(mrt._params, {})
        outs, step_ms = [], []
        t = time.time()
        for i in range(len(tokens)):
            ts = time.perf_counter()
            x = sl.Sequence.from_values(dev_blocks[i].reshape(1, 1, -1))
            y, state, _ = mrt._jit_streaming_step(mrt._params, x, constants, state)
            if live_timing:  # wait for each frame, as a live loop must, so the per-frame times are real
                y.values.block_until_ready()
                step_ms.append((time.perf_counter() - ts) * 1000)
            outs.append(y.values)
        # Frames are joined on the host: a 1,500-way concatenate on the GPU compiles per length and, on an
        # 8 GB card, ran out of memory while XLA profiled it.
        samples = np.concatenate([np.asarray(o) for o in outs], axis=1)[0].astype(np.float32) / 32768.0
        gen_s = time.time() - t
        frames = len(tokens)
        stats = {
            "frames": frames,
            "seconds": round(frames * FRAME / RATE, 2),
            "encode_s": round(encode_s, 3),
            "style_s": round(style_s, 3),
            "generate_s": round(gen_s, 3),
            "ms_per_frame": round(gen_s / frames * 1000, 2) if frames else None,
            "x_realtime": round(frames * FRAME / RATE / gen_s, 2) if gen_s > 0 else None,
            "style_tokens": style_tokens,
        }
        if step_ms:
            steady = step_ms[1:] or step_ms
            stats.update({"frame_ms_p50": _pct(steady, 50), "frame_ms_p95": _pct(steady, 95),
                          "frame_ms_p99": _pct(steady, 99), "frame_ms_max": round(max(steady), 2),
                          "frames_over_40ms": int(sum(1 for v in steady if v > 40.0))})
        return samples, stats

    # ---------------------------------------------------------------- inputs

    @staticmethod
    def _from_messages(messages: Any) -> Tuple[Optional[str], str]:
        if not isinstance(messages, list):
            return None, ""
        for msg in reversed(messages):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                return None, content
            data, text = None, []
            for part in content or []:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    data = (part.get("input_audio") or {}).get("data")
                elif isinstance(part, dict) and part.get("type") == "text":
                    text.append(str(part.get("text", "")))
            return data, " ".join(text).strip()
        return None, ""

    def _parse(self, inp: Dict[str, Any]) -> Dict[str, Any]:
        f: Dict[str, Any] = dict(inp or {})
        f.update(f.pop("extra_body", None) or {})
        data, text = self._from_messages(f.get("messages"))
        data = data or f.get("audio_b64")
        if not data or not isinstance(data, str):
            raise InvalidInput("send the track as an input_audio part of the last user message, or as audio_b64")
        if data.startswith("data:"):
            data = data.split(",", 1)[-1]
        try:
            raw = base64.b64decode(data)
        except Exception as e:  # noqa: BLE001
            raise InvalidInput(f"audio is not valid base64: {e}") from e
        wav = _read_audio(raw)
        if wav.shape[0] < FRAME:
            raise InvalidInput("the audio is shorter than one 40 ms frame")
        if wav.shape[0] / RATE > self.max_seconds:
            raise InvalidInput(f"the audio is {wav.shape[0] / RATE:.0f} s; at most {self.max_seconds:.0f} s per request")
        prompt = str(f.get("prompt") or text or "bass guitar").strip()[:300]
        role = f.get("role")
        role = None if role in (None, "", "masked", "none") else str(role).lower()
        if role is not None and role not in ROLES:
            raise InvalidInput(f"role must be one of {ROLES} (or empty for masked)")
        fmt = str(f.get("audio_format") or f.get("response_format") or "mp3").lower()
        if fmt not in FORMATS:
            raise InvalidInput(f"audio_format must be one of {FORMATS}")
        return {"wav": wav, "prompt": prompt, "role": role, "format": fmt, "fields": f,
                "mix": str(f.get("mix", True)).lower() not in ("0", "false", "no", "off"),
                "mix_offset_frames": int(f.get("mix_offset_frames", 8)),
                "mix_gain": float(f.get("mix_gain", 1.0))}

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        t0 = time.time()
        req = self._parse(job.input)
        self.peak_mib = 0
        acc, stats = self._generate(req["wav"], req["prompt"], req["role"], req["fields"])
        out: Dict[str, Any] = {}
        t = time.time()
        out["audio_b64"] = base64.b64encode(_encode(acc, req["format"])).decode()
        if req["mix"]:
            off = max(0, req["mix_offset_frames"]) * FRAME
            n = req["wav"].shape[0]
            delayed = np.zeros_like(req["wav"])
            delayed[off:] = acc[:n - off] if off else acc[:n]
            mix = 0.5 * req["wav"] + 0.5 * req["mix_gain"] * delayed
            out["mix_b64"] = base64.b64encode(_encode(mix, req["format"])).decode()
        stats["write_s"] = round(time.time() - t, 3)
        stats["total_s"] = round(time.time() - t0, 2)
        return Result(output={
            **out,
            "format": req["format"],
            "sample_rate": RATE,
            "channels": 2,
            "prompt": req["prompt"],
            "role": req["role"] or "masked",
            "mix_offset_frames": req["mix_offset_frames"] if req["mix"] else None,
            "timings": stats,
            "gpu_used_mib_peak": self.peak_mib or _gpu_used_mib(),
            "jax_peak_mib": self._jax_peak_mib(),
            "runtime": {"device": self.device_name, "kernel_dtype": self.kernel_dtype,
                        "gpu_memory_fraction": self.gpu_memory_fraction or None, "params_b": self.params_b},
            "model": f"{self.hf_repo}@{self.hf_revision[:12]}",
            "attribution": ATTRIBUTION,
        })
