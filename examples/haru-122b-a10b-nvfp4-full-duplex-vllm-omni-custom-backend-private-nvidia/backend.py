"""Haru-122B-A10B-Preview NVFP4 (higurashi), full-duplex spoken dialogue on one Blackwell GPU, as an InferenceKey custom backend.

Haru-122B-A10B-Preview is an Apache-2.0 full-duplex speech model continually
pretrained from Qwen3.5-122B-A10B (a mixture of experts: 122B parameters, 10B
active per token) and fine-tuned for stable conversations. It listens and
speaks at the same time: every 133 ms (7.5 Hz) it takes one frame of the
caller's audio and produces one frame of its own audio and text. A text
"character card" sets who it is and a short reference clip sets its voice.
Nine main languages: English, Spanish, Portuguese, German, French, Chinese,
Japanese, Russian and Korean. It is a research preview: it chats naturally but
it is not an assistant and not a reliable source of facts (the authors say so).

The NVFP4 build keeps the routed experts in 4-bit NVFP4 after
quantization-aware training (about 80 GB in total) and needs a Blackwell GPU
with 96 GB (RTX PRO 6000) or more. The authors serve it with vLLM-Omni and
their ``haru_vllm`` plugin; the server speaks a realtime WebSocket protocol.
The platform forwards HTTP requests, not WebSockets, so this backend runs the
authors' server next to it and plays each request into the local WebSocket as
a live caller would:

``setup()`` (once per process)
    1. downloads the NVFP4 weights (80 GB) at a pinned Hugging Face revision to
       the local disk and, in parallel, builds a separate Python venv with the
       versions the authors tested (vLLM 0.32.0, vLLM-Omni 0.32.0,
       ``haru-speech-vllm`` 0.2.1),
    2. writes the authors' deploy config ``haru_122b_nvfp4`` (MoE kernel
       ``cutlass``, 2 conversations at once, 8 GiB attention cache), with the
       optional squeezing knobs below applied,
    3. starts ``vllm-omni serve <weights> --omni --deploy-config ...`` on a
       loopback port and waits for ``/health`` (the server runs a short silent
       warm-up session before it admits clients).

``process(job)`` (per request)
    opens a realtime session (``/v1/realtime?duplex=1``) with the character card
    and the voice clip, plays the recorded caller clip into it one 3200-sample
    frame at a time, exactly as a live line would feed it, then keeps the
    "microphone" open with ``tail_seconds`` of silence so the model can answer.
    The model decides by itself when to speak, when to backchannel and when to
    stay quiet. Returns the model's audio, a two-channel conversation WAV
    (caller left, model right, one clock), the text it wrote with its timing,
    the time each frame took (append sent -> model frame back) and when the
    model started to talk relative to the caller's last word. ``concurrent``
    (1 to ``max_sessions``) plays the same clip in that many conversations at
    once, to measure a card serving several calls.

Request shapes (options at the top level or in ``extra_body``):

* OpenAI chat: the last user message carries an ``input_audio`` part
  ``{"data": <base64 WAV>, "format": "wav"}`` (the caller's speech).
* Plain fields: ``audio_b64``.

Options: ``voice_clip_b64`` (3 s to 3 min of ONE speaker, the voice the model
speaks with; only use a voice you have the right to use), ``voice`` (a name to
keep that clip under, so later requests can send just the name),
``language`` (card language: en, es, pt, de, fr, zh, ja, ru, ko; default en),
``character`` (card fields: persona, name, gender, backchannel, other_name,
relationship, situation) or ``system_prompt`` (a ready card), ``tail_seconds``
(silence after the clip, default 8), ``speak_first``, ``seed``,
``temperature``, ``top_k``, ``top_p``, ``guidance_scale`` (1 to 2),
``eop_bias`` (> 0 makes it start talking sooner), ``pace`` ("offline", as fast
as the GPU goes, default; or "realtime", one frame every 133 ms like a live
call), ``concurrent``, ``audio_format`` (``wav`` default, or ``flac``). A
result travels in one platform message of at most 8 MB: long calls switch to
FLAC on their own, and past that the two-channel copy is left out.

Settings are class attributes; override them with ``HARU_*`` environment
variables or the workload config (keys in lower case). ``max_sessions``,
``kv_cache_gib`` and ``max_model_len`` change the authors' deploy config (to
find the least memory the model runs in); ``codec_backend`` is ``auto`` (the
authors' Triton codec when usable), ``triton`` or ``torch``.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result

RATE = 24_000
FRAME = 3200  # samples per 133 ms frame at 24 kHz
FRAME_S = FRAME / RATE
LANGUAGES = ("en", "es", "pt", "de", "fr", "zh", "ja", "ru", "ko")
CARD_FIELDS = ("persona", "name", "gender", "backchannel", "other_name", "relationship", "situation")


def _log(msg: str) -> None:
    print(f"[haru122b-backend] {msg}", file=sys.stderr, flush=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _read_audio(raw: bytes) -> Tuple[np.ndarray, int]:
    """Mono float32 samples and their rate from a WAV / FLAC / OGG file."""
    try:
        with wave.open(io.BytesIO(raw)) as w:
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            data = w.readframes(w.getnframes())
        if width != 2:
            raise wave.Error("not 16-bit PCM")
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, rate
    except (wave.Error, EOFError):
        import soundfile as sf  # IEEE float WAV, FLAC, OGG

        x, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return x.mean(axis=1), int(rate)


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or x.size == 0:
        return x.astype(np.float32)
    from scipy.signal import resample_poly

    g = np.gcd(src, dst)
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def _wav_bytes(x: np.ndarray, rate: int = RATE) -> bytes:
    """16-bit PCM WAV; ``x`` is [n] (mono) or [n, 2] (stereo)."""
    x = np.asarray(x, dtype=np.float32)
    channels = 1 if x.ndim == 1 else x.shape[1]
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _encode(x: np.ndarray, fmt: str) -> bytes:
    if fmt == "wav":
        return _wav_bytes(x)
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0), RATE, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _frame_db(x: np.ndarray) -> np.ndarray:
    """Level of each 133 ms frame in dBFS."""
    n = len(x) // FRAME
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def _voiced_end(x: np.ndarray, threshold_db: float = -40.0) -> Optional[float]:
    """Time (s) of the end of the last 20 ms window above ``threshold_db``."""
    win = RATE // 50
    n = len(x) // win
    if n == 0:
        return None
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    voiced = np.nonzero(20 * np.log10(rms) > threshold_db)[0]
    return None if voiced.size == 0 else float((voiced[-1] + 1) * win / RATE)


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def _render_card(card: Dict[str, Any], template: Dict[str, Any]) -> str:
    """The authors' ``haru.prompt.render_card``: character card text from its fields, in one language."""
    lines = [template["lead"]]
    for key in CARD_FIELDS:
        value = str(card.get(key) or "").strip()
        if key in ("gender", "backchannel"):
            value = template[key].get(value, "")
        if value:
            lines += [template["headers"][key], value]
    return "\n".join(lines)


class Haru122BDuplexBackend(CustomBackend):
    name = "haru-122b-nvfp4-full-duplex"
    version = "0.1.0"
    task_type = "text2audio"
    description = "Haru-122B-A10B-Preview NVFP4 (Apache-2.0): full-duplex spoken dialogue on one 96 GB Blackwell GPU"

    # Pinned upstream: the Hugging Face revision and the package versions this example was tested with.
    hf_repo = "higurashi-ai/Haru-122B-A10B-Preview-NVFP4"
    hf_revision = "f3a93aa31f8619e6978a17a4826302dae448c252"
    server_requirements = "vllm==0.32.0 vllm-omni==0.32.0 haru-speech-vllm==0.2.1"
    server_python = "3.12"
    deploy_config = "haru_122b_nvfp4"
    # Squeezing knobs (0 = as the authors ship it: 2 sessions, 8 GiB cache, 32768 positions).
    max_sessions = 0
    kv_cache_gib = 0.0
    max_model_len = 0
    codec_backend = "auto"
    server_start_timeout_s = 2700
    max_input_seconds = 180.0
    max_tail_seconds = 30.0
    # Results travel in one platform message (8 MB); keep a margin for the JSON around the audio.
    max_result_bytes = 7_000_000

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"HARU_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None or raw == "":
            return default
        return type(default)(raw)

    def _uv(self) -> List[str]:
        here = Path(sys.executable).parent / "uv"
        if here.is_file():
            return [str(here)]
        found = shutil.which("uv")
        if found:
            return [found]
        return [sys.executable, "-m", "uv"]

    def _install_server(self, cache: Path) -> Path:
        """A separate venv with vLLM, vLLM-Omni and the authors' plugin (the versions they tested)."""
        import hashlib

        venv = cache / f"server-venv-{hashlib.sha256(self.server_requirements.encode()).hexdigest()[:10]}"
        marker = venv / ".ik-install-complete"
        if marker.is_file():
            return venv
        log = cache / "server-install.log"
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env.setdefault("UV_HTTP_TIMEOUT", "300")
        with log.open("ab") as out:
            for cmd in (self._uv() + ["venv", "--clear", "--python", self.server_python, str(venv)],
                        self._uv() + ["pip", "install", "--python", str(venv / "bin" / "python")]
                        + self.server_requirements.split()):
                r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
                if r.returncode != 0:
                    tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
                    raise RuntimeError(f"server venv install failed ({r.returncode}): {' '.join(cmd[:3])}\n{tail}")
        marker.write_text("ok\n")
        return venv

    def _download(self, cache: Path) -> Path:
        from huggingface_hub import snapshot_download

        local = cache / f"weights-{self.hf_revision[:12]}"
        snapshot_download(self.hf_repo, revision=self.hf_revision, local_dir=str(local), max_workers=32,
                          allow_patterns=["*.safetensors", "*.json"])
        return local

    def _write_config(self, venv: Path, cache: Path) -> Path:
        """The authors' deploy config, with the squeezing knobs applied."""
        import yaml

        py = str(venv / "bin" / "python")
        src = subprocess.run([py, "-m", "haru_vllm.deploy", self.deploy_config], capture_output=True, text=True,
                             check=True).stdout.strip()
        cfg = yaml.safe_load(Path(src).read_text())
        stage = cfg["stages"][0]
        if self.max_sessions:
            cfg["duplex_session"]["max_sessions"] = int(self.max_sessions)
            stage["max_num_seqs"] = int(self.max_sessions)
        if self.kv_cache_gib:
            stage["kv_cache_memory_bytes"] = int(self.kv_cache_gib * 2**30)
        if self.max_model_len:
            stage["max_model_len"] = int(self.max_model_len)
        self.server_config = {"max_sessions": cfg["duplex_session"]["max_sessions"],
                              "kv_cache_gib": stage["kv_cache_memory_bytes"] / 2**30,
                              "max_model_len": stage["max_model_len"], "moe_backend": stage.get("moe_backend")}
        out = cache / "ik_deploy.yaml"
        out.write_text(yaml.safe_dump(cfg, sort_keys=False))
        # The card wording per language ships with the authors' package (haru/assets/card_templates.json).
        tpl = subprocess.run([py, "-c", "from haru.prompt import card_templates; import json; "
                              "print(json.dumps(card_templates()['templates']))"],
                             capture_output=True, text=True, check=True).stdout
        self.templates = json.loads(tpl)
        return out

    def setup(self, ctx: BackendContext) -> None:
        for key in ("hf_repo", "hf_revision", "server_requirements", "max_sessions", "kv_cache_gib", "max_model_len",
                    "codec_backend", "server_start_timeout_s", "max_input_seconds"):
            setattr(self, key, self._setting(ctx, key))
        # Keep everything on the local disk: weights on a network volume load many times slower.
        cache = Path(os.environ.get("HARU_CACHE_DIR", Path.home() / ".cache" / "haru122b-backend"))
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        self.timings: Dict[str, Any] = {}
        self.peak_mib = 0
        threading.Thread(target=self._sample_gpu, daemon=True).start()
        t_setup = time.time()

        result: Dict[str, Any] = {}

        def download() -> None:
            t = time.time()
            try:
                result["weights"] = self._download(cache)
            except Exception as e:  # noqa: BLE001
                result["download_error"] = e
            result["download_s"] = round(time.time() - t, 1)

        dl = threading.Thread(target=download, daemon=True)
        dl.start()
        t0 = time.time()
        venv = self._install_server(cache)
        self.timings["server_venv_s"] = round(time.time() - t0, 1)
        _log(f"server venv ready in {self.timings['server_venv_s']} s ({venv})")
        config = self._write_config(venv, cache)
        dl.join()
        if "download_error" in result:
            raise RuntimeError(f"weights download failed: {result['download_error']}")
        self.weights: Path = result["weights"]
        self.timings["download_s"] = result["download_s"]
        _log(f"weights in {self.timings['download_s']} s ({self.weights}); config {self.server_config}")

        self.port = _free_port()
        self.server_log = cache / f"server_{self.port}.log"
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env["PATH"] = f"{venv / 'bin'}:{env.get('PATH', '')}"
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if self.codec_backend != "auto":
            env["HARU_CODEC_BACKEND"] = self.codec_backend
        cmd = [str(venv / "bin" / "vllm-omni"), "serve", str(self.weights), "--omni", "--deploy-config", str(config),
               "--host", "127.0.0.1", "--port", str(self.port)]
        _log("starting " + " ".join(cmd))
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self.server_log.open("ab"), stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        # Watchdog: if this backend process dies (even with SIGKILL), stop the server it started.
        subprocess.Popen(["bash", "-c", f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 2; done; "
                          f"kill -TERM -{self.proc.pid} 2>/dev/null; sleep 10; kill -KILL -{self.proc.pid} 2>/dev/null"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        atexit.register(self.teardown)
        previous = signal.getsignal(signal.SIGTERM)

        def on_term(signum, frame):  # the worker stops the backend with SIGTERM
            self.teardown()
            if callable(previous):
                previous(signum, frame)
            else:
                raise SystemExit(0)

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, on_term)
        deadline = time.time() + self.server_start_timeout_s
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm-omni serve exited ({self.proc.returncode}):\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except Exception:  # noqa: BLE001
                pass
            if time.time() > deadline:
                raise RuntimeError(f"vllm-omni serve not healthy after {self.server_start_timeout_s} s:\n"
                                   f"{self._log_tail()}")
            time.sleep(3)
        self.timings["server_start_s"] = round(time.time() - t0, 1)
        self.timings.update(self._server_facts())
        self.voices: Dict[str, np.ndarray] = {}
        # A first short conversation: the first call of every code path is slower.
        t0 = time.time()
        warm = asyncio.run(self._session({"card": "Warm-up.", "reference": None, "speech": np.zeros(RATE, np.float32),
                                          "tail_seconds": 1.0, "pace": "offline", "seed": 0}, 0))
        self.timings["warmup_s"] = round(time.time() - t0, 1)
        self.timings["warmup_frame_ms_median"] = warm["timings"]["frame_ms_median"]
        self.timings["gpu_used_mib_after_setup"] = _gpu_used_mib()
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        _log(f"Haru-122B ready on 127.0.0.1:{self.port}: {self.timings}")

    def _server_facts(self) -> Dict[str, Any]:
        """What vLLM printed about memory while loading (weights, cache, CUDA graphs)."""
        facts: Dict[str, Any] = {}
        text = self.server_log.read_text(errors="replace") if self.server_log.is_file() else ""
        m = re.findall(r"Model loading took ([0-9.]+) GiB", text)
        if m:
            facts["vllm_model_loading_gib"] = float(m[-1])
        m = re.findall(r"Graph capturing finished in ([0-9.]+) secs?, took ([0-9.\-]+) GiB", text)
        if m:
            facts["vllm_graph_capture_s"], facts["vllm_graph_capture_gib"] = float(m[-1][0]), float(m[-1][1])
        m = re.findall(r"Loading weights took ([0-9.]+) seconds", text)
        if m:
            facts["vllm_loading_weights_s"] = float(m[-1])
        m = re.findall(r"torch.compile takes ([0-9.]+) s in total", text)
        if m:
            facts["vllm_torch_compile_s"] = float(m[-1])
        m = re.findall(r"(?:MoE|moe)[^\n]{0,80}(cutlass|CUTLASS)[^\n]{0,80}", text)
        if m:
            facts["moe_kernel_line"] = True
        facts["server_config"] = self.server_config
        return facts

    def _sample_gpu(self) -> None:
        while True:
            used = _gpu_used_mib()
            if used is not None and used > self.peak_mib:
                self.peak_mib = used
            time.sleep(0.5)

    def _log_tail(self, n: int = 60) -> str:
        try:
            return "\n".join(self.server_log.read_text(errors="replace").splitlines()[-n:])
        except (OSError, AttributeError):
            return ""

    def teardown(self) -> None:
        """Stop the vLLM-Omni server and its engine processes."""
        if getattr(self, "_stopped", False) or not hasattr(self, "proc"):
            return
        self._stopped = True
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass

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

    @staticmethod
    def _b64_audio(value: str) -> np.ndarray:
        if value.startswith("data:"):
            value = value.split(",", 1)[-1]
        x, rate = _read_audio(base64.b64decode(value))
        return _resample(x, rate, RATE)

    def _parse(self, inp: Dict[str, Any]) -> Dict[str, Any]:
        f: Dict[str, Any] = dict(inp)
        if isinstance(f.get("extra_body"), dict):
            f = {**f, **f["extra_body"]}
        audio = f.get("audio_b64") or self._audio_from_messages(f.get("messages"))
        if not isinstance(audio, str) or not audio:
            raise InvalidInput("expected the caller's speech: a user message with an input_audio part, or audio_b64")
        f["speech"] = self._b64_audio(audio)
        if f["speech"].size / RATE > self.max_input_seconds:
            raise InvalidInput(f"audio is {f['speech'].size / RATE:.1f} s; the limit is {self.max_input_seconds} s")
        lang = str(f.get("language") or "en").lower()[:2]
        if lang not in LANGUAGES:
            raise InvalidInput(f"language must be one of {', '.join(LANGUAGES)}")
        f["language"] = lang

        name = str(f.get("voice") or "").strip().lower()
        if name and not re.fullmatch(r"[a-z0-9_.-]{1,40}", name):
            raise InvalidInput("voice names are lower case: a-z 0-9 _ - .")
        reference = None
        if f.get("voice_clip_b64"):
            reference = self._b64_audio(str(f["voice_clip_b64"]))
            if not 3.0 <= reference.size / RATE <= 180.0:
                raise InvalidInput("the voice clip should be 3 s to 3 min of one speaker")
            if name:
                self.voices[name] = reference
        elif name:
            if name not in self.voices:
                raise InvalidInput(f"unknown voice {name!r}: send voice_clip_b64 once with this name")
            reference = self.voices[name]
        f["reference"] = reference

        if f.get("system_prompt"):
            f["card"] = str(f["system_prompt"])
        else:
            character = f.get("character") if isinstance(f.get("character"), dict) else {}
            f["card"] = _render_card(character, self.templates[lang]) if character else ""
        tail = float(f.get("tail_seconds", 8.0))
        f["tail_seconds"] = max(0.0, min(tail, self.max_tail_seconds))
        f["pace"] = str(f.get("pace") or "offline").lower()
        if f["pace"] not in ("offline", "realtime"):
            raise InvalidInput("pace must be offline or realtime")
        limit = int(self.server_config["max_sessions"])
        f["concurrent"] = int(f.get("concurrent") or 1)
        if not 1 <= f["concurrent"] <= limit:
            raise InvalidInput(f"concurrent must be 1 to {limit} (the server's max_sessions)")
        return f

    # -------------------------------------------------------------- dialogue

    async def _session(self, f: Dict[str, Any], index: int) -> Dict[str, Any]:
        """One conversation on the local server, like the authors' ``haru.backends.VllmConversation``."""
        import aiohttp

        speech = f["speech"]
        caller = np.concatenate([speech, np.zeros(int(f["tail_seconds"] * RATE), dtype=np.float32)])
        count = max(1, -(-len(caller) // FRAME))
        caller = np.pad(caller, (0, count * FRAME - len(caller)))
        seed = f.get("seed")
        extra = {
            "auto_response": True,
            "guidance_scale": float(f.get("guidance_scale", 1.5)),
            "top_k": int(f.get("top_k", 25)),
            "top_p": float(f.get("top_p", 1.0)),
            "eop_bias": float(f.get("eop_bias", 0.0)),
            "speak_first": bool(f.get("speak_first", False)),
            "seed": None if seed is None else int(seed) + index,
        }
        session = {
            "modalities": ["audio", "text"],
            "instructions": f["card"],
            "input_audio_format": "pcm_f32le",
            "output_audio_format": "pcm16",
            "sample_rate_hz": RATE,
            "audio": {"input": {"sample_rate_hz": RATE}, "output": {"sample_rate_hz": RATE}},
            "turn_detection": None,
            "temperature": float(f.get("temperature", 0.7)),
            "extra_body": extra,
        }
        if f.get("reference") is not None:
            session["ref_audio"] = "data:audio/wav;base64," + base64.b64encode(_wav_bytes(f["reference"])).decode()
        url = f"ws://127.0.0.1:{self.port}/v1/realtime?duplex=1"
        audio_q: asyncio.Queue = asyncio.Queue()
        text_parts: List[str] = []

        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(url, max_msg_size=0, heartbeat=20) as ws:
                t0 = time.perf_counter()
                await ws.send_json({"type": "session.update", "session": session})
                while True:
                    event = await ws.receive_json(timeout=120)
                    if event.get("type") == "session.created":
                        break
                    if event.get("type") == "error":
                        raise RuntimeError(f"session refused: {event.get('error') or event}")

                async def reader() -> None:
                    try:
                        async for message in ws:
                            if message.type != aiohttp.WSMsgType.TEXT:
                                continue
                            event = json.loads(message.data)
                            kind = event.get("type")
                            if kind == "response.output_audio.delta":
                                pcm = np.frombuffer(base64.b64decode(event["delta"]), dtype="<i2")
                                audio_q.put_nowait((pcm.astype(np.float32) / 32768.0, "".join(text_parts)))
                                text_parts.clear()
                            elif kind == "response.output_audio_transcript.delta":
                                text_parts.append(event.get("delta", ""))
                            elif kind == "error":
                                audio_q.put_nowait(RuntimeError(str(event.get("error") or event)))
                        audio_q.put_nowait(ConnectionError("the vLLM-Omni server closed the session"))
                    except Exception as error:  # noqa: BLE001
                        audio_q.put_nowait(error)

                task = asyncio.create_task(reader())

                async def step(chunk: np.ndarray) -> Tuple[np.ndarray, str, float]:
                    started = time.perf_counter()
                    await ws.send_json({"type": "input_audio_buffer.append",
                                        "audio": base64.b64encode(np.asarray(chunk, "<f4").tobytes()).decode(),
                                        "format": "pcm_f32le", "sample_rate_hz": RATE})
                    item = await asyncio.wait_for(audio_q.get(), timeout=60)
                    if isinstance(item, Exception):
                        raise item
                    return item[0], item[1], time.perf_counter() - started

                try:
                    # The first append starts the session: the prompt runs and the model's frame 0 comes back.
                    a0, t0_text, _ = await step(np.zeros(FRAME, dtype=np.float32))
                    prompt_s = time.perf_counter() - t0
                    frames = [(a0, t0_text)]
                    secs: List[float] = []
                    late = 0
                    t_line = time.perf_counter()
                    for k in range(count - 1):
                        a, txt, s = await step(caller[k * FRAME:(k + 1) * FRAME])
                        frames.append((a, txt))
                        secs.append(s)
                        if f["pace"] == "realtime":
                            due = t_line + (k + 1) * FRAME_S
                            now = time.perf_counter()
                            if now > due:
                                late += 1
                            else:
                                await asyncio.sleep(due - now)
                    try:
                        await ws.send_json({"type": "session.close"})
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    task.cancel()

        compute = np.array(secs) * 1000 if secs else np.zeros(1)
        reply = np.concatenate([a for a, _ in frames]).astype(np.float32)
        words = [{"t": round(i * FRAME_S, 3), "text": txt} for i, (_, txt) in enumerate(frames) if txt]
        text = "".join(txt for _, txt in frames).strip()
        voiced_end = _voiced_end(speech)
        model_db = _frame_db(reply)
        talking = model_db > -45.0
        first_after = None
        if voiced_end is not None:
            idx = [i for i in np.nonzero(talking)[0] if i * FRAME_S >= voiced_end - 1e-6]
            first_after = round(float(idx[0]) * FRAME_S - voiced_end, 3) if idx else None
        caller_db = _frame_db(caller)
        overlap = float(np.sum(talking[: len(caller_db)] & (caller_db[: len(talking)] > -40.0)) * FRAME_S)
        first_text = None
        if voiced_end is not None:
            after = [w["t"] for w in words if w["t"] >= voiced_end]
            first_text = round(after[0] - voiced_end, 3) if after else None
        return {
            "reply": reply,
            "conversation": np.stack([caller, np.pad(reply, (0, max(0, len(caller) - len(reply))))[: len(caller)]],
                                     axis=1),
            "text": text,
            "words": words,
            "timings": {
                "prompt_s": round(prompt_s, 3),
                "frames": len(frames),
                "frame_ms_median": round(float(np.median(compute)), 2),
                "frame_ms_p95": round(float(np.percentile(compute, 95)), 2),
                "frame_ms_max": round(float(np.max(compute)), 2),
                "realtime_factor": round(FRAME_S * 1000 / float(np.median(compute)), 2),
                "frames_over_133ms": int(np.sum(compute > FRAME_S * 1000)),
                "late_frames_realtime": late if f["pace"] == "realtime" else None,
                "caller_voiced_end_s": None if voiced_end is None else round(voiced_end, 3),
                "model_starts_after_caller_s": first_after,
                "first_text_after_caller_s": first_text,
                "model_talks_while_caller_talks_s": round(overlap, 2),
                "model_voiced_s": round(float(np.sum(talking) * FRAME_S), 2),
                "seed": extra["seed"],
            },
        }

    async def _converse(self, f: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list(await asyncio.gather(*(self._session(f, i) for i in range(f["concurrent"]))))

    def process(self, job: Job) -> Result:
        t0 = time.time()
        f = self._parse(job.input)
        outs = asyncio.run(self._converse(f))
        out = outs[0]
        # The platform carries a result in one message of at most 8 MB; a bigger one is dropped and the
        # caller sees a timeout. Long calls switch to FLAC, then leave out the two-channel copy.
        fmt = str(f.get("audio_format") or "wav").lower()
        if fmt not in ("wav", "flac"):
            raise InvalidInput("audio_format must be wav or flac")
        reply, conversation = _encode(out["reply"], fmt), _encode(out["conversation"], fmt)
        if fmt == "wav" and 4 * (len(reply) + len(conversation)) / 3 > self.max_result_bytes:
            fmt = "flac"
            reply, conversation = _encode(out["reply"], fmt), _encode(out["conversation"], fmt)
        omitted = None
        if 4 * (len(reply) + len(conversation)) / 3 > self.max_result_bytes:
            conversation, omitted = b"", "the result would pass the 8 MB message limit: send a shorter clip"
        if 4 * len(reply) / 3 > self.max_result_bytes:
            raise InvalidInput("the reply would pass the 8 MB message limit: send a shorter clip or less tail_seconds")
        result = {
            "audio_b64": base64.b64encode(reply).decode(),
            "conversation_b64": base64.b64encode(conversation).decode() if conversation else None,
            "conversation_omitted": omitted,
            "format": fmt,
            "sample_rate": RATE,
            "seconds": round(len(out["reply"]) / RATE, 2),
            "text": out["text"],
            "words": out["words"],
            "language": f["language"],
            "voice": f.get("voice") or ("clip" if f["reference"] is not None else "none"),
            "card": f["card"],
            "pace": f["pace"],
            "timings": {**out["timings"], "process_s": round(time.time() - t0, 3)},
            "concurrent": f["concurrent"],
            "other_sessions": [{"text": o["text"], "timings": o["timings"]} for o in outs[1:]],
            "setup_timings": self.timings,
            "gpu_used_mib_peak": self.peak_mib,
            "gpu_used_mib_now": _gpu_used_mib(),
            "codec_backend": self.codec_backend,
            "model": f"{self.hf_repo}@{self.hf_revision[:8]}",
            "runtime": self.server_requirements,
        }
        return Result(output=result)
