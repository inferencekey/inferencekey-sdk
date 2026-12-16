"""ACE Music V1 Flash (TimeDomain / ACE Music) song generation as an InferenceKey custom backend.

ACE Music V1 Flash writes whole songs, up to 10 minutes of 48 kHz stereo, sung in
30 languages or instrumental, from a description and optional lyrics. Three models
run in a chain: a looped language model (Qwen3.5 2B whose middle 8 layers run twice
per token) writes a plan, an optional ABC score and 25 music tokens per second; a
2B DiT and a convolutional decoder turn the tokens into audio, one 30.72 s window
at a time, while the song is still being written.

The authors ship one program for it, ``acemusic``: a Rust service with an HTTP API
(queue, song state, library) that starts the models in Python (vLLM for the
language model, PyTorch for the DiT and decoder). No built-in InferenceKey backend
runs it, so this backend wraps it:

``setup()`` (once per process)
    1. downloads the prebuilt ``acemusic`` program of a pinned release and checks
       it against the release's SHA-256,
    2. runs ``acemusic setup`` (uv, managed Python 3.13, torch and vLLM from the
       authors' lock file) while, in parallel, it downloads only the model folders
       this configuration loads from Hugging Face at a pinned revision: the
       language model at the chosen precision (``lm-int8`` by default, about
       2.6 GB), ``dit`` (5.9 GB) and ``decoder`` (0.7 GB),
    3. starts ``acemusic serve`` on a loopback port and waits until
       ``/api/info`` says ``readiness: ready``.

``process(job)`` (per request)
    posts the song to ``/api/sessions``, follows its events (plan, first audio,
    stage timings) until it is complete, downloads it as MP3 (or WAV/FLAC) and
    returns ``{"audio_b64", "format", "seconds", "plan", "timings", ...}``.

Request: the OpenAI TTS route ``/v1/audio/speech`` (on by default for a text2audio
workload; ``input`` is the description, the other fields ride next to it and the
answer is the audio file), ``/v1/audio/generate`` (same body), or the chat route
(the description in the last user message, options in ``extra_body``; the answer
is this backend's JSON with timings, the plan and the audio in base64):

* ``input`` (or ``caption`` / ``prompt``): style, instruments, mood, voice, tempo.
* ``lyrics``: lyrics with section tags such as ``[Verse]``; empty or missing for
  an instrumental.
* ``duration``: seconds (default: the model chooses, up to ``max_seconds``).
* ``seed``, ``language`` (``en``, ``es``...), ``bpm``, ``keyscale``,
  ``timesignature``, ``abc`` (true: write a score first; it comes back in
  ``score``), ``sampling``, ``steps``, ``cfg_scale``.
* ``response_format`` / ``format``: ``mp3`` (default), ``wav`` or ``flac``.
  The answer travels through the platform's message bus in one piece (8 MiB):
  MP3 up to about 150 s; WAV and FLAC only for short clips.

Settings are class attributes; override them with ``ACEMUSIC_IK_*`` environment
variables (``ACEMUSIC_IK_PRECISION=bf16``) or the workload config (keys in lower
case). Any other ``ACEMUSIC_*`` variable (``ACEMUSIC_LOW_VRAM=1`` ...) reaches the
service unchanged.

License: the weights are under the ACE Music v1 Flash Community License (see the
README of this example: attribution link "ACE Music" -> https://acemusic.ai, and a
separate license is needed to offer music generation itself as a service).
"""

from __future__ import annotations

import atexit
import base64
import ctypes
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result

ATTRIBUTION = "ACE Music (https://acemusic.ai)"
LM_FOLDERS = {"bf16": "lm", "int8": "lm-int8", "int4": "lm-int4", "fp8": "lm-fp8", "mxfp8": "lm-mxfp8"}
FORMATS = {"mp3", "wav", "flac"}


def _log(msg: str) -> None:
    print(f"[acemusic-backend] {msg}", file=sys.stderr, flush=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _die_with_parent() -> None:
    """Runs in the service child before exec: SIGTERM it when the backend process dies (Linux)."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except OSError:
        pass


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


class AceMusicFlashBackend(CustomBackend):
    name = "ace-music-v1-flash"
    version = "0.1.1"
    task_type = "text2audio"
    description = "ACE Music V1 Flash: whole songs with vocals in 30 languages, 48 kHz stereo (acemusic service)"

    # Pinned upstream: the release of the acemusic program and the Hugging Face revision this example was tested with.
    release = "v0.2.2"
    hf_repo = "ACE-Music/ACE-Music-V1-Flash"
    hf_revision = "24af681c6be59f85cca8213a898de2e0b854ea04"
    # Language-model precision: bf16 (lm/, 3.9 GB), int8 (lm-int8/, 2.6 GB), int4, fp8 (RTX 40), mxfp8 (RTX 50).
    precision = "int8"
    # Also download drafter/ (3.1 GB) and run `acemusic setup --with-drafter` (optional speculative decoding).
    with_drafter = False
    # Finish the language model and unload it before the audio models load (small cards; no streaming overlap).
    staged = False
    # Extra arguments for `acemusic serve`, split on spaces (e.g. "--gpu-memory-utilization 0.3").
    extra_serve_args = ""
    # How long setup() waits for readiness after starting the service.
    server_start_timeout_s = 1800
    # Input guards. A sync answer carries the whole file through the platform's message bus, whose limit
    # is 8 MiB per message: the service's MP3 runs at about 320 kbit/s, so 150 s (about 6 MB) is the most
    # that fits once base64-encoded. A 180 s MP3 (7.1 MB) was refused in our test.
    max_seconds = 150.0
    max_lyrics_chars = 4000
    song_timeout_s = 900

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"ACEMUSIC_IK_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None:
            return default
        if isinstance(default, bool):
            return str(raw).lower() in ("1", "true", "yes", "on")
        return type(default)(raw)

    def _install_program(self, cache: Path) -> Path:
        """The prebuilt acemusic program of the pinned release, checked against its published SHA-256."""
        bin_dir = cache / f"acemusic-{self.release}"
        exe = bin_dir / "acemusic"
        if exe.is_file():
            return exe
        base = f"https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/{self.release}"
        asset = "acemusic-linux-x86_64.tar.gz"
        bin_dir.mkdir(parents=True, exist_ok=True)
        archive = bin_dir / asset
        urllib.request.urlretrieve(f"{base}/{asset}", archive)
        with urllib.request.urlopen(f"{base}/{asset}.sha256", timeout=60) as r:
            expected = r.read().decode().split()[0].strip().lower()
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"{asset}: SHA-256 {digest} does not match the release's {expected}")
        with tarfile.open(archive) as tar:
            tar.extractall(bin_dir)
        found = next((p for p in bin_dir.rglob("acemusic") if p.is_file()), None)
        if found is None:
            raise RuntimeError(f"no acemusic program inside {asset}")
        if found != exe:
            shutil.move(str(found), exe)
        exe.chmod(0o755)
        archive.unlink()
        return exe

    def _env(self, cache: Path) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        # Keep the program's managed Python, settings and logs under the cache, away from the backend's own venv.
        env["XDG_DATA_HOME"] = str(cache / "data")
        env["XDG_CONFIG_HOME"] = str(cache / "config")
        env.setdefault("UV_LINK_MODE", "copy")
        return env

    def _download(self, models: Path) -> None:
        from huggingface_hub import snapshot_download

        folders = [LM_FOLDERS[self.precision], "dit", "decoder"] + (["drafter"] if self.with_drafter else [])
        patterns = ["config.json"] + [f"{f}/**" for f in folders]
        snapshot_download(self.hf_repo, revision=self.hf_revision, allow_patterns=patterns,
                          local_dir=str(models), max_workers=16)

    def _get(self, path: str, timeout: float = 30) -> Any:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=timeout) as r:
            return json.loads(r.read().decode() or "null")

    def _post(self, path: str, body: Dict[str, Any], timeout: float = 60) -> Any:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode() or "null")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if 400 <= e.code < 500 and e.code != 409:
                raise InvalidInput(f"acemusic rejected the request ({e.code}): {msg}") from e
            raise RuntimeError(f"acemusic error {e.code}: {msg}") from e

    def _log_tail(self, n: int = 40) -> str:
        try:
            return "\n".join(self.server_log.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def _wait_ready(self, deadline: float) -> Dict[str, Any]:
        last = None
        while time.time() < deadline:
            if self.server.poll() is not None:
                raise RuntimeError(f"acemusic serve exited with code {self.server.returncode}; "
                                   f"last log lines:\n{self._log_tail()}")
            try:
                info = self._get("/api/info", timeout=5)
                last = info.get("readiness")
                if last == "ready":
                    return info
                if last == "failed":
                    startup = self._get("/api/startup", timeout=10)
                    raise RuntimeError(f"acemusic readiness failed: {json.dumps(startup)[:1500]}\n{self._log_tail()}")
            except (OSError, ValueError):
                pass
            time.sleep(2)
        raise RuntimeError(f"acemusic not ready after {self.server_start_timeout_s} s (last readiness {last}); "
                           f"last log lines:\n{self._log_tail()}")

    def setup(self, ctx: BackendContext) -> None:
        for key in ("release", "hf_repo", "hf_revision", "precision", "with_drafter", "staged", "extra_serve_args",
                    "server_start_timeout_s", "max_seconds", "max_lyrics_chars", "song_timeout_s"):
            setattr(self, key, self._setting(ctx, key))
        if self.precision not in LM_FOLDERS:
            raise RuntimeError(f"precision must be one of {sorted(LM_FOLDERS)}, not {self.precision!r}")
        # Keep everything on the local disk: weights on a network volume load many times slower.
        cache = Path(os.environ.get("ACEMUSIC_IK_CACHE_DIR", Path.home() / ".cache" / "acemusic-backend"))
        cache.mkdir(parents=True, exist_ok=True)
        models = cache / f"models-{self.hf_revision[:12]}"
        out = cache / "songs"
        out.mkdir(exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        env = self._env(cache)
        self.timings: Dict[str, Any] = {}
        t_setup = time.time()

        result: Dict[str, Any] = {}

        def download() -> None:
            t = time.time()
            try:
                self._download(models)
            except Exception as e:  # noqa: BLE001
                result["download_error"] = e
            result["download_s"] = round(time.time() - t, 1)

        dl = threading.Thread(target=download, daemon=True)
        dl.start()
        t0 = time.time()
        exe = self._install_program(cache)
        logs = cache / "logs"
        logs.mkdir(exist_ok=True)
        setup_log = logs / f"setup-{time.strftime('%Y%m%dT%H%M%S')}.log"
        with setup_log.open("ab") as fh:
            rc = subprocess.run([str(exe), "setup", "--json"], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        if rc != 0:
            raise RuntimeError(f"acemusic setup failed ({rc}): {setup_log.read_text(errors='replace')[-2000:]}")
        self.timings["install_s"] = round(time.time() - t0, 1)
        dl.join()
        if "download_error" in result:
            raise RuntimeError(f"weights download failed: {result['download_error']}")
        self.timings["download_s"] = result["download_s"]
        if self.with_drafter:
            # Prepares the vLLM music vocabulary of the drafter for this language model (no new download).
            with setup_log.open("ab") as fh:
                subprocess.run([str(exe), "setup", "--with-drafter", "--models", str(models), "--precision",
                                self.precision, "--source", "huggingface", "--json"], stdout=fh,
                               stderr=subprocess.STDOUT, env=env, check=True)
        _log(f"program {self.release} + environment in {self.timings['install_s']} s, "
             f"weights in {self.timings['download_s']} s ({models})")

        self.port = _free_port()
        args = [str(exe), "serve", "--models", str(models), "--out", str(out), "--port", str(self.port),
                "--precision", self.precision]
        if self.staged:
            args.append("--staged")
        if self.extra_serve_args.strip():
            args += self.extra_serve_args.split()
        self.server_log = logs / f"serve-{time.strftime('%Y%m%dT%H%M%S')}-{self.port}.log"
        _log(f"starting: {' '.join(args)} (log {self.server_log})")
        t0 = time.time()
        # Own process group (teardown stops the service and its model workers together), and a parent-death
        # signal: when the worker stops this backend, the service goes with it.
        self.server = subprocess.Popen(args, stdout=self.server_log.open("ab"), stderr=subprocess.STDOUT, env=env,
                                       cwd=str(cache), start_new_session=True, preexec_fn=_die_with_parent)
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
        info = self._wait_ready(time.time() + self.server_start_timeout_s)
        self.timings["server_start_s"] = round(time.time() - t0, 1)
        self.timings["gpu_used_mib_after_start"] = _gpu_used_mib()
        self.info = {k: info.get(k) for k in ("lm_backend", "flash_precision", "audio_backend", "audio_device")}
        try:
            self.launch = self._get("/api/launch", timeout=10)
        except Exception:  # noqa: BLE001
            self.launch = None
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        _log(f"ACE Music V1 Flash ready on 127.0.0.1:{self.port}: {self.info} {self.timings}")

    def teardown(self) -> None:
        """Stop the acemusic service and its model workers (the whole process group)."""
        server = getattr(self, "server", None)
        if server is None or server.poll() is not None:
            return
        try:
            self._post("/api/shutdown", {}, timeout=5)
            server.wait(timeout=40)
            return
        except Exception:  # noqa: BLE001
            pass
        for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
            try:
                os.killpg(server.pid, sig)
            except (ProcessLookupError, PermissionError):
                return
            try:
                server.wait(timeout=wait)
                time.sleep(1)
            except subprocess.TimeoutExpired:
                continue

    # ---------------------------------------------------------------- inputs

    @staticmethod
    def _from_messages(messages: Any) -> str:
        """The description from the last user message of a chat request (options then ride in extra_body)."""
        if not isinstance(messages, list):
            return ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                return " ".join(str(p.get("text", "")) for p in content or [] if isinstance(p, dict)
                                and p.get("type") == "text")
        return ""

    def _parse(self, inp: Dict[str, Any]) -> Dict[str, Any]:
        f: Dict[str, Any] = dict(inp)
        if isinstance(f.get("audio_body"), dict):  # /v1/audio/generate body
            f = {**f["audio_body"], **{k: v for k, v in f.items() if k != "audio_body"}}
        if isinstance(f.get("extra_body"), dict):
            f = {**f, **f["extra_body"]}
        caption = str(f.get("caption") or f.get("prompt") or f.get("input") or self._from_messages(f.get("messages"))).strip()
        if not caption:
            raise InvalidInput("expected a description of the song in 'caption' (or 'prompt' / 'input')")
        lyrics = str(f.get("lyrics") or "")
        if len(lyrics) > self.max_lyrics_chars:
            raise InvalidInput(f"lyrics are {len(lyrics)} characters; the limit is {self.max_lyrics_chars}")
        fmt = str(f.get("response_format") or f.get("format") or "mp3").lower()
        if fmt not in FORMATS:
            raise InvalidInput(f"response_format must be one of {sorted(FORMATS)}")
        body: Dict[str, Any] = {"caption": caption, "lyrics": lyrics, "max_duration": self.max_seconds}
        if f.get("duration") is not None:
            duration = float(f["duration"])
            if duration <= 0 or duration > self.max_seconds:
                raise InvalidInput(f"duration must be above 0 and at most {self.max_seconds} s")
            body["duration"] = duration
        for key in ("seed", "bpm", "timesignature", "steps"):
            if f.get(key) is not None:
                body[key] = int(f[key])
        if f.get("cfg_scale") is not None:
            body["cfg_scale"] = float(f["cfg_scale"])
        for key in ("language", "keyscale", "plan_caption"):
            if f.get(key):
                body[key] = str(f[key])
        if f.get("abc") is not None:
            body["abc"] = str(f["abc"]).lower() in ("1", "true", "yes")
        if isinstance(f.get("sampling"), dict):
            body["sampling"] = f["sampling"]
        return {"body": body, "format": fmt}

    # ---------------------------------------------------------------- song

    def _song(self, body: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        started = self._post("/api/sessions", body)
        sid = started["id"]
        seq, status = 0, started.get("status")
        plan: Dict[str, Any] = {}
        score: Optional[str] = None
        first_pcm: Optional[float] = None
        stages: Dict[str, Dict[str, Any]] = {}
        dit_s = decoder_s = 0.0
        windows = 0
        error: Optional[str] = None
        samples = 0
        deadline = t0 + self.song_timeout_s
        while time.time() < deadline:
            page = self._get(f"/api/sessions/{sid}/events?since={seq}", timeout=30)
            for ev in page.get("events", []):
                seq = max(seq, int(ev.get("seq", seq)))
                kind = ev.get("event")
                if kind == "metadata":
                    plan = ev.get("metadata") or plan
                elif kind == "abc_final":
                    score = ev.get("text")
                elif kind == "first_pcm" and first_pcm is None:
                    first_pcm = ev.get("elapsed")
                elif kind == "stage_end":
                    stages[str(ev.get("stage"))] = {"seconds": ev.get("seconds"), "tokens": ev.get("tokens")}
                elif kind == "dit":
                    dit_s += float(ev.get("seconds") or 0)
                    windows += 1
                elif kind == "decoder":
                    decoder_s += float(ev.get("seconds") or 0)
                elif kind == "audio":
                    samples = max(samples, int(ev.get("end") or 0))
                elif kind == "error":
                    error = ev.get("message")
            status = page.get("status", status)
            if status in ("complete", "failed", "stopped"):
                break
            time.sleep(0.5)
        else:
            self._post(f"/api/sessions/{sid}/stop", {})
            raise RuntimeError(f"song {sid} not finished after {self.song_timeout_s} s")
        if status != "complete":
            raise RuntimeError(f"song {sid} ended {status}: {error or 'see the service log'}")
        generate_s = time.time() - t0
        return {"id": sid, "plan": plan, "score": score, "first_pcm_s": first_pcm, "stages": stages,
                "dit_s": round(dit_s, 2), "decoder_s": round(decoder_s, 2), "windows": windows,
                "seconds": samples / 48000.0, "generate_s": generate_s, "seed": started.get("options", {}).get("seed")}

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        t0 = time.time()
        req = self._parse(job.input)
        song = self._song(req["body"])
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/sessions/{song['id']}/{req['format']}",
                                    timeout=120) as r:
            audio = r.read()
        music = song["stages"].get("music") or {}
        seconds = song["seconds"]
        return Result(output={
            "audio_b64": base64.b64encode(audio).decode(),
            "format": req["format"],
            "sample_rate": 48000,
            "channels": 2,
            "seconds": round(seconds, 2),
            "bytes": len(audio),
            "song_id": song["id"],
            "seed": song["seed"],
            "plan": song["plan"],
            "score": song["score"],
            "timings": {
                "first_audio_s": round(song["first_pcm_s"], 2) if song["first_pcm_s"] is not None else None,
                "generate_s": round(song["generate_s"], 2),
                "total_s": round(time.time() - t0, 2),
                "x_realtime": round(seconds / song["generate_s"], 2) if song["generate_s"] > 0 else None,
                "stages": song["stages"],
                "music_tokens_per_s": round(music["tokens"] / music["seconds"], 1)
                if music.get("tokens") and music.get("seconds") else None,
                "dit_s": song["dit_s"],
                "decoder_s": song["decoder_s"],
                "windows": song["windows"],
            },
            "gpu_used_mib": _gpu_used_mib(),
            "runtime": {**getattr(self, "info", {}), "precision": self.precision, "staged": self.staged,
                        "release": self.release},
            "model": f"{self.hf_repo}@{self.hf_revision[:12]}",
            "attribution": ATTRIBUTION,
        })
