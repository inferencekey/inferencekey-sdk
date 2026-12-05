"""A custom backend that runs **LongCat-Video-Avatar 1.6** (Meituan): one photo plus a speech track in, a talking video out.

LongCat-Video-Avatar 1.6 (https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6,
MIT) animates a person from a reference image and an audio track: lips follow
the speech, the head and hands move with it, and the clip can be extended
segment by segment ("video continuation") while keeping the same face. It is
built on LongCat-Video (a 13.6B video diffusion transformer, umT5-XXL text
encoder, Wan VAE) with Whisper-large-v3 as the audio encoder, and ships two
distillation LoRAs (DMD and OPSD) so a segment takes 8 denoising steps.

This backend runs the authors' own script
(``run_demo_avatar_single_audio_to_video.py`` from
github.com/meituan-longcat/LongCat-Video, pinned below) with the flags of their
quick start for the 1.6 model (``--use_distill --model_type avatar-v1.6
--mix_steps 4 --mix_alpha 1.0``), on one GPU (the equivalent of ``torchrun
--nproc_per_node=1 ... --context_parallel_size=1``). One subprocess per
request: every request loads the models again (about a minute from the page
cache) and an out-of-memory error ends that request, never the backend.

Files fetched by ``setup()`` (about 63 GB): from ``meituan-longcat/LongCat-Video``
the tokenizer, the umT5 text encoder and the VAE; from
``meituan-longcat/LongCat-Video-Avatar-1.6`` the bf16 DiT (``base_model``),
both LoRAs, the scheduler, Whisper-large-v3 (fp16 safetensors only) and the
vocal separator. With ``LONGCAT_DIT=int8`` it fetches the official
weight-only INT8 DiT (``base_model_int8``, 16 GB) instead of the bf16 one.

Contract (``task_type`` text2image, so the workload answers on the OpenAI
images route ``POST .../v1/images/generations``; the caller's JSON arrives in
``input.passthrough_body``):

* generate: ``{"image_b64", "audio_b64", "prompt", "num_segments",
  "resolution", "int8", "vram_limit_gib", "mix_steps", "mix_alpha"}``.
  ``image_b64`` is the person (PNG/JPEG), ``audio_b64`` the speech (WAV, MP3,
  FLAC). ``num_segments`` 1 gives 93 frames at 25 fps (3.7 s); each extra
  segment adds 80 frames (3.2 s) by continuation, so 3 segments are 10.1 s.
  ``resolution`` ``480p`` (default) or ``720p``. ``int8`` uses the official
  INT8 DiT. ``vram_limit_gib`` caps the PyTorch memory of the run to emulate a
  smaller card. With only a prompt (the dashboard's image tester) it animates
  the authors' own example (``assets/avatar/single/man.png`` and ``man.mp3``)
  for one segment.
* answer: one request waits at most ``wait_s`` (default 270 s). If the clip is
  not done the answer is ``{"clip_id", "status": "running"}``; ask again with
  ``{"clip_id": "..."}``. When it is done: ``status: "done"``,
  ``data[0].b64_json`` (the middle frame as JPEG), the MP4 (H.264 + the input
  speech as AAC) in parts of 2 MB (``mp4_b64`` = part 0, ``parts``,
  ``mp4_bytes``, ``mp4_sha256``; fetch part n with ``{"clip_id", "part": n}``),
  ``wall_s``, ``load_s`` (models), ``generate_s`` (segments, VAE and save),
  ``seconds_per_segment``, ``peak_allocated_mib`` / ``peak_reserved_mib``
  (PyTorch) and ``card_peak_mib`` (``nvidia-smi``).

Environment (the workload's ``config.env``):

* ``LONGCAT_HOME``: where the weights and the authors' code go (default
  ``~/.cache/longcat-avatar``). Use a local disk.
* ``LONGCAT_DIT``: ``bf16`` (default, 32 GB DiT) or ``int8`` (the official
  INT8 DiT, 16 GB): which DiT setup downloads and requests use unless they
  say ``int8``. The other one is fetched the first time a request asks for it.
* ``HF_TOKEN``: optional (the repositories are public).

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 --backend backend:LongCatAvatarBackend

License: this file is Apache-2.0 like the SDK examples; the LongCat-Video code
and the LongCat-Video-Avatar 1.6 weights are MIT (Meituan). The model animates
whatever face it is given: only use photos and voices you have the right to use.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from inferencekey.backend import BackendContext, CustomBackend, Job, Result

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: The authors' code and weights this backend was tested with (2026-12-05).
CODE_REPO = "https://github.com/meituan-longcat/LongCat-Video.git"
CODE_COMMIT = "58eb336edc5c8c63389838727e40b8c18434e54e"
BASE_REPO, BASE_REV = "meituan-longcat/LongCat-Video", "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"
AVATAR_REPO, AVATAR_REV = "meituan-longcat/LongCat-Video-Avatar-1.6", "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"
BASE_FILES = ["config.json", "model_index.json", "tokenizer/*", "text_encoder/*", "vae/*", "scheduler/*"]
AVATAR_FILES = ["config.json", "model_index.json", "scheduler/*", "loraA/*", "loraB/*",
                "vocal_separator/*", "whisper-large-v3/config.json", "whisper-large-v3/generation_config.json",
                "whisper-large-v3/preprocessor_config.json", "whisper-large-v3/model.safetensors"]
BF16_FILES = ["base_model/*"]
INT8_FILES = ["base_model_int8/*"]

SCRIPT = "run_demo_avatar_single_audio_to_video.py"
DEFAULT_PROMPT = ("A person speaks to the camera in a natural, friendly way, with small head movements and "
                  "natural hand gestures, steady framing, soft even light.")
PART_BYTES = 2_000_000
KEEP_FILES = 24
MAX_INPUT_BYTES = 20_000_000

#: Runs the authors' script in this process as rank 0 of a one-GPU job; caps PyTorch memory first when asked.
RUNNER = r'''
import json, os, runpy, sys
import torch
cap = float(os.environ.get("LONGCAT_VRAM_CAP_GIB") or 0)
if cap > 0:
    total = torch.cuda.mem_get_info(0)[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / total), 0)
script = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(script))  # like `python script.py`: the authors' package sits next to it
sys.argv = [script] + sys.argv[2:]
try:
    runpy.run_path(script, run_name="__main__")
finally:
    print("LONGCAT_RUNNER_PEAK " + json.dumps({
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20)}), file=sys.stderr, flush=True)
'''


def _log(message: str) -> None:
    print(f"[longcat-backend] {message}", file=sys.stderr, flush=True)


class _VramSampler:
    """Polls ``nvidia-smi`` twice a second and keeps the peak of memory.used (the whole card)."""

    def __init__(self) -> None:
        self.peak = 0
        self.last = 0
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-lms", "500"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError:
            self._proc = None
            return
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        for line in self._proc.stdout:
            try:
                self.last = int(line.strip())
            except ValueError:
                continue
            self.peak = max(self.peak, self.last)

    def reset(self) -> None:
        self.peak = self.last


class _Task:
    def __init__(self, task_id: str, params: dict) -> None:
        self.id = task_id
        self.params = params
        self.started = time.time()
        self.done = threading.Event()
        self.result: dict | None = None
        self.error: str | None = None
        self.path: Path | None = None
        self.sha256 = ""


class LongCatAvatarBackend(CustomBackend):
    """LongCat-Video-Avatar 1.6: a photo and a speech track in, an MP4 of that person talking out."""

    name = "longcat-avatar-1-6"
    version = "0.1.0"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.10,<3.11"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        t0 = time.time()
        self.home = Path(os.environ.get("LONGCAT_HOME") or Path.home() / ".cache" / "longcat-avatar")
        self.home.mkdir(parents=True, exist_ok=True)
        self._ensure_ffmpeg()
        self.code = self._fetch_code()
        t_code = time.time()
        self.weights = self.home / "weights"
        self.ckpt = self.weights / "LongCat-Video-Avatar-1.6"  # the script reads ../LongCat-Video next to it
        self.default_int8 = os.environ.get("LONGCAT_DIT", "bf16") == "int8"
        dit = INT8_FILES if self.default_int8 else BF16_FILES
        dl = self._download([(BASE_REPO, BASE_REV, BASE_FILES, self.weights / "LongCat-Video"),
                             (AVATAR_REPO, AVATAR_REV, AVATAR_FILES + dit, self.ckpt)])
        t_dl = time.time()
        self.runner = self.home / "longcat_runner.py"
        self.runner.write_text(RUNNER)

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("LongCat-Video-Avatar needs a CUDA GPU")
        import flash_attn  # noqa: F401  - fail at setup, not on the first request

        self.card = torch.cuda.get_device_name(0)
        self.total_gib = torch.cuda.mem_get_info(0)[1] / 2**30
        _log(f"card {self.card} {self.total_gib:.1f} GiB, torch {torch.__version__}, flash_attn {flash_attn.__version__}")
        self.vram = _VramSampler()
        self.lock = threading.Lock()
        self.tasks: "collections.OrderedDict[str, _Task]" = collections.OrderedDict()
        self.results = Path(tempfile.mkdtemp(prefix="longcat-clips-"))
        self.setup_timings = {"code_s": round(t_code - t0, 1), "download_s": round(t_dl - t_code, 1), **dl,
                              "setup_s": round(time.time() - t0, 1)}
        _log(f"ready: {json.dumps(self.setup_timings)}")

    def _ensure_ffmpeg(self) -> None:
        """The authors' code calls `ffmpeg` (saving the MP4, the vocal separator); use imageio-ffmpeg's if the box has none."""
        if shutil.which("ffmpeg"):
            return
        import imageio_ffmpeg

        bindir = self.home / "bin"
        bindir.mkdir(exist_ok=True)
        link = bindir / "ffmpeg"
        if not link.exists():
            link.symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
        os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"
        _log(f"ffmpeg from imageio-ffmpeg: {link}")

    def _fetch_code(self) -> Path:
        repo = self.home / "LongCat-Video"
        if (repo / SCRIPT).is_file():
            return repo
        shutil.rmtree(repo, ignore_errors=True)
        run = lambda *a: subprocess.run(list(a), check=True)  # noqa: E731
        run("git", "init", "-q", str(repo))
        run("git", "-C", str(repo), "remote", "add", "origin", CODE_REPO)
        run("git", "-C", str(repo), "fetch", "-q", "--depth", "1", "origin", CODE_COMMIT)
        run("git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD")
        return repo

    @staticmethod
    def _download(items: list) -> dict:
        from huggingface_hub import snapshot_download

        stats = {}
        for repo, rev, patterns, dest in items:
            t = time.time()
            snapshot_download(repo, revision=rev, allow_patterns=patterns, local_dir=str(dest), max_workers=16)
            size = sum(p.stat().st_size for p in dest.rglob("*")
                       if p.is_file() and ".cache" not in p.relative_to(dest).parts)
            stats[repo.split("/")[1]] = {"gb": round(size / 1e9, 2), "s": round(time.time() - t, 1)}
            _log(f"{repo}: {size / 1e9:.2f} GB in {time.time() - t:.1f}s")
        return stats

    # ------------------------------------------------------------- generation

    def _run_logged(self, cmd: list[str], env: dict, cwd: Path) -> tuple[int, list[str], dict, list[tuple[float, str]]]:
        """Run a command, keep every output line with the seconds since start, and the runner's peak line."""
        t0 = time.time()
        lines: list[str] = []
        marks: list[tuple[float, str]] = []
        peak: dict = {}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                cwd=str(cwd), bufsize=1)
        for raw in proc.stdout:
            line = raw.rstrip()
            if line.startswith("LONGCAT_RUNNER_PEAK "):
                peak = json.loads(line.split(" ", 1)[1])
                continue
            dt = time.time() - t0
            if line.startswith("Generating segment"):
                marks.append((dt, line))
            lines.append(f"{dt:7.1f}s {line[:400]}")
            print(f"[longcat-run] {line[:400]}", file=sys.stderr, flush=True)
        return proc.wait(), lines, peak, marks

    def _generate(self, task: _Task) -> dict:
        p = task.params
        work = self.results / task.id
        work.mkdir(parents=True, exist_ok=True)
        if p.get("image_bytes"):
            image = work / "person.png"
            image.write_bytes(p.pop("image_bytes"))
        else:
            image = self.code / "assets" / "avatar" / "single" / "man.png"
        if p.get("audio_bytes"):
            audio = work / f"speech{p.pop('audio_ext')}"
            audio.write_bytes(p.pop("audio_bytes"))
        else:
            audio = self.code / "assets" / "avatar" / "single" / "man.mp3"
        audio = self._pad_audio(audio, work, p["num_segments"])
        (work / "input.json").write_text(json.dumps(
            {"prompt": p["prompt"], "cond_image": str(image), "cond_audio": {"person1": str(audio)}}))
        if p["int8"] and not (self.ckpt / "base_model_int8" / "quantized_model.safetensors.index.json").is_file():
            self._download([(AVATAR_REPO, AVATAR_REV, INT8_FILES, self.ckpt)])
        if not p["int8"] and not (self.ckpt / "base_model" / "diffusion_pytorch_model.safetensors.index.json").is_file():
            self._download([(AVATAR_REPO, AVATAR_REV, BF16_FILES, self.ckpt)])
        cmd = [sys.executable, "-u", str(self.runner), SCRIPT,
               "--context_parallel_size=1", f"--checkpoint_dir={self.ckpt}", "--stage_1=ai2v",
               f"--input_json={work / 'input.json'}", f"--output_dir={work / 'out'}",
               f"--resolution={p['resolution']}", f"--num_segments={p['num_segments']}",
               "--ref_img_index=10", "--mask_frame_range=0",
               "--use_distill", "--lora_path", "loraB/lora.safetensors", "--model_type", "avatar-v1.6",
               f"--mix_steps={p['mix_steps']}", f"--mix_alpha={p['mix_alpha']}"]
        if p["int8"]:
            cmd.append("--use_int8")
        env = dict(os.environ)
        # torchrun --nproc_per_node=1 sets these; the script reads RANK and initialises NCCL with them.
        env.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", LOCAL_WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(random.randint(29500, 29999)))
        env["LONGCAT_VRAM_CAP_GIB"] = str(p["vram_limit_gib"] or 0)
        self.vram.reset()
        t = time.time()
        rc, lines, peak, marks = self._run_logged(cmd, env, self.code)
        wall = time.time() - t
        name = "ai2v_demo_1.mp4" if p["num_segments"] == 1 else f"video_continue_{p['num_segments']}.mp4"
        out = work / "out" / name
        if rc != 0 or not out.is_file():
            tail = [ln for ln in lines if "Error" in ln or "error" in ln][-3:] or lines[-3:]
            raise RuntimeError(f"generation exited with {rc} after {wall:.0f}s: {' | '.join(tail)[-900:]}")
        load_s = marks[0][0] if marks else None
        seg = [round(b[0] - a[0], 1) for a, b in zip(marks, marks[1:])]
        return {"wall_s": round(wall, 1), "load_s": round(load_s, 1) if load_s else None,
                "generate_s": round(wall - load_s, 1) if load_s else None, "seconds_per_segment": seg,
                "log": lines[-80:], **peak, "card_peak_mib": self.vram.peak, "path": out, **self._probe(out)}

    @staticmethod
    def _pad_audio(audio: Path, work: Path, segments: int) -> Path:
        """Pad the speech with silence to the length of the video the script will make.

        The authors' script pads the speech internally for the model, but muxes
        the original file into the MP4 with ffmpeg ``-shortest``: when the
        speech is shorter than the video, ffmpeg stops at the end of the audio,
        closes its input and the script dies with ``BrokenPipeError`` after all
        the segments are done (we hit this with an 8.9 s speech and 3 segments,
        10.1 s). A padded copy avoids it; the extra seconds are silent.
        """
        frames = 93 + (segments - 1) * 80
        need = frames / 25 + 0.2
        import soundfile

        try:
            have = float(soundfile.info(str(audio)).duration)
        except Exception:  # noqa: BLE001 - unknown length: pad anyway
            have = 0.0
        if have >= need:
            return audio
        padded = work / "speech-padded.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-af", "apad", "-t", f"{need:.2f}", str(padded)], check=True)
        _log(f"speech {have:.2f}s padded with silence to {need:.2f}s ({segments} segments, {frames} frames)")
        return padded

    @staticmethod
    def _probe(path: Path) -> dict:
        import av

        with av.open(str(path)) as c:
            v = next((s for s in c.streams if s.type == "video"), None)
            a = next((s for s in c.streams if s.type == "audio"), None)
            info = {"seconds_of_video": round(float(c.duration or 0) / 1e6, 2)}
            if v is not None:
                info.update(width=v.codec_context.width, height=v.codec_context.height,
                            fps=float(v.average_rate or 0), frames=v.frames)
            info["audio"] = None if a is None else {"codec": a.codec_context.name,
                                                    "sample_rate": a.codec_context.sample_rate}
        return info

    @staticmethod
    def _middle_frame(path: Path) -> bytes:
        import av

        with av.open(str(path)) as c:
            frames = [f for f in c.decode(video=0)]
        buf = io.BytesIO()
        frames[len(frames) // 2].to_image().save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    @staticmethod
    def _decode(src: dict, key: str) -> bytes:
        try:
            raw = base64.b64decode(str(src[key]))
        except Exception:
            raise InvalidInput(f"`{key}` is not base64")
        if len(raw) > MAX_INPUT_BYTES:
            raise InvalidInput(f"`{key}` is too large")
        return raw

    def _params(self, src: dict) -> dict:
        p = {
            "prompt": str(src.get("prompt") or "").strip() or DEFAULT_PROMPT,
            "num_segments": int(src.get("num_segments") or 1),
            "resolution": str(src.get("resolution") or "480p"),
            "int8": bool(src["int8"]) if src.get("int8") is not None else self.default_int8,
            "vram_limit_gib": float(src.get("vram_limit_gib") or 0),
            "mix_steps": int(src.get("mix_steps") if src.get("mix_steps") is not None else 4),
            "mix_alpha": float(src.get("mix_alpha") if src.get("mix_alpha") is not None else 1.0),
        }
        if not 1 <= p["num_segments"] <= 20:
            raise InvalidInput("`num_segments` must be between 1 and 20 (3.7 s, then +3.2 s each)")
        if p["resolution"] not in ("480p", "720p"):
            raise InvalidInput("`resolution` must be 480p or 720p")
        if not 0 <= p["mix_steps"] <= 8 or not 0.0 <= p["mix_alpha"] <= 1.0:
            raise InvalidInput("`mix_steps` must be 0-8 and `mix_alpha` 0-1")
        if src.get("image_b64"):
            from PIL import Image

            try:
                img = Image.open(io.BytesIO(self._decode(src, "image_b64"))).convert("RGB")
            except InvalidInput:
                raise
            except Exception:
                raise InvalidInput("`image_b64` is not a PNG/JPEG image")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            p["image_bytes"] = buf.getvalue()
        if src.get("audio_b64"):
            raw = self._decode(src, "audio_b64")
            ext = ".wav" if raw[:4] == b"RIFF" else ".flac" if raw[:4] == b"fLaC" else ".mp3"
            p["audio_bytes"], p["audio_ext"] = raw, ext
        elif src.get("image_b64"):
            raise InvalidInput("send `audio_b64` (the speech) with your image")
        return p

    # --------------------------------------------------------------- running

    def _run_task(self, task: _Task) -> None:
        try:
            with self.lock:
                shown = {k: v for k, v in task.params.items() if k not in ("image_bytes", "audio_bytes")}
                _log(f"task {task.id}: {json.dumps(shown)[:600]}")
                p = dict(task.params)
                out = self._generate(task)
                task.path = out.pop("path")
                task.sha256 = hashlib.sha256(task.path.read_bytes()).hexdigest()
                jpeg = self._middle_frame(task.path)
                task.result = {
                    "created": int(time.time()), "data": [{"b64_json": base64.b64encode(jpeg).decode("ascii")}],
                    "output_format": "jpeg", "model": f"{AVATAR_REPO} ({'INT8' if p['int8'] else 'bf16'} DiT)",
                    "status": "done", "clip_id": task.id, "prompt": p["prompt"],
                    "requested": {k: p[k] for k in ("num_segments", "resolution", "int8", "vram_limit_gib",
                                                     "mix_steps", "mix_alpha")},
                    "own_inputs": "image_bytes" in task.params or (self.results / task.id / "person.png").is_file(),
                    "card": self.card, "request_wall_s": round(time.time() - task.started, 2), **out,
                }
            _log(f"task {task.id} done: {json.dumps({k: v for k, v in task.result.items() if k not in ('data', 'log')})[:1500]}")
        except Exception as e:  # noqa: BLE001 - reported to the caller on the next poll
            task.error = f"{type(e).__name__}: {e}"
            _log(f"task {task.id} failed: {task.error}")
        finally:
            task.done.set()

    def _answer(self, task: _Task, part: int = 0) -> dict:
        if not task.done.is_set():
            return {"status": "running", "clip_id": task.id, "elapsed_s": round(time.time() - task.started, 1),
                    "data": []}
        if task.error:
            return {"status": "failed", "clip_id": task.id, "error": task.error, "data": []}
        size = task.path.stat().st_size
        parts = (size + PART_BYTES - 1) // PART_BYTES
        if not 0 <= part < parts:
            raise InvalidInput(f"`part` must be between 0 and {parts - 1}")
        with task.path.open("rb") as f:
            f.seek(part * PART_BYTES)
            chunk = f.read(PART_BYTES)
        head = task.result if part == 0 else {"status": "done", "clip_id": task.id, "data": []}
        return {**head, "part": part, "parts": parts, "mp4_bytes": size, "mp4_sha256": task.sha256,
                "mp4_b64": base64.b64encode(chunk).decode("ascii")}

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        src = job.input
        passthrough = job.input.get("passthrough_body")
        if isinstance(passthrough, dict) and passthrough:
            src = passthrough
        if src.get("info"):
            return Result({"status": "info", "card": self.card, "setup": self.setup_timings,
                           "tasks": [{"clip_id": t.id, "done": t.done.is_set()} for t in self.tasks.values()],
                           "data": []})
        wait_s = float(src.get("wait_s") if src.get("wait_s") is not None else 270)
        if src.get("clip_id"):
            task = self.tasks.get(str(src["clip_id"]))
            if task is None:
                raise InvalidInput(f"unknown or expired clip_id {src['clip_id']!r}")
            if "part" not in src:
                task.done.wait(timeout=max(0.0, min(wait_s, 270)))
            return Result(self._answer(task, int(src.get("part") or 0)))
        params = self._params(src)
        if self.lock.locked():
            busy = next((t.id for t in reversed(self.tasks.values()) if not t.done.is_set()), None)
            raise InvalidInput(f"busy with {busy}; poll it with clip_id and send this one after")
        task = _Task(uuid.uuid4().hex[:16], params)
        self.tasks[task.id] = task
        while len(self.tasks) > KEEP_FILES:
            _, old = self.tasks.popitem(last=False)
            shutil.rmtree(self.results / old.id, ignore_errors=True)
        threading.Thread(target=self._run_task, args=(task,), daemon=True).start()
        task.done.wait(timeout=max(0.0, min(wait_s, 270)))
        return Result(self._answer(task))
