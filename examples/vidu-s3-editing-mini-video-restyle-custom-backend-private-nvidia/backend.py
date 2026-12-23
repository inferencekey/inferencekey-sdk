"""A custom backend that runs **Vidu S3 Editing Mini** (ShengShu) on one NVIDIA GPU: a video plus an edit prompt (and up to two reference images) in, the restyled video out.

Vidu S3 (https://huggingface.co/GensPI/Vidu-S3, Vidu S3 Community Model
License) ships two real-time video models, Avatar and Editing. Editing changes
a camera feed or a recorded clip, following its motion: swap the person for a
character, change the clothes, the props or the background, guided by text,
one or two reference images, or both. Each task has a Pro (MoE) and a Mini
(dense) backbone and a task-specific refiner. This backend runs **Editing
Mini**: the 12.8B dense backbone in INT8, the 6.5B INT8 editing refiner, the
LightVAE decoder, the encoder half of Google's T5Gemma 9B (gated: accept its
terms on Hugging Face first) and the Wan 2.2 video VAE.

It runs the authors' own offline pipeline
(``engine.apps.validate_transformers`` from github.com/shengshu-ai/Vidu-S3,
pinned below, the program behind their ``scripts/run_editing.sh``) under
``torch.distributed.run --nproc_per_node=1``. The authors' CLI needs four
GPUs; to run it on one card ``setup()`` applies three small, checked text
patches to that file (nothing else is changed):

1. accept one rank as well as four (``world_size not in (1, 4)``);
2. run the T5Gemma encoder on one device instead of splitting it over four
   (``pipeline_parallel`` only with four or more visible GPUs), or on the CPU
   when ``VIDU_TEXT_DEVICE=cpu``;
3. cap the PyTorch memory of the run when ``VIDU_VRAM_CAP_GIB`` is set (to
   emulate a smaller card).

The pipeline is sequential (text encoder, video VAE encoder, backbone, then
refiner and decoder), each stage freed before the next, which is why one card
is enough. One subprocess per request: every request loads the models again
from the local disk, and an out-of-memory error ends that request, never the
backend. Attention uses SageAttention kernels that the authors build only for
Ada (SM89, e.g. L40S, RTX 6000 Ada, RTX 4090), Hopper (SM90) and Blackwell
(SM100/103/120/121): Ampere cards (A100, A40, RTX 3090) are not supported.

Files fetched by ``setup()`` (about 48 GB): from ``GensPI/Vidu-S3``
``editing-mini/backbone/quantized`` (18.0 GB), ``refiner/editing/quantized``
(8.5 GB) and ``lightvae``; the four encoder shards of
``google/t5gemma-9b-9b-prefixlm-it`` (18.5 GB of its 40.7 GB, with a trimmed
shard index, the decoder is never loaded) plus its tokenizer and config; and
``Wan2.2_VAE.pth`` from ``Wan-AI/Wan2.2-TI2V-5B`` (2.8 GB). They are laid out
as the authors' ``--model-root`` expects.

Contract (``task_type`` text2image, so the workload answers on the OpenAI
images route ``POST .../v1/images/generations``; the caller's JSON arrives in
``input.passthrough_body``):

* edit: ``{"video_b64", "reference_images_b64": [...], "prompt", "duration",
  "resolution", "vram_limit_gib", "text_device"}``. ``video_b64`` is the
  source clip (MP4/MOV/WebM, read at 24 fps), ``reference_images_b64`` zero,
  one or two images (``<Image1>``, ``<Image2>`` in the prompt). ``prompt`` is
  the edit caption; the authors recommend their structured format (see
  ``.agents/skills/s3-editing-prompt-writing`` in their repo).
  ``duration`` seconds of the source to edit (default: all of it, at most 30).
  ``resolution`` the backbone area preset: ``384``, ``512`` (default, the
  authors' setting) or ``768``. ``vram_limit_gib`` caps PyTorch memory.
  ``text_device`` ``cuda`` (default) or ``cpu`` for the T5Gemma encoder.
  ``{"example": true, "duration": 4}`` runs the authors' official example
  (their source clip, two reference images and caption). With only a prompt
  (the dashboard's image tester) it edits the authors' source clip with that
  prompt and no reference image.
* answer: one request waits at most ``wait_s`` (default 270 s). If the clip is
  not done the answer is ``{"clip_id", "status": "running"}``; ask again with
  ``{"clip_id": "..."}``. When it is done: ``status: "done"``,
  ``data[0].b64_json`` (the middle frame as JPEG), the MP4 in parts of 2 MB
  (``mp4_b64`` = part 0, ``parts``, ``mp4_bytes``, ``mp4_sha256``; fetch part
  n with ``{"clip_id", "part": n}``), ``wall_s``, ``stages`` (seconds and
  peak PyTorch memory of every stage, from the authors' own report),
  ``card_peak_mib`` (``nvidia-smi``) and the output size.

Environment (the workload's ``config.env``):

* ``HF_TOKEN``: required, from a Hugging Face account that accepted the
  T5Gemma terms.
* ``VIDU_HOME``: where the weights and the authors' code go (default
  ``~/.cache/vidu-s3``). Use a local disk.

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 --backend backend:ViduS3EditingBackend

License: this file is Apache-2.0 like the SDK examples. The Vidu S3 code and
weights are under the Vidu S3 Community Model License Agreement (with its
Acceptable Use Policy), T5Gemma under the Gemma terms and the Wan VAE under
Apache-2.0: read them before you use the outputs. Only edit videos of people
who agreed to it.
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

#: The authors' code and the weights this backend was tested with (2026-12-23).
CODE_REPO = "https://github.com/shengshu-ai/Vidu-S3.git"
CODE_COMMIT = "667b55a0358e19827cb6858dcbdc2ddb3d25f6c7"
VIDU_REPO = "GensPI/Vidu-S3"
VIDU_FILES = ["editing-mini/backbone/quantized/*", "refiner/editing/quantized/*", "lightvae/*"]
T5_REPO = "google/t5gemma-9b-9b-prefixlm-it"
T5_SMALL = ["config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json",
            "tokenizer.model", "tokenizer_config.json", "model.safetensors.index.json"]
WAN_REPO, WAN_FILE = "Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth"

PART_BYTES = 2_000_000
KEEP_FILES = 24
MAX_INPUT_BYTES = 20_000_000
MAX_SECONDS = 30.0

#: (old, new) text patches applied once to engine/apps/validate_transformers.py; each must match exactly once.
PATCHES = [
    ('    if dist.get_world_size() != 4:\n        raise ValueError("Validation requires exactly four torchrun ranks")',
     '    if dist.get_world_size() not in (1, 4):\n'
     '        raise ValueError("Validation requires one or four torchrun ranks")'),
    ('T5GemmaTextEncoder(str(args.text_encoder), device="cuda", dtype="bf16", pipeline_parallel=True)',
     'T5GemmaTextEncoder(str(args.text_encoder), device=os.environ.get("VIDU_TEXT_DEVICE") or "cuda", '
     'dtype="bf16", pipeline_parallel=torch.cuda.device_count() >= 4 and not os.environ.get("VIDU_TEXT_DEVICE"))'),
    ('    torch.cuda.set_device(device)\n',
     '    torch.cuda.set_device(device)\n'
     '    if float(os.environ.get("VIDU_VRAM_CAP_GIB") or 0) > 0:  # emulate a smaller card\n'
     '        torch.cuda.set_per_process_memory_fraction(\n'
     '            min(1.0, float(os.environ["VIDU_VRAM_CAP_GIB"]) * 2**30 / torch.cuda.mem_get_info(device)[1]), device)\n'),
]
PATCH_MARK = "# patched for one GPU by the InferenceKey example backend\n"


def _log(message: str) -> None:
    print(f"[vidu-backend] {message}", file=sys.stderr, flush=True)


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


class ViduS3EditingBackend(CustomBackend):
    """Vidu S3 Editing Mini: a video and an edit prompt (plus reference images) in, the edited MP4 out."""

    name = "vidu-s3-editing-mini"
    version = "0.1.0"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.14,<3.15"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        if not os.environ.get("HF_TOKEN"):
            raise RuntimeError("set HF_TOKEN (an account that accepted the T5Gemma terms) in the workload env")
        t0 = time.time()
        self.home = Path(os.environ.get("VIDU_HOME") or Path.home() / ".cache" / "vidu-s3")
        self.home.mkdir(parents=True, exist_ok=True)
        self.code = self._fetch_code()
        t_code = time.time()
        self.root = self.home / "models"
        dl = self._download()
        t_dl = time.time()

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Vidu S3 needs a CUDA GPU")
        cap = torch.cuda.get_device_capability(0)
        if cap not in ((8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)):
            raise RuntimeError(f"Vidu S3 attention kernels need Ada, Hopper or Blackwell; this card is SM{cap[0]}{cap[1]}")
        import flash_attn  # noqa: F401  - fail at setup, not on the first request
        import sageattention  # noqa: F401

        self.card = torch.cuda.get_device_name(0)
        self.total_gib = torch.cuda.mem_get_info(0)[1] / 2**30
        _log(f"card {self.card} SM{cap[0]}{cap[1]} {self.total_gib:.1f} GiB, torch {torch.__version__} (CUDA {torch.version.cuda})")
        self.vram = _VramSampler()
        self.lock = threading.Lock()
        self.tasks: "collections.OrderedDict[str, _Task]" = collections.OrderedDict()
        self.results = Path(tempfile.mkdtemp(prefix="vidu-clips-"))
        self.setup_timings = {"code_s": round(t_code - t0, 1), "download_s": round(t_dl - t_code, 1), **dl,
                              "setup_s": round(time.time() - t0, 1)}
        _log(f"ready: {json.dumps(self.setup_timings)}")

    def _fetch_code(self) -> Path:
        repo = self.home / "Vidu-S3"
        target = repo / "engine" / "apps" / "validate_transformers.py"
        if not target.is_file():
            shutil.rmtree(repo, ignore_errors=True)
            run = lambda *a: subprocess.run(list(a), check=True)  # noqa: E731
            run("git", "init", "-q", str(repo))
            run("git", "-C", str(repo), "remote", "add", "origin", CODE_REPO)
            run("git", "-C", str(repo), "fetch", "-q", "--depth", "1", "origin", CODE_COMMIT)
            run("git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD")
        text = target.read_text()
        if PATCH_MARK not in text:
            for old, new in PATCHES:
                if text.count(old) != 1:
                    raise RuntimeError(f"the authors' code changed, patch does not apply: {old[:60]!r}")
                text = text.replace(old, new)
            target.write_text(PATCH_MARK + text)
            _log("validate_transformers.py patched for one GPU (3 patches)")
        return repo

    def _download(self) -> dict:
        from huggingface_hub import hf_hub_download, snapshot_download

        stats = {}

        def size(path: Path) -> int:
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.name.endswith(".lock")
                       and ".cache" not in p.relative_to(path).parts)

        t = time.time()
        snapshot_download(VIDU_REPO, allow_patterns=VIDU_FILES, local_dir=str(self.root), max_workers=16)
        stats["vidu_s3"] = {"gb": round(size(self.root) / 1e9, 2), "s": round(time.time() - t, 1)}

        # T5Gemma: only the encoder shards, with an index that lists only their tensors.
        t = time.time()
        te = self.root / "local" / "text_encoder"
        snapshot_download(T5_REPO, allow_patterns=T5_SMALL, local_dir=str(te))
        index_path = te / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        enc = {k: v for k, v in index["weight_map"].items() if ".decoder." not in k and not k.startswith("decoder.")
               and not k.startswith("lm_head")}
        if len(enc) != len(index["weight_map"]):
            index["weight_map"] = enc
            index_path.write_text(json.dumps(index, indent=1))
        shards = sorted(set(enc.values()))
        snapshot_download(T5_REPO, allow_patterns=shards, local_dir=str(te), max_workers=16)
        stats["t5gemma_encoder"] = {"gb": round(size(te) / 1e9, 2), "s": round(time.time() - t, 1), "shards": len(shards)}

        t = time.time()
        vae_dir = self.root / "local" / "video_vae"
        hf_hub_download(WAN_REPO, WAN_FILE, local_dir=str(vae_dir))
        stats["wan_vae"] = {"gb": round(size(vae_dir) / 1e9, 2), "s": round(time.time() - t, 1)}
        for name, s in stats.items():
            _log(f"{name}: {s}")
        return stats

    # ------------------------------------------------------------- generation

    def _run_logged(self, cmd: list[str], env: dict, cwd: Path) -> tuple[int, list[str]]:
        """Run a command, keep every output line with the seconds since start."""
        t0 = time.time()
        lines: list[str] = []
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                cwd=str(cwd), bufsize=1)
        for raw in proc.stdout:
            line = raw.rstrip()
            lines.append(f"{time.time() - t0:7.1f}s {line[:400]}")
            print(f"[vidu-run] {line[:400]}", file=sys.stderr, flush=True)
        return proc.wait(), lines

    def _generate(self, task: _Task) -> dict:
        p = task.params
        work = self.results / task.id
        work.mkdir(parents=True, exist_ok=True)
        assets = self.code / "assets"
        if p["example"]:
            video = assets / "editing_example_source.mp4"
            refs = [assets / "editing_example_subject.webp", assets / "editing_example_background.png"]
            prompt_file = assets / "editing_example_prompt.txt"
        else:
            if p.get("video_bytes"):
                video = work / f"source{p.pop('video_ext')}"
                video.write_bytes(p.pop("video_bytes"))
            else:
                video = assets / "editing_example_source.mp4"
            refs = []
            for n, raw in enumerate(p.pop("ref_bytes", [])):
                path = work / f"reference-{n + 1}.png"
                path.write_bytes(raw)
                refs.append(path)
            prompt_file = work / "edit.txt"
            prompt_file.write_text(p["prompt"], encoding="utf-8")
        out = work / "edited.mp4"
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
               "--nproc_per_node=1", "-m", "engine.apps.validate_transformers",
               "--task", "editing", "--variant", "mini", "--model-root", str(self.root),
               "--backbone", str(self.root / "editing-mini/backbone/quantized"),
               "--refiner", str(self.root / "refiner/editing/quantized"),
               "--text-encoder", str(self.root / "local/text_encoder"),
               "--video-vae", str(self.root / "local/video_vae" / WAN_FILE),
               "--seed", str(p["seed"]), "--resolution", p["resolution"], "--output", str(out),
               "--video", str(video), "--prompt-file", str(prompt_file)]
        for ref in refs:
            cmd += ["--reference-image", str(ref)]
        if p["duration"]:
            cmd += ["--duration", str(p["duration"])]
        env = dict(os.environ)
        env["VIDU_VRAM_CAP_GIB"] = str(p["vram_limit_gib"] or 0)
        env["MASTER_PORT"] = str(random.randint(29500, 29999))
        if p["text_device"] == "cpu":
            env["VIDU_TEXT_DEVICE"] = "cpu"
        else:
            env.pop("VIDU_TEXT_DEVICE", None)
        self.vram.reset()
        t = time.time()
        rc, lines = self._run_logged(cmd, env, self.code)
        wall = time.time() - t
        report_path = out.with_suffix(".json")
        if rc != 0 or not out.is_file():
            tail = [ln for ln in lines if "Error" in ln or "error" in ln][-3:] or lines[-3:]
            raise RuntimeError(f"editing exited with {rc} after {wall:.0f}s: {' | '.join(tail)[-900:]}")
        stages = []
        try:
            report = json.loads(report_path.read_text())
            for s in report["ranks"][0]["stages"]:
                stages.append({"name": s.get("name"), "s": round(s.get("seconds", 0), 1),
                               "peak_allocated_mib": round(s.get("peak_allocated_bytes", 0) / 2**20),
                               "peak_reserved_mib": round(s.get("peak_reserved_bytes", 0) / 2**20)})
        except (OSError, ValueError, KeyError, TypeError):
            report = {}
        return {"wall_s": round(wall, 1), "stages": stages, "log": lines[-60:], "card_peak_mib": self.vram.peak,
                "path": out, "report_path": str(report_path), **self._probe(out)}

    @staticmethod
    def _probe(path: Path) -> dict:
        import av

        with av.open(str(path)) as c:
            v = next((s for s in c.streams if s.type == "video"), None)
            info = {"seconds_of_video": round(float(c.duration or 0) / 1e6, 2)}
            if v is not None:
                info.update(width=v.codec_context.width, height=v.codec_context.height,
                            fps=float(v.average_rate or 0), frames=v.frames)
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
    def _decode(raw_b64, what: str) -> bytes:
        try:
            raw = base64.b64decode(str(raw_b64))
        except Exception:
            raise InvalidInput(f"`{what}` is not base64")
        if len(raw) > MAX_INPUT_BYTES:
            raise InvalidInput(f"`{what}` is too large")
        return raw

    def _params(self, src: dict) -> dict:
        p = {
            "example": bool(src.get("example")),
            "prompt": str(src.get("prompt") or "").strip(),
            "duration": float(src["duration"]) if src.get("duration") else None,
            "resolution": str(src.get("resolution") or "512"),
            "vram_limit_gib": float(src.get("vram_limit_gib") or 0),
            "text_device": str(src.get("text_device") or "cuda"),
            "seed": int(src.get("seed") if src.get("seed") is not None else 42),
        }
        if p["duration"] is not None and not 0.5 <= p["duration"] <= MAX_SECONDS:
            raise InvalidInput(f"`duration` must be between 0.5 and {MAX_SECONDS:.0f} seconds")
        if p["duration"] is None and (p["example"] or not src.get("video_b64")):
            p["duration"] = 4.0  # the authors' source is 30 s long: a short slice unless asked
        if p["resolution"] not in ("384", "512", "768"):
            raise InvalidInput("`resolution` must be 384, 512 or 768")
        if p["text_device"] not in ("cuda", "cpu"):
            raise InvalidInput("`text_device` must be cuda or cpu")
        if p["example"]:
            return p
        if not p["prompt"]:
            raise InvalidInput("send a `prompt` (the edit), or `example: true` for the authors' example")
        if src.get("video_b64"):
            raw = self._decode(src["video_b64"], "video_b64")
            ext = ".webm" if raw[:4] == b"\x1a\x45\xdf\xa3" else ".mov" if raw[4:12] == b"ftypqt  " else ".mp4"
            p["video_bytes"], p["video_ext"] = raw, ext
        refs = src.get("reference_images_b64") or []
        if not isinstance(refs, list) or len(refs) > 2:
            raise InvalidInput("`reference_images_b64` must be a list of at most two images")
        from PIL import Image

        p["ref_bytes"] = []
        for n, item in enumerate(refs):
            try:
                img = Image.open(io.BytesIO(self._decode(item, f"reference_images_b64[{n}]"))).convert("RGB")
            except InvalidInput:
                raise
            except Exception:
                raise InvalidInput(f"`reference_images_b64[{n}]` is not an image")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            p["ref_bytes"].append(buf.getvalue())
        return p

    # --------------------------------------------------------------- running

    def _run_task(self, task: _Task) -> None:
        try:
            with self.lock:
                shown = {k: v for k, v in task.params.items() if k not in ("video_bytes", "ref_bytes", "prompt")}
                shown["prompt_chars"] = len(task.params.get("prompt") or "")
                shown["references"] = len(task.params.get("ref_bytes") or [])
                _log(f"task {task.id}: {json.dumps(shown)[:600]}")
                p = dict(task.params)
                out = self._generate(task)
                task.path = out.pop("path")
                task.sha256 = hashlib.sha256(task.path.read_bytes()).hexdigest()
                jpeg = self._middle_frame(task.path)
                task.result = {
                    "created": int(time.time()), "data": [{"b64_json": base64.b64encode(jpeg).decode("ascii")}],
                    "output_format": "jpeg", "model": f"{VIDU_REPO} editing-mini (INT8 backbone + INT8 refiner)",
                    "status": "done", "clip_id": task.id,
                    "requested": {k: p.get(k) for k in ("example", "duration", "resolution", "vram_limit_gib",
                                                         "text_device", "seed")},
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
