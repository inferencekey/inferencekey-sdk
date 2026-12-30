"""A custom backend that turns a rough "structure" video into a finished one with **PixRenderer** (streaming variant, Apache-2.0).

PixRenderer (https://github.com/Enderfga/PixRenderer) is a 5B model built on
Wan2.2-TI2V-5B. It reads a video of grey boxes, depth, coloured object masks,
lines or skeletons, and draws the finished video over it: 1280 x 704 at 24
frames per second, in blocks of 12 frames (the first one has 9), with no VAE.
The look comes from a prompt and, if you send one, a first frame or a
reference image.

Contract (task type ``text2image`` so it sits behind the
``/v1/images/generations`` route; the manager forwards the caller's JSON in
``input.passthrough_body``):

* ``structure_b64``: the structure video (MP4). It is brought to 24 fps and
  1280 x 704. Or ``example``: one of the authors' own inputs, ``coast/morning``,
  ``coast/sunset``, ``coast/painted``, ``walk/bear`` or ``walk/robot``.
* ``prompt``: one paragraph that describes the finished video.
* ``first_frame_b64`` or ``reference_image_b64`` (optional, not both).
* ``strength``: 1 (default) follows every edge, 0.25 is the loosest, 0 ignores
  the structure. ``seed`` (default 0). ``fast``: three steps instead of four
  after the first block, and a shorter memory.
* ``max_frames``: render only the start. ``crf``: H.264 quality (default 18).

A clip takes longer than one request may last, so the backend works with a
``clip_id``: the call waits up to ``wait_s`` seconds (default 240) and answers
``{"status": "running", "clip_id"}`` if the clip is not ready. Ask again with
``{"clip_id": "..."}``. When it is done you get ``status: "done"``, the
timings, the last frame as a JPEG in ``data[0].b64_json`` and the MP4 in parts
of 2 MB (``mp4_b64`` is part 0; ask for part n with ``{"clip_id", "part": n}``).

Environment (set through the workload's ``config.env``):

* ``PIXR_LOW_VRAM``: ``1`` runs the text encoder on the card one layer at a
  time. By default the whole encoder (11 GB) visits the card next to the model.
* ``PIXR_INT8``: ``1`` keeps the transformer's linear layers in 8 bits (our own
  weight-only conversion at load time, not something the authors ship).
* ``PIXR_VRAM_LIMIT_GIB``: hard cap on what this process may allocate. This is
  how we emulated smaller cards.

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 --backend backend:PixRendererBackend
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict
from pathlib import Path

from inferencekey.backend import BackendContext, CustomBackend, Job, Result

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: What this backend was tested with (2026-12-30).
WEIGHTS = ("Enderfga/PixRenderer", "92099874e25272a07c62406d8531c301e4859f21")
TEXT = "Wan-AI/Wan2.2-TI2V-5B"
CODE_REVISION = "f2363cd255ea9f1f3fa7cd761b9e918e38488116"
RAW = f"https://raw.githubusercontent.com/Enderfga/PixRenderer/{CODE_REVISION}/examples"
EXAMPLES = ("coast/morning", "coast/sunset", "coast/painted", "walk/bear", "walk/robot")

FPS = 24
PART_BYTES = 2 * 2**20
KEEP = 8  # finished clips kept for download
_GIB = 2**30


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class _VramSampler:
    """Polls ``nvidia-smi`` five times a second and keeps the peak of memory.used."""

    def __init__(self) -> None:
        self.peak = self.last = 0
        try:
            proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except FileNotFoundError:
            return
        threading.Thread(target=self._run, args=(proc,), daemon=True).start()

    def _run(self, proc) -> None:
        for line in proc.stdout:
            try:
                self.last = int(line.strip())
            except ValueError:
                continue
            self.peak = max(self.peak, self.last)

    def reset(self) -> None:
        self.peak = self.last


def _to_int8(blocks) -> None:
    """Replace the linear layers by weight-only int8 ones, with one scale per output channel."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Int8Linear(nn.Module):
        def __init__(self, linear: nn.Linear):
            super().__init__()
            weight = linear.weight.data.float()
            scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
            self.register_buffer("weight", (weight / scale).round().clamp(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale.to(torch.bfloat16))
            self.register_buffer("bias", None if linear.bias is None else linear.bias.data.to(torch.bfloat16))

        def forward(self, x):
            return F.linear(x, self.weight.to(x.dtype).mul_(self.scale), self.bias)

    for module in list(blocks.modules()):
        for name, child in list(module.named_children()):
            if type(child) is nn.Linear:
                setattr(module, name, Int8Linear(child))


class _Clip:
    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:16]
        self.done = threading.Event()
        self.started = time.time()
        self.error: str | None = None
        self.result: dict = {}
        self.mp4 = b""


class PixRendererBackend(CustomBackend):
    """Structure video in, finished 1280 x 704 video out."""

    name = "pixrenderer"
    version = "0.1.0"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.12,<3.13"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from pixrenderer import PixRenderer

        self.torch = torch
        self.lock = threading.Lock()
        self.clips: OrderedDict[str, _Clip] = OrderedDict()
        self.low_vram = (os.environ.get("PIXR_LOW_VRAM") or "0") == "1"
        self.int8 = (os.environ.get("PIXR_INT8") or "0") == "1"
        self.limit = float(os.environ.get("PIXR_VRAM_LIMIT_GIB") or 0)
        if not torch.cuda.is_available():
            raise RuntimeError("PixRenderer needs an NVIDIA GPU")
        if self.limit:
            total = torch.cuda.mem_get_info(0)[1]
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.limit * _GIB / total), 0)

        t0 = time.time()
        # Only the streaming variant: skip offline/, training/ and refiner/ (30 GB more).
        weights = snapshot_download(
            WEIGHTS[0], revision=WEIGHTS[1], allow_patterns=["streaming/*", "encoders/*", "config.json"]
        )
        text = snapshot_download(TEXT, allow_patterns=["models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"])
        t1 = time.time()
        if self.int8:
            # Convert in main memory, so the 16-bit model never has to fit on the card.
            r = PixRenderer.from_pretrained(weights, "streaming", text, device="cpu")
            _to_int8(r.transformer.blocks)
            for module in (r.transformer, r.structure_encoder, r.appearance_encoder):
                module.to("cuda")
            r.readout.to("cuda", memory_format=torch.channels_last)
        else:
            r = PixRenderer.from_pretrained(weights, "streaming", text, device="cuda")
        self.renderer = r
        self.vram = _VramSampler()
        self.card = torch.cuda.get_device_name(0)
        self.timings = {"download_s": round(t1 - t0, 1), "load_s": round(time.time() - t1, 1)}
        _log(
            f"pixrenderer ready: {self.timings}, torch {torch.__version__}, {self.card}, "
            f"{torch.cuda.memory_allocated() / _GIB:.2f} GiB allocated, low_vram {self.low_vram}, int8 {self.int8}, "
            f"limit {self.limit or 'none'}"
        )

    # -------------------------------------------------------------- inference

    def _encode_prompt(self, prompt: str):
        """Text embeddings. In low-VRAM mode the encoder's layers visit the card one by one."""
        r, torch = self.renderer, self.torch
        if not self.low_vram:
            return r.encode_prompt(prompt)
        if r.last_text is not None and r.last_text[0] == prompt:
            return r.last_text[1]
        from torch.func import functional_call

        def on_card(module, *args):
            state = {k: v.to("cuda") for k, v in module.state_dict().items()}
            return functional_call(module, state, args)

        enc = r.text_encoder
        with torch.inference_mode():
            batch = enc.tokenizer(
                [enc.clean(prompt)], return_tensors="pt", padding="max_length", truncation=True, max_length=enc.max_tokens
            )
            mask = batch.attention_mask.to("cuda")
            x = enc.token_embedding(batch.input_ids).to("cuda")
            for block in enc.blocks:
                x = on_card(block, x, mask)
            text = on_card(enc.norm, x)[0, : int(mask.sum())]
        torch.cuda.empty_cache()
        r.last_text = (prompt, text)
        return text

    def render(self, structure, prompt: str, *, first_frame=None, reference_image=None, strength=1.0, seed=0, fast=False):
        """Render uint8 [N, 704, 1280, 3] frames block by block. Returns (frames, timings)."""
        import numpy as np

        r, torch = self.renderer, self.torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.vram.reset()
        t0 = time.perf_counter()
        text = self._encode_prompt(prompt)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        n = len(structure)
        end = n + (1 - n) % 4  # the model renders 4n + 1 frames
        if end > n:
            structure = np.concatenate([structure, np.repeat(structure[-1:], end - n, axis=0)])
        stream = r.stream(
            prompt=text, first_frame=first_frame, reference_image=reference_image, strength=strength, seed=seed,
            num_frames=n, fast=fast,
        )
        out, blocks, start = [], [], 0
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        while start < end:
            stop = min(start + stream.next_frames, end)
            tb = time.perf_counter()
            frames = stream.render(structure[start:stop]).cpu().numpy()  # .cpu() waits for the GPU
            blocks.append(round(time.perf_counter() - tb, 3))
            out.append(frames)
            start = stop
        t3 = time.perf_counter()
        del stream
        time.sleep(0.25)  # let the sampler see the last reading
        peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        torch.cuda.empty_cache()
        later = blocks[2:-1] or blocks[1:] or blocks  # the first two blocks warm up, the last one can be short
        return np.concatenate(out)[:n], {
            "text_s": round(t1 - t0, 2), "open_stream_s": round(t2 - t1, 2), "render_s": round(t3 - t2, 2),
            "gpu_s": round(t3 - t0, 2), "first_block_s": blocks[0], "block_s": round(sum(later) / len(later), 3),
            "blocks_s": blocks, "fps": round(n / (t3 - t2), 2),
            "steady_fps": round(12 * len(later) / sum(later), 2) if len(blocks) > 2 else None,
            "torch_peak_mib": int(peak // 2**20), "torch_reserved_mib": int(reserved // 2**20),
            "card_peak_mib": self.vram.peak,
        }

    def _work(self, clip: _Clip, params: dict) -> None:
        from PIL import Image
        from pixrenderer.video import VideoWriter

        try:
            with self.lock, tempfile.TemporaryDirectory() as tmp:
                structure, options, crf = self._inputs(params, Path(tmp))
                frames, times = self.render(structure, **options)
                t = time.time()
                path = Path(tmp) / "out.mp4"
                with VideoWriter(path, FPS, crf=crf) as video:
                    video.write(frames)
                clip.mp4 = path.read_bytes()
                still = io.BytesIO()
                Image.fromarray(frames[-1]).save(still, "JPEG", quality=88)
            clip.result = {
                "status": "done", "clip_id": clip.id, "width": frames.shape[2], "height": frames.shape[1],
                "frames": len(frames), "fps_out": FPS, "seconds_of_video": round(len(frames) / FPS, 2), **times,
                "encode_mp4_s": round(time.time() - t, 2), "strength": options["strength"], "seed": options["seed"],
                "fast": options["fast"], "low_vram": self.low_vram, "int8": self.int8, "card": self.card,
                "mp4_bytes": len(clip.mp4), "mp4_sha256": hashlib.sha256(clip.mp4).hexdigest(),
                "data": [{"b64_json": base64.b64encode(still.getvalue()).decode("ascii")}],
            }
            _log(f"pixrenderer: {len(frames)} frames in {times['render_s']} s ({times['fps']} fps), "
                 f"text {times['text_s']} s, card peak {times['card_peak_mib']} MiB")
        except Exception as e:  # reported to the caller through the clip
            self.torch.cuda.empty_cache()
            clip.error = f"{type(e).__name__}: {str(e)[:500]}"
            _log(f"pixrenderer: clip {clip.id} failed: {clip.error}")
        finally:
            clip.done.set()

    # ----------------------------------------------------------------- inputs

    @staticmethod
    def _b64(raw, field: str) -> bytes:
        if not isinstance(raw, str) or not raw:
            raise InvalidInput(f"`{field}` must be a base64 string")
        try:
            return base64.b64decode(raw.split(",", 1)[-1] if raw.startswith("data:") else raw)
        except ValueError:
            raise InvalidInput(f"`{field}` is not valid base64")

    def _check(self, src: dict) -> dict:
        """Everything that can be refused before the GPU is touched."""
        p: dict = {"example": src.get("example")}
        if p["example"]:
            if p["example"] not in EXAMPLES:
                raise InvalidInput(f"`example` must be one of {', '.join(EXAMPLES)}")
        else:
            p["structure"] = self._b64(src.get("structure_b64"), "structure_b64")
            if not str(src.get("prompt") or "").strip():
                raise InvalidInput("`prompt` is required")
        p["prompt"] = str(src.get("prompt") or "").strip()
        if src.get("first_frame_b64") and src.get("reference_image_b64"):
            raise InvalidInput("send `first_frame_b64` or `reference_image_b64`, not both")
        for key in ("first_frame", "reference_image"):
            p[key] = self._b64(src[f"{key}_b64"], f"{key}_b64") if src.get(f"{key}_b64") else None
        try:
            p["strength"] = float(src["strength"]) if src.get("strength") is not None else 1.0
            p["seed"] = int(src.get("seed") or 0)
            p["max_frames"] = int(src["max_frames"]) if src.get("max_frames") else None
            p["crf"] = min(40, max(10, int(src.get("crf") or 18)))
        except (TypeError, ValueError):
            raise InvalidInput("`strength`, `seed`, `max_frames` and `crf` must be numbers")
        if p["strength"] != 0 and not 0.25 <= p["strength"] <= 1:
            raise InvalidInput("`strength` goes from 0.25 to 1, or is 0 to ignore the structure")
        if p["max_frames"] is not None and p["max_frames"] < 1:
            raise InvalidInput("`max_frames` must be at least 1")
        p["fast"] = bool(src.get("fast"))
        return p

    def _inputs(self, p: dict, tmp: Path):
        from pixrenderer.video import read_image, read_video

        def save(data: bytes, name: str) -> Path:
            (tmp / name).write_bytes(data)
            return tmp / name

        options = {k: p[k] for k in ("prompt", "strength", "seed", "fast")}
        if p["example"]:
            scene = p["example"].split("/")[0]
            fetch = lambda path: urllib.request.urlopen(f"{RAW}/{path}", timeout=60).read()  # noqa: E731
            video = save(fetch(f"{scene}/structure.mp4"), "structure.mp4")
            options["first_frame"] = read_image(save(fetch(f"{p['example']}.jpg"), "first.jpg"))
            options["prompt"] = p["prompt"] or fetch(f"{p['example']}.txt").decode("utf-8").strip()
        else:
            video = save(p["structure"], "structure.mp4")
        for key in ("first_frame", "reference_image"):
            if p[key]:
                options.pop("first_frame", None)
                options[key] = read_image(save(p[key], key))
        structure, _ = read_video(video, p["max_frames"], fps=FPS)
        return structure, options, p["crf"]

    # ---------------------------------------------------------------- process

    def _answer(self, clip: _Clip, part: int) -> dict:
        if not clip.done.is_set():
            return {"status": "running", "clip_id": clip.id, "elapsed_s": round(time.time() - clip.started, 1), "data": []}
        if clip.error:
            return {"status": "failed", "clip_id": clip.id, "error": clip.error, "data": []}
        parts = max(1, -(-len(clip.mp4) // PART_BYTES))
        if not 0 <= part < parts:
            raise InvalidInput(f"`part` must be between 0 and {parts - 1}")
        head = clip.result if part == 0 else {"status": "done", "clip_id": clip.id, "data": []}
        chunk = clip.mp4[part * PART_BYTES : (part + 1) * PART_BYTES]
        return {**head, "part": part, "parts": parts, "mp4_b64": base64.b64encode(chunk).decode("ascii")}

    def process(self, job: Job) -> Result:
        src = job.input
        passthrough = job.input.get("passthrough_body")
        if isinstance(passthrough, dict) and passthrough:
            src = passthrough
        if src.get("info"):
            return Result({"status": "info", "card": self.card, **self.timings, "data": []})
        wait = max(0.0, min(float(src["wait_s"]) if src.get("wait_s") is not None else 240.0, 270.0))
        if src.get("clip_id"):
            clip = self.clips.get(str(src["clip_id"]))
            if clip is None:
                raise InvalidInput("unknown or expired `clip_id`")
            clip.done.wait(wait)
            return Result(self._answer(clip, int(src.get("part") or 0)))
        params = self._check(src)
        clip = _Clip()
        self.clips[clip.id] = clip
        while len(self.clips) > KEEP:
            self.clips.popitem(last=False)
        # Clips run one at a time: a second one waits for the lock.
        threading.Thread(target=self._work, args=(clip, params), daemon=True).start()
        clip.done.wait(wait)
        return Result(self._answer(clip, 0))
