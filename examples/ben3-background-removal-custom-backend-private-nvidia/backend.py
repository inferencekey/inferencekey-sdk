"""A custom backend that removes backgrounds from images and video with **BEN3**.

BEN3 (Background Erase Network 3, BackgroundErase / Prama LLC, MIT license)
is a foreground segmentation model: a DINOv3 ViT-B/16 encoder and a DPT head
with a multi-hypothesis output. For every image it proposes **three
candidate alpha masks** and a small classifier picks the one it trusts
most. The open checkpoint (``ben3.pth``, 465 MB, fp32) is that generator.
The authors' commercial model adds a fusion network that combines the three
candidates; it is not part of the open release and not part of this backend.

The model always sees the image resized to 1024 x 1024; the mask is scaled
back to the original size, so the alpha keeps soft values (hair, glass,
motion blur) instead of a hard 0/1 cut.

This backend runs the authors' own ``ben3`` package at a pinned commit.

Contract (task type ``text2image`` so it can sit behind the
``/v1/images/generations`` route; the manager forwards the caller's JSON in
``input.passthrough_body``):

* image input: ``{"image": "<base64 or data URL>"}`` or ``{"images": [...]}``
  (up to 8, run as one batch). Optional:

  - ``output``: ``cutout`` (default, RGBA PNG with the alpha), ``mask``
    (the grayscale alpha as PNG) or ``composite`` (the subject on a solid
    ``background``, JPEG);
  - ``background``: ``"#RRGGBB"`` for ``composite`` (default white);
  - ``return_mask``: ``true`` adds the mask next to the cutout;
  - ``hypotheses``: ``true`` also returns the three candidate masks (PNG,
    at most 768 px on the long side), the classifier's ``scores`` and the
    index it ``chose``. Only for a single image.

* video input: ``{"video": "<base64 mp4/mov/webm>"}``. Optional
  ``video_output`` (``webm``: transparent VP9 with alpha, default; ``mp4``:
  the subject on a solid ``background``), ``batch`` (frames per forward
  pass, default 8), ``max_frames``, ``fps``. Keep the input under about
  1.5 MB: the images route accepts request bodies up to 2 MiB, and base64
  adds a third (we measured ``HTTP 413: Failed to buffer the request body:
  length limit exceeded`` for a 2.16 MB clip). The answer has to fit one
  8 MB message, which the backend checks.

* output: the OpenAI images shape ``{"created": ..., "data": [{"b64_json":
  ..., "kind": "cutout" | "mask" | "composite" | "hypothesis" | "video"}]}``
  plus ``seconds`` (model + post-processing), ``vram_peak_mib`` (the card's
  ``nvidia-smi`` peak during the call), ``torch_peak_mib``, sizes, and for
  video ``frames``, ``fps`` and ``frames_per_second`` (processing speed).

Environment (set through the workload's ``config.env``):

* ``BEN3_DEVICE``: ``cuda`` (default) or ``cpu``.
* ``BEN3_FP16``: ``1`` (default) runs the model in half precision on CUDA,
  as the authors ship it; ``0`` keeps fp32.
* ``BEN3_IMAGE_SIZE``: the square size the model sees (default 1024, the
  size it was trained for).
* ``BEN3_COMPILE``: ``1`` wraps the model in ``torch.compile`` (the authors'
  option; the first calls pay the compile).
* ``BEN3_VRAM_LIMIT_GIB``: hard cap on the GPU memory this process may
  allocate (``torch.cuda.set_per_process_memory_fraction``). This is how we
  emulated smaller cards on a bigger one.
* ``BEN3_VIDEO_BATCH``: default frames per forward pass for video (8).
* ``BEN3_WARMUP``: ``1`` (default) runs one image in ``setup()`` so
  "ready" means loaded.

The transparent WebM needs ``ffmpeg`` with libvpx-vp9. If the machine has
none, the backend uses the static ffmpeg shipped by ``imageio-ffmpeg``.
The source audio is copied only when ``ffprobe`` is also installed.

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 \\
        --backend backend:BEN3Backend

Attribution: BEN3 by BackgroundErase / Prama LLC, MIT
(https://huggingface.co/PramaLLC/BEN3, https://github.com/PramaLLC/BEN3).
The encoder architecture is DINOv3 (Meta); its weights are inside ben3.pth.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from inferencekey.backend import BackendContext, CustomBackend, Job, Result

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: What this backend was tested with (2026-12-09).
MODEL_REPO = "PramaLLC/BEN3"
MODEL_REVISION = "7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538"
MODEL_FILE = "ben3.pth"

#: Encoded output budget (all items of one answer together): the result
#: message carries the base64 about twice and has to fit in 8 MB.
_MAX_B64_BYTES = 3_300_000
_MAX_INPUT_B64 = 2_090_000  # the images route takes bodies up to 2 MiB
_MAX_BATCH = 8
_PREVIEW_SIDES = (3072, 2048, 1600, 1280, 1024)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class _VramSampler:
    """Polls ``nvidia-smi`` five times a second and keeps the peak of memory.used."""

    def __init__(self) -> None:
        self.peak = 0
        self.last = 0
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except FileNotFoundError:  # no nvidia-smi: report 0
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


def _ensure_ffmpeg() -> str:
    """Put an ffmpeg with libvpx-vp9 on PATH (system one, else imageio-ffmpeg's static build)."""
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
    except ImportError:
        return ""
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    bindir = Path(tempfile.gettempdir()) / "ben3-ffmpeg-bin"
    bindir.mkdir(exist_ok=True)
    link = bindir / "ffmpeg"
    if not link.exists():
        link.symlink_to(exe)
    os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"
    return str(link)


def _decode_b64(raw) -> bytes:
    if isinstance(raw, dict):
        raw = raw.get("b64_json") or raw.get("image_url") or raw.get("url")
    if not isinstance(raw, str) or not raw:
        raise InvalidInput("expected a base64 string or a data URL")
    if len(raw) > _MAX_INPUT_B64:
        raise InvalidInput("input too large: keep it under about 1.5 MB before base64")
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    try:
        return base64.b64decode(raw, validate=False)
    except Exception:
        raise InvalidInput("input is not valid base64")


def _parse_color(value) -> tuple:
    if value is None:
        return (255, 255, 255)
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return tuple(max(0, min(255, int(v))) for v in value)
    s = str(value).lstrip("#")
    if len(s) != 6:
        raise InvalidInput("`background` must be \"#RRGGBB\" or [r, g, b]")
    try:
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise InvalidInput("`background` must be \"#RRGGBB\" or [r, g, b]")


class BEN3Backend(CustomBackend):
    """BEN3 background removal: RGBA cutouts, masks, composites and transparent video."""

    name = "ben3"
    version = "0.1.1"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.10,<3.13"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        import torch
        from huggingface_hub import hf_hub_download

        t0 = time.time()
        self.lock = threading.Lock()
        self.torch = torch
        device = (os.environ.get("BEN3_DEVICE") or "cuda").lower()
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("BEN3_DEVICE=cuda but CUDA is not available (set BEN3_DEVICE=cpu to run on the CPU)")
        self.cuda = device == "cuda"
        if self.cuda:
            limit = float(os.environ.get("BEN3_VRAM_LIMIT_GIB") or 0)
            total = torch.cuda.mem_get_info(0)[1]
            if limit > 0:
                torch.cuda.set_per_process_memory_fraction(min(1.0, limit * 2**30 / total), 0)
                _log(f"ben3: GPU memory capped at {limit} GiB of {total / 2**30:.1f} GiB")
        fp16 = (os.environ.get("BEN3_FP16") or "1") != "0"
        self.image_size = int(os.environ.get("BEN3_IMAGE_SIZE") or 1024)
        self.video_batch = int(os.environ.get("BEN3_VIDEO_BATCH") or 8)

        weights = os.environ.get("BEN3_WEIGHTS") or hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
        t_download = time.time()

        from ben3 import BEN3

        self.model = BEN3(weights, image_size=self.image_size, device=device, use_fp16=fp16)
        if (os.environ.get("BEN3_COMPILE") or "0") == "1":
            self.model.compile()
        self.precision = "fp16" if self.model.use_fp16 else "fp32"
        self.ffmpeg = _ensure_ffmpeg()
        self.ffprobe = shutil.which("ffprobe") or ""
        self.vram = _VramSampler() if self.cuda else None
        t_load = time.time()
        gpu = torch.cuda.get_device_name(0) if self.cuda else "cpu"
        _log(
            f"ben3: weights {t_download - t0:.1f}s, load {t_load - t_download:.1f}s, {self.precision}, "
            f"image_size {self.image_size}, torch {torch.__version__}, device {gpu}, "
            f"ffmpeg {'yes' if self.ffmpeg else 'no'}, ffprobe {'yes' if self.ffprobe else 'no'}"
        )
        if (os.environ.get("BEN3_WARMUP") or "1") != "0":
            from PIL import Image

            warm = Image.new("RGB", (640, 480), (120, 140, 160))
            out = self._run(lambda: self.model.inference(warm))
            _log(
                f"ben3: warm-up 640x480 in {out['seconds']} s, card peak {out['vram_peak_mib']} MiB, "
                f"torch peak {out['torch_peak_mib']} MiB"
            )
        _log(f"ben3 ready: setup {time.time() - t0:.1f}s")

    # -------------------------------------------------------------- helpers

    def _run(self, fn) -> dict:
        """Run fn under the lock and measure time and memory."""
        torch = self.torch
        with self.lock:  # one call at a time on the card
            if self.cuda:
                self.vram.reset()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.time()
            value = fn()
            if self.cuda:
                torch.cuda.synchronize()
            seconds = time.time() - t0
            peak = torch_peak = 0
            if self.cuda:
                time.sleep(0.25)  # let the sampler see the last reading
                peak = self.vram.peak
                torch_peak = torch.cuda.max_memory_allocated() // 2**20
        return {"value": value, "seconds": round(seconds, 3), "vram_peak_mib": peak, "torch_peak_mib": torch_peak}

    def _hypotheses(self, image):
        """The three candidate masks, the classifier scores and the chosen index (one image)."""
        import torch

        tensor, _, (w, h) = self.model._pil_to_tensor(image)
        batch = tensor.unsqueeze(0).to(self.model.device, dtype=torch.float32)
        batch = (batch - self.model._imagenet_mean) / self.model._imagenet_std
        with torch.inference_mode(), self.model._autocast_context():
            masks, scores = self.model.model(batch)
            masks = torch.sigmoid(masks)
        scores = scores[0].float().softmax(dim=0).tolist()
        chosen = int(max(range(len(scores)), key=lambda i: scores[i]))
        side = 768 / max(w, h) if max(w, h) > 768 else 1.0
        size = (max(1, round(h * side)), max(1, round(w * side)))
        arrays = self.model._postprocess_batch_same_size(masks[0].unsqueeze(1), output_hw=size)
        return arrays, [round(s, 4) for s in scores], chosen

    @staticmethod
    def _encode(image, fmt: str, budget: int):
        """Encode one image under the budget: asked format, else WebP, else a smaller preview."""
        from PIL import Image

        candidates = [image]
        for side in _PREVIEW_SIDES:
            if max(image.size) > side:
                scale = side / max(image.size)
                candidates.append(image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS))
        for candidate in candidates:
            attempts = [(fmt, None)]
            if fmt == "png":
                attempts += [("webp", 92), ("webp", 80)]
            elif fmt == "jpeg":
                attempts = [("jpeg", 92), ("jpeg", 85), ("jpeg", 75)]
            for f, q in attempts:
                buf = io.BytesIO()
                if f == "png":
                    candidate.save(buf, format="PNG", compress_level=3)
                elif f == "webp":
                    candidate.save(buf, format="WEBP", quality=q, method=4)
                else:
                    candidate.convert("RGB").save(buf, format="JPEG", quality=q)
                data = base64.b64encode(buf.getvalue())
                if len(data) <= budget:
                    return data.decode("ascii"), f, q, candidate.size
        raise RuntimeError("the output does not fit the result message even as a small preview")

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        src = job.input
        passthrough = job.input.get("passthrough_body")
        if isinstance(passthrough, dict) and passthrough:
            src = passthrough
        if src.get("video"):
            return self._process_video(src)
        return self._process_images(src)

    def _process_images(self, src: dict) -> Result:
        from PIL import Image

        raw = src.get("images") if src.get("images") is not None else src.get("image")
        raws = raw if isinstance(raw, list) else [raw]
        if not raws or raws == [None]:
            raise InvalidInput("`image` (base64 string or data URL) or `images` is required")
        if len(raws) > _MAX_BATCH:
            raise InvalidInput(f"at most {_MAX_BATCH} images per call")
        images = []
        for r in raws:
            try:
                im = Image.open(io.BytesIO(_decode_b64(r)))
                im.load()
            except InvalidInput:
                raise
            except Exception:
                raise InvalidInput("an `image` is not a readable image")
            images.append(im)
        output = str(src.get("output") or "cutout").lower()
        if output not in ("cutout", "mask", "composite"):
            raise InvalidInput("`output` must be cutout, mask or composite")
        background = _parse_color(src.get("background"))
        want_mask = bool(src.get("return_mask"))
        want_hyp = bool(src.get("hypotheses"))
        if want_hyp and len(images) != 1:
            raise InvalidInput("`hypotheses` works with one image per call")

        out = self._run(lambda: self.model.inference(images if len(images) > 1 else images[0]))
        fgs, masks = out["value"]
        if len(images) == 1:
            fgs, masks = [fgs], [masks]
        hyp = None
        if want_hyp:
            h = self._run(lambda: self._hypotheses(images[0]))
            hyp = h["value"]

        t_enc = time.time()
        items, budget = [], _MAX_B64_BYTES
        hyp_budget = 150_000  # each candidate mask (at most 768 px, grayscale)
        if hyp:
            budget -= 3 * hyp_budget
        # A grayscale mask PNG is small; the RGBA cutout takes the rest.
        mask_budget = min(400_000, budget // (4 * len(images))) if want_mask and output != "mask" else 0
        per_image = budget // len(images) - mask_budget
        for fg, mask in zip(fgs, masks):
            if output == "cutout":
                main, fmt = fg, "png"
            elif output == "mask":
                main, fmt = mask, "png"
            else:
                bg = Image.new("RGBA", fg.size, background + (255,))
                main, fmt = Image.alpha_composite(bg, fg).convert("RGB"), "jpeg"
            payload, used, q, size = self._encode(main, fmt, per_image)
            items.append({"b64_json": payload, "kind": output, "output_format": used, "output_quality": q,
                          "width": size[0], "height": size[1]})
            if want_mask and output != "mask":
                payload, used, q, size = self._encode(mask, "png", mask_budget)
                items.append({"b64_json": payload, "kind": "mask", "output_format": used, "width": size[0],
                              "height": size[1]})
        scores = chosen = None
        if hyp:
            arrays, scores, chosen = hyp
            for i, a in enumerate(arrays):
                payload, used, q, size = self._encode(Image.fromarray(a, mode="L"), "png", hyp_budget)
                items.append({"b64_json": payload, "kind": "hypothesis", "index": i, "score": scores[i],
                              "output_format": used, "width": size[0], "height": size[1]})
        w0, h0 = images[0].size
        _log(
            f"ben3: {len(images)} image(s) {w0}x{h0} {output}: {out['seconds']} s, card peak "
            f"{out['vram_peak_mib']} MiB, torch peak {out['torch_peak_mib']} MiB; encode {time.time() - t_enc:.2f} s"
            + (f"; hypotheses {scores} chose {chosen}" if hyp else "")
        )
        return Result(
            {
                "created": int(time.time()),
                "data": items,
                "images": len(images),
                "input_width": w0,
                "input_height": h0,
                "seconds": out["seconds"],
                "encode_seconds": round(time.time() - t_enc, 3),
                "vram_peak_mib": out["vram_peak_mib"],
                "torch_peak_mib": out["torch_peak_mib"],
                "scores": scores,
                "chosen": chosen,
                "precision": self.precision,
                "image_size": self.image_size,
                "model": MODEL_REPO,
            }
        )

    def _process_video(self, src: dict) -> Result:
        import cv2

        kind = str(src.get("video_output") or "webm").lower()
        if kind not in ("webm", "mp4"):
            raise InvalidInput("`video_output` must be webm or mp4")
        if kind == "webm" and not self.ffmpeg:
            raise InvalidInput("transparent WebM needs ffmpeg on the worker; ask for video_output mp4")
        batch = int(src.get("batch") or self.video_batch)
        if not 1 <= batch <= 64:
            raise InvalidInput("`batch` must be 1 to 64")
        max_frames = src.get("max_frames")
        fps = src.get("fps")
        background = _parse_color(src.get("background") or [0, 255, 0])
        data = _decode_b64(src.get("video"))
        with tempfile.TemporaryDirectory(prefix="ben3-video-") as tmp:
            inp = Path(tmp) / "input.mp4"
            inp.write_bytes(data)
            cap = cv2.VideoCapture(str(inp))
            if not cap.isOpened():
                raise InvalidInput("`video` is not a readable video")
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            cap.release()
            outp = Path(tmp) / f"foreground.{kind}"
            out = self._run(lambda: self.model.segment_video(
                str(inp), output_path=str(outp), fps=fps, batch=batch, print_frames_processed=False,
                webm=kind == "webm", rgb_value=background, max_frames=max_frames,
                add_audio=bool(self.ffprobe),
            ))
            result = Path(out["value"])
            blob = result.read_bytes()
        payload = base64.b64encode(blob)
        if len(payload) > _MAX_B64_BYTES:
            raise InvalidInput(
                f"the {kind} output is {len(blob)} bytes, too big for one answer: send a shorter clip or use max_frames"
            )
        n = min(frames, int(max_frames)) if max_frames else frames
        _log(
            f"ben3: video {w}x{h} {n} frames @ {src_fps:.2f} fps -> {kind} {len(blob)} bytes in {out['seconds']} s "
            f"({n / max(out['seconds'], 1e-6):.1f} frames/s), batch {batch}, card peak {out['vram_peak_mib']} MiB, "
            f"torch peak {out['torch_peak_mib']} MiB"
        )
        return Result(
            {
                "created": int(time.time()),
                "data": [{"b64_json": payload.decode("ascii"), "kind": "video", "output_format": kind}],
                "input_width": w,
                "input_height": h,
                "frames": n,
                "fps": src_fps,
                "batch": batch,
                "bytes": len(blob),
                "seconds": out["seconds"],
                "frames_per_second": round(n / max(out["seconds"], 1e-6), 2),
                "vram_peak_mib": out["vram_peak_mib"],
                "torch_peak_mib": out["torch_peak_mib"],
                "audio": bool(self.ffprobe),
                "precision": self.precision,
                "model": MODEL_REPO,
            }
        )
