"""A custom backend that upscales images with **Kandinsky ImageSR 2.0**.

Kandinsky ImageSR 2.0 (Kandinsky Lab, MIT license) is a one-step diffusion
super-resolution model: a 50-block Kandinsky 5 transformer (BF16, 7.39 GiB on
disk) and the FLUX.1-schnell VAE. One model serves three jobs:

* ``x1``: enhance an image at its own size (JPEG repair, soft focus),
* ``x2`` and ``x4``: upscale.

It works on 1024-pixel output tiles that overlap by 25 % and are blended
back together, so the output size is limited by time and host memory, not by
the card: the authors go from 2048 x 2048 to 8192 x 8192 on one GPU.
``creativity`` (0 to 8, default 4) picks how far the model may redraw: low
keeps fine text and detail, high invents more texture.

This backend runs the authors' own Diffusers pipeline
(``kandinsky_image_sr.KandinskyImageSRPipeline``) at a pinned revision.

Contract (task type ``text2image`` so it can sit behind the
``/v1/images/generations`` route; the manager forwards the caller's JSON in
``input.passthrough_body``):

* input: ``{"image": "<base64 or data URL>", "upscale_factor": 4,
  "creativity": 4}``. Optional: ``one_step_t`` (a raw timestep from the
  model's baked list, instead of ``creativity``), ``overlap`` (0 to 0.9,
  default 0.25), ``output_format`` (``jpeg`` default, ``png``, ``webp``),
  ``crop`` (``[x, y, w, h]`` in output pixels: also return that region at
  100 %), ``save_full`` (``true``: also write the full PNG on the worker's
  disk, under ``KSR_OUTPUT_DIR``).
* output: the OpenAI images shape ``{"created": ..., "data": [{"b64_json":
  ...}]}`` (a second item when ``crop`` is set) plus ``width``/``height`` (the
  full output), ``returned_width``/``returned_height`` (what came back),
  ``seconds`` (the pipeline call), ``tiles``, ``vram_peak_mib`` (the card's
  ``nvidia-smi`` peak during the call), ``torch_peak_mib``, ``creativity``,
  ``one_step_t``, ``output_format``, ``output_quality``.

Size limits you will hit: a request and its result each travel in one 8 MB
message, and the result message carries the image about twice. So the
encoded output has to stay under about 2.5 MB: the backend falls back to
JPEG with falling quality, and when even that does not fit (8K outputs) it
returns a smaller preview and says so (``returned_width`` < ``width``). Ask
for a ``crop`` to see full-resolution detail, or ``save_full`` to keep the
whole PNG on the worker. Send inputs as JPEG: about 2 MB at most.

Environment (set through the workload's ``config.env``):

* ``KSR_MODEL``: Hugging Face repo or local path (default the BF16 bundle).
* ``KSR_TRANSFORMER``: ``bf16`` (default) or ``gguf-q8`` (the authors' GGUF
  Q8_0 transformer, 4.24 GB more to download, about 3 GiB less VRAM).
* ``KSR_OFFLOAD``: ``none`` (default), ``model`` (diffusers model CPU
  offload: the transformer leaves the card while the VAE runs).
* ``KSR_VRAM_LIMIT_GIB``: hard cap on the GPU memory this process may
  allocate (``torch.cuda.set_per_process_memory_fraction``). This is how we
  emulated smaller cards on a bigger one.
* ``KSR_COMPILE_VAE_DECODER``: ``1`` compiles the VAE decoder (the authors'
  recommended speed-up; the first request pays the compile).
* ``KSR_WARMUP``: ``1`` (default) upscales one small image in ``setup()`` so
  "ready" means loaded.
* ``KSR_OUTPUT_DIR``: where ``save_full`` writes (default
  ``~/.cache/inferencekey/kandinsky-imagesr/output``).
* ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``: less fragmentation;
  we needed it for the GGUF transformer under an 8 GB budget.

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 \\
        --backend backend:KandinskyImageSRBackend

Attribution: Kandinsky ImageSR 2.0 by Kandinsky Lab, MIT
(https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0,
https://github.com/kandinskylab/kandinsky-image-sr). The bundled VAE comes
from black-forest-labs/FLUX.1-schnell, Apache-2.0.
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from inferencekey.backend import BackendContext, CustomBackend, Job, Result

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: What this backend was tested with (2026-12-03).
MODEL_REPO = "kandinskylab/Kandinsky-ImageSR-2.0"
MODEL_REVISION = "124c46dec91d01085e2f13cb791bb8ca04ff5722"
GGUF_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF"
GGUF_REVISION = "a7404c7cee2ea0d3dc216dd181102543dc906f5c"
GGUF_FILE = "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"

#: Encoded output budget (all images of one answer together): the result
#: message carries the base64 about twice and has to fit in 8 MB. We measured
#: 8,400,752 bytes for 3.4 MB of main image plus a 1.1 MB crop: refused.
_MAX_B64_BYTES = 3_300_000
_JPEG_QUALITIES = (95, 90, 85, 80, 75, 70)
_PREVIEW_SIDES = (4096, 3072, 2560, 2048, 1600)
_MAX_INPUT_PIXELS = 2048 * 2048
_MAX_OUTPUT_PIXELS = 8192 * 8192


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


class KandinskyImageSRBackend(CustomBackend):
    """Kandinsky ImageSR 2.0: x1 enhance, x2 and x4 upscale, tiled."""

    name = "kandinsky-imagesr"
    version = "0.1.2"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.10,<3.13"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download

        t0 = time.time()
        self.lock = threading.Lock()
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("Kandinsky ImageSR needs an NVIDIA GPU (CUDA is not available)")
        limit = float(os.environ.get("KSR_VRAM_LIMIT_GIB") or 0)
        total = torch.cuda.mem_get_info(0)[1]
        if limit > 0:
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit * 2**30 / total), 0)
            _log(f"kandinsky-imagesr: GPU memory capped at {limit} GiB of {total / 2**30:.1f} GiB")
        self.transformer_kind = (os.environ.get("KSR_TRANSFORMER") or "bf16").lower()
        self.offload = (os.environ.get("KSR_OFFLOAD") or "none").lower()
        self.out_dir = Path(
            os.environ.get("KSR_OUTPUT_DIR") or Path.home() / ".cache" / "inferencekey" / "kandinsky-imagesr" / "output"
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)

        model = os.environ.get("KSR_MODEL") or MODEL_REPO
        if not Path(model).is_dir():
            model = snapshot_download(
                model,
                revision=MODEL_REVISION if model == MODEL_REPO else None,
                allow_patterns=["*.json", "transformer/*", "vae/*"],
                max_workers=16,
            )
        weights = None
        if self.transformer_kind == "gguf-q8":
            weights = hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION)
        elif self.transformer_kind != "bf16":
            raise RuntimeError(f"KSR_TRANSFORMER must be bf16 or gguf-q8, got {self.transformer_kind!r}")
        t_download = time.time()

        from kandinsky_image_sr import KandinskyImageSRPipeline

        if weights is None:
            pipe = KandinskyImageSRPipeline.from_pretrained(model, dtype=torch.bfloat16)
            if self.offload == "model":
                pipe.enable_model_cpu_offload()
            elif self.offload == "none":
                pipe = pipe.to("cuda")
            else:
                raise RuntimeError(f"KSR_OFFLOAD must be none or model, got {self.offload!r}")
        else:
            from kandinsky_image_sr.quantization import load_quantized_pipeline

            if self.offload != "none":
                raise RuntimeError("KSR_OFFLOAD is only supported with the bf16 transformer")
            pipe = load_quantized_pipeline(model, weights, "cuda")
        if (os.environ.get("KSR_COMPILE_VAE_DECODER") or "0") == "1":
            pipe.compile_vae_decoder()
        self.pipe = pipe
        self.vram = _VramSampler()
        t_load = time.time()
        _log(
            f"kandinsky-imagesr: weights {t_download - t0:.1f}s, load {t_load - t_download:.1f}s, "
            f"transformer {self.transformer_kind}, offload {self.offload}, "
            f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}"
        )
        if (os.environ.get("KSR_WARMUP") or "1") != "0":
            from PIL import Image

            warm = Image.new("RGB", (256, 256), (128, 128, 128))
            out = self._upscale(warm, 4, 4, None, None)
            _log(
                f"kandinsky-imagesr: warm-up 256 -> 1024 in {out['seconds']} s, "
                f"card peak {out['vram_peak_mib']} MiB, torch peak {out['torch_peak_mib']} MiB"
            )
        _log(f"kandinsky-imagesr ready: setup {time.time() - t0:.1f}s")

    # -------------------------------------------------------------- inference

    def _upscale(self, image, factor: int, creativity, one_step_t, overlap) -> dict:
        torch = self.torch
        with self.lock:  # one image at a time: the pipeline is not re-entrant
            self.vram.reset()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                result = self.pipe(
                    image,
                    upscale_factor=factor,
                    creativity=creativity,
                    one_step_t=one_step_t,
                    overlap=overlap,
                )
            torch.cuda.synchronize()
            seconds = time.time() - t0
            time.sleep(0.25)  # let the sampler see the last reading
            peak = self.vram.peak
            torch_peak = torch.cuda.max_memory_allocated() // 2**20
        return {
            "image": result.images[0],
            "seconds": round(seconds, 2),
            "vram_peak_mib": peak,
            "torch_peak_mib": int(torch_peak),
        }

    @staticmethod
    def _tiles(width: int, height: int, factor: int, overlap: float) -> int:
        lq = 1024 // factor
        stride = max(1, int(lq * (1.0 - overlap)))

        def count(n: int) -> int:  # same as kandinsky_image_sr.tiling.tile_positions
            if n <= lq:
                return 1
            positions = list(range(0, n - lq, stride))
            return len(positions) + (1 if positions[-1] + lq < n else 0)

        return count(height) * count(width)

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        from PIL import Image

        src = job.input
        passthrough = job.input.get("passthrough_body")
        if isinstance(passthrough, dict) and passthrough:
            src = passthrough

        raw = src.get("image")
        if isinstance(raw, list):
            if len(raw) != 1:
                raise InvalidInput("send exactly one `image`")
            raw = raw[0]
        if isinstance(raw, dict):
            raw = raw.get("b64_json") or raw.get("image_url") or raw.get("url")
        if not isinstance(raw, str) or not raw:
            raise InvalidInput("`image` (base64 string or data URL) is required")
        if raw.startswith("data:"):
            raw = raw.split(",", 1)[-1]
        try:
            image = Image.open(io.BytesIO(base64.b64decode(raw, validate=False)))
            image.load()
        except Exception:
            raise InvalidInput("`image` is not a readable image")
        image = image.convert("RGB")

        factor = int(src.get("upscale_factor") or src.get("scale") or 4)
        if factor not in (1, 2, 4):
            raise InvalidInput("`upscale_factor` must be 1, 2 or 4")
        creativity = src.get("creativity")
        one_step_t = src.get("one_step_t")
        if creativity is not None and one_step_t is not None:
            raise InvalidInput("send `creativity` or `one_step_t`, not both")
        if creativity is None and one_step_t is None:
            creativity = 4
        if creativity is not None:
            try:
                creativity = int(creativity)
            except (TypeError, ValueError):
                raise InvalidInput("`creativity` must be an integer from 0 to 8")
            if not 0 <= creativity <= 8:
                raise InvalidInput("`creativity` must be an integer from 0 to 8")
        if one_step_t is not None:
            one_step_t = float(one_step_t)
        overlap = src.get("overlap")
        overlap = 0.25 if overlap is None else float(overlap)
        if not 0.0 <= overlap < 0.9:
            raise InvalidInput("`overlap` must be between 0 and 0.9")
        if image.width * image.height > _MAX_INPUT_PIXELS:
            raise InvalidInput("the input is limited to 2048 x 2048 pixels (4.2 MP)")
        if image.width * image.height * factor * factor > _MAX_OUTPUT_PIXELS:
            raise InvalidInput("the output is limited to 8192 x 8192 pixels")
        fmt = str(src.get("output_format") or "jpeg").lower()
        if fmt not in ("png", "jpeg", "jpg", "webp"):
            raise InvalidInput(f"`output_format` must be png, jpeg or webp, got {fmt!r}")
        crop = src.get("crop")

        try:
            out = self._upscale(image, factor, creativity, one_step_t, overlap)
        except ValueError as e:  # the pipeline's own checks (timestep not baked, ...)
            raise InvalidInput(str(e))
        result = out["image"]
        t_enc = time.time()
        # Both images share one result message: encode the crop first and give
        # the main image what is left of the budget.
        extra = []
        budget = _MAX_B64_BYTES
        if crop is not None:
            try:
                x, y, w, h = (int(v) for v in crop)
            except (TypeError, ValueError):
                raise InvalidInput("`crop` must be [x, y, w, h] in output pixels")
            box = (max(0, x), max(0, y), min(result.width, x + w), min(result.height, y + h))
            crop_payload, crop_fmt, crop_q, _ = self._encode(result.crop(box), "png", budget=_MAX_B64_BYTES // 3)
            extra.append({"b64_json": crop_payload, "crop": list(box), "output_format": crop_fmt,
                          "output_quality": crop_q})
            budget -= len(crop_payload)
        payload, used_fmt, quality, returned = self._encode(result, fmt, budget=budget)
        data = [{"b64_json": payload}, *extra]
        saved = None
        if src.get("save_full"):
            saved = str(self.out_dir / f"ksr-{uuid.uuid4().hex[:12]}.png")
            result.save(saved, format="PNG", compress_level=1)
        _log(
            f"kandinsky-imagesr: x{factor} {image.width}x{image.height} -> {result.width}x{result.height} "
            f"creativity {creativity} t {one_step_t}: {out['seconds']} s, card peak {out['vram_peak_mib']} MiB, "
            f"torch peak {out['torch_peak_mib']} MiB; encode+save {time.time() - t_enc:.1f} s, "
            f"returned {returned[0]}x{returned[1]} {used_fmt} q{quality}"
        )
        return Result(
            {
                "created": int(time.time()),
                "data": data,
                "width": result.width,
                "height": result.height,
                "input_width": image.width,
                "input_height": image.height,
                "returned_width": returned[0],
                "returned_height": returned[1],
                "upscale_factor": factor,
                "creativity": creativity,
                "one_step_t": one_step_t,
                "overlap": overlap,
                "tiles": self._tiles(image.width, image.height, factor, overlap),
                "seconds": out["seconds"],
                "encode_seconds": round(time.time() - t_enc, 2),
                "vram_peak_mib": out["vram_peak_mib"],
                "torch_peak_mib": out["torch_peak_mib"],
                "output_format": used_fmt,
                "output_quality": quality,
                "saved_path": saved,
                "transformer": self.transformer_kind,
                "offload": self.offload,
                "model": MODEL_REPO,
            }
        )

    @staticmethod
    def _encode(image, fmt: str, budget: int = _MAX_B64_BYTES):
        """Encode under the message budget: the asked format if it fits, else JPEG, else a preview."""
        from PIL import Image

        image = image.convert("RGB")
        if fmt in ("png", "webp"):
            buf = io.BytesIO()
            if fmt == "png":
                image.save(buf, format="PNG", compress_level=3)
            else:
                image.save(buf, format="WEBP", quality=92, method=2)
            data = base64.b64encode(buf.getvalue())
            if len(data) <= budget:
                return data.decode("ascii"), fmt, None, image.size
        candidates = [image]
        for side in _PREVIEW_SIDES:
            if max(image.size) > side:
                scale = side / max(image.size)
                candidates.append(
                    image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
                )
        for candidate in candidates:
            for quality in _JPEG_QUALITIES:
                buf = io.BytesIO()
                candidate.save(buf, format="JPEG", quality=quality, subsampling=0 if quality >= 90 else 2)
                data = base64.b64encode(buf.getvalue())
                if len(data) <= budget:
                    return data.decode("ascii"), "jpeg", quality, candidate.size
        raise RuntimeError("the image does not fit the result message even as a small JPEG preview")
