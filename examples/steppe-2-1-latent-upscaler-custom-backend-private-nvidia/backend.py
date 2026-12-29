"""A custom backend that enlarges images with **Steppe 2.1** (TensorForger, MIT).

Steppe works on latents, not on pixels: the AyVAE codec turns an image into a
48-channel latent, a small network doubles it in ONE step per pass, and the
codec decodes the result once at the end. Two passes give 4x, three give 8x.
It keeps transparency (RGBA in, RGBA out).

The same endpoint takes two kinds of input:

* ``image``: a PNG, WebP or JPEG file (base64 or data URL), or
* ``latents`` + ``source``: the final latent of a generator (FLUX.2, FLUX.1,
  Qwen-Image, SDXL, SD 3.5, SD 1.5...), as base64 of a safetensors file with
  one tensor called ``latents``. A Steppe translator (100M, one step) turns it
  into an AyVAE latent, so the generator's own VAE never runs.

Contract (task type ``text2image`` so it sits behind the
``/v1/images/generations`` route; the manager forwards the caller's JSON in
``input.passthrough_body``). Optional fields:

* ``upscale_factor``: 1, 2 (default), 4 or 8. 1 only runs the codec.
* ``upscaler``: ``500M`` (default), ``100M`` or ``20M``.
* ``decoder``: ``high`` (default), ``medium`` or ``low``.
* ``hff`` (0 to 1, target sharpness; default -1 = automatic), ``guidance``
  (default 1), ``seed`` (default 132).
* ``output_format``: ``png`` (default), ``webp`` or ``jpeg``.
* ``crop``: ``[x, y, w, h]`` in output pixels, also returned at 100 %.
* ``save_full``: ``true`` also writes the whole PNG on the worker's disk.

The answer is the OpenAI images shape plus ``seconds`` (codec and network
together) split in ``encode_seconds``, ``translate_seconds``,
``upscale_seconds`` and ``decode_seconds``, the sizes, and the memory peaks.

One answer travels in one 8 MB message that carries the image about twice, so
the encoded output must stay under about 3.3 MB of base64. A bigger PNG comes
back as WebP (which keeps transparency), and if even that is too big, as a
smaller preview (``returned_width`` < ``width``). Use ``crop`` or
``save_full`` to get every pixel.

Environment (set through the workload's ``config.env``):

* ``STEPPE_UPSCALERS``: comma list to load at start (default ``500M``). The
  others are fetched on first use.
* ``STEPPE_OFFLOAD``: ``1`` keeps only the network that is working on the
  card (codec or upscaler), for small cards.
* ``STEPPE_VRAM_LIMIT_GIB``: hard cap on what this process may allocate. This
  is how we emulated smaller cards. The codec picks its tile size to fit.
* ``STEPPE_OUTPUT_DIR``: where ``save_full`` writes.

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 --backend backend:SteppeBackend

Attribution: Steppe and AyVAE-2D by TensorForger, MIT
(https://github.com/TensorForger/ComfyUI-Steppe). Translator weights follow
the license of their source VAE: read the model card before you use one.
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

#: What this backend was tested with (2026-12-28 and 2026-12-29).
UPSCALER_REPO = "TensorForger/Steppe-AyVAE-2D"
UPSCALER_REVISION = "e6ff1f3b1e3082cc58ebe798a9974a465b137fc0"
VAE_REPO = "TensorForger/AyVAE-2D"
UPSCALERS = {size: f"steppe_ayvae_recursive_{size}_1step.safetensors" for size in ("500M", "100M", "20M")}

#: Generators whose latents carry transparency; the other sources are RGB.
_RGBA_SOURCES = ("ming_image", "qwen_image_2_1")
_PASSES = {1: 0, 2: 1, 4: 2, 8: 3}
_MAX_B64_BYTES = 3_300_000
_MAX_OUTPUT_PIXELS = 8192 * 8192
_PREVIEW_SIDES = (4096, 3072, 2560, 2048, 1600)
_GIB = 2**30


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class _VramSampler:
    """Polls ``nvidia-smi`` five times a second and keeps the peak of memory.used."""

    def __init__(self) -> None:
        self.peak = self.last = 0
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except FileNotFoundError:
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


class SteppeBackend(CustomBackend):
    """Steppe 2.1: 2x per pass in latent space, RGB and RGBA."""

    name = "steppe"
    version = "0.1.0"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.10,<3.13"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from steppe import load_ayvae

        t0 = time.time()
        self.torch = torch
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.offload = (os.environ.get("STEPPE_OFFLOAD") or "0") == "1" and self.device == "cuda"
        self.limit = float(os.environ.get("STEPPE_VRAM_LIMIT_GIB") or 0) if self.device == "cuda" else 0
        if self.limit:
            total = torch.cuda.mem_get_info(0)[1]
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.limit * _GIB / total), 0)
        self.out_dir = Path(os.environ.get("STEPPE_OUTPUT_DIR") or Path.home() / ".cache/inferencekey/steppe/output")
        self.out_dir.mkdir(parents=True, exist_ok=True)

        resting = "cpu" if self.offload else self.device
        self.vae = load_ayvae(hf_hub_download(VAE_REPO, "ayvae_2d.safetensors"), device=resting)
        if self.limit:
            # The codec sizes its tiles from the free memory of the CARD, which
            # does not know about our cap: tell it what is really left.
            self.vae.budget = lambda device: max(
                256 * 2**20, self.limit * _GIB - torch.cuda.memory_allocated() - 512 * 2**20
            )
        self.upscalers: dict = {}
        self.translators: dict = {}
        for size in (os.environ.get("STEPPE_UPSCALERS") or "500M").split(","):
            self._upscaler(size.strip())
        self.vram = _VramSampler()
        t_load = time.time()
        warm = torch.full((1, 3, 256, 256), 0.5)
        self._run(warm, None, None, 1, "500M" if "500M" in self.upscalers else next(iter(self.upscalers)), "high", -1.0, 1.0, 0)
        name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        _log(
            f"steppe ready: download+load {t_load - t0:.1f}s, warm-up {time.time() - t_load:.1f}s, torch "
            f"{torch.__version__}, {name}, limit {self.limit or 'none'}, offload {self.offload}"
        )

    def _upscaler(self, size: str):
        if size not in UPSCALERS:
            raise InvalidInput(f"`upscaler` must be one of {', '.join(UPSCALERS)}")
        if size not in self.upscalers:
            from huggingface_hub import hf_hub_download
            from steppe import load_upscaler_file

            path = hf_hub_download(UPSCALER_REPO, UPSCALERS[size], revision=UPSCALER_REVISION)
            model = load_upscaler_file(path)
            model.model.to("cpu" if self.offload else self.device)
            self.upscalers[size] = model
        return self.upscalers[size]

    def _translator(self, source: str):
        if source not in self.translators:
            from steppe import CATALOG, load_translator

            files = {
                e.source_latent_space: e.file_name
                for e in CATALOG
                if e.source_latent_space and e.latent_space == "ayvae_v1" and e.kind == "single_step"
            }
            if source not in files:
                raise InvalidInput(f"`source` must be one of {', '.join(sorted(files))}")
            model = load_translator(files[source])
            model.model.to("cpu" if self.offload else self.device)
            self.translators[source] = model
        return self.translators[source]

    # -------------------------------------------------------------- inference

    def _on_card(self, module, call):
        """Run ``call`` with ``module`` on the device; with offload, put it back afterwards."""
        if self.offload:
            module.to(self.device)
        try:
            out = call()
            if self.device == "cuda":
                self.torch.cuda.synchronize()
            return out
        finally:
            if self.offload:
                module.to("cpu")
                self.torch.cuda.empty_cache()

    def _run(self, rgb, alpha, native, passes, size, decoder, hff, guidance, seed) -> dict:
        """``rgb``/``alpha``: [1, C, H, W] in 0..1, or ``native`` = (source name, latent tensor)."""
        from steppe import TranslateSettings, UpscaleSettings

        torch = self.torch
        upscaler = self._upscaler(size) if passes else None
        translator = self._translator(native[0]) if native else None
        times = {"encode_seconds": 0.0, "translate_seconds": 0.0}
        self.vram.reset()
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start = mark = time.perf_counter()
        if native:
            codes = self._on_card(
                translator.model, lambda: translator.translate(native[1], TranslateSettings(seed=seed), device=self.device)
            )
            times["translate_seconds"] = time.perf_counter() - mark
        else:
            codes = self._on_card(self.vae, lambda: self.vae.encode(rgb, alpha).cpu())
            times["encode_seconds"] = time.perf_counter() - mark
        mark = time.perf_counter()
        if passes:
            settings = UpscaleSettings(seed=seed, hff=hff, guidance=guidance)

            def double():
                latents = codes
                for _ in range(passes):
                    latents = upscaler.upscale(latents, settings, device=self.device)
                return latents

            codes = self._on_card(upscaler.model, double)
        times["upscale_seconds"] = time.perf_counter() - mark
        mark = time.perf_counter()
        # Assembled in host memory: an 8192 x 8192 float RGBA image is 4 GB.
        image = self._on_card(
            self.vae,
            lambda: self.vae.decode_image(codes, effort=decoder, decode_alpha=alpha is not None, output_device="cpu"),
        )
        times["decode_seconds"] = time.perf_counter() - mark
        seconds = time.perf_counter() - start
        time.sleep(0.25)  # let the sampler see the last reading
        peak = torch.cuda.max_memory_allocated() // 2**20 if self.device == "cuda" else 0
        reserved = torch.cuda.max_memory_reserved() // 2**20 if self.device == "cuda" else 0
        return {
            "pixels": image[0].mul(255).round_().clamp_(0, 255).to(torch.uint8).numpy(),
            "seconds": round(seconds, 3),
            **{k: round(v, 3) for k, v in times.items()},
            "vram_peak_mib": self.vram.peak,
            "torch_peak_mib": int(peak),
            "torch_reserved_mib": int(reserved),
        }

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        from PIL import Image

        torch = self.torch
        src = job.input
        passthrough = job.input.get("passthrough_body")
        if isinstance(passthrough, dict) and passthrough:
            src = passthrough

        factor = int(src.get("upscale_factor") or 2)
        if factor not in _PASSES:
            raise InvalidInput("`upscale_factor` must be 1, 2, 4 or 8")
        size = str(src.get("upscaler") or "500M")
        if size not in UPSCALERS:
            raise InvalidInput(f"`upscaler` must be one of {', '.join(UPSCALERS)}")
        decoder = str(src.get("decoder") or "high").lower()
        if decoder not in ("high", "medium", "low"):
            raise InvalidInput("`decoder` must be high, medium or low")
        hff = float(src["hff"]) if src.get("hff") is not None else -1.0
        guidance = float(src.get("guidance") or 1.0)
        seed = int(src["seed"]) if src.get("seed") is not None else 132
        fmt = str(src.get("output_format") or "png").lower().replace("jpg", "jpeg")
        if fmt not in ("png", "webp", "jpeg"):
            raise InvalidInput("`output_format` must be png, webp or jpeg")

        rgb = alpha = native = None
        if src.get("latents"):
            native = (str(src.get("source") or ""), self._read_latents(src["latents"]))
            alpha = True if native[0] in _RGBA_SOURCES else None  # only asks for the opacity decode
            in_w = in_h = None
        else:
            image = self._read_image(src.get("image"))
            in_w, in_h = image.size
            # AyVAE works on 8 x 8 cells: center-crop like the authors' node.
            w, h = in_w // 8 * 8, in_h // 8 * 8
            if not w or not h:
                raise InvalidInput("the image must be at least 8 x 8 pixels")
            if w * h * factor * factor > _MAX_OUTPUT_PIXELS:
                raise InvalidInput("the output is limited to 8192 x 8192 pixels")
            left, top = (in_w - w) // 2, (in_h - h) // 2
            image = image.crop((left, top, left + w, top + h))
            data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            data = data.view(h, w, len(image.getbands())).permute(2, 0, 1)[None].float().div_(255)
            rgb, alpha = data[:, :3], (data[:, 3:] if data.shape[1] == 4 else None)

        with self.lock:  # one image at a time
            try:
                out = self._run(rgb, alpha, native, _PASSES[factor], size, decoder, hff, guidance, seed)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                raise RuntimeError(f"out of GPU memory at {factor}x with {size}: {str(e)[:300]}")
        result = Image.fromarray(out.pop("pixels"))
        t_enc = time.time()
        budget, extra = _MAX_B64_BYTES, []
        if src.get("crop") is not None:
            try:
                x, y, cw, ch = (int(v) for v in src["crop"])
            except (TypeError, ValueError):
                raise InvalidInput("`crop` must be [x, y, w, h] in output pixels")
            box = (max(0, x), max(0, y), min(result.width, x + cw), min(result.height, y + ch))
            payload, used, quality, _ = self._encode(result.crop(box), "png", _MAX_B64_BYTES // 2)
            extra.append({"b64_json": payload, "crop": list(box), "output_format": used, "output_quality": quality})
            budget -= len(payload)
        payload, used, quality, returned = self._encode(result, fmt, budget)
        saved = None
        if src.get("save_full"):
            saved = str(self.out_dir / f"steppe-{uuid.uuid4().hex[:12]}.png")
            result.save(saved, compress_level=1)
        _log(
            f"steppe: {'latents ' + native[0] if native else f'{in_w}x{in_h}'} x{factor} {size} {decoder} -> "
            f"{result.width}x{result.height} {result.mode}: {out['seconds']} s, card peak {out['vram_peak_mib']} MiB"
        )
        return Result(
            {
                "created": int(time.time()),
                "data": [{"b64_json": payload}, *extra],
                "width": result.width,
                "height": result.height,
                "input_width": in_w,
                "input_height": in_h,
                "returned_width": returned[0],
                "returned_height": returned[1],
                "has_alpha": result.mode == "RGBA",
                "upscale_factor": factor,
                "upscaler": size if factor > 1 else None,
                "decoder": decoder,
                "source": native[0] if native else "image",
                "hff": hff,
                "guidance": guidance,
                "seed": seed,
                **out,
                "file_encode_seconds": round(time.time() - t_enc, 2),
                "output_format": used,
                "output_quality": quality,
                "saved_path": saved,
                "device": self.device,
            }
        )

    @staticmethod
    def _decode_b64(raw, field: str) -> bytes:
        if not isinstance(raw, str) or not raw:
            raise InvalidInput(f"`{field}` must be a base64 string")
        try:
            return base64.b64decode(raw.split(",", 1)[-1] if raw.startswith("data:") else raw)
        except ValueError:
            raise InvalidInput(f"`{field}` is not valid base64")

    def _read_image(self, raw):
        from PIL import Image

        if isinstance(raw, list) and len(raw) == 1:
            raw = raw[0]
        if raw is None:
            raise InvalidInput("send `image` (base64 file) or `latents` + `source`")
        data = self._decode_b64(raw, "image")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except Exception:
            raise InvalidInput("`image` is not a readable image")
        transparent = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
        return image.convert("RGBA" if transparent else "RGB")

    def _read_latents(self, raw):
        from safetensors.torch import load

        try:
            latents = load(self._decode_b64(raw, "latents"))["latents"].float()
        except KeyError:
            raise InvalidInput("the safetensors file needs a tensor called `latents`")
        except InvalidInput:
            raise
        except Exception:
            raise InvalidInput("`latents` is not a readable safetensors file")
        if latents.ndim == 3:
            latents = latents[None]
        if latents.shape[0] != 1:
            raise InvalidInput("send one latent per request")
        return latents

    @staticmethod
    def _encode(image, fmt: str, budget: int):
        """Encode under the message budget: the asked format, else WebP, else a smaller preview."""
        from PIL import Image

        def dump(img, kind, **options):
            buf = io.BytesIO()
            img.save(buf, format=kind, **options)
            return base64.b64encode(buf.getvalue())

        if fmt == "png":
            data = dump(image, "PNG", compress_level=6)
            if len(data) <= budget:
                return data.decode("ascii"), "png", None, image.size
        kind = "jpeg" if fmt == "jpeg" and image.mode == "RGB" else "webp"  # JPEG would drop transparency
        candidates = [image]
        for side in _PREVIEW_SIDES:
            if max(image.size) > side:
                scale = side / max(image.size)
                candidates.append(
                    image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
                )
        for candidate in candidates:
            for quality in (95, 90, 85, 80):
                options = {"quality": quality, "method": 2} if kind == "webp" else {"quality": quality}
                data = dump(candidate, kind.upper(), **options)
                if len(data) <= budget:
                    return data.decode("ascii"), kind, quality, candidate.size
        raise RuntimeError("the image does not fit the result message even as a small preview")
