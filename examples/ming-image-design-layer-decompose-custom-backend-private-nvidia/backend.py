"""Two custom backends for Ming-Image-0.2-Design-Layer: a flat picture in, transparent RGBA layers out.

Ming-Image-0.2-Design-Layer (inclusionAI, MIT) splits a flattened poster, a
character drawing or a photo into N separate RGBA layers, front to back. You
tell it what goes on each layer, in words or with a box around the object.
No built-in InferenceKey backend serves it, so this file has two, with the
same request and response:

* ``MingLayerBackend``: the authors' own code
  (https://github.com/inclusionAI/Ming-Image) in BF16, for one 80 GB card.
  ``MING_MEMORY_MODE=lowvram`` or ``minimal`` streams weights from CPU RAM.
* ``MingLayerSmallBackend``: Comfy-Org's quantized files on a headless
  ComfyUI, about 19 GB of downloads, for small cards.

Request (native ``/process``, or the JSON body of
``POST .../v1/images/generations``):

* ``image`` (required): base64 or data URL. Keep the whole body under 2 MB.
* ``layers``: list, front to back, the last one is the background. Each item
  is a description, or ``{"description": "The cat figurine", "bbox":
  [x0, y0, x1, y1]}`` with the box in 0 to 999 coordinates.
* ``prompt``: the authors' full text specification, instead of ``layers``.
* ``num_layers``: only a number (the model decides what goes where).
* ``resolution``: ``512`` (default) or ``1024``. ``steps`` (12),
  ``guidance_scale`` (2.0), ``seed`` (42), ``include_composite`` (false).

Response: ``data`` has one item per layer (``b64_json``, ``index``,
``description``, ``bounds`` in pixels, ``coverage``), plus ``width``,
``height``, ``seconds`` (GPU time) and the peak memory.

Attribution: Ming-Image-0.2-Design-Layer by inclusionAI (Ant Group), MIT;
quantized repack by Comfy-Org; ComfyUI, GPL-3.0.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import io
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from inferencekey.backend import BackendContext, CustomBackend, Job, Result, pick_device

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: What this file was tested with (2026-12-31).
MODEL_REPO = "inclusionAI/Ming-Image-0.2-Design-Layer"
MODEL_REVISION = "8cee63bf56703672f8a3a3b0a92fb34b9424d1ec"
CODE_COMMIT = "041945f5c36d20cbf0fc6debc0a810a747e19644"
COMFYUI_TAG = "v0.50.0"
COMFY_REPO = "Comfy-Org/Ming-Image"
COMFY_REVISION = "6d403d8d73dcad7de33d60c856ceeb1e6a90e591"
DEFAULT_DIT = "ming_image_0.2_design_layer_int8_convrot.safetensors"
DEFAULT_TEXT_ENCODER = "ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors"
DEFAULT_VAE = "ming_image_vae_bf16.safetensors"

MAX_LAYERS = 20
#: The result message is limited to 8 MB and carries the images about twice.
MAX_B64_BYTES = 3_400_000

#: The authors' output sizes (height, width) by height/width ratio.
BUCKETS = {
    512: {0.25: (256, 1024), 0.32: (288, 896), 0.4: (320, 800), 0.48: (352, 736), 0.5: (352, 704), 0.5455: (384, 704),
          0.57: (384, 672), 0.6: (384, 640), 0.65: (416, 640), 0.68: (416, 608), 0.72: (416, 576), 0.78: (448, 576),
          0.82: (448, 544), 0.88: (480, 544), 0.94: (480, 512), 1.0: (512, 512), 1.07: (512, 480), 1.13: (544, 480),
          1.21: (544, 448), 1.29: (576, 448), 1.38: (576, 416), 1.46: (608, 416), 1.5385: (640, 416),
          1.67: (640, 384), 1.75: (672, 384), 1.8333: (704, 384), 2.0: (704, 352), 2.09: (736, 352),
          2.5: (800, 320), 3.11: (896, 288), 4.0: (1024, 256)},
    1024: {0.25: (512, 2048), 0.32: (576, 1792), 0.4: (640, 1600), 0.48: (704, 1472), 0.5: (704, 1408),
           0.5625: (720, 1280), 0.6: (768, 1280), 0.6667: (832, 1248), 0.72: (832, 1152), 0.75: (864, 1152),
           0.78: (896, 1152), 0.82: (896, 1088), 0.88: (960, 1088), 0.94: (960, 1024), 1.0: (1024, 1024),
           1.07: (1024, 960), 1.13: (1088, 960), 1.21: (1088, 896), 1.29: (1152, 896), 1.3333: (1152, 864),
           1.38: (1152, 832), 1.46: (1216, 832), 1.5: (1248, 832), 1.67: (1280, 768), 1.7778: (1280, 720),
           2.0: (1408, 704), 2.09: (1472, 704), 2.5: (1600, 640), 3.11: (1792, 576), 4.0: (2048, 512)},
}


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ------------------------------------------------------------ request, response


def build_prompt(layers: list) -> tuple[str, list[str]]:
    """The authors' text specification from a list of descriptions and boxes."""
    lines, names = [], []
    for i, item in enumerate(layers, start=1):
        box = None
        if isinstance(item, dict):
            box, item = item.get("bbox"), item.get("description") or ""
        text = str(item).strip()
        if not text and box is None:
            raise InvalidInput(f"layer {i} needs a `description`")
        names.append(text or f"box {i}")
        if box is None:
            lines.append(f"Layer {i}: {text}")
            continue
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            raise InvalidInput(f"layer {i}: `bbox` must be [x0, y0, x1, y1]")
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        if not (0 <= x0 < x1 <= 999 and 0 <= y0 < y1 <= 999):
            raise InvalidInput(f"layer {i}: `bbox` must be ordered and in 0 to 999 coordinates")
        target = f"; target: {text}" if text else ""
        lines.append(
            f"Layer {i}: The foreground element at bbox [{x0}, {y0}, {x1}, {y1}] "
            f"(normalized 0-999 coordinates on a 1000x1000 scale, xyxy){target}"
        )
    n = len(layers)
    head = f"Decompose this image into {n} layers with the following specifications:\n\nNumber of layers: {n}\n"
    return head + "\n".join(lines), names


def parse_request(job: Job) -> dict:
    """Validate the body; both backends read exactly the same fields."""
    from PIL import Image

    src = job.input
    if isinstance(src.get("passthrough_body"), dict) and src["passthrough_body"]:
        src = src["passthrough_body"]

    raw = src.get("image")
    if not isinstance(raw, str) or not raw:
        raise InvalidInput("`image` is required: a base64 string or a data URL")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(raw.split(",", 1)[-1])))
        image.load()
    except Exception:
        raise InvalidInput("`image` is not a readable image")
    if not 0.25 <= image.height / image.width <= 4.0:
        raise InvalidInput("the image ratio must be between 1:4 and 4:1")

    layers, prompt = src.get("layers"), str(src.get("prompt") or "").strip()
    if isinstance(layers, list) and layers:
        if len(layers) < 2:
            raise InvalidInput("`layers` needs at least two items, the last one is the background")
        prompt, names = build_prompt(layers)
        count = len(layers)
    elif prompt:
        found = re.search(r"decompose this image into\s+(\d+)\s+layers?", prompt.lower()) or re.search(
            r"^\s*number of layers:\s*(\d+)", prompt.lower(), re.M
        )
        if not found:
            raise InvalidInput("`prompt` must say `Decompose this image into N layers`; or send `layers`")
        count = int(found.group(1))
        by_index = {int(i): t.strip() for i, t in re.findall(r"^Layer (\d+):\s*(.*)$", prompt, re.M)}
        names = [by_index.get(i, "") for i in range(1, count + 1)]
    else:
        count = int(src.get("num_layers") or 0)
        if not count:
            raise InvalidInput("send `layers`, `prompt` or `num_layers`")
        prompt, names = f"Decompose this image into {count} layers.", [""] * count
    if not 1 <= count <= MAX_LAYERS:
        raise InvalidInput(f"between 1 and {MAX_LAYERS} layers per request")

    resolution = int(src.get("resolution") or 512)
    if resolution not in BUCKETS:
        raise InvalidInput("`resolution` must be 512 or 1024")
    steps = int(src.get("steps") or src.get("num_inference_steps") or 12)
    guidance = float(src.get("guidance_scale") if src.get("guidance_scale") is not None else 2.0)
    seed = int(src.get("seed") if src.get("seed") is not None else 42)
    return {
        "image": image, "prompt": prompt, "names": names, "count": count, "resolution": resolution,
        "steps": max(1, min(50, steps)), "guidance": guidance, "seed": seed,
        "composite": bool(src.get("include_composite")),
    }


def _encode_all(images: list) -> tuple[list[str], str]:
    """Lossless while the whole answer fits one message, then WebP at a falling quality."""
    for fmt, options in (
        ("png", {"format": "PNG", "optimize": True}),
        ("webp", {"format": "WEBP", "lossless": True, "quality": 80, "method": 4}),
        *((f"webp-q{q}", {"format": "WEBP", "quality": q, "method": 4}) for q in (92, 85, 75, 60)),
    ):
        out = []
        for image in images:
            buf = io.BytesIO()
            image.save(buf, **options)
            out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        if sum(map(len, out)) <= MAX_B64_BYTES:
            return out, fmt
    raise RuntimeError("the layers do not fit the 8 MB result message; use resolution 512")


def build_result(req: dict, images: list, info: dict) -> Result:
    """``images`` is what the model returns: its own composite first, then the layers."""
    images = [im.convert("RGBA") for im in images]
    picked = images if req["composite"] else images[1:]
    payloads, fmt = _encode_all(picked)
    data = []
    for offset, (image, payload) in enumerate(zip(picked, payloads)):
        index = offset if req["composite"] else offset + 1
        alpha = image.getchannel("A")
        solid = alpha.point(lambda v: 255 if v >= 20 else 0)
        data.append({
            "b64_json": payload,
            "index": index,
            "kind": "composite" if index == 0 else "layer",
            "description": "" if index == 0 else req["names"][index - 1],
            "bounds": solid.getbbox(),  # x0, y0, x1, y1 in pixels, or null for an empty layer
            "coverage": round(solid.histogram()[255] / (image.width * image.height), 4),
        })
    return Result({
        "created": int(time.time()), "data": data, "width": images[0].width, "height": images[0].height,
        "layers": req["count"], "resolution": req["resolution"], "steps": req["steps"],
        "guidance_scale": req["guidance"], "seed": req["seed"], "output_format": fmt, "model": MODEL_REPO, **info,
    })


def _fetch_tarball(url: str, target: Path, marker: str) -> None:
    if (target / marker).is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "code.tar.gz"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(Path(tmp) / "x", filter="data")
        next((Path(tmp) / "x").iterdir()).rename(target)


class _VramSampler:
    """Polls ``nvidia-smi`` twice a second and keeps the peak of memory.used."""

    def __init__(self) -> None:
        self.peak = self.last = 0
        self._proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-lms", "500"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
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

    def stop(self) -> None:
        self._proc.terminate()


# ------------------------------------------------------- 1. the authors' code


class MingLayerBackend(CustomBackend):
    """The authors' inference code in BF16.

    ``MING_MEMORY_MODE``: ``gpu`` (all resident), ``lowvram`` (the 34 GB
    language model streams from CPU RAM, once per request), ``minimal`` (also
    the connector and part of the diffusion transformer) or ``auto`` (picked
    from the free memory). ``MING_VRAM_LIMIT_GIB`` caps what the process may
    allocate, to emulate a smaller card.
    """

    name = "ming-image-layer"
    version = "0.1.0"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.11,<3.12"

    def setup(self, ctx: BackendContext) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        t0 = time.time()
        code = Path(os.environ.get("MING_CODE_DIR") or Path.home() / ".cache" / "ming-image-code") / CODE_COMMIT
        _fetch_tarball(f"https://codeload.github.com/inclusionAI/Ming-Image/tar.gz/{CODE_COMMIT}", code, "infer.py")
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))

        import torch
        from huggingface_hub import snapshot_download

        import infer  # the authors' module
        from inference_profile import load_checkpoint_capabilities
        from mllm_device_map import build_mllm_device_plan, load_mllm_num_hidden_layers
        from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration
        from processing_bailingmm2 import load_bailingmm2_processor

        self.torch, self.infer, self.lock = torch, infer, threading.Lock()
        device = torch.device(pick_device(str(ctx.config.get("device", "auto"))))
        if device.type != "cuda":
            raise RuntimeError("Ming-Image-0.2-Design-Layer needs a CUDA GPU")
        self.device = torch.device("cuda", device.index or 0)
        budget = self._budget_gib()

        local = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION, ignore_patterns=["assets/*"], max_workers=16))
        t_download = time.time()

        self.profile = load_checkpoint_capabilities(local)
        self.processor = load_bailingmm2_processor(local / "mllm")
        plan = build_mllm_device_plan(load_mllm_num_hidden_layers(local / "mllm"), 1).device_map
        mode = (os.environ.get("MING_MEMORY_MODE") or "auto").lower()
        if mode == "auto":
            mode = "gpu" if budget >= 56 else "lowvram" if budget >= 21 else "minimal"
        if mode not in ("gpu", "lowvram", "minimal"):
            raise ValueError(f"MING_MEMORY_MODE must be auto, gpu, lowvram or minimal, got {mode!r}")
        self.memory_mode = mode
        device_map = {
            key: "cpu" if mode != "gpu" and key.startswith("model.model.layers.") else self.device.index for key in plan
        }
        model = BailingMM2NativeForConditionalGeneration.from_pretrained(
            str(local), torch_dtype=torch.bfloat16, attn_implementation="eager", load_image_gen=True,
            image_gen_device=str(self.device) if mode != "minimal" else "cpu", device_map=device_map,
        )
        model.eval()
        detail = self._squeeze(model, budget) if mode == "minimal" else ""
        self.model = model
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        _log(
            f"ming-image-layer ready: download {t_download - t0:.1f}s, load {time.time() - t_download:.1f}s, "
            f"memory mode {mode} (budget {budget:.1f} GiB{detail}), "
            f"weights in VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GiB"
        )

    def _budget_gib(self) -> float:
        torch, index = self.torch, self.device.index
        free, total = torch.cuda.mem_get_info(index)
        limit = float(os.environ.get("MING_VRAM_LIMIT_GIB") or 0)
        if limit > 0:
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit * 2**30 / total), index)
            return min(limit, free / 2**30)
        return free / 2**30 - 0.5

    def _squeeze(self, model, budget: float) -> str:
        """Place the image modules by hand: connector streamed, as many diffusion blocks as fit resident."""
        from accelerate import cpu_offload

        torch, device = self.torch, self.device
        generator = model.diffusion_loss
        blocks = list(generator.train_model.transformer.layers)
        generator.train_model.transformer.layers = torch.nn.ModuleList()
        connector, model.connector = model.connector, None
        generator.to(device)
        for name in ("query_tokens_dict", "proj_in", "proj_out", "proj_directvlm"):
            module = getattr(model, name, None)
            if module is not None:
                module.to(device)
        cpu_offload(connector, execution_device=device)
        model.connector = connector
        block_gib = sum(p.numel() * p.element_size() for p in blocks[0].parameters()) / 2**30
        reserve = float(os.environ.get("MING_ACTIVATION_RESERVE_GIB") or 4.0)
        room = budget - reserve - torch.cuda.memory_allocated(device) / 2**30
        resident = max(0, min(len(blocks), int(room / block_gib)))
        for i, block in enumerate(blocks):
            block.to(device) if i < resident else cpu_offload(block, execution_device=device)
        generator.train_model.transformer.layers = torch.nn.ModuleList(blocks)
        if hasattr(generator.vae, "enable_tiling"):
            generator.vae.enable_tiling()
        return f", {resident}/{len(blocks)} diffusion blocks resident"

    def process(self, job: Job) -> Result:
        req, torch = parse_request(job), self.torch
        sampling = self.profile.resolve_sampling_parameters(steps=req["steps"], cfg=req["guidance"])
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp, self.lock, torch.inference_mode():
            req["image"].convert("RGBA").save(tmp.name)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            images = self.infer.run_generation(
                self.model, self.processor, self.profile, task="layer-decompose", prompt=req["prompt"],
                input_image=Path(tmp.name), resolution=req["resolution"], sampling=sampling, seed=req["seed"],
                num_layers=req["count"], dtype=torch.bfloat16,
            )
            torch.cuda.synchronize()
            seconds = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
            free, total = torch.cuda.mem_get_info(self.device.index)
        return build_result(req, images, {
            "seconds": round(seconds, 2), "vram_peak_gib": round(peak, 2),
            "vram_card_mib": round((total - free) / 2**20), "engine": "authors", "memory_mode": self.memory_mode,
        })


# --------------------------------------- 2. quantized files on a headless ComfyUI

_STAGES = {"2": "text_encoder_load", "7": "text_encoder", "1": "dit_load", "10": "sampler", "12": "vae_decode"}

_CAP_NODE = '''"""Hard cap on the GPU memory of this ComfyUI process (MING_VRAM_LIMIT_GIB)."""
import os
import torch

_limit = float(os.environ.get("MING_VRAM_LIMIT_GIB") or 0)
if _limit > 0 and torch.cuda.is_available():
    _total = torch.cuda.mem_get_info(0)[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, _limit * 2**30 / _total), 0)
NODE_CLASS_MAPPINGS = {}
'''


class MingLayerSmallBackend(CustomBackend):
    """Comfy-Org's quantized files behind a ComfyUI on a loopback port.

    ComfyUI's memory manager decides what stays on the GPU. ``MING_DIT`` and
    ``MING_TEXT_ENCODER`` pick other files of the Comfy-Org repository,
    ``MING_VRAM_LIMIT_GIB`` emulates a smaller card and ``MING_COMFY_ARGS``
    adds ComfyUI flags.
    """

    name = "ming-image-layer-small"
    version = "0.1.0"
    task_type = "text2image"
    requirements = "requirements-small.txt"
    requires_python = ">=3.12,<3.13"

    def setup(self, ctx: BackendContext) -> None:
        from huggingface_hub import snapshot_download

        t0 = time.time()
        self.lock = threading.Lock()
        files = {
            "diffusion_models": os.environ.get("MING_DIT") or DEFAULT_DIT,
            "text_encoders": os.environ.get("MING_TEXT_ENCODER") or DEFAULT_TEXT_ENCODER,
            "vae": DEFAULT_VAE,
        }
        self.dit, self.text_encoder, self.vae = files.values()
        work = Path(os.environ.get("MING_WORKDIR") or Path.home() / ".cache" / "inferencekey" / "ming-image-layer")
        self.comfy, self.out_dir, self.in_dir = work / f"ComfyUI-{COMFYUI_TAG}", work / "output", work / "input"
        for folder in (self.out_dir, self.in_dir):
            folder.mkdir(parents=True, exist_ok=True)
        _fetch_tarball(
            f"https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/{COMFYUI_TAG}.tar.gz", self.comfy, "main.py"
        )
        snapshot_download(
            COMFY_REPO, revision=COMFY_REVISION, allow_patterns=[f"{d}/{f}" for d, f in files.items()],
            local_dir=str(self.comfy / "models"), max_workers=16,
        )
        t_weights = time.time()
        self.vram = _VramSampler()
        self._start(work)
        _log(
            f"ming-image-layer-small ready: code and weights {t_weights - t0:.1f}s, "
            f"ComfyUI {COMFYUI_TAG} start {time.time() - t_weights:.1f}s, {self.dit}, {self.text_encoder}"
        )

    def _start(self, work: Path) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        args = [
            sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(self.port), "--disable-auto-launch",
            "--output-directory", str(self.out_dir), "--input-directory", str(self.in_dir),
        ]
        limit = float(os.environ.get("MING_VRAM_LIMIT_GIB") or 0)
        cap = self.comfy / "custom_nodes" / "ik_vram_limit.py"
        cap.unlink(missing_ok=True)
        if limit > 0:
            cap.write_text(_CAP_NODE)
            total = int(subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True, text=True, check=True).stdout.strip())
            args += ["--reserve-vram", f"{max(0.0, total / 1024 - limit):.1f}"]
        args += shlex.split(os.environ.get("MING_COMFY_ARGS") or "")
        self.log_path = work / "comfyui.log"
        self.proc = subprocess.Popen(
            args, cwd=str(self.comfy), env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdout=self.log_path.open("ab"), stderr=subprocess.STDOUT, start_new_session=True,
        )
        # ComfyUI must not outlive this process (the worker restarts backends).
        subprocess.Popen(
            ["bash", "-c", f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 2; done; kill -TERM -{self.proc.pid}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        atexit.register(self.teardown)
        deadline = time.time() + 600
        while True:
            if self.proc.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"ComfyUI did not start: {self._log_tail()}")
            try:
                if "TextEncodeMingImageEdit" not in self._get("/object_info/TextEncodeMingImageEdit"):
                    raise RuntimeError(f"ComfyUI {COMFYUI_TAG} has no TextEncodeMingImageEdit node")
                return
            except OSError:
                time.sleep(1)

    def teardown(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if getattr(self, "vram", None) is not None:
            self.vram.stop()

    def _log_tail(self) -> str:
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-25:])

    def _get(self, path: str):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=30) as r:
            return json.loads(r.read())

    def _queue(self, graph: dict, client: str) -> str:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/prompt", data=json.dumps({"prompt": graph, "client_id": client}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                return json.loads(r.read())["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"ComfyUI refused the graph: {e.read().decode(errors='replace')[:800]}")

    def _graph(self, req: dict, image_name: str, width: int, height: int, prefix: str) -> dict:
        def node(kind: str, **inputs) -> dict:
            return {"class_type": kind, "inputs": inputs}

        return {
            "1": node("UNETLoader", unet_name=self.dit, weight_dtype="default"),
            "2": node("CLIPLoader", clip_name=self.text_encoder, type="lumina2", device="default"),
            "3": node("VAELoader", vae_name=self.vae),
            "4": node("LoadImage", image=image_name),
            "6": node("ModelSamplingFlux", model=["1", 0], max_shift=1.15, base_shift=0.5, width=width, height=height),
            "7": {"class_type": "TextEncodeMingImageEdit",
                  "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": req["prompt"], "images.image_1": ["4", 0]}},
            "8": node("ConditioningZeroOut", conditioning=["7", 0]),
            "9": node("EmptyQwenImageLayeredLatentImage", width=width, height=height, layers=req["count"], batch_size=1),
            "10": node("KSampler", model=["6", 0], positive=["7", 0], negative=["8", 0], latent_image=["9", 0],
                       seed=req["seed"], steps=req["steps"], cfg=req["guidance"], sampler_name="euler",
                       scheduler="simple", denoise=1.0),
            "11": node("LatentCutToBatch", samples=["10", 0], dim="t", slice_size=1),
            "12": node("VAEDecode", samples=["11", 0], vae=["3", 0]),
            "13": node("SaveImage", images=["12", 0], filename_prefix=prefix),
        }

    async def _run_graph(self, graph: dict, client: str) -> tuple[str, dict]:
        """Queue the graph and follow it on the websocket: seconds per stage."""
        import aiohttp

        marks: list[tuple[str, float]] = []
        async with aiohttp.ClientSession() as session:
            url = f"http://127.0.0.1:{self.port}/ws?clientId={client}"
            async with session.ws_connect(url, max_msg_size=0) as ws:
                prompt_id = self._queue(graph, client)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(msg.data)
                    data = event.get("data") or {}
                    if data.get("prompt_id") != prompt_id:
                        continue
                    if event["type"] == "executing" and data.get("node") is not None:
                        marks.append((str(data["node"]), time.time()))
                    elif event["type"] == "execution_error":
                        raise RuntimeError(
                            f"ComfyUI node {data.get('node_type')}: {data.get('exception_type')}: "
                            f"{str(data.get('exception_message'))[:600]}"
                        )
                    elif event["type"] in ("execution_success", "execution_interrupted", "executing"):
                        break
        stages: dict[str, float] = {}
        for (node, start), (_, stop) in zip(marks, marks[1:] + [("", time.time())]):
            if node in _STAGES:
                stages[_STAGES[node]] = round(stop - start, 2)
        return prompt_id, stages

    def process(self, job: Job) -> Result:
        from PIL import Image, ImageOps

        req = parse_request(job)
        ratio = req["image"].height / req["image"].width
        sizes = BUCKETS[req["resolution"]]
        height, width = sizes[min(sizes, key=lambda r: abs(r - ratio))]
        name = f"ik_{uuid.uuid4().hex[:12]}"
        source = self.in_dir / f"{name}.png"
        ImageOps.fit(req["image"].convert("RGB"), (width, height), Image.Resampling.LANCZOS).save(source)
        with self.lock:  # one request at a time
            self.vram.reset()
            t0 = time.time()
            prompt_id, stages = asyncio.run(self._run_graph(self._graph(req, source.name, width, height, name), name))
            seconds, peak = time.time() - t0, self.vram.peak
        source.unlink(missing_ok=True)
        outputs = (self._get(f"/history/{prompt_id}").get(prompt_id) or {}).get("outputs") or {}
        images = []
        for item in (im for out in outputs.values() for im in out.get("images", [])):
            path = self.out_dir / item.get("subfolder", "") / item["filename"]
            with Image.open(path) as im:
                images.append(im.copy())
            path.unlink(missing_ok=True)
        if len(images) != req["count"] + 1:
            raise RuntimeError(f"expected {req['count'] + 1} pictures from ComfyUI, got {len(images)}")
        return build_result(req, images, {
            "seconds": round(seconds, 2), "stage_seconds": stages, "vram_card_mib": peak, "engine": "small",
            "dit": self.dit, "text_encoder": self.text_encoder,
        })
