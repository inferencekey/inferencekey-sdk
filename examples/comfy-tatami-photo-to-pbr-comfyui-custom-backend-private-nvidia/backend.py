"""Custom backend for Comfy Tatami: one texture picture in, five PBR material maps out.

Comfy Tatami (Comfy-Org, Apache-2.0) is a set of five LoRAs for
Qwen-Image-Edit-2509, one per map: basecolor, normal, height, roughness and
ambient occlusion. Each map is **one** denoising step, without a prompt and
without a text encoder: the prompt embeddings are precomputed files. No
built-in InferenceKey backend serves it, so this file runs the authors'
"Image to Material" workflow on a headless ComfyUI on a loopback port.

Request (native ``/process``, or the JSON body of
``POST .../v1/images/generations``):

* ``image`` (required): base64 or data URL of a flat, top-down, evenly lit
  surface. Keep the whole body under 2 MB (send a JPEG).
* ``maps``: list, any of ``basecolor``, ``normal``, ``height``,
  ``roughness``, ``ao``. Default: all five.
* ``seamless`` (default ``true``): keep the maps tileable. Use ``false`` when
  the picture does not tile, or its opposite edges blend into each other.
* ``resolution``: longest side in pixels, 512 to 2048 (default 1024).
* ``format``: ``png`` (default) or ``jpeg``. When five PNG maps do not fit the
  8 MB answer, the 8-bit maps come as JPEG (``output_format`` says so) and, if
  needed, height at half the size.

Response: ``data`` has one item per map (``b64_json``, ``map``, ``mime``),
plus ``width``, ``height``, ``seconds`` (the whole graph), ``map_seconds`` and
``vram_card_mib`` (peak of the card during the request). Height is a 16-bit
grayscale PNG, near is bright. Normals are OpenGL style (green points up).

Attribution: Comfy Tatami by Alexis Rolland and Comfy Org, Apache-2.0, based
on Marigold V2 (Huawei Bayer Lab) and Qwen-Image-Edit-2509; ComfyUI, GPL-3.0.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import io
import json
import os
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

from inferencekey.backend import BackendContext, CustomBackend, Job, Result

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: What this file was tested with (2027-01-02).
COMFYUI_TAG = "v0.50.0"
MODEL_REPO = "Comfy-Org/Comfy-Tatami"
MODEL_REVISION = "a32e5585734d3a035c158358dc3cf526247edd4b"
BASE_MODEL = "qwen_image_edit_2509_int8_convrot.safetensors"

#: map -> (Marigold V2 task: conditioning, VAE, post-process or None)
TASKS = {
    "albedo": ("marigold_v2_albedo_conditioning.safetensors", "marigold_v2_albedo_vae.safetensors"),
    "depth": ("marigold_v2_depth_conditioning.safetensors", "marigold_v2_depth_log_stage2_vae.safetensors"),
    "normals": ("marigold_v2_normals_conditioning.safetensors", "marigold_v2_normals_vae.safetensors"),
}
MAPS = {
    "basecolor": ("albedo", "albedo"),
    "roughness": ("albedo", None),
    "ao": ("depth", None),
    "height": ("depth", "depth"),
    "normal": ("normals", "normals"),
}
#: The result message is limited to 8 MB and carries the images about twice.
MAX_B64_BYTES = 3_400_000

_CAP_NODE = '''"""Hard cap on the GPU memory of this ComfyUI process (TATAMI_VRAM_LIMIT_GIB)."""
import os
import torch

_limit = float(os.environ.get("TATAMI_VRAM_LIMIT_GIB") or 0)
if _limit > 0 and torch.cuda.is_available():
    _total = torch.cuda.mem_get_info(0)[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, _limit * 2**30 / _total), 0)
NODE_CLASS_MAPPINGS = {}
'''


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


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
    """Polls ``nvidia-smi`` ten times a second and keeps the peak of memory.used."""

    def __init__(self) -> None:
        self.peak = self.last = 0
        self._proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-lms", "100"],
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


def parse_request(job: Job) -> dict:
    from PIL import Image, ImageOps

    src = job.input
    if isinstance(src.get("passthrough_body"), dict) and src["passthrough_body"]:
        src = src["passthrough_body"]
    raw = src.get("image")
    if not isinstance(raw, str) or not raw:
        raise InvalidInput("`image` is required: a base64 string or a data URL")
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(raw.split(",", 1)[-1])))).convert("RGB")
    except Exception:
        raise InvalidInput("`image` is not a readable image")

    wanted = src.get("maps") or list(MAPS)
    if not isinstance(wanted, list) or any(m not in MAPS for m in wanted):
        raise InvalidInput(f"`maps` must be a list of {', '.join(MAPS)}")
    resolution = int(src.get("resolution") or 1024)
    if not 512 <= resolution <= 2048:
        raise InvalidInput("`resolution` must be between 512 and 2048")
    fmt = str(src.get("format") or "png").lower()
    if fmt not in ("png", "jpeg"):
        raise InvalidInput("`format` must be png or jpeg")

    scale = resolution / max(image.size)
    size = tuple(max(256, round(side * scale / 16) * 16) for side in image.size)
    if size != image.size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return {"image": image, "maps": [m for m in MAPS if m in wanted], "seamless": src.get("seamless") is not False,
            "format": fmt}


def _encode(images: dict, fmt: str) -> tuple[list[dict], str]:
    """PNG while the answer fits one message, then JPEG. Height stays a 16-bit PNG, at half size if it must."""
    def pack(image, quality=None) -> str:
        buf = io.BytesIO()
        if quality is None:
            image.save(buf, "PNG", compress_level=4)
        else:
            image.save(buf, "JPEG", quality=quality, subsampling=0)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # (label, JPEG quality, height at half size): the size of height is the last thing to give up
    attempts = [("png", None, False)] if fmt == "png" else []
    attempts += [(f"jpeg-q{q}", q, False) for q in (95, 90, 80)]
    attempts += [(f"jpeg-q{q}-half-height", q, True) for q in (90, 80, 70)]
    for label, quality, half in attempts:
        payloads, total = {}, 0
        for name, image in images.items():
            if name == "height":
                payloads[name] = pack(_half16(image) if half else image)
            else:
                payloads[name] = pack(image, quality)
            total += len(payloads[name])
            if total > MAX_B64_BYTES:
                break
        else:
            return [{
                "map": name, "mime": "image/png" if quality is None or name == "height" else "image/jpeg",
                "b64_json": payloads[name],
            } for name in images], label
    raise RuntimeError("the maps do not fit the 8 MB result message; ask for fewer `maps` or a lower `resolution`")


def _half16(image):
    """Pillow cannot resize 16-bit images well: average blocks of four pixels."""
    import numpy as np
    from PIL import Image

    a = np.asarray(image).astype(np.float32)
    h, w = a.shape[0] // 2, a.shape[1] // 2
    a = a[: h * 2, : w * 2].reshape(h, 2, w, 2).mean(axis=(1, 3))
    return Image.fromarray(np.round(a).astype(np.uint16))


class TatamiBackend(CustomBackend):
    """The authors' ComfyUI workflow, as an API.

    ComfyUI's memory manager decides what stays on the GPU.
    ``TATAMI_VRAM_LIMIT_GIB`` emulates a smaller card and
    ``TATAMI_COMFY_ARGS`` adds ComfyUI flags.
    """

    name = "comfy-tatami"
    version = "0.1.2"
    task_type = "text2image"
    requirements = "requirements.txt"
    requires_python = ">=3.12,<3.13"

    def setup(self, ctx: BackendContext) -> None:
        from huggingface_hub import snapshot_download

        t0 = time.time()
        self.lock = threading.Lock()
        work = Path(os.environ.get("TATAMI_WORKDIR") or Path.home() / ".cache" / "inferencekey" / "comfy-tatami")
        self.comfy, self.out_dir, self.in_dir = work / f"ComfyUI-{COMFYUI_TAG}", work / "output", work / "input"
        for folder in (self.out_dir, self.in_dir):
            folder.mkdir(parents=True, exist_ok=True)
        _fetch_tarball(
            f"https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/{COMFYUI_TAG}.tar.gz", self.comfy, "main.py"
        )
        snapshot_download(
            MODEL_REPO, revision=MODEL_REVISION, allow_patterns=["*.safetensors"],
            local_dir=str(self.comfy / "models"), max_workers=16,
        )
        t_weights = time.time()
        self.vram = _VramSampler()
        self._start(work)
        _log(
            f"comfy-tatami ready: code and weights {t_weights - t0:.1f}s, "
            f"ComfyUI {COMFYUI_TAG} start {time.time() - t_weights:.1f}s"
        )

    def _start(self, work: Path) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        args = [
            sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(self.port), "--disable-auto-launch",
            "--output-directory", str(self.out_dir), "--input-directory", str(self.in_dir),
        ]
        limit = float(os.environ.get("TATAMI_VRAM_LIMIT_GIB") or 0)
        cap = self.comfy / "custom_nodes" / "ik_vram_limit.py"
        cap.unlink(missing_ok=True)
        if limit > 0:
            cap.write_text(_CAP_NODE)
            total = int(subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True, text=True, check=True).stdout.strip())
            args += ["--reserve-vram", f"{max(0.0, total / 1024 - limit):.1f}"]
        args += shlex.split(os.environ.get("TATAMI_COMFY_ARGS") or "")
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
                if "MarigoldV2PostProcess" not in self._get("/object_info/MarigoldV2PostProcess"):
                    raise RuntimeError(f"ComfyUI {COMFYUI_TAG} has no MarigoldV2PostProcess node")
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

    @staticmethod
    def graph(maps: list[str], image_name: str, seamless: bool, prefix: str) -> dict:
        """The authors' `image_tatami_i2mat` template, with only the maps you ask for."""
        def node(kind: str, **inputs) -> dict:
            return {"class_type": kind, "inputs": inputs}

        g = {
            "image": node("LoadImage", image=image_name),
            "unet": node("UNETLoader", unet_name=BASE_MODEL, weight_dtype="default"),
            "tiling": node("SeamlessTiling", model=["unet", 0], tile_x=seamless, tile_y=seamless),
            "base": node("ModelSamplingAuraFlow", model=["tiling", 0], shift=1.73, sampling="img_to_img_velocity"),
            "noise": node("DisableNoise"),
            "sampler": node("KSamplerSelect", sampler_name="euler"),
            "sigmas": node("ManualSigmas", sigmas="0.5, 0"),
        }
        for task in dict.fromkeys(MAPS[m][0] for m in maps):
            conditioning, vae = TASKS[task]
            g[f"{task}_cond"] = node("ConditioningLoader", conditioning_name=conditioning)
            g[f"{task}_vae0"] = node("VAELoader", vae_name=vae)
            g[f"{task}_vae"] = node("SeamlessTilingVAE", vae=[f"{task}_vae0", 0], tile_x=seamless, tile_y=seamless)
            g[f"{task}_latent"] = node("VAEEncode", pixels=["image", 0], vae=[f"{task}_vae", 0])
        for m in maps:
            task, post = MAPS[m]
            g[f"{m}_lora"] = node(
                "LoraLoaderModelOnly", model=["base", 0], lora_name=f"comfy_tatami_{m}.safetensors", strength_model=1.0
            )
            g[f"{m}_guider"] = node("BasicGuider", model=[f"{m}_lora", 0], conditioning=[f"{task}_cond", 0])
            g[f"{m}_sample"] = node(
                "SamplerCustomAdvanced", noise=["noise", 0], guider=[f"{m}_guider", 0], sampler=["sampler", 0],
                sigmas=["sigmas", 0], latent_image=[f"{task}_latent", 0],
            )
            g[f"{m}_decode"] = node("VAEDecode", samples=[f"{m}_sample", 0], vae=[f"{task}_vae", 0])
            last = f"{m}_decode"
            if post:
                g[f"{m}_post"] = node("MarigoldV2PostProcess", image=[last, 0], prediction=post)
                last = f"{m}_post"
            g[f"{m}_save"] = node("SaveImageAdvanced", images=[last, 0], filename_prefix=f"{prefix}_{m}", **{
                "format": "png",
                "format.bit_depth": "16-bit" if m == "height" else "8-bit",
                "format.input_color_space": "sRGB",
                "format.channels": "RGB (3 channels)" if m in ("basecolor", "normal") else "grayscale (1 channel)",
            })
        return g

    async def _run_graph(self, graph: dict, client: str) -> tuple[str, dict]:
        """Queue the graph and follow it on the websocket: seconds per map (the first one pays the loading)."""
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
        seconds: dict[str, float] = {}
        for (name, start), (_, stop) in zip(marks, marks[1:] + [("", time.time())]):
            key = name.split("_")[0]
            key = key if key in MAPS else "shared"
            seconds[key] = round(seconds.get(key, 0.0) + stop - start, 2)
        return prompt_id, seconds

    def process(self, job: Job) -> Result:
        from PIL import Image

        req = parse_request(job)
        name = f"ik_{uuid.uuid4().hex[:12]}"
        source = self.in_dir / f"{name}.png"
        req["image"].save(source)
        with self.lock:  # one request at a time
            self.vram.reset()
            t0 = time.time()
            graph = self.graph(req["maps"], source.name, req["seamless"], name)
            prompt_id, map_seconds = asyncio.run(self._run_graph(graph, name))
            seconds, peak = time.time() - t0, self.vram.peak
        source.unlink(missing_ok=True)
        outputs = (self._get(f"/history/{prompt_id}").get(prompt_id) or {}).get("outputs") or {}
        images = {}
        for m in req["maps"]:
            item = outputs[f"{m}_save"]["images"][0]
            path = self.out_dir / item.get("subfolder", "") / item["filename"]
            with Image.open(path) as im:
                images[m] = im.copy()
            path.unlink(missing_ok=True)
        data, fmt = _encode(images, req["format"])
        width, height = req["image"].size
        return Result({
            "created": int(time.time()), "data": data, "width": width, "height": height,
            "seamless": req["seamless"], "seconds": round(seconds, 2), "map_seconds": map_seconds,
            "vram_card_mib": peak, "output_format": fmt, "model": MODEL_REPO,
        })
