"""Molmo3-4B (Ai2) spatial and 3D grounding, served by the authors' molmo3-vllm plugin on vLLM-Omni, as an InferenceKey custom backend.

Molmo3 is an Apache-2.0 vision-language model from the Allen Institute for AI
with dedicated pointing and segmentation heads. From free-form text it returns
points, segmentation masks (COCO RLE), metric depth at a point, surface
normals, 3D boxes and the camera's field of view, as a JSON document. The
authors serve it with their vLLM plugin, github.com/allenai/molmo3-vllm, which
runs on vLLM 0.26.0 + vLLM-Omni 0.26.0 and is started with
``vllm-omni serve ... --omni``.

No built-in InferenceKey backend runs that plugin (the stock ``vllm-omni``
backend launches ``vllm serve --omni``, which vLLM-Omni 0.26 routes to plain
vLLM, and the plugin also needs its own package in the venv). So this backend
runs the authors' server next to it and forwards OpenAI chat requests:

``setup()`` (once per process)
    1. builds a separate venv with the plugin at a pinned commit (it pins
       vLLM 0.26.0 and vLLM-Omni 0.26.0) and, in parallel, downloads the
       weights at a pinned Hugging Face revision (about 20 GB, fp32) to the
       local disk,
    2. starts ``vllm-omni serve <weights> --omni`` with the authors' flags on
       a loopback port and waits for ``/health``.

``process(job)`` (per request, on the workload's chat route)
    forwards the OpenAI chat body to the local server. By default it asks for
    ``grounding: json_objects``, so ``message.content`` is the model's JSON
    document: ``text`` with ``<points id="1">`` style tags and ``multi_modal``
    with the points (pixels and normalized), depths (meters), normals, 3D boxes
    and masks; the backend returns that document as its output, so the platform
    hands it back as the message content. Send ``"grounding": "grounding_tokens"`` (top level or in
    ``vllm_xargs``) for the raw location tokens instead.

Input points (depth or normal at a pixel you choose) go in as their own text
part holding ``{"multi_modal": [{"type": "points", "coordinates": [...]}]}``,
exactly as in the plugin's README.

Settings are class attributes; override them with ``MOLMO3_*`` environment
variables or the workload config (keys in lower case). ``gpu_memory_utilization``
is the share of the card vLLM may take; lower it (with ``max_model_len``) to fit
a smaller card.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result


def _log(msg: str) -> None:
    print(f"[molmo3-backend] {msg}", file=sys.stderr, flush=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Molmo3Backend(CustomBackend):
    name = "molmo3-vllm"
    version = "0.1.2"
    task_type = "text2text"
    description = "Molmo3 (Ai2, Apache-2.0): points, masks, depth, normals and 3D boxes from text, on vLLM-Omni"

    # Pinned upstream: the plugin commit and the Hugging Face revision this example was tested with.
    plugin_repo = "allenai/molmo3-vllm"
    plugin_commit = "d4e847429532c5aecc72bb7525be549be74599cc"
    hf_repo = "allenai/Molmo3-4B"
    hf_revision = "652d8f8166420a34bab1cde0a841290eb1c43f4d"
    # The authors' serve flags (molmo3-vllm README).
    max_model_len = 12800
    max_num_batched_tokens = 12800
    limit_mm_per_prompt = '{"image": 5, "video": 1}'
    dtype = "bfloat16"
    # Share of the card vLLM may use (vLLM's default is 0.9). Lower it on a smaller card.
    gpu_memory_utilization = 0.9
    max_num_seqs = 0  # 0 = vLLM's default
    extra_args = ""  # appended to the serve command, space separated
    python = "python3"  # interpreter for the plugin's venv (>= 3.10)
    server_start_timeout_s = 1800
    default_grounding = "json_objects"
    default_max_tokens = 512

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"MOLMO3_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None:
            return default
        return type(default)(raw)

    def _install(self, cache: Path) -> Path:
        """A venv with the plugin at the pinned commit; it pulls vLLM 0.26.0 and vLLM-Omni 0.26.0."""
        venv = cache / f"venv-{self.plugin_commit[:12]}"
        marker = venv / ".ik-install-complete"
        if marker.is_file():
            return venv
        log = cache / "install.log"
        url = f"https://github.com/{self.plugin_repo}/archive/{self.plugin_commit}.tar.gz"
        steps = [
            [self.python, "-m", "venv", "--clear", str(venv)],
            [str(venv / "bin" / "python"), "-m", "pip", "install", "-q", "uv"],
            [str(venv / "bin" / "python"), "-m", "uv", "pip", "install", "--python", str(venv / "bin" / "python"),
             f"molmo3-vllm @ {url}", "huggingface_hub[hf_xet]"],
        ]
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        for cmd in steps:
            with log.open("ab") as fh:
                r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            if r.returncode != 0:
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
                raise RuntimeError(f"install step {cmd[:3]} failed ({r.returncode}):\n{tail}")
        marker.write_text("ok\n")
        return venv

    def _download(self, cache: Path) -> Path:
        from huggingface_hub import snapshot_download

        local = cache / f"weights-{self.hf_revision[:12]}"
        snapshot_download(self.hf_repo, revision=self.hf_revision, local_dir=str(local), max_workers=16)
        return local

    def setup(self, ctx: BackendContext) -> None:
        for key in ("plugin_commit", "hf_repo", "hf_revision", "max_model_len", "max_num_batched_tokens",
                    "limit_mm_per_prompt", "dtype", "gpu_memory_utilization", "max_num_seqs", "extra_args",
                    "python", "server_start_timeout_s", "default_grounding", "default_max_tokens"):
            setattr(self, key, self._setting(ctx, key))
        # Keep everything on the local disk: weights on a network volume load many times slower.
        cache = Path(os.environ.get("MOLMO3_CACHE_DIR", Path.home() / ".cache" / "molmo3-backend"))
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        self.timings: Dict[str, Any] = {}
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
        self.venv = self._install(cache)
        self.timings["install_s"] = round(time.time() - t0, 1)
        dl.join()
        if "download_error" in result:
            raise RuntimeError(f"weights download failed: {result['download_error']}")
        self.weights: Path = result["weights"]
        self.timings["download_s"] = result["download_s"]
        _log(f"venv in {self.timings['install_s']} s, weights in {self.timings['download_s']} s ({self.weights})")

        self.port = _free_port()
        cmd = [str(self.venv / "bin" / "vllm-omni"), "serve", str(self.weights), "--omni",
               "--served-model-name", "molmo3", "--dtype", self.dtype,
               "--max-model-len", str(self.max_model_len),
               "--max-num-batched-tokens", str(self.max_num_batched_tokens),
               "--limit-mm-per-prompt", self.limit_mm_per_prompt,
               "--gpu-memory-utilization", str(self.gpu_memory_utilization),
               "--host", "127.0.0.1", "--port", str(self.port)]
        if self.max_num_seqs:
            cmd += ["--max-num-seqs", str(self.max_num_seqs)]
        if self.extra_args:
            cmd += self.extra_args.split()
        self.log_path = cache / f"server-{self.port}.log"
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env["PATH"] = f"{self.venv / 'bin'}:{env.get('PATH', '')}"
        # vLLM's FlashInfer top-k/top-p sampler JIT-compiles CUDA code on first use; with the nvcc wheel
        # the venv pulls in, that build fails ("CUDA compiler and CUDA toolkit headers are incompatible")
        # and the engine dies before serving. vLLM's own PyTorch sampler needs no compiler.
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        _log("starting: " + " ".join(cmd))
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self.log_path.open("ab"), stderr=subprocess.STDOUT, env=env,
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
        self.peak_mib = 0
        threading.Thread(target=self._sample_gpu, daemon=True).start()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm-omni serve exited ({self.proc.returncode}):\n{self._log_tail()}")
            if time.time() - t0 > self.server_start_timeout_s:
                self.teardown()
                raise RuntimeError(f"vllm-omni serve not ready after {self.server_start_timeout_s} s:\n"
                                   f"{self._log_tail()}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(3)
        self.timings["server_start_s"] = round(time.time() - t0, 1)
        self.timings["gpu_used_mib_after_start"] = _gpu_used_mib()
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        _log(f"Molmo3 ready on 127.0.0.1:{self.port}: {self.timings}")

    def _sample_gpu(self) -> None:
        while True:
            used = _gpu_used_mib()
            if used is not None and used > self.peak_mib:
                self.peak_mib = used
            time.sleep(0.5)

    def _log_tail(self, n: int = 40) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except (OSError, AttributeError):
            return ""

    def teardown(self) -> None:
        """Stop the vLLM-Omni server and its engine processes (one process group)."""
        proc = getattr(self, "proc", None)
        if getattr(self, "_stopped", False) or proc is None:
            return
        self._stopped = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    # --------------------------------------------------------------- requests

    def _body(self, request: Dict[str, Any]) -> Dict[str, Any]:
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            raise InvalidInput("expected an OpenAI chat body with a non-empty 'messages' list")
        body: Dict[str, Any] = {k: v for k, v in request.items()
                                if k not in ("model", "stream", "stream_options", "grounding", "extra_body")}
        extra = request.get("extra_body") if isinstance(request.get("extra_body"), dict) else {}
        body.update({k: v for k, v in extra.items() if k != "grounding"})
        xargs = dict(body.get("vllm_xargs") or {})
        grounding = request.get("grounding") or extra.get("grounding") or xargs.get("grounding") \
            or self.default_grounding
        if grounding and grounding != "none":
            xargs["grounding"] = grounding
        else:
            xargs.pop("grounding", None)
        if xargs:
            body["vllm_xargs"] = xargs
        else:
            body.pop("vllm_xargs", None)
        body["model"] = "molmo3"
        body["stream"] = False
        if not body.get("max_tokens") and not body.get("max_completion_tokens"):
            body["max_tokens"] = self.default_max_tokens
        body.setdefault("temperature", 0)
        return body

    def _forward(self, request: Dict[str, Any]) -> Dict[str, Any]:
        body = self._body(request)
        t0 = time.time()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                out = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:1000]
            if 400 <= e.code < 500:
                raise InvalidInput(f"molmo3 server {e.code}: {detail}") from e
            raise RuntimeError(f"molmo3 server {e.code}: {detail}") from e
        out["server_s"] = round(time.time() - t0, 3)
        return out

    def process(self, job: Job) -> Result:
        """The platform's chat route sends the OpenAI body here; the answer goes back as the message content.

        With ``grounding: json_objects`` (the default) the output IS Molmo3's document (``text``,
        ``multi_modal``, ``type``), plus ``usage`` and ``timings``, so ``json.loads(message.content)``
        reads exactly what the plugin returns. In the other modes the output is ``text`` (the model's
        raw answer with location tokens) and, for ``grounding_tokens``, ``grounding``.
        """
        request = dict(job.input)
        if "messages" not in request:
            request["messages"] = job.messages()
        out = self._forward(request)
        message = out["choices"][0]["message"]
        content = message.get("content") or ""
        timings = {"server_s": out["server_s"], "gpu_used_mib_peak": self.peak_mib}
        try:
            document = json.loads(content)
        except (TypeError, ValueError):
            document = None
        if isinstance(document, dict) and "multi_modal" in document:
            result: Dict[str, Any] = dict(document)
        else:
            result = {"text": content, "type": "text"}
            if message.get("grounding") is not None:
                result["grounding"] = message["grounding"]
        result["usage"] = out.get("usage")
        result["finish_reason"] = out["choices"][0].get("finish_reason")
        result["timings"] = timings
        return Result(output=result)
