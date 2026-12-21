"""Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B) on one Hopper or Blackwell GPU, as an InferenceKey custom backend.

Mistral 5 Nano Preview is a multimodal mixture of experts from Mistral: 95.2B
parameters in total, 6.7B active per token, a 1M-token context, text and image
in, text out, tool calling and a per-request reasoning effort (low, high, max).
The official checkpoint ships the routed experts in MXFP4 and the rest in MXFP8
(63.3 GB of weights), with a 3-token multi-token-prediction (MTP) drafter
inside. Mistral's own vLLM fork is the reference way to serve it; stock vLLM
does not know the architecture yet, so no built-in backend can run it. This
backend runs the fork next to it and forwards OpenAI chat to it.

``setup()`` (once per process)
    1. downloads the weights at a pinned Hugging Face revision to the local
       disk and, in parallel, builds a separate Python venv with the fork
       installed the way its README says for Hopper: precompiled CUDA kernels
       from the upstream vLLM wheel (``VLLM_USE_PRECOMPILED=1`` at a pinned
       wheel commit), so nothing is compiled on the GPU machine,
    2. starts ``vllm serve`` on a loopback port with the authors' flags
       (Mistral tokenizer, config and loader, MTP with 3 tokens, Mistral
       reasoning and tool parsers) and waits for ``/health``,
    3. sends one short warm-up request.

``chat()`` / ``chat_stream()`` (per request)
    forward the OpenAI body to the fork's ``/v1/chat/completions``: messages
    (images as ``image_url`` parts), tools, ``reasoning_effort`` (low, high,
    max), ``max_tokens`` and sampling. Fields the platform carries in
    ``extra_body`` (``reasoning_effort``, ``min_p``...) are lifted to the top
    level. Mistral's recommended sampling (temperature 1.0, top_p 1.0,
    min_p 0.005) is applied when the request does not set it. The answer comes
    back as the fork writes it: the reasoning in ``message.reasoning`` and the
    answer in ``message.content``.

``process(job)``
    the same chat for the jobs API; ``{"facts": true}`` returns the setup
    timings and what vLLM printed about memory instead.

Settings are class attributes; override them with ``NANO_*`` environment
variables or the workload config (keys in lower case). ``max_model_len``
(65536 here, 1048576 is the model's maximum), ``gpu_memory_utilization``,
``mtp_tokens`` (0 turns MTP off) and ``max_num_seqs`` are the knobs that decide
how much GPU memory it takes and how many requests it serves at once.

License: the weights are under the Mistral 5 Ecosystem Open-Weight License (a
modified MIT): free for commercial use, but running it as a model-as-a-service
business, or any use by a group with more than 1 billion USD of yearly
revenue, needs a separate agreement with Mistral. Read LICENSE.md in the model
repository before you serve it to third parties.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from inferencekey.backend import BackendContext, CustomBackend, InvalidInput, Job, Result

FORK_URL = "https://github.com/mistral/Mistral5-NemoChonk-Preview.git"
FORK_TARBALL = "https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/{commit}"
SERVED_NAME = "mistral-5-nano"
# Request fields the fork understands besides the OpenAI ones.
_LIFT = ("reasoning_effort", "min_p", "top_k", "repetition_penalty", "chat_template_kwargs", "skip_special_tokens",
         "include_stop_str_in_output", "min_tokens", "guided_json", "structured_outputs")


def _log(msg: str) -> None:
    print(f"[mistral5-nano-backend] {msg}", file=sys.stderr, flush=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gpu_used_mib() -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


class Mistral5NanoBackend(CustomBackend):
    name = "mistral-5-nano-vllm-fork"
    version = "0.1.0"
    task_type = "text2text"
    description = "Mistral 5 Nano Preview (95B-A7B, MXFP4) on Mistral's vLLM fork, one H100/H200/B200"

    # Weights (official MXFP4 checkpoint, 63.3 GB).
    hf_repo = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    hf_revision = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
    # Runtime: Mistral's vLLM fork with the precompiled kernels of the upstream vLLM commit it is based on.
    fork_commit = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
    wheel_commit = "5443de9e975463966b139b7d0432f074b3f0cfc2"
    cuda_variant = "13.2"  # wheels.vllm.ai only publishes the cu132 build of that commit
    torch_spec = "torch==2.14.0"
    server_python = "3.12"
    # Server.
    max_model_len = 65536
    gpu_memory_utilization = 0.92
    mtp_tokens = 3
    max_num_seqs = 0  # 0 = vLLM's default
    kv_cache_dtype = ""  # "" = the fork's default (fp8_ds_mla)
    extra_args = ""
    server_start_timeout_s = 1500
    request_timeout_s = 900
    # Request defaults (the caller can override them per request).
    default_reasoning_effort = "high"  # the model card's default; the server alone would use "low"
    default_min_p = 0.005

    # ------------------------------------------------------------------ setup

    def _setting(self, ctx: BackendContext, key: str) -> Any:
        default = getattr(self, key)
        raw = os.environ.get(f"NANO_{key.upper()}")
        if raw is None:
            raw = (ctx.config or {}).get(key)
        if raw is None or raw == "":
            return default
        return type(default)(raw)

    def _uv(self) -> List[str]:
        here = Path(sys.executable).parent / "uv"
        if here.is_file():
            return [str(here)]
        found = shutil.which("uv")
        if found:
            return [found]
        return [sys.executable, "-m", "uv"]

    def _run(self, cmd: List[str], log: Path, env: Dict[str, str], cwd: Optional[Path] = None) -> None:
        with log.open("ab") as out:
            out.write(("\n$ " + " ".join(cmd) + "\n").encode())
            out.flush()
            r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=cwd)
        if r.returncode != 0:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(f"install step failed ({r.returncode}): {' '.join(cmd[:4])}\n{tail}")

    def _fetch_fork(self, cache: Path, log: Path, env: Dict[str, str]) -> Path:
        src = cache / f"fork-{self.fork_commit[:12]}"
        if (src / "setup.py").is_file():
            return src
        shutil.rmtree(src, ignore_errors=True)
        if shutil.which("git"):
            src.mkdir(parents=True)
            for cmd in (["git", "init", "-q"], ["git", "remote", "add", "origin", FORK_URL],
                        ["git", "fetch", "-q", "--depth", "1", "origin", self.fork_commit],
                        ["git", "checkout", "-q", "FETCH_HEAD"]):
                self._run(cmd, log, env, cwd=src)
            return src
        # No git on the machine: the tarball, with the version setuptools-scm cannot read from git.
        import tarfile

        tmp = cache / "fork.tar.gz"
        with urllib.request.urlopen(FORK_TARBALL.format(commit=self.fork_commit), timeout=120) as r, \
                tmp.open("wb") as f:
            shutil.copyfileobj(r, f, length=8 << 20)
        with tarfile.open(tmp) as tf:
            tf.extractall(cache)
        tmp.unlink()
        (cache / f"Mistral5-NemoChonk-Preview-{self.fork_commit}").rename(src)
        env["SETUPTOOLS_SCM_PRETEND_VERSION"] = "0.35.0"
        return src

    def _install_server(self, cache: Path) -> Path:
        key = f"{self.fork_commit}|{self.wheel_commit}|{self.torch_spec}|{self.server_python}|runai"
        venv = cache / f"server-venv-{hashlib.sha256(key.encode()).hexdigest()[:10]}"
        marker = venv / ".ik-install-complete"
        if marker.is_file():
            return venv
        log = cache / "server-install.log"
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env.setdefault("UV_HTTP_TIMEOUT", "300")
        t = time.time()
        src = self._fetch_fork(cache, log, env)
        self.timings["fork_fetch_s"] = round(time.time() - t, 1)
        py = str(venv / "bin" / "python")
        t = time.time()
        self._run(self._uv() + ["venv", "-q", "--clear", "--python", self.server_python, str(venv)], log, env)
        # setup.py imports torch, so the build tools and torch go in first (--no-build-isolation below).
        self._run(self._uv() + ["pip", "install", "--python", py, self.torch_spec, "setuptools>=78.1.1,<81.0.0",
                                "setuptools-rust>=1.9.0,<1.14", "setuptools-scm>=8", "packaging>=24.2", "wheel",
                                "jinja2", "cmake>=3.26.1", "ninja"], log, env)
        self.timings["torch_install_s"] = round(time.time() - t, 1)
        t = time.time()
        env_fork = dict(env, VLLM_USE_PRECOMPILED="1", VLLM_PRECOMPILED_WHEEL_COMMIT=self.wheel_commit,
                        VLLM_MAIN_CUDA_VERSION=self.cuda_variant)
        # The [runai] extra is needed even on one GPU: the fork imports runai_model_streamer while it loads
        # the model, whatever --load-format says (without it: ModuleNotFoundError at startup).
        self._run(self._uv() + ["pip", "install", "--python", py, "--no-build-isolation", "-e", f"{src}[runai]"],
                  log, env_fork, cwd=src)
        self.timings["fork_install_s"] = round(time.time() - t, 1)
        marker.write_text("ok\n")
        return venv

    def _download(self, cache: Path) -> Path:
        from huggingface_hub import snapshot_download

        local = cache / f"weights-{self.hf_revision[:12]}"
        snapshot_download(self.hf_repo, revision=self.hf_revision, local_dir=str(local), max_workers=32,
                          allow_patterns=["consolidated*", "params.json", "tekken.json"])
        return local

    def _sample_gpu(self) -> None:
        while True:
            used = _gpu_used_mib()
            if used is not None and used > self.peak_mib:
                self.peak_mib = used
            time.sleep(0.5)

    def setup(self, ctx: BackendContext) -> None:
        for key in ("hf_repo", "hf_revision", "fork_commit", "wheel_commit", "cuda_variant", "torch_spec",
                    "server_python", "max_model_len", "gpu_memory_utilization", "mtp_tokens", "max_num_seqs",
                    "kv_cache_dtype", "extra_args", "server_start_timeout_s", "request_timeout_s",
                    "default_reasoning_effort", "default_min_p"):
            setattr(self, key, self._setting(ctx, key))
        # Keep everything on the local disk: weights on a network volume load many times slower.
        cache = Path(os.environ.get("NANO_CACHE_DIR", Path.home() / ".cache" / "mistral5-nano-backend"))
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        self.timings: Dict[str, Any] = {}
        self.peak_mib = 0
        threading.Thread(target=self._sample_gpu, daemon=True).start()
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
        venv = self._install_server(cache)
        self.timings["server_venv_s"] = round(time.time() - t0, 1)
        _log(f"server venv ready in {self.timings['server_venv_s']} s ({venv})")
        dl.join()
        if "download_error" in result:
            raise RuntimeError(f"weights download failed: {result['download_error']}")
        self.weights: Path = result["weights"]
        self.timings["download_s"] = result["download_s"]
        _log(f"weights in {self.timings['download_s']} s ({self.weights})")

        self.port = _free_port()
        self.server_log = cache / f"server_{self.port}.log"
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env["PATH"] = f"{venv / 'bin'}:{env.get('PATH', '')}"
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        cmd = [str(venv / "bin" / "vllm"), "serve", str(self.weights), "--served-model-name", SERVED_NAME,
               "--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
               "--reasoning-parser", "mistral", "--tool-call-parser", "mistral", "--enable-auto-tool-choice",
               "--max-model-len", str(self.max_model_len),
               "--gpu-memory-utilization", str(self.gpu_memory_utilization),
               "--host", "127.0.0.1", "--port", str(self.port)]
        if int(self.mtp_tokens) > 0:
            cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": int(self.mtp_tokens)})]
        if int(self.max_num_seqs) > 0:
            cmd += ["--max-num-seqs", str(self.max_num_seqs)]
        if self.kv_cache_dtype:
            cmd += ["--kv-cache-dtype", self.kv_cache_dtype]
        if self.extra_args:
            cmd += self.extra_args.split()
        _log("starting " + " ".join(cmd))
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self.server_log.open("ab"), stderr=subprocess.STDOUT, env=env,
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
        deadline = time.time() + float(self.server_start_timeout_s)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited ({self.proc.returncode}):\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except Exception:  # noqa: BLE001
                pass
            if time.time() > deadline:
                raise RuntimeError(f"vllm serve not healthy after {self.server_start_timeout_s} s:\n{self._log_tail()}")
            time.sleep(2)
        self.timings["server_start_s"] = round(time.time() - t0, 1)
        self.timings.update(self._server_facts())
        t0 = time.time()
        self.chat({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16,
                   "reasoning_effort": "low"})
        self.timings["warmup_s"] = round(time.time() - t0, 1)
        self.timings["gpu_used_mib_after_setup"] = _gpu_used_mib()
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        _log(f"Mistral 5 Nano ready on 127.0.0.1:{self.port}: {json.dumps(self.timings)}")

    def _log_tail(self, n: int = 40) -> str:
        if not getattr(self, "server_log", None) or not self.server_log.is_file():
            return ""
        return "\n".join(self.server_log.read_text(errors="replace").splitlines()[-n:])

    def _server_facts(self) -> Dict[str, Any]:
        """What vLLM printed while loading: weights, KV cache, CUDA graphs, kernels."""
        text = self.server_log.read_text(errors="replace") if self.server_log.is_file() else ""
        facts: Dict[str, Any] = {}
        patterns = {
            "vllm_model_loading_gib": r"Model loading took ([0-9.]+) GiB",
            "vllm_loading_weights_s": r"Loading weights took ([0-9.]+) seconds",
            "vllm_torch_compile_s": r"torch.compile takes ([0-9.]+) s in total",
            "vllm_kv_cache_tokens": r"GPU KV cache size: ([0-9,]+) tokens",
            "vllm_max_concurrency": r"Maximum concurrency for [0-9,]+ tokens per request: ([0-9.]+)x",
            "vllm_available_kv_gib": r"Available KV cache memory: ([0-9.]+) GiB",
            "vllm_init_engine_s": r"init engine \(profile, create kv cache, warmup model\) took ([0-9.]+) seconds",
        }
        for key, pat in patterns.items():
            m = re.findall(pat, text)
            if m:
                v = m[-1].replace(",", "")
                facts[key] = float(v) if "." in v else int(v)
        m = re.findall(r"Graph capturing finished in ([0-9.]+) secs?, took ([0-9.\-]+) GiB", text)
        if m:
            facts["vllm_graph_capture_s"], facts["vllm_graph_capture_gib"] = float(m[-1][0]), float(m[-1][1])
        for pat in (r"[^\n]*quantization[^\n]*mxfp4[^\n]*", r"[^\n]*(?:Humming|humming)[^\n]*",
                    r"[^\n]*SPARSE_MQA[^\n]*", r"[^\n]*[Ss]peculative[^\n]*mtp[^\n]*"):
            m = re.findall(pat, text)
            if m:
                facts.setdefault("vllm_log_lines", []).append(m[0].strip()[-300:])
        return facts

    def teardown(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------------- chat

    def _body(self, request: Dict[str, Any], stream: bool) -> Dict[str, Any]:
        body = {k: v for k, v in request.items() if k not in ("extra_body", "model")}
        extra = request.get("extra_body")
        if isinstance(extra, dict):
            for k, v in extra.items():
                body.setdefault(k, v)
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            prompt = body.pop("prompt", None)
            if not isinstance(prompt, str) or not prompt:
                raise InvalidInput("expected 'messages' (OpenAI chat) or 'prompt'")
            body["messages"] = [{"role": "user", "content": prompt}]
        body = {k: v for k, v in body.items() if k not in ("facts",)}
        body["model"] = SERVED_NAME
        body["stream"] = stream
        body.setdefault("temperature", 1.0)
        body.setdefault("top_p", 1.0)
        body.setdefault("min_p", float(self.default_min_p))
        if self.default_reasoning_effort:
            body.setdefault("reasoning_effort", self.default_reasoning_effort)
        if stream:
            body.setdefault("stream_options", {"include_usage": True})
        return body

    def _post(self, body: Dict[str, Any]):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            return urllib.request.urlopen(req, timeout=float(self.request_timeout_s))
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:800]
            if 400 <= e.code < 500:
                raise InvalidInput(f"vLLM {e.code}: {detail}") from e
            raise RuntimeError(f"vLLM {e.code}: {detail}") from e

    def chat(self, request: Dict[str, Any]) -> Dict[str, Any]:
        with self._post(self._body(request, stream=False)) as resp:
            return json.loads(resp.read())

    def chat_stream(self, request: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        resp = self._post(self._body(request, stream=True))
        try:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
                yield json.loads(payload)
        finally:
            resp.close()  # a client that left closes the connection, and vLLM aborts the request

    def process(self, job: Job) -> Result:
        inp = job.input or {}
        if inp.get("facts"):
            return Result(output={"timings": self.timings, "gpu_peak_mib": self.peak_mib,
                                  "gpu_used_mib": _gpu_used_mib(), "facts": self._server_facts()})
        resp = self.chat(inp)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        out: Dict[str, Any] = {"text": msg.get("content") or "", "reasoning": msg.get("reasoning") or "",
                               "finish_reason": choice.get("finish_reason"), "usage": resp.get("usage")}
        if msg.get("tool_calls"):
            out["tool_calls"] = msg["tool_calls"]
        return Result(output=out)
