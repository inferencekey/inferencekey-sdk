"""Haru-122B-A10B-Preview GGUF (higurashi) on a 24 GB GPU, experts in host memory, as an InferenceKey custom backend.

The smaller-card path of the same model: the authors' ``haru_llama`` runs the
language model in llama.cpp from ``Haru-122B-A10B-Preview-GGUF`` with most of
the 256 routed experts in host memory (computed on the CPU) and everything else
(attention, linear attention, shared experts, embeddings, audio side) on the
GPU. The authors tested it on an RTX 4090 (24 GB) with 64 GB of RAM. The
``IQ2_S-IQ4_XS`` build (52 GB, quantization-aware trained) needs about 14 GiB of
GPU memory and 40 GiB of experts in RAM; ``NVFP4`` (77 GB) about 20 GiB and 57 GiB.

``setup()`` (once per process)
    downloads the chosen GGUF folder at a pinned revision (plus the shared
    config, tokenizer and codec), builds the authors' patched llama.cpp
    library with CUDA for this GPU (``python -m haru_llama.build``: router-bias
    patch; needs git, CMake, a C++ compiler and nvcc, the latter on NVIDIA's
    CUDA images), loads the model and runs a short warm-up session.

``process(job)``
    the same request and result shapes as ``backend.py`` (one recorded caller
    clip played frame by frame into the authors' ``DuplexSession``), one
    conversation at a time (``concurrent`` must be 1).

Settings (``HARU_*`` variables or workload config): ``quant``
(``IQ2_S-IQ4_XS`` default, or ``NVFP4``), ``gpu_expert_layers`` (default 3),
``threads`` (CPU threads for the experts; 0 = the CPUs this container may use),
``context`` (positions per conversation, default 32768).
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from inferencekey.backend import BackendContext, InvalidInput, Job, Result

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend import (  # noqa: E402
    FRAME, FRAME_S, RATE, Haru122BDuplexBackend, _encode, _frame_db, _gpu_used_mib, _log, _voiced_end,
)


def _container_cpus() -> int:
    """CPUs this container may use: the cgroup quota when set (pods see all host CPUs).

    Too many threads for the experts is the worst case: on a pod that shows 48 host CPUs but may use
    about 10, 48 threads made a frame take 170 ms instead of well under 133."""
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if period_file is None:
                quota, period = Path(quota_file).read_text().split()[:2]
            else:
                quota, period = Path(quota_file).read_text().strip(), Path(period_file).read_text().strip()
            if quota not in ("max", "-1"):
                return max(1, min(len(os.sched_getaffinity(0)), int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
    return len(os.sched_getaffinity(0))


class Haru122BGgufBackend(Haru122BDuplexBackend):
    name = "haru-122b-gguf-full-duplex"
    version = "0.1.0"
    description = "Haru-122B-A10B-Preview GGUF (Apache-2.0): full-duplex speech on a 24 GB GPU, experts in RAM"

    hf_repo = "higurashi-ai/Haru-122B-A10B-Preview-GGUF"
    hf_revision = "97aac210069b78574ab89e7be5c2f31525f4274b"
    quant = "IQ2_S-IQ4_XS"
    gpu_expert_layers = 3
    threads = 0
    context = 32768
    codec_backend = "auto"

    def setup(self, ctx: BackendContext) -> None:
        for key in ("hf_repo", "hf_revision", "quant", "gpu_expert_layers", "threads", "context", "codec_backend",
                    "max_input_seconds"):
            setattr(self, key, self._setting(ctx, key))
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        import torch
        from huggingface_hub import snapshot_download

        if not torch.cuda.is_available():
            raise RuntimeError("haru_llama needs a CUDA GPU (about 14 GiB for IQ2_S-IQ4_XS)")
        self.timings: Dict[str, Any] = {}
        self.peak_mib = 0
        threading.Thread(target=self._sample_gpu, daemon=True).start()
        t_setup = time.time()
        cache = Path(os.environ.get("HARU_CACHE_DIR", Path.home() / ".cache" / "haru122b-gguf-backend"))
        cache.mkdir(parents=True, exist_ok=True)

        result: Dict[str, Any] = {}

        def download() -> None:
            t = time.time()
            try:
                result["path"] = Path(snapshot_download(
                    self.hf_repo, revision=self.hf_revision, local_dir=str(cache / f"gguf-{self.hf_revision[:12]}"),
                    max_workers=32, allow_patterns=[f"{self.quant}/*", "config.json", "tokenizer.json",
                                                    "tokenizer_config.json", "codec.safetensors"]))
            except Exception as e:  # noqa: BLE001
                result["error"] = e
            result["download_s"] = round(time.time() - t, 1)

        dl = threading.Thread(target=download, daemon=True)
        dl.start()
        # The authors' build: llama.cpp at their pinned commit + router-bias patch, CUDA for this GPU only.
        home = cache / "haru_llama"
        library = home / "libharu_llama.so"
        t = time.time()
        if not library.is_file():
            major, minor = torch.cuda.get_device_capability(0)
            env = {**os.environ, "PATH": f"{Path(sys.executable).parent}:/usr/local/cuda/bin:{os.environ.get('PATH', '')}"}
            log = cache / "build.log"
            with log.open("ab") as out:
                r = subprocess.run([sys.executable, "-m", "haru_llama.build", "--home", str(home),
                                    "--cuda-architectures", f"{major}{minor}", "--jobs", str(_container_cpus())],
                                   stdout=out, stderr=subprocess.STDOUT, env=env)
            if r.returncode != 0:
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
                raise RuntimeError(f"haru_llama.build failed ({r.returncode}):\n{tail}")
        os.environ["HARU_LLAMA_LIB"] = str(library)
        self.timings["llama_build_s"] = round(time.time() - t, 1)
        dl.join()
        if "error" in result:
            raise RuntimeError(f"weights download failed: {result['error']}")
        self.timings["download_s"] = result["download_s"]

        from haru import __version__ as haru_version
        from haru.prompt import card_templates
        from haru_llama import load_model

        self.haru_version = haru_version
        self.threads = int(self.threads) or _container_cpus()
        t = time.time()
        self.model = load_model(gguf=str(result["path"]), quant=self.quant, threads=self.threads,
                                context=int(self.context), gpu_expert_layers=int(self.gpu_expert_layers))
        torch.cuda.synchronize()
        self.timings["load_s"] = round(time.time() - t, 1)
        self.templates = card_templates()["templates"]
        self.server_config = {"max_sessions": 1, "quant": self.quant, "gpu_expert_layers": self.gpu_expert_layers,
                              "threads": self.threads, "context": self.context}
        self.voices = {}
        self.lock = threading.Lock()
        t = time.time()
        warm = self._converse_one({"card": "Warm-up.", "reference": None, "speech": np.zeros(RATE, np.float32),
                                   "tail_seconds": 2.0, "pace": "offline", "seed": 0})
        self.timings["warmup_s"] = round(time.time() - t, 1)
        self.timings["warmup_frame_ms_median"] = warm["timings"]["frame_ms_median"]
        self.timings["torch_peak_reserved_mib"] = int(torch.cuda.max_memory_reserved() / 2**20)
        self.timings["gpu_used_mib_after_setup"] = _gpu_used_mib()
        self.timings["setup_s"] = round(time.time() - t_setup, 1)
        _log(f"Haru-122B GGUF {self.quant} ready ({self.server_config}): {self.timings}")

    def _converse_one(self, f: Dict[str, Any]) -> Dict[str, Any]:
        """One conversation with the authors' ``DuplexSession`` (as the Haru-4B example)."""
        from haru.session import DuplexConfig, DuplexSession

        speech = f["speech"]
        caller = np.concatenate([speech, np.zeros(int(f["tail_seconds"] * RATE), dtype=np.float32)])
        count = max(1, -(-len(caller) // FRAME))
        caller = np.pad(caller, (0, count * FRAME - len(caller)))
        cfg = DuplexConfig(
            guidance_scale=float(f.get("guidance_scale", 1.5)), temperature=float(f.get("temperature", 0.7)),
            top_k=int(f.get("top_k", 25)), eop_bias=float(f.get("eop_bias", 0.0)),
            speak_first=bool(f.get("speak_first", False)),
            seed=None if f.get("seed") is None else int(f["seed"]), max_frames=count + 1,
            **({} if self.codec_backend == "auto" else {"codec_backend": self.codec_backend}),
        )
        ref = f.get("reference")
        if ref is not None:
            from haru.audio import prepare_reference

            ref = np.asarray(prepare_reference(ref), dtype=np.float32)
        session = DuplexSession(self.model, f["card"], ref, cfg)
        t0 = time.perf_counter()
        frames = [session.start()]
        prompt_s = time.perf_counter() - t0
        late = 0
        t_line = time.perf_counter()
        for k in range(count - 1):
            frames.append(session.step(caller[k * FRAME:(k + 1) * FRAME]))
            if f["pace"] == "realtime":
                due = t_line + (k + 1) * FRAME_S
                now = time.perf_counter()
                if now > due:
                    late += 1
                else:
                    time.sleep(due - now)
        compute = np.array([fr.seconds for fr in frames[1:]]) * 1000 if len(frames) > 1 else np.zeros(1)
        reply = np.concatenate([fr.audio for fr in frames]).astype(np.float32)
        words = [{"t": round(fr.index * FRAME_S, 3), "text": fr.text} for fr in frames if fr.text]
        text = "".join(fr.text for fr in frames).strip()
        voiced_end = _voiced_end(speech)
        talking = _frame_db(reply) > -45.0
        first_after = None
        if voiced_end is not None:
            idx = [i for i in np.nonzero(talking)[0] if i * FRAME_S >= voiced_end - 1e-6]
            first_after = round(float(idx[0]) * FRAME_S - voiced_end, 3) if idx else None
        caller_db = _frame_db(caller)
        overlap = float(np.sum(talking[: len(caller_db)] & (caller_db[: len(talking)] > -40.0)) * FRAME_S)
        return {
            "reply": reply,
            "conversation": np.stack([caller, np.pad(reply, (0, max(0, len(caller) - len(reply))))[: len(caller)]],
                                     axis=1),
            "text": text, "words": words,
            "timings": {
                "prompt_s": round(prompt_s, 3), "frames": len(frames),
                "frame_ms_median": round(float(np.median(compute)), 2),
                "frame_ms_p95": round(float(np.percentile(compute, 95)), 2),
                "frame_ms_max": round(float(np.max(compute)), 2),
                "realtime_factor": round(FRAME_S * 1000 / float(np.median(compute)), 2),
                "frames_over_133ms": int(np.sum(compute > FRAME_S * 1000)),
                "late_frames_realtime": late if f["pace"] == "realtime" else None,
                "caller_voiced_end_s": None if voiced_end is None else round(voiced_end, 3),
                "model_starts_after_caller_s": first_after,
                "model_talks_while_caller_talks_s": round(overlap, 2),
                "model_voiced_s": round(float(np.sum(talking) * FRAME_S), 2),
                "seed": f.get("seed"),
            },
        }

    async def _converse(self, f: Dict[str, Any]) -> List[Dict[str, Any]]:
        with self.lock:
            return [self._converse_one(f)]

    def teardown(self) -> None:
        pass
