"""A custom backend for **OmniEVIE-4B**: multimodal multi-vector retrieval that points at the evidence.

OmniEVIE-4B (Tencent IMA Product Center and Tencent Youtu Lab, Apache-2.0)
is a 4.5B retrieval model built on Qwen3.5-4B. It turns a text, an image, a
document page or a whole video into **at most 128 vectors of 64 numbers**
(stored as int8, at most about 9.5 KB per record), and a question into one
vector per token. A three-stage index then scores records on the CPU. Because
every stored vector is a cluster of page patches or video frames, the best
matching cluster also says **where** the answer is: a box on the page or a
time span in the video.

This backend runs the authors' own ``omnievie`` package (pinned commit) on
the GPU for encoding and keeps an in-memory index on the worker so you can
index and search through one endpoint. The index lives in the backend
process: it is lost when the workload restarts, so keep the vectors the
``index`` action returns if you need them (the example's ``main.py`` saves
them and can rebuild the same index on your own CPU).

Contract (task type ``embedding``, so it sits behind ``/v1/embeddings``; the
manager forwards the caller's JSON in ``input.passthrough_body``). Every
request is a JSON object with an ``action``:

* ``index``: ``{"action": "index", "items": [{"id": "report.pdf#p12",
  "image": "<base64 jpg/png>"}, {"id": "clip.mp4", "video": "<base64 mp4>"},
  {"id": "notes", "text": "..."}]}``. Each item may use ``url`` instead of
  inline data (the worker downloads it). Optional ``return_vectors`` (default
  true) returns each record's int8 vectors as base64 ``[K, 64]``. The answer
  lists, per item, ``modality``, ``vectors`` (K), ``bytes``, ``seconds`` and,
  for video, ``duration``.
* ``search``: ``{"action": "search", "query": "question", "target": "image"
  | "video" | "text" | null, "top_k": 5, "localize": true}``. Optional
  ``query_image`` (base64) for an image (+ text) query. The answer has the
  ``hits`` (id, score, modality) and, with ``localize``, the evidence of the
  first ``localize_top`` hits: ``box`` (normalized x0, y0, x1, y1 on the
  page) or ``span_sec`` / ``peak_sec`` for a video. Timings:
  ``encode_query_seconds`` (GPU), ``search_ms`` (CPU, one thread) and
  ``localize_seconds``.
* ``localize``: ``{"action": "localize", "query": "...", "image": "<b64>"}``
  or ``"video": "<b64>"``: the box or the span on one document you pass.
* ``query_vectors``: the query's vectors (float, base64 ``[L, 64]``) and the
  learned gate weights, to search your own copy of the index.
* ``stats`` and ``reset``.

Inputs ride in the request body, and ``/v1/embeddings`` accepts bodies up to
2 MiB: keep a page image under about 1.4 MB and a clip under about 1.5 MB
(we sent 480 x 270 clips at 1 frame/s), or pass a ``url``.

Environment (through the workload's ``config.env``):

* ``OMNIEVIE_ATTN``: ``flash_attention_2`` (default, as the authors ship it)
  or ``sdpa`` (PyTorch attention, no flash-attn needed).
* ``OMNIEVIE_MAX_IMAGE_TOKENS``: visual token cap per page (default 4096).
* ``OMNIEVIE_VRAM_LIMIT_GIB``: hard cap on the GPU memory this process may
  allocate (``torch.cuda.set_per_process_memory_fraction``); how we emulated
  smaller cards.
* ``OMNIEVIE_VIDEO_FPS`` and ``OMNIEVIE_VIDEO_WINDOWS``: frames per second
  sampled for video localization and how many native-video windows they are
  split into (default 1.0 and 8; we measured 0.5 and 4 first and the peaks
  landed on the right moment less often).
* ``OMNIEVIE_BOX_MAX_AREA``: largest page area (fraction) a matched cluster
  may cover to count as a box (default 0.15). The authors' default is 0.05;
  on our text-heavy pages it returned no box for 8 of 14 questions.
* ``OMNIEVIE_WARMUP``: ``1`` (default) encodes a text and a small image in
  ``setup()`` so "ready" means loaded.

Needs ``ffmpeg`` and ``ffprobe`` for video (the authors' package calls them);
if the machine has none, the backend uses the static ffmpeg of
``imageio-ffmpeg`` (no ffprobe: the backend then probes durations itself).

Run it by hand (from this folder, with requirements installed)::

    python -m inferencekey.backend.serve --port 8099 \\
        --backend backend:OmniEVIEBackend

Attribution: OmniEVIE-4B by Tencent IMA Product Center and Tencent Youtu Lab,
Apache-2.0 (https://huggingface.co/tencent/OmniEVIE-4B,
https://github.com/Tencent/OmniEVIE, arXiv:2611.32203). Built on Qwen3.5-4B.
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
import urllib.request
from pathlib import Path

from inferencekey.backend import BackendContext, CustomBackend, Job, Result

try:  # newer SDKs answer 400 for bad client input
    from inferencekey.backend import InvalidInput
except ImportError:  # pragma: no cover - older SDK
    InvalidInput = ValueError

#: What this backend was tested with (2026-12-10).
MODEL_REPO = "tencent/OmniEVIE-4B"
MODEL_REVISION = "5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2"

_MAX_ITEMS = 16
_MAX_URL_BYTES = 200 * 2**20
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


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
        except FileNotFoundError:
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


def _ensure_ffmpeg() -> None:
    """The authors' media code calls ``ffmpeg``/``ffprobe`` by name; put a static ffmpeg on PATH if needed."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        bindir = Path(tempfile.gettempdir()) / "omnievie-bin"
        bindir.mkdir(exist_ok=True)
        link = bindir / "ffmpeg"
        if not link.exists():
            link.symlink_to(exe)
        os.environ["PATH"] = f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception as exc:  # pragma: no cover - best effort
        _log(f"omnievie: no ffmpeg available ({exc}); video input will fail")


def _decode_b64(raw) -> bytes:
    if not isinstance(raw, str) or not raw:
        raise InvalidInput("expected a base64 string")
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise InvalidInput(f"invalid base64: {exc}") from exc


def _fetch(url: str) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise InvalidInput("url must be http(s)")
    req = urllib.request.Request(url, headers={"User-Agent": "omnievie-backend/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read(_MAX_URL_BYTES + 1)
    if len(data) > _MAX_URL_BYTES:
        raise InvalidInput("url content is larger than 200 MiB")
    return data


class OmniEVIEBackend(CustomBackend):
    """OmniEVIE-4B: index and search text, images, document pages and video; returns where the match is."""

    name = "omnievie"
    version = "0.1.1"
    task_type = "embedding"
    requirements = "requirements.txt"
    requires_python = ">=3.10,<3.13"

    # ------------------------------------------------------------------ setup

    def setup(self, ctx: BackendContext) -> None:
        import torch
        from huggingface_hub import snapshot_download

        t0 = time.time()
        self.torch = torch
        self.lock = threading.Lock()
        if not torch.cuda.is_available():
            raise RuntimeError("OmniEVIE needs a CUDA GPU (BF16)")
        limit = float(os.environ.get("OMNIEVIE_VRAM_LIMIT_GIB") or 0)
        total = torch.cuda.mem_get_info(0)[1]
        if limit > 0:
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit * 2**30 / total), 0)
            _log(f"omnievie: GPU memory capped at {limit} GiB of {total / 2**30:.1f} GiB")
        self.video_fps = float(os.environ.get("OMNIEVIE_VIDEO_FPS") or 1.0)
        self.video_windows = int(os.environ.get("OMNIEVIE_VIDEO_WINDOWS") or 8)
        self.box_max_area = float(os.environ.get("OMNIEVIE_BOX_MAX_AREA") or 0.15)
        max_tokens = int(os.environ.get("OMNIEVIE_MAX_IMAGE_TOKENS") or 4096)
        attn = os.environ.get("OMNIEVIE_ATTN") or "flash_attention_2"
        if attn == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except Exception as exc:  # wrong wheel for this torch/CUDA: fall back, say so
                _log(f"omnievie: flash-attn unavailable ({exc}); falling back to sdpa")
                attn = "sdpa"
        self.attn = attn

        weights = os.environ.get("OMNIEVIE_WEIGHTS") or snapshot_download(MODEL_REPO, revision=MODEL_REVISION)
        t_download = time.time()

        from transformers.models.qwen3_5 import Qwen3_5Config

        from omnievie import OmniEVIE, QueryGate, ThreeStageIndex
        from omnievie.backbone import OmniEVIEBackbone
        from omnievie.processing import OmniEVIEProcessor

        # Same steps as OmniEVIE.from_pretrained, with the attention implementation selectable.
        config = Qwen3_5Config.from_pretrained(weights)
        backbone = OmniEVIEBackbone.from_pretrained(
            weights, config=config, dtype=torch.bfloat16, attn_implementation=attn
        ).eval()
        backbone.enable_bidirectional_attention()
        backbone.set_head_dim(64)
        backbone.to("cuda")
        self.model = OmniEVIE(backbone, OmniEVIEProcessor(weights, max_image_tokens=max_tokens), "cuda")
        self.gate = QueryGate.from_pretrained(weights)
        self.Index = ThreeStageIndex
        self.index = ThreeStageIndex()
        self.sources: dict = {}  # id -> ("image", tokens, grid) or ("video", path, duration)
        self.workdir = Path(tempfile.mkdtemp(prefix="omnievie-"))
        _ensure_ffmpeg()
        self.vram = _VramSampler()
        t_load = time.time()
        _log(
            f"omnievie: weights {t_download - t0:.1f}s, load {t_load - t_download:.1f}s, attn {attn}, "
            f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}, "
            f"weights in VRAM {torch.cuda.memory_allocated() / 2**20:.0f} MiB"
        )
        if (os.environ.get("OMNIEVIE_WARMUP") or "1") != "0":
            from PIL import Image

            warm = Image.new("RGB", (640, 480), (230, 230, 230))
            out = self._measure(lambda: (self.model.encode_text("warm up"), self.model.encode_image(warm)))
            _log(f"omnievie: warm-up text + 640x480 image {out['seconds']} s, card peak {out['vram_peak_mib']} MiB")
        _log(f"omnievie ready: setup {time.time() - t0:.1f}s")

    # -------------------------------------------------------------- helpers

    def _measure(self, fn) -> dict:
        torch = self.torch
        with self.lock:  # one call at a time on the card
            self.vram.reset()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            value = fn()
            torch.cuda.synchronize()
            seconds = time.time() - t0
            time.sleep(0.25)
        return {
            "value": value,
            "seconds": round(seconds, 3),
            "vram_peak_mib": self.vram.peak,
            "torch_peak_mib": torch.cuda.max_memory_allocated() // 2**20,
        }

    def _item_bytes(self, item: dict, key: str) -> bytes:
        if item.get(key):
            return _decode_b64(item[key])
        if item.get("url"):
            return _fetch(item["url"])
        raise InvalidInput(f"item needs '{key}' or 'url'")

    def _duration(self, path: Path) -> float:
        from omnievie import media

        if shutil.which("ffprobe"):
            return media.probe_duration(path)
        import imageio_ffmpeg

        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
        return float(seconds)

    def _video_frames(self, path: Path, duration: float, fps: float):
        """Frames sampled uniformly at ``fps`` (at least 4), for video localization."""
        from PIL import Image

        count = max(4, int(round(duration * fps)))
        out = self.workdir / f"frames-{time.time_ns()}"
        out.mkdir()
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={count / max(duration, 1e-3):.5f},scale='min(640,iw)':-2",
             "-frames:v", str(count), str(out / "f_%05d.jpg")],
            check=True,
        )
        frames = []
        for name in sorted(os.listdir(out)):
            with Image.open(out / name) as im:
                frames.append(im.convert("RGB"))
        shutil.rmtree(out, ignore_errors=True)
        return frames

    def _vectors_b64(self, vectors) -> str:
        torch = self.torch
        codes = torch.round(vectors.float() * 127.0).clamp(-127, 127).to(torch.int8).numpy()
        return base64.b64encode(codes.tobytes()).decode("ascii")

    # ---------------------------------------------------------------- process

    def process(self, job: Job) -> Result:
        body = job.input
        passthrough = job.input.get("passthrough_body")
        if isinstance(passthrough, dict) and passthrough:
            body = passthrough
        action = body.get("action") or ("embed" if body.get("input") is not None else None)
        handlers = {
            "index": self._index,
            "search": self._search,
            "localize": self._localize,
            "query_vectors": self._query_vectors,
            "embed": self._embed,
            "stats": lambda b: self._stats(),
            "reset": self._reset,
        }
        if action not in handlers:
            raise InvalidInput(f"unknown action {action!r}; use one of {sorted(handlers)}")
        return Result(handlers[action](body))

    def _stats(self) -> dict:
        counts: dict = {}
        for m in self.index.modalities:
            counts[m] = counts.get(m, 0) + 1
        vectors = sum(int(c.shape[0]) for c in self.index._codes)
        return {
            "records": len(self.index),
            "by_modality": counts,
            "vectors": vectors,
            "index_bytes": vectors * 64,
            "model": MODEL_REPO,
            "attn": self.attn,
        }

    def _reset(self, body: dict) -> dict:
        with self.lock:
            self.index = self.Index()
            self.sources = {}
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir.mkdir(parents=True, exist_ok=True)
        return {"reset": True}

    def _index(self, body: dict) -> dict:
        from PIL import Image

        items = body.get("items")
        if not isinstance(items, list) or not items:
            raise InvalidInput("'items' must be a non-empty list")
        if len(items) > _MAX_ITEMS:
            raise InvalidInput(f"at most {_MAX_ITEMS} items per request")
        store = body.get("store", True)
        return_vectors = body.get("return_vectors", True)
        results = []
        total = 0.0
        peak = torch_peak = 0
        for n, item in enumerate(items):
            if not isinstance(item, dict):
                raise InvalidInput("each item must be an object")
            doc_id = str(item.get("id") or f"doc-{len(self.index) + n}")
            if store and doc_id in self.index._position:
                raise InvalidInput(f"duplicate id {doc_id!r}; send 'reset' first or use a new id")
            info: dict = {"id": doc_id}
            if item.get("text") is not None:
                text = str(item["text"])
                out = self._measure(lambda: self.model.encode_text(text))
                vectors, modality = out["value"], "text"
            elif item.get("video") or (item.get("url") and Path(item["url"].split("?")[0]).suffix.lower() in _VIDEO_EXT):
                data = self._item_bytes(item, "video")
                path = self.workdir / f"v{len(self.sources)}-{n}.mp4"
                path.write_bytes(data)
                duration = self._duration(path)
                out = self._measure(lambda: self.model.encode_video(path))
                vectors, modality = out["value"], "video"
                info["duration"] = round(duration, 2)
                if store:
                    self.sources[doc_id] = ("video", path, duration)
            else:
                data = self._item_bytes(item, "image")
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        image = im.convert("RGB")
                except Exception as exc:
                    raise InvalidInput(f"{doc_id}: not an image ({exc})") from exc

                def run(img=image):
                    from omnievie import pooling

                    [(tokens, grid)] = self.model.image_tokens([img])
                    return tokens, grid, pooling.image(tokens, grid)

                out = self._measure(run)
                tokens, grid, vectors = out["value"]
                modality = "image"
                info["size"] = list(image.size)
                if store:  # keep the raw visual tokens: localization then needs no second GPU pass
                    self.sources[doc_id] = ("image", tokens.half(), grid)
            if store:
                self.index.add(doc_id, vectors, modality)
            info.update(modality=modality, vectors=int(vectors.shape[0]), bytes=int(vectors.shape[0]) * 64,
                        seconds=out["seconds"])
            if return_vectors:
                info["codes_b64"] = self._vectors_b64(vectors)
            total += out["seconds"]
            peak = max(peak, out["vram_peak_mib"])
            torch_peak = max(torch_peak, out["torch_peak_mib"])
            results.append(info)
        _log(f"omnievie: indexed {len(results)} item(s) in {total:.2f} s, card peak {peak} MiB, records {len(self.index)}")
        return {"object": "list", "data": results, "seconds": round(total, 3), "vram_peak_mib": peak,
                "torch_peak_mib": torch_peak, "records": len(self.index), "model": MODEL_REPO}

    def _encode_query(self, body: dict):
        text = body.get("query") or body.get("text") or ""
        target = body.get("target") or "image"
        image = None
        if body.get("query_image"):
            from PIL import Image

            with Image.open(io.BytesIO(_decode_b64(body["query_image"]))) as im:
                image = im.convert("RGB")
        if not text and image is None:
            raise InvalidInput("'query' (text) or 'query_image' is required")
        out = self._measure(lambda: self.model.encode_query(text=text or None, image=image, target=target))
        q = out["value"]
        weights = self.gate.weights(q.vectors, q.vision_mask, q.aug_mask, q.has_text)
        return q, weights, out

    def _query_vectors(self, body: dict) -> dict:
        import numpy as np

        q, weights, out = self._encode_query(body)
        return {
            "shape": list(q.vectors.shape),
            "vectors_b64": base64.b64encode(q.vectors.float().numpy().astype(np.float32).tobytes()).decode(),
            "weights": [round(float(w), 5) for w in weights],
            "aug_mask": [bool(v) for v in q.aug_mask],
            "seconds": out["seconds"],
        }

    def _localize_one(self, q, weights, kind: str, payload) -> dict:
        from omnievie import localize

        torch = self.torch
        if kind == "image":
            tokens, grid = payload
            loc = localize.localize_image(q.vectors, tokens.float(), grid, weights=weights, token_mask=~q.aug_mask,
                                          max_area_ratio=self.box_max_area)
            box = [round(v, 4) for v in loc.top_box] if loc.top_box else None
            heat = loc.heat_map
            cell = int(torch.argmax(heat)) if float(heat.max()) > 0 else None
            peak_cell = None
            if cell is not None:
                gh, gw = loc.grid_hw
                r, c = divmod(cell, gw)
                peak_cell = [round(c / gw, 4), round(r / gh, 4), round((c + 1) / gw, 4), round((r + 1) / gh, 4)]
            return {"box": box, "peak_cell": peak_cell, "grid_hw": list(loc.grid_hw)}
        path, duration = payload
        frames = self._video_frames(path, duration, self.video_fps)
        loc = self.model.localize_video(q, frames, duration, weights=weights, num_windows=self.video_windows)
        return {"span_sec": list(loc.span_sec), "peak_sec": loc.peak_sec, "duration": round(duration, 2),
                "frames": len(frames), "heat": [round(float(h), 3) for h in loc.heat]}

    def _search(self, body: dict) -> dict:
        torch = self.torch
        if not len(self.index):
            raise InvalidInput("the index is empty; send an 'index' request first")
        q, weights, enc = self._encode_query(body)
        target = body.get("target")
        top_k = int(body.get("top_k") or 5)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # the authors' latency figures are single-thread CPU
        try:
            t = time.perf_counter()
            hits = self.index.search(q.vectors, weights=weights, modality=target, topk=top_k)
            search_ms = (time.perf_counter() - t) * 1000
        finally:
            torch.set_num_threads(threads)
        out_hits = []
        t_loc = time.time()
        n_loc = int(body.get("localize_top") or 1) if body.get("localize", True) else 0
        peak = enc["vram_peak_mib"]
        for rank, (doc_id, score) in enumerate(hits):
            hit = {"rank": rank + 1, "id": doc_id, "score": round(score, 3),
                   "modality": self.index.modalities[self.index._position[doc_id]]}
            src = self.sources.get(doc_id)
            if rank < n_loc and src is not None:
                if src[0] == "image":
                    hit.update(self._localize_one(q, weights, "image", (src[1], src[2])))
                else:
                    m = self._measure(lambda s=src: self._localize_one(q, weights, "video", (s[1], s[2])))
                    peak = max(peak, m["vram_peak_mib"])
                    hit.update(m["value"])
            out_hits.append(hit)
        return {
            "object": "search",
            "query": body.get("query") or body.get("text") or "",
            "target": target,
            "hits": out_hits,
            "records": len(self.index),
            "encode_query_seconds": enc["seconds"],
            "search_ms": round(search_ms, 2),
            "localize_seconds": round(time.time() - t_loc, 3),
            "vram_peak_mib": peak,
            "model": MODEL_REPO,
        }

    def _localize(self, body: dict) -> dict:
        from PIL import Image

        q, weights, enc = self._encode_query(body)
        if body.get("video"):
            path = self.workdir / f"loc-{time.time_ns()}.mp4"
            path.write_bytes(_decode_b64(body["video"]))
            m = self._measure(lambda: self._localize_one(q, weights, "video", (path, self._duration(path))))
            path.unlink(missing_ok=True)
        else:
            raw = self._item_bytes(body, "image")
            with Image.open(io.BytesIO(raw)) as im:
                image = im.convert("RGB")
            m = self._measure(lambda: self._localize_one(q, weights, "image", self.model.image_tokens([image])[0]))
        return {"object": "localization", **m["value"], "seconds": round(enc["seconds"] + m["seconds"], 3),
                "vram_peak_mib": max(enc["vram_peak_mib"], m["vram_peak_mib"]), "model": MODEL_REPO}

    def _embed(self, body: dict) -> dict:
        """OpenAI-style ``{"input": [...]}``: one multi-vector embedding (list of 64-d vectors) per text."""
        texts = body.get("input")
        texts = [texts] if isinstance(texts, str) else texts
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise InvalidInput("'input' must be a string or a list of strings")
        out = self._measure(lambda: [self.model.encode_text(t) for t in texts])
        data = [{"object": "embedding", "index": i, "embedding": [[round(float(x), 5) for x in row] for row in v]}
                for i, v in enumerate(out["value"])]
        return {"object": "list", "data": data, "model": MODEL_REPO, "seconds": out["seconds"],
                "usage": {"prompt_tokens": 0, "total_tokens": 0}}
