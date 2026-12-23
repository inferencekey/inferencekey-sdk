<!-- README for inferencekey/inferencekey-sdk. Kept in manual sync with the docs
     site (docs/ → docs.inferencekey.com) and the product landing (crates/landing).
     Each section deep-links to its canonical docs page so the two never drift. -->

<p align="center">
  <a href="https://docs.inferencekey.com">
    <img src="./assets/banner.jpg" alt="InferenceKey SDK — Workloads in code. Endpoints in minutes." width="100%">
  </a>
</p>

<h1 align="center">InferenceKey SDK</h1>

<p align="center">
  <strong>Workloads in code. Endpoints in minutes.</strong><br>
  Declare an AI workload, call <code>ensure()</code>, and get back an
  OpenAI-compatible endpoint you can hit right away.<br>
  One Rust core. Native Python &amp; TypeScript packages.
</p>

<p align="center">
  <a href="https://docs.inferencekey.com"><img alt="Docs" src="https://img.shields.io/badge/docs-docs.inferencekey.com-1fd4c8?style=for-the-badge&labelColor=07090b"></a>
  <a href="https://cloud.inferencekey.com"><img alt="Open dashboard" src="https://img.shields.io/badge/dashboard-open%20cloud%20%E2%86%92-1fd4c8?style=for-the-badge&labelColor=07090b"></a>
  <a href="./LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1fd4c8?style=for-the-badge&labelColor=07090b"></a>
</p>

<p align="center">
  <img alt="Python — shipping" src="https://img.shields.io/badge/Python-shipping-1fd4c8?logo=python&logoColor=white&labelColor=07090b">
  <img alt="TypeScript — shipping" src="https://img.shields.io/badge/TypeScript-shipping-1fd4c8?logo=typescript&logoColor=white&labelColor=07090b">
  <img alt="Go — coming soon" src="https://img.shields.io/badge/Go-coming%20soon-5b6b6a?logo=go&logoColor=white&labelColor=07090b">
  <img alt="Java — coming soon" src="https://img.shields.io/badge/Java-coming%20soon-5b6b6a?logo=openjdk&logoColor=white&labelColor=07090b">
</p>

> **Status: early development.** A single Rust **core** plus a stable **C ABI** and
> thin **native bindings** per language. Python and TypeScript ship first; Go and
> Java follow over the same C ABI. The published packages (`inferencekey` on PyPI,
> `@inferencekey/sdk` on npm) are not out yet — today you build from this repo.

---

## What is this?

[InferenceKey](https://inferencekey.com) is an AI infrastructure platform: run
every model, project and workload from one place, keep spend under control, and
scale on demand. **This repo is the SDK** — an _optional_ way to drive the
platform **from code** instead of the dashboard.

```python
ref = mgmt.ensure(WorkloadSpec(name="support-bot", slug="support-bot",
    model="meta-llama/Llama-3.1-8B-Instruct", backend=Backend.VLLM,
    command="vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192"))

out = data.endpoint(ref.workload_slug, api_key="ik_live_...").generate_text(prompt="Hi")
print(out.text)
```

You **declare** a workload, the SDK **ensures** it exists on the platform, and you
**call** the resulting OpenAI-compatible endpoint. That's the whole loop.

> The SDK is an add-on — the platform works fully from the dashboard without it.

## Why InferenceKey

The SDK is a thin door onto a platform built for teams scaling AI — not fighting
infra. Behind the `ensure()` call:

| | Capability | What it gives you |
| :--: | --- | --- |
| 💸 | **Spend control** | Know exactly where your AI spend goes — per machine, project, model and team. Budgets and alerts, no surprises at the end of the month. |
| 📈 | **Scale on demand** | Scale AI without rebuilding your stack. Demanding workloads — text & audio streaming, image analysis, content generation, knowledge-grounded apps — served in real time. |
| 🔌 | **Swap engines, one URL** | Run **vLLM, SGLang, Ollama or llama.cpp** behind a single endpoint. Swap the engine as you scale; the URL your code calls never changes. |
| ⚙️ | **Smart rules** | Run compute only when it makes sense — start machines when there's work, stop them when there's none. Fixed, scheduled or autoscaling, per workload. |

And for the SDK itself:

- **OpenAI-compatible** — workloads expose the OpenAI chat/embeddings API. Point existing code at them, no new client to learn.
- **Open source** — Apache-2.0. One audited Rust core, native packages — read it, vendor it, trust it.
- **Secure by design** — two tokens, least privilege: a leaked inference key can never reconfigure your infrastructure.

## How it fits together

You **declare** with the control plane (`ManagementClient`, an `ik_sdk_` token)
and **call** with the data plane (`DataClient`, an `ik_live_` token). The two
planes never share a path, a client, or a token.

```mermaid
flowchart LR
  subgraph you["Your code"]
    M["ManagementClient<br/>ik_sdk_ · control"]
    D["DataClient<br/>ik_live_ · data"]
  end
  M -->|"control plane · /api"| P["InferenceKey<br/>Manager"]
  P -->|"reconciles onto"| W["Workers<br/>vLLM · SGLang · Ollama · llama.cpp"]
  D -->|"data plane · /endpoint/.../v1"| W

  classDef brand fill:#0c1013,stroke:#1fd4c8,color:#9af0e9;
  classDef mgr fill:#07090b,stroke:#1fd4c8,color:#ffffff;
  class M,D brand;
  class P,W mgr;
```

`ensure()` is idempotent on the **slug**, so you can run it on every deploy and it
converges instead of duplicating. → [Architecture](https://docs.inferencekey.com/en/reference/architecture/)

## Two tokens, least privilege

The code that *creates* workloads is never the code that *calls* them — enforced
server-side, and again client-side with fast, typed wrong-token errors.

| Token | Plane | Client | Scope | Inference? | Provision? |
| --- | --- | --- | --- | :--: | :--: |
| `ik_sdk_…` | Control | `ManagementClient` | One project | ❌ | ✅ |
| `ik_live_…` | Data | `DataClient` endpoints | Per workload | ✅ | ❌ |

A data key is passed **per workload**, so one app can drive many workloads, each
with its own key — a leaked key blasts only a single workload's radius.
→ [Tokens](https://docs.inferencekey.com/en/reference/tokens/)

## First result in under 5 minutes

**1 · Get two tokens** in the [dashboard](https://cloud.inferencekey.com): a
control token (`ik_sdk_`) and a data token (`ik_live_`). → [Tokens quickstart](https://docs.inferencekey.com/en/quickstart/tokens/)

**2 · Set your environment:**

```bash
export INFERENCEKEY_BASE_URL="https://api.inferencekey.com"
export INFERENCEKEY_PROJECT="acme"
export INFERENCEKEY_SDK_TOKEN="ik_sdk_..."   # control plane
export INFERENCEKEY_API_KEY="ik_live_..."    # data plane (default)
```

**3 · Ensure the workload, then call it:**

<details open>
<summary><b>Python</b></summary>

```python
from inferencekey import ManagementClient, DataClient, WorkloadSpec, Backend

# Control plane: provision/reconcile the workload (ik_sdk_ token).
mgmt = ManagementClient.from_env(project="acme")
ref = mgmt.ensure(WorkloadSpec(
    name="support-bot",
    slug="support-bot",
    model="meta-llama/Llama-3.1-8B-Instruct",
    backend=Backend.VLLM,
    command="vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192",
))  # on_drift defaults to RECONCILE

# Data plane: call the resulting OpenAI-compatible endpoint (ik_live_ token).
data = DataClient.from_env(project="acme")
ep = data.endpoint(ref.workload_slug, api_key="ik_live_...")
out = ep.generate_text(prompt="Hola", temperature=0.2, max_tokens=300)

print(out.text)   # generated text
print(out.model)  # model that served the request
```

</details>

<details>
<summary><b>TypeScript</b></summary>

```typescript
import { ManagementClient, DataClient, Backend } from "@inferencekey/sdk";

// Control plane: provision/reconcile the workload (ik_sdk_ token).
const mgmt = ManagementClient.fromEnv({ project: "acme" });
const ref = await mgmt.ensure({
  name: "support-bot",
  slug: "support-bot",
  model: "meta-llama/Llama-3.1-8B-Instruct",
  backend: Backend.Vllm,
  command: "vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192",
});

// Data plane: call the resulting OpenAI-compatible endpoint (ik_live_ token).
const data = DataClient.fromEnv({ project: "acme" });
const ep = data.endpoint(ref.workloadSlug, { apiKey: process.env.SUPPORT_IK_LIVE });
const out = await ep.generateText({ prompt: "Hola", temperature: 0.2, maxTokens: 300 });

console.log(out.text); // generated text
```

</details>

→ Full walkthrough: [Quickstart](https://docs.inferencekey.com/en/quickstart/tokens/) ·
runnable code in [`examples/`](./examples/)

### Frozen connections and timeouts

By default the SDK never makes the server do, and bill, the same work twice in
`generate_text`, `embed` and `generate_text_stream`. Only
[`transcribe`](#transcribe-audio) is hedged by default, so a slow answer there
can be requested, and billed, twice.

Those three calls send one request. If the connection itself is not established
within 1.5 seconds, the SDK opens a new one; the request had not been written
yet, so the server cannot get it twice. A freeze after the connection is up is
not covered by default: the call waits until `timeout`.

For short calls that cannot wait, such as translating a live phone call, opt in
to a second send (Python and the Rust core for now):

```python
out = ep.generate_text(prompt="Translate: bos días", hedge_after=1.5)
print(out.attempts, out.hedged)  # 1 False, unless the request was sent twice
```

With `hedge_after`, a request with no answer in that many seconds is sent once
more on a new connection and the first success wins. **The answer only comes
when the whole generation ends, so any generation slower than `hedge_after` is
sent twice, and the server may process and bill both.** Do not use it for long
generations or big embedding batches.

For `generate_text_stream` the answer is the first chunk: with no chunk within
`hedge_after` seconds the stream is requested once more, and nothing is resent
after the first chunk. **A first chunk that is just slow (long prompt, busy
server) is requested twice too, and the server may process and bill both.**

`hedge_after` lowers the odds of a long wait, it is not a guarantee: both
connections can freeze. In a test over a network that freezes about 1 % of new
connections, 1 of 1,800 calls with `hedge_after=1.5` took longer than 2.5
seconds. There is no third send on purpose, since it would mean more duplicates.

`timeout` (360 seconds by default) bounds the whole wait, both sends included
(for a stream, only the wait for its first chunk): when nothing has answered by
then, the call raises `ApiError` ("text generation got no answer within 360
s"). `timeout=None` waits with no limit.

### Transcribe audio

A speech-to-text workload (Whisper and the like) takes an audio file through
`Endpoint.transcribe` (Python and the Rust core for now):

```python
ep = data.endpoint("whisper-large-v3-turbo", api_key="ik_live_...")
out = ep.transcribe("meeting.wav", language="es")  # a path or raw bytes

print(out.text)
print(out.attempts, out.hedged)  # 1 False, unless the upload was hedged
```

The upload is hedged: when no response arrives within `hedge_after` seconds
(1.5 by default), the same file is sent once more on a new connection and the
first answer wins, so a single frozen connection no longer stalls the call.
The hedge can cost a duplicate transcription; pass `hedge_after=None` to turn
it off.

`timeout` (60 seconds by default) bounds the whole call, both sends included:
when nothing has answered by then, `transcribe` raises `ApiError`
("transcription got no answer within 60 s"). `timeout=None` waits with no
limit.

For long audio, keep in mind that a hedge uploads the whole file a second
time: raise `hedge_after` (and `timeout`) above the normal upload time, or turn
the hedge off with `hedge_after=None`.

Raw bytes are named after the format their first bytes show (WAV, MP3, Ogg,
FLAC, M4A, WebM); pass `filename="clip.mp3"` to force the name and content type.

## Backends

Pick the serving engine with the `backend` field. The platform handles placement —
a `WorkloadSpec` has no `provider` and no `min_vram_gb`.

| `Backend` | Wire | When to use |
| --- | --- | --- |
| `OLLAMA` / `Ollama` | `ollama` | Quick local-style serving and broad GGUF coverage. Simplest to stand up. |
| `VLLM` / `Vllm` | `vllm` | High-throughput production text generation. You control the launch command. |
| `VLLM_OMNI` / `VllmOmni` | `vllm-omni` | vLLM for multimodal / omni models. Same command-driven config. |
| `VLLM_EXL3` / `VllmExl3` | `vllm-exl3` | vLLM + ExLlamaV3 (EXL3 quantized weights) with host-memory MoE expert offload, for DeepSeek-V4.1-Flash on 2x RTX PRO 6000. `text2text` only; the config is only the `vllm serve` command. |
| `SGLANG` / `Sglang` | `sglang` | Structured / programmatic generation on the SGLang runtime. |
| `LLAMACPP` / `Llamacpp` | `llamacpp` | Prebuilt `llama-server` for **GGUF** models. Strong on AMD/ROCm and Apple Silicon. |
| `STABLE_DIFFUSION_CPP` / `StableDiffusionCpp` | `stablediffusioncpp` | stable-diffusion.cpp `sd-server` (OpenAI images surface), compiled for the worker's GPU at bootstrap. `text2image` only; the config is the `sd-server` command. |
| `STRATA` / `Strata` | `strata` | A big Mixture-of-Experts model (Qwen3.8-Flash-Next Coder 125B) on **one** NVIDIA GPU: hot experts in VRAM, the rest from host RAM. `text2text` only; the config is a `strata --family ... --model ...` command and an optional `strata_version`. |

`task_type` defaults to `text2text` and spans **12 modalities** (text, embeddings,
images, audio, reranking, classification, reward, …); `execution_policy` is
`fixed`, `scheduled` or `autoscaling`.
→ [Backends & policies](https://docs.inferencekey.com/en/reference/backends-and-policies/)

## Examples

Runnable, self-contained examples live in [`examples/`](./examples/) — each one is
a folder you copy, set a few env vars, and run. Every example follows the same
shape: **`ensure()` → wait until ready → call the endpoint.**

- [`gguf-llamacpp-private-amd`](./examples/gguf-llamacpp-private-amd/) — serve a GGUF model with `llamacpp` on a private AMD/ROCm worker.
- [`strata-qwen-coder-private-nvidia`](./examples/strata-qwen-coder-private-nvidia/): serve Qwen3.8-Flash-Next Coder 125B with `strata` on one private NVIDIA GPU, ready for Claude Code.
- [`custom-backend-echo`](./examples/custom-backend-echo/) — a minimal PyTorch `CustomBackend` (identity `nn.Linear`).
- [`custom-backend-text-sentiment`](./examples/custom-backend-text-sentiment/) — a `classification` `CustomBackend`.

## Packaging a custom backend

A custom backend (a subclass of `inferencekey.backend.CustomBackend`) ships as a
distributable `.tar.gz` artifact: the backend **code**, its `requirements.txt`,
and a root `manifest.json` with the static metadata (`name`, `version`,
`task_type`, `entrypoint`, `sdk_protocol`, optional `description`). The manifest
is read *statically* — without importing the backend or `torch` — so the Manager
can register it and the worker can download it.

The packaging surface is pure stdlib (`tarfile`, `hashlib`, `json`, `pathlib`):
it imports neither `torch` nor your backend. From code:

```python
from inferencekey.backend import package_backend, read_manifest_from_archive

pkg = package_backend(
    src="examples/custom-backend-echo/backend.py",
    entrypoint="backend:EchoLinearBackend",
    requirements="examples/custom-backend-echo/requirements.txt",
    name="echo", version="0.1.0", task_type="text2text",
    out_dir="dist",
)
print(pkg.path, pkg.sha256, pkg.size_bytes)         # .tar.gz, sha256, size
print(read_manifest_from_archive(pkg.path))         # manifest, no torch import
```

`package_backend` returns a `BackendPackage{path, sha256, size_bytes, manifest}`.
`requirements` is optional; omit it and the artifact bundles an empty
`requirements.txt` so the layout stays stable. `read_manifest_from_archive(path)`
extracts only `manifest.json`, guarding against path-traversal members. Invalid
input (a non-`module:Class` entrypoint, an unknown `task_type`, a missing `src`)
raises `inferencekey.errors.PackagingError` and writes no artifact.

The same is available as a CLI. Reproducible commands for both examples
(run from the SDK repo root with the package importable):

```bash
export PYTHONPATH="$PWD/bindings/python/python"

# echo example -> dist/echo-0.1.0.tar.gz
python -m inferencekey.backend.package \
    --src examples/custom-backend-echo/backend.py \
    --entrypoint backend:EchoLinearBackend \
    --requirements examples/custom-backend-echo/requirements.txt \
    --name echo --version 0.1.0 --task-type text2text --out dist

# text-sentiment example -> dist/text-sentiment-0.1.0.tar.gz
python -m inferencekey.backend.package \
    --src examples/custom-backend-text-sentiment/backend.py \
    --entrypoint backend:SentimentBackend \
    --requirements examples/custom-backend-text-sentiment/requirements.txt \
    --name text-sentiment --version 0.1.0 --task-type classification --out dist
```

The CLI prints the artifact path and its sha256 (one per line); verify with
`tar tzf dist/echo-0.1.0.tar.gz` and `sha256sum dist/echo-0.1.0.tar.gz`.

### Serving: the HTTP transport

`python -m inferencekey.backend.serve` (what the worker runs) can serve a
backend with the standard library `http.server` or with a native Rust HTTP/SSE
server built into the Python wheel. Both run the same request handling, so
routes, status codes, error bodies and SSE `data:` lines are identical. The
`IK_BACKEND_HTTP` environment variable picks one: `stdlib` (the default in this
release), `auto` (native when available, else stdlib) or `native` (exit code 2
if unavailable). The runtime prints one `http transport: ...` line on stderr at
startup. Settings, behaviour differences and the rollback are in the
[custom backends guide](https://docs.inferencekey.com/en/guides/custom-backends/#7-the-http-transport).

## Architecture — one core, many bindings

```
inferencekey-sdk/
├── core/        inferencekey-core — all logic + transport (reqwest/SSE).
│                Pure domain (enums, spec, drift, wire, sse) + pipelines
│                (ensure / generate_text / embed). One source of truth.
├── capi/        inferencekey-capi — stable C ABI (extern "C") over the core,
│                for FFI consumers (cgo, JNI/FFM, …). cbindgen → inferencekey.h.
├── server/      inferencekey-backend-server: the native HTTP/SSE server for
│                custom backends (tokio + hyper). Linked only into the Python
│                binding; core, capi and node do not depend on it.
└── bindings/
    ├── python/  pyo3 + maturin → the `inferencekey` PyPI package.
    └── node/    napi-rs → the `@inferencekey/sdk` npm package.
```

Behaviour lives in the Rust core, so every language behaves identically; the
bindings are thin shells that marshal types and map errors to each language's
idioms. → [Architecture](https://docs.inferencekey.com/en/reference/architecture/)

## Building

```bash
cargo build            # core + capi + bindings (Rust side)
cargo test             # core unit tests

# Python wheel:  (cd bindings/python && maturin build --release)
# Node addon:    (cd bindings/node   && npx napi build --release)
# C header:      (cd capi && cbindgen --config cbindgen.toml --output include/inferencekey.h)
```

The Python wheel includes the native backend server (the `backend-server`
cargo feature of `bindings/python`, on by default). After a local
`maturin develop --release` in `bindings/python`, check that the module you
import has it:

```bash
python -c "from inferencekey import _inferencekey; print(_inferencekey.BACKEND_SERVER_ABI)"   # 1
```

A native module built before the server existed has no `BACKEND_SERVER_ABI`:
`IK_BACKEND_HTTP=auto` then falls back to the standard library server and says
so on stderr, and `IK_BACKEND_HTTP=native` exits with code 2. Rebuild it to get
the native transport. `cargo test -p inferencekey-backend-server` runs the
server's own tests.

## Project status

| Area | Status |
| --- | --- |
| Rust core + C ABI | ✅ Working |
| Python binding (`inferencekey`) | ✅ Shipping — build from source today |
| TypeScript binding (`@inferencekey/sdk`) | ✅ Shipping — build from source today |
| PyPI / npm publish | 🔜 Not yet published |
| Go / Java bindings | 🔜 Planned (over the same C ABI) |

This is **early development**: the wire format and the public surface may still
change. Track progress and read the canonical reference at
**[docs.inferencekey.com](https://docs.inferencekey.com)**.

## Documentation

Everything in this README is a summary of the full docs, kept in manual sync:

- **[Quickstart](https://docs.inferencekey.com/en/quickstart/tokens/)** — tokens, your first `ensure()`, your first call.
- **[Guides](https://docs.inferencekey.com/en/guides/authentication/)** — authentication, workloads by policy / worker / modality, use cases.
- **[Reference](https://docs.inferencekey.com/en/reference/architecture/)** — architecture, tokens, OnDrift, backends & policies, wire format, common errors.
- **[API reference](https://docs.inferencekey.com/en/api/)** — full Python & TypeScript surface (Go & Java coming soon).

## License

[Apache-2.0](./LICENSE).

---

<p align="center">
  New to InferenceKey? <a href="https://cloud.inferencekey.com">Open the dashboard</a> ·
  Learn more at <a href="https://inferencekey.com">inferencekey.com</a> ·
  Read the <a href="https://docs.inferencekey.com">docs</a>.
</p>
