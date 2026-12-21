# Mistral 5 Nano Preview (95B-A7B, MXFP4) as a back-office assistant on one private H100

Deploys **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), Mistral's multimodal mixture of
experts (95.2B parameters, 6.7B active per token, 1M-token context, text and image in, tool calling, reasoning
effort low / high / max), on **one private GPU with 80 GB** through a **custom Python backend**, and runs a small
back-office project against it: read a scanned invoice, answer a customer email with two tools, and answer
questions about a 45K-token services contract.

Why a custom backend: stock vLLM does not serve this architecture yet. Mistral's own vLLM fork
([Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview)) does, so `backend.py` builds
that fork in its own venv (precompiled upstream kernels, `VLLM_USE_PRECOMPILED=1`, nothing compiled on the GPU
machine), downloads the official MXFP4 checkpoint (63.3 GB) in parallel, starts `vllm serve` with the authors'
flags (Mistral tokenizer and loader, 3-token MTP, Mistral reasoning and tool parsers) and forwards OpenAI chat to it.

| | |
| --- | --- |
| GPU | One Hopper or Blackwell GPU with 80 GB or more: H100, H200, B200 (the fork supports SM90, SM100, SM103). Measured on an **H100 PCIe 80 GB**. Ampere (A100) and RTX PRO 6000 (SM120) are not on the fork's list. |
| Disk | About 100 GB free: 63.3 GB of weights, 8.5 GB venv, caches |
| Backend | custom `mistral-5-nano-vllm-fork` (this folder), `text2text`, OpenAI chat |
| Policy | `fixed` (one always-on replica on your worker) |
| License | Mistral 5 Ecosystem Open-Weight License (modified MIT): commercial use allowed, but a model-as-a-service business or a group above 1 billion USD of yearly revenue needs a separate agreement with Mistral |

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Mistral 5 Nano](https://docs.inferencekey.com/en/deploy/mistral-5-nano/).

## What we measured (H100 PCIe 80 GB, 2026-12-21)

| | |
| --- | --- |
| Weights download (63.3 GB, hf_xet) | about 1.8 min, in parallel with the venv |
| Fork venv (git fetch + torch 2.14.0 + fork, precompiled) | about 3.3 min (the GitHub fetch of the fork took 2 of them on that machine) |
| `vllm serve` start, weights and venv already on disk | **612.6 s** from `ensure()` to ready: weights load 62.8 s (58.07 GiB), then first-start Triton JIT compilation, kernel warm-up and CUDA graphs (44 s): "init engine ... took 469.01 s" |
| GPU memory | **73,861 MiB peak** of 81,559 (`--gpu-memory-utilization 0.92`, `--max-model-len 65536`); KV cache 693,507 tokens, 10.6 requests of 65,536 tokens at once |
| Decode, one request, reasoning low | **143.6 tok/s** (1,024 tokens, first token 1.51 s) |
| Eight requests at once | **311 tok/s** in total (8 x 512 tokens in 13.2 s) |
| MTP | mean acceptance length 1.9 to 2.8 tokens per step (vLLM log) |
| Scanned invoice to JSON (reasoning low) | 12 of 12 fields right, arithmetic checked; 13.3 s (with two other requests running) |
| Customer email with two tools (reasoning high) | looked the order up, opened a "late" claim, replied in Spanish with the new date: 3 model turns, 7.5 s alone |
| 39,520-token contract, 3 questions (reasoning low) | 3 of 3 right with clause numbers, first token 6.1 s, 11.9 s |
| Model card example (map image + `get_weather` tool) | described the map, called `get_weather({"city": "Paris"})`, then answered with the tool result |

All calls above went to the fork's OpenAI server on the GPU machine (see "Known issue").

## Run it

```bash
pip install -r requirements.txt   # the SDK and requests
cp .env.example .env               # fill in real values
python publish.py                  # once: packages backend.py and uploads it to your tenant
python main.py                     # ensure, wait until ready, the four calls, delete
NANO_STEPS=invoice,agent IK_KEEP_ALIVE=1 python main.py
```

The first start takes about 15 minutes (download, venv, first-start kernel compilation); a restart of the same
worker with the weights and the venv on disk took 10 minutes here, most of it the kernel compilation and warm-up of
the reference fork. `main.py` waits up to 40 minutes.

## Request

The workload speaks OpenAI chat at `/endpoint/<project>/mistral-5-nano/v1/chat/completions`. Mistral's
recommended sampling (temperature 1.0, top_p 1.0, min_p 0.005) is applied when the request sets none, and
`reasoning_effort` (`low`, `high`, `max`) goes in `extra_body`:

```python
body = {
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Return this invoice's fields as JSON."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}}]}],
    "max_tokens": 8192,
    "extra_body": {"reasoning_effort": "low", "min_p": 0.005},
}
```

The reasoning comes back in `message.reasoning` (or `delta.reasoning` when streaming) and the answer in
`message.content`; tools work in the OpenAI shape (`tools`, `tool_choice`, `tool_calls`).

## Known issue (2026-12-21): the chat route needs a recent SDK runtime

On the GPU worker the custom backend runs on the `inferencekey` package from PyPI. The release there
(0.260725.739, July 2026) predates `chat()` in custom backends, so in our test the workload became ready but the
chat endpoint answered **404 `{"error": "not found"}`**: that runtime has no `/v1/chat/completions` route. We made
every measured call directly against the fork's server on the GPU machine instead. Until a newer `inferencekey`
is on PyPI, point the worker at a current SDK checkout (`INFERENCEKEY_SDK_PYTHON_DIR=<sdk>/bindings/python/python`
in the worker's environment) so the runtime serves chat. Not yet re-run end to end through the endpoint.

## Things to know

- **`[runai]` is required even on one GPU.** The fork imports `runai_model_streamer` while it loads the model,
  whatever `--load-format` says; without the extra, `vllm serve` exits with `ModuleNotFoundError`. `backend.py`
  installs `-e .[runai]`.
- **Only the `cu132` build of the pinned upstream wheel exists**, so the worker needs a driver for CUDA 13.2 or
  newer (595.x measured).
- **The first start compiles kernels for minutes** (Triton, with FlashInfer's precompiled kernels absent); the
  caches stay on the worker's disk for the next start.
- On Hopper the fork runs the MXFP4 experts on Humming kernels and the sparse attention on Triton; the authors say
  Hopper tuning is ongoing and call the fork "a reference implementation".
- `--max-model-len 65536` here; 1,048,576 is the model's maximum and needs far more KV memory than an 80 GB card has
  left after 58 GiB of weights.
