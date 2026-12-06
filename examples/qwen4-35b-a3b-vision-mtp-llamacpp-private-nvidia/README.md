# Qwen4-35B-A3B on one private NVIDIA GPU (llama.cpp, UD-IQ4_XS, MTP)

**Qwen4-35B-A3B** is the first open mid-size model of Alibaba's Qwen4 series
(Apache-2.0). It is a mixture-of-experts model with 35B parameters and 3B
active per token (256 experts, 8 routed plus 1 shared), plus a **20B-value
n-gram embedding table** ("engram", read in layer 2) and a 2B **MTP** layer.
Its 40 layers repeat one pattern ten times: three **Gated DeltaNet** layers
(linear attention with a fixed-size state) and one **Qwen Sparse Attention**
layer (an indexer picks up to 2,048 tokens to attend to). Context is
**1,048,576 tokens** natively, and it takes text, images and video.

This example runs Unsloth's 4-bit **UD-IQ4_XS** GGUF from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(20.5 GB of weights plus the 11.5 GB n-gram table, 32.0 GB in all, plus the
0.9 GB vision projector) with the built-in **`llamacpp`** backend on llama.cpp
**b13024** (Qwen4 support is [PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626),
merged 2026-12-03). The n-gram table stays in **system RAM**
(`-ot per_layer_token_embd=CPU`, read from disk on demand), everything else
runs on the GPU, and the model's own MTP head drafts two tokens ahead
(`--spec-type draft-mtp --spec-draft-n-max 2`). Then it works like a back
office:

1. asks the model card's sum through the SDK's `generate_text()`;
2. reads a scanned supplier invoice (`invoice.jpg`, a fictional one) into
   JSON and checks its arithmetic;
3. files it with a `create_payable` tool call, sends a canned ERP result back
   and gets the final answer;
4. optionally answers three questions about a long contract
   (`QWEN4_DOCUMENT`). Everything is saved to `outputs/answers.json`.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `invoice.jpg` | A fictional scanned invoice (Halden Industrial Supply, EUR 1,592.97). |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |
| `requirements.txt` | Client side: the local SDK build and `requests`. |

## 1. Run it

```bash
cp .env.example .env    # fill in your tokens, project and worker id
pip install -r requirements.txt   # plus the local SDK build, see ../CONTRIBUTING.md
python main.py          # IK_KEEP_ALIVE=1 to keep the workload afterwards
```

The command pins `INFERENCEKEY_LLAMACPP_TAG=b13024` and
`INFERENCEKEY_LLAMACPP_ASSET=ubuntu-cuda-13.5-x64`: the worker installs the
prebuilt CUDA build from the llama.cpp release instead of compiling llama.cpp
from source (its default on NVIDIA). It needs a CUDA 13 driver and the CUDA 13
runtime libraries (`libcudart.so.13`, `libcublas.so.13`) on the worker; we ran
it on driver 595 (CUDA 13.2) with the CUDA 13.0 libraries of the image. Set
`QWEN4_LLAMACPP_ASSET=` (empty) to build from source instead.

`-hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` downloads both files of the quant
(about 32 GB) and the vision projector into the worker's Hugging Face cache.
The worker waits 600 s for llama-server by default: on a slow link, download
first (`hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --include "mmproj-*.gguf"`,
one `--include` per pattern with `hf` 2.6) or raise
`INFERENCEKEY_LLAMACPP_READY_TIMEOUT_SECS` on the worker.

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Qwen4-35B-A3B](https://docs.inferencekey.com/en/deploy/qwen4-35b-a3b/).

## 2. What we measured (2026-12-06)

One request at a time, through the InferenceKey endpoint unless noted, with
the authors' thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20).
The weights were already on the worker's disk.

| | RTX 4090 24 GB | RTX A6000 48 GB |
| --- | --- | --- |
| `ensure()` to ready (install + load) | 18.4 s | 17.7 s (14.9 s on a restart) |
| GPU memory peak, 32K context | 22,592 MiB of 24,564 | 22,428 MiB (26,166 at 139,264 context) |
| Invoice to JSON (2,155 prompt tokens) | 5.4 to 5.8 s, 234 tok/s | 7.2 to 10.1 s, 167 tok/s |
| Tool call `create_payable` | 1.7 to 2.8 s | 2.9 to 5.2 s |
| 32K-token contract, first token (not cached) | 5.5 s | 12.9 s |
| 128K-token contract, first token | not tried | 52.8 s, then 123.5 tok/s |

- Invoice: every field and the arithmetic check right in all 15 runs, on
  both cards and at every memory setting.
- Tool call: right tool and every required argument right every time. Through
  the endpoint the optional `po_number` was left out (8 of 8; the final answer
  pointed it out each time); calling llama-server directly it was filled in
  (6 of 6). We have not found why yet.
- Long contract: the three planted clauses right at 4K, 32K and 128K tokens.
- MTP on the A6000: invoice 156 tok/s with it, 108 without (1.45x); plain
  prose 125 against 109 (1.14x). Draft acceptance 0.67 to 0.80.
- `reasoning_effort` / `chat_template_kwargs` did not change the thinking
  through this path (off still thought for about 2,000 characters).

## 3. Which GPU do I need?

| GPU or memory cap | Configuration | GPU peak | Invoice speed | Output OK? | Real card or cap |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 24 GB | default (all on GPU, 32K context, 4 slots) | 22,592 MiB | 234 tok/s | yes | real |
| 16 GB | `-np 1 --cpu-moe --moe-cache-mib 8000 --cpu-moe-draft` | 13,314 MiB | 118 tok/s | yes | measured on the RTX 4090 (no real 16 GB card) |
| 12 GB | same with `--moe-cache-mib 3500` | 8,814 MiB | 64 tok/s | yes | measured on the RTX 4090 (no real 12 GB card) |

With `--cpu-moe` the experts live in system RAM and a GPU cache holds the
busy ones, so speed depends on the host CPU and RAM: the 4090 host was a
Ryzen 9 7950X. On the A6000 host the same two settings gave 37 and 32 tok/s,
and `--n-cpu-moe 16` without a cache gave 14 tok/s (15,546 MiB). Plan for 32
GB of free system RAM for the n-gram table plus the experts. The answers were
right on every rung.

## 4. Things to know

- The n-gram table (11.5 GB) is read from disk on demand: keep the model on a
  local SSD.
- Official FP8 (60 GB) needs an 80 GB card; this GGUF route is the one that
  fits a single consumer card.
- The default `-c 32768` with 4 slots fits 24 GB. For long documents raise
  `QWEN4_CONTEXT` on a 48 GB card (139,264 used 26,166 MiB).

## 5. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `unknown model architecture: 'qwen4_moe'` | llama.cpp older than PR #33626 | keep `QWEN4_LLAMACPP_TAG=b13024` or newer |
| llama-server runs on the CPU | CUDA 13 runtime libraries missing on the worker | use an image with CUDA 13 libraries, or `QWEN4_LLAMACPP_ASSET=` to build from source |
| Workload never ready on first start | 32 GB download longer than 600 s | pre-download, or raise `INFERENCEKEY_LLAMACPP_READY_TIMEOUT_SECS` |
| Out of memory on a 24 GB card | larger context or other processes on the GPU | stay at 32768, or add `-np 1` |
