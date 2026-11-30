# Inkling 2 Mini on one RTX 5090 (sglang, official NVFP4 + MXFP8, 64K context)

**Inkling 2 Mini** from Thinking Machines Lab is a looped mixture-of-experts
model: 24 layers of weights, and the 12 middle ones (layers 6 to 17) run three
times per token, so each token makes 48 layer visits. 26.4B parameters in
total, 3.4B active (5.4B effective with the three passes), 128 routed experts
with 8 per token, text and image in, text out, up to 1M tokens of context,
**Apache-2.0**. It ships as a single checkpoint of about 20 GB, with the
experts in NVFP4 (layers 0 to 19) and MXFP8 (layers 20 to 23).

This example deploys the official checkpoint
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
with the built-in **`sglang`** backend on a single 32 GB Blackwell card, with
the sglang cookbook's verified "Balanced" recipe for the RTX 5090 (FA4
attention, 65,536-token context, `inkling` reasoning parser, `inkling2` tool
parser), and then works like an accounts-payable clerk:

1. asks the model card's widget question through the SDK's `generate_text()`;
2. reads a scanned supplier invoice (`invoice.jpg`, a fictional company),
   returns it as JSON and checks its arithmetic;
3. files it with a tool call (`create_payable`) and sends the tool result back
   for the final answer;
4. optionally reads a long document of yours in one request (`INKLING_DOCUMENT`).

| File | What it does |
| --- | --- |
| `prepare_worker.sh` | One-time setup of a self-hosted worker: installs sglang from the commit that added Inkling 2, where the worker looks for it. |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/answers.json`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `invoice.jpg` | The test invoice: a fictional supplier, rendered like a slightly skewed office scan. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |
| `requirements.txt` | Client side: the local SDK build and `requests`. |

## Compatibility

- **GPU**: NVIDIA Blackwell with **32 GB** (RTX 5090, RTX PRO 4500 Blackwell)
  or more. NVFP4 runs natively on Blackwell. The authors recommend 32 GB or
  more; sglang lists RTX 5090, RTX PRO 6000, DGX Spark, H200 and B200/B300.
- **24 GB does not fit with sglang**: the weights alone take 18.47 GB, and the
  server peaked at 26,240 MiB with the smallest settings we could start
  (table below). For 24 GB cards, Unsloth publishes GGUF quantizations for
  llama.cpp (`unsloth/Inkling-2-Mini-GGUF`, `Mainline_Support/`, needs
  llama.cpp b12611 or newer); we did not get a measurement from that path.
- **Driver**: CUDA 13 (driver 580 or newer): sglang pulls torch 2.14.1 cu130.
- **sglang**: Inkling 2 support (sgl-project/sglang#51926) is merged in main
  but not in a PyPI release yet (latest release 0.5.23). `prepare_worker.sh`
  installs sglang from the merge commit `48177212`. The build compiles Rust
  extensions, so it needs cargo and cmake (the script installs them). The
  sglang Docker image `lmsysorg/sglang:inkling-2-mini` is the other way.

## Measured on one RTX 5090 32 GB (2026-11-30)

| What | Value |
| --- | --- |
| Setup on a fresh worker | weights 20.2 GB downloaded in 68 s; sglang venv (prebuilt wheel of the same commit + PyPI deps) 143 s |
| Time to ready, first start | **838.8 s**: weights loaded in 2.7 s (18.47 GB on the GPU), then 678 s of prefill CUDA graph capture (this includes compiling FlashInfer and FA4 kernels for sm_120 on the worker) and 67 s of decode graphs |
| Time to ready, restart | 84 s with the kernels already compiled and `--disable-prefill-cuda-graph` (16K context) |
| KV cache at 65,536 context | 80,768 full-attention tokens + 8,064 sliding-window tokens (3.72 GB) |
| GPU memory peak | 30,066 MiB of 32,607 |
| Decode, one request | 166 to 172 tok/s short prompt, 161 tok/s with the invoice image, 148 at 32K, 138 at 56K |
| First token | 0.11 s short prompt, 0.68 s with the invoice image (1,476 prompt tokens, 1,364 of them image), 2.5 s at 32K, 4.6 s at 56K |
| Invoice to JSON + arithmetic check | every field right and the check right in 5 of 5 runs, 10 to 17 s each (1,478 to 2,516 generated tokens, most of them thinking) |
| Filing with `create_payable` | right tool and every argument right in 5 of 6 calls (5.8 to 9.0 s); once it said it would first check for a duplicate and called `search_payables`, a tool it was not given |
| 3 clauses hidden in 4K / 32K / 56K-token bundles | all right at every size |

### Smaller cards

| GPU or cap | Configuration | GPU memory peak | Decode | Answers | |
| --- | --- | --- | --- | --- | --- |
| RTX 5090 32 GB (real) | cookbook recipe, 65,536 context | 30,066 MiB | 161 to 172 tok/s | right | pass |
| 24 GB target, emulated on the 5090 | `--mem-fraction-static 0.67 --context-length 16384 --max-running-requests 2 --disable-prefill-cuda-graph` | 26,240 MiB | 162 to 170 tok/s | right | **over 24 GB** |
| same, all CUDA graphs off | `--disable-decode-cuda-graph` too | 26,236 MiB | 9.0 tok/s | right (card question) | over 24 GB and 18x slower |
| 24 GB target, 0.60 static | `--mem-fraction-static 0.60` | - | - | - | does not start: no memory left for the state cache |

## Prerequisites

- A private NVIDIA Blackwell worker with 32 GB registered in your InferenceKey
  project (CUDA 13 driver, Python 3.12). Copy its id into `IK_WORKER_ID`.
- Run `prepare_worker.sh` once on that worker host (as the user the worker
  runs as).
- An SDK token (`ik_sdk_`, scopes `workload:read`, `workload:write`) and an API
  key (`ik_live_`) whose `allowed_endpoints` includes this workload.

## Run

```bash
# on the worker host, once (about 10 minutes for the Rust build)
./prepare_worker.sh

# on your machine
cp .env.example .env    # fill in the values
# install the local SDK, see ../CONTRIBUTING.md#4-depending-on-the-sdk
pip install -r requirements.txt
python main.py
```

## What it does

`main.py` declares an `sglang` workload pinned to your worker
(`ExecutionPolicy.FIXED`) with this command (the worker adds host and port):

```
sglang serve --model-path thinkingmachines/Inkling-2-Mini --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
  --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 --context-length 65536 \
  --grammar-backend xgrammar --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2
```

and `config={"sglang_version": "0.5.24.dev2310+g481772125"}`, the version
`prepare_worker.sh` installs, so the worker uses that venv and skips its own
install. Images go in the OpenAI format (`image_url` with a `data:` URL).

## Things to know

1. **The first start is slow**: about 14 minutes on a fresh RTX 5090, almost
   all of it compiling kernels for sm_120 while sglang captures prefill CUDA
   graphs. `wait_until_ready` waits up to an hour. To start faster, add
   `INKLING_EXTRA_ARGS=--disable-prefill-cuda-graph` (our restart was ready
   in 84 s; the first token of the invoice went from 0.68 s to 2.16 s, decode
   speed did not change). The sglang Docker image ships FlashInfer's
   precompiled kernels (`flashinfer-jit-cache`), which a pip install does
   not; we did not test whether adding it removes the compile.
2. **It thinks before every answer** (default effort 0.9 in the chat
   template). We sent `reasoning_effort: "low"` once: 1,478 tokens and a
   right answer, against 1,490 to 2,516 tokens at the default, so one sample
   shows no clear effect. Leave `max_tokens` room for the thinking.
3. **Check tool names before you run them.** In 1 of 6 calls it invented a
   tool (`search_payables`, to look for a duplicate first). The authors warn that it is less reliable with
   tools than larger models: validate the tool name and the arguments, and
   confirm anything that writes.
4. **Recommended sampling is temperature 1.0 with no truncation** (model card
   and Unsloth). The example uses it.
5. **One request at a time through InferenceKey by default**: four parallel
   requests were served one after the other (first tokens 0.3, 3.6, 7.0 and
   10.3 s). sglang itself caps this recipe at 31 running requests.

## Troubleshooting

- `Not enough GPU memory for hybrid (mamba/linear-attention) state cache`:
  `--mem-fraction-static` is below the weights (18.47 GB). Do not go under
  0.67 on a 32 GB card.
- `--disable-cuda-graph was removed in SGLang 1.0`: use
  `--disable-decode-cuda-graph --disable-prefill-cuda-graph`.
- `No matching distribution found for sglang==0.5.24.dev2310+g481772125`: the
  worker did not find the venv `prepare_worker.sh` made. Run it again with the
  same `INFERENCEKEY_RUNTIME_DIR` as the worker.
