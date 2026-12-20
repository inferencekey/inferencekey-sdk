# Muse Glimmer 1.5 on one private NVIDIA GPU (llama.cpp, INT4 GGUF, DFlash-2)

**Muse Glimmer 1.5** is Meta Superintelligence Labs' open coding and agent
model (Apache-2.0, December 2026). It is a **dense** 29.6B-parameter
transformer with a 1.8B ViT-G/14 perception encoder: 52 layers in a
`[local, local, local, global]` pattern with a 2,048-token sliding window,
32 query and 2 key/value heads, **1M+ tokens** of context, and text, image
and video in. The authors ship it with two 4-bit schemes trained with
quantization-aware distillation (INT4 and NVFP4) and a 2.8B **DFlash-2**
drafter for speculative decoding, built to run on a single 24 or 32 GB card.

This example runs the authors' GGUF,
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
(the exact trained INT4 codes of `Muse-Glimmer-1.5-30B-INT4`, stored losslessly
in `Q4_K`: 15.7 GB model, 1.7 GB vision and video projector, 1.9 GB DFlash-2
drafter, 19.2 GB in all), with the built-in **`llamacpp`** backend on
llama.cpp **b13527** (Muse Glimmer 1.5 vision and video is
[PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153), merged
2026-12-18). That is the authors' recommended path for GPUs before Blackwell
(RTX 30/40, A-series, L40S); the NVFP4 checkpoint with vLLM or SGLang is for
Blackwell cards, and the INT4 safetensors are for engine authors, not loaded
directly by standard engines. Then it works like a small software team's
assistant:

1. asks the model card's sum through the SDK's `generate_text()`;
2. turns a dashboard screenshot (`screenshot.png`, a fictional billing app)
   into one self-contained HTML file;
3. fixes a failing test suite as a **tool-calling agent**: `repo/` is a tiny
   Python package with two bugs, and the model gets `list_files`,
   `read_file`, `write_file` and `run_tests`, which run **on your side**, in a
   scratch copy;
4. watches a 7-second bug-report screen recording (`bug-report.mp4`, video
   input) and says what goes wrong;
5. optionally answers questions about a long document or code dump
   (`GLIMMER_DOCUMENT`). Everything is saved to `outputs/`.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `screenshot.png` | A fictional dashboard (Larkspur Billing) to rebuild as HTML. |
| `repo/` | A tiny package with two bugs (VAT on the discounted net, an invoice "overdue" on its due date) and 5 tests, 2 failing. |
| `bug-report.mp4` | A fictional 7-second screen recording: "Mark as paid" updates the row but not the summary cards. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |
| `requirements.txt` | Client side: the local SDK build, `requests` and `pytest` (the agent's tests run on your machine). |

## 1. Run it

```bash
cp .env.example .env    # fill in your tokens, project and worker id
pip install -r requirements.txt   # plus the local SDK build, see ../CONTRIBUTING.md
python main.py          # IK_KEEP_ALIVE=1 to keep the workload afterwards
```

The command pins `INFERENCEKEY_LLAMACPP_TAG=b13527` and
`INFERENCEKEY_LLAMACPP_ASSET=ubuntu-cuda-13.5-x64`: the worker installs the
prebuilt CUDA build from the llama.cpp release. **That build needs the CUDA
13.5 runtime libraries** (see "Things to know"). `-hf
meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K` with `--spec-type draft-dflash`
downloads the model, the projector and the drafter into the worker's Hugging
Face cache (19.2 GB; 10 to 16 s with `hf download` on our datacenter pods,
162 s on a smaller host).

For a 24 GB card with a long context, and for a 20 GB card:

```bash
# RTX 4090 24 GB, 512K context: 4-bit KV cache, one slot (22,998 MiB peak)
GLIMMER_CONTEXT=524288 GLIMMER_EXTRA_ARGS="-np 1 -ctk q4_0 -ctv q4_0" python main.py
# 20 GB card (RTX A4500), text only, 32K context (17,585 MiB peak)
GLIMMER_CONTEXT=32768 GLIMMER_EXTRA_ARGS="-np 1 --no-mmproj" GLIMMER_STEPS=card,agent,document python main.py
```

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Muse Glimmer 1.5](https://docs.inferencekey.com/en/deploy/muse-glimmer-1-5/).

## 2. What we measured (2026-12-20)

Through the InferenceKey endpoint unless noted, one request at a time, the
authors' sampling (temperature 1.0, top_p 0.95, top_k 64), DFlash-2 on with
`--spec-draft-n-max 15`, weights already on the worker's disk. Speed tests are
1,024 generated tokens with `reasoning_effort` low; the other steps use high.

| | RTX 4090 24 GB | NVIDIA A40 48 GB | RTX A4500 20 GB |
| --- | --- | --- | --- |
| Configuration | 512K context, q4_0 KV, 1 slot | 128K context, 4 slots | 32K, 1 slot, no vision |
| `ensure()` to ready (install + load) | 16.6 s | 15.7 s | 13.3 s |
| GPU memory peak | 22,998 MiB | 22,409 MiB | 17,585 MiB |
| Code, 1,024 tokens | 194.9 tok/s (direct, 128K) | 123.0 tok/s | 113.3 tok/s |
| Same without DFlash-2 (direct) | 55.0 tok/s | 33.7 tok/s | not run |
| Screenshot to HTML (1,421 prompt tokens) | 22.2 s, 166 tok/s | 28.8 s, 115 tok/s | not run (no vision) |
| Agent fixes the failing tests | 6 turns, 8.7 s | 6 turns, 11.0 to 16.1 s | 6 turns, 13.5 s |
| Bug-report video (2,021 prompt tokens) | 14.7 s | 19.1 to 27.8 s | not run |
| 121,435-token code dump, first token | 45.9 s, then 174.8 tok/s | 110.4 s, then 120.8 tok/s | not run |
| 489,491-token code dump | prefill about 301 s, then 118.2 tok/s (direct) | not run | not run |

- **Agent:** tests passed after the model's fix in every run (A40 x3, 4090,
  A4500): it listed and read the files, ran the tests, rewrote
  `billing/invoice.py` and ran them again. Each time it fixed the VAT (taken
  on the net after the discount) and the due-date check.
- **Screenshot:** every label, number and status pill right; layout, colours
  and pills close to the original (font and row heights differ slightly).
- **Video:** it described the click on "Mark as paid", the row turning Paid
  and the two summary cards that stayed stale (Open 12, Overdue EUR 1,215)
  every time.
- **Long context:** three facts planted at 12 %, 50 % and 88 % of a dump of
  Python standard-library sources were all found at 3.6K, 121K and 489K
  tokens.
- **DFlash-2:** 3.5x faster on code on both cards (A40 118.8 against 33.7
  tok/s, 4090 194.9 against 55.0), 2.5 to 2.8x on prose. It costs about
  2.3 GB of GPU memory.
- **Concurrency through the endpoint:** four requests at once were served one
  after another (first tokens 1.6, 8.2, 14.4 and 19.8 s), 79.6 tok/s in all.

## 3. Which GPU do I need?

| GPU or memory | Configuration | GPU peak | Code speed | Output OK? | Real card or measured |
| --- | --- | --- | --- | --- | --- |
| NVIDIA A40 48 GB | 128K, 4 slots, vision, DFlash-2 | 22,409 MiB | 123 tok/s | yes | real |
| RTX 4090 24 GB | 512K, q4_0 KV, 1 slot, vision, DFlash-2 | 22,998 MiB | 195 tok/s (128K) | yes, 489K tokens read right | real |
| RTX 4090 24 GB | 128K, 4 slots (the default command) | 22,422 MiB | 210 tok/s | yes | real |
| RTX A4500 20 GB | 32K, 1 slot, no vision, DFlash-2 | 17,585 MiB | 113 tok/s | yes | real |
| 16 GB class | 32K, 1 slot, no vision, no DFlash-2 | 15,398 MiB | 55 tok/s | yes | measured on the RTX 4090 (no 16 GB card tried) |

On the A40 a 512K context with q8_0 KV took 24,453 MiB and a 1M context with
q4_0 KV took 25,663 MiB (vision and DFlash-2 on): on a 24 GB card, 512K with
q4_0 KV is the largest we ran. The 15.4 GB of the last rung leaves almost no
room on a 16 GB card, and without DFlash-2 the speed falls to about a quarter.

## 4. Things to know

- **The prebuilt llama.cpp needs the CUDA 13.5 runtime.** On a worker whose
  image has an older CUDA 13 runtime (our pods had 13.0), `libggml-cuda.so`
  fails to load (`undefined symbol: cudaLaunchHostFunc_v2`) and llama.cpp
  **runs on the CPU without an error**: the workload says ready, answers at
  about 8 tokens per second and the GPU shows 0 MiB. Fix: copy the three
  libraries of the release's `cudart-llama-b13527-bin-ubuntu-cuda-13.5-x64.tar.gz`
  next to `llama-server` (in `/opt/inferencekey/llamacpp/b13527/` on the
  worker). It worked with drivers 580 (CUDA 13.0) and 595 (CUDA 13.2).
- Building from source (`GLIMMER_LLAMACPP_ASSET=` empty) needs `nvcc` on the
  worker's `PATH`; on our image it was in `/usr/local/cuda/bin` but not on the
  `PATH`, and cmake failed with `No CMAKE_CUDA_COMPILER could be found`.
- Prompts that take more than about two minutes to read (about 260K tokens
  on an RTX 4090, about 130K on an A40) are cut by the endpoint before the
  first token (`inference_timeout`). 121K tokens answered normally on both. For longer
  inputs, call llama-server on the worker directly for now.
- `reasoning_effort` goes in `chat_template_kwargs` (low, medium, high,
  xhigh; default xhigh). The authors recommend high or xhigh for coding and
  agents.
- llama.cpp disables prompt sharing between slots for this model ("not
  supported with a sliding window, it needs --swa-full").

## 5. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Ready, but about 8 tok/s and 0 MiB on the GPU | CUDA 13.5 runtime missing, llama.cpp fell back to the CPU | copy the `cudart-llama-b13527-...` libraries next to `llama-server` (see above) |
| `cmake configure failed` on the worker | source build without `nvcc` on `PATH` | use the prebuilt asset, or put `/usr/local/cuda/bin` on the worker's `PATH` |
| `inference_timeout` on a very long prompt | the endpoint gives up while the prompt is still being read | keep prompts under about 120K tokens through the endpoint for now, or call llama-server directly |
| Out of memory on a 24 GB card | 512K with q8_0 KV, or 1M context | use `-np 1 -ctk q4_0 -ctv q4_0` at 524288, or a smaller context |
