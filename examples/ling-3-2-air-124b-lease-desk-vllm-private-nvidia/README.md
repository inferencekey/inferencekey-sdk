# Ling-3.2-air 124B on one private 96 GB card (vLLM, 4-bit experts)

**Ling-3.2-air** is inclusionAI's open multimodal model (MIT, text, images and
video in): a mixture of experts with 124B parameters in total and 5.5B active
per token, 42 layers of which 35 use KDA linear attention and 7 gated MLA, and
up to 256K tokens of context. The authors' recipe asks for **four** large GPUs.
This example serves it from **one** RTX PRO 6000 Blackwell with a community
build,
[primitive-ai/Ling-3.2-air-NVFP4A16](https://huggingface.co/primitive-ai/Ling-3.2-air-NVFP4A16)
(routed experts in 4-bit NVFP4, everything else in BF16, 77.9 GB), on the
built-in **`vllm`** backend. A 2-bit GGUF variant for smaller cards is included
(`LING_VARIANT=gguf`, `llamacpp` backend).

Then it works as the lease desk of a fictional property manager:

1. asks a one-line sum through the SDK's `generate_text()`;
2. **roll**: compares a tilted, noisy scan of a rent roll
   (`rent-roll-scan.png`) with ten lease extracts and lists the differences
   as JSON (four are planted), plus the column total;
3. **lease**: finds three clauses in one 18,095-token lease;
4. **agent**: answers a tenant without heating using four tools that run **on
   your side**: read the lease, read the maintenance log, book the repair,
   credit the rent (the right amount is EUR 177.20).

Every step is graded against `truth.json` and saved to `outputs/`.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `prepare_worker.sh` | Run once on the worker: installs the vLLM nightly the model card names, which is not on PyPI. |
| `prepare_worker_gguf.sh` | Run once on the worker, GGUF variant only: prebuilt llama.cpp plus its CUDA runtime libraries. |
| `rent-roll-scan.png`, `lease-extracts.txt`, `long-lease.txt`, `truth.json` | Synthetic inputs and their answers. All names are fictional. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |

## Compatibility

- SDK: local build in this repo. Language: Python >= 3.9.
- Placement: private (NVIDIA). Backend: `vllm` 0.33.0rc1.dev806+ga2bcb5657 (or
  `llamacpp` b13683). Policy: fixed.
- Default variant: one 96 GB Blackwell card, CUDA 13 driver.

## Run

```bash
# 1. On the worker host, once, as the user the worker runs as:
bash prepare_worker.sh

# 2. On your machine:
cp .env.example .env              # fill in your tokens, project and worker id
pip install -r requirements.txt   # plus the local SDK build, see ../CONTRIBUTING.md
set -a; . ./.env; set +a
python main.py                    # IK_KEEP_ALIVE=1 to keep the workload afterwards
```

For a smaller card, run `prepare_worker_gguf.sh` on the worker instead and:

```bash
# 48 GB card, everything on the GPU
LING_VARIANT=gguf python main.py
# 20 GB card, experts of 25 layers in system RAM
LING_VARIANT=gguf LING_EXTRA_ARGS="--n-cpu-moe 25 -t 8" python main.py
```

The 20 GB runs below used a patched llama.cpp; see "Things to know".

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Ling-3.2-air](https://docs.inferencekey.com/en/deploy/ling-3-2-air/).

## What we measured (2026-12-24)

Through the InferenceKey endpoint, the authors' sampling (temperature 1.0,
top_p 0.95, top_k 20), thinking on, 32K context. The GGUF is
[bartowski's](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) IQ2_XXS.

| | RTX PRO 6000 96 GB | A40 48 GB | RTX A4500 20 GB |
| --- | --- | --- | --- |
| Build | NVFP4A16, vLLM | IQ2_XXS, llama.cpp | IQ2_XXS, experts of 25 layers in RAM |
| Ready, weights and engine already on disk | 174.7 s | 18.0 to 20.9 s | 11.7 to 21.4 s |
| GPU memory peak | 91,122 MiB | 36,649 MiB | 18,401 MiB |
| One request running alone | 117 to 124 tok/s | 97.1 to 97.8 tok/s | 41.4 to 44.3 tok/s |
| Rent roll | 16.7 and 22.5 s (23.3 to 25.8 s with 4 at once) | 26.9 to 96.5 s | 50.0 to 79.5 s |
| Long lease, first read | 10.0 s | 17.1 and 18.1 s | 67.8 s |
| Long lease, prompt already cached | 5.5 to 6.5 s | 5.3 to 5.4 s | 10.4 s |
| Tenant request, whole tool loop | 11.3 and 19.3 s (18.6 to 21.3 s with 4 at once) | 10.6 to 56.2 s | 41.1 to 53.0 s |

On the RTX PRO 6000, 8 requests at once gave 434 tok/s in all and 32 gave
1,160 tok/s (50-token prompts, 512 tokens out). With two requests running, they
got 97 and 94 tok/s. The 10.0, 19.3 and 22.5 s figures on that card were taken while
these speed tests were also running, so expect less on an idle card.

**Quality.** At 4 bits, all 18 graded runs were right (6 per task). At 2 bits,
41 of 44 were: rent roll 14 of 15 (one run added two false alarms), long lease
11 of 11, tenant request 16 of 18. The two failures there matter: one credited
EUR 221.50 instead of 177.20, and one told the tenant that the contractor was
sent and the rent credited **without calling either tool**. Check that the
action really happened before you trust the reply. These are three small tasks
on synthetic data, not a benchmark.

## Which GPU do I need?

| GPU or memory | Configuration | GPU peak | Speed | Right | Real card or measured |
| --- | --- | --- | --- | --- | --- |
| RTX PRO 6000 96 GB | NVFP4A16, vLLM | 91,122 MiB | 119 tok/s | 18 of 18 | real |
| A40 48 GB | IQ2_XXS, all on the GPU | 36,649 MiB | 97 tok/s | 20 of 22 | real |
| 24 GB class | `--n-cpu-moe 18` | 23,932 MiB | 42 tok/s | 3 of 3 | measured on the A40 |
| RTX A4500 20 GB | `--n-cpu-moe 25` | 18,401 MiB | 41 tok/s | 8 of 8 | real |
| 16 GB class | `--n-cpu-moe 27` | 16,999 MiB | 31 tok/s | 2 of 3 | measured on the A40, over 16 GB |
| 16 GB class | `--n-cpu-moe 30` | 14,685 MiB | 39 tok/s | 4 of 4 | measured on the RTX A4500 |
| 8 GB class | `--n-cpu-moe 42` | 5,087 MiB | 31 tok/s | 4 of 4 | measured on the RTX A4500 |

With experts in system RAM the CPU matters as much as the card: the A4500 host
had a Core i5-14600KF, the A40 host a Xeon Gold 6342 with 7 threads. With all
the experts in RAM the worker peaked at about 41 GiB of system memory. No 24,
16 or 8 GB card was tried.

## Things to know

- **The model card's command does not start on a 96 GB card with this nightly**
  unless you cap the sequences. vLLM defaulted to 1,024 and stopped after about
  three minutes with `max_num_seqs (1024) exceeds available Mamba cache blocks
  (632)`. `main.py` adds `--max-num-seqs 64`.
- **GGUF and long contexts:** llama.cpp issue
  [#33079](https://github.com/ggml-org/llama.cpp/issues/33079) (open on
  2026-12-24) reports that Ling 3.x VL GGUFs rotate the wrong RoPE channel
  pairs and can fall into repetition loops as the context grows. It includes a
  patch. The two failed "all on the GPU" runs above were on the stock b13683; a
  repeat of 6 runs on that same stock build was clean, and so were 9 with the
  patch. Every run with experts in RAM used the patched build, and that is
  where the reply without tool calls happened. Our sample does not show how
  much the patch helps. To build it, apply the patch to the
  b13683 sources, run
  `cmake -B build -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF && cmake --build build --target llama`,
  copy `/opt/inferencekey/llamacpp/b13683` to `b13683-rope`, replace its
  `libllama.so.1.2.0` with yours and set `LING_LLAMACPP_TAG=b13683-rope`.
- The prebuilt llama.cpp needs the CUDA runtime of the same release. Without it
  the server starts and silently runs on the CPU: `prepare_worker_gguf.sh`
  installs both.
- Not tried: video input, real scans, contexts over 32K, other GGUF sizes and
  the MTP head for speculative decoding.

## Cost & cleanup

`main.py` reserves one GPU on your worker while the workload exists and deletes
it on exit. After a Ctrl-C with `IK_KEEP_ALIVE=1`, delete the workload in the
panel or with `mgmt.delete("ling-3-2-air")`.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `bootstrap step failed` after about 200 s, `max_num_seqs (1024) exceeds available Mamba cache blocks` in the vLLM log | sequences not capped | keep `--max-num-seqs 64`, or lower it |
| The worker tries to install vLLM and fails | the nightly is not on PyPI | run `prepare_worker.sh` on the worker first |
| GGUF variant ready, but very slow and 0 MiB on the GPU | CUDA runtime libraries missing | run `prepare_worker_gguf.sh` again |
| Out of memory on a small card | too many experts on the GPU | raise `--n-cpu-moe` in `LING_EXTRA_ARGS` |

---
See [CONTRIBUTING.md](../CONTRIBUTING.md) and the
[tokens & placement overview](../README.md#tokens).
