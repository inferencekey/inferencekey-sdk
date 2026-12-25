# Hy4 flash 220B on one private card, with its Engram table in system RAM (llama.cpp)

**Hy4 flash** is Tencent's open-weights multimodal model (text and images in):
a mixture of experts with a 155.5B-parameter backbone, about 12B active per
token, plus **Engram**, a 63.5B-parameter table of two- and three-token
phrases that the model looks up instead of computing. Up to 1M tokens of
context. The authors serve the FP8 build on **eight** GPUs.

The table is only read, a few rows per token, so it does not need to sit on the
GPU. This example keeps it in system RAM (or on disk) and serves the rest from
**one** card, on the built-in **`llamacpp`** backend, with
[bartowski/Hy4-flash-GGUF](https://huggingface.co/bartowski/Hy4-flash-GGUF):

- `IQ4_XS` on a 96 GB RTX PRO 6000 Blackwell: 87.5 GB for the card, 35.6 GB for
  the table;
- `IQ2_M` on a 24 GB RTX 4090, with the experts of 30 layers in system RAM as
  well.

Then it works as the orders desk of a fictional marine supplier:

1. asks a one-line sum through the SDK's `generate_text()`;
2. **board**: turns `deliveries.csv` into a one-page web dashboard with charts,
   saved to `outputs/board.html`;
3. **scan**: compares a noisy scan of a delivery note with the purchase order
   and lists the differences as JSON (four are planted), plus the column total;
4. **agreement**: finds three clauses in one 16,982-token supply agreement;
5. **agent**: handles a late, incomplete delivery with four tools that run **on
   your side**: read the order, read the agreement, claim the credit, request
   the missing items (the right credit is EUR 1,391.40).

Scan, agreement and agent are graded against `truth.json` or the known answer.
For the board the script only checks that the page is complete: open it and
look. Everything is saved to `outputs/`.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `prepare_worker.sh` | Run once on the worker: prebuilt llama.cpp b13710 plus the CUDA runtime libraries of the same release. |
| `deliveries.csv`, `delivery-note-scan.png`, `purchase-order.txt`, `supply-agreement.txt`, `truth.json` | Synthetic inputs and their answers. All names are fictional. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |

## Compatibility

- SDK: local build in this repo. Language: Python >= 3.9.
- Placement: private (NVIDIA). Backend: `llamacpp` b13710. Policy: fixed.
- CUDA 13 driver. Disk: about 130 GB for `IQ4_XS`, 95 GB for `IQ2_M`.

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

On a 24 GB card:

```bash
HY4_QUANT=IQ2_M HY4_ENGRAM=disk HY4_CONTEXT=32768 \
  HY4_EXTRA_ARGS="--n-cpu-moe 30 -t 12" python main.py
```

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
Hy4 Flash](https://docs.inferencekey.com/en/deploy/hy4-flash/).

## What we measured (2026-12-25)

Through the InferenceKey endpoint, with Tencent's sampling (temperature 0.9,
top_p 1.0). Thinking on, except for the board.

| | RTX PRO 6000 96 GB | RTX 4090 24 GB |
| --- | --- | --- |
| Build | IQ4_XS, 128K context | IQ2_M, 32K context, experts of 30 layers in RAM |
| Ready, weights and engine already on disk | 17.8 to 23.8 s | 17.9 s |
| GPU memory peak | 90,039 MiB | 23,538 MiB |
| One request at a time (one slot) | 74 to 76 tok/s | 22 to 23 tok/s |
| Board, thinking off | 62.1 s | 167.2 s |
| Scan against order | 13.8 s | 30.3 and 32.0 s |
| Agreement, 16,982 tokens, not cached | 13.3 and 14.9 s | 61.0 s |
| Late delivery, whole tool loop | 26.4 s | 52.9 and 62.3 s |

The board, scan and tool-loop times on the PRO 6000 come from a server started
with four slots (`HY4_PARALLEL=4`), where a lone request ran at 59 to 62 tok/s.
Four short requests at once gave 172 tok/s in all.

**Table in RAM or on disk?** We saw no slowdown from leaving it on a fast local
disk: 74.4 tok/s against 75.7 with the table in RAM (one run each, different
prompts). In RAM the server held about 36 GB of file data. On disk it held
1.2 GB, and read 1.3 GB in total while it answered about 107,000 tokens of
prompts. A slower disk may behave differently.

**Long context.** A 89,948-token agreement (`IQ4_XS`): three clauses of three
in both runs, first word after 30.5 and 37.2 s. That file is not included.

**Quality.** With `-ub 2048`, every graded run was right: 14 of 14 on the PRO
6000 at 4 bits and 5 of 5 on the RTX 4090 at 2 bits (scan, agreement and
agent). These are small tasks on synthetic data, not a benchmark, and too few
runs to say that 2 bits costs nothing.

**The board is the weak spot.** All four pages showed the right totals and the
right line chart, but in two of them the bar chart had **no bars**: one of
three pages at 4 bits (a sign error gave the bars a negative height) and the
only page at 2 bits (a variable name used twice gave `NaN` positions). Both
were written with thinking off. Look at the page before you share it.

## Which GPU do I need?

| GPU | Configuration | GPU peak | Speed | Right |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 96 GB | `IQ4_XS`, 128K context | 90,039 MiB | 74 to 76 tok/s | 14 of 14 |
| RTX 4090 24 GB | `IQ2_M`, 32K, `--n-cpu-moe 30` | 23,538 MiB | 22 to 23 tok/s | 5 of 5 |
| RTX 4090 24 GB | `IQ2_M`, 32K, `--n-cpu-moe 42` (all experts in RAM) | 9,522 MiB | 18.8 tok/s | 1 of 1 |

The last row used under 10 GB of the card, but we did not run it on a smaller
one. The RTX 4090 host had a Ryzen 9 7950X and 61 GB of RAM for the worker. The
model files took 41 GB of it with 30 layers of experts in RAM, and 55 GB with
all of them. With experts in RAM, the CPU and the memory speed matter as much
as the card.

## Things to know

- **Images need `-ub 2048`.** With the default micro-batch of 512 our scan
  failed with `failed to find a memory slot for batch of size 1584` and
  `failed to process mtmd chunk`. `main.py` sets it. Larger images can still
  fail: see llama.cpp issue
  [#33799](https://github.com/ggml-org/llama.cpp/issues/33799).
- **Thinking can run long.** With thinking on, the board had written no page
  after about 14,000 tokens and 195 seconds, and we stopped it. `main.py` turns
  it off for that step.
- **AngelSlim's `IQ2_AH` GGUF does not load on stock llama.cpp b13710**:
  `tensor 'per_layer_token_embd.weight' of type f8_e4m3 requires a weight
  scale`. See issue
  [#35059](https://github.com/ggml-org/llama.cpp/issues/35059). Its card points
  to a separate branch, which we did not try.
- The prebuilt llama.cpp needs the CUDA runtime of the same release. Without it
  the server starts and silently runs on the CPU: `prepare_worker.sh` installs
  both.
- **License:** Tencent Hy License 1.0, based on Apache 2.0. Companies that sell
  access to models need a separate license above US$50 million of yearly
  revenue, or for a product with more than 100 million monthly users. Read it
  before you ship.
- Not tried: contexts over 90K tokens, real scans, the DFly2 drafter, other
  GGUF sizes, cards smaller than 24 GB.

## Cost & cleanup

`main.py` reserves one GPU on your worker while the workload exists and deletes
it on exit. If you keep it with `IK_KEEP_ALIVE=1`, delete the workload in the
panel or with `mgmt.delete("hy4-flash")`.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Empty answer to an image, `failed to process mtmd chunk` in the server log | the image does not fit in one micro-batch | keep `-b 2048 -ub 2048` |
| Ready, but very slow and 0 MiB on the GPU | CUDA runtime libraries missing | run `prepare_worker.sh` again |
| Out of memory on the card | too many experts on the GPU | raise `--n-cpu-moe` in `HY4_EXTRA_ARGS`, or lower `HY4_CONTEXT` |
| Not enough system RAM | table and experts both resident | `HY4_ENGRAM=disk` |

---
See [CONTRIBUTING.md](../CONTRIBUTING.md) and the
[tokens & placement overview](../README.md#tokens).
