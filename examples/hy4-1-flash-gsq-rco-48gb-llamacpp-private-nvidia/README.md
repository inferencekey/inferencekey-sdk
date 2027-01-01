# Hy4.1 flash 220B on one 48 GB card, with a searched 2.25-bit GGUF (llama.cpp)

**Hy4.1 flash** is Tencent's open-weights multimodal model (text and images in):
a mixture of experts with a 155.5B-parameter backbone, about 12B active per
token, plus **Engram**, a 63.5B-parameter table of two- and three-token phrases
that the model looks up instead of computing.

[ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF)
does not use one quantization type for the whole model: a search picks one for
every tensor, under a size budget. Its smallest build, `IQ2_XXS`, averages 2.25
bits per weight, so **43.66 GB** of weights go to the card. The Engram table is
a second file (126.72 GB) that llama.cpp loads with `--ple` and reads from disk.

This example serves it on the built-in **`llamacpp`** backend from **one 48 GB
card**, or from a 24 GB or 16 GB card with part of the experts in system RAM.
Then it works as the orders desk of a fictional marine supplier:

1. asks a one-line sum through the SDK's `generate_text()`;
2. **board**: turns `deliveries.csv` into a one-page web dashboard, saved to
   `outputs/board.html`;
3. **scan**: compares a noisy scan of a delivery note with the purchase order
   and lists the differences as JSON (four are planted), plus the column total;
4. **agreement**: finds three clauses in one 16,982-token supply agreement;
5. **agent**: handles a late, incomplete delivery with four tools that run **on
   your side** (the right credit is EUR 1,391.40).

Scan, agreement and agent are graded against `truth.json` or the known answer.
For the board the script only checks that the page is complete: open it and look.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `prepare_worker.sh` | Run once on the worker: prebuilt llama.cpp b13880 with its CUDA runtime, and the model files. |
| `deliveries.csv`, `delivery-note-scan.png`, `purchase-order.txt`, `supply-agreement.txt`, `truth.json` | Synthetic inputs and their answers. All names are fictional. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |

## Compatibility

- SDK: local build in this repo. Language: Python >= 3.9.
- Placement: private (NVIDIA). Backend: `llamacpp` b13880. Policy: fixed.
- CUDA 13 driver. Disk: about 175 GB, on an SSD.
- llama.cpp needs the `--ple` option and the `Q1_0` type. b13880 has both.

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

Smaller cards, same files (`-t` is the number of CPU threads):

```bash
HY41_EXTRA_ARGS="--n-cpu-moe 29 -t 10" python main.py   # 24 GB
HY41_EXTRA_ARGS="--n-cpu-moe 37 -t 12" python main.py   # 16 GB
```

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
Hy4.1 flash](https://docs.inferencekey.com/en/deploy/hy4-1-flash/).

## Which GPU do I need?

Measured on 2027-01-01 through the InferenceKey endpoint, one request at a time,
32K context, images on, Tencent's sampling (temperature 0.9, top_p 1.0).

| | A40 48 GB | RTX 4090 24 GB | RTX A4000 16 GB |
| --- | --- | --- | --- |
| Experts in system RAM | none | first 29 layers | first 37 layers |
| GPU memory peak | 45,247 MiB | 23,134 MiB | 14,763 MiB |
| Speed (1,024 tokens of prose) | 41 tok/s | 21 tok/s | 12 tok/s |
| Scan against order | 27.7 to 36.5 s | 59.1 s | 100.1 s |
| Agreement, 16,982 tokens, not cached | 39.0 s | 63.5 s | 114.5 s |
| Board, thinking off | 87.6 to 100.3 s | not measured (199.9 s on this card with the 16 GB settings) | cut at 300 s |

All three are real cards. With experts in RAM, the CPU and the memory speed
matter as much as the card. The server process had 38 GB of file data resident
with the 16 GB settings (on a host with 62 GB for the worker).

**48 GB is tight.** llama.cpp saw 45,490 MiB on the A40, so the default settings
leave about 240 MiB. What fits on that card:

| Context | Vision projector | `-ub` | Result |
| --- | --- | --- | --- |
| 32K | GPU | 2048 | works, 45,247 MiB (default) |
| 32K | CPU (`--no-mmproj-offload`) | 2048 | works, 44,113 MiB; the first token of a new image takes about 27 s instead of 3 |
| 64K | CPU | 2048 | works, 44,897 MiB |
| 64K | GPU | 2048 | **loads, then the server dies out of memory on the first image** |
| 96K | none | 2048 | does not load, out of memory |
| 96K | none | 512 | works, 44,714 MiB; an 89,948-token agreement took 160.5 s, 3 of 3 clauses right |

## What we saw

- **Scan: 10 of 10 right.** Every planted difference found, no false alarm.
- **Agreement: 8 of 8 right**, plus the 89,948-token one.
- **Agent: 8 of 12 right without a stop rule.** In three runs the model kept
  searching the agreement for a clause on missing items, with new words each
  time, and never acted before our limit of eight turns. In a fourth it acted
  correctly but ran out of turns before it replied. `main.py` now adds one
  sentence to the system prompt (`AGENT_RULE`): **9 of 9 right with it**, all on
  the A4000. `HY41_AGENT_RULE=0` turns it off. Small samples, one task.
- **Board: 5 of 6 pages worked.** The other was **blank**: one unquoted CSS
  variable in the JavaScript (`stroke:var(--accent)`) stopped the whole script.
  Look at the page before you share it.
- These are small tasks on synthetic data, not a benchmark.

**The drafter.** With `DRAFT=1` in `prepare_worker.sh`, llama.cpp b13880 loads
the model's DFly2.1 drafter without a custom build. One run each, images off:

```bash
HY41_IMAGES=0 HY41_EXTRA_ARGS="-b 512 -ub 512 -ngld 99 --spec-type draft-dfly --model-draft /opt/inferencekey/models/hy41-flash/dfly-Hy4.1-flash-Q8_0.gguf" python main.py
```

It did nothing for free prose (40.8 against 41.5 tok/s) and helped when the
answer quotes the document (59.4 against 35.9 tok/s on the agreement).

## Things to know

- **Requests over five minutes are cut** by the worker version we ran
  (`error decoding response body` after 300 s). With thinking on, the board had
  no page after about 11,600 tokens, so `main.py` turns thinking off for it.
- **Images need a large micro-batch**: `main.py` sets `-ub 2048`.
- The prebuilt llama.cpp needs the CUDA runtime of the same release. Without it
  the server starts and silently runs on the CPU: `prepare_worker.sh` installs both.
- **License:** Tencent Hy License 1.0, based on Apache 2.0, with extra terms for
  large companies that sell access to models. Read it before you ship.
- Not tried: the other three builds, several requests at once, real scans,
  contexts over 90K tokens.

## Cost & cleanup

`main.py` reserves one GPU on your worker while the workload exists and deletes
it on exit. If you keep it with `IK_KEEP_ALIVE=1`, delete the workload in the
panel or with `mgmt.delete("hy41-flash")`. The model files stay on the worker.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Ready, then `backend_unreachable` after an image | the card ran out of memory while working | lower `HY41_CONTEXT`, or add `--no-mmproj-offload` |
| `failed to allocate compute buffers` | context too large for the card | `HY41_IMAGES=0` and `-b 512 -ub 512`, or `--n-cpu-moe` |
| Ready, but very slow and 0 MiB on the GPU | CUDA runtime libraries missing | run `prepare_worker.sh` again |
| The agent searches and never acts | no stop rule in your prompt | keep `AGENT_RULE` and a turn limit |

---
See [CONTRIBUTING.md](../CONTRIBUTING.md) and the
[tokens & placement overview](../README.md#tokens).
