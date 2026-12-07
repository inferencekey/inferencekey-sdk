# Unlimited-SVG on vLLM: redraw a raster image as editable SVG code

Baidu's **Unlimited-SVG** (MIT) looks at an image and writes it back out as
SVG source: shapes, colours, named layers and real `<text>` elements. It is a
3.3B-parameter mixture of experts with about 0.5B parameters active per
token, built on DeepSeek-OCR's DeepEncoder, which reads a whole 2048 x 2048
image as 1,024 vision tokens. This example serves it with the `vllm` backend
on one private NVIDIA GPU and converts images (a logo by default) to `.svg`
files, streaming the answer back through the OpenAI-compatible endpoint.

| | |
| --- | --- |
| Model | [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) @ `b6398465` (BF16, one 6.67 GB file) |
| Backend | `vllm`, **vLLM 0.33.0** with the model card's pins and processor setting (installed once by `prepare_worker.sh`) |
| GPU | one NVIDIA GPU with a CUDA 13 driver; measured on an RTX 4090 24 GB, 10 to 16 GB settings measured under a memory cap on the same card |
| Input | one `image_url` part (PNG data URL, padded to 2048 x 2048) and the text `<image> SVG:` |
| Output | the SVG document as the assistant message (hundreds to tens of thousands of tokens) |
| License | MIT |

## What it does

`main.py`:

1. `ensure()` a `vllm` workload with the model card's command
   (`--max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.8`,
   `--no-enable-prefix-caching --mm-processor-cache-gb 0`, CUDA graphs for
   decode only, and the card's two environment variables) and
   `vllm_version="0.33.0"`;
2. waits until it is ready;
3. for each image: pads it like the authors' client (alpha on white, long
   edge 2048, centred on a gray 2048 x 2048 canvas), streams one request with
   greedy decoding (`temperature 0`, `top_k 0`, `repetition_penalty 1`), cuts
   the `<svg>...</svg>` out of the answer, checks that it is well-formed XML
   and writes `outputs/<name>.svg`, plus `outputs/summary.json` with the
   timings;
4. deletes the workload unless `IK_KEEP_ALIVE=1`.

`sample-logo.jpg` is a fictional bakery logo saved as a 300 px, quality 35
JPEG: the kind of file a customer sends from a phone. It shows the model's
weak spot (see "What it got right and wrong").

## Run it

```bash
# 1. Once, on the worker host (root): vLLM 0.33.0 with the card's pins and
#    processor setting, in the venv the worker uses for this workload.
bash prepare_worker.sh

# 2. Here, with the Python binding installed (maturin develop from ../../bindings/python):
pip install -r requirements.txt
cp .env.example .env          # tokens, project, IK_WORKER_ID
python main.py                # the bundled sample logo
python main.py logo.png plan.png chart.png
USVG_TEMPERATURE=0.3 python main.py drawing.png   # technical drawings
USVG_TEMPERATURE=0.6 python main.py photo.jpg     # photos and natural scenes
```

## A request

```bash
IMG=$(python -c "import base64,io,sys;from PIL import Image,ImageOps;b=io.BytesIO();ImageOps.pad(Image.open(sys.argv[1]).convert('RGB'),(2048,2048),color=(127,127,127)).save(b,'PNG');print(base64.b64encode(b.getvalue()).decode())" logo.png)
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/unlimited-svg/v1/chat/completions" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d @- <<EOF | python -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > logo.svg
{"model": "baidu/Unlimited-SVG", "temperature": 0, "top_k": 0, "repetition_penalty": 1, "max_tokens": 30000,
 "messages": [{"role": "user", "content": [
   {"type": "image_url", "image_url": {"url": "data:image/png;base64,$IMG"}},
   {"type": "text", "text": "<image> SVG:"}]}]}
EOF
```

## What we measured (NVIDIA RTX 4090 24 GB, 2026-12-07)

Through the endpoint of a local InferenceKey manager, one request at a time,
streaming. Every request used 1,060 prompt tokens (the image plus the text).

| Input | Temperature | Tokens out | First token | Total | Tokens/s | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Logo, clean 1024 px PNG | 0 | 839 | 0.74 s | 2.5 s | 474 | shapes and colours right, 3 of 3 words as `<text>` |
| Same logo, 300 px JPEG q35 (`sample-logo.jpg`) | 0 | 905 | 0.89 s | 2.8 s | 473 | 2 lettering errors (below) |
| Floor plan, 1600 px | 0 | 951 | 0.71 s | 2.7 s | 471 | 20 of 21 labels as `<text>` |
| Bar chart, 1400 px | 0 | 600 | 0.59 s | 1.8 s | 485 | 13 of 13 labels and values |
| Authors' tank drawing (CAD, 2000 px) | 0 | 30,000 (cap) | 0.65 s | 216.0 s | 139 | **looped**, no closing `</svg>` |
| Same drawing | 0.3 | 9,473 | 0.67 s | 35.4 s | 273 | complete, 93 `<text>` elements |
| Authors' city photo | 0 / 0.5 | 15,667 / 15,392 | 0.96 / 0.91 s | 74.4 / 73.3 s | 213 | complete, about 330 to 375 paths |

- Ready: `ensure()` to ready in **225.8 s** on a prepared worker (weights and
  venv on disk): worker checks 24 s, then vLLM 200 s, of which weights 1.4 s,
  `torch.compile` 12.2 s and `init engine (profile, create kv cache, warmup
  model) took 129.84 s`. Later starts of the same vLLM on the same pod took
  54 to 81 s.
- Decode speed falls with the length of the answer: about 470 tokens/s for
  SVGs under 1,000 tokens, 273 at 9,500, 213 at 15,700.
- Greedy decoding is deterministic: the same image gave byte-identical SVGs
  across runs and memory settings.

### What it got right and wrong

- Clean logo, chart and floor plan: text comes back as real `<text>` elements
  with the right words (36 of 37 labels across the three), in named groups.
- Floor plan: it dropped the red "You are here" label, drew its arrow black,
  and turned the white door gaps into dark strokes across the corridor.
- The 300 px JPEG of the logo: the top word was moved above the badge (white
  on white) and the bottom word written twice. Ask customers for the original
  file.
- The authors' CAD drawing looped at temperature 0 (one `<path>` repeated
  139 times until the 30,000-token cap). At 0.3, as the authors suggest for
  CAD (0 to 0.3), it finished. The model card suggests 0.5 to 0.8 for photos.

## Which GPU

Peak memory from `nvidia-smi` (1 s samples). vLLM reserves memory up front, so
the peak follows `--gpu-memory-utilization`, not the model. The 10 to 16 GB
rows are the same RTX 4090 with vLLM limited to that budget, not smaller cards.

| GPU or budget | Configuration | Peak memory | Time per output | Output OK? | Real card or emulated |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 24 GB | card default, util 0.80, context 32,768 | 20,042 MiB | logo 2.5 s, photo 74 s | yes | real |
| 16 GB budget | util 0.65, context 32,768 | 16,430 MiB | same | yes, identical SVGs | emulated on the 4090 |
| 12 GB budget | util 0.49, context 32,768 | 12,576 MiB | same | yes, identical SVGs | emulated on the 4090 |
| 10 GB budget | util 0.41, context 32,768 | 10,650 MiB | same | yes, identical SVGs | emulated on the 4090 |
| 8 GB budget | util 0.33, context 16,384 | - | - | **no**: `0.94 GiB KV cache is needed, which is larger than the available KV cache memory (0.89 GiB)` | emulated on the 4090 |
| 8 GB budget | util 0.33, context 15,360 | 8,724 MiB | same (CAD at 0.3: 34.1 s) | yes, identical SVGs | emulated on the 4090 |
| RTX 5080 16 GB | util 0.80, context 32,768 | - | - | not confirmed: the engine stopped while FlashInfer JIT-built its `fused_moe_120` kernel, then the host stopped answering | real (inconclusive) |

- vLLM went over its budget by 460 to 620 MiB on every rung (CUDA context),
  so the 8 GB setting does not fit a real 8 GB card as is. With a 15,360-token
  context, answers are limited to about 14,000 tokens: fine for logos, plans,
  charts and drawings, not for long photo SVGs (15,700 tokens in our test).
- The KV cache costs about 60 KB per token (12 layers): 2 GB for 32K tokens.

## Things to know

- **Use the card's processor setting.** Stock vLLM reads DeepSeek-OCR images
  as tiles (1024 base, 640 tiles); the model expects one 2048 x 2048 view
  without tiles. `prepare_worker.sh` applies the card's patch.
- The answer is the SVG itself, often thousands of tokens: stream it, give
  `max_tokens` room (30,000 by default) and check that `</svg>` arrived.
- The model sizes its SVG to the padded square (`viewBox="0 0 1024 1024"`
  here), with the image centred: crop or set a `viewBox` if you need the
  original aspect ratio.
- Layer names are invented by the model (for example `id="hudak-emblem"`
  on a bakery logo): rename them if they matter.
- `--max-num-seqs 1` (the card's value) serves one image at a time. We did
  not test concurrency.

## Troubleshooting

- `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'` when
  starting vLLM by hand: put the venv's `bin` on `PATH` (the worker installs
  ninja itself for the workload).
- `ValueError: To serve at least one request with the model's max seq len ...`
  on a small budget: lower `USVG_CONTEXT` (15,360 at an 8 GB budget) or raise
  `USVG_GPU_UTIL`.
- An SVG that never closes (`incomplete SVG`) on a technical drawing: raise
  `USVG_TEMPERATURE` to 0.3.
- Re-running `main.py` while the workload is already serving may wait at
  "worker assigned; checking readiness" (a known issue of the readiness
  stream for fixed workloads on a private worker). Call the endpoint directly
  (see "A request"), or delete the workload and run again.

## Cost & cleanup

The workload is `fixed` on your own worker: it keeps the GPU until deleted.
`main.py` deletes it at the end unless `IK_KEEP_ALIVE=1`.
