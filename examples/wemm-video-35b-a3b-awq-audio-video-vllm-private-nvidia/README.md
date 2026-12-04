# WeMM-Video-35B-A3B (AWQ) on vLLM: ask what a video shows and what it says

Tencent's **WeMM-Video** is an Apache-2.0 family (2B, 4B, 9B and a 35B-A3B
mixture of experts) that answers questions about what is **seen and heard** in
a video: it takes the frames and the original soundtrack in one request, plus
images, audio or text on their own. This example serves the official
**AWQ W4A16** build of the 35B-A3B model (22.69 GiB of weights) with the
`vllm` backend on one private 48 GB NVIDIA GPU, and uses it to check a product
video: does what the presenter says match what the slides show?

| | |
| --- | --- |
| Model | [`tencent/WeMM-Video-35BA3B-AWQ`](https://huggingface.co/tencent/WeMM-Video-35BA3B-AWQ) @ `862079fe` |
| Backend | `vllm`, the authors' **patched vLLM 0.18.0** (installed once by `prepare_worker.sh`) |
| GPU | one NVIDIA GPU with 48 GB (measured: NVIDIA A40 48 GB, Ampere) |
| Input | `video_url` content parts (MP4 as a data URL), `use_audio: true` for frames + soundtrack |
| License | Apache 2.0 |

## What it does

`main.py`:

1. `ensure()` a `vllm` workload with the model card's AWQ command
   (`--max-model-len 8192`, `--mamba-ssm-cache-dtype float32`,
   `--limit-mm-per-prompt`, the card's video sampling: 2 fps, 4 to 16 frames,
   262,144 pixels per clip) and `vllm_version="0.18.0"`;
2. waits until it is ready;
3. asks the authors' text example through the SDK (`generate_text`);
4. sends the authors' Apollo 11 clip with its soundtrack (their `video-audio`
   case, fetched from their repo at a pinned commit);
5. sends `product-demo.mp4` (a 12 s fictional product video made for this
   example: two slides and a presenter voice that contradicts them on price,
   colours, shipping and delivery) twice, frames only and frames + soundtrack,
   with the same question;
6. saves everything to `outputs/answers.json` and deletes the workload unless
   `IK_KEEP_ALIVE=1`.

## Run it

```bash
# 1. Once, on the worker host (root): the patched vLLM in the venv the worker uses.
bash prepare_worker.sh

# 2. Here, with the Python binding installed (maturin develop from ../../bindings/python):
pip install -r requirements.txt
cp .env.example .env    # fill in the token, the API key, the project and the worker id
python main.py
```

Why `prepare_worker.sh`: WeMM-Video needs the authors' overlay on top of vLLM
0.18.0 (new model classes, the audio and video loaders, the chat template
changes). The script follows their
[manual install and patch recipe](https://github.com/Tencent/WeMM-Video/blob/main/patch/README.md#manual-install-and-patch)
inside `<runtime>/venvs/vllm-e5f801aef551b9a9`, the venv the worker derives for
`backend=vllm, vllm_version=0.18.0`, so the worker finds vLLM 0.18.0 already
importable and launches it. It also installs ffmpeg and registers the CUDA 12
NPP libraries that TorchCodec needs. Measured: 80 s on the GPU host.

## A request

```bash
VIDEO=$(base64 -w0 product-demo.mp4)
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/wemm-video-35b/v1/chat/completions" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d @- <<JSON
{"model": "tencent/WeMM-Video-35BA3B-AWQ", "max_tokens": 200, "temperature": 0,
 "chat_template_kwargs": {"enable_thinking": false},
 "messages": [{"role": "user", "content": [
   {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,$VIDEO", "use_audio": true}},
   {"type": "text", "text": "What price is written on screen, and what price does the speaker say? Do they match?"}]}]}
JSON
```

Answer we got (1.35 s): *"The price written on screen is €49. The speaker says,
"Today it costs just thirty nine euros." These do not match: the on-screen
price is €49, while the speaker states €39."*

Media goes inline as a data URL; keep each request under 8 MiB (the endpoint's
body limit), which is about 5.5 MB of MP4 after base64.

## What we measured (NVIDIA A40 48 GB, 2026-12-04)

| | |
| --- | --- |
| Ready on a fresh worker | **288.5 s** from `ensure()` (venv prepared and weights cached before): weights 22.0 s, 22.82 GiB on the GPU, `torch.compile` 29.6 s, engine init 143.6 s |
| Weights download | 24.4 GB in 32 s (hf_xet) |
| GPU memory | 43,007 MiB peak at `--gpu-memory-utilization 0.90`; KV cache 16.0 GiB = 209,088 tokens |
| Decode speed | about **94 tokens/s** per request |
| 12 s clip, frames + soundtrack | 659 prompt tokens; first token about 1.0 s |
| Transcribe the clip's speech | **1.33 s**, word for word |
| One direct question about the clip | **1.3 to 1.5 s** |
| Full four-claim check of the clip | 9.5 s (800 tokens of answer) |
| Authors' cases | text 0.83 s, image 2.26 s, audio 0.99 s, video 2.87 s, video + audio 2.97 s |

The first request after the server starts took about 61 s (a one-time warm-up
we saw on every start); later requests run at the speeds above.

### What it got right and wrong on the product video

- Frames + soundtrack, open question ("list every claim ... do screen and voice
  agree?"): it transcribed every spoken claim and flagged **3 of 4**
  contradictions (colours, shipping, delivery). On the price it quoted "thirty
  nine euros" and still said it agrees with the €49 on screen, in all 7
  open-ended runs we made (one in thinking mode, two under memory caps).
- Asked directly about the price, it was right every time (6 of 6).
- Frames only (`use_audio: false`): it read all four slide claims and said
  there is no voice to compare, which is right.

For a checklist, ask one question per claim rather than one open question.

## Which GPU

Measured with the same five requests on every rung (direct `vllm serve`, same
flags as `main.py` except the memory share). An emulated rung caps the memory
vLLM may use on the 48 GB A40 with `--gpu-memory-utilization`; a real card is
the card itself.

| GPU or cap | Model and configuration | Peak VRAM | Time per output | Output OK? | Real or emulated |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA A40 48 GB** | 35B-A3B AWQ, util 0.90 | 43,274 MiB | 94 tok/s; full check 9.5 s; one question 1.4 s | yes | **real** |
| 32 GB cap | 35B-A3B AWQ, util 0.71 | 34,247 MiB serving, 35,997 peak | 94 tok/s; full check 9.6 s | same answers, but over 32 GB: inconclusive | emulated |
| 32 GB cap | 35B-A3B AWQ, util 0.64 (KV 58,080 tokens) | 30,825 MiB serving, 35,047 at load | 94 tok/s; full check 9.7 s | same answers, but over 32 GB while loading: inconclusive | emulated |
| 24 GB cap | 35B-A3B AWQ, util 0.48, `--cpu-offload-gb 6` | 19,478 MiB | - | **no**: `AssertionError: Cannot re-initialize the input batch when CPU weight offloading is enabled` | emulated |
| 24 GB cap | **9B-FP8**, util 0.48 (weight-only FP8 via Marlin on Ampere) | 22,997 MiB | 58 tok/s; full check 10.2 s | yes (3 of 4, see below) | emulated |
| **RTX 4090 24 GB** | **9B-FP8**, util 0.90 (native FP8) | 23,028 MiB | 55 tok/s; full check 9.5 s; one question 1.5 s | yes (3 of 4, see below) | **real** |
| 16 GB cap | 9B-FP8, util 0.31 | 15,665 MiB | - | **no**: `Available KV cache memory: -0.76 GiB` | emulated |

- **35B-A3B AWQ:** the 48 GB card is the smallest that we can vouch for. A 32 GB
  card (RTX 5090) is likely but not proven: the memory cap does not cover the
  load-time peak. CPU offload does not work for this hybrid model in vLLM 0.18.
- **9B-FP8** (`tencent/WeMM-Video-9B-FP8`, 14.1 GB): a real RTX 4090 runs it.
  To use it, set `MODEL = "tencent/WeMM-Video-9B-FP8"` and its revision
  `9d19b19d99a754ecce732ddd2f8992ec76973d2c`; the same venv serves it.
- Quality on our clip: the 9B caught the price contradiction the 35B missed,
  but missed the colours one ("not mentioned in the audio"), so it also scored
  3 of 4, in both of its runs. Direct questions were right on both models.

## Things to know

- **Patched runtime only.** Stock vLLM does not know the architecture
  (`WeMMVideoForConditionalGeneration`); use `prepare_worker.sh` or the
  authors' Docker images.
- **8,192 tokens of context** with the card's video sampling (16 frames at
  most). Longer clips or denser sampling need a larger `--max-model-len` and
  more memory; see the authors' [serving guide](https://github.com/Tencent/WeMM-Video/blob/main/docs/serving.md#video-sampling-and-memory).
- **Thinking mode** (`chat_template_kwargs.enable_thinking: true`) answered the
  same on our clip; the server returned no separate reasoning field.
- The AWQ build runs on Ampere through the Marlin kernels
  (`CompressedTensorsWNA16MarlinMoEMethod`).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Worker installs a plain `vllm==0.18.0` and the model fails to load | `prepare_worker.sh` did not run on that worker, or the venv path differs (the worker logs `venv_key`) |
| `libnppicc.so.12: cannot open shared object file` | the NPP step of `prepare_worker.sh` (ldconfig) did not run |
| 413 or a dropped request with a large video | the request body is over 8 MiB: shorten or re-encode the clip |
| First request takes about a minute | one-time warm-up after the server starts; send a small request first |
