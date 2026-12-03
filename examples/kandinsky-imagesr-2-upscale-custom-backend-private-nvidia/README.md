# Kandinsky ImageSR 2.0 image upscaling (custom backend, private NVIDIA)

Serves [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
(Kandinsky Lab, MIT; the bundled VAE comes from FLUX.1-schnell, Apache-2.0), a
**one-step diffusion super-resolution model**. One checkpoint does three jobs:

- **x1**: enhance an image at its own size (JPEG repair, soft focus),
- **x2** and **x4**: upscale.

It is a 50-block Kandinsky 5 transformer (BF16, 7.39 GiB on disk) that works on
1024-pixel output tiles with a 25 % overlap, so the output size is limited by
time and host memory, not by the card: 2048 x 2048 in, 8192 x 8192 out.
`creativity` (0 to 8, default 4) sets how much it may redraw.

No built-in backend serves it, so this example ships a **custom Python backend**
that runs the authors' own Diffusers pipeline (`kandinsky_image_sr`, pinned to
commit `328b8a2e` of [github.com/kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr),
weights at revision `124c46de`), publishes it to your tenant and deploys it on
your NVIDIA worker. One request = one image in, one image out.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs on CPython 3.12
  (the worker provisions it with `uv`: torch 2.14.1 + CUDA 13.0, diffusers 0.43.0)
- Placement: private NVIDIA GPU, NVIDIA driver 580 or newer (CUDA 13.0 wheels).
  **16 GB** runs everything as shipped (tested on a real RTX 5080). **12 GB** and
  **8 GB** budgets worked under memory caps with the settings below (emulated on
  the RTX 5080, no real 8 or 12 GB card was in stock). About 15 GB of disk (venv
  5.5 GB, weights 8.1 GB, plus 4.2 GB for the GGUF file).
- Backend: custom (`kandinsky-imagesr`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Kandinsky ImageSR 2.0](https://docs.inferencekey.com/en/deploy/kandinsky-imagesr-2/).

## What we measured (2026-12-03, one RTX 5080 16 GB)
Warm calls, BF16, PyTorch SDPA, eager (no compilation), one tile at a time.
"GPU time" is the pipeline call; the round trip adds JPEG/PNG encoding and the
transfer through the endpoint.

| | Value |
| --- | --- |
| Ready after `ensure()` on a fresh worker | **100 s** (venv 73 s, weights 8.1 GB in 11 s, load 9 s, warm-up 1.6 s) |
| One 1024 x 1024 tile (x4 from 256, x1 at 1024 is one tile too) | **0.92 s** GPU time, 2.1 to 3.8 s round trip |
| 640 x 427 to 2560 x 1708 (x4, 6 tiles) | 5.46 s GPU, 8.4 s round trip |
| 2048 x 2048 to 4096 x 4096 (x2, 25 tiles) | 22.7 s GPU, 28.9 s round trip |
| **2048 x 2048 to 8192 x 8192 (x4, 121 tiles)** | **109.6 s** GPU, 124 s round trip |
| Peak GPU memory | 13.1 GB on the card for one tile (11.2 GiB in PyTorch); **14.1 GB** for the 8K output |

The authors report 7.96 s (eager) and 4.04 s (compiled, FlashAttention-3) for a
1024 to 4096 x4 on an H100, and 19.56 s for 2048 to 8192 on one compiled H100.

Smaller budgets (PyTorch memory capped on the RTX 5080, same inputs; outputs
compared with the uncapped run: 48 to 67 dB PSNR, same text):

| Budget | Settings | 8K output (2048 to 8192) | Peak on the card |
| --- | --- | --- | --- |
| 16 GB (real RTX 5080) | as shipped | 109.6 s | 14.1 GB |
| 12 GB cap | as shipped | small images fine; **8K out of memory** | |
| 12 GB cap | `KSR_COMPILE_VAE_DECODER=1` | **98.6 s** | 11.3 GB |
| 12 GB cap | `KSR_TRANSFORMER=gguf-q8` | 114.9 s | 10.4 GB |
| 8 GB cap | GGUF, or BF16 with `KSR_OFFLOAD=model` | out of memory at the first tile | |
| **8 GB cap** | `KSR_TRANSFORMER=gguf-q8` + `KSR_COMPILE_VAE_DECODER=1` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | **103.7 s** | 7.2 GB |
| 6 GB cap | same as the 8 GB row | out of memory at the first tile | |

What we saw in the output (our own images, one run each):
- Large text and edges come out clean. Small text is the risk: on a proof
  label we drew, creativity 0 and 4 kept "Order 4471-B", creativity 8 turned it
  into "4471-8", and a line of 5-pixel characters came out sharp but wrong at
  every level. Keep creativity low on anything with text, and check numbers.
- x1 on a JPEG saved at quality 12: crisper edges, but 8 x 8 blocks stay visible
  in flat areas.

## Prerequisites
- An SDK token (`ik_sdk_`) and an API key (`ik_live_`) for the project, see
  [Tokens](../README.md#tokens).
- A dashboard session token and your tenant id, to publish the backend (or
  upload `dist/*.tar.gz` in the dashboard).
- An NVIDIA worker as above, assigned to the project; its id goes in `IK_WORKER_ID`.

## How to run
```bash
cp .env.example .env      # fill in real values
pip install requests      # plus the local SDK build
python publish.py         # once: packages backend.py and uploads it to your tenant
python main.py photo.jpg  # or no argument: sample-input.jpg
```
`main.py` runs x4 at creativity 4, x4 at creativity 0 and x1 at creativity 4,
and writes the results to `outputs/`. Set `IK_KEEP_ALIVE=1` to keep the
workload afterwards. For a 12 GB or 8 GB card, set the variables from the table
in `.env` before `main.py`: they reach the backend through the workload's
`config.env`.

## The request
`POST /endpoint/<project>/kandinsky-imagesr/v1/images/generations` with JSON:
```json
{"image": "<base64 JPEG or PNG, or a data URL>", "upscale_factor": 4, "creativity": 4}
```
```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/kandinsky-imagesr/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 photo.jpg)\", \"upscale_factor\": 4, \"creativity\": 2}"
```
Optional fields: `one_step_t` (a raw timestep from the model's list, instead of
`creativity`), `overlap` (default 0.25), `output_format` (`jpeg` default, `png`,
`webp`), `crop` (`[x, y, w, h]` in output pixels: also return that region at
100 %), `save_full` (`true`: also write the full PNG on the worker's disk).
The answer is the OpenAI images shape, `data[0].b64_json` (and `data[1]` for the
crop), plus `width`/`height` (the full output), `returned_width`/`returned_height`,
`seconds`, `tiles`, `vram_peak_mib`, `torch_peak_mib`, `output_format` and
`output_quality`.

## Notes
- **Large outputs do not fit one response.** The answer travels in one message
  of at most 8 MB that carries the image about twice, so the backend keeps the
  encoded result under about 3.3 MB: PNG if it fits, else JPEG at falling
  quality, else a smaller preview (our 8K output came back as a 4096 x 4096 JPEG
  q80 plus a 1600 px crop; the full PNG is 84 MB). Use `save_full` and fetch the
  file from the worker, or upscale in parts.
- Send inputs as JPEG, about 2 MB at most (the request travels in the same kind of message).
- Inputs up to 2048 x 2048, outputs up to 8192 x 8192 (backend limits; the
  pipeline itself has none).
- One image at a time per worker (the backend serializes calls).
- `KSR_COMPILE_VAE_DECODER=1` adds a compile on the first call (about 20 s on
  the 5080) and was also the fastest setting we measured.
- Not covered: FlashAttention, the INT8 and W4A8 ConvRot files, two-GPU tiles,
  CPU inference.

## Files
- `backend.py`: the custom backend (setup downloads the weights; runs the authors' pipeline)
- `publish.py`: packages and uploads the backend
- `main.py`: deploys and runs three upscales of one image
- `sample-input.jpg`: 512 x 341 version of a public-domain NASA photo
  ([KSC-20190501-PH_KLS01_0146](https://images.nasa.gov/details/KSC-20190501-PH_KLS01_0146))
- `requirements.txt`: the backend's venv
- `.env.example`: placeholders only
