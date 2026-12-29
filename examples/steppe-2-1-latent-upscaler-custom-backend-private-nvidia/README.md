# Steppe 2.1 latent upscaler (custom backend, private NVIDIA)

Serves [Steppe 2.1](https://huggingface.co/TensorForger/Steppe-AyVAE-2D)
(TensorForger, MIT), a **one-step upscaler that works on latents**. The
[AyVAE-2D](https://huggingface.co/TensorForger/AyVAE-2D) codec turns an image
into a 48-channel latent, a small network doubles it in a single step, and the
codec decodes once at the end. Two passes give 4x. It keeps transparency.

- Three sizes of the network: **500M** (default), **100M** and **20M**.
- Two kinds of input: an **image file**, or the **latent of an image generator**
  (FLUX.2, FLUX.1, Qwen-Image, SDXL...), so the generator's own VAE never runs.

No built-in backend serves it, so this example ships a **custom Python backend**
around the authors' `steppe` package (pinned to commit `cc222d13` of
[github.com/TensorForger/ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe),
upscaler weights at revision `e6ff1f3b`), publishes it to your tenant and
deploys it on your NVIDIA worker.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs on CPython 3.10 to 3.12
  (the worker provisions it with `uv`: torch 2.14.1 + CUDA 13.0)
- Placement: private NVIDIA GPU, driver 580 or newer (CUDA 13.0 wheels).
  **8 GB** runs everything below as shipped (tested on a real RTX 3070). About
  1.4 GB of weights for the default size.
- Backend: custom (`steppe-upscaler`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Steppe](https://docs.inferencekey.com/en/deploy/steppe/).

## What we measured (2026-12-28 and 2026-12-29)
Seconds inside the backend (encode, upscale and decode; no file encoding, no
network). One image at a time.

| Input to output | Network, decoder | RTX 3090 24 GB | RTX 3070 8 GB |
| --- | --- | --- | --- |
| 512 x 640 to 2048 x 2560, transparent | 500M, high | 4.21 s | **7.7 s** |
| same | 100M, high | 2.76 s | 5.2 s |
| same | 20M, high | 2.45 s | 4.9 s |
| same | 20M, medium | 0.36 s | 0.59 s |
| 1024 x 1024 to 4096 x 4096 | 500M, high | 10.3 to 10.6 s | 18.1 s |
| 2048 x 2048 to 8192 x 8192 | 500M, high | 43.8 s | **73.0 s** |
| same | 20M, medium | 4.3 s | 7.3 s |

- Ready after `ensure()` on a fresh worker: 39.5 s on the RTX 3090, 170.5 s on
  the RTX 3070 (137 s of it building the Python environment).
- `main.py` through the endpoint on the RTX 3070: 7.63, 5.43 and 4.88 s for the
  three sizes, 9 to 12 s round trip.
- Peak memory of the whole card on the RTX 3070: 6.7 GiB for 2048 x 2560,
  7.4 GiB for 8192 x 8192. The codec picks its tile size to fit, so a bigger
  card shows a bigger peak.

Smaller budgets (PyTorch memory capped on the RTX 3070 with
`STEPPE_VRAM_LIMIT_GIB`, 500M, high decoder; an emulation, not real smaller
cards). Outputs matched the uncapped run (55.8 dB PSNR or better):

| Budget | 2048 x 2560 | 4096 x 4096 |
| --- | --- | --- |
| 5.5 GiB | 7.9 s | 18.2 s |
| 4 GiB | 8.5 s | 19.0 s |
| 3 GiB | 8.9 s | 20.8 s |
| 2 GiB with `STEPPE_OFFLOAD=1` | 9.7 s | **out of memory** |

8192 x 8192 was not tried under a cap.

What we saw in the output:
- **Small text is the risk.** On a label we drew, 4x from 512 x 640 kept the
  brand name and turned the ingredients line into invented letters, with every
  network size, decoder and seed we tried. A plain bicubic resize was blurrier
  and easier to read. From 1024 x 1280 at 2x, every line stayed readable.
- On the authors' own test photos our outputs match the ones they published
  (50 dB PSNR or better). Fur and hair look much sharper than bicubic, but
  bicubic scores higher on PSNR and SSIM on all of them. The authors claim a
  better patch FID, which we did not measure.

## Prerequisites
- An SDK token (`ik_sdk_`) and an API key (`ik_live_`) for the project, see
  [Tokens](../README.md#tokens).
- A dashboard session token and your tenant id, to publish the backend (or
  upload `dist/*.tar.gz` in the dashboard).
- An NVIDIA worker as above, assigned to the project; its id goes in `IK_WORKER_ID`.

## How to run
```bash
cp .env.example .env       # fill in real values
pip install requests       # plus the local SDK build
set -a; . ./.env; set +a   # publish.py reads the environment
python publish.py          # once: packages backend.py and uploads it to your tenant
python main.py cutout.png  # or no argument: sample-input.png
```
`main.py` enlarges one image 4x with the three sizes and writes the results to
`outputs/`. Set `IK_KEEP_ALIVE=1` to keep the workload afterwards.

## The request
`POST /endpoint/<project>/steppe-upscaler/v1/images/generations` with JSON:
```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/steppe-upscaler/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 cutout.png)\", \"upscale_factor\": 2, \"upscaler\": \"500M\"}"
```
Optional fields: `upscale_factor` (1, 2, 4 or 8, default 2), `upscaler`
(`500M`, `100M`, `20M`), `decoder` (`high`, `medium`, `low`), `hff` (0 to 1,
target sharpness), `guidance`, `seed`, `output_format` (`png`, `webp`, `jpeg`),
`crop` (`[x, y, w, h]` in output pixels, also returned at 100 %) and
`save_full` (also writes the PNG on the worker's disk). The answer is the
OpenAI images shape, `data[0].b64_json`, plus the sizes, the seconds of each
stage and the memory peaks.

## Send a latent
Save the generator's final latent as a safetensors file with one tensor called
`latents`, and say which VAE it belongs to in `source`. With Diffusers, ask the
pipeline for `output_type="latent"` and unpack it to `[1, channels, h, w]`:
```python
from safetensors.torch import save_file
save_file({"latents": latents.half().contiguous().cpu()}, "latent.safetensors")
```
```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/steppe-upscaler/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d "{\"latents\": \"$(base64 -w0 latent.safetensors)\", \"source\": \"flux_2\", \"upscale_factor\": 2}"
```
A 1024 x 1280 latent from FLUX.2 Klein (128 x 80 x 64, already normalized, a
1.3 MB file) took 0.24 s to translate and 5.0 s in all to become 2048 x 2560 on
the RTX 3070, and 22.5 s to become 4096 x 5120.

| `source` | Generators | Tested here |
| --- | --- | --- |
| `flux_2` | FLUX.2 | yes, with latents made by FLUX.2 Klein |
| `flux_1` | FLUX.1, Z-Image | yes, our label encoded with that VAE |
| `wan_2_1` | Qwen-Image, Wan 2.1 | same |
| `qwen_image_2_1`, `ming_image` | Qwen-Image 2.1, Ming-Image 0.2 (transparent) | same |
| `sdxl`, `sd_1_5` | SDXL, SD 1.5 | same; small print came out garbled, partly in the VAE itself |

Four more formats have a translator and were not tested: SD 3.5, MiniMax-H3-Image,
KVAE-2D-3.0 and dinac3_96. **Translator weights follow the licence of their
source VAE**: read the [model card](https://huggingface.co/TensorForger/Steppe-AyVAE-2D)
before you use one commercially.

## Notes
- **Large outputs do not fit one response.** The encoded image must stay under
  about 3.3 MB of base64: a bigger PNG comes back as WebP, and if that is still
  too big, as a smaller preview (`returned_width` < `width`). Use `crop` or
  `save_full` to get every pixel.
- Send inputs under about 2 MB (WebP or JPEG for photos); bigger bodies are
  rejected with HTTP 413.
- Outputs up to 8192 x 8192 (backend limit). Width and height are cropped to a
  multiple of 8.
- On a slow link between worker and platform, ask for `webp`: a request can time
  out while a large answer is still travelling.
- One image at a time per worker (the backend serializes calls).
- Not covered: 8x in one request, several requests at once, CPU inference.

## Files
- `backend.py`: the custom backend (setup downloads the weights and runs the authors' package)
- `publish.py`: packages and uploads the backend
- `main.py`: deploys and enlarges one image with the three sizes
- `sample-input.png`: a 512 x 640 transparent product cutout we drew, not a real product
- `requirements.txt`: the backend's venv
- `.env.example`: placeholders only
