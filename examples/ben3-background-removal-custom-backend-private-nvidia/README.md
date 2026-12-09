# BEN3 background removal for photos and video (custom backend, private NVIDIA)

Serves the open weights of [BEN3](https://huggingface.co/PramaLLC/BEN3)
(BackgroundErase / Prama LLC, MIT on the model card), a **background removal**
model: one photo in, a soft alpha mask and an RGBA cutout out. It is a DINOv3
ViT-B/16 encoder with a DPT head that proposes **three candidate masks**; a small
classifier picks one. The checkpoint is 465 MB and sees the image at 1024 x 1024.

Read this before you compare numbers: the paper's full model also runs
**MHFNet**, a fusion network that merges the three candidates. That network is
not in the open release (it powers the authors' paid API), and the scores on the
authors' research page (DIS-TE1 to 4 weighted F-measure 0.905) are for the full
model. The open weights are the "generator" of that paper; the authors report
0.8915 for it on the same test.

No built-in backend serves it, so this example ships a **custom Python backend**
that runs the authors' own `ben3` package (pinned to commit `852e1a70` of
[github.com/PramaLLC/BEN3](https://github.com/PramaLLC/BEN3), weights at
revision `7b3e49e2`), publishes it to your tenant and deploys it on your NVIDIA
worker. It handles photos (up to 8 per request) and short videos (transparent
VP9 WebM, or MP4 on a solid colour).

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs on CPython 3.12
  (the worker provisions it with `uv`: torch 2.14.1 + CUDA 13.0, **transformers 4.57.6**)
- Placement: private NVIDIA GPU, NVIDIA driver 580 or newer (CUDA 13.0 wheels).
  Tested on a real **RTX 4090 24 GB** and a real **RTX 3070 8 GB**. About 6 GB of
  disk (venv plus 465 MB of weights). Video needs `ffmpeg` on the worker (the
  backend falls back to the `imageio-ffmpeg` binary) and `ffprobe` to keep the audio.
- Backend: custom (`ben3`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
BEN3](https://docs.inferencekey.com/en/deploy/ben3/).

## What we measured (2026-12-09)
FP16, eager, warm calls. "GPU time" is the model call reported by the backend;
the round trip adds encoding and the transfer through the endpoint.

| | RTX 4090 24 GB | RTX 3070 8 GB |
| --- | --- | --- |
| Ready after `ensure()` on a fresh worker | **43 s** (11 s with the venv cached) | 367 s (slower host disk and network) |
| One photo, 1024 x 1024 inside the model | **0.05 s** of model time; 0.05 to 0.19 s per request on the GPU, 1.4 to 2.3 s round trip | **0.13 to 0.14 s** on the GPU |
| Peak GPU memory, one photo | 1.2 GiB in PyTorch, 2.3 GB on the card | 2.0 GB on the card |
| Six photos in one request (masks) | 0.71 s, 5.9 GiB in PyTorch | not tried |
| Video, 242 frames 768 x 512, to transparent WebM | batch 1: 21.1 s (**11.5 frames/s**); batch 8: 23.3 s; batch 16: 26.1 s | batch 4: 34.0 s (7.1 frames/s, 7.3 GB on the card); batch 1: 30.9 s (7.8 frames/s); **batch 8: out of memory** |
| Same video to MP4 on a solid colour, batch 8 | 14.4 s (16.8 frames/s) | not tried |

The WebM encoder (VP9 with alpha), not the model, sets the video speed: batch
size barely matters, and MP4 output is faster.

Masks from the RTX 3070 matched the RTX 4090 (mean absolute difference 0.0001,
IoU 0.9996). FP32 and CPU gave the same masks too (FP32: 0.105 s a photo on the
4090; CPU with 16 threads: 4.6 s a photo).

Smaller budgets (PyTorch memory capped on the RTX 4090 with
`BEN3_VRAM_LIMIT_GIB`, 11 photos each, masks compared with the uncapped run):

| Budget | Settings | Result | Time a photo |
| --- | --- | --- | --- |
| 7.0 GiB cap | `BEN3_VIDEO_BATCH=4` | same masks, video fine | 0.058 s |
| 3.5 GiB cap | `BEN3_VIDEO_BATCH=1` | same masks, video 18.7 s | 0.060 s |
| **1.6 GiB cap** | `BEN3_VIDEO_BATCH=1` | **same masks**, video 17.1 s | 0.052 s |
| 1.2 GiB, 0.8 GiB, 0.5 GiB caps | as above | out of memory | |
| 0.8 GiB cap | `BEN3_IMAGE_SIZE=768` | out of memory | |
| 1.6 GiB cap | FP32 | out of memory | |

Against the authors' full model, on the 8 photos and 3 detail crops published on
their research page (their RGBA results against the open weights on our 4090):
IoU 0.90 to 0.99, mean absolute difference 0.005 to 0.030. The gap is in hard
spots: on their tent photo, the open weights leave the door panel half
transparent (alpha 0.7 to 0.8) where the full model makes it solid.

What we saw on our own photos (generated for the test, no real people):
- Curly and wind-blown hair, a wire chair and bicycle spokes come out clean.
- Glass comes out solid: the background seen through a perfume bottle stays in
  the cutout.
- There is no prompt or box: on a cushion on a bench with a blanket, it kept all
  three as the subject.
- The classifier's three scores are close (about 0.32 to 0.37 each after softmax).

## Prerequisites
- An SDK token (`ik_sdk_`) and an API key (`ik_live_`) for the project, see
  [Tokens](../README.md#tokens).
- A dashboard session token and your tenant id, to publish the backend (or
  upload `dist/*.tar.gz` in the dashboard).
- An NVIDIA worker as above, assigned to the project; its id goes in `IK_WORKER_ID`.

## How to run
```bash
cp .env.example .env              # fill in real values
pip install requests              # plus the local SDK build
python publish.py                 # once: packages backend.py and uploads it to your tenant
python main.py photo.jpg          # or no argument: sample-input.jpg
python main.py a.jpg b.jpg --video clip.mp4
```
`main.py` asks for the cutout, the mask and (for the first photo) the three
candidate masks, and for a transparent WebM of the video, and writes everything
to `outputs/`. Set `IK_KEEP_ALIVE=1` to keep the workload afterwards. On an 8 GB
card set `BEN3_VIDEO_BATCH=4` in `.env`: it reaches the backend through the
workload's `config.env`.

## The request
`POST /endpoint/<project>/ben3/v1/images/generations` with JSON:
```json
{"image": "<base64 JPEG or PNG, or a data URL>", "output": "cutout", "return_mask": true}
```
```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/ben3/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 -w0 photo.jpg)\", \"output\": \"composite\", \"background\": [255, 255, 255]}"
```
Photo fields: `image` or `images` (up to 8), `output` (`cutout` RGBA PNG, default;
`mask`; `composite` on `background`), `return_mask`, `hypotheses` (`true`: also
return the three candidate masks with their scores).
Video fields: `video` (base64 MP4 or WebM), `video_output` (`webm` transparent,
default, or `mp4` on `background`), `batch`, `max_frames`, `fps`.

The answer is the OpenAI images shape: `data[]` items with `b64_json` and a
`kind` (`cutout`, `mask`, `composite`, `hypothesis` or `video`), plus `seconds`,
`vram_peak_mib`, `torch_peak_mib`, and for photos `scores` and `chosen`, for
video `frames`, `fps`, `frames_per_second` and `audio`.

## Notes
- **transformers 5.x does not load the checkpoint.** A plain `pip install` of the
  `ben3` package pulls transformers 5.27, and the strict state-dict load fails
  (`Missing key(s) ... encoder.model.layer.0...`); 5.16 to 5.26 fail the same
  way and 5.0 to 5.12 fail at import. `requirements.txt` pins 4.57.6, which loads.
- **Request size.** `/v1/images/generations` accepts bodies up to 2 MiB, so the
  base64 input must stay under about 1.5 MB of file: re-encode videos (our 10 s
  768 x 512 clip was 0.96 MB at CRF 27). Larger requests get HTTP 413.
- **Response size.** The answer must stay under about 3.3 MB of base64: the
  backend gives the mask and the candidate masks a fixed share, falls back to
  WebP for a cutout that does not fit as PNG, and returns an error for a video
  result that does not fit. A 10 s 1080 x 1344 clip produced a 2.9 MB
  WebM and a 4.3 MB MP4, too big; send shorter or smaller clips, or use `max_frames`.
- One request at a time per worker (the backend serializes calls).
- Not covered: the commercial MHFNet fusion, `torch.compile` (`BEN3_COMPILE`
  exists but we did not measure it), long videos, many requests per card.

## Files
- `backend.py`: the custom backend (setup downloads the weights; runs the authors' package)
- `publish.py`: packages and uploads the backend
- `main.py`: deploys and runs photos and an optional video
- `sample-input.jpg`: a portrait we generated for this test (no real person)
- `requirements.txt`: the backend's venv
- `.env.example`: placeholders only
