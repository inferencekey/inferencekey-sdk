# PixRenderer: grey boxes to finished video (custom backend, private NVIDIA)

Serves [PixRenderer](https://huggingface.co/Enderfga/PixRenderer) (Apache-2.0),
a 5B model built on Wan2.2-TI2V-5B that draws a finished video over a rough
one. You send a **structure video** (grey boxes, depth, coloured masks, lines,
skeletons) and a **prompt**, and get 1280 x 704 at 24 frames per second. It
works in blocks of 12 frames and uses no VAE.

No built-in backend serves it, so this example ships a **custom Python backend**
around the authors' package (pinned to commit `f2363cd2` of
[github.com/Enderfga/PixRenderer](https://github.com/Enderfga/PixRenderer),
weights at revision `92099874`). It loads the **streaming** variant only.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs on CPython 3.12
  (the worker provisions it with `uv`: PyTorch 2.16 for CUDA 13.2)
- Placement: private NVIDIA GPU with a CUDA 13 driver (580 or newer).
  **24 GB** as released, **16 GB** with the two settings below. About 22 GB of
  weights, half of it the Wan2.2 text encoder.
- Backend: custom (`pixrenderer`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy PixRenderer](https://docs.inferencekey.com/en/deploy/pixrenderer/).

## What we measured (2026-12-30)
The 6-second clip of this example (145 frames), one at a time:

| Card | Settings | Prompt | Drawing | Speed | Peak on the card |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 24 GB | as released, 4 steps | 8 to 12 s | **26.6 s** | 5.4 fps | 21,894 MiB |
| RTX 4090 24 GB | `fast` | cached | 20.7 s | 7.0 fps | 18,614 MiB |
| RTX 5080 16 GB | `PIXR_LOW_VRAM=1`, `PIXR_INT8=1`, `fast` | 1.6 s | **31.6 s** | 4.6 fps | 13,974 MiB |
| RTX 5080 16 GB | same, without `fast` | | **out of memory** | | |

- That is slower than real time: 24 fps would be needed for live video. A block
  of 12 frames (half a second of video) takes 2.2 s on the RTX 4090.
- A 20-second clip took 91 s on the RTX 4090 (23,199 MiB) and 105 s on the
  RTX 5080 (15,168 MiB).
- Ready after `ensure()` on a fresh worker: 59 s on the RTX 4090, 361 s on the
  RTX 5080 (another host).

Smaller budgets, emulated on the RTX 4090 with `PIXR_VRAM_LIMIT_GIB`:

| Limit | Settings | Result |
| --- | --- | --- |
| 19 GiB | low VRAM, `fast`, 16-bit | 20.7 s |
| 19 GiB | low VRAM, 16-bit, 4 steps | out of memory |
| 15 GiB | low VRAM, 8-bit, `fast` | 22.8 s |
| 15 GiB | low VRAM, 16-bit, `fast` | out of memory |
| 11.2 GiB | low VRAM, 8-bit, `fast` | out of memory |

What we saw in the output:
- **The layout holds.** In the daytime clip 88 % of the edges of the boxes have
  an edge of the finished video within 3 pixels (35 to 41 % when we compare
  frames that do not match). Dark scenes score lower, 65 %.
- **Colours of the structure do not leak.** The same scene as coloured masks
  gave the same white and oak room.
- **Empty areas are where it invents.** In the 20-second clip, after about 12
  seconds, a bare wall got ghost picture frames and the harbour outside the
  window turned into stripes. Short shots stayed clean.
- **The prompt alone did not change the medium.** "Hand-painted animation film"
  gave the right colours and still looked like a photo, also with a painted
  reference image. The authors' painted example starts from a painted first frame.
- The seed matters: seed 0 gave a beige armchair where the prompt asked for tan
  leather, seed 1 got it right. The same seed gives another room on another
  GPU model.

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
python main.py --seed 1    # renders flat-greybox.mp4 with flat-prompt.txt
```
Your own scene: `python main.py --structure boxes.mp4 --prompt-file look.txt`.
On a 16 GB card set `PIXR_LOW_VRAM=1` and `PIXR_INT8=1` in `.env` and add
`--fast`. The result goes to `outputs/`. Set `IK_KEEP_ALIVE=1` to keep the
workload afterwards.

`flat-greybox.mp4` is a flat we built from 122 boxes, not a real property.

## The request
`POST /endpoint/<project>/pixrenderer/v1/images/generations` with JSON:
```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/pixrenderer/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d "{\"structure_b64\": \"$(base64 -w0 flat-greybox.mp4)\", \"prompt\": \"A bright modern apartment...\", \"seed\": 1}"
```
Optional fields: `first_frame_b64` (how frame 0 looks, lined up with the
structure) or `reference_image_b64` (the look, not a frame), `strength` (0.25
to 1, or 0 to ignore the structure), `seed`, `fast`, `max_frames`, `crf`, and
`example` (`coast/morning`, `walk/bear`... the authors' own inputs, instead of
`structure_b64`).

The call waits up to 240 s. If the clip needs longer you get
`{"status": "running", "clip_id": "..."}`: ask again with `{"clip_id": "..."}`.
When it is done, `mp4_b64` is the first 2 MB of the MP4; fetch the rest with
`{"clip_id": "...", "part": 1}` and so on up to `parts`. `main.py` does all of
this and checks the SHA-256.

## Notes
- Send structure videos under about 1.4 MB: bigger bodies are rejected with
  HTTP 413. Flat grey video compresses well, 20 seconds took 1.1 MB.
- `PIXR_INT8` is our own weight-only 8-bit conversion at load time. The authors
  mention 8-bit weights in the paper but do not ship them. The conversion adds
  30 to 60 s to the start.
- One clip at a time per worker (the backend serializes calls).
- This endpoint takes a whole clip. Feeding blocks live from a game engine needs
  the `stream()` API of the authors' package in your own process.
- Not covered: the offline variant, the 4K refiner, two GPUs, live input.
- About half of the training clips come from sources with non-commercial terms,
  according to the model card. The weights are Apache-2.0.
