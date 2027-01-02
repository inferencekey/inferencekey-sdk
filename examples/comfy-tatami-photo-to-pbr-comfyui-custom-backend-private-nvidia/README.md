# Comfy Tatami: one photo to five PBR maps (custom ComfyUI backend, private NVIDIA)

Serves [Comfy Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Comfy Org,
Apache-2.0). You send one top-down picture of a surface and get the maps a 3D
program needs: **basecolor, normal, height, roughness and ambient occlusion**.
Under the hood it is Qwen-Image-Edit-2509 (int8) with five LoRAs, one per map, one
denoising step each. There is no text encoder and no prompt.

No built-in backend serves it, so this example ships a **custom Python backend**
that runs a headless ComfyUI v0.50.0 inside the worker's own venv.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.10 for the client scripts; the backend runs on CPython
  3.12, which the worker provisions with `uv`
- Placement: private NVIDIA GPU, 16 GB or more measured (RTX 2000 Ada, RTX PRO
  4000 Blackwell, RTX A5000), driver 595; **32 GB of system RAM**, see below
- Disk: 30 GB of weights plus the environment
- Backend: custom   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
Comfy Tatami](https://docs.inferencekey.com/en/deploy/comfy-tatami/).

## What we measured (2027-01-02)
GPU seconds for the five maps of one picture, one request at a time. The first
request after a start takes 5 to 15 s more.

| Card | 1024 px | 2048 px | Most memory on the card, 1024 px | Ready after `ensure()`, fresh worker |
| --- | --- | --- | --- | --- |
| RTX PRO 4000 Blackwell, 24 GB | **38 s** | 57 to 64 s | 22.4 GiB | 78 s |
| RTX A5000, 24 GB | 53 to 57 s | 94 s | 22.5 GiB | 82 s |
| RTX 2000 Ada, 16 GB | **34 to 40 s** | 108 to 113 s | 15.5 GiB | 80 s |

Most of each map is not the model thinking, it is ComfyUI loading the 20 GB model
again with the next LoRA. **If you have many pictures, ask for the same map in a
row** (`"maps": ["normal"]`): on the 24 GB card that took **1.7 to 2.2 s** per map
instead of 7.3, and on the 16 GB one 5.8 to 6.1 s.

Smaller cards, emulated on the RTX 2000 Ada with `TATAMI_VRAM_LIMIT_GIB`. The
maps were the same at every limit:

| Limit for PyTorch | Seen on the card | Five maps, 1024 px |
| --- | --- | --- |
| 11 GiB | 11.1 GiB | 38 s |
| 7.3 GiB | 7.7 GiB | 38 s |
| 5.3 GiB | 5.5 GiB | 35 to 37 s |
| 3.5 GiB | 3.6 GiB | 36 to 37 s |

So graphics memory is not the limit: what does not fit on the card waits in system
RAM, where ComfyUI held about **25 GB**. We did not try a real card under 16 GB.

What we saw in the output, against real scans from Poly Haven and a tile we drew:
- **Things are in the right place.** Joints, stones and cracks land where the scan
  has them. Normal maps are **OpenGL style** (flip green for DirectX).
- **Relief is often flatter than the real one.** On a stone wall the slopes were
  0.58 of the scan's. Raise the normal strength by eye.
- **Basecolor comes out darker**, on every scan we tried. Correct it against a sample.
- **Shadows leave the colour map, not the height map.** A hard shadow on a wall went
  from 41 % to 93 % of the brightness around it. On a clay floor the same shadow
  came out as a raised band in the height map. Shoot in soft, even light.
- **Dark can read as high.** In the sample mosaic the darker tiles come out higher.
- There is **no metallic map**: the model does not make one.

## Prerequisites
- An SDK token (`ik_sdk_`) and an API key (`ik_live_`) for the project, see
  [Tokens](../README.md#tokens).
- A dashboard session token and your tenant id, to publish the backend (or
  upload `dist/*.tar.gz` in the dashboard).
- An NVIDIA worker as above, assigned to the project; its id goes in `IK_WORKER_ID`.

## How to run
```bash
cp .env.example .env              # fill in real values
pip install requests pillow       # plus the local SDK build
set -a; . ./.env; set +a          # publish.py reads the environment
python publish.py                 # once: packages backend.py and uploads it to your tenant
python main.py                    # sample-tiles.jpg
python main.py my-wall.jpg --no-tile    # your photo, when it is not a repeating tile
python main.py my-tile.jpg --size 2048
```
Maps go to `outputs/`. Set `IK_KEEP_ALIVE=1` to keep the workload afterwards.

## The request
`POST /endpoint/<project>/comfy-tatami/v1/images/generations` with JSON:
```bash
cat > body.json <<EOF
{"image": "$(base64 -w0 sample-tiles.jpg)", "maps": ["normal", "height"]}
EOF
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/comfy-tatami/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" -d @body.json
```
- `maps`: any of `basecolor`, `normal`, `height`, `roughness`, `ao` (default: all).
- `seamless`: `true` (default) keeps a repeating tile repeating; `false` for a plain photo.
- `resolution`: longest side, 512 to 2048 (default 1024).
- `format`: `png` (default) or `jpeg`.

`data` has one item per map: `map`, `mime` and `b64_json`. Height is a 16-bit PNG.

## Self-hosted
```bash
pip install -r requirements.txt
python -m inferencekey.backend.serve --port 8099 --backend backend:TatamiBackend
curl -s localhost:8099/healthz
(printf '{"id": "1", "input": '; cat body.json; printf '}') > job.json    # body.json from above
curl -s -X POST localhost:8099/process -H 'Content-Type: application/json' -d @job.json -o maps.json
```
We ran `serve` on the RTX 2000 Ada with the weights already on disk: `/healthz`
answered after 8 s, and two maps came back in 26 s (first request).

## Notes
- **One answer holds 8 MB.** Five detailed maps do not fit as PNG, so the 8-bit ones
  come as JPEG (`output_format` says so) and height may come at half size. At
  2048 px `main.py` asks for one map at a time. Requests have a limit too, so it
  shrinks big photos before sending them.
- **Running `main.py` again on a live workload can wait forever** at "checking
  readiness", although the workload answers. It happened to us with a workload kept
  by `IK_KEEP_ALIVE=1`. Call the endpoint directly, or delete the workload first.
- Weights and ComfyUI are pinned in `backend.py`. `sample-tiles.jpg` is a CC0 photo
  from Wikimedia Commons.
