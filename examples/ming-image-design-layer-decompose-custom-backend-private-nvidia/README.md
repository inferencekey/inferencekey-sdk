# Ming-Image-0.2-Design-Layer: a flat picture to transparent layers (custom backend, private NVIDIA)

Serves [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer)
(inclusionAI, MIT). You send a flat poster, drawing or photo and say what goes
on each layer, with **one sentence per layer** or a **box around the object**.
You get one RGBA picture per layer, with the hidden parts painted in. New in
0.2: character drawings cut into parts you can rig, and the boxes.

No built-in backend serves it, so this example ships **two custom Python
backends** in one file, with the same request and response:

| | `ming-image-layer` (default) | `ming-image-layer-small` (`--small`) |
| --- | --- | --- |
| Code | the authors' [Ming-Image](https://github.com/inclusionAI/Ming-Image), pinned commit | headless ComfyUI v0.50.0 |
| Weights | 65 GB, BF16 | 19 GB, [Comfy-Org](https://huggingface.co/Comfy-Org/Ming-Image) files (int8 image model, 4-bit text encoder) |
| Card | 80 GB | 16 GB measured, less emulated |

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backends run on CPython
  3.11 (default) and 3.12 (`--small`), which the worker provisions with `uv`
- Placement: private NVIDIA GPU, see the table. For `--small`, driver 595 is
  the one we tested, and the host needs RAM for the 19 GB of weights
- Backend: custom   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Ming-Image-0.2-Design-Layer](https://docs.inferencekey.com/en/deploy/ming-image-0-2-design-layer/).

## What we measured (2026-12-31)
GPU seconds for one request, 12 steps, one at a time:

| Request | Output | A100 80 GB, default | RTX 2000 Ada 16 GB, `--small` |
| --- | --- | --- | --- |
| our poster, 7 layers | 448 x 576 | **35 s** | **79 s** |
| same, 2 boxes and the rest | 448 x 576 | 17 s | 46 s |
| our mascot, 9 parts | 448 x 576 | 44 s | 103 s |
| the authors' character, 11 parts | 430 x 576 | 51 s | 110 s |
| our poster, 7 layers, `resolution: 1024` | 896 x 1152 | **265 s** | **468 s** |
| Most memory on the card | | 60 GB at 512, 80.8 GB at 1024 | 15.9 GB |
| Ready after `ensure()`, fresh worker | | 345 s | 73 s |

An L4 (24 GB, `--small`) took **53 s** for the 7 layers at 448 x 576, and was ready
206 s after `ensure()`.

Smaller cards, emulated on the RTX 2000 Ada with `MING_VRAM_LIMIT_GIB`
(`--small`, 7 layers at 448 x 576). The layers scored the same as without a limit:

| Limit for PyTorch | Seen on the card | Time |
| --- | --- | --- |
| 11 GiB | 12.4 GB | 84 s |
| 7.3 GiB | 8.6 GB | 84 s |
| 5.3 GiB | 6.1 GB | 85 s |

What we saw in the output:
- **Clean cuts.** We drew the poster in separate layers, so we could compare.
  At 512 on the A100 the overlap with the true layer (IoU) was 0.90 to 1.00 for
  the six objects. The banner came back empty, with no trace of its text.
- **The layers are redrawn, not copied.** Stacked again they are very close to
  the original (32 to 35 dB PSNR on our poster), not identical. Small print
  suffers most.
- **Things can land on the wrong layer.** On a busy poster the A100 run put loose
  amplifier cables in the guitar layer (the small one got that right). At 1024
  the small one took the whole sea along with the lighthouse; with seed 1 instead
  of 42 the same request was clean. Check the layers, and try another seed.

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
python publish.py --small         # once: packages backend.py and uploads it to your tenant
python main.py --small            # splits sample-poster.png, by sentences and by boxes
```
Leave out `--small` in both commands for the authors' code on an 80 GB card. Your own
picture, front to back, background last:
`python main.py --small my.png "the logo" "the headline" "the background"`.
Layers go to `outputs/`. Set `IK_KEEP_ALIVE=1` to keep the workload afterwards.

## The request
`POST /endpoint/<project>/ming-image-layer-small/v1/images/generations` with JSON:
```bash
cat > body.json <<EOF
{"image": "$(base64 -w0 sample-poster.png)",
 "layers": [{"description": "The sailing boat.", "bbox": [120, 565, 522, 860]},
            {"description": "The lighthouse.", "bbox": [755, 345, 890, 700]},
            "The remaining background."]}
EOF
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/ming-image-layer-small/v1/images/generations" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" -d @body.json
```
- `layers`: front to back, the last one is the background. Each item is a
  sentence, or `description` plus `bbox` (`[x0, y0, x1, y1]`, 0 to 999).
- Or `prompt` (the authors' full specification), or only `num_layers`.
- `resolution` (512 or 1024), `steps` (12), `guidance_scale` (2.0), `seed`
  (42), `include_composite` (false).

`data` has one item per layer: `b64_json`, `index`, `description`, `bounds` in
pixels and `coverage`.

## Self-hosted
```bash
pip install -r requirements-small.txt
python -m inferencekey.backend.serve --port 8099 --backend backend:MingLayerSmallBackend
curl -s localhost:8099/healthz
(printf '{"id": "1", "input": '; cat body.json; printf '}') > job.json    # body.json from above
curl -s -X POST localhost:8099/process -H 'Content-Type: application/json' -d @job.json -o layers.json
```
We ran `serve` on the RTX 2000 Ada with the weights already on disk: `/healthz`
answered after 7 s, and the two boxes above came back in 51 s.

## Notes
- **The API waits 300 s at most.** Seven layers at 1024 took 468 s on the 16 GB
  card, so that call returned HTTP 504 (we took the layers from the worker). On
  the A100 the same call came back in 288 s. Ask for fewer layers, or self-host.
- At 1024 the A100 was full with 7 layers. We did not try more.
- The output is about 512 or 1024 pixels, whatever the input size.
- Keep the body under 2 MB, and send a JPEG if the PNG is bigger. If the layers
  do not fit in the answer they come as WebP (`output_format` says which).
- `MING_MEMORY_MODE=lowvram` and `minimal` stream the 65 GB version from CPU
  RAM on smaller cards. The code is there but we did not test it.
