# Molmo3-4B: points, depth, surface normals, 3D boxes and masks from one photo, on a custom backend (private NVIDIA GPU)

**What it deploys:** [Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) by
Ai2 (Apache-2.0, December 2026), a vision-language model with dedicated
pointing and segmentation heads. Ask about a photo in plain English and it
answers with text plus grounded elements: pixel points (and counts), metric
depth at a point, surface normals, 3D boxes in meters with the predicted
camera, and segmentation masks. It also accepts input points ("what is the
depth at these pixels?").

No built-in backend serves those heads, so this example publishes a
**custom Python backend** (`backend.py`, slug `molmo3-vllm`) that runs the
authors' own [molmo3-vllm](https://github.com/allenai/molmo3-vllm) plugin
(commit `d4e84742`) on **vLLM-Omni 0.26.0 / vLLM 0.26.0** with the flags of
their README (`vllm-omni serve <weights> --omni --max-model-len 12800
--max-num-batched-tokens 12800 --limit-mm-per-prompt '{"image": 5, "video": 1}'`).
`setup()` builds that venv (about 8.7 GB) and downloads the weights (19.5 GB,
fp32 safetensors, served as bf16, revision `652d8f81`) in parallel, into
`~/.cache/molmo3-backend` (or `MOLMO3_CACHE_DIR`).

`main.py` publishes nothing: run `publish.py` once, then `main.py` ensures the
workload, waits for it, asks five things about one photo and saves each
answer as JSON plus a PNG with the result drawn on the photo:

1. point to every `<object>` (and count them),
2. the 3D box of the `<object>` closest to the camera (projected with the predicted camera),
3. the metric depth at three pixels you choose,
4. the surface normal at the same pixels,
5. a segmentation mask of the closest `<object>` (COCO RLE, decoded in pure Python).

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Molmo3-4B](https://docs.inferencekey.com/en/deploy/molmo3-4b/).

## What we measured (2026-12-08, one RTX 3090 24 GB)

| Step | Time |
| --- | --- |
| venv (uv: molmo3-vllm, vLLM 0.26.0, vLLM-Omni 0.26.0, torch 2.11.0+cu130, transformers 5.24.1) | 544 s on a slow PyPI mirror, 93 s on another host |
| Weights (19.5 GB, `hf_xet`) | 20 to 23 s |
| `vllm-omni serve` to healthy, caches warm | 51 to 81 s (model 9.16 GiB, CUDA graphs and compile) |
| `ensure()` to ready, venv and weights already cached | **52.3 s** |
| `ensure()` on a workload that is already up | 3.2 s |
| Point to the spoon (model card photo) | 2.0 s |
| Depth at 3 given points / normals at 3 points | 2.0 s / 2.9 s |
| 3D box of the cup | 3.3 s |
| Segment the cat | 1.2 s |
| Describe the image (caption) | 4.9 s |
| Peak on the card (authors' flags, `--gpu-memory-utilization 0.9`) | 18,438 MiB at load, 16,038 MiB serving |

Times are end to end through the InferenceKey endpoint (about 1 s more than
calling the server on the pod). Temperature 0, one request at a time.

**Against the model card** (coffee photo from scikit-image): the spoon point is
identical (366.8, 281.5); depths at the card's three points came out 0.83 /
0.40 / 0.57 m (card 1.05 / 0.44 / 0.68); normals within a few degrees except
the cup rim, (0.04, -0.40, -0.92) against the card's (0.02, -0.1, -0.99). The
cup's 3D box came out 0.45 x 0.32 x 0.50 m, several times a real espresso cup.

**Warehouse photos** (Wikimedia Commons, CC BY-SA 3.0 and public domain):

- "Point to each wooden pallet on the floor." returned 40 points along the
  pallet rows in 5.4 s. "Point to the pallets." on the same photo produced no
  points at all: it hit the 2,048-token cap after 36.9 s (and the 400-token
  cap after 8.7 s). Phrase pointing prompts as "each <object>".
- "Point to the shipping labels.": 18 points in 3.2 s. A sign 12.77 m down an
  aisle: 1.4 s. Floor normal with y = -0.99, i.e. pointing up. A person who is not in
  the photo: confidence 0.008, so the caller can treat it as "not there".
- "Segment the pallet closest to the camera.": a clean mask in 1.5 s,
  confidence 0.998.
- **3D boxes of pallets were wrong in all four prompts we tried.** The front
  pallet came back 0.61 x 0.38 x 2.10 m at 5.04 m while a point on the same
  pallet said 2.37 m (a EUR pallet is 1.20 x 0.80 x 0.144 m); "Find the 3D
  boxes for wooden pallet." returned 35 boxes, many duplicated, in 35.8 s.
  Use the points, masks and depths; do not use the box sizes for logistics.

## Smaller cards

Same 11 requests (points, depth, normals, 3D box, masks, caption) on every
rung, compared with the 24 GB run:

| GPU or cap | Configuration | Peak | 11 requests | Output |
| --- | --- | --- | --- | --- |
| RTX 3090 24 GB | authors' flags, util 0.90, video slot | 18,438 MiB | 17.4 s | reference |
| RTX 3090 24 GB | util 0.90, `{"image": 5, "video": 0}` | 18,738 MiB | | identical |
| 16 GB cap on the 3090 | util 0.65, 12,800 context | did not start: "No available memory for the cache blocks" (1.6 GiB of KV for a 12,800-token profile) | | |
| 16 GB cap on the 3090 | util 0.65, 8,192 context, image-only | 14,628 MiB | | same within a few pixels (see below) |
| **RTX 2000 Ada 16 GB (real card)** | **util 0.90, 8,192 context, image-only** | **13,136 MiB** | **42.0 s (2.4x slower)** | same within a few pixels |
| 12 GB cap on the 3090 | util 0.49, 8,192 context | did not start (KV) | | |
| 12 GB cap on the 3090 | util 0.49, 4,096 context, 1 image | 12,260 MiB | | same within a few pixels; too close to 12 GB to recommend |
| 10 GB cap on the 3090 | util 0.41, 4,096 context, 1 image | did not start (KV) | | |

"Same within a few pixels": depths within 0.01 m, normals identical, points
moved by up to 4.5 px (14 px on the far pallets), masks IoU 0.993 to 1.000,
the caption identical or reworded; one pallet prompt returned 47 points
instead of 40 on the 16 GB cap. That is bf16 drift from the different batch
shapes, not a quality loss we could see.

On a 16 GB card set, in `.env`:

```bash
MOLMO3_MAX_MODEL_LEN=8192
MOLMO3_MAX_NUM_BATCHED_TOKENS=8192
MOLMO3_LIMIT_MM_PER_PROMPT={"image": 5, "video": 0}
```

(The ladder ran the same serve command directly on the pods; we did not run
`main.py` end to end on the 16 GB card.)

## Run

```bash
cp .env.example .env              # fill in real values
pip install -r requirements.txt   # the SDK: local build of this repo, see ../CONTRIBUTING.md
python publish.py                 # once: uploads backend.py to your tenant as molmo3-vllm
                                  # (needs INFERENCEKEY_TENANT_ID and INFERENCEKEY_USER_TOKEN)
python main.py                    # the model card's coffee photo, object "cup"
python main.py warehouse.jpg "wooden pallet"
```

The first `ensure()` on a fresh worker builds the venv and downloads the
weights before the server starts (about 3 to 11 minutes in our runs, most of it the venv); the workload
spec gives it `ready_timeout_secs: 3600`.

## The request

OpenAI chat, model `default`, the image as a data URL. `vllm_xargs.grounding
= "json_objects"` makes the plugin return grounded elements as JSON; the
backend sets it by default.

```python
body = {"model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
            {"type": "text", "text": "What is the depth of these points?"},
            {"type": "text", "text": '{"multi_modal": [{"type": "points", "coordinates": [{"x": 300, "y": 200}]}]}'}]}],
        "max_tokens": 512, "temperature": 0,
        "vllm_xargs": {"grounding": "json_objects"}}
```

`choices[0].message.content` is a JSON string: Molmo3's document, `text`
(with tags such as `<points id="1">spoon</points>` or `<camera hfov=55.77
vfov=36.13/>`) and `multi_modal`, a list of elements: `points`, `points_3d`
(with `depth` in meters), `points_normal`, `bounding_boxes_3d` (`center`,
`size`, `rotation` in camera space, meters, plus `K`), `camera_intrinsics`
and `segmentation` (COCO compressed RLE in `masks`), each with a
`confidence`. The backend adds `usage`, `finish_reason` and `timings`.

## Self-hosted

Without InferenceKey, the same server is the authors' command:

```bash
python3 -m venv molmo3 && molmo3/bin/pip install uv
molmo3/bin/uv pip install --python molmo3/bin/python \
  "molmo3-vllm @ https://github.com/allenai/molmo3-vllm/archive/d4e847429532c5aecc72bb7525be549be74599cc.tar.gz"
VLLM_USE_FLASHINFER_SAMPLER=0 molmo3/bin/vllm-omni serve allenai/Molmo3-4B --omni \
  --max-model-len 12800 --max-num-batched-tokens 12800 \
  --limit-mm-per-prompt '{"image": 5, "video": 1}'
```

## Troubleshooting

- **The engine dies right after "Starting to load model" with "CUDA compiler
  and CUDA toolkit headers are incompatible".** vLLM's FlashInfer top-k/top-p
  sampler JIT-compiles on first use, and the nvcc wheel the venv pulls in does
  not match the headers. The backend sets `VLLM_USE_FLASHINFER_SAMPLER=0`
  (vLLM's PyTorch sampler, no compiler needed); do the same self-hosted.
- **`vllm serve ... --omni` serves plain vLLM.** Only the `vllm-omni` console
  script handles `--omni` in vLLM-Omni 0.26; the built-in `vllm-omni` backend
  of the worker launches `vllm serve`, which is why this example uses a custom
  backend.
- **HTTP 400 "Use model 'default'".** Workload endpoints take `model:
  "default"`; the backend maps it to the served name.
- **An empty answer that took 30+ seconds** (`finish_reason: length`, no
  `multi_modal`): a pointing prompt ran away. Rephrase as "Point to each
  <object> ..." and keep `max_tokens` at 1,024 to 2,048 for pointing.
- **"No available memory for the cache blocks" on a 16 GB card.** The
  12,800-token profile with a video slot does not leave room for the KV cache:
  use the three settings in "Smaller cards".
- **3D box sizes look off.** In our tests they were, for cups and pallets;
  points, depths, normals and masks were the reliable outputs.
