# Vidu S3 Editing Mini: restyle a recorded video from a prompt and reference images, on a custom backend (one private NVIDIA GPU)

**What it deploys:** the Editing Mini model of [Vidu S3](https://huggingface.co/GensPI/Vidu-S3)
by ShengShu (Vidu S3 Community Model License, see "License" below). Editing
changes a camera feed or a recorded clip while it follows the clip's motion:
new clothes, new props, a new background, or a different character, guided by
an edit prompt, one or two reference images, or both. Mini is the dense
12.8B backbone (INT8), followed by the shared 6.5B editing refiner (INT8),
the LightVAE decoder, the encoder half of Google's T5Gemma 9B and the Wan 2.2
video VAE.

The authors ship it for real-time streaming on several GPUs (their offline
CLI asks for four). This example runs **their own offline pipeline**
(`engine.apps.validate_transformers`, the program behind
`scripts/run_editing.sh`, from
[github.com/shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) at
commit `667b55a0`) on **one GPU**, inside a **custom Python backend**
(`backend.py`, slug `vidu-s3-editing-mini`), one subprocess per request.
`setup()` applies three small, checked patches to that one file: accept one
rank as well as four, run the T5Gemma encoder on one device (or the CPU)
instead of splitting it over four, and an optional memory cap. The pipeline
runs its stages one after the other and frees each before the next, so one
24 GB card is enough.

Files `setup()` downloads (about 48 GB): `editing-mini/backbone/quantized`
(18.0 GB) and `refiner/editing/quantized` (8.5 GB) plus `lightvae` from
`GensPI/Vidu-S3`; only the four **encoder** shards of
`google/t5gemma-9b-9b-prefixlm-it` (18.5 GB of its 40.7 GB, with a trimmed
shard index; the decoder is never loaded) and its tokenizer; and
`Wan2.2_VAE.pth` (2.8 GB) from `Wan-AI/Wan2.2-TI2V-5B`.

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
Vidu S3 Editing Mini](https://docs.inferencekey.com/en/deploy/vidu-s3-editing-mini/).

## What we measured (2026-12-23)

| Step | RTX 6000 Ada 48 GB | RTX 4090 24 GB |
| --- | --- | --- |
| venv (uv, Python 3.14, torch 2.11.0+cu130, the authors' attention wheels) | about 35 s | about 30 s |
| `setup()`: code + 48 GB of weights | 172.8 s (download 165.7 s) | 31.3 s (download 25.4 s) |
| `ensure()` to ready | **210 s** | **65 s** |
| Our 6 s clip (144 frames, edited at 864 x 1184, 24 fps), whole request | 115.4 s | 113.1 s |
| of which: prompt encoding (T5Gemma) / video encoding / backbone / refiner + decode | 12.7 / 5.9 / 30.1 / 47.3 s | 13.1 / 6.4 / 28.0 / 49.6 s |
| Peak PyTorch memory (backbone stage) | 19,316 MiB reserved | 19,316 MiB reserved |
| Peak on the card (`nvidia-smi`) | 20,755 MiB | 20,669 MiB |

- The download time depends on the host: the same 48 GB took 166 s on one
  host and 25 s on another.
- Every request loads the models again in a fresh process (from the local
  disk, part of the stage times above): one 6 s edit is about 100 to 115 s on
  one card, so this is **offline editing, not live**. The authors' real-time
  numbers are for several GPUs; we did not test streaming.
- The authors' official example (their 5 s source, two reference images:
  a stylized character and a beach) took 107.1 s with a 21,857 MiB peak on the
  card. Both the character and the background were replaced and the pose
  followed the source.

**Which GPU do I need?** One 24 GB Ada or newer card.

| GPU or cap | Configuration | Peak | Time per 6 s edit | Output OK? | Card |
| --- | --- | --- | --- | --- | --- |
| RTX 6000 Ada 48 GB | default | 20,755 MiB | 115.4 s | yes | real |
| 22 GiB cap on the 48 GB card | default | 20,755 MiB | 104.4 s | yes (same edit) | emulated |
| **RTX 4090 24 GB** | default | 20,669 MiB | 113.1 s | **yes** | **real** |
| 18.5 GiB cap on the 4090 (a 20 GB card) | T5Gemma on the CPU | out of memory | - | no: OOM in the backbone | emulated |
| 15 GiB cap on the 48 GB card (a 16 GB card) | T5Gemma on the CPU | out of memory | - | no: OOM in the backbone | emulated |

Putting the text encoder on the CPU (`text_device: "cpu"`) works (31 to 52 s
instead of 13 s) but does not help: the backbone stage alone needs about
18.4 GiB.

## Things to know

- **Ada, Hopper or Blackwell only.** The authors' attention calls
  SageAttention kernels for SM89 (L40S, RTX 6000 Ada, RTX 4090), SM90 and
  SM100/103/120/121, and raises `NotImplementedError` on anything else: Ampere
  cards (A100, A40, RTX 3090, A6000) are not supported. `setup()` checks this
  and fails early.
- **A CUDA 13 driver.** The authors' stack is Python 3.14 with PyTorch 2.11
  for CUDA 13.0 and their own prebuilt attention wheels (580+ driver; we ran
  on 595).
- **T5Gemma is gated.** Accept its terms on Hugging Face with the account of
  your `HF_TOKEN`, or `setup()` fails with 401/403.
- **Use reference images for backgrounds.** In our clip, a text-only prompt
  changed the jacket (to orange, but the old dark collar stayed) and left the
  background unchanged. The same edit with one reference image of the new
  background replaced it and the jacket came out complete. Follow the
  authors' structured prompt format (`edit.txt` is an example; see
  `.agents/skills/s3-editing-prompt-writing` in their repo).
- **Every output carries a small "AI-generated" mark** in the bottom right
  corner, added by the authors' encoder; the license forbids removing it.
- **One request per backend at a time.** A second request while a clip is
  running answers 400 "busy"; poll the first one with its `clip_id`.
- Request bodies are limited to 2 MB and base64 adds a third: send a short,
  compressed clip (about 1.4 MB at most) and JPEG reference images. Our
  first try with a 2.3 MB PNG reference answered HTTP 413.
- Only edit videos of people who agreed to it.

## License (read it before you use it)

The Vidu S3 Community Model License Agreement grants use, modification and
commercial use **only within the "Applicable Territory", which excludes the
European Union, the United Kingdom, the United States and South Korea**
(there, only with a separate written authorization from the licensor). Above
USD 1,000,000 of annual revenue from products using it you must ask the
licensor for authorization; commercial products must display "Vidu S3"; and
the AI-generated marks must stay. T5Gemma follows the Gemma terms and the Wan
VAE Apache-2.0. This example's own code is Apache-2.0 like the other SDK
examples.

## Run

```bash
cp .env.example .env          # fill in real values (HF_TOKEN must have accepted T5Gemma)
# the SDK: local build of this repo, see ../CONTRIBUTING.md; the client also needs requests
python publish.py             # once: uploads backend.py as a custom backend
python main.py                # presenter.mp4 + edit.txt (new jacket, new background), 6 s
python main.py --example      # the authors' official example, first 4 s
python main.py --video me.mp4 --prompt-file my-edit.txt --reference set.jpg
```

`presenter.mp4` is synthetic: a clip made by a video model from a generated
photo (no real person). Output in `./outputs`: `<name>.mp4` and a `.json`
with the timings, the stages and the memory.

## The request

`POST {base}/endpoint/{project}/vidu-editing/v1/images/generations` with the data-plane key:

```json
{"model": "default",
 "video_b64": "<MP4 of the source clip>",
 "prompt": "# Multimodal Input Description\n<Video1>: The reference source video.\n<Image1>: ...",
 "reference_images_b64": ["<JPEG of <Image1>>"],
 "resolution": "512"}
```

- Options: `duration` (seconds of the source, default all of it, at most 30),
  `resolution` (backbone area preset `384`, `512` or `768`; we measured only
  `512`), `text_device` (`cuda` or `cpu` for T5Gemma), `vram_limit_gib`
  (caps PyTorch memory to emulate a smaller card), `seed`. `{"example": true,
  "duration": 4}` runs the authors' example.
- A request waits at most 270 s. If the clip is not ready it answers
  `{"status": "running", "clip_id": "..."}`; send `{"clip_id": "..."}` again
  until `status` is `done`, then fetch parts `1..parts-1` with
  `{"clip_id": "...", "part": n}` and check `mp4_sha256`. `main.py` does all
  of this.

## Self-hosted

```bash
pip install -r requirements.txt
HF_TOKEN=hf_xxx python -m inferencekey.backend.serve --port 8099 --backend backend:ViduS3EditingBackend
curl -s localhost:8099/healthz
curl -s -X POST localhost:8099/process -H 'Content-Type: application/json' \
  -d '{"id": "1", "input": {"example": true, "duration": 2}}'
```

We ran exactly this on the RTX 4090 with the weights already on disk:
`/healthz` answered after 3 s, and the 2 s example came back in 73.1 s.

## Troubleshooting

- `NotImplementedError: Avatar and Refiner attention is unavailable for SM80`
  (or SM86): an Ampere card; use Ada or newer.
- `torch.OutOfMemoryError` in the backbone stage: less than about 20 GB of
  free memory on the card.
- `ValueError: Validation requires exactly four torchrun ranks` or
  `T5Gemma PP4 requires four distinct visible CUDA devices`: the patches were
  not applied (a newer upstream commit changed the lines); `setup()` says
  which patch does not apply.
- HTTP 413: the request body is over 2 MB; compress the clip and the images.
