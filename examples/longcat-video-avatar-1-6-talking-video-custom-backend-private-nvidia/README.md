# LongCat-Video-Avatar 1.6: a photo and a voice track become a talking video, on a custom backend (private NVIDIA GPU)

**What it deploys:** [LongCat-Video-Avatar 1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6)
by Meituan's LongCat team (MIT license), an audio-driven avatar model: give it
one image of a person and a speech track, and it makes a video of that person
saying it, with lip sync, head movement and hand gestures. The clip can be
extended segment by segment ("video continuation") while keeping the same
face; the authors report videos longer than 10 minutes.

This example runs the authors' own single-person script
(`run_demo_avatar_single_audio_to_video.py` from
[github.com/meituan-longcat/LongCat-Video](https://github.com/meituan-longcat/LongCat-Video),
commit `58eb336e`) with the flags of their quick start for 1.6
(`--stage_1 ai2v --use_distill --lora_path loraB/lora.safetensors
--model_type avatar-v1.6 --mix_steps 4 --mix_alpha 1.0`) on **one GPU**
(`--context_parallel_size 1`), inside a **custom Python backend**
(`backend.py`, slug `longcat-avatar-1-6`), one subprocess per request.

Files `setup()` downloads (about 63 GB, pinned revisions): from
`meituan-longcat/LongCat-Video` the umT5-XXL text encoder (22.7 GB, fp32 on
disk, loaded as bf16), its tokenizer and the VAE; from
`meituan-longcat/LongCat-Video-Avatar-1.6` the bf16 DiT (31.7 GB), the DMD and
OPSD distillation LoRAs (2.5 GB each), the scheduler, Whisper-large-v3 (fp16
safetensors only) and the vocal separator. `LONGCAT_DIT=int8` takes the
official INT8 DiT (15.9 GB) instead of the bf16 one.

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy LongCat-Video-Avatar 1.6](https://docs.inferencekey.com/en/deploy/longcat-video-avatar-1-6/).

## What we measured (2026-12-05, one A100-SXM4-80GB)

| Step | Time |
| --- | --- |
| venv (uv, Python 3.10, torch 2.6.0+cu124, flash-attn 2.7.4.post1 wheel) | about 40 s |
| `setup()`: code + 63 GB of weights | 223 s (download 215 s) |
| `ensure()` to ready | **263 s** |
| One request, models loaded into the subprocess (bf16, without `accelerate`) | about 6.7 min |
| Segment 1 (93 frames, 3.7 s of video at 544 x 736) | about 2.6 min |
| Each continuation segment (+80 frames, +3.2 s) | about 1.9 to 2.0 min |
| One denoising step at 544 x 736 x 93 frames | 13.8 s (8 steps per segment) |
| Peak on the card (bf16 DiT, 3 segments) | **63,064 MiB** |

- Input: a synthetic portrait (896 x 1200, made by an image model, no real
  person: `presenter.jpg`) and an 8.9 s synthetic voice (`speech.wav`).
  Output: 544 x 736 at 25 fps; lips, nods and hand gestures follow the speech
  and the face stays the same across the three segments.
- The first request loads every model in a fresh process; one request is
  therefore load plus generation. Our 3-segment request took about 13
  minutes in all (about 6.7 for the models, 6.5 for the video). The A100 made
  about 1.6 s of video per minute of generation.
- **INT8 DiT on an emulated 48 GB card** (44.5 GiB cap): not measured to the
  end. The authors' INT8 loader builds the full model in fp32 on the CPU
  before swapping in the INT8 layers, and with the two LoRAs our request was
  still loading after 8 min 49 s (18.5 GB on the card), when we stopped it.
  Whether it fits in 48 GB is still open. Below that we did not test.

## Things to know

- **`accelerate` is required in practice.** Without it, transformers and
  diffusers say `Defaulting to low_cpu_mem_usage=False` and build every model
  in fp32 on the CPU first; our first request spent 6.7 minutes loading.
  `requirements.txt` pins `accelerate==1.6.0` (we hot-installed it on the pod
  after the first request; the load time with it is not measured end to end).
- **Speech shorter than the video breaks the authors' save step.** With an
  8.9 s speech and 3 segments (10.1 s of video), the script generated all
  three segments and then died in `save_video_ffmpeg` with
  `BrokenPipeError: [Errno 32] Broken pipe`: it muxes the original audio with
  ffmpeg `-shortest`, which stops at the end of the speech. The MP4 (cut at
  8.9 s) was on disk anyway. `backend.py` now pads the speech with silence to
  the video length before calling the script (`_pad_audio`); we reproduced the
  failure and checked the fix on a CPU with the authors' own function (253
  frames saved).
- **One request per backend at a time.** A second request while a clip is
  running answers 400 "busy"; poll the first one with its `clip_id`.
- **Memory:** the whole pipeline goes to the GPU (`pipe.to(...)`): bf16 DiT,
  text encoder, Whisper, both LoRAs and the VAE. Plan on an 80 GB card for
  bf16.
- Only animate faces and voices you have the right to use.

## Run

```bash
cp .env.example .env          # fill in real values
# the SDK: local build of this repo, see ../CONTRIBUTING.md; the client also needs requests
python publish.py             # once: uploads backend.py as a custom backend
python main.py                # presenter.jpg + speech.wav, 3 segments (10.1 s), 480p
python main.py --image me.jpg --audio me.wav --segments 1    # your own, 3.7 s
python main.py --int8         # the official INT8 DiT (needs LONGCAT_DIT=int8 or downloads it on first use)
```

Output in `./outputs`: `<name>.mp4` (H.264 + your speech as AAC) and a
`.json` with the timings, the peak memory and the last lines of the log.

## The request

`POST {base}/endpoint/{project}/longcat-avatar/v1/images/generations` with the data-plane key:

```json
{"model": "default",
 "image_b64": "<JPEG/PNG of the person>",
 "audio_b64": "<WAV/MP3/FLAC of the speech>",
 "prompt": "An older fisherman ... talks to the camera ... natural hand gestures ...",
 "num_segments": 3, "resolution": "480p"}
```

- Options: `int8` (official INT8 DiT), `resolution` (`480p` or `720p`),
  `mix_steps` / `mix_alpha` (the authors' DMD/OPSD LoRA mix, default 4 / 1.0),
  `vram_limit_gib` (caps PyTorch memory to emulate a smaller card).
- A request waits at most 270 s. If the clip is not ready it answers
  `{"status": "running", "clip_id": "..."}`; send `{"clip_id": "..."}` again
  until `status` is `done`, then fetch parts `1..parts-1` with
  `{"clip_id": "...", "part": n}` and check `mp4_sha256`. `main.py` does all
  of this.
- Request bodies are limited to 2 MB, and base64 adds a third: keep the photo
  a JPEG and the speech short (or an MP3).
- With only a `prompt` (the dashboard's image tester) it animates the
  authors' own example (`man.png` + `man.mp3`) for one segment.

## Self-hosted

```bash
pip install -r requirements.txt
python -m inferencekey.backend.serve --port 8099 --backend backend:LongCatAvatarBackend
```

## Troubleshooting

- `BrokenPipeError` at the end of a clip: an older copy of `backend.py`
  without `_pad_audio`, and a speech shorter than the video.
- `ModuleNotFoundError: No module named 'setuptools'` from triton: the venv
  lacks setuptools (it is in `requirements.txt`).
- Out of memory with bf16: use an 80 GB card, or try `--int8`.
- A request that takes minutes before any progress: the models are loading
  (check that `accelerate` is installed).
