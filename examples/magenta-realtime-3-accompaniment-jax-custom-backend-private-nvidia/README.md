# Magenta RealTime 3: a band that plays along with your track (custom backend, private NVIDIA)

Serves [Magenta RealTime 3](https://huggingface.co/google/magenta-realtime-3)
(Google DeepMind), an open **audio-to-audio accompaniment** model: it listens
to a track and, for every 40 ms frame of input, writes one 40 ms frame of
accompaniment (48 kHz stereo) in the **role** you pick (bass, drums, other, or
a mix of them) and the **style** you describe in words. It is trained to play
8 frames (320 ms) ahead of what it hears, so that a live setup lands in time
with the player. Three models work together: SpectroStream (audio codec),
MusicCoCa (style text to tokens) and a 2.3B streaming encoder-decoder
transformer.

The authors run it live on Apple Silicon (MLX, a C++ engine, an AU plugin) and
ship the `magenta-rt` Python library with a JAX backend for NVIDIA GPUs. That
JAX path loads the model and compiles its streaming step, but its
`generate()` takes no input track (the audio-to-audio path is MLX only). This
example ships a **custom Python backend** (`backend.py`) that keeps the
library's model, checkpoint loader, conditioning builder and compiled step,
encodes the input with the library's JAX SpectroStream encoder, and feeds each
frame's input tokens to the step, the way the library's MLX A2A class does.

**Google DeepMind, CC-BY-4.0.** The code of `magenta-rt` is Apache-2.0 and the
weights are [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode):
commercial use is allowed with attribution ("Magenta RealTime 3 by Google
DeepMind"). The authors' terms ask you not to generate content that infringes
the rights of others; Google claims no rights in the outputs.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs in its own
  venv with Python 3.12 or 3.13 (`magenta-rt[jax]==3.0.0`, `jax[cuda13]==0.12.1`).
- Placement: private NVIDIA GPU, NVIDIA driver 580 or newer (CUDA 13 wheels;
  use `jax[cuda12]` in `requirements.txt` on an older driver). Tested on a real
  **RTX 3090 24 GB** and a real **RTX 3070 8 GB**. About 25 GB of free disk
  (JAX for CUDA, 10.8 GB of weights).
- Backend: custom (`magenta-realtime-3`, task `text2audio`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Magenta RealTime 3](https://docs.inferencekey.com/en/deploy/magenta-realtime-3/).

## What we measured (2026-12-17)
Same input on every run: `inputs/guitar-100bpm.flac`, a synthetic guitar
strumming Am-F-C-G at 100 BPM for 19.2 s (480 frames), written by
`make_input.py`. The authors' recommended sampling (temperature 1.0, top-k 30,
guidance 1.4 style, 0.6 input audio, 3.6 role). "Per frame" is the time of one
model step, waited for frame by frame as a live loop would: a live setup needs
it under 40 ms.

| | RTX 3090 24 GB, float32 weights | RTX 3070 8 GB, bfloat16 weights |
| --- | --- | --- |
| Settings | defaults | `MRT3_IK_KERNEL_DTYPE=bfloat16`, `MRT3_IK_MAX_SECONDS=20` |
| Ready after `ensure()`, fresh worker | **363 s**: venv with JAX for CUDA 168 s, then the backend 195 s (download 90 s, model load and compile 73 s, warm-up 31 s) | 212 s (download 16 s, load and compile 44 s, warm-up 11 s) |
| Ready again, venv and weights on disk | 98 s | **55 s** |
| Bass for the 19.2 s track | 17.4 s on the GPU; per frame **36.2 ms median**, 38.9 ms p95, 13 of 479 frames over 40 ms; 23.4 s round trip | 17.0 s; per frame **35.0 ms median**, 35.3 ms p95, **0 frames over 40 ms**; 21.8 s round trip |
| Drums for the same track (5 runs on the 3090) | per frame 35.8 to 36.9 ms median, 37.9 to 40.7 ms p95, 5 to 42 frames over 40 ms; 22.5 to 32.6 s round trip | per frame 35.0 ms median, 35.2 ms p95, 0 over 40 ms; 20.6 s round trip (a later direct run of backend.py: 2 frames just over 40 ms, slowest 40.3 ms) |
| Peak GPU memory (JAX) | 12.2 GB (16.3 GB on the card: JAX keeps freed memory) | **5.7 GB** (6.0 GB on the card) |

Other parts on the RTX 3090, same track: bass+drums 36.2 ms median per frame
(9 frames over 40 ms), "other" with the style "electric piano, warm chords"
36.3 ms (22 over). An 80 BPM version of the track (`make_input.py 80 6`, 18 s)
with drums: 36.5 ms median, 14 over.

What the parts do (measured on the outputs with librosa, not by a listening
panel):
- **Tempo**: every part came back at the input's tempo (99.4 BPM estimated for
  input and output; the 80 BPM drums at 161.5 = double time of 80.7).
- **Timing**: the onsets of bass, drums, bass+drums and electric piano line up
  best with the guitar's when the output is shifted by **8 frames (320 ms)**,
  the anticipation the model is trained with. The backend's `mix` uses that
  offset. The 80 BPM drums lined up best at 12 frames (480 ms).
- **Harmony**: the bass's strongest low note in each bar was a tone of the
  bar's chord in 6 of 8 bars (the root in 3); chance is about 2 of 8.
- **Register**: 36 % of the bass part's energy is below 250 Hz, against 8 % in
  the guitar.
- float32 is deterministic (the same request twice gave the same audio).
  bfloat16 plays different notes than float32 for the same request, with the
  same tempo, the same 8-frame alignment and 5 to 7 of 8 chord tones.

### Which GPU do you need?
Peak memory comes from JAX (`peak_bytes_in_use`); smaller cards were emulated on
the RTX 3090 with `MRT3_IK_GPU_MEMORY_FRACTION` (JAX may use only that share of
the card) and then confirmed on a real RTX 3070.

| GPU or memory cap | Configuration | Peak (JAX) | Per frame, median / p95 | Works? | Real card? |
| --- | --- | --- | --- | --- | --- |
| RTX 3090 24 GB | float32 (default) | 12.2 GB | 36.2 / 38.9 ms | yes | real |
| RTX 3090 24 GB | bfloat16 | 7.1 GB | 34.1 / 36.3 ms | yes | real |
| 12 GB cap on the 3090 | float32 | out of memory while loading | | **no** | emulated |
| 12 GB cap on the 3090 | bfloat16 | 7.0 GB | 34.0 / 36.7 ms | yes | emulated |
| 8 GB cap on the 3090 | bfloat16 | 7.0 GB | 33.6 / 36.9 ms | yes | emulated |
| 6 GB cap on the 3090 | bfloat16 | out of memory while compiling | | **no** | emulated |
| **RTX 3070 8 GB** | bfloat16, up to 60 s per request | out of memory compiling the 60 s input encoder | | **no** | real |
| **RTX 3070 8 GB** | bfloat16, `MRT3_IK_MAX_SECONDS=20` | **5.7 GB** | **35.1 / 35.4 ms** | **yes** | real |

The smallest card that worked is a real **RTX 3070 8 GB** with bfloat16
weights and requests of up to 20 seconds, and it kept the live pace: in our
runs the time per frame is set by the step's overhead, not by the size of the
card. Not tried: cards under 8 GB, 16 GB cards, 40-series and 50-series cards,
AMD.

## Run
```bash
cp .env.example .env   # fill in tokens, project, IK_WORKER_ID
pip install -e ../../bindings/python requests numpy soundfile
python publish.py      # once: uploads backend.py to your tenant (needs INFERENCEKEY_USER_TOKEN)
python main.py         # writes inputs/guitar-100bpm.flac if missing, then a bass and a drum part
python main.py my-take.flac      # your own track (WAV, FLAC, OGG or MP3, up to 60 s; 20 s on 8 GB cards)
```
For an 8 GB card set `MRT3_IK_KERNEL_DTYPE=bfloat16` and `MRT3_IK_MAX_SECONDS=20`
in `.env` before `python main.py`.

`main.py` prints, per part, the GPU time, the time per 40 ms frame and the
round trip, and writes to `outputs/` the part alone (`<track>-bass.mp3`), the
mix with your track (`<track>-bass-mix.mp3`, the part 320 ms later, as the
model intends) and the JSON with every timing.

## The request
Chat completions on the workload's endpoint (`main.py` turns on its `chat`
route with `INFERENCEKEY_USER_TOKEN`; otherwise turn it on in the dashboard):

```python
body = {
    "model": "default",
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "<base64 FLAC>", "format": "flac"}},
        {"type": "text", "text": "electric bass guitar, funk"},          # the style
    ]}],
    "extra_body": {"role": "bass", "audio_format": "mp3", "mix": True},
}
r = requests.post(f"{base}/endpoint/{project}/magenta-rt3/v1/chat/completions",
                  headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=900)
out = json.loads(r.json()["choices"][0]["message"]["content"])
# out["audio_b64"] (the part), out["mix_b64"], out["timings"], out["jax_peak_mib"], out["attribution"]
```

Options in `extra_body`: `role` (`bass`, `drums`, `other`, `bass+drums`,
`bass+other`, `drums+other`, `bass+drums+other`; empty = the model decides),
`prompt` (the style, if not in a text part), `temperature`, `top_k`,
`cfg_musiccoca`, `cfg_audio`, `cfg_role`, `style_rvq_levels` (6),
`mix` (true), `mix_offset_frames` (8), `mix_gain`, `audio_format` (`mp3`,
`flac`, `wav`).

The same `backend.py` also runs on its own, without a worker:
`python -m inferencekey.backend.serve --port 18001 --backend backend:MagentaRT3Backend`,
then `POST /process` with `{"id": "1", "input": {"audio_b64": "...", "prompt": "...", "role": "drums"}}`
(our check on the RTX 3070: `/healthz` ready after 56 s, a 19.2 s drum part in 18.5 s).

## Things to know
- **Send FLAC or MP3, not WAV.** A 19 s WAV (3.6 MB, 4.9 MB in base64) never
  reached the worker in our test and the client got no error for minutes; the
  same track as FLAC (1.8 MB) went through every time.
- **This is one request per clip, not a live stream.** The platform forwards
  HTTP requests; the backend feeds the clip frame by frame and reports how long
  each frame took, which is what a live loop on the same card would see.
  Playing live (a microphone in, headphones out) needs the authors' apps or a
  loop on the machine with the GPU.
- **8 GB cards**: the input encoder is compiled once for the longest allowed
  clip; at 60 s that compile ran out of memory on the RTX 3070. With
  `MRT3_IK_MAX_SECONDS=20` it fits (5.7 GB peak).
- The first deploy installs JAX for CUDA (about 3 minutes) and downloads
  10.8 GB of the 13.7 GB repo (the MLX exports are skipped).
- JAX logs many `LocalDotProductSelfAttention produced output ... whose dtype
  does not match` warnings and a `ran out of memory trying to allocate 32.39GiB
  ... not a failure` line during the warm-up: both are harmless.
- The authors list genre coverage and non-lexical vocal sounds as known
  limitations; the model is trained mostly on instrumental stock music.

## Troubleshooting
| Symptom | Fix |
| --- | --- |
| `RESOURCE_EXHAUSTED: Out of memory` while the workload starts | Use `MRT3_IK_KERNEL_DTYPE=bfloat16` (7 GB instead of 12 GB); on 8 GB cards also `MRT3_IK_MAX_SECONDS=20`. |
| `the audio is N s; at most M s per request` | Cut the track, or raise `MRT3_IK_MAX_SECONDS` on a bigger card. |
| HTTP 503 / 404 on `/v1/chat/completions` | Turn on the workload's `chat` route (dashboard -> endpoint settings, or `INFERENCEKEY_USER_TOKEN` in `.env`). |
| The request hangs with a large WAV | Send FLAC or MP3 (see above). |
| Driver older than 580 | Replace `jax[cuda13]` with `jax[cuda12]` in `requirements.txt`, bump `VERSION` in `publish.py`, publish again. |
