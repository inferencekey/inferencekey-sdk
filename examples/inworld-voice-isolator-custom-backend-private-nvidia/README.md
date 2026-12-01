# Inworld Voice Isolator on a custom backend (private NVIDIA GPU)

**What it deploys:** [Inworld Voice Isolator](https://huggingface.co/inworld/voice-isolator)
v1 by Inworld (Apache-2.0, code and weights), 48 kHz voice isolation (speech
denoising) for recordings and live audio. Two checkpoints of one band-split
dual-path network, both loaded by one workload:

| Checkpoint | Parameters | How it runs | For |
| --- | --- | --- | --- |
| `voice-isolator-v1` | 64M | offline: every frame sees its whole 8 s chunk | recordings, best quality |
| `voice-isolator-v1-realtime` | 58M | causal, 0, 20 or 40 ms look-ahead (63 ms algorithmic latency at 20 ms) | live audio |

Both keep the foreground voice and remove what surrounds it (noise, music,
other voices, the late room tail). They do not restore lost bandwidth (planned
for v2) and they are not speaker selectors. The two files weigh 0.49 GB.

The backend (`backend.py`, slug `inworld-voice-isolator`) wraps the authors'
package (`inworld-voice-isolation` 1.0.0 on PyPI, from
[github.com/inworld-ai/voice-isolator](https://github.com/inworld-ai/voice-isolator)).
`mode: "offline"` runs the offline model over the whole recording.
`mode: "streaming"` pushes the clip into a realtime session `piece_ms` at a
time, exactly as a microphone would deliver it, and reports how long each push
took on the GPU: under `piece_ms` means the card keeps up with live audio.
`streams: N` runs N live calls at once in one batched session. The platform
takes HTTP requests, not live audio streams, so a streaming request is a
recorded clip fed piece by piece: it measures what a live deployment would see
on the same card.

## What we measured (2026-12-01)

Inputs: five synthetic 10 to 13 s calls (Pocket TTS voices mixed with
generated fan noise, mains hum, keyboard clicks and other TTS voices at exact
levels) and five of the authors' demo recordings. Timings come from the
backend, on the GPU.

| | RTX A5000 24 GB | RTX 5080 16 GB |
| --- | --- | --- |
| Offline, 10 to 13 s clip | 1.75 to 2.05 s (5 to 7x real time) | 1.19 s (9 to 11x) |
| Realtime model, 20 ms pieces | 25 to 27 ms per piece: **falls behind** | 24 ms: **falls behind** |
| Realtime model, 40 ms pieces, 1 call | 25 to 30 ms median, 4 of 328 late | 24 ms, 5 of 328 late |
| Live calls at 40 ms that keep up (batched) | **4** (8: 102 of 328 late) | **8** (12: 103 late) |
| GPU memory, PyTorch peak | offline 6.9 GB; realtime 1.2 GB (1 call), 3.3 GB (4), 6.0 GB (8) | same |
| Ready after `ensure()` | 38.6 s on a fresh worker | 164.3 s (slower venv install) |

- The cost of one realtime step is about 20 to 25 ms whatever the block or
  piece size, on both cards: it is overhead, not GPU work. 20 ms pieces (the
  authors' streaming example) do not keep up on either card; 40 ms pieces do,
  at 20 ms more latency. bf16 (the default on CUDA) and fp32 are within 3 ms.
- **Smaller cards** (PyTorch memory capped on the A5000, emulated, not real
  cards): offline with its default 8 s chunks needs about 7 GB (passes under a
  7.5 GiB cap with identical output, out of memory at 5.5 GiB). With
  `chunk_seconds` 4 it needs 3.4 GB (passes 5.5 GiB, 0.3 dB worse); with 2 s,
  1.8 GB (passes 3.5 GiB, 2.6 dB worse). The realtime model for one call needs
  1.0 GB (passes a 1.8 GiB cap with identical output, fails at 1.0 GiB).
- **CPU:** the offline model ran at 0.1x real time on a Ryzen 7 5700X (12
  threads) and 0.21x on 9 threads of a Xeon Gold 6342; the realtime model took
  112 to 142 ms per 20 ms piece. Fine for an overnight batch, not for live audio.
- **Quality** (SI-SDR against the clean voice, our synthetic set): offline
  5 to 15 dB, 0 to 12.4 dB, 0 to 10.7 dB (four voices as loud as the caller);
  a clean recording is left alone (58 dB to the input). The realtime model
  matched it on steady noise (12 to 13 dB) but kept a talker 5 dB quieter than
  the agent, and with four voices as loud as the caller it muted the caller for
  about 7 s before locking on.

## Run

```bash
cp .env.example .env          # fill in real values
# the SDK: local build of this repo, see ../CONTRIBUTING.md; the client also needs requests
python publish.py             # once: uploads backend.py as a custom backend
python main.py noisy.wav                       # offline, then realtime (20 ms pieces)
python main.py noisy.wav --mode offline --background
```

Output in `./outputs`: `<name>.offline.flac` and `<name>.streaming.flac`
(48 kHz voice), `<name>.offline.background.flac` with `--background` (the
input minus the voice) and a `.json` per call with the timings.

## The request

`POST {base}/endpoint/{project}/voice-isolator/v1/chat/completions` with the
data-plane key (the chat route of a `text2audio` workload; `main.py` turns it
on with a dashboard token, or turn on "Chat" in Endpoint settings):

```json
{"model": "default",
 "messages": [{"role": "user", "content": [{"type": "input_audio",
   "input_audio": {"data": "<base64 WAV or FLAC, any rate>", "format": "wav"}}]}],
 "extra_body": {"mode": "streaming", "piece_ms": 40, "lookahead_ms": 20,
                "background": false, "audio_format": "flac"}}
```

The answer's message content is a JSON string: `audio_b64` (the voice),
`background_b64` (with `background: true`), `format`, `sample_rate`,
`seconds`, `model`, `timings` (offline: `compute_s`, `realtime_factor`;
streaming: `push_ms_median`, `push_ms_p95`, `push_ms_p99`, `push_ms_max`,
`late_pushes`, `pushes`, `algorithmic_latency_ms`, `realtime_factor`),
`gpu_used_mib_peak`, `torch_peak_allocated_mib`.

Options: `mode` (`offline` default, or `streaming`), `lookahead_ms` (0, 20,
40), `piece_ms` (5 to 1000, default 20), `streams` (1 to 64), `background`,
`output_sample_rate` (48000 default; 0 keeps the input rate), `audio_format`
(`flac` default, or `wav`). A request and its result each travel in one
platform message of at most 8 MB: send FLAC, and keep a clip to about a minute
when you ask for the background too.

## Settings (`VOICE_ISOLATOR_*` environment variables, passed through by `main.py`)

| Variable | Default | What it does |
| --- | --- | --- |
| `VOICE_ISOLATOR_DEVICE` | `auto` | `auto` (CUDA when available), `cuda` or `cpu` |
| `VOICE_ISOLATOR_PRECISION` | `auto` | `auto` (bf16 autocast on CUDA, fp32 on CPU), `fp32`, `fp16`, `bf16` |
| `VOICE_ISOLATOR_GPU_MEMORY_GB` | `0` (no cap) | Caps the GiB PyTorch may allocate, to check a smaller card |
| `VOICE_ISOLATOR_CPU_THREADS` | `0` | PyTorch CPU threads (0 = PyTorch default) |
| `VOICE_ISOLATOR_MAX_INPUT_SECONDS` | `600` | Longest clip per request |

## Notes

- One request at a time per worker (the backend holds a lock). Several live
  calls share the GPU through `streams`, one batched step per tick.
- Offline memory does not grow with the length of the clip: long recordings
  run in 8 s chunks, one after another (24.7 s took the same 6.9 GB as 10 s).
- The authors' optional `[fast]` extra (`mamba-ssm`, `causal-conv1d`) was not
  installed or measured.
