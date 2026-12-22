# Fish Audio Realtime1-Mini-ATD: whose turn is it, every 320 ms (custom backend, private NVIDIA)

Serves [Fish Audio Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd),
the open **automatic turn detector** of Fish Audio's Realtime1-Mini voice-agent
suite. It listens to the caller's side of a call (16 kHz mono, no transcript,
no VAD) and, for every **320 ms chunk**, says what the caller is doing:
silent, speaking, a third party in the background, or one of five turn events:

| Event | What a voice agent does |
| --- | --- |
| `turn_taken` | the caller takes the floor or barges in: stop talking |
| `backchannel` | "mm-hm" while the agent talks: keep talking |
| `eager` (end of turn) | the caller paused after a complete thought: start drafting a reply, do not play it |
| `resumed` | the caller went on: throw the draft away |
| `turn_end` | the turn is over: play the reply |

The agent tells the model, per chunk, whether its own reply is playing. The
model is 4.86B parameters in bfloat16 (about 9.7 GB): a 32-layer causal audio
encoder and a 32-layer hybrid backbone (24 Gated DeltaNet + 8 attention
layers, initialised from Qwen3.5-4B).

This example ships a **custom Python backend** (`backend.py`) because no
built-in backend serves a streaming turn detector. It runs the inference code
Fish Audio ships with the weights (`streaming_engine.py`, `decode_chain.py`)
and, by default, their multi-call server engine (`realtime/atd_server/engine.py`
of [fish-realtime](https://github.com/fishaudio/fish-realtime), pinned): many
calls share one loaded model, their waiting chunks run in one forward pass
replayed from CUDA graphs. A request replays one or more recorded calls chunk
by chunk, exactly as a live line would deliver them, and returns the turn
events with their times plus the time the model took per chunk.

**License: Fish Audio Community License 1.1** (weights; the inference code is
Apache-2.0). Research, non-commercial use and commercial use by organisations
under USD 500,000 of yearly revenue are free. Running it inside your own
product (your own voice agent for your own users) is allowed under that
threshold; **offering turn detection as an API or hosted service to third
parties always needs a written license from Fish Audio** (section III(c)),
whatever your revenue. Read the [LICENSE](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/main/LICENSE).

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs in its own
  venv (Python 3.10 to 3.13; the worker installed PyTorch 2.16 for CUDA 13.2 and
  transformers 5.19).
- Placement: private NVIDIA GPU with bfloat16 (Ampere or newer), NVIDIA driver
  580 or newer. Tested on a real **NVIDIA L4 24 GB** and a real **RTX 5080 16 GB**;
  a 12 GB and a 10 GB card emulated with a PyTorch memory cap on the L4 (below).
  About 20 GB of free disk.
- Backend: custom (`fish-realtime1-mini-atd`, task `audio2text`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Fish Audio Realtime1-Mini-ATD](https://docs.inferencekey.com/en/deploy/fish-realtime1-mini-atd/).

## What we measured (2026-12-22)

| | NVIDIA L4 24 GB | RTX 5080 16 GB |
| --- | --- | --- |
| Ready after `ensure()`, fresh worker | 96.9 s (venv ~36 s, download 9.75 GB 40.6 s, load + CUDA graphs 15.6 s) | 130.9 s (venv ~86 s, download 16.9 s, load 22.1 s) |
| Ready again, weights and venv on disk | 10.8 to 16.5 s | 16.5 s |
| Model time per 320 ms chunk, one call | 61 ms median (shared engine), 68 ms (reference engine) | 52 ms median |
| Several calls at the pace of a live line | 4 calls 130 ms, 8 calls 154 ms, 12 calls 182 ms, 16 calls 222 ms median per chunk | 4 calls 99 ms |
| GPU memory (PyTorch peak) | 9.5 GB reference engine; 14.0 GB with 8 call slots; 18.9 GB with 16 | 11.7 GB with 4 call slots |

- In every multi-call run the only chunks over 320 ms were each call's first
  one, which also runs the model's 1.28 s silent preroll (all calls started at
  the same instant).
- **The authors' examples**: `sample_speech` matched their reference output
  26 of 26 chunks (max probability difference 0.013); `sample_multiturn` 107 of
  107 decoded tokens and 106 of 107 raw tokens (chunk 94: their reference says
  `turn_taken` at 0.97, ours `speak`; the decode chain gives `speak` in both).
  Same on the L4 and the 5080, with both engines.
- **Our support call** (`inputs/support-call.flac`, synthetic voice, 27.5 s,
  the agent talking in three spans): 7 of 7 moments right on both cards: each
  question's end gave `turn_end` 0.99 to 1.09 s after the caller stopped; a
  1.6 s pause in the middle of an account number gave no `turn_end`; "Mm-hmm"
  and "Yeah" while the agent talked gave nothing; "Sorry, wait" while the agent
  talked gave `turn_taken` 0.92 s after the caller started.
- **The same call through a phone line** (`inputs/support-call-phone.flac`:
  300-3400 Hz, 8 kHz, noise about 20 dB below the voice): 6 of 7. In the
  account-number pause it said `eager` then `turn_end` at 11.2 s, so an agent
  would have answered after "My account number is". The other six were right.

### Which GPU do I need?

| GPU or cap | Configuration | Peak GPU memory | Per chunk | Output OK? | Real or emulated |
| --- | --- | --- | --- | --- | --- |
| NVIDIA L4 24 GB | shared engine, 16 call slots | 18.9 GB (PyTorch), 21.7 GB (nvidia-smi) | 222 ms median with 16 live calls | yes | real |
| RTX 5080 16 GB | shared engine, 4 call slots | 11.7 GB | 52 ms one call, 99 ms with 4 | yes | real |
| 12 GB cap on the L4 (11.5 GiB) | shared engine, 2 call slots | 10.5 GB (PyTorch), 11.3 GB (nvidia-smi) | 66 ms median with 2 live calls | yes | emulated |
| 12 GB cap on the L4 | reference engine | 9.5 GB | 70 ms | yes | emulated |
| 10 GB cap on the L4 (9.9 GiB) | reference engine | 9.5 GB (PyTorch), 9.9 GB (nvidia-smi) | 67 ms | yes | emulated |
| 8 GB cap on the L4 (7.9 GiB) | reference engine | | | no: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 46.00 MiB` while loading | emulated |

Smallest card we ran it on: a real **RTX 5080 16 GB**. Under an emulated cap it
also loaded and gave the same events in 12 GB (two calls at once) and 10 GB
(one call). No real 12 GB or 10 GB card was in stock to confirm. 8 GB is not
enough for the bfloat16 weights.

Self-hosted check: on the RTX 5080, `python -m inferencekey.backend.serve --port 18101 --backend backend:FishAtdBackend`
with `ATD_IK_ENGINE=reference` answered `/healthz` after 13 s and `/process` `{"input": {"sample": "speech"}}` in 2.74 s
(26 of 26 chunks equal to the authors' reference, max probability difference 0.0006).

## Run it

```bash
cp .env.example .env            # fill in real values
pip install requests            # plus the local SDK build, see CONTRIBUTING
python publish.py               # once: uploads backend.py to your tenant
python main.py                  # ensure, wait, three calls, delete
python main.py --callers 8      # also 8 copies of the call at once, live pace
```

`main.py` deploys a `fixed` workload on `IK_WORKER_ID`, turns on the chat
route, and makes three requests: the authors' 34.5 s example (compared with
their reference output), `inputs/support-call.flac` and its phone-line
version, each checked against `inputs/support-call.json`. Outputs go to
`./outputs/*.json`. Set `IK_KEEP_ALIVE=1` to keep the workload afterwards.

## The request

`POST /endpoint/<project>/<workload>/v1/chat/completions`, the caller's audio
as an `input_audio` part (WAV, FLAC, OGG or MP3, any rate; send it as
recorded, without normalising it), the options in `extra_body`:

```json
{
  "model": "default",
  "messages": [{"role": "user", "content": [
    {"type": "input_audio", "input_audio": {"data": "<base64 FLAC>", "format": "flac"}},
    {"type": "text", "text": "turn detection"}]}],
  "extra_body": {"playing": [[3.8, 8.8], [14.4, 17.64]], "ticks": "events"}
}
```

| Option | Meaning |
| --- | --- |
| `playing` | seconds in which the agent's reply is playing (a span counts for a chunk if it covers at least 160 ms of it, the authors' rule) |
| `ticks` | `events` (chunks where something happens, default), `all` or `none` |
| `pace` | `fast` (default: as fast as the GPU goes) or `realtime` (one chunk every 320 ms) |
| `copies` | replay the same call N times at once (shared engine) |
| `calls` | several different calls at once: `[{"audio_b64": ..., "playing": [...], "name": ...}]` |
| `sample` | `speech` or `multiturn`: run the authors' bundled example and compare it with their reference output |

The answer (`choices[0].message.content`, JSON) has one entry per call with
`events` (`turn_start` with `how` and `start_ms`, `eager`, `resumed`,
`turn_end` with `trigger`, `context_reset`), `ticks` (per chunk: `raw` model
token, decoded `token`, `p_eot`, `p_speak`, `ms`) and the time per chunk
(`ms_p50`, `ms_p90`, `ms_p99`, `ms_max`, `chunks_over_320ms`), plus `gpu`
(device, PyTorch peak memory) and `runtime`.

Settings (workload `config.env` or environment): `ATD_IK_ENGINE` (`shared`
default, or `reference`: the model repository's single-call engine),
`ATD_IK_MAX_CALLS` (8; about 0.6 GB of GPU memory per call slot),
`ATD_IK_GPU_MEMORY_FRACTION` (0 = no cap; emulates a smaller card).

## Things to know
- **This is a replay, not a live socket.** The backend feeds a recorded call
  chunk by chunk as a live line would; for a live agent, run the authors'
  WebSocket server (`realtime/atd_server`, `python -m atd_server.server`), which
  uses the same engine.
- **Detection delay**: events come at the end of the chunk that confirms them.
  In our call `turn_taken` arrived about 0.6 to 0.9 s after the caller started
  and `turn_end` about 1 s after the caller stopped (the decode chain waits for
  a confirmation window; `eager` came about 0.35 s after the caller stopped).
- **Phone audio**: on our band-limited, noisy version one mid-number pause was
  taken as the end of the turn. Test with your own line audio.
- **Copies of a call batched together are not always bit-identical**: in one
  run of 8 copies, one copy skipped an `eager` before the same `turn_end`.
- The authors report, on one H200 with their production engine (FP8 KV cache,
  not in the open code), 7.5 ms per chunk for one call and 53.3 ms p99 for 640
  calls. We did not reproduce those numbers; the open engine on an L4 is the
  table above.
- The companion `realtime1-mini-thinker` (35B-A3B speech-in reasoning model,
  72 GB in bfloat16) is not part of this example and was not tested.

## Troubleshooting
- `CUDA out of memory` while loading: the card has less than about 10 GB free;
  use `ATD_IK_ENGINE=reference` and `ATD_IK_MAX_CALLS=1`, or a bigger card.
- `this workload takes at most N calls at once`: raise `ATD_IK_MAX_CALLS`
  (and check the memory above).
- `CUDA driver version is insufficient`: the backend venv gets the newest
  PyPI PyTorch (CUDA 13); it needs an NVIDIA driver 580 or newer.
