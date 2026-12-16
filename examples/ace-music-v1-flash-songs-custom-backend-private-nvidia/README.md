# ACE Music V1 Flash: whole songs with vocals (custom backend, private NVIDIA)

Serves [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash),
the open, local edition of ACE Music v1: **whole songs from a description and
optional lyrics**, up to 10 minutes of 48 kHz stereo, sung in 30 languages or
instrumental. Three models run in a chain: a looped language model (Qwen3.5 2B
whose 8 middle layers run twice per token) writes a plan, an optional score in
ABC notation and 25 music tokens per second; a 2B DiT and a convolutional
decoder turn the tokens into audio, one 30.72 s window at a time, while the song
is still being written.

The authors ship one program for it, `acemusic` (a Rust service with an HTTP
API that starts vLLM for the language model and PyTorch for the audio models).
No built-in backend runs it, so this example ships a **custom Python backend**
(`backend.py`) that installs the program of a pinned release (`v0.2.2`, checked
against its SHA-256), lets `acemusic setup` build its Python environment,
downloads only the model folders it needs (Hugging Face revision `24af681c`),
starts `acemusic serve` next to the backend and forwards each request to it.

**ACE Music.** Made by [ACE Music](https://acemusic.ai) (TimeDomain, Inc.). The
weights are under the [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE);
the program is Apache-2.0. Read the license before you ship anything: a product
that uses the model must show "ACE Music" linked to https://acemusic.ai (an API
or SDK without its own interface shows it in its help and docs); commercial use
is allowed, but above USD 500,000 of annual revenue you must tell the authors,
and **offering music generation itself as a service** (an API, an app built
mainly to make music from prompts) needs a separate written license from them.
Music made inside a product whose main purpose is something else (a game, a
video editor) does not.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts. The backend itself only needs
  `huggingface_hub`; the `acemusic` program brings a managed Python 3.13 with
  torch and vLLM (CUDA 13 wheels, about 9 GB of disk).
- Placement: private NVIDIA GPU, NVIDIA driver 580 or newer. Tested on a real
  **RTX A5000 24 GB** and a real **RTX 3070 8 GB**. About 20 GB of free disk
  (environment, 8.7 GB of weights with the INT8 language model, songs).
- Backend: custom (`ace-music-v1-flash`, task `text2audio`)   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy ACE Music V1 Flash](https://docs.inferencekey.com/en/deploy/ace-music-v1-flash/).

## What we measured (2026-12-16)
Defaults of the authors' service unless noted (score first, 16 DiT steps,
streamed). Same prompts and seeds on both cards. "Song written" is from the
request reaching the service to the last audio sample; the round trip adds the
file render (the service loudness-matches the song to -16 LUFS and encodes it,
4 to 10 s) and the transfer through the endpoint.

| | RTX A5000 24 GB, INT8 | RTX 3070 8 GB, INT4 |
| --- | --- | --- |
| Launch configuration (chosen by `acemusic` for the card) | streamed, float16 decoder, vLLM 60 % of the card, 4 GiB KV cache | streamed, low VRAM, split vocabulary, float16 decoder, 0.5 GiB KV cache |
| Ready after `ensure()`, fresh worker | **250 s**: environment 24 s and weights 13 s in parallel, then the service 224 s (language model load 165 s, warm-up song) | 415 s: environment 231 s and weights 89 s (slower host), service 180 s |
| Ready again, environment and weights on disk | 52 s | not tried |
| 60 s English song with lyrics | first audio 16.3 s; written in **25.2 s** (2.4x real time); 35.5 s round trip | first audio 16.4 s; written in **32.2 s** (1.9x); 40.7 s round trip |
| 60 s Spanish song with lyrics | written in 24.3 s; 31.6 s round trip | written in 32.9 s; 39.0 s round trip |
| 90 s songs (two of the authors' 200 built-in prompts) | first audio 19.4 to 19.7 s; written in 40.3 s (2.2x); 50.5 to 51.1 s round trip | first audio 18.5 s; written in 50.3 s (1.8x); 58.0 s round trip |
| 60 s instrumental | written in 24.4 s (2.4x) | written in 30.7 s (1.9x) |
| 180 s song | written in 87 s (2.1x), **but not delivered** (see "Things to know") | not tried |
| GPU memory | 14.6 GiB on the card while serving (most of it is vLLM's reserved share) | **5.9 GB** peak on the card |

Lyrics, checked with Whisper large-v3-turbo against the lyrics we sent: the
English song 40 of 42 words on both cards ("evening sun" heard as "inoxone" on
the A5000, an extra "oh oh oh" intro on the 3070); the Spanish song 27 of 27
words on the A5000 and 24 of 27 on the 3070 ("la ciudad" heard as "las
cildades"). The same seed and configuration gave byte-identical MP3 files on two
separate starts.

Other configurations on the RTX A5000, same 60 s English song and seed:

| Configuration | Ready | First audio | Song written | Peak on the card |
| --- | --- | --- | --- | --- |
| BF16 language model (`ACEMUSIC_IK_PRECISION=bf16`, what the program picks on 24 GB) | 157 s | 19.6 s | 30.6 s (2.0x) | 15.2 GB |
| INT8 (this example's default) | 51 s (compile cache warm) | 16.3 s | 25.6 s (2.3x) | 14.6 GB |
| INT8 + the DSpark draft model (`acemusic setup --with-drafter`) | 181 s | 17.1 s | 24.5 s (2.4x); music tokens 144 tok/s instead of 98 | 16.1 GB |
| The program's 8 GB configuration (`ACEMUSIC_SIMULATE_VRAM_GIB=8`: INT4, low VRAM, split vocabulary) | 169 s | **11.9 s** | 23.1 s (2.6x) | **6.0 GB** |
| The program's 12 GB configuration (INT8, low VRAM) | 61 s | 14.3 s | 26.6 s (2.2x) | 8.0 GB |

The draft model makes the language model about 1.5x faster, but on this card
the DiT and the decoder set the pace of a streamed song, so the whole song is
only 4 % faster. `ACEMUSIC_SIMULATE_VRAM_GIB` applies the configuration of a
smaller card; it does not cap the memory, so the 8 GB row was confirmed on the
real RTX 3070 above.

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
python main.py                    # an English song, a Spanish song and an instrumental
```
`main.py` deploys the workload, waits until it is ready and writes three MP3
files to `outputs/`. Set `IK_KEEP_ALIVE=1` to keep the workload afterwards. On a
card with 8 to 10 GB set `ACEMUSIC_IK_PRECISION=int4` in `.env` (it reaches the
backend through the workload's `config.env`; the other memory switches are
chosen by the program from the card).

## The request
`POST /endpoint/<project>/ace-music-flash/v1/audio/speech` (on by default for a
`text2audio` workload). `input` is the description of the song; the other fields
ride next to it. The answer is the audio file.
```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/ace-music-flash/v1/audio/speech" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": "Upbeat indie rock, bright female vocal, jangly guitars, 128 BPM",
       "lyrics": "[Verse]\nWindows down on the coastal road\n\n[Chorus]\nDrive on, drive on",
       "duration": 60, "seed": 7, "language": "en", "response_format": "mp3"}' -o song.mp3
```
Fields: `input` (or `caption`), `lyrics` (section tags such as `[Verse]`; empty
for an instrumental), `duration` (seconds, up to 150 by default), `seed`,
`language`, `bpm`, `keyscale`, `timesignature`, `abc` (score first, the
authors' default), `sampling`, `steps`, `cfg_scale`, `response_format` (`mp3`,
`wav` or `flac`).

For the timings and the plan the model wrote, use the chat route instead
(enable "Chat" in the workload's endpoint settings): the description goes in the
last user message, the fields above in `extra_body`, and the message content is
the backend's JSON: `audio_b64`, `format`, `seconds`, `seed`, `plan` (BPM, key,
language, the description the model wrote), `score` (with `abc`) and `timings`
(`first_audio_s`, `generate_s`, `x_realtime`, tokens per stage).

## Things to know
- **Songs longer than about 150 s do not come back through the endpoint.** The
  answer travels through the platform's message bus in one 8 MiB message, and
  the service's MP3 runs at about 320 kbit/s. A 180 s song (7.1 MB of MP3) was
  written in 87 s, then refused (`max_payload ... exceeded by message size of
  9598270`); the client waited the full 300 s and got a 504. The backend now
  refuses `duration` above 150 s up front (`ACEMUSIC_IK_MAX_SECONDS` changes it).
  WAV and FLAC are much larger: use them only for short clips.
- A fresh start spends 2 to 3 minutes loading the language model (vLLM compiles
  it: 165 s on the A5000, 129 s on the 3070); a restart with the compile cache on
  disk was ready in 51 to 52 s.
- One song at a time per workload by default. The service can decode up to 4
  queued songs together (`concurrency`), which we did not measure.
- The program writes its library, logs and settings under
  `~/.cache/acemusic-backend` on the worker (`ACEMUSIC_IK_CACHE_DIR`); songs are
  kept there until you delete them.
- Not tested: covers from a reference song, editing the score, LoRA adapters,
  songs longer than 3 minutes, AMD or Apple hardware.

## Troubleshooting
- `acemusic setup failed`: the worker needs outbound access to GitHub (the
  program), PyPI and the PyTorch index (the environment) and Hugging Face (the
  weights). The log is in `~/.cache/acemusic-backend/logs/setup-*.log`.
- Readiness stuck or `failed`: read `~/.cache/acemusic-backend/logs/serve-*.log`;
  its first line says which configuration the program chose for the card.
- 504 on a long song: see the first item of "Things to know".
