# Haru-122B-A10B-Preview full-duplex voice on one Blackwell GPU (vLLM-Omni custom backend, private NVIDIA)

**What it deploys:** [Haru-122B-A10B-Preview](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview)
by higurashi (Apache-2.0), a **full-duplex** spoken dialogue model continually
pretrained from Qwen3.5-122B-A10B (a mixture of experts: 122B parameters, 10B
active per token) and fine-tuned for stable conversations. It listens and
speaks at the same time, one 133 ms frame at a time (7.5 Hz), and decides by
itself when to talk, when to backchannel and when to stay quiet. A text
character card sets who it is and a 3 s to 3 min clip of one speaker sets its
voice. Nine main languages: English, Spanish, Portuguese, German, French,
Chinese, Japanese, Russian and Korean. It is a **research preview**: it chats
naturally, but it is not an assistant and not a reliable source of facts (the
authors say so).

Two backends, one folder:

| Variant | File, slug | Weights | GPU |
| --- | --- | --- | --- |
| **NVFP4 on vLLM-Omni** (default) | `backend.py`, `haru-122b-nvfp4-full-duplex` | [`Haru-122B-A10B-Preview-NVFP4`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-NVFP4), 80 GB (experts in NVFP4 after quantization-aware training) | One Blackwell GPU with 96 GB or more (RTX PRO 6000, B200, B300) |
| **GGUF on llama.cpp** | `backend_gguf.py`, `haru-122b-gguf-full-duplex` | [`Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF) `IQ2_S-IQ4_XS`, 52 GB | A 24 GB NVIDIA GPU and about 64 GB of system RAM (the routed experts run on the CPU) |

`backend.py` builds a separate venv with the versions the authors tested
(vLLM 0.32.0, vLLM-Omni 0.32.0, `haru-speech-vllm` 0.2.1) while the weights
download, writes the authors' deploy config `haru_122b_nvfp4` (MoE kernel
`cutlass`, 2 conversations at once, 8 GiB attention cache) and runs
`vllm-omni serve ... --omni` on a loopback port. `backend_gguf.py` builds the
authors' patched llama.cpp (`python -m haru_llama.build`, router-bias patch,
CUDA for the GPU it runs on) and uses `haru-speech-llama` 0.2.1 with the
authors' `DuplexSession`.

**How a request works:** the platform takes HTTP requests, so a call carries
one recorded caller clip (one turn or several). The backend opens a session
with the character card and the voice clip, feeds the clip frame by frame
exactly like a live line, keeps the "microphone" open for `tail_seconds` of
silence (8 by default) and returns the model's side of the call, a two-channel
copy (caller left, model right, one clock), the text the model wrote with its
timing, how long each 133 ms frame took, and when the model started to talk
after the caller's last word. It is not a live microphone stream: the platform
has no WebSocket passthrough.

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
Haru-122B](https://docs.inferencekey.com/en/deploy/haru-122b/).

## What we measured (2026-12-18)

Inputs: synthetic callers (English: Pocket TTS stock voice `anna`; Spanish: a
Gemini TTS prebuilt voice), voices given to the model from synthetic clips
(6.3 s English, 7.4 s Spanish), the same clips and cards as our Haru-4B test.
NVFP4 frame times are the round trip of one frame over the local WebSocket
(append sent, model frame back); GGUF frame times are measured by the
authors' `DuplexSession`.

| Card | Build | Time per 133 ms frame (median) | Peak on the card | Ready after `ensure()` |
| --- | --- | --- | --- | --- |
| RTX PRO 6000 Blackwell 96 GB | NVFP4, one call | 21.4 to 22.8 ms (6.0 to 6.2x real time) | 86,749 MiB | 272.3 s fresh (80 GB download 19.2 s, server start 213.3 s); 99.7 s warm |
| RTX PRO 6000 Blackwell 96 GB | NVFP4, two calls at once | 39.3 to 41.9 ms each | 86,749 MiB | |
| RTX PRO 6000 Blackwell 96 GB | NVFP4, 1 session, 2 GiB cache, 8192 positions | 21.4 to 21.6 ms | 80,423 MiB | |
| RTX 4090 24 GB, 62 GB RAM, 13.6 CPUs | GGUF IQ2_S-IQ4_XS, 3 expert layers on the GPU | 53 to 75 ms (1.8 to 2.5x) | 14,307 MiB | 306.5 s fresh (llama.cpp build 248.4 s, 52 GB download 40.6 s) |
| RTX A4500 20 GB, 62 GB RAM, about 10 CPUs | GGUF IQ2_S-IQ4_XS, 12 CPU threads | 71 to 83 ms (1.6 to 1.9x) | 13,665 MiB | 938.5 s fresh (llama.cpp build 753.3 s); 29.6 s warm |

- No frame took longer than 133 ms in any call (worst: 117 ms with two calls
  at once on the RTX PRO 6000, 133.16 ms on the RTX 4090 at live pace). With
  `pace: realtime` there were 0 late frames, also with two calls at once.
- The NVFP4 weights alone take 74.75 GiB on the card (vLLM "Model loading
  took 74.75 GiB"): no smaller card holds them. The GGUF build is the way to a
  24 GB card; it needs the system RAM for the experts.
- Asked for the capital of Australia (same clip as our Haru-4B test, which
  said "Sydney"): NVFP4 said "Canberra" in 2 of 3 default tries ("Can't you?"
  in the third) and again inside a 38 s call; with the smallest settings, "No,
  I don't."; the GGUF build said "Canberra" once, "Melbourne" once and "No, I
  don't" twice; on the RTX A4500, "Sydney". The 2-bit build gets this fact
  wrong more often than NVFP4.
- After a greeting or question it started talking 0.03 to 2.0 s after the
  caller's last word. After the 16 s story it stayed silent once (default
  settings, seed 1) and answered once at live pace.

## Run

```bash
cp .env.example .env          # fill in real values
# the SDK: local build of this repo, see ../CONTRIBUTING.md; the client also needs requests
python publish.py             # once: uploads backend.py (NVFP4, vLLM-Omni)
python main.py caller.wav my-voice.wav                       # English card
python main.py llamada.wav mi-voz.wav --language es --concurrent 2

# the GGUF variant on a 24 GB GPU with about 64 GB of RAM
python publish.py --variant gguf
HARU_BACKEND_SLUG=haru-122b-gguf-full-duplex HARU_WORKLOAD_SLUG=haru-122b-gguf \
  python main.py caller.wav my-voice.wav
```

`caller.wav` is what the other person says (any rate, mono or stereo).
`my-voice.wav` is 3 s to 3 min of ONE speaker: the voice Haru speaks with.
Haru ships without voices. Only use a voice you have the right to use.

Output in `./outputs`: `call-<lang>.wav` (the model, 24 kHz),
`call-<lang>.conversation.wav` (caller left, model right) and a `.json` with
the text, the per-frame timing and the GPU memory.

## The request

`POST {base}/endpoint/{project}/haru-122b/v1/chat/completions` with the
data-plane key (the chat route of a `text2audio` workload; `main.py` turns it
on with a dashboard token, or turn on "Chat" in Endpoint settings):

```json
{"model": "default",
 "messages": [{"role": "user", "content": [{"type": "input_audio",
   "input_audio": {"data": "<base64 WAV of the caller>", "format": "wav"}}]}],
 "extra_body": {"voice_clip_b64": "<base64 WAV, 3 s to 3 min of one speaker>",
                "voice": "marcos", "language": "es",
                "character": {"persona": "...", "name": "Marcos", "gender": "male",
                              "other_name": "Lucía", "relationship": "...", "situation": "..."},
                "tail_seconds": 8, "seed": 7, "concurrent": 1}}
```

The answer's message content is a JSON string: `audio_b64`,
`conversation_b64`, `format`, `text`, `words` (`[{"t": seconds, "text"}]`),
`timings` (`frame_ms_median`, `frame_ms_p95`, `frame_ms_max`,
`realtime_factor`, `frames_over_133ms`, `model_starts_after_caller_s`, ...),
`other_sessions` (with `concurrent: 2`), `setup_timings`, `gpu_used_mib_peak`.

Options: `voice` (keep the clip under a name), `language` (card language),
`character` or `system_prompt` (a ready card), `tail_seconds` (0 to 30),
`seed`, `temperature` (0.7), `top_k` (25), `top_p` (1.0), `guidance_scale`
(1 to 2, 1.5), `eop_bias` (> 0 makes it start talking sooner), `speak_first`,
`pace` (`offline` default, or `realtime`), `concurrent` (1 to the server's
`max_sessions`, NVFP4 only), `audio_format` (`wav` or `flac`). A result
travels in one platform message of at most 8 MB: long calls switch to FLAC
on their own.

## Settings (`HARU_*` environment variables, passed through by `main.py`)

| Variable | Default | What it does |
| --- | --- | --- |
| `HARU_MAX_SESSIONS` | `0` (authors: 2) | Conversations at once (NVFP4) |
| `HARU_KV_CACHE_GIB` | `0` (authors: 8) | Attention cache for all sessions (NVFP4) |
| `HARU_MAX_MODEL_LEN` | `0` (authors: 32768) | Positions per conversation, about an hour at 32768 (NVFP4) |
| `HARU_CODEC_BACKEND` | `auto` | `auto` (Triton codec when usable), `triton` or `torch` |
| `HARU_QUANT` | `IQ2_S-IQ4_XS` | GGUF folder: `IQ2_S-IQ4_XS` or `NVFP4` (GGUF variant) |
| `HARU_GPU_EXPERT_LAYERS` | `3` | Layers whose experts go to the GPU (GGUF variant) |
| `HARU_THREADS` | `0` (the container's CPUs) | CPU threads for the experts (GGUF variant) |
| `HARU_CACHE_DIR` | `~/.cache/haru122b-backend` | Where weights and the server venv go (keep it on a local disk) |

## Notes

- Disk: the NVFP4 variant needs about 100 GB (80 GB of weights, 9 GB of
  venv, 9 GB of uv cache); on our 100 GB container disk it filled to 93 %.
- The NVFP4 build needs a Blackwell GPU (FP4 tensor cores) and the `cutlass`
  MoE kernel: the model adds a learned bias to the expert choice, and vLLM's
  default FlashInfer TRT-LLM kernel picks the experts itself (refused at
  startup, the authors' config handles it).
- The GGUF variant runs the experts on the CPU: set `HARU_THREADS` to the
  CPUs the container may really use. On a pod that showed 48 host CPUs but
  had a quota of about 10, 48 threads made a frame take 170 ms (slower than
  real time); 12 threads, 72 ms. The backend reads the cgroup quota (v1 and
  v2) when `HARU_THREADS` is 0.
- The GGUF variant compiles llama.cpp with CUDA on the first start (4 minutes
  on 13.6 CPUs, 12.5 minutes on about 10); it needs git, CMake, a C++ compiler and `nvcc`
  (NVIDIA's CUDA images have them). It serves one conversation at a time.
- Self-hosted: `python -m inferencekey.backend.serve backend.py` serves the
  same class over HTTP (not tried on the GPU in our test).
