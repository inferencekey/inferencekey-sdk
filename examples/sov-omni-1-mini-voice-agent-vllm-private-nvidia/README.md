# SOV-Omni-1-Mini as a voice agent on one 48 GB card (vLLM, FP8)

**SOV-Omni-1-Mini** from Salesforce is an open-weight, **audio-native** model
for voice agents: a Whisper large-v3-turbo encoder (with a small LoRA) and a
projector feed **Gemma 4 31B**, 31.4B parameters in all. It hears each user
turn as audio, with no transcript in between, next to a normal text system
prompt, tools and history, and answers with **text or tool calls**. English
only, 32K context, turn-based (no speech out: pair it with your own TTS).
License **Apache-2.0**.

The weights are BF16 (62.8 GB) and the model card asks for an 80 GB H100 or
H200. This example serves them on a **48 GB** card instead: the built-in
**`vllm`** backend (vLLM **0.35.0**, which has native `UltravoxModel` support)
quantizes the weights to **FP8 while loading** (`--quantization
fp8_per_tensor`), which brings them to 31.26 GiB. Then it runs the authors'
cookbook call:

1. downloads the cookbook's `examples/three_turns.wav` from the model repo and
   cuts it into its three user turns;
2. sends each turn as an OpenAI `input_audio` part, with the cookbook's system
   prompt and its two tools (`lookup_order`, `cancel_order`);
3. runs the tool calls on your side and prints the agent's replies.

Pass your own WAV files to run your own call: `python main.py turn1.wav turn2.wav ...`
(16 kHz mono, one file per user turn).

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the call, save `outputs/call.json`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |
| `requirements.txt` | Client side: the local SDK build, `requests`, `huggingface_hub` (plus `ffmpeg` on PATH). |

## Compatibility

- **GPU**: NVIDIA with **48 GB** and FP8 support (Ada or newer: L40, L40S,
  RTX 6000 Ada). Measured on an **NVIDIA L40 48 GB**. Older cards fall back to
  vLLM's Marlin FP8 kernels (not measured).
- **40 GB**: under a 40 GiB cap on the L40 (emulated, not a real card) it ran
  with `SOV_CONTEXT=16384`; the full 32,768 window did not fit (vLLM: "estimated
  maximum model length is 28416").
- **32 GB and below**: does not fit. The FP8 weights alone take 31.26 GiB.
- **BF16 as published** (`SOV_QUANTIZATION=none`): needs an 80 GB card. We did
  not run it.
- **Driver**: CUDA 13 (driver 580 or newer): vLLM 0.35.0 brings torch 2.14 for CUDA 13.
- **Disk**: about 60 GB for the weights plus the vLLM environment.

## What we measured

One NVIDIA L40 48 GB (driver 595.112.13), vLLM 0.35.0, FP8 per-tensor weights,
32,768 window, through the InferenceKey endpoint, greedy decoding, thinking off.

| Step | Result |
| --- | --- |
| First `ensure()` to ready | **836 s**: 466 s installing vLLM 0.35.0 from PyPI, then 340 s of vLLM start (weights 33 s, `torch.compile` 58 s, KV profiling and warm-up). The 62.8 GB download ran in parallel (243 s). |
| GPU memory | Weights 31.26 GiB; KV cache 37,874 tokens (1.16 calls at the full 32K window); peak **41,712 MiB** (`nvidia-smi`). |
| Reply time per model call | **1.5 to 4.0 s** for replies of 18 to 46 tokens. First token 0.57 s on the first turn, 1.0 to 1.7 s on later turns. |
| Writing speed | 18 to 19 tokens/s for one call. |
| Four calls at once (40 GiB cap) | Each 6-turn call took 21.5 to 22.1 s of model time, the same as one call alone (23.8 s). Slowest reply 3.2 s. |

What it got right and wrong, over a six-turn call of our own (an outdoor gear
shop: track a tent, cancel one item, ask about a refund):

- **Spelled email with a correction** ("K, O, V, A, C. Oh, no, wait, sorry.
  It's K, O, V, A, C, H"): read back and looked up as `marta.kovach@fastmail.com`
  in every run, also through a 300 to 3,400 Hz phone band with added noise.
  The authors' own spelled email: right in every run.
- **Tools in the right order**: `lookup_orders`, then `track_shipment`; it asked
  for confirmation before `cancel_item`, and cancelled only the item the
  caller named.
- **Arithmetic, thinking off**: the refund question (349 dollars, 10%
  restocking fee, 12 dollars shipping) came back wrong in 7 of 11 runs ($304.10
  six times, $294.10 once). The 4 right ones were one batch of identical
  parallel calls.
- **Arithmetic, thinking on** (`enable_thinking: true`, sent directly to vLLM):
  right in 2 of 2 runs, **$302.10**, in 14.2 to 14.4 s instead of about 3.5 s.

Caller turns in our call were synthetic speech (a local TTS voice); accents and
real phone lines were not tested.

## Run

```bash
cd ../../bindings/python && maturin develop --release && cd -
pip install -r requirements.txt
cp .env.example .env    # fill in real values
python main.py
```

Expected output (from our run, the wording can vary):

```
ready after 836.3 s
  AGENT (1.91 s): I can certainly help with that. Could you please provide the email address associated with your account?
  AGENT (2.33 s): Just to make sure I have it right, that is john.smith@example.com. Is that correct?
  tool lookup_order({'email': 'john.smith@example.com'}) -> {'order_id': 'W1234567', 'status': 'shipped', ...}  (2.02 s)
  AGENT (1.65 s): Your order for the wireless headphones has shipped and is expected to arrive this Thursday.
```

### The request

Each user turn is a 16 kHz mono WAV, base64, as an `input_audio` part. Send
every past turn again with the history: the model hears them all.

```bash
AUDIO=$(base64 -w0 turn1.wav)
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/sov-omni-1-mini/v1/chat/completions" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" -d @- <<EOF
{"model": "salesforce-sovereign-intelligence/SOV-Omni-1-Mini", "temperature": 0,
 "messages": [
  {"role": "system", "content": "You are a friendly phone support agent for Acme..."},
  {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "$AUDIO", "format": "wav"}}]}],
 "tools": [{"type": "function", "function": {"name": "lookup_order", "description": "Look up the customer's most recent order by their email address.",
   "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}}}]}
EOF
```

Keep each request under 8 MiB (the endpoint's body limit): about 3 minutes of
16 kHz 16-bit WAV across all turns of the call (base64 adds a third).

## Things to know

- **`--quantization fp8` no longer works for BF16 checkpoints in vLLM 0.35**:
  it raises "no longer supports online quantization". Use `fp8_per_tensor`
  (what this example does). It also quantizes the Whisper encoder and the
  projector, not only Gemma; embeddings and `lm_head` stay BF16.
- **Thinking per turn does not pass through the endpoint yet.** The model card
  switches reasoning per request with `chat_template_kwargs: {"enable_thinking": true}`
  (its reasoning router decides it). The InferenceKey endpoint forwards only
  `top_p`, `stop`, `presence_penalty`, `frequency_penalty` and `seed` besides
  the usual fields, so the switch is dropped and the model answers without
  thinking. To think on every turn, start the server with
  `SOV_EXTRA_ARGS='--default-chat-template-kwargs {"enable_thinking": true}'`
  (not measured by us).
- **Greedy is not fully repeatable across restarts and batches**: the refund
  answer changed between a restart ($294.10 instead of $304.10) and when four
  identical calls ran in one batch ($302.10).
- **The first deploy is slow** because the worker pip-installs vLLM 0.35.0
  (about 8 minutes on our host). Later starts on the same worker skip it.
- **No speech out**: the model writes text. Pair it with a TTS of your choice.

## Troubleshooting

- `To serve at least one request with the model's max seq len (32768) ... KV
  cache is needed, which is larger than the available KV cache memory`: the
  card is smaller than 48 GB. Lower `SOV_CONTEXT` (16384 worked under a 40 GiB
  cap).
- `No available memory for the cache blocks`: the card cannot hold the 31.26
  GiB of FP8 weights plus a cache (we saw it under a 31.5 GiB cap).
- 403 from the endpoint: the API key's `allowed_endpoints` does not include
  this workload.
