# Hy-MT3-30B-A3B on one 48 GB card (vLLM, official FP8, game localization)

**Hy-MT3** is Tencent Hunyuan's third-generation translation family (1.8B, 7B
and a 30B-total, 3B-active mixture-of-experts), covering **102 languages**,
under the **Apache-2.0** license. It is a dedicated translator: no system
prompt, no thinking, and a set of prompt templates from the authors for
glossaries, styles, delimiters and structured data. The authors also tuned it
for game localization (placeholders, rich text, terminology).

This example deploys the official FP8 build
([tencent/Hy-MT3-30B-A3B-FP8](https://huggingface.co/tencent/Hy-MT3-30B-A3B-FP8),
30.6 GB) with the built-in **`vllm`** backend (vLLM 0.34.0 from PyPI, no build
from source) on a single 48 GB NVIDIA card, opens the assignment to 16
requests at a time, and then:

1. translates the model card's own example (Chinese to English) through the SDK's `generate_text()`;
2. translates a 12-string game UI table (`strings.en.json`, with `{vars}`,
   `%d`, `<color>` tags and `[tokens]`) in one request with the authors'
   structured-data template, and checks that the JSON, the keys and every
   placeholder survived;
3. translates a quest text with and without a glossary (the authors'
   terminology template);
4. sends the 48 strings of a batch (12 strings x German, Japanese, Basque,
   Swahili) 16 at a time and reports strings per second and placeholders kept.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/answers.json`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `strings.en.json` | The fictional game's string table used by the calls. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |
| `requirements.txt` | Client side: the local SDK build and `requests`. |

## Compatibility

- **GPU**: NVIDIA with **48 GB** (RTX A6000, L40S, RTX 6000 Ada) for full
  speed. Measured on an RTX A6000 (Ampere): vLLM serves the FP8 weights with
  its Marlin weight-only kernels there; Ada and newer cards run FP8 natively.
- **32 GB (RTX 5090)**: does not start without offload with vLLM 0.34.0 (no
  memory left for the KV cache, measured). With `--cpu-offload-gb 3` it runs,
  but at about 7 tokens/s. For a 16 to 24 GB card, use **Hy-MT3-7B-FP8**
  instead (measured under a 16 GB cap, see below).
- **Driver**: CUDA 13 (driver 580 or newer): vLLM 0.34.0 brings torch 2.14 cu130.
- **Context**: the model card's `max_context` is 8,192 tokens.

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
Hy-MT3](https://docs.inferencekey.com/en/deploy/hy-mt3/).

## Measured on one RTX A6000 48 GB (2026-12-02)

| What | Value |
| --- | --- |
| Time to ready, fresh worker (`ensure()` to serving) | 365 s: vLLM install 167 s, weights 14 s, load 22 s (28.64 GiB), engine init 122 s (torch.compile 33 s) |
| KV cache at `--gpu-memory-utilization 0.92` | 14.45 GiB = 153,600 tokens (18.75 requests of 8,192 at once) |
| One request | 116 to 117 tokens/s, first token 0.13 to 0.26 s |
| 12-string table, one request | 3.2 to 4.9 s; valid JSON and same keys in 10 of 10 languages; placeholders kept in 119 of 120 strings |
| Batch, 96 strings (12 x 8 languages), 16 at a time | 8.0 s: 12 strings/s, 305 tokens/s; placeholders kept in 95 of 96 |
| Glossary | every term that appeared in the text was used, in Spanish and German |

Placeholder slips we saw (all in newly supported languages): Icelandic
`<b>` lost its `>` once, Basque turned `{item_name}` into `{Eitema_name}`
once. Check placeholders before you ship a string.

Without a glossary, invented names change from run to run ("Tidewardens"
became "Guardacuellas" in one Spanish run and "Guardacorrientes" in the next;
German kept the English word). With the glossary template the terms came out
right every time. Use a glossary for every proper name.

### Smaller cards

| GPU or cap | Model and configuration | GPU memory | Speed | Output | Real or emulated |
| --- | --- | --- | --- | --- | --- |
| RTX A6000 48 GB | 30B-A3B FP8, util 0.92, 8,192 ctx | about 45 GB reserved | 117 tok/s; 12 strings/s batched | right | real |
| 32 GB cap on the A6000 | 30B-A3B FP8, util 0.67 | 32,565 MiB serving | 116 tok/s | right | emulated (see note) |
| RTX 5090 32 GB | 30B-A3B FP8, util 0.95 to 0.99, FP8 KV, 4,096 to 8,192 ctx | 31,060 to 31,782 MiB | - | does not start: no memory for the KV cache | real |
| RTX 5090 32 GB | 30B-A3B FP8, `--cpu-offload-gb 3`, FP8 KV, 4,096 ctx | - | 7.2 tok/s | right (table 12/12) | real |
| 24 GB cap on the A6000 | 30B-A3B FP8, `--cpu-offload-gb 8`, util 0.50 | 24,281 MiB serving | 22 tok/s | right | emulated (see note) |
| 16 GB cap on the A6000 | **Hy-MT3-7B-FP8**, util 0.33 | 15,385 MiB | 78 tok/s; 25 strings/s batched | right (95/96 placeholders) | emulated |

Note: on the A6000, loading the 30B FP8 weights briefly took 42 to 48 GB
(the Marlin repack on Ampere) before settling under the cap, so the emulated
32 GB and 24 GB rows do not prove that a real card of that size can load it.
The 7B row had no such peak.

## Prerequisites

- A private NVIDIA worker registered in your InferenceKey project (48 GB,
  CUDA 13 driver). Copy its id into `IK_WORKER_ID`.
- An SDK token (`ik_sdk_`, scopes `workload:read`, `workload:write`,
  `assignment:write`) and an API key (`ik_live_`) whose `allowed_endpoints`
  includes this workload.

## Run

```bash
cp .env.example .env    # fill in the values
# install the local SDK, see ../CONTRIBUTING.md#4-depending-on-the-sdk
pip install -r requirements.txt
python main.py
```

## What it does

`main.py` declares a `vllm` workload pinned to your worker
(`ExecutionPolicy.FIXED`) with this command (the worker adds host and port):

```
vllm serve tencent/Hy-MT3-30B-A3B-FP8 --revision 2f9b56b50b9e0697853a625db6766219493fb96d \
  --tensor-parallel-size 1 --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 32
```

and `vllm_version="0.34.0"`. vLLM has served this architecture (`hy_v3`)
since 0.32; the model card's "build vLLM from source" is not needed.

A request is a plain chat completion with the authors' template as the user
message and their sampling for the 30B model (`temperature` 0.7, `top_p` 1.0):

```bash
curl $INFERENCEKEY_BASE_URL/endpoint/<project>/hy-mt3-30b/v1/chat/completions \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "tencent/Hy-MT3-30B-A3B-FP8", "temperature": 0.7, "top_p": 1.0, "max_tokens": 512,
       "messages": [{"role": "user", "content": "Translate the following text into Spanish. Note that you should only output the translated result without any additional explanation:\n\nPress [KEY_DASH] to dash through the waves."}]}'
```

## Things to know

1. **No system prompt.** The authors' templates go in the user message.
2. **Use the glossary template for names.** Without it, invented names vary
   from run to run.
3. **Check placeholders** in the languages new in Hy-MT3 (we saw two slips in
   Basque and Icelandic out of 216 strings).
4. **Open the assignment to several requests.** Translation is many short
   requests; `allow_parallel_requests()` sets `max_in_flight` so vLLM can
   batch them (12 strings/s at 16 at a time; a short string alone takes about 0.4 to 0.5 s).

## Cost & cleanup

A `fixed` private workload keeps the GPU reserved while it exists. `main.py`
deletes it at the end unless `IK_KEEP_ALIVE=1`; if you keep it, call
`ManagementClient.delete("hy-mt3-30b")` (or delete it in the panel) when done.

## Troubleshooting

- `ValueError: To serve at least one request with the model's max seq len (8192) ...`
  or `No available memory for the cache blocks`: the card is too small for
  the weights plus the KV cache (a 32 GB card). Use a 48 GB card, add
  `HYMT3_EXTRA_ARGS=--cpu-offload-gb 3 --kv-cache-dtype fp8` with
  `HYMT3_CONTEXT=4096` (slow), or switch to Hy-MT3-7B-FP8.
- `FileNotFoundError: ... 'ninja'` at warm-up when you run vLLM by hand: put the
  venv's `bin` on `PATH` (the worker's own install does this for you).
