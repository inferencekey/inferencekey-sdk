# Nanbeige4.3-3B as a tool-calling agent on one 24 GB card (vLLM, BF16)

**Nanbeige4.3-3B** from the Nanbeige team is a compact agent model with 3B
non-embedding parameters built as a **looped transformer**: 22 physical layers
that run twice per token (44 layer passes, each pass with its own KV cache),
a 512K context, and the **Apache-2.0** license. It was distilled on-policy from
Nanbeige4.3-33B and is pitched for tool use, office work, coding and deep
research, with a fast non-thinking mode.

This example deploys the BF16 weights
([Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B),
8.3 GB) with the built-in **`vllm`** backend (vLLM **0.35.0**, which serves it
through its Transformers backend from the authors' Hub code,
`--trust-remote-code`) on a single NVIDIA card, with the model card's parsers
(reasoning `qwen3`, tools `qwen3_coder`), and then:

1. asks the model card's own question through the SDK's `generate_text()`;
2. lets up to 8 requests reach vLLM at once (the assignment starts with one);
3. runs a small service-desk agent: four tools (find the laptop, check the
   warranty, check loaner stock, open a ticket), the tool loop on your side,
   and the answer to the employee.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, run the calls, save `outputs/answers.json`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |
| `requirements.txt` | Client side: the local SDK build and `requests`. |

## Compatibility

- **GPU**: NVIDIA with **24 GB** for a 65,536-token window in BF16 (RTX 3090
  measured), or 131,072 with `NANBEIGE_KV_DTYPE=fp8`. A real **16 GB** card
  (RTX 2000 Ada) runs it with `NANBEIGE_CONTEXT=32768`, slower.
- **Driver**: CUDA 13 (driver 580 or newer): vLLM 0.35.0 brings torch 2.14 for CUDA 13.
- **The KV cache is twice a normal 3B model's**: 176 KiB per token in BF16,
  because each of the 44 layer passes keeps its own K and V.
- **Smaller cards**: the authors' official GGUF quants on llama.cpp fit in
  about 4 to 5 GB (measured on the RTX 3090, see below). That path uses the
  `llamacpp` backend, not this example.

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy Nanbeige4.3-3B](https://docs.inferencekey.com/en/deploy/nanbeige4-3-3b/).

## Measured (2026-12-13)

| What | RTX 3090 24 GB | RTX 2000 Ada 16 GB |
| --- | --- | --- |
| Setup | weights 8.36 GB in 68 s; first `ensure()` to ready 1,016.6 s (pip install of vLLM 0.35.0 and torch about 13 min, vLLM start 219 s) | same install, first start failed by 30 MB of KV cache and the worker retried it by itself |
| Ready with vLLM already installed | 99.6 to 100.1 s | - |
| Window / KV cache | 65,536; 12.83 GiB = 75,776 tokens (0.92 of the card) | 32,768; 34,304 tokens |
| Peak GPU memory | 21,818 MiB | 14,488 MiB of 16,380 |
| Decode, one request | 48.7 to 49.2 tok/s | 15.2 tok/s |
| Four requests at once (`max_in_flight` 8) | 193 tok/s together, 10.6 s for 4 x 512 tokens | - |
| Service-desk agent, thinking | all 10 of our checks in 16 of 17 runs (all settings); the other left the loaner off the ticket; 36.6 to 46.8 s through the endpoint | right 2 of 2, 106 to 118 s |
| Service-desk agent, fast mode (`NANBEIGE_THINKING=0`) | 12 to 18 s; ticket opened in 9 of 11 runs, loaner linked in 3 of 11 | - |
| Handbook with 3 policies hidden at 4K / 32K / 60K tokens | 3 of 3 at every size; first token 1.6 / 19.1 / 50.2 s | 3 of 3 at 4K and 32K; first token 2.1 / 30.0 s |

### Which GPU (VRAM ladder)

| GPU or cap | Configuration | Peak GPU memory | Speed | Agent / answers | Real card or emulated |
| --- | --- | --- | --- | --- | --- |
| RTX 3090 24 GB | vLLM BF16, 65,536 window | 21,818 MiB | 49 tok/s | right | real |
| RTX 3090 24 GB | vLLM BF16, fp8 KV, 131,072 window | 21,794 MiB | 49 tok/s; 120K prompt: first token 159.9 s, then 29.3 tok/s | right, 3 of 3 at 120K | real |
| 16 GB cap | vLLM BF16, util 0.62, 32,768 window | 14,514 MiB | 49 tok/s | right | emulated on the 3090 |
| RTX 2000 Ada 16 GB | vLLM BF16, 32,768 window | 14,488 MiB | 15.2 tok/s | right | real |
| 12 GB cap | vLLM BF16, fp8 KV, util 0.47, 16,384 window | 10,944 MiB | 49 tok/s | right | emulated on the 3090 |
| about 5 GB | official Q6_K GGUF, llama.cpp b13171, KV q8_0/q5_1, 16,384 window | 4,774 MiB | 99 tok/s | agent 1 of 2 fully right (loaner not linked once) | memory used on the 3090 |
| about 4 GB | official Q4_K_M GGUF, llama.cpp b13171, KV q5_1/q5_1, 16,384 window | 3,786 MiB | 107 tok/s | agent 7 of 8 fully right (loaner not linked once); 3 of 3 at 4K | memory used on the 3090 |
| about 5.5 GB | same Q4_K_M, 40,960 window | 5,490 MiB | 108 tok/s; 32K prompt: first token 19.7 s, then 24.2 tok/s | 3 of 3 at 32K | memory used on the 3090 |

The caps are vLLM's `--gpu-memory-utilization` on the 24 GB card; the GGUF
rows are the memory llama.cpp used on it. No real 8 or 12 GB card was in stock.

## Prerequisites

- A private NVIDIA worker registered in your InferenceKey project (24 GB,
  CUDA 13 driver). Copy its id into `IK_WORKER_ID`.
- An SDK token (`ik_sdk_`, scopes `workload:read`, `workload:write`,
  `assignment:write`) and an API key (`ik_live_`) whose `allowed_endpoints`
  includes this workload.

## Run

```bash
cp .env.example .env    # fill in the values
# install the local SDK, see ../CONTRIBUTING.md#4-depending-on-the-sdk
pip install -r requirements.txt
python main.py                      # thinking (default)
NANBEIGE_THINKING=0 python main.py  # fast mode, a second workload
```

## What it does

`main.py` declares a `vllm` workload pinned to your worker
(`ExecutionPolicy.FIXED`) with `vllm_version="0.35.0"` and this command (the
worker adds host and port):

```
vllm serve Nanbeige/Nanbeige4.3-3B --revision 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 \
  --trust-remote-code --max-model-len 65536 --kv-cache-dtype auto --gpu-memory-utilization 0.92 \
  --max-num-seqs 8 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

With `NANBEIGE_THINKING=0` it adds
`--default-chat-template-kwargs '{"enable_thinking": false}'` and uses the slug
`nanbeige43-3b-fast`.

Request (OpenAI-compatible, any client):

```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/nanbeige43-3b/v1/chat/completions" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "Nanbeige/Nanbeige4.3-3B", "temperature": 1.0, "top_p": 0.95, "top_k": 20,
       "messages": [{"role": "user", "content": "Which number is bigger, 9.11 or 9.8?"}]}'
```

The answer comes in `choices[0].message.content`, the thinking in
`reasoning_content`; tool calls in `tool_calls`.

## Things to know

1. **Fast mode is a server setting here.** A per-request
   `chat_template_kwargs: {"enable_thinking": false}` did not reach vLLM
   through the endpoint in our test (the model kept thinking); calling vLLM
   directly it worked. So `main.py` sets it with
   `--default-chat-template-kwargs` on a second workload.
2. **Fast mode skips steps.** In 11 fast runs it opened the ticket 9 times and
   linked the loaner laptop 3 times; once it stopped to ask before opening the
   ticket, and once it told the employee a ticket was open without creating it.
   With thinking, 16 of 17 runs passed all our checks (the other one left the
   loaner off the ticket). Use thinking for actions, fast mode for answers.
3. **Long prompts are slow to read.** About 1,200 prompt tokens per second at
   60K on the RTX 3090 (50 s to the first token) and 750 per second at 120K.
   A repeated prefix is cached by vLLM (the same 60K handbook a second time:
   7.3 s).
4. **One request at a time unless you open the assignment.** Four parallel
   requests were served one after the other (46 tok/s together) until
   `max_in_flight` was raised to 8 (193 tok/s together); `main.py` does it.
5. **Pass your own system prompt.** Without one, the chat template inserts a
   default system prompt in Chinese.
6. **On a 16 GB card, 32,768 is at the edge**: one start was 30 MB short of KV
   cache and the worker's retry succeeded. Use `NANBEIGE_CONTEXT=28672` or
   `NANBEIGE_KV_DTYPE=fp8` for margin.
7. **The first start installs vLLM** (about 13 minutes on our host, mostly
   PyPI downloads); later starts on the same worker take about 100 s.

## Cost & cleanup

A `fixed` private workload keeps the GPU reserved while it exists. `main.py`
deletes it at the end unless `IK_KEEP_ALIVE=1`; if you keep it, call
`ManagementClient.delete("nanbeige43-3b")` (or `nanbeige43-3b-fast`), or
delete it in the panel, when done.

## Troubleshooting

- `ValueError: To serve at least one request with the model's max seq len ...`
  at start: lower `NANBEIGE_CONTEXT`, use `NANBEIGE_KV_DTYPE=fp8`, or raise
  `NANBEIGE_GPU_UTIL` a little (the error prints the largest length that fits).
- 403 `endpoint_forbidden`: add `<project>/nanbeige43-3b` (or `<project>/*`)
  to the API key's `allowed_endpoints`.
- `max_in_flight=8: HTTP 403`: the SDK token lacks `assignment:write`; the
  example still runs, one request at a time.

---
See [CONTRIBUTING.md](../CONTRIBUTING.md) and the
[tokens & placement overview](../README.md#tokens).
