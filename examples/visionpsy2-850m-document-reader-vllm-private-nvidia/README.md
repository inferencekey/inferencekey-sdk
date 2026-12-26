# VisionPsy2-850M as a document reader on a small private card (vLLM or llama.cpp)

**VisionPsy2-850M** from Tether AI Research is an 0.85B vision-language model
(a picture and a question in, text out), post-trained from Qwen3.5-0.8B for
documents, charts and photos, under **Apache-2.0**. It runs on stock engines,
with no custom code.

This example deploys it on your worker, on either of two built-in backends, and
uses it as the invoice desk of a fictional food wholesaler:

- **`vllm`** (default): vLLM 0.35.0 with the BF16 weights
  ([qvac/VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M), 1.7 GB);
- **`llamacpp`** (`VP_ENGINE=llamacpp`): llama.cpp b13710 with the authors'
  4-bit GGUF ([qvac/VisionPsy2-850M-GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF),
  0.46 GB plus a 0.11 GB image encoder).

It reads every page in `documents/` (three invoices, a receipt, a chart), grades
each answer against what is printed, and writes `outputs/invoices.csv` with a
last column that says `ok` or `CHECK BY HAND`: subtotal + VAT must give the total.

| File | What it does |
| --- | --- |
| `main.py` | `ensure()` a fixed workload on your worker, wait until ready, read the pages, save `outputs/`, `delete()` (unless `IK_KEEP_ALIVE=1`). |
| `prepare_worker.sh` | Only for `VP_ENGINE=llamacpp`. Run once on the worker: prebuilt llama.cpp b13710 plus the CUDA runtime libraries of the same release. |
| `documents/` | Synthetic pages and `truth.json`. All names are fictional. |
| `.env.example` | The variables `main.py` reads. Copy to `.env`. |

## Compatibility

- SDK: local build in this repo. Language: Python >= 3.9.
- Placement: private (NVIDIA, CUDA 13 driver). Policy: fixed.
- GPU: 10 GB (RTX 3080) and 16 GB (RTX 2000 Ada) measured on real cards. With
  vLLM limited to about 4 GB of the 16 GB card the answers were as good.

## Run

```bash
# Only for VP_ENGINE=llamacpp: on the worker host, once, as the user the worker runs as
bash prepare_worker.sh

# On your machine:
cp .env.example .env              # fill in your tokens, project and worker id
pip install -r requirements.txt   # plus the local SDK build, see ../CONTRIBUTING.md
set -a; . ./.env; set +a
python main.py                          # vLLM, BF16
VP_ENGINE=llamacpp python main.py       # llama.cpp, 4-bit
```

Expected output (vLLM, RTX 2000 Ada):

```
invoice-01-clean.jpg: 9 of 9 fields right in 3.21 s
invoice-02-photo.jpg: 9 of 9 fields right in 1.85 s
invoice-11-photo.jpg: 8 of 9 fields right in 1.83 s; wrong: {"subtotal": {"printed": 8584.83, "read": 68584.83}}
receipt-2.jpg: 6 of 6 fields right in 0.84 s
chart-1.png: What is the value of Waste in Oct? Reply with the number only. -> 212 (right, 0.29 s)
```

The error in `invoice-11-photo.jpg` is real and repeatable: the euro sign is read
as a 6. It is in the folder on purpose, to show the check catching it.

The endpoint is OpenAI-compatible:

```bash
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/visionpsy2-850m/v1/chat/completions" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "default", "temperature": 0, "messages": [{"role": "user", "content": [
       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$(base64 -w0 documents/receipt-2.jpg)"'"}},
       {"type": "text", "text": "What is the total?"}]}]}'
```

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy VisionPsy2](https://docs.inferencekey.com/en/deploy/visionpsy2/).

## Measured (2026-12-26)

Fictional documents with known answers, temperature 0, thinking off. "Fields"
counts a value as right whatever the date format.

| Task | VisionPsy2 BF16 | VisionPsy2 4-bit | Qwen3.5-0.8B BF16 | Qwen3.5-2B BF16 |
| --- | --- | --- | --- | --- |
| 24 invoice pages, plain prompt | 211 of 216 | 204 of 216 | 199 of 216 | 206 of 216 |
| Same pages, the prompt in `main.py` | 215 of 216 | 215 of 216 | 212 of 216 | 216 of 216 |
| 6 receipts, plain prompt | 36 of 36 | 33 of 36 | 33 of 36 | 30 of 36 |
| 6 receipts, the prompt in `main.py` | 36 of 36 | 35 of 36 | 36 of 36 | 35 of 36 |
| Cells of 24 line-item tables | 816 of 816 | 816 of 816 | 812 of 816 | 816 of 816 |
| 18 questions on 6 charts | 18 | 17 | 12 | 14 |
| Does the subtotal add up? (6 invoices, 3 wrong) | 6 | 6 | 3 | 3 |
| 24 invoices, 4 at a time, RTX 2000 Ada | 14.3 s | 9.1 s | 15.1 s | 31.9 s |

### Memory and speed

| Hardware | Configuration | Peak GPU memory | One invoice | Four at a time |
| --- | --- | --- | --- | --- |
| RTX 2000 Ada 16 GB | vLLM BF16, `VP_GPU_UTIL=0.85` | 14,012 MiB | 1.6 s | 101 pages/min |
| RTX 3080 10 GB | vLLM BF16, `VP_GPU_UTIL=0.85` | 8,289 MiB | 1.1 s | 114 pages/min |
| limit on the 16 GB card | vLLM BF16, `VP_GPU_UTIL=0.45` | 7,336 MiB | 1.5 s | 101 pages/min |
| limit on the 16 GB card | vLLM BF16, `VP_GPU_UTIL=0.34` | 5,734 MiB | 1.5 s | 103 pages/min |
| limit on the 16 GB card | vLLM BF16, `VP_GPU_UTIL=0.23` | 3,992 MiB | 1.6 s | 86 pages/min |
| RTX 3080 10 GB | llama.cpp 4-bit, 4 slots of 16K | 3,577 MiB | 1.3 s | 166 pages/min |
| RTX 2000 Ada 16 GB | llama.cpp 4-bit, 4 slots of 16K | 3,432 MiB | 1.6 s | 159 pages/min |
| RTX 2000 Ada 16 GB | llama.cpp 4-bit, `VP_PARALLEL=1 VP_CONTEXT=8192` | 2,636 MiB | 1.6 s | - |
| 8 threads of an EPYC 7443, no GPU | llama.cpp 4-bit, see `.env.example` | 0 | 25 s | - |

vLLM reserves the share of the card you give it, so its memory column shows the
setting. The rows marked "limit" are not real smaller cards.

Ready times: vLLM 442 s the first time (747 s on the RTX 3080 host), mostly the
pip install, then about 50 s; llama.cpp 11 to 21 s once `prepare_worker.sh` has run.

## Things to know

1. **Say who the supplier is.** With a plain prompt the model gave the "Bill to"
   company as the supplier on one of our invoice layouts. One sentence fixed it.
2. **Ask for dates as printed and convert them in code.** Asked for
   `YYYY-MM-DD`, it mostly copied the printed date anyway, and the 4-bit build
   sometimes swapped day and month. `day()` in `main.py` does the conversion.
3. **Check amounts with arithmetic.** `amounts_add_up()` is what catches the
   misread euro sign.
4. **Repair the JSON.** It sometimes writes a bare `1,316.00`, which is not valid
   JSON; `parse()` handles it. `response_format` with a JSON schema had no effect
   through the endpoint in our test, although vLLM itself enforces it.
5. **llama.cpp needs `-ub` as large as a page.** `main.py` sets 4096: one of our
   pages is about 3,000 tokens.
6. Not tested: real scans, handwriting, very dense or multi-page documents. The
   authors warn about hallucinations on dense documents and long math, and say it
   is not for safety-critical decisions.

## Cost & cleanup

A `fixed` private workload keeps the GPU reserved while it exists. `main.py`
deletes it at the end unless `IK_KEEP_ALIVE=1`; if you keep it, call
`ManagementClient.delete("visionpsy2-850m")`, or delete it in the panel, when done.

## Troubleshooting

- 403 `endpoint_forbidden`: add `<project>/visionpsy2-850m` (or `<project>/*`) to
  the API key's `allowed_endpoints`.
- `max_in_flight=4: HTTP 403`: the SDK token lacks `assignment:write`; the
  example still runs, one page at a time.
- llama.cpp starts building from source: `prepare_worker.sh` has not run on that
  worker, or `VP_LLAMACPP_TAG` differs from the release it installed.

---
See [CONTRIBUTING.md](../CONTRIBUTING.md) and the
[tokens & placement overview](../README.md#tokens).
