# OmniEVIE-4B evidence retrieval over PDF pages and video (custom backend, private NVIDIA)

Serves [OmniEVIE-4B](https://huggingface.co/tencent/OmniEVIE-4B) (Tencent IMA
Product Center and Tencent Youtu Lab, Apache-2.0), a 4.5B **multimodal
multi-vector retrieval** model built on Qwen3.5-4B. It turns a document page,
an image, a text or a whole video into **at most 128 vectors of 64 int8
numbers** (about 8 to 9.5 KB per record) and a question into one vector per
token. A three-stage index scores the records on the CPU, and because each
stored vector is a cluster of page patches or video frames, the best match
also says **where** the answer is: a box on the page or a time span in the
video.

No built-in backend serves it, so this example ships a **custom Python
backend** that runs the authors' own `omnievie` package (pinned to commit
`af998169` of [github.com/Tencent/OmniEVIE](https://github.com/Tencent/OmniEVIE),
weights at revision `5a23e3fe`), publishes it to your tenant and deploys it on
your NVIDIA worker. One endpoint does both jobs: index documents, then ask.

## Compatibility
- SDK: local build in this repo (see [CONTRIBUTING](../CONTRIBUTING.md#4-depending-on-the-sdk))
- Language: Python >= 3.9 for the client scripts; the backend runs on CPython
  3.10 to 3.12 (the worker provisions it with `uv`: torch 2.7.1 + CUDA 12.6,
  transformers 5.17.0, flash-attn 2.8.1 from a prebuilt wheel)
- Placement: private NVIDIA GPU with **16 GB or more**, driver 550 or newer.
  Tested on a real **RTX 4090 24 GB** and a real **RTX 2000 Ada 16 GB**. About
  16 GB of disk (venv plus 9.1 GB of weights). Video needs `ffmpeg` on the
  worker (the backend falls back to the `imageio-ffmpeg` binary).
- Backend: custom (`omnievie`), task type `embedding`   Policy: `fixed`

Step-by-step guide, self-hosted or on InferenceKey: [How to deploy
OmniEVIE-4B](https://docs.inferencekey.com/en/deploy/omnievie-4b/).

## What we measured (2026-12-10)
bf16, flash_attention_2, warm calls. Corpus: 208 PDF pages (120 dpi JPEGs) from
six public documents (NIST AI RMF 1.0, three chapters of the FAA Pilot's
Handbook, the EIA Annual Energy Outlook 2023 narrative, the OmniEVIE technical
report) and three public-domain NASA clips of about 2.5 minutes (480 px, 1
frame/s, about 1 MB each). 14 page questions and 6 video questions written by us.

| | RTX 4090 24 GB | RTX 2000 Ada 16 GB |
| --- | --- | --- |
| Ready after `ensure()` on a fresh worker | 182 s, of which about 137 s were a worker misconfiguration on our side | **76 s** |
| Model load in `setup()` | 12.4 s (weights 8.6 GiB on the GPU) | |
| Index one page | **0.33 s** median on the GPU, 3.3 to 5.8 s round trip for 4 to 8 pages | 1.0 s median |
| Index one 2.5-minute clip | 5.4 to 5.8 s | 9.6 to 10.4 s |
| Whole corpus (211 records) | 187 s wall, 87 s on the GPU | 321 s wall, 240 s on the GPU |
| Peak GPU memory (nvidia-smi) | 10.0 GiB | 9.6 GiB |
| Encode a question | 0.05 s | 0.08 s |
| Search 211 records, one CPU thread | 6 to 31 ms | 13 to 18 ms |
| Box on a page / span in a clip | 0.03 to 0.6 s / 3.0 to 3.7 s | 0.08 s / 8 to 9.6 s |

Answers:
- **Right page first for 10 of 14 questions, all 14 in the top 5**, on both cards.
- The boxes: with the authors' default filter (`max_area_ratio` 0.05) only 5 of
  14 questions got a box; with 0.15 (this backend's default) 11 did, and 7 of
  those 11 sit on the passage that answers the question.
- Video: the right clip came first for 5 of 6 questions. With 1 frame/s and 8
  windows (this backend's default) 4 of 6 spans land on the moment; with the
  authors' 0.5 frame/s and 4 windows, 2 of 6. One miss: "the aircraft body falls
  from the tall gantry" pointed at the opening slate, whose text describes it.
- Across the two cards the top 3 were identical for 13 of 20 questions (bf16
  numerics); one video question found the right clip only on the 16 GB card.

Single-thread CPU search over a large index (the authors' `ThreeStageIndex`,
AMD EPYC 75F3, one pinned thread, 20 real questions; the extra records are
jittered copies of our 211, so read it for speed, not accuracy):

| Records | Our median | Authors report |
| --- | --- | --- |
| 100,000 | 186 ms | 41.6 ms |
| 1,000,000 | 287 ms (12.5 GiB RAM, 8.2 GB of codes) | 55.0 ms |

Smaller cards (PyTorch memory capped on the RTX 4090 with
`OMNIEVIE_VRAM_LIMIT_GIB`, 10 pages and one clip each, rankings compared with
the uncapped run):

| Budget | Settings | Result |
| --- | --- | --- |
| no cap | flash_attention_2 | 0.39 s a page, PyTorch peak 9.0 GiB |
| 12 GiB / 10 GiB / 9.5 GiB cap | as above | same answers |
| 12 GiB cap | `OMNIEVIE_ATTN=sdpa` | same answers, 0.44 s a page |
| 9 GiB cap | as above, and with `OMNIEVIE_MAX_IMAGE_TOKENS=1024` | out of memory |

So a 12 GB card should work and a 10 GB card is tight; we did not get a real
12 GB card (none available when we tried).

## Prerequisites
- An SDK token (`ik_sdk_`) and an API key (`ik_live_`) for the project, see
  [Tokens](../README.md#tokens).
- A dashboard session token and your tenant id, to publish the backend (or
  upload `dist/*.tar.gz` in the dashboard).
- An NVIDIA worker as above, assigned to the project; its id goes in `IK_WORKER_ID`.

## How to run
```bash
cp .env.example .env              # fill in real values
pip install requests numpy pillow # plus the local SDK build
python publish.py                 # once: packages backend.py and uploads it to your tenant
python main.py                    # indexes sample/ (3 public-domain pages) and asks two questions
python main.py pages/ clips/ -q "the crash test dummies" -q "risk tolerance"
```
Turn a PDF into page images first: `pdftoppm -r 120 -jpeg report.pdf pages/report`.
Pass **absolute or correct relative paths**: a folder that does not exist is
indexed as zero records.

`main.py` indexes the files a few per request, saves the int8 vectors to
`outputs/index.npz`, prints each question's hits with the box or the span, and
draws the box on the page in `outputs/`. To repeat the search on your own CPU
from `outputs/index.npz`, install a CPU torch, `transformers==5.17.0` and the
package without its GPU dependencies:
`pip install --no-deps "omnievie @ https://github.com/Tencent/OmniEVIE/archive/af998169e5c5edd50ab1f2b6aa21d2c47e21654a.tar.gz"`
(the package imports transformers even for the index alone). Set
`IK_KEEP_ALIVE=1` to keep the workload afterwards.

## The request
`POST /endpoint/<project>/omnievie/v1/embeddings` with a JSON object that has an `action`:
```bash
# index a page (or "video": "<base64 mp4>", or "text": "...", or "url": "https://...")
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/omnievie/v1/embeddings" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d "{\"action\": \"index\", \"items\": [{\"id\": \"report-p12\", \"image\": \"$(base64 -w0 p12.jpg)\"}]}"
# ask
curl -s "$INFERENCEKEY_BASE_URL/endpoint/$INFERENCEKEY_PROJECT/omnievie/v1/embeddings" \
  -H "Authorization: Bearer $INFERENCEKEY_API_KEY" -H "Content-Type: application/json" \
  -d '{"action": "search", "query": "risk tolerance", "target": "image", "top_k": 3, "localize": true}'
```
Actions: `index` (`items`, `return_vectors`), `search` (`query`, optional
`query_image`, `target` `image`/`video`/`text`/null, `top_k`, `localize`,
`localize_top`), `localize` (one `image` or `video` you pass), `query_vectors`
(to search your own copy of the index), `stats` and `reset`.
A search answers with `hits` (`id`, `score`, `modality`, `rank`, and `box` as
normalized x0, y0, x1, y1 or `span_sec` and `peak_sec`), `records`,
`encode_query_seconds`, `search_ms` and `localize_seconds`.

## Notes
- **The index lives in the backend process.** Restarting the workload, and
  publishing a new version of the backend (which redeploys every workload that
  uses it), empties it. Keep the vectors `index` returns (`main.py` saves them)
  and re-index or search locally.
- **Request size.** `/v1/embeddings` accepts bodies up to 2 MiB: keep a page
  under about 1.4 MB and a clip under about 1.5 MB of file (we sent 480 px clips
  at 1 frame/s), or pass a `url`.
- **Boxes.** The authors' `max_area_ratio` of 0.05 drops most boxes on
  text-heavy pages; `OMNIEVIE_BOX_MAX_AREA` sets it (default 0.15).
- **Video.** `OMNIEVIE_VIDEO_FPS` (default 1.0) and `OMNIEVIE_VIDEO_WINDOWS`
  (default 8) set how finely a clip is scanned when localizing.
- flash-attn needs no compiling (prebuilt wheel); `OMNIEVIE_ATTN=sdpa` works
  without it, same answers in our test.
- One request at a time per worker (the backend serializes GPU calls).
- In our run the SDK's `wait_until_ready()` twice did not return on a workload
  that was already ready; the calls themselves worked. If it hangs, call the
  endpoint directly.
- Not covered: a real million-record corpus (our 1M index was synthetic),
  ViDoRe or MMEB scores, audio, many users at once.

## Files
- `backend.py`: the custom backend (setup downloads the weights; runs the authors' package)
- `publish.py`: packages and uploads the backend
- `main.py`: deploys, indexes, asks, saves the vectors and searches locally
- `sample/`: three public-domain pages (FAA Pilot's Handbook, NIST AI RMF 1.0)
- `requirements.txt`: the backend's venv
- `.env.example`: placeholders only
