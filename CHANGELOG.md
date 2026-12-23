# Changelog

Notable changes to the InferenceKey SDK. Python releases are date-versioned
on PyPI; entries are listed newest first.

## Unreleased

### Data plane

- **Protection against frozen connections in `generate_text`, `embed` and
  `generate_text_stream`.** By default the SDK never makes the server do, and
  bill, the same work twice in `generate_text` and `embed`: when a connection
  is not established within 1.5 s (`STALLED_CONNECT_TIMEOUT` in Rust), the
  request goes out on a new one, before a byte of it was written. This also
  covers the Node binding and the C API. It is not counted in `attempts`; it
  only logs a `tracing` warning. A freeze after the connection is up is not
  covered by default.
- **Opt-in `hedge_after` for `generate_text` and `embed`** (Python and Rust, off
  by default). With no answer in that many seconds, the same request is sent
  once more on a new connection and the first success wins. **Any generation
  slower than `hedge_after` is sent twice, and the server may process and bill
  both**: use it only for short calls, such as translating a live phone call
  (`ep.generate_text(..., hedge_after=1.5)`).
- **`generate_text_stream` is hedged until its first chunk** (Python and Rust):
  `hedge_after=1.5` by default (`GenerateTextParams.hedge_first_chunk_after` in
  Rust). Nothing is resent after the first chunk. A first chunk that is just
  slow (long prompt, busy server) is requested twice too and may be billed
  twice; raise `hedge_after`, or turn it off with `None` (or `0`).
- **How a hedge ends.** There are never more than two sends, and a failure
  before `hedge_after` is not resent. Once both sends are out a failure does not
  win while the other is in flight; when both fail, the error is the one of the
  first send. `TextResult` and `EmbedResult` gain `attempts` and `hedged`; each
  hedge logs a warning, streams included. `transcribe` keeps its own rule (the
  first answer wins, success or error).
- **`timeout` on the same three calls** (Python and Rust; seconds, 360 by
  default, above the gateway's 5 minute limit; `DEFAULT_INFERENCE_TIMEOUT` in
  Rust) bounds the whole wait, both sends included; for a stream, only the wait
  for the first chunk. When it runs out the call fails with `CoreError::Network` (`ApiError`
  in Python): "text generation got no answer within 360 s". `None` waits with
  no limit.
- **Streams wait for their first chunk at the call.** With a hedge or a timeout
  set (the default), `generate_text_stream` returns once the first chunk is in,
  so an error in its place raises at the call instead of on iteration.
- **Rust API changes.** `GenerateTextParams` and `EmbedParams` gain
  `hedge_after` and `timeout` (and the first one `hedge_first_chunk_after`),
  `HttpRequest` gains `fresh_connection` and `retry_stalled_connect`, and
  `generate_text_stream` returns a `TextStream` (a `Stream` with `attempts` and
  `hedged`) instead of a `BoxStream`. Struct literals of the params need the
  new fields or `..Default::default()`. A client passed to
  `ReqwestHttp::with_client` is used as is, with no retry of a stalled
  connection: set its `connect_timeout` instead.
- **Known gap:** in the Node binding and the C API these calls have no
  hedge and no timeout. Params decoded from JSON leave those fields unset.
  Their JSON results do carry the new `attempts` (always 1) and `hedged`
  (always false).
- **New `Endpoint.transcribe(file, *, language=None, response_format=None,
  hedge_after=1.5, filename=None, timeout=60.0)`** (Python, and `transcribe()` in the Rust
  core) for speech-to-text workloads (`/audio/transcriptions`). `file` is a
  path or raw bytes; the file name and content type come from the path suffix
  (wav, mp3, ogg, flac, m4a, webm, else `application/octet-stream`). Raw bytes
  are named after the format their first bytes show (`audio.wav`,
  `audio.mp3`, ..., else `audio`), and `filename=` overrides the name and,
  through its suffix, the content type. `response_format`
  takes `json` or `verbose_json`. Returns a `TranscriptionResult` with `text`,
  `language`, `model`, `attempts` and `hedged`.
- **Hedged upload.** When no response arrives within `hedge_after` seconds,
  the same upload is sent once more on a new connection (a separate HTTP/1.1
  client with no idle pool) and the first answer wins, success or error; the
  other send is dropped. A fast failure is not resent and there are never more
  than two sends. Each hedge logs a warning (`tracing` in Rust, the
  `inferencekey` logger in Python). The hedge can cost a duplicate call;
  `hedge_after=None` (or `0`) turns it off. In Rust, a client passed to
  `ReqwestHttp::with_client` configures the pooled client only: the
  fresh-connection client is built with defaults, so the caller's timeouts or
  proxy do not reach the hedged resend.
- **Overall timeout.** `timeout` (seconds, 60 by default; `TranscribeParams.timeout`,
  `DEFAULT_TRANSCRIBE_TIMEOUT` in Rust) bounds the whole hedged wait, both
  sends included. When nothing has answered by then both sends are dropped
  and the call fails with `CoreError::Network` (`ApiError` in Python):
  "transcription got no answer within 60 s". `None` waits with no limit;
  zero, negative or non-finite values are a `ValidationError` in Python.
- **Long audio:** a hedge uploads the whole file a second time, so raise
  `hedge_after` (and `timeout`) above the normal upload time, or turn the
  hedge off with `hedge_after=None`.
- **`HttpPort::request_raw`** sends a raw byte body with an explicit content
  type; it defaults to `NotImplemented`, so existing ports keep compiling.
- **Known gap:** transcription is Python and Rust only for now; the Node
  binding and the C API do not expose it yet.

### Backends

- **New native backend `strata`** (`Backend.STRATA` in Python,
  `Backend.Strata` in TypeScript, `Backend::Strata` in the Rust core). It
  serves a big Mixture-of-Experts model (Qwen3.8-Flash-Next Coder 125B) on one
  NVIDIA GPU, `text2text` only. The config is a `strata --family ... --model
  ...` command plus an optional `strata_version` tag pin. The wire string was
  already `"strata"` when older SDKs sent it as a custom slug, so nothing
  changes on the wire; reading a workload back now yields the native variant
  instead of `Custom("strata")`. Needs a Manager and worker that know the
  backend. New example: `examples/strata-qwen-coder-private-nvidia`.
- **Docs list every native backend.** The README and the reference pages now
  include `vllm-exl3`, `stablediffusioncpp` and `strata` where they listed only
  the older backends.

### Workloads (`ensure()` and `delete()`)

- **`ensure()` converges for `scheduled` and `autoscaling` configs.** The
  Manager stores a normalized `execution_policy_config` (defaults filled in,
  GPU names expanded), so a second `ensure()` with the same config used to see
  drift and send a PATCH on every run. `WorkloadResponse` now reads the new
  optional `execution_policy_config_requested` (the config exactly as last
  sent) and the diff compares the spec with it when present. Older Managers
  that do not return it keep the previous behavior (a PATCH on every run). A
  change of policy kind still sends the config with it.
- **Fixed examples and docs no longer pass `replicas`.** A `fixed` workload
  takes no `execution_policy_config`; the examples and doc snippets that sent
  `{"replicas": N}` now omit it. Existing code that still sends
  `{"replicas": N}` for `fixed` converges too against a Manager that returns
  `execution_policy_config_requested`, since the diff compares with what was
  sent.
- **`delete()` canonicalizes the slug** the same way `ensure()` does, so a
  workload created from a non-canonical slug can be deleted with that slug.
- **Corrected docs shapes.** The `scheduled` snippets used `window` / `cron`
  keys the Manager rejects (`400 scheduled.rules must not be empty`); they now
  use `timezone` + `rules` in `keep_queued` mode with a `workers` block. The
  private-worker `autoscaling` shape now carries the required
  `max_hourly_cost_usd`.

### Custom backend runtime (`inferencekey.backend.serve`)

- **Forecast `id` is optional.** `ForecastRequest.from_wire` no longer answers
  `400` when `id` is missing, empty or not a string: it uses `series_id` when
  that is a non-empty string, else a generated UUID4. Send `series_id` behind a
  gateway such as LiteLLM, whose pass-through strips a top-level `id`.
- **Native HTTP/SSE transport (opt-in).** The Python wheel now contains a Rust
  HTTP server for custom backends (new crate `server/`,
  `inferencekey-backend-server`). It accepts connections, parses HTTP, answers
  `/healthz`, `/meta` and `/v1/models`, frames SSE and writes every byte
  without the GIL; Python only runs the backend's methods. Select it with
  `IK_BACKEND_HTTP=auto` (native when available, else stdlib) or
  `IK_BACKEND_HTTP=native` (exit code 2 if unavailable). **The default stays
  `stdlib` in this release**: in CPU load tests the native transport keeps
  `/healthz` under 50 ms at p99 and delivers the full 800-stream load, but the
  added time to first token at a simultaneous burst and the GIL share at 800
  streams are still above target. One `http transport: ...` line on stderr names
  the transport in use. Optional settings: `IK_BACKEND_MAX_INFLIGHT`,
  `IK_BACKEND_IO_THREADS`, `IK_BACKEND_BACKLOG`, `IK_BACKEND_STREAM_MAX_BYTES`,
  `IK_SSE_CONNECTION_CLOSE` and `IK_BACKEND_FLUSH_TICK_US`.
- **Wire differences on `native`** (status codes, error bodies and SSE `data:`
  lines are identical): streaming responses to HTTP/1.1 clients use chunked
  transfer encoding (HTTP/1.0 clients and `IK_SSE_CONNECTION_CLOSE=1` keep the
  close-delimited stream); JSON routes answer `HTTP/1.1` with keep-alive; a
  non-numeric `Content-Length` gets the HTTP library's bodyless `400`; a
  request still running at SIGTERM gets up to 2 s before the process exits.
- **Return type of `serve()` and `serve_backend()` on `native`.** They return
  an object with `server_address`, `server_port`, `serve_forever()`,
  `shutdown()` and `server_close()`, not a `ThreadingHTTPServer`. Code that
  checks `isinstance(..., ThreadingHTTPServer)` or uses `RequestHandlerClass`
  or `socket` should set `IK_BACKEND_HTTP=stdlib`.
- **Generator close on disconnect (both transports).** When a streaming client
  leaves, the runtime closes the `chat_stream()` generator at its next `yield`
  (`GeneratorExit`), so engine-abort code in a `try`/`finally` runs. A backend
  that catches `BaseException` around a `yield` must re-raise `GeneratorExit`.
- **Pre-serialized chunks (both transports).** `chat_stream()` may yield a
  `str` or `bytes` holding one line of chunk JSON; it is written as is. A chunk
  with a raw line break ends the stream with an error event and `[DONE]`.
- **Keepalives (both transports).** `chat_stream()` may yield `None`; the
  runtime writes an SSE `: keepalive` comment, which also detects a client that
  left during an idle period.
- **stdlib transport:** listen backlog raised from 5 to 1024, so a burst of new
  connections no longer gets resets.
- **Request body over 16 MiB (both transports).** The `400 {"error": "request
  body too large"}` now goes out after the body is read and dropped (up to
  64 MiB, for at most 10 s), with `Connection: close`. Before, the connection
  closed with the body unread and the kernel reset it, so a client sending the
  body whole (the worker) saw a send error instead of the `400`.
