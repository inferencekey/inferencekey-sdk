//! Data-plane pipelines: OpenAI-compatible inference over [`HttpPort`].
//!
//! These run against the *data plane* (`ik_live_` keys) under
//! `/endpoint/:project_slug/:workload_slug/v1/...`. Everything here is split
//! into PURE builders/parsers (no IO, unit-tested below) and thin EFFECT
//! entry points that wire those steps to the transport port via the canonical
//! [`HttpPort`] API: [`HttpPort::request_json`] for unary calls and
//! [`HttpPort::stream_sse`] for streaming, each taking a fully-built
//! [`HttpRequest`].
//!
//! Pure steps:
//! - [`build_endpoint_url`] — join the data-plane path.
//! - [`resolve_messages`] — `prompt` XOR `messages`, validated non-empty.
//! - [`build_chat_body`] / [`build_embed_body`] — request JSON.
//! - [`parse_chat_result`] / [`parse_chunk`] / [`parse_embed_result`] — decode
//!   opaque [`serde_json::Value`] into typed results via `.get()` + `ok_or_else`.
//! - [`build_transcription_body`] / [`parse_transcription_result`]: the
//!   `multipart/form-data` upload and its JSON answer.
//!
//! [`transcribe`] goes through [`HttpPort::request_raw`].
//!
//! A frozen connection must not stall a call. By default, protecting
//! [`generate_text`], [`embed`] and [`generate_text_stream`] from one never
//! makes the server do (and bill) the same work twice; only [`transcribe`] is
//! hedged by default and can:
//! - [`generate_text`], [`embed`] and [`generate_text_stream`] send ONE request
//!   by default. Only a connection that is not established in time is replaced,
//!   before any byte of the request is written
//!   ([`HttpRequest::retry_stalled_connect`]). Their hedge (see [`hedged`]) is
//!   opt-in through `hedge_after`; a stream is hedged until its first chunk,
//!   never after it. Whatever is slower than the delay is requested twice, and
//!   may be billed twice.
//! - [`transcribe`] hedges the upload; the first answer wins. An answer slower
//!   than the delay is requested twice too.
//!
//! `timeout` bounds the whole wait, both sends included. [`rerank`] is a single
//! send with no limit.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::stream::{self, BoxStream, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::domain::redact::redact;
use crate::errors::{CoreError, CoreResult};
use crate::ports::http::{BoxFuture, HttpMethod, HttpPort, HttpRequest, RawRequest};

// ---------------------------------------------------------------------------
// Public parameter / result types
// ---------------------------------------------------------------------------

/// A single chat turn. `role` is one of `system` / `user` / `assistant`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Inputs for [`generate_text`] / [`generate_text_stream`].
///
/// Exactly one of `prompt` or `messages` must be supplied (see
/// [`resolve_messages`]); a bare `prompt` is lifted into a single `user` turn.
///
/// `hedge_after` is off by default: `None` or zero means a single send.
/// `timeout` defaults to [`DEFAULT_INFERENCE_TIMEOUT`]; `None` waits with no
/// limit.
///
/// That default comes from [`Default`] only. Neither field is part of the JSON
/// shape: params decoded from JSON (as the Node binding and the C API do) have
/// both set to `None`, that is, one send and no limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateTextParams {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Opt-in: resend on a new connection when no answer arrives within this
    /// delay. The answer only comes when the whole generation ends, so ANY
    /// generation slower than this is sent twice, and the server may process
    /// and bill both. Use it for short calls only.
    ///
    /// For a stream the answer is its first chunk: one that is just slow (long
    /// prompt, busy server) is requested twice too, and may be billed twice.
    #[serde(skip)]
    pub hedge_after: Option<Duration>,
    /// Give up when no send has answered within this delay, hedge included.
    /// For a stream it bounds only the wait for the first chunk.
    #[serde(skip)]
    pub timeout: Option<Duration>,
}

impl Default for GenerateTextParams {
    fn default() -> Self {
        GenerateTextParams {
            prompt: None,
            messages: None,
            temperature: None,
            max_tokens: None,
            hedge_after: None,
            timeout: Some(DEFAULT_INFERENCE_TIMEOUT),
        }
    }
}

/// A completed (non-streamed) chat result.
///
/// `attempts` is how many times the request was sent (1 or 2) and `hedged`
/// whether the second, hedged send happened. A stalled connection that was
/// replaced before the request was written is not an attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextResult {
    pub text: String,
    pub model: String,
    pub finish_reason: Option<String>,
    pub attempts: u8,
    pub hedged: bool,
    /// The full upstream response, untouched.
    pub raw: Value,
}

/// One streamed chunk (`chat.completion.chunk`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextChunk {
    pub text: String,
    pub finish_reason: Option<String>,
    /// The full chunk JSON, untouched.
    pub raw: Value,
}

/// The chunks of a streaming chat completion, in order, as a [`Stream`].
///
/// `attempts` is how many times the request was sent (1 or 2) and `hedged`
/// whether the second, hedged send happened, both before the first chunk.
pub struct TextStream {
    chunks: BoxStream<'static, CoreResult<TextChunk>>,
    pub attempts: u8,
    pub hedged: bool,
}

impl Stream for TextStream {
    type Item = CoreResult<TextChunk>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.chunks.poll_next_unpin(cx)
    }
}

/// Inputs for [`embed`].
///
/// `hedge_after` and `timeout` work as in [`GenerateTextParams`]: the hedge is
/// off by default, and both are `None` in params decoded from JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedParams {
    pub input: Vec<String>,
    /// Opt-in: resend on a new connection when no answer arrives within this
    /// delay. ANY request slower than this is sent twice, and the server may
    /// process and bill both.
    #[serde(skip)]
    pub hedge_after: Option<Duration>,
    /// Give up when no send has answered within this delay, hedge included.
    #[serde(skip)]
    pub timeout: Option<Duration>,
}

impl Default for EmbedParams {
    fn default() -> Self {
        EmbedParams {
            input: Vec::new(),
            hedge_after: None,
            timeout: Some(DEFAULT_INFERENCE_TIMEOUT),
        }
    }
}

/// An embeddings result, one vector per input in request order.
///
/// `attempts` and `hedged` work as in [`TextResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbedResult {
    pub embeddings: Vec<Vec<f64>>,
    pub model: String,
    pub attempts: u8,
    pub hedged: bool,
    /// The full upstream response, untouched.
    pub raw: Value,
}

/// Inputs for [`rerank`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankParams {
    pub query: String,
    pub documents: Vec<String>,
    /// Return only the `top_n` highest-scoring documents. `None` returns all.
    pub top_n: Option<u32>,
}

/// One scored document in a rerank result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankItem {
    /// Index of the document in the request `documents` array.
    pub index: usize,
    /// Relevance score of the document against the query (higher = better).
    pub relevance_score: f64,
}

/// A rerank result: documents scored against the query, highest first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResult {
    pub results: Vec<RerankItem>,
    pub model: String,
    /// The full upstream response, untouched.
    pub raw: Value,
}

/// How long [`transcribe`] waits for an answer before the upload is sent again.
pub const DEFAULT_HEDGE_AFTER: Duration = Duration::from_millis(1500);

/// How long [`generate_text`] and [`embed`] wait in total for an answer, and
/// [`generate_text_stream`] for its first chunk, both sends included. Above the
/// gateway's own 5 minute limit, so its error arrives first.
pub const DEFAULT_INFERENCE_TIMEOUT: Duration = Duration::from_secs(360);

/// How long [`transcribe`] waits in total for an answer, both sends included.
pub const DEFAULT_TRANSCRIBE_TIMEOUT: Duration = Duration::from_secs(60);

/// The `response_format` values [`transcribe`] accepts: the JSON ones, since
/// the result is decoded from a JSON body.
const TRANSCRIPTION_FORMATS: [&str; 2] = ["json", "verbose_json"];

/// Inputs for [`transcribe`]. Not serde: the audio travels as raw bytes.
///
/// `hedge_after` defaults to [`DEFAULT_HEDGE_AFTER`]; `None` or zero disables
/// the hedge (a single send). `timeout` defaults to
/// [`DEFAULT_TRANSCRIBE_TIMEOUT`]; `None` waits with no limit.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeParams {
    /// The audio file, byte for byte.
    pub file: Vec<u8>,
    /// File name sent with the upload; servers infer the format from it.
    pub filename: String,
    /// MIME type of the file part (`application/octet-stream` when blank).
    pub content_type: String,
    /// Spoken language hint (ISO-639-1, e.g. `es`). `None` lets the model detect it.
    pub language: Option<String>,
    /// `json` or `verbose_json`. `None` uses the server default (JSON).
    pub response_format: Option<String>,
    /// Resend on a new connection when no answer arrives within this delay.
    pub hedge_after: Option<Duration>,
    /// Give up when no send has answered within this delay, hedge included.
    pub timeout: Option<Duration>,
}

impl Default for TranscribeParams {
    fn default() -> Self {
        TranscribeParams {
            file: Vec::new(),
            filename: String::new(),
            content_type: String::new(),
            language: None,
            response_format: None,
            hedge_after: Some(DEFAULT_HEDGE_AFTER),
            timeout: Some(DEFAULT_TRANSCRIBE_TIMEOUT),
        }
    }
}

/// A transcription result.
///
/// `attempts` is how many times the upload was sent (1 or 2) and `hedged`
/// whether the second, hedged send happened; whichever send answered first
/// produced `text`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub model: String,
    pub attempts: u8,
    pub hedged: bool,
    /// The full upstream response, untouched.
    pub raw: Value,
}

// ---------------------------------------------------------------------------
// EFFECT: public entry points
// ---------------------------------------------------------------------------

/// Run a non-streaming chat completion and decode the result.
///
/// By default the request is sent once: only a connection that stalls before it
/// is established is replaced ([`HttpRequest::retry_stalled_connect`]). A freeze
/// after that waits for `params.timeout`, unless `params.hedge_after` opts in
/// to a second send, which the server may process and bill too (see
/// [`hedged_within`]).
pub async fn generate_text(
    http: &dyn HttpPort,
    base_url: &str,
    project_slug: &str,
    workload_slug: &str,
    api_key: &str,
    params: GenerateTextParams,
) -> CoreResult<TextResult> {
    let url = build_endpoint_url(base_url, project_slug, workload_slug, "chat/completions");
    let body = build_chat_body(workload_slug, &params, false)?;
    let req = HttpRequest::with_body(HttpMethod::Post, url, api_key, body)
        .with_retry_stalled_connect(active_hedge(params.hedge_after).is_none());
    let send = |fresh_connection: bool| {
        if fresh_connection {
            warn_resend(
                "text generation",
                workload_slug,
                params.hedge_after,
                api_key,
            );
        }
        http.request_json(req.clone().with_fresh_connection(fresh_connection))
    };
    let (value, attempts) =
        hedged_within("text generation", params.hedge_after, params.timeout, send).await?;
    parse_chat_result(&value, attempts)
}

/// Run a streaming chat completion, yielding one [`TextChunk`] per SSE chunk.
///
/// The terminal `data: [DONE]` sentinel and empty keep-alive lines are dropped
/// by the port; this maps every remaining data frame through [`parse_chunk`].
///
/// By default the request is sent once, exactly as in [`generate_text`]. With
/// `params.hedge_after` it is hedged until its FIRST chunk, not its headers:
/// when none arrives in that delay the request is sent once more on a new
/// connection and the first stream to produce a chunk wins (see
/// [`hedged_within`]). A first chunk that is just slow is requested twice too,
/// and the server may bill both.
///
/// `params.timeout` bounds only the wait for the first chunk. A stream whose
/// first item is an error counts as a failed send, so that error is returned
/// here; one that ends without any chunk counts as an answer. Once the first
/// chunk is in, nothing is resent and there is no limit.
///
/// With neither a hedge nor a timeout, this returns as soon as the stream is
/// open, without waiting for a chunk.
pub async fn generate_text_stream(
    http: &dyn HttpPort,
    base_url: &str,
    project_slug: &str,
    workload_slug: &str,
    api_key: &str,
    params: GenerateTextParams,
) -> CoreResult<TextStream> {
    let url = build_endpoint_url(base_url, project_slug, workload_slug, "chat/completions");
    let body = build_chat_body(workload_slug, &params, true)?;
    let hedge_after = active_hedge(params.hedge_after);
    let req = HttpRequest::with_body(HttpMethod::Post, url, api_key, body)
        .with_retry_stalled_connect(hedge_after.is_none());
    let wait_first_chunk = hedge_after.is_some() || params.timeout.is_some();
    let send = |fresh_connection: bool| {
        if fresh_connection {
            warn_resend(
                "text generation stream",
                workload_slug,
                hedge_after,
                api_key,
            );
        }
        let opening = http.stream_sse(req.clone().with_fresh_connection(fresh_connection));
        let opened: BoxFuture<'_, BoxStream<'static, CoreResult<TextChunk>>> =
            Box::pin(async move {
                let chunks = opening
                    .await?
                    .map(|frame| frame.and_then(|value| parse_chunk(&value)))
                    .boxed();
                match wait_first_chunk {
                    true => with_first_chunk(chunks).await,
                    false => Ok(chunks),
                }
            });
        opened
    };
    let (chunks, attempts) =
        hedged_within("text generation stream", hedge_after, params.timeout, send).await?;
    Ok(TextStream {
        chunks,
        attempts,
        hedged: attempts > 1,
    })
}

/// Wait for the first chunk of an open stream and return the whole stream, that
/// chunk included. An error in first place is returned as the failure it is; a
/// stream that ends without a chunk becomes an empty stream.
async fn with_first_chunk(
    mut chunks: BoxStream<'static, CoreResult<TextChunk>>,
) -> CoreResult<BoxStream<'static, CoreResult<TextChunk>>> {
    match chunks.next().await {
        None => Ok(stream::empty().boxed()),
        Some(first) => {
            let first = first?;
            Ok(stream::iter([Ok(first)]).chain(chunks).boxed())
        }
    }
}

/// Run an embeddings request and decode the result.
///
/// Sent once by default, with `params.hedge_after` as an opt-in hedge and
/// `params.timeout` as the limit, exactly as in [`generate_text`].
pub async fn embed(
    http: &dyn HttpPort,
    base_url: &str,
    project_slug: &str,
    workload_slug: &str,
    api_key: &str,
    params: EmbedParams,
) -> CoreResult<EmbedResult> {
    let url = build_endpoint_url(base_url, project_slug, workload_slug, "embeddings");
    let body = build_embed_body(workload_slug, &params)?;
    let req = HttpRequest::with_body(HttpMethod::Post, url, api_key, body)
        .with_retry_stalled_connect(active_hedge(params.hedge_after).is_none());
    let send = |fresh_connection: bool| {
        if fresh_connection {
            warn_resend("embedding", workload_slug, params.hedge_after, api_key);
        }
        http.request_json(req.clone().with_fresh_connection(fresh_connection))
    };
    let (value, attempts) =
        hedged_within("embedding", params.hedge_after, params.timeout, send).await?;
    parse_embed_result(&value, attempts)
}

/// Run a rerank request and decode the result.
pub async fn rerank(
    http: &dyn HttpPort,
    base_url: &str,
    project_slug: &str,
    workload_slug: &str,
    api_key: &str,
    params: RerankParams,
) -> CoreResult<RerankResult> {
    let url = build_endpoint_url(base_url, project_slug, workload_slug, "rerank");
    let body = build_rerank_body(workload_slug, &params)?;
    let req = HttpRequest::with_body(HttpMethod::Post, url, api_key, body);
    let value = http.request_json(req).await?;
    parse_rerank_result(&value)
}

/// Transcribe an audio file (`/audio/transcriptions`), hedging the upload.
///
/// When no answer arrives within `params.hedge_after`, the same upload is sent
/// once more on a new connection ([`RawRequest::fresh_connection`]) and the
/// first answer wins, success or error; the other send is dropped. A first
/// send that fails before the delay is returned as is, never resent.
///
/// `params.timeout` bounds the whole wait, both sends included: when nothing
/// has answered by then, both are dropped and the call fails with
/// [`CoreError::Network`] (see [`transcription_timeout`]).
pub async fn transcribe(
    http: &dyn HttpPort,
    base_url: &str,
    project_slug: &str,
    workload_slug: &str,
    api_key: &str,
    params: TranscribeParams,
) -> CoreResult<TranscriptionResult> {
    let url = build_endpoint_url(
        base_url,
        project_slug,
        workload_slug,
        "audio/transcriptions",
    );
    let boundary = new_boundary(&params.file);
    let body = build_transcription_body(workload_slug, &params, &boundary)?;
    let content_type = format!("multipart/form-data; boundary={boundary}");
    let send = |fresh_connection: bool| {
        if fresh_connection {
            tracing::warn!(
                workload = %workload_slug,
                hedge_after_ms = params.hedge_after.unwrap_or_default().as_millis() as u64,
                token = %redact(api_key),
                "transcription upload got no response in time; resending on a new connection",
            );
        }
        http.request_raw(RawRequest {
            method: HttpMethod::Post,
            url: url.clone(),
            token: api_key.to_string(),
            content_type: content_type.clone(),
            body: body.clone(),
            fresh_connection,
        })
    };
    let race = hedged(Winner::FirstAnswer, params.hedge_after, send);
    let (outcome, attempts) = match params.timeout {
        Some(limit) => tokio::time::timeout(limit, race)
            .await
            .map_err(|_| transcription_timeout(limit))?,
        None => race.await,
    };
    parse_transcription_result(&outcome?, workload_slug, attempts)
}

/// Run a [`hedged`] race and give up after `timeout`, both sends included, with
/// [`no_answer_within`] (`what` names the call there). `None` waits with no
/// limit. The first success wins ([`Winner::FirstSuccess`]). Returns the answer
/// with the number of sends made (1 or 2).
async fn hedged_within<'a, T, F>(
    what: &str,
    hedge_after: Option<Duration>,
    timeout: Option<Duration>,
    send: F,
) -> CoreResult<(T, u8)>
where
    F: Fn(bool) -> BoxFuture<'a, T>,
{
    let race = hedged(Winner::FirstSuccess, hedge_after, send);
    let (outcome, attempts) = match timeout {
        Some(limit) => tokio::time::timeout(limit, race)
            .await
            .map_err(|_| no_answer_within(what, limit))?,
        None => race.await,
    };
    Ok((outcome?, attempts))
}

/// Which outcome settles a [`hedged`] race once both sends are out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Winner {
    /// The first answer, success or error.
    FirstAnswer,
    /// The first success. A failure waits for the other send, and when both
    /// fail the error is the one of the first send.
    FirstSuccess,
}

/// Race at most two sends of one request: `send(false)` first and, only if it
/// has not answered within `hedge_after`, `send(true)`. `winner` says which
/// outcome settles it; the other future is dropped, which cancels it. Returns
/// that outcome with the number of sends made (1 or 2). `None` or a zero delay
/// disables the hedge.
///
/// A first send that fails before the delay is returned as is, never resent.
async fn hedged<'a, T, F>(
    winner: Winner,
    hedge_after: Option<Duration>,
    send: F,
) -> (CoreResult<T>, u8)
where
    F: Fn(bool) -> BoxFuture<'a, T>,
{
    let mut first = send(false);
    let Some(delay) = active_hedge(hedge_after) else {
        return (first.await, 1);
    };
    tokio::select! {
        biased;
        outcome = &mut first => return (outcome, 1),
        _ = tokio::time::sleep(delay) => {}
    }
    let mut second = send(true);
    let outcome = tokio::select! {
        outcome = &mut first => match (outcome, winner) {
            (Err(first_error), Winner::FirstSuccess) => second.await.map_err(|_| first_error),
            (outcome, _) => outcome,
        },
        outcome = &mut second => match (outcome, winner) {
            (Err(_), Winner::FirstSuccess) => first.await,
            (outcome, _) => outcome,
        },
    };
    (outcome, 2)
}

/// The delay of an enabled hedge: `None` when it is absent or zero.
fn active_hedge(hedge_after: Option<Duration>) -> Option<Duration> {
    hedge_after.filter(|delay| !delay.is_zero())
}

/// Log that a request (named by `what`) is about to be sent a second time.
fn warn_resend(what: &str, workload_slug: &str, hedge_after: Option<Duration>, api_key: &str) {
    tracing::warn!(
        workload = %workload_slug,
        hedge_after_ms = hedge_after.unwrap_or_default().as_millis() as u64,
        token = %redact(api_key),
        "{what} got no response in time; resending on a new connection",
    );
}

/// A random multipart boundary that does not occur in `file`.
///
/// Randomness comes from the std `RandomState` keys (randomly seeded per
/// thread) mixed with the clock, so no RNG dependency is needed.
fn new_boundary(file: &[u8]) -> String {
    loop {
        let candidate = random_boundary();
        if !contains_bytes(file, candidate.as_bytes()) {
            return candidate;
        }
    }
}

/// One boundary candidate: a fixed prefix plus 128 random bits in hex.
fn random_boundary() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or_default();
    let mut high = RandomState::new().build_hasher();
    high.write_u64(nanos);
    let mut low = RandomState::new().build_hasher();
    low.write_u64(nanos.rotate_left(32));
    format!("ik-boundary-{:016x}{:016x}", high.finish(), low.finish())
}

// ---------------------------------------------------------------------------
// PURE: url + request builders
// ---------------------------------------------------------------------------

/// Join the data-plane endpoint URL:
/// `{base}/endpoint/{project}/{workload}/v1/{path}` with no doubled slashes.
fn build_endpoint_url(base_url: &str, project_slug: &str, workload_slug: &str, path: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let path = path.trim_start_matches('/');
    format!("{base}/endpoint/{project_slug}/{workload_slug}/v1/{path}")
}

/// Resolve `prompt` XOR `messages` into the chat message list.
///
/// - both set or neither set → [`CoreError::Validation`];
/// - empty `messages`, or a blank `prompt`, or any blank message content →
///   [`CoreError::Validation`].
fn resolve_messages(params: &GenerateTextParams) -> CoreResult<Vec<ChatMessage>> {
    match (&params.prompt, &params.messages) {
        (Some(_), Some(_)) => Err(invalid("provide either prompt or messages, not both")),
        (None, None) => Err(invalid("provide a prompt or messages")),
        (Some(prompt), None) => resolve_prompt(prompt),
        (None, Some(messages)) => resolve_message_list(messages),
    }
}

/// Lift a single non-blank `prompt` into one `user` turn.
fn resolve_prompt(prompt: &str) -> CoreResult<Vec<ChatMessage>> {
    match prompt.trim().is_empty() {
        true => Err(invalid("prompt must not be empty")),
        false => Ok(vec![ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }]),
    }
}

/// Validate an explicit message list: non-empty, no blank content.
fn resolve_message_list(messages: &[ChatMessage]) -> CoreResult<Vec<ChatMessage>> {
    match messages.is_empty() {
        true => Err(invalid("messages must not be empty")),
        false => validate_message_contents(messages).map(|_| messages.to_vec()),
    }
}

/// Reject any message with blank `content`.
fn validate_message_contents(messages: &[ChatMessage]) -> CoreResult<()> {
    match messages.iter().any(|m| m.content.trim().is_empty()) {
        true => Err(invalid("message content must not be empty")),
        false => Ok(()),
    }
}

/// Build the `/chat/completions` request body.
fn build_chat_body(workload_slug: &str, params: &GenerateTextParams, stream: bool) -> CoreResult<Value> {
    let messages = resolve_messages(params)?;
    let mut body = Map::new();
    body.insert("model".to_string(), json!(resolve_model(workload_slug)));
    body.insert("messages".to_string(), encode_messages(&messages));
    body.insert("stream".to_string(), Value::Bool(stream));
    insert_opt(&mut body, "temperature", params.temperature.map(Value::from));
    insert_opt(&mut body, "max_tokens", params.max_tokens.map(Value::from));
    Ok(Value::Object(body))
}

/// Build the `/embeddings` request body.
fn build_embed_body(workload_slug: &str, params: &EmbedParams) -> CoreResult<Value> {
    match params.input.is_empty() {
        true => Err(invalid("input must not be empty")),
        false => Ok(json!({
            "model": resolve_model(workload_slug),
            "input": params.input,
        })),
    }
}

/// Build the `/rerank` request body.
fn build_rerank_body(workload_slug: &str, params: &RerankParams) -> CoreResult<Value> {
    if params.query.trim().is_empty() {
        return Err(invalid("query must not be empty"));
    }
    if params.documents.is_empty() {
        return Err(invalid("documents must not be empty"));
    }
    let mut body = Map::new();
    body.insert("model".to_string(), json!(resolve_model(workload_slug)));
    body.insert("query".to_string(), json!(params.query));
    body.insert("documents".to_string(), json!(params.documents));
    insert_opt(&mut body, "top_n", params.top_n.map(Value::from));
    Ok(Value::Object(body))
}

/// Build the `/audio/transcriptions` `multipart/form-data` body: the `file`
/// part (name + content type, bytes untouched), `model`, and the optional
/// `language` and `response_format` parts, delimited by `boundary`.
fn build_transcription_body(
    workload_slug: &str,
    params: &TranscribeParams,
    boundary: &str,
) -> CoreResult<Vec<u8>> {
    validate_transcription(params)?;
    let mut body = Vec::with_capacity(params.file.len() + 1024);
    push_file_part(&mut body, boundary, params);
    push_text_part(&mut body, boundary, "model", resolve_model(workload_slug));
    if let Some(language) = &params.language {
        push_text_part(&mut body, boundary, "language", language);
    }
    if let Some(format) = &params.response_format {
        push_text_part(&mut body, boundary, "response_format", format);
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    Ok(body)
}

/// Reject an empty file, a blank language and a non-JSON `response_format`.
fn validate_transcription(params: &TranscribeParams) -> CoreResult<()> {
    if params.file.is_empty() {
        return Err(invalid("file must not be empty"));
    }
    if params
        .language
        .as_deref()
        .is_some_and(|l| l.trim().is_empty())
    {
        return Err(invalid("language must not be empty"));
    }
    match params.response_format.as_deref() {
        Some(format) if !TRANSCRIPTION_FORMATS.contains(&format) => {
            Err(invalid("response_format must be json or verbose_json"))
        }
        _ => Ok(()),
    }
}

/// Append the `file` part. A blank name or content type falls back to
/// `audio` / `application/octet-stream`.
fn push_file_part(body: &mut Vec<u8>, boundary: &str, params: &TranscribeParams) {
    let filename = match params.filename.trim().is_empty() {
        true => "audio".to_string(),
        false => quote_header_value(&params.filename),
    };
    let content_type = match params.content_type.trim().is_empty() {
        true => "application/octet-stream".to_string(),
        false => strip_line_breaks(&params.content_type),
    };
    let head = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
    );
    body.extend_from_slice(head.as_bytes());
    body.extend_from_slice(&params.file);
    body.extend_from_slice(b"\r\n");
}

/// Append one plain text form field.
fn push_text_part(body: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    let part = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
    );
    body.extend_from_slice(part.as_bytes());
}

/// Make a value safe inside a quoted header parameter, the way browsers encode
/// file names: `"` and line breaks are percent-encoded.
fn quote_header_value(value: &str) -> String {
    value
        .replace('"', "%22")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

/// Drop line breaks so a value cannot start a new part header.
fn strip_line_breaks(value: &str) -> String {
    value.chars().filter(|c| *c != '\r' && *c != '\n').collect()
}

/// Whether `needle` occurs anywhere in `haystack`.
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

/// The OpenAI `model` field: the workload slug, or `"default"` when unnamed.
fn resolve_model(workload_slug: &str) -> &str {
    match workload_slug.trim().is_empty() {
        true => "default",
        false => workload_slug,
    }
}

/// Encode chat turns into the wire array.
fn encode_messages(messages: &[ChatMessage]) -> Value {
    let turns: Vec<Value> = messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": m.content }))
        .collect();
    Value::Array(turns)
}

/// Insert a key only when its value is present (keeps bodies minimal).
fn insert_opt(body: &mut Map<String, Value>, key: &str, value: Option<Value>) {
    if let Some(value) = value {
        body.insert(key.to_string(), value);
    }
}

// ---------------------------------------------------------------------------
// PURE: response parsers
// ---------------------------------------------------------------------------

/// Decode a `chat.completion` response into a [`TextResult`].
fn parse_chat_result(value: &Value, attempts: u8) -> CoreResult<TextResult> {
    let choice = first_choice(value)?;
    let text = require_str(choice, &["message", "content"], "choices[0].message.content")?;
    let model = require_str(value, &["model"], "model")?;
    Ok(TextResult {
        text,
        model,
        finish_reason: optional_str(choice, "finish_reason"),
        attempts,
        hedged: attempts > 1,
        raw: value.clone(),
    })
}

/// Decode one `chat.completion.chunk` into a [`TextChunk`].
///
/// A chunk's delta may legitimately omit `content` (role-only or terminal
/// frames), so missing/non-string deltas decode to empty text rather than error.
fn parse_chunk(value: &Value) -> CoreResult<TextChunk> {
    let choice = first_choice(value)?;
    let text = choice
        .get("delta")
        .and_then(|d| d.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Ok(TextChunk {
        text,
        finish_reason: optional_str(choice, "finish_reason"),
        raw: value.clone(),
    })
}

/// Decode an embeddings response into an [`EmbedResult`].
fn parse_embed_result(value: &Value, attempts: u8) -> CoreResult<EmbedResult> {
    let data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| drift("data"))?;
    let embeddings = data.iter().map(parse_embedding).collect::<CoreResult<_>>()?;
    let model = require_str(value, &["model"], "model")?;
    Ok(EmbedResult {
        embeddings,
        model,
        attempts,
        hedged: attempts > 1,
        raw: value.clone(),
    })
}

/// Decode one `data[i].embedding` array of floats.
fn parse_embedding(item: &Value) -> CoreResult<Vec<f64>> {
    item.get("embedding")
        .and_then(Value::as_array)
        .ok_or_else(|| drift("data[].embedding"))?
        .iter()
        .map(|n| n.as_f64().ok_or_else(|| drift("data[].embedding[]")))
        .collect()
}

/// Decode a rerank response into a [`RerankResult`].
///
/// llama.cpp / the OpenAI-style rerank shape returns
/// `{"results": [{"index": i, "relevance_score": s}, ...], "model": "..."}`.
/// The results come back already sorted highest-first.
fn parse_rerank_result(value: &Value) -> CoreResult<RerankResult> {
    let results = value
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| drift("results"))?;
    let results = results.iter().map(parse_rerank_item).collect::<CoreResult<_>>()?;
    // `model` is best-effort: the rerank response shape "might change" (llama.cpp
    // README) and some builds omit it, so fall back to empty rather than erroring
    // on an otherwise-valid ranked result.
    let model = optional_str(value, "model").unwrap_or_default();
    Ok(RerankResult {
        results,
        model,
        raw: value.clone(),
    })
}

/// Decode one `results[i]` into a [`RerankItem`].
///
/// The score key is `relevance_score` in the Jina/Cohere shape llama.cpp
/// follows; accept a bare `score` too, since the llama.cpp README warns the
/// exact shape "might change" and some builds emit `score`.
fn parse_rerank_item(item: &Value) -> CoreResult<RerankItem> {
    let index = item
        .get("index")
        .and_then(Value::as_u64)
        .ok_or_else(|| drift("results[].index"))? as usize;
    let relevance_score = item
        .get("relevance_score")
        .or_else(|| item.get("score"))
        .and_then(Value::as_f64)
        .ok_or_else(|| drift("results[].relevance_score"))?;
    Ok(RerankItem {
        index,
        relevance_score,
    })
}

/// The error of a call (named by `what`) that got no answer within `limit`: a
/// transport failure, since no response arrived.
fn no_answer_within(what: &str, limit: Duration) -> CoreError {
    CoreError::Network(format!(
        "{what} got no answer within {} s",
        limit.as_secs_f64()
    ))
}

/// The error of a transcription that got no answer within `limit`.
fn transcription_timeout(limit: Duration) -> CoreError {
    no_answer_within("transcription", limit)
}

/// Decode a transcription response into a [`TranscriptionResult`].
///
/// `text` is required. `language` only comes with `verbose_json`, and most
/// servers omit `model`, so it falls back to the model field that was sent.
fn parse_transcription_result(
    value: &Value,
    workload_slug: &str,
    attempts: u8,
) -> CoreResult<TranscriptionResult> {
    let text = require_str(value, &["text"], "text")?;
    let model =
        optional_str(value, "model").unwrap_or_else(|| resolve_model(workload_slug).to_string());
    Ok(TranscriptionResult {
        text,
        language: optional_str(value, "language"),
        model,
        attempts,
        hedged: attempts > 1,
        raw: value.clone(),
    })
}

/// Borrow `choices[0]` or report drift naming the missing field.
fn first_choice(value: &Value) -> CoreResult<&Value> {
    value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| drift("choices[0]"))
}

/// Read a required string at a nested key path, reporting `label` on drift.
fn require_str(value: &Value, path: &[&str], label: &str) -> CoreResult<String> {
    path.iter()
        .try_fold(value, |node, key| node.get(*key))
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| drift(label))
}

/// Read an optional string field, `None` when absent, null, or non-string.
fn optional_str(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_string)
}

// ---------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------

fn invalid(message: &str) -> CoreError {
    CoreError::Validation(message.to_string())
}

/// An upstream body that omitted a field we contractually require.
fn drift(field: &str) -> CoreError {
    CoreError::Drift {
        fields: field.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Tests (pure functions, plus the hedged calls over a fake transport)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use super::*;
    use crate::ports::http::JsonStream;

    fn params(prompt: Option<&str>, messages: Option<Vec<ChatMessage>>) -> GenerateTextParams {
        GenerateTextParams {
            prompt: prompt.map(str::to_string),
            messages,
            ..GenerateTextParams::default()
        }
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn resolve_messages_cases() {
        struct Case {
            name: &'static str,
            input: GenerateTextParams,
            expect: Result<Vec<ChatMessage>, ()>,
        }

        let cases = [
            Case {
                name: "prompt lifts to one user turn",
                input: params(Some("Hola"), None),
                expect: Ok(vec![msg("user", "Hola")]),
            },
            Case {
                name: "explicit messages pass through",
                input: params(None, Some(vec![msg("system", "be terse"), msg("user", "hi")])),
                expect: Ok(vec![msg("system", "be terse"), msg("user", "hi")]),
            },
            Case {
                name: "both set is rejected",
                input: params(Some("hi"), Some(vec![msg("user", "hi")])),
                expect: Err(()),
            },
            Case {
                name: "neither set is rejected",
                input: params(None, None),
                expect: Err(()),
            },
            Case {
                name: "blank prompt is rejected",
                input: params(Some("   "), None),
                expect: Err(()),
            },
            Case {
                name: "empty message list is rejected",
                input: params(None, Some(vec![])),
                expect: Err(()),
            },
            Case {
                name: "blank message content is rejected",
                input: params(None, Some(vec![msg("user", "  ")])),
                expect: Err(()),
            },
        ];

        for case in cases {
            match (resolve_messages(&case.input), case.expect) {
                (Ok(got), Ok(want)) => assert_eq!(got, want, "{}", case.name),
                (Err(_), Err(())) => {}
                (got, want) => panic!("{}: got {got:?}, want {want:?}", case.name),
            }
        }
    }

    #[test]
    fn build_chat_body_omits_absent_options_and_sets_stream() {
        let body = build_chat_body("support-bot", &params(Some("hi"), None), true).expect("body");
        assert_eq!(body.get("model").and_then(Value::as_str), Some("support-bot"));
        assert_eq!(body.get("stream"), Some(&Value::Bool(true)));
        assert!(body.get("temperature").is_none());
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn build_chat_body_includes_set_options() {
        let p = GenerateTextParams {
            prompt: Some("hi".to_string()),
            messages: None,
            temperature: Some(0.2),
            max_tokens: Some(300),
            ..GenerateTextParams::default()
        };
        let body = build_chat_body("bot", &p, false).expect("body");
        assert_eq!(body.get("temperature").and_then(Value::as_f64), Some(0.2));
        assert_eq!(body.get("max_tokens").and_then(Value::as_u64), Some(300));
        assert_eq!(body.get("stream"), Some(&Value::Bool(false)));
    }

    #[test]
    fn build_embed_body_rejects_empty_and_uses_default_model() {
        assert!(build_embed_body("bot", &EmbedParams::default()).is_err());
        let params = EmbedParams {
            input: vec!["a".to_string()],
            ..EmbedParams::default()
        };
        let body = build_embed_body("", &params).expect("body");
        assert_eq!(body.get("model").and_then(Value::as_str), Some("default"));
    }

    #[test]
    fn build_endpoint_url_normalizes_slashes() {
        let url = build_endpoint_url("https://api.inferencekey.com/", "acme", "bot", "/chat/completions");
        assert_eq!(
            url,
            "https://api.inferencekey.com/endpoint/acme/bot/v1/chat/completions"
        );
    }

    #[test]
    fn parse_chat_result_cases() {
        struct Case {
            name: &'static str,
            body: Value,
            expect: Result<(&'static str, &'static str, Option<&'static str>), ()>,
        }

        let cases = [
            Case {
                name: "happy path",
                body: json!({
                    "model": "llama-3.1-8b",
                    "choices": [{
                        "message": { "role": "assistant", "content": "Hola!" },
                        "finish_reason": "stop"
                    }]
                }),
                expect: Ok(("Hola!", "llama-3.1-8b", Some("stop"))),
            },
            Case {
                name: "missing finish_reason decodes to None",
                body: json!({
                    "model": "m",
                    "choices": [{ "message": { "content": "ok" } }]
                }),
                expect: Ok(("ok", "m", None)),
            },
            Case {
                name: "no choices is drift",
                body: json!({ "model": "m", "choices": [] }),
                expect: Err(()),
            },
            Case {
                name: "missing content is drift",
                body: json!({ "model": "m", "choices": [{ "message": {} }] }),
                expect: Err(()),
            },
            Case {
                name: "missing model is drift",
                body: json!({ "choices": [{ "message": { "content": "x" } }] }),
                expect: Err(()),
            },
        ];

        for case in cases {
            match (parse_chat_result(&case.body, 1), case.expect) {
                (Ok(got), Ok((text, model, finish))) => {
                    assert_eq!(got.text, text, "{}", case.name);
                    assert_eq!(got.model, model, "{}", case.name);
                    assert_eq!(got.finish_reason.as_deref(), finish, "{}", case.name);
                    assert_eq!(got.raw, case.body, "{} raw passthrough", case.name);
                }
                (Err(_), Err(())) => {}
                (got, want) => panic!("{}: got {got:?}, want {want:?}", case.name),
            }
        }
    }

    #[test]
    fn parse_chunk_tolerates_empty_delta() {
        let role_only = json!({ "choices": [{ "delta": { "role": "assistant" } }] });
        let chunk = parse_chunk(&role_only).expect("chunk");
        assert_eq!(chunk.text, "");
        assert_eq!(chunk.finish_reason, None);

        let with_text = json!({
            "choices": [{ "delta": { "content": "Hi" }, "finish_reason": "stop" }]
        });
        let chunk = parse_chunk(&with_text).expect("chunk");
        assert_eq!(chunk.text, "Hi");
        assert_eq!(chunk.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn parse_embed_result_decodes_vectors() {
        let body = json!({
            "model": "embed-m",
            "data": [
                { "embedding": [0.1, 0.2] },
                { "embedding": [0.3, 0.4] }
            ]
        });
        let result = parse_embed_result(&body, 1).expect("embed");
        assert_eq!(result.model, "embed-m");
        assert_eq!(result.embeddings, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
    }

    // -- transcription ------------------------------------------------------

    fn upload(file: &[u8]) -> TranscribeParams {
        TranscribeParams {
            file: file.to_vec(),
            filename: "clip.wav".to_string(),
            content_type: "audio/wav".to_string(),
            ..TranscribeParams::default()
        }
    }

    #[test]
    fn transcribe_params_default_hedges_after_one_and_a_half_seconds() {
        assert_eq!(
            TranscribeParams::default().hedge_after,
            Some(Duration::from_millis(1500))
        );
    }

    #[test]
    fn transcribe_params_default_times_out_after_sixty_seconds() {
        assert_eq!(
            TranscribeParams::default().timeout,
            Some(Duration::from_secs(60))
        );
    }

    #[test]
    fn transcription_timeout_names_the_limit() {
        let cases = [
            (Duration::from_secs(60), "within 60 s"),
            (Duration::from_secs(1), "within 1 s"),
            (Duration::from_millis(300), "within 0.3 s"),
        ];
        for (limit, want) in cases {
            let err = transcription_timeout(limit);
            assert!(matches!(err, CoreError::Network(_)), "{limit:?}");
            assert_eq!(
                err.to_string(),
                format!("network error: transcription got no answer {want}")
            );
        }
    }

    #[test]
    fn build_transcription_body_lays_out_parts_with_bytes_intact() {
        // Non-UTF-8 bytes and a CRLF inside the audio must survive untouched.
        let file = [0u8, 255, 13, 10, 45, 45, 7];
        let params = TranscribeParams {
            language: Some("es".to_string()),
            response_format: Some("json".to_string()),
            ..upload(&file)
        };
        let body = build_transcription_body("whisper", &params, "XB").expect("body");

        let mut want = Vec::new();
        want.extend_from_slice(
            b"--XB\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        want.extend_from_slice(&file);
        want.extend_from_slice(b"\r\n");
        want.extend_from_slice(
            b"--XB\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n",
        );
        want.extend_from_slice(
            b"--XB\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nes\r\n",
        );
        want.extend_from_slice(
            b"--XB\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n",
        );
        want.extend_from_slice(b"--XB--\r\n");
        assert_eq!(body, want);
    }

    #[test]
    fn build_transcription_body_omits_absent_options_and_defaults_names() {
        let params = TranscribeParams {
            filename: String::new(),
            content_type: String::new(),
            ..upload(b"abc")
        };
        let body = String::from_utf8(build_transcription_body("", &params, "XB").expect("body"))
            .expect("utf8");
        assert!(body.contains("filename=\"audio\"\r\nContent-Type: application/octet-stream\r\n"));
        assert!(body.contains("name=\"model\"\r\n\r\ndefault\r\n"));
        assert!(!body.contains("name=\"language\""));
        assert!(!body.contains("name=\"response_format\""));
        assert!(body.ends_with("--XB--\r\n"));
    }

    #[test]
    fn build_transcription_body_escapes_header_values() {
        let params = TranscribeParams {
            filename: "a\"b\r\nc.wav".to_string(),
            content_type: "audio/wav\r\nX-Evil: 1".to_string(),
            ..upload(b"abc")
        };
        let body = String::from_utf8(build_transcription_body("m", &params, "XB").expect("body"))
            .expect("utf8");
        assert!(body.contains("filename=\"a%22b%0D%0Ac.wav\""));
        assert!(body.contains("Content-Type: audio/wavX-Evil: 1\r\n\r\n"));
    }

    #[test]
    fn build_transcription_body_validation_cases() {
        let cases = [
            (
                "empty file",
                TranscribeParams {
                    file: Vec::new(),
                    ..upload(b"x")
                },
            ),
            (
                "blank language",
                TranscribeParams {
                    language: Some(" ".to_string()),
                    ..upload(b"x")
                },
            ),
            (
                "text format",
                TranscribeParams {
                    response_format: Some("text".to_string()),
                    ..upload(b"x")
                },
            ),
        ];
        for (name, params) in cases {
            assert!(
                matches!(
                    build_transcription_body("m", &params, "XB"),
                    Err(CoreError::Validation(_))
                ),
                "{name}"
            );
        }
        let verbose = TranscribeParams {
            response_format: Some("verbose_json".to_string()),
            ..upload(b"x")
        };
        assert!(build_transcription_body("m", &verbose, "XB").is_ok());
    }

    #[test]
    fn new_boundary_never_occurs_in_the_file() {
        let first = new_boundary(b"audio");
        let second = new_boundary(b"audio");
        assert!(first.starts_with("ik-boundary-"));
        assert_eq!(first.len(), "ik-boundary-".len() + 32);
        assert_ne!(first, second);
        assert!(contains_bytes(b"xx--ik-boundary-yy", b"ik-boundary-"));
        assert!(!contains_bytes(b"abc", b""));
    }

    #[test]
    fn transcription_url_joins_the_audio_path() {
        let url = build_endpoint_url(
            "https://api.inferencekey.com/",
            "acme",
            "whisper",
            "audio/transcriptions",
        );
        assert_eq!(
            url,
            "https://api.inferencekey.com/endpoint/acme/whisper/v1/audio/transcriptions"
        );
    }

    #[test]
    fn parse_transcription_result_cases() {
        let plain = json!({ "text": "hola" });
        let got = parse_transcription_result(&plain, "whisper", 1).expect("result");
        assert_eq!(got.text, "hola");
        assert_eq!(got.model, "whisper");
        assert_eq!(got.language, None);
        assert_eq!((got.attempts, got.hedged), (1, false));
        assert_eq!(got.raw, plain);

        let verbose = json!({ "text": "hi", "language": "english", "model": "whisper-large-v3" });
        let got = parse_transcription_result(&verbose, "whisper", 2).expect("result");
        assert_eq!(got.language.as_deref(), Some("english"));
        assert_eq!(got.model, "whisper-large-v3");
        assert_eq!((got.attempts, got.hedged), (2, true));

        assert!(matches!(
            parse_transcription_result(&json!({ "language": "es" }), "whisper", 1),
            Err(CoreError::Drift { .. })
        ));
    }

    /// One scripted answer of [`FakeHttp`] to a call.
    enum Reply {
        Answer(Value),
        AnswerAfter(Duration, Value),
        Fail(CoreError),
        FailAfter(Duration, CoreError),
        /// Opens a stream at once; each item comes that long after the last
        /// one, and then the stream ends.
        Stream(Vec<(Duration, CoreResult<Value>)>),
        /// Never answers: a frozen connection.
        Never,
    }

    impl Reply {
        /// The unary outcome this reply scripts.
        async fn answer(self) -> CoreResult<Value> {
            match self {
                Reply::Answer(value) => Ok(value),
                Reply::AnswerAfter(delay, value) => {
                    tokio::time::sleep(delay).await;
                    Ok(value)
                }
                Reply::Fail(err) => Err(err),
                Reply::FailAfter(delay, err) => {
                    tokio::time::sleep(delay).await;
                    Err(err)
                }
                Reply::Stream(_) => panic!("a stream reply to a unary call"),
                Reply::Never => std::future::pending().await,
            }
        }
    }

    /// Fake transport: hands out one scripted [`Reply`] per call, in order,
    /// and records every request it got (uploads apart from JSON requests).
    struct FakeHttp {
        replies: Mutex<VecDeque<Reply>>,
        sent: Mutex<Vec<RawRequest>>,
        sent_json: Mutex<Vec<HttpRequest>>,
    }

    impl FakeHttp {
        fn new(replies: Vec<Reply>) -> Self {
            Self {
                replies: Mutex::new(replies.into_iter().collect()),
                sent: Mutex::new(Vec::new()),
                sent_json: Mutex::new(Vec::new()),
            }
        }
        fn sent(&self) -> Vec<RawRequest> {
            self.sent.lock().unwrap().clone()
        }
        fn sent_json(&self) -> Vec<HttpRequest> {
            self.sent_json.lock().unwrap().clone()
        }
        fn next_reply(&self) -> Reply {
            let reply = self.replies.lock().unwrap().pop_front();
            reply.unwrap_or(Reply::Never)
        }
    }

    impl HttpPort for FakeHttp {
        fn request_json<'a>(&'a self, req: HttpRequest) -> BoxFuture<'a, Value> {
            self.sent_json.lock().unwrap().push(req);
            Box::pin(self.next_reply().answer())
        }
        fn stream_sse<'a>(&'a self, req: HttpRequest) -> BoxFuture<'a, JsonStream> {
            self.sent_json.lock().unwrap().push(req);
            let reply = self.next_reply();
            Box::pin(async move {
                let items = match reply {
                    Reply::Stream(items) => items,
                    other => return Err(other.answer().await.expect_err("a failed open")),
                };
                let frames = stream::iter(items).then(|(delay, item)| async move {
                    tokio::time::sleep(delay).await;
                    item
                });
                Ok(Box::new(frames.boxed()) as JsonStream)
            })
        }
        fn request_raw<'a>(&'a self, req: RawRequest) -> BoxFuture<'a, Value> {
            self.sent.lock().unwrap().push(req);
            Box::pin(self.next_reply().answer())
        }
    }

    /// The transport as the transcription tests name it.
    type UploadHttp = FakeHttp;

    const HEDGE: Duration = Duration::from_millis(300);

    async fn run_transcribe(
        http: &UploadHttp,
        hedge_after: Option<Duration>,
    ) -> CoreResult<TranscriptionResult> {
        let params = TranscribeParams {
            hedge_after,
            ..upload(b"RIFF....WAVE")
        };
        run_transcribe_with(http, params).await
    }

    async fn run_transcribe_with(
        http: &UploadHttp,
        params: TranscribeParams,
    ) -> CoreResult<TranscriptionResult> {
        transcribe(
            http,
            "http://localhost:1",
            "acme",
            "whisper",
            "ik_live_test",
            params,
        )
        .await
    }

    #[tokio::test]
    async fn transcribe_fast_answer_sends_once() {
        let http = UploadHttp::new(vec![Reply::Answer(json!({ "text": "hola" }))]);
        let got = run_transcribe(&http, Some(HEDGE)).await.expect("result");
        assert_eq!(got.text, "hola");
        assert_eq!((got.attempts, got.hedged), (1, false));

        let sent = http.sent();
        assert_eq!(sent.len(), 1);
        assert!(!sent[0].fresh_connection);
        assert_eq!(
            sent[0].url,
            "http://localhost:1/endpoint/acme/whisper/v1/audio/transcriptions"
        );
        assert_eq!(sent[0].token, "ik_live_test");
        assert!(sent[0]
            .content_type
            .starts_with("multipart/form-data; boundary=ik-boundary-"));
    }

    #[tokio::test]
    async fn transcribe_frozen_first_send_is_hedged_on_a_fresh_connection() {
        let http = UploadHttp::new(vec![Reply::Never, Reply::Answer(json!({ "text": "hola" }))]);
        let started = std::time::Instant::now();
        let got = run_transcribe(&http, Some(HEDGE)).await.expect("result");
        let elapsed = started.elapsed();

        assert!(elapsed >= HEDGE, "hedged before the delay: {elapsed:?}");
        assert!(
            elapsed < HEDGE + Duration::from_millis(500),
            "too slow: {elapsed:?}"
        );
        assert_eq!(got.text, "hola");
        assert_eq!((got.attempts, got.hedged), (2, true));

        let sent = http.sent();
        assert_eq!(sent.len(), 2);
        assert!(!sent[0].fresh_connection);
        assert!(sent[1].fresh_connection);
        assert_eq!(sent[1].body, sent[0].body);
        assert_eq!(sent[1].content_type, sent[0].content_type);
    }

    #[tokio::test]
    async fn transcribe_slow_first_send_still_wins_after_the_hedge() {
        let late = Reply::AnswerAfter(
            HEDGE + Duration::from_millis(50),
            json!({ "text": "first" }),
        );
        let http = UploadHttp::new(vec![late, Reply::Never]);
        let got = run_transcribe(&http, Some(HEDGE)).await.expect("result");
        assert_eq!(got.text, "first");
        assert_eq!((got.attempts, got.hedged), (2, true));
    }

    #[tokio::test]
    async fn transcribe_without_hedge_never_resends() {
        for hedge_after in [None, Some(Duration::ZERO)] {
            let slow = Reply::AnswerAfter(Duration::from_millis(400), json!({ "text": "hola" }));
            let http = UploadHttp::new(vec![slow, Reply::Answer(json!({ "text": "second" }))]);
            let got = run_transcribe(&http, hedge_after).await.expect("result");
            assert_eq!(got.text, "hola", "{hedge_after:?}");
            assert_eq!((got.attempts, got.hedged), (1, false), "{hedge_after:?}");
            assert_eq!(http.sent().len(), 1, "{hedge_after:?}");
        }
    }

    #[tokio::test]
    async fn transcribe_times_out_when_neither_send_answers() {
        let limit = Duration::from_millis(600);
        let http = UploadHttp::new(vec![Reply::Never, Reply::Never]);
        let params = TranscribeParams {
            hedge_after: Some(HEDGE),
            timeout: Some(limit),
            ..upload(b"RIFF....WAVE")
        };
        let started = std::time::Instant::now();
        let err = run_transcribe_with(&http, params)
            .await
            .expect_err("timeout");
        let elapsed = started.elapsed();

        assert!(elapsed >= limit, "gave up early: {elapsed:?}");
        assert!(
            elapsed < limit + Duration::from_millis(500),
            "too slow: {elapsed:?}"
        );
        assert!(matches!(err, CoreError::Network(_)));
        assert!(err
            .to_string()
            .contains("transcription got no answer within 0.6 s"));
        // The timeout bounds both sends: the hedge went out before it hit.
        assert_eq!(http.sent().len(), 2);
    }

    #[tokio::test]
    async fn transcribe_timeout_does_not_cut_an_answer_in_time() {
        let late = Reply::AnswerAfter(Duration::from_millis(200), json!({ "text": "hola" }));
        let http = UploadHttp::new(vec![late]);
        let params = TranscribeParams {
            hedge_after: None,
            timeout: Some(Duration::from_millis(600)),
            ..upload(b"RIFF....WAVE")
        };
        let got = run_transcribe_with(&http, params).await.expect("result");
        assert_eq!(got.text, "hola");
    }

    #[tokio::test]
    async fn transcribe_fast_failure_is_not_resent() {
        let http = UploadHttp::new(vec![
            Reply::Fail(CoreError::Api {
                status: 503,
                message: "down".into(),
            }),
            Reply::Answer(json!({ "text": "second" })),
        ]);
        let err = run_transcribe(&http, Some(HEDGE)).await.expect_err("error");
        assert!(matches!(err, CoreError::Api { status: 503, .. }));
        tokio::time::sleep(HEDGE + Duration::from_millis(50)).await;
        assert_eq!(http.sent().len(), 1);
    }

    #[tokio::test]
    async fn transcribe_error_of_the_hedge_wins_over_a_slower_answer() {
        let late = Reply::AnswerAfter(
            HEDGE + Duration::from_millis(100),
            json!({ "text": "first" }),
        );
        let http = UploadHttp::new(vec![late, Reply::Fail(api_error(429))]);
        let err = run_transcribe(&http, Some(HEDGE)).await.expect_err("error");
        assert_status(&err, 429, "transcribe");
        assert_eq!(http.sent().len(), 2);
    }

    // -- hedged text generation and embeddings ------------------------------

    fn api_error(status: u16) -> CoreError {
        CoreError::Api {
            status,
            message: "scripted".into(),
        }
    }

    fn assert_status(err: &CoreError, want: u16, context: &str) {
        assert!(
            matches!(err, CoreError::Api { status, .. } if *status == want),
            "{context}: {err:?}"
        );
    }

    /// The two unary JSON calls, which must hedge the same way.
    #[derive(Debug, Clone, Copy)]
    enum Unary {
        Text,
        Embed,
    }

    const UNARY: [Unary; 2] = [Unary::Text, Unary::Embed];

    impl Unary {
        /// A valid answer that carries `model`, to tell the sends apart.
        fn answer(self, model: &str) -> Value {
            match self {
                Unary::Text => json!({
                    "model": model,
                    "choices": [{ "message": { "content": "hola" } }]
                }),
                Unary::Embed => json!({ "model": model, "data": [{ "embedding": [0.5] }] }),
            }
        }

        /// Run the call; returns the model that answered, `attempts`, `hedged`.
        async fn run(
            self,
            http: &FakeHttp,
            hedge_after: Option<Duration>,
            timeout: Option<Duration>,
        ) -> CoreResult<(String, u8, bool)> {
            let base = "http://localhost:1";
            match self {
                Unary::Text => {
                    let params = GenerateTextParams {
                        hedge_after,
                        timeout,
                        ..params(Some("hola"), None)
                    };
                    generate_text(http, base, "acme", "bot", "ik_live_test", params)
                        .await
                        .map(|got| (got.model, got.attempts, got.hedged))
                }
                Unary::Embed => {
                    let params = EmbedParams {
                        input: vec!["hola".to_string()],
                        hedge_after,
                        timeout,
                    };
                    embed(http, base, "acme", "bot", "ik_live_test", params)
                        .await
                        .map(|got| (got.model, got.attempts, got.hedged))
                }
            }
        }
    }

    fn assert_resent_on_a_fresh_connection(sent: &[HttpRequest], context: &str) {
        assert_eq!(sent.len(), 2, "{context}");
        assert!(!sent[0].fresh_connection, "{context}");
        assert!(sent[1].fresh_connection, "{context}");
        assert!(sent[0].body.is_some(), "{context}");
        assert_eq!(sent[1].body, sent[0].body, "{context}");
        assert_eq!(sent[1].url, sent[0].url, "{context}");
        assert_eq!(sent[1].token, sent[0].token, "{context}");
    }

    #[test]
    fn inference_params_default_to_a_360_second_timeout_and_no_hedge() {
        let timeout = Some(Duration::from_secs(360));
        let text = GenerateTextParams::default();
        assert_eq!((text.hedge_after, text.timeout), (None, timeout));
        let embed = EmbedParams::default();
        assert_eq!((embed.hedge_after, embed.timeout), (None, timeout));
    }

    #[test]
    fn inference_params_decoded_from_json_have_no_hedge_and_no_timeout() {
        let text: GenerateTextParams =
            serde_json::from_value(json!({ "prompt": "hola", "hedge_after": 1, "timeout": 1 }))
                .expect("params");
        assert_eq!((text.hedge_after, text.timeout), (None, None));
        let embed: EmbedParams =
            serde_json::from_value(json!({ "input": ["hola"] })).expect("params");
        assert_eq!((embed.hedge_after, embed.timeout), (None, None));
        let wire = serde_json::to_value(EmbedParams::default()).expect("json");
        assert_eq!(wire, json!({ "input": [] }));
    }

    #[tokio::test]
    async fn unary_default_never_resends_a_slow_answer() {
        let slow = DEFAULT_HEDGE_AFTER + Duration::from_millis(300);
        for call in UNARY {
            let http = FakeHttp::new(vec![
                Reply::AnswerAfter(slow, call.answer("first")),
                Reply::Answer(call.answer("second")),
            ]);
            let (hedge_after, timeout) = match call {
                Unary::Text => {
                    let default = GenerateTextParams::default();
                    (default.hedge_after, default.timeout)
                }
                Unary::Embed => {
                    let default = EmbedParams::default();
                    (default.hedge_after, default.timeout)
                }
            };
            let got = call.run(&http, hedge_after, timeout).await;
            assert_eq!(got.expect("result"), ("first".to_string(), 1, false));
            let sent = http.sent_json();
            assert_eq!(sent.len(), 1, "{call:?}");
            assert!(!sent[0].fresh_connection, "{call:?}");
        }
    }

    #[tokio::test]
    async fn stalled_connect_retry_is_asked_for_only_without_a_hedge() {
        for (hedge_after, want) in [
            (None, true),
            (Some(Duration::ZERO), true),
            (Some(HEDGE), false),
        ] {
            for call in UNARY {
                let http = FakeHttp::new(vec![Reply::Answer(call.answer("first"))]);
                call.run(&http, hedge_after, None).await.expect("result");
                let sent = http.sent_json();
                assert_eq!(sent[0].retry_stalled_connect, want, "{call:?}");
            }
            let http = FakeHttp::new(vec![Reply::Stream(vec![(NOW, chunk("a"))])]);
            open_stream(&http, hedge_after, None).await.expect("open");
            assert_eq!(http.sent_json()[0].retry_stalled_connect, want);
        }
    }

    #[tokio::test]
    async fn unary_fast_answer_sends_once() {
        for call in UNARY {
            let http = FakeHttp::new(vec![Reply::Answer(call.answer("first"))]);
            let got = call.run(&http, Some(HEDGE), None).await.expect("result");
            assert_eq!(got, ("first".to_string(), 1, false), "{call:?}");
            let sent = http.sent_json();
            assert_eq!(sent.len(), 1, "{call:?}");
            assert!(!sent[0].fresh_connection, "{call:?}");
        }
    }

    #[tokio::test]
    async fn unary_frozen_first_send_is_hedged_on_a_fresh_connection() {
        for call in UNARY {
            let http = FakeHttp::new(vec![Reply::Never, Reply::Answer(call.answer("second"))]);
            let started = std::time::Instant::now();
            let got = call.run(&http, Some(HEDGE), None).await.expect("result");
            let elapsed = started.elapsed();

            assert!(elapsed >= HEDGE, "{call:?} hedged early: {elapsed:?}");
            assert!(
                elapsed < HEDGE + Duration::from_millis(500),
                "{call:?} too slow: {elapsed:?}"
            );
            assert_eq!(got, ("second".to_string(), 2, true), "{call:?}");
            assert_resent_on_a_fresh_connection(&http.sent_json(), &format!("{call:?}"));
        }
    }

    #[tokio::test]
    async fn unary_without_hedge_never_resends() {
        for call in UNARY {
            for hedge_after in [None, Some(Duration::ZERO)] {
                let slow = Reply::AnswerAfter(Duration::from_millis(400), call.answer("first"));
                let http = FakeHttp::new(vec![slow, Reply::Answer(call.answer("second"))]);
                let got = call.run(&http, hedge_after, None).await.expect("result");
                assert_eq!(got, ("first".to_string(), 1, false), "{call:?}");
                assert_eq!(http.sent_json().len(), 1, "{call:?} {hedge_after:?}");
            }
        }
    }

    #[tokio::test]
    async fn unary_times_out_when_neither_send_answers() {
        let limit = Duration::from_millis(600);
        for (call, message) in [
            (Unary::Text, "text generation got no answer within 0.6 s"),
            (Unary::Embed, "embedding got no answer within 0.6 s"),
        ] {
            let http = FakeHttp::new(vec![Reply::Never, Reply::Never]);
            let started = std::time::Instant::now();
            let err = call
                .run(&http, Some(HEDGE), Some(limit))
                .await
                .expect_err("timeout");
            let elapsed = started.elapsed();

            assert!(elapsed >= limit, "{call:?} gave up early: {elapsed:?}");
            assert!(
                elapsed < limit + Duration::from_millis(500),
                "{call:?} too slow: {elapsed:?}"
            );
            assert!(matches!(err, CoreError::Network(_)), "{call:?}");
            assert!(err.to_string().contains(message), "{err}");
            assert_eq!(http.sent_json().len(), 2, "{call:?}");
        }
    }

    #[tokio::test]
    async fn unary_fast_failure_is_not_resent() {
        for call in UNARY {
            let http = FakeHttp::new(vec![
                Reply::Fail(api_error(503)),
                Reply::Answer(call.answer("second")),
            ]);
            let err = call.run(&http, Some(HEDGE), None).await.expect_err("error");
            assert_status(&err, 503, &format!("{call:?}"));
            assert_eq!(http.sent_json().len(), 1, "{call:?}");
        }
    }

    #[tokio::test]
    async fn unary_failed_send_does_not_win_while_the_other_is_alive() {
        let later = HEDGE + Duration::from_millis(100);
        for call in UNARY {
            // The hedge fails at once; the slow first send still answers.
            let http = FakeHttp::new(vec![
                Reply::AnswerAfter(later, call.answer("first")),
                Reply::Fail(api_error(429)),
            ]);
            let got = call.run(&http, Some(HEDGE), None).await.expect("result");
            assert_eq!(got, ("first".to_string(), 2, true), "{call:?}");

            // The first send fails after the hedge is out; the hedge answers.
            let http = FakeHttp::new(vec![
                Reply::FailAfter(later, api_error(503)),
                Reply::AnswerAfter(Duration::from_millis(200), call.answer("second")),
            ]);
            let got = call.run(&http, Some(HEDGE), None).await.expect("result");
            assert_eq!(got, ("second".to_string(), 2, true), "{call:?}");
        }
    }

    #[tokio::test]
    async fn unary_both_failed_sends_report_the_first_error() {
        let later = HEDGE + Duration::from_millis(100);
        for call in UNARY {
            // In either order of failure, the first send's error is reported.
            for hedge_delay in [Duration::ZERO, Duration::from_millis(200)] {
                let http = FakeHttp::new(vec![
                    Reply::FailAfter(later, api_error(503)),
                    Reply::FailAfter(hedge_delay, api_error(429)),
                ]);
                let err = call.run(&http, Some(HEDGE), None).await.expect_err("error");
                assert_status(&err, 503, &format!("{call:?} {hedge_delay:?}"));
                assert_eq!(http.sent_json().len(), 2, "{call:?}");
            }
        }
    }

    // -- hedged streams -----------------------------------------------------

    const NOW: Duration = Duration::ZERO;
    const FROZEN: Duration = Duration::from_secs(60);

    fn chunk(text: &str) -> CoreResult<Value> {
        Ok(json!({ "choices": [{ "delta": { "content": text } }] }))
    }

    async fn open_stream(
        http: &FakeHttp,
        hedge_after: Option<Duration>,
        timeout: Option<Duration>,
    ) -> CoreResult<TextStream> {
        let params = GenerateTextParams {
            hedge_after,
            timeout,
            ..params(Some("hola"), None)
        };
        generate_text_stream(
            http,
            "http://localhost:1",
            "acme",
            "bot",
            "ik_live_test",
            params,
        )
        .await
    }

    /// The error of a stream that failed to open (`TextStream` is not `Debug`).
    fn open_error(opened: CoreResult<TextStream>) -> CoreError {
        opened.err().expect("the stream must not open")
    }

    async fn texts(stream: TextStream) -> Vec<String> {
        stream
            .map(|chunk| chunk.expect("chunk").text)
            .collect()
            .await
    }

    #[tokio::test]
    async fn stream_fast_first_chunk_sends_once_and_keeps_every_chunk() {
        let http = FakeHttp::new(vec![Reply::Stream(vec![
            (NOW, chunk("a")),
            (NOW, chunk("b")),
            (NOW, chunk("c")),
        ])]);
        let stream = open_stream(&http, Some(HEDGE), None).await.expect("open");
        assert_eq!((stream.attempts, stream.hedged), (1, false));
        assert_eq!(texts(stream).await, ["a", "b", "c"]);

        let sent = http.sent_json();
        assert_eq!(sent.len(), 1);
        assert!(!sent[0].fresh_connection);
    }

    #[tokio::test]
    async fn stream_frozen_before_its_first_chunk_is_hedged() {
        // Frozen before the headers, and frozen between them and the first chunk.
        let frozen: [(&str, Reply); 2] = [
            ("no headers", Reply::Never),
            ("no chunk", Reply::Stream(vec![(FROZEN, chunk("lost"))])),
        ];
        for (name, first) in frozen {
            let second = Reply::Stream(vec![(NOW, chunk("a")), (NOW, chunk("b"))]);
            let http = FakeHttp::new(vec![first, second]);
            let started = std::time::Instant::now();
            let stream = open_stream(&http, Some(HEDGE), None).await.expect("open");
            let elapsed = started.elapsed();

            assert!(elapsed >= HEDGE, "{name}: hedged early: {elapsed:?}");
            assert!(
                elapsed < HEDGE + Duration::from_millis(500),
                "{name}: too slow: {elapsed:?}"
            );
            assert_eq!((stream.attempts, stream.hedged), (2, true), "{name}");
            assert_eq!(texts(stream).await, ["a", "b"], "{name}");
            assert_resent_on_a_fresh_connection(&http.sent_json(), name);
        }
    }

    #[tokio::test]
    async fn stream_is_never_resent_or_timed_out_after_its_first_chunk() {
        let pause = HEDGE + Duration::from_millis(200);
        let http = FakeHttp::new(vec![
            Reply::Stream(vec![(NOW, chunk("a")), (pause, chunk("b"))]),
            Reply::Stream(vec![(NOW, chunk("second"))]),
        ]);
        let limit = HEDGE + Duration::from_millis(100);
        let stream = open_stream(&http, Some(HEDGE), Some(limit))
            .await
            .expect("open");
        assert_eq!((stream.attempts, stream.hedged), (1, false));
        assert_eq!(texts(stream).await, ["a", "b"]);
        assert_eq!(http.sent_json().len(), 1);
    }

    #[tokio::test]
    async fn stream_default_never_resends_a_slow_first_chunk() {
        let slow = DEFAULT_HEDGE_AFTER + Duration::from_millis(300);
        let http = FakeHttp::new(vec![
            Reply::Stream(vec![(slow, chunk("a")), (NOW, chunk("b"))]),
            Reply::Stream(vec![(NOW, chunk("second"))]),
        ]);
        let default = GenerateTextParams::default();
        let stream = open_stream(&http, default.hedge_after, default.timeout)
            .await
            .expect("open");
        assert_eq!((stream.attempts, stream.hedged), (1, false));
        assert_eq!(texts(stream).await, ["a", "b"]);

        let sent = http.sent_json();
        assert_eq!(sent.len(), 1);
        assert!(!sent[0].fresh_connection);
        assert!(sent[0].retry_stalled_connect);
    }

    #[tokio::test]
    async fn stream_without_hedge_never_resends() {
        for hedge_after in [None, Some(Duration::ZERO)] {
            for timeout in [None, Some(Duration::from_secs(5))] {
                let http = FakeHttp::new(vec![
                    Reply::Stream(vec![(Duration::from_millis(400), chunk("a"))]),
                    Reply::Stream(vec![(NOW, chunk("second"))]),
                ]);
                let started = std::time::Instant::now();
                let stream = open_stream(&http, hedge_after, timeout)
                    .await
                    .expect("open");
                // With no limit either, it returns once the stream is open.
                if timeout.is_none() {
                    assert!(started.elapsed() < Duration::from_millis(300));
                }
                assert_eq!((stream.attempts, stream.hedged), (1, false));
                assert_eq!(texts(stream).await, ["a"]);
                assert_eq!(http.sent_json().len(), 1);
            }
        }
    }

    #[tokio::test]
    async fn stream_times_out_when_no_first_chunk_arrives() {
        let limit = Duration::from_millis(600);
        let http = FakeHttp::new(vec![
            Reply::Never,
            Reply::Stream(vec![(FROZEN, chunk("lost"))]),
        ]);
        let err = open_error(open_stream(&http, Some(HEDGE), Some(limit)).await);
        assert!(matches!(err, CoreError::Network(_)), "{err:?}");
        assert!(err
            .to_string()
            .contains("text generation stream got no answer within 0.6 s"));
        assert_eq!(http.sent_json().len(), 2);
    }

    #[tokio::test]
    async fn stream_fast_failure_is_not_resent() {
        // Failing to open, and opening with an error as its first item.
        let failures = [
            ("open", Reply::Fail(api_error(503))),
            ("first", Reply::Stream(vec![(NOW, Err(api_error(503)))])),
        ];
        for (name, first) in failures {
            let http = FakeHttp::new(vec![first, Reply::Stream(vec![(NOW, chunk("second"))])]);
            let err = open_error(open_stream(&http, Some(HEDGE), None).await);
            assert_status(&err, 503, name);
            assert_eq!(http.sent_json().len(), 1, "{name}");
        }
    }

    #[tokio::test]
    async fn stream_failed_hedge_does_not_hide_the_first_stream() {
        let later = HEDGE + Duration::from_millis(100);
        let http = FakeHttp::new(vec![
            Reply::Stream(vec![(later, chunk("a")), (NOW, chunk("b"))]),
            Reply::Fail(api_error(429)),
        ]);
        let stream = open_stream(&http, Some(HEDGE), None).await.expect("open");
        assert_eq!((stream.attempts, stream.hedged), (2, true));
        assert_eq!(texts(stream).await, ["a", "b"]);
    }

    #[tokio::test]
    async fn stream_both_failed_sends_report_the_first_error() {
        let later = HEDGE + Duration::from_millis(100);
        let http = FakeHttp::new(vec![
            Reply::Stream(vec![(later, Err(api_error(503)))]),
            Reply::Fail(api_error(429)),
        ]);
        let err = open_error(open_stream(&http, Some(HEDGE), None).await);
        assert_status(&err, 503, "stream");
        assert_eq!(http.sent_json().len(), 2);
    }

    #[tokio::test]
    async fn stream_that_ends_without_a_chunk_is_an_answer() {
        let http = FakeHttp::new(vec![Reply::Stream(vec![])]);
        let stream = open_stream(&http, Some(HEDGE), None).await.expect("open");
        assert_eq!((stream.attempts, stream.hedged), (1, false));
        assert!(texts(stream).await.is_empty());
        assert_eq!(http.sent_json().len(), 1);
    }

    #[tokio::test]
    async fn stream_error_after_the_first_chunk_reaches_the_caller() {
        let http = FakeHttp::new(vec![Reply::Stream(vec![
            (NOW, chunk("a")),
            (NOW, Err(api_error(503))),
        ])]);
        let mut stream = open_stream(&http, Some(HEDGE), None).await.expect("open");
        assert_eq!(stream.next().await.unwrap().expect("chunk").text, "a");
        let err = stream.next().await.unwrap().expect_err("error");
        assert_status(&err, 503, "second item");
        assert_eq!(http.sent_json().len(), 1);
    }

    #[test]
    fn parse_embed_result_rejects_non_numeric_and_missing_data() {
        assert!(parse_embed_result(&json!({ "model": "m" }), 1).is_err());
        let bad = json!({ "model": "m", "data": [{ "embedding": ["x"] }] });
        assert!(parse_embed_result(&bad, 1).is_err());
    }
}
