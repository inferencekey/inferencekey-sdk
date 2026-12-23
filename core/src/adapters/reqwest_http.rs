//! `reqwest`-backed implementation of [`HttpPort`].
//!
//! This is the only place in the core that talks to the network. Everything
//! else stays pure and drives this adapter through the [`HttpPort`] trait, so
//! the pipelines never see `reqwest` types and tests can swap in a fake port.
//!
//! Responsibilities, kept strictly separated:
//! * PURE — [`build_request`] turns a [`HttpRequest`] into a
//!   [`reqwest::RequestBuilder`]; [`map_status_error`] / [`decode_body`] map
//!   bytes to typed JSON or a [`CoreError`].
//! * EFFECT — the trait methods do the actual IO inside a boxed future.
//!
//! Async is modelled with `BoxFuture` (a `Pin<Box<dyn Future + Send>>`) rather
//! than `async fn` in the trait, so the body of each method is a
//! `Box::pin(async move { ... })`. Every `reqwest` failure is mapped to
//! [`CoreError::Network`] at the boundary via [`map_send_error`]; non-2xx
//! responses are mapped to the typed control-plane errors via
//! [`map_status_error`], mirroring the wire codes.

use std::cell::Cell;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use futures_util::stream::{Stream, StreamExt};
use serde_json::Value;

use crate::domain::sse::{parse_sse_line, SseLine};
use crate::errors::{CoreError, CoreResult, PermissionCode};
use crate::ports::http::{BoxFuture, HttpMethod, HttpPort, HttpRequest, JsonStream, RawRequest};

/// How long a request with [`HttpRequest::retry_stalled_connect`] waits for its
/// connection (DNS, TCP and TLS) before it is dropped and dialed once more.
pub const STALLED_CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);

tokio::task_local! {
    /// Whether the request being sent through the connect guard client has been
    /// redirected, that is, a server has already received it.
    static REDIRECTED: Cell<bool>;
}

/// `reqwest`-backed [`HttpPort`]. Cheap to clone (the inner clients are `Arc`s).
///
/// Holds the pooled `client` requests use by default; `connect_guard_client`, a
/// pooled client that gives up on a connection after
/// [`STALLED_CONNECT_TIMEOUT`], for requests with `retry_stalled_connect` set;
/// and `fresh_client`, which keeps no idle connections and speaks HTTP/1.1 only,
/// so each request sent through it opens a new connection of its own. Any
/// request (unary, streaming or raw) with `fresh_connection` set goes through
/// the last one (the hedged resend of an inference call), and so does the one
/// retry of a stalled connection.
#[derive(Clone)]
pub struct ReqwestHttp {
    client: reqwest::Client,
    /// `None` for a client chosen by the caller: its own settings apply.
    connect_guard_client: Option<reqwest::Client>,
    fresh_client: reqwest::Client,
}

impl ReqwestHttp {
    /// Build an adapter over a default `reqwest` client.
    pub fn new() -> Self {
        Self {
            connect_guard_client: connect_guard_client(),
            ..Self::with_client(reqwest::Client::new())
        }
    }

    /// Wrap an already-configured client (timeouts, proxy, …) chosen by the caller.
    ///
    /// The fresh-connection client is built with defaults: the caller's
    /// settings apply to the pooled client only. Every request that does not
    /// ask for a fresh connection goes through the caller's client, so
    /// [`HttpRequest::retry_stalled_connect`] has no effect: set a
    /// `connect_timeout` on that client instead.
    pub fn with_client(client: reqwest::Client) -> Self {
        Self {
            client,
            connect_guard_client: None,
            fresh_client: fresh_connection_client(),
        }
    }

    /// PURE-ish: assemble the `reqwest` request from our transport-agnostic
    /// [`HttpRequest`]. Sets the bearer token and JSON body when present.
    fn build_request(&self, req: &HttpRequest) -> reqwest::RequestBuilder {
        let builder = self
            .client_for(req.fresh_connection)
            .request(to_method(req.method), &req.url)
            .bearer_auth(&req.token);
        with_json_body(builder, req.body.as_ref())
    }

    /// The client a request goes through: the pooled one, or the one that
    /// opens a new connection per request.
    fn client_for(&self, fresh_connection: bool) -> &reqwest::Client {
        match fresh_connection {
            true => &self.fresh_client,
            false => &self.client,
        }
    }

    /// EFFECT: send a built request. With `retry_stalled_connect` it goes through
    /// the client that bounds the connect phase and, only when that phase times
    /// out, once more through `fresh_client`. Nothing was written on the
    /// connection that never came up, so the server gets the request at most
    /// once; any other failure is returned as is, and so is a connection that
    /// stalls after a redirect, since the first server already got the request.
    async fn send(
        &self,
        req: &HttpRequest,
        builder: reqwest::RequestBuilder,
    ) -> CoreResult<reqwest::Response> {
        let guard = self
            .connect_guard_client
            .as_ref()
            .filter(|_| req.retry_stalled_connect && !req.fresh_connection);
        let Some(client) = guard else {
            return builder.send().await.map_err(map_send_error);
        };
        let request = builder.build().map_err(map_send_error)?;
        let retry = request.try_clone();
        let (outcome, redirected) = REDIRECTED
            .scope(Cell::new(false), async {
                let outcome = client.execute(request).await;
                (outcome, REDIRECTED.with(Cell::get))
            })
            .await;
        match (outcome, retry) {
            (Err(err), Some(retry)) if !redirected && is_stalled_connect(&err) => {
                tracing::warn!(
                    url = %req.url,
                    connect_timeout_ms = STALLED_CONNECT_TIMEOUT.as_millis() as u64,
                    "connection not established in time; sending the request on a new one",
                );
                self.fresh_client
                    .execute(retry)
                    .await
                    .map_err(map_send_error)
            }
            (outcome, _) => outcome.map_err(map_send_error),
        }
    }
}

impl Default for ReqwestHttp {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpPort for ReqwestHttp {
    fn request_json<'a>(&'a self, req: HttpRequest) -> BoxFuture<'a, Value> {
        Box::pin(async move {
            let response = self.send(&req, self.build_request(&req)).await?;
            decode_response(response).await
        })
    }

    fn request_raw<'a>(&'a self, req: RawRequest) -> BoxFuture<'a, Value> {
        Box::pin(async move {
            let builder = self
                .client_for(req.fresh_connection)
                .request(to_method(req.method), &req.url)
                .bearer_auth(&req.token)
                .header(reqwest::header::CONTENT_TYPE, req.content_type)
                .body(req.body);
            decode_response(builder.send().await.map_err(map_send_error)?).await
        })
    }

    fn stream_sse<'a>(&'a self, req: HttpRequest) -> BoxFuture<'a, JsonStream> {
        Box::pin(async move {
            let builder = self
                .build_request(&req)
                .header(reqwest::header::ACCEPT, "text/event-stream");
            let response = self.send(&req, builder).await?;

            let status = response.status();
            if !status.is_success() {
                let bytes = response.bytes().await.map_err(map_send_error)?;
                return Err(map_status_error(status.as_u16(), bytes.as_ref()));
            }

            Ok(into_json_stream(response))
        })
    }
}

/// The client behind [`HttpRequest::fresh_connection`] and
/// [`RawRequest::fresh_connection`]: no idle pool, so every request dials a new
/// connection, and HTTP/1.1 only, so it never multiplexes onto an existing
/// HTTP/2 connection. Falls back to a default client (still a separate pool) if
/// the builder fails, which only a broken TLS setup does.
fn fresh_connection_client() -> reqwest::Client {
    reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .http1_only()
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// The client behind [`HttpRequest::retry_stalled_connect`]: a pooled one that
/// fails a connection not established within [`STALLED_CONNECT_TIMEOUT`] and
/// notes in [`REDIRECTED`] when it follows a redirect. `None` (requests then
/// use the default client, with no retry) if the builder fails, which only a
/// broken TLS setup does.
fn connect_guard_client() -> Option<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(STALLED_CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            let _ = REDIRECTED.try_with(|redirected| redirected.set(true));
            reqwest::redirect::Policy::default().redirect(attempt)
        }))
        .build()
        .ok()
}

/// PURE: whether a request failed because its connection was not established in
/// time, so not a byte of it was written on that connection.
fn is_stalled_connect(err: &reqwest::Error) -> bool {
    err.is_connect() && err.is_timeout()
}

/// EFFECT: read a unary response and decode its body, mapping transport
/// failures and non-2xx statuses to [`CoreError`].
async fn decode_response(response: reqwest::Response) -> CoreResult<Value> {
    let status = response.status();
    let bytes = response.bytes().await.map_err(map_send_error)?;

    match status.is_success() {
        true => decode_body(bytes.as_ref()),
        false => Err(map_status_error(status.as_u16(), bytes.as_ref())),
    }
}

/// PURE: map our verb enum onto the concrete `reqwest::Method`. Infallible — no
/// fallible string parse, no `as` cast.
fn to_method(method: HttpMethod) -> reqwest::Method {
    match method {
        HttpMethod::Get => reqwest::Method::GET,
        HttpMethod::Post => reqwest::Method::POST,
        HttpMethod::Patch => reqwest::Method::PATCH,
        HttpMethod::Delete => reqwest::Method::DELETE,
    }
}

/// PURE: attach a JSON body when present, leaving the builder untouched otherwise.
fn with_json_body(
    builder: reqwest::RequestBuilder,
    body: Option<&Value>,
) -> reqwest::RequestBuilder {
    match body {
        Some(value) => builder.json(value),
        None => builder,
    }
}

/// PURE: decode a successful response body. An empty body (e.g. `204 No Content`)
/// decodes to [`Value::Null`] rather than a JSON error.
fn decode_body(bytes: &[u8]) -> CoreResult<Value> {
    if bytes.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(bytes).map_err(CoreError::from)
}

/// PURE: map a non-2xx response to a typed [`CoreError`], mirroring the
/// control-plane codes. The body is `{ "error": "<code>" }` on the control
/// plane; we fall back to the raw text when it is not that shape.
fn map_status_error(status: u16, body: &[u8]) -> CoreError {
    let code = extract_error_code(body);
    let message = error_message(&code, body);

    match status {
        401 => CoreError::Auth(message),
        403 => CoreError::Permission {
            code: PermissionCode::from_code(code.as_deref()),
            message,
        },
        404 => CoreError::NotFound(message),
        400 => CoreError::BadRequest(message),
        other => CoreError::Api {
            status: other,
            message,
        },
    }
}

/// PURE: pull the machine-readable `error` code out of a control-plane body.
fn extract_error_code(body: &[u8]) -> Option<String> {
    serde_json::from_slice::<Value>(body)
        .ok()
        .as_ref()
        .and_then(|v| v.get("error"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// PURE: a human-readable message — the wire code if we have one, else the raw
/// body text, else a generic placeholder.
fn error_message(code: &Option<String>, body: &[u8]) -> String {
    code.clone()
        .or_else(|| non_empty_text(body))
        .unwrap_or_else(|| "request failed".to_owned())
}

/// PURE: the body as trimmed UTF-8 text, or `None` when empty/non-text.
fn non_empty_text(body: &[u8]) -> Option<String> {
    std::str::from_utf8(body)
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// PURE: collapse a `reqwest` transport failure into [`CoreError::Network`].
fn map_send_error(err: reqwest::Error) -> CoreError {
    CoreError::Network(err.to_string())
}

/// EFFECT→PURE bridge: turn the raw byte stream into a [`JsonStream`] of parsed
/// SSE values, mapping transport errors to [`CoreError::Network`] and stopping
/// at the terminal `[DONE]` sentinel.
fn into_json_stream(response: reqwest::Response) -> JsonStream {
    let chunks = response.bytes_stream().map(|chunk| chunk.map_err(map_send_error));
    Box::new(SseLines::new(chunks))
}

/// Buffers raw response bytes, splits them on newlines, and yields a parsed
/// [`Value`] for every `data:` line until the terminal sentinel is seen.
///
/// Only `data:` lines carry payloads; comments, blank lines, and other SSE
/// fields are skipped by [`parse_sse_line`] (they produce [`SseLine::Skip`]).
///
/// Generic over the chunk type `C: AsRef<[u8]>` so this adapter never names the
/// `bytes` crate: the concrete stream yields `bytes::Bytes`, which satisfies the
/// bound, and we only ever touch its bytes via `as_ref`.
struct SseLines<S> {
    /// Upstream chunks, transport errors already mapped to [`CoreError`].
    inner: S,
    /// Bytes received but not yet terminated by a newline.
    buffer: Vec<u8>,
    /// Set once the `[DONE]` sentinel is parsed so the stream ends cleanly.
    done: bool,
}

impl<S> SseLines<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            buffer: Vec::new(),
            done: false,
        }
    }

    /// Take the next complete line (without its `\n`) out of the buffer, if any.
    fn take_line(&mut self) -> Option<Vec<u8>> {
        let newline = self.buffer.iter().position(|&b| b == b'\n')?;
        let mut line: Vec<u8> = self.buffer.drain(..=newline).collect();
        line.pop(); // drop the trailing '\n'
        if line.last() == Some(&b'\r') {
            line.pop(); // tolerate CRLF line endings
        }
        Some(line)
    }

    /// Parse one buffered line into a stream item, or `None` to keep draining.
    /// `Some(value)` yields a payload; a `[DONE]` sentinel flips `done` and
    /// yields nothing; skipped lines are silently consumed.
    fn next_from_buffer(&mut self) -> Option<Value> {
        while let Some(line) = self.take_line() {
            match classify(&line) {
                SseLine::Data(value) => return Some(value),
                SseLine::Done => {
                    self.done = true;
                    return None;
                }
                SseLine::Skip => continue,
            }
        }
        None
    }

    /// On end-of-stream, parse any trailing line that lacked a final newline.
    fn flush_tail(&mut self) -> Option<Value> {
        if self.buffer.is_empty() {
            return None;
        }
        let line = std::mem::take(&mut self.buffer);
        match classify(&line) {
            SseLine::Data(value) => Some(value),
            _ => None,
        }
    }
}

impl<S, C> Stream for SseLines<S>
where
    S: Stream<Item = CoreResult<C>> + Unpin,
    C: AsRef<[u8]>,
{
    type Item = CoreResult<Value>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if self.done {
                return Poll::Ready(None);
            }

            // Drain whatever complete lines we already have first.
            if let Some(value) = self.next_from_buffer() {
                return Poll::Ready(Some(Ok(value)));
            }
            if self.done {
                return Poll::Ready(None);
            }

            // Buffer exhausted of complete lines — pull the next chunk.
            match self.inner.poll_next_unpin(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(self.flush_tail().map(Ok)),
                Poll::Ready(Some(Ok(chunk))) => self.buffer.extend_from_slice(chunk.as_ref()),
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
            }
        }
    }
}

/// PURE: decode a single raw line as UTF-8 and classify it. Non-UTF-8 lines are
/// not valid in the OpenAI-compatible event stream, so we treat them as noise
/// to skip rather than fail the whole stream.
fn classify(line: &[u8]) -> SseLine {
    match std::str::from_utf8(line) {
        Ok(text) => parse_sse_line(text),
        Err(_) => SseLine::Skip,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;
    use serde_json::json;

    /// Drive an `SseLines` adapter over fixed chunks and collect its output.
    async fn run(chunks: Vec<&'static str>) -> Vec<CoreResult<Value>> {
        let inner = stream::iter(
            chunks
                .into_iter()
                .map(|c| Ok::<_, CoreError>(c.as_bytes().to_vec())),
        );
        SseLines::new(inner).collect().await
    }

    #[tokio::test]
    async fn yields_data_frames_and_stops_at_done() {
        let out = run(vec![
            "data: {\"n\":1}\n",
            "data: {\"n\":2}\n",
            "data: [DONE]\n",
            "data: {\"n\":3}\n",
        ])
        .await;

        let values: Vec<Value> = out.into_iter().filter_map(Result::ok).collect();
        assert_eq!(values, vec![json!({"n": 1}), json!({"n": 2})]);
    }

    #[tokio::test]
    async fn reassembles_lines_split_across_chunks() {
        let out = run(vec!["data: {\"n\"", ":42}\n", "data: [DONE]\n"]).await;
        let values: Vec<Value> = out.into_iter().filter_map(Result::ok).collect();
        assert_eq!(values, vec![json!({"n": 42})]);
    }

    #[tokio::test]
    async fn skips_comments_blanks_and_flushes_unterminated_tail() {
        let out = run(vec![": keep-alive\n", "\n", "data: {\"tail\":true}"]).await;
        let values: Vec<Value> = out.into_iter().filter_map(Result::ok).collect();
        assert_eq!(values, vec![json!({"tail": true})]);
    }

    /// Serve keep-alive HTTP/1.1 on a local port, answering every request with
    /// one SSE-shaped or JSON body, and count the connections accepted.
    fn serve_counting(
        content_type: &'static str,
        body: &'static str,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        serve_raw(Duration::ZERO, move || {
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
        })
    }

    /// The server behind [`serve_counting`]: writes `answer` as is, `delay`
    /// after each request.
    fn serve_raw(
        delay: Duration,
        answer: impl Fn() -> String + Clone + Send + 'static,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}/", listener.local_addr().expect("addr"));
        let accepted = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = accepted.clone();
        std::thread::spawn(move || {
            for socket in listener.incoming().flatten() {
                counter.fetch_add(1, Ordering::SeqCst);
                let answer = answer.clone();
                std::thread::spawn(move || {
                    let mut writer = socket.try_clone().expect("clone");
                    let mut reader = BufReader::new(socket);
                    loop {
                        let mut length = 0;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                return;
                            }
                            let line = line.trim().to_ascii_lowercase();
                            if line.is_empty() {
                                break;
                            }
                            if let Some(value) = line.strip_prefix("content-length:") {
                                length = value.trim().parse().expect("content-length");
                            }
                        }
                        let mut sent = vec![0; length];
                        if reader.read_exact(&mut sent).is_err() {
                            return;
                        }
                        std::thread::sleep(delay);
                        if writer.write_all(answer().as_bytes()).is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (url, accepted)
    }

    fn post(url: &str, fresh_connection: bool) -> HttpRequest {
        HttpRequest::with_body(HttpMethod::Post, url, "ik_live_test", json!({ "n": 1 }))
            .with_fresh_connection(fresh_connection)
    }

    /// Give the finished connection time to go back to the idle pool.
    async fn settle() {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }

    #[tokio::test]
    async fn fresh_connection_dials_anew_for_unary_requests() {
        use std::sync::atomic::Ordering;

        let (url, accepted) = serve_counting("application/json", "{\"ok\":true}");
        let http = ReqwestHttp::new();
        for (fresh_connection, want) in [(false, 1), (false, 1), (true, 2), (true, 3)] {
            let got = http.request_json(post(&url, fresh_connection)).await;
            assert_eq!(got.expect("json"), json!({ "ok": true }));
            assert_eq!(accepted.load(Ordering::SeqCst), want, "{fresh_connection}");
            settle().await;
        }
    }

    #[tokio::test]
    async fn fresh_connection_dials_anew_for_streams() {
        use std::sync::atomic::Ordering;

        let (url, accepted) = serve_counting("text/event-stream", "data: {\"n\":1}\n\n");
        let http = ReqwestHttp::new();
        for (fresh_connection, want) in [(false, 1), (false, 1), (true, 2), (true, 3)] {
            let frames = http.stream_sse(post(&url, fresh_connection)).await;
            let frames: Vec<_> = frames.expect("stream").collect().await;
            assert_eq!(frames.len(), 1);
            assert_eq!(accepted.load(Ordering::SeqCst), want, "{fresh_connection}");
            settle().await;
        }
    }

    // -- stalled connections ------------------------------------------------

    fn guarded(url: &str) -> HttpRequest {
        post(url, false).with_retry_stalled_connect(true)
    }

    /// Accept TCP connections that never finish their TLS handshake: the first
    /// stays silent and open, later ones are closed at once. Every accepted
    /// connection is reported; the first one with all the bytes it received.
    fn serve_frozen_tls() -> (
        String,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        std::sync::mpsc::Receiver<Vec<u8>>,
    ) {
        use std::io::Read;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("https://{}/", listener.local_addr().expect("addr"));
        let accepted = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = accepted.clone();
        let (report, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for mut socket in listener.incoming().flatten() {
                if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                    let report = report.clone();
                    std::thread::spawn(move || {
                        let mut bytes = Vec::new();
                        let _ = socket.read_to_end(&mut bytes);
                        let _ = report.send(bytes);
                    });
                }
            }
        });
        (url, accepted, received)
    }

    #[tokio::test]
    async fn stalled_tls_handshake_is_dialed_once_more_and_never_got_the_request() {
        use std::sync::atomic::Ordering;

        for streaming in [false, true] {
            let (url, accepted, received) = serve_frozen_tls();
            let http = ReqwestHttp::new();
            let started = std::time::Instant::now();
            let failed = match streaming {
                true => http.stream_sse(guarded(&url)).await.err(),
                false => http.request_json(guarded(&url)).await.err(),
            };
            let elapsed = started.elapsed();

            assert!(matches!(failed, Some(CoreError::Network(_))), "{failed:?}");
            assert!(elapsed >= STALLED_CONNECT_TIMEOUT, "early: {elapsed:?}");
            assert!(
                elapsed < STALLED_CONNECT_TIMEOUT + Duration::from_millis(1000),
                "too slow: {elapsed:?}"
            );
            assert_eq!(accepted.load(Ordering::SeqCst), 2, "one retry, no more");

            // Only a TLS ClientHello, in one handshake record: no HTTP bytes.
            let bytes = received
                .recv_timeout(Duration::from_secs(5))
                .expect("the stalled connection is closed");
            assert_eq!(bytes.first(), Some(&0x16));
            let record = usize::from(u16::from_be_bytes([bytes[3], bytes[4]]));
            assert_eq!(bytes.len(), 5 + record);
        }
    }

    /// A DNS resolver that never answers, to stall the connect phase.
    struct FrozenDns;

    impl reqwest::dns::Resolve for FrozenDns {
        fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
            Box::pin(std::future::pending())
        }
    }

    #[tokio::test]
    async fn stalled_connect_is_answered_through_a_new_connection() {
        use std::sync::atomic::Ordering;

        let (url, accepted) = serve_counting("application/json", "{\"ok\":true}");
        let http = ReqwestHttp {
            connect_guard_client: Some(
                reqwest::Client::builder()
                    .connect_timeout(Duration::from_millis(200))
                    .dns_resolver(std::sync::Arc::new(FrozenDns))
                    .build()
                    .expect("client"),
            ),
            ..ReqwestHttp::new()
        };
        let url = url.replace("127.0.0.1", "localhost");
        let got = http.request_json(guarded(&url)).await;
        assert_eq!(got.expect("json"), json!({ "ok": true }));
        assert_eq!(accepted.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn slow_answer_on_an_established_connection_is_never_resent() {
        use std::sync::atomic::Ordering;

        // A resend would dial a second connection through `fresh_client`.
        let delay = STALLED_CONNECT_TIMEOUT + Duration::from_millis(500);
        let (url, accepted) = serve_raw(delay, || {
            "HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}".to_string()
        });
        let got = ReqwestHttp::new().request_json(guarded(&url)).await;
        assert_eq!(got.expect("json"), json!({ "ok": true }));
        assert_eq!(accepted.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stall_after_a_redirect_does_not_resend_to_the_first_server() {
        use std::sync::atomic::Ordering;

        let (frozen, stalled, _received) = serve_frozen_tls();
        let (url, accepted) = serve_raw(Duration::ZERO, move || {
            format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: {frozen}\r\nContent-Length: 0\r\n\r\n"
            )
        });
        let failed = ReqwestHttp::new().request_json(guarded(&url)).await;
        assert!(matches!(failed, Err(CoreError::Network(_))), "{failed:?}");
        assert_eq!(accepted.load(Ordering::SeqCst), 1);
        assert_eq!(stalled.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn refused_connection_is_not_retried() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let url = format!("http://{}/", listener.local_addr().expect("addr"));
        drop(listener);

        let request = reqwest::Client::new().post(&url).send().await;
        let err = request.expect_err("refused");
        assert!(err.is_connect());
        assert!(!is_stalled_connect(&err));

        let started = std::time::Instant::now();
        let failed = ReqwestHttp::new().request_json(guarded(&url)).await;
        assert!(matches!(failed, Err(CoreError::Network(_))), "{failed:?}");
        assert!(started.elapsed() < STALLED_CONNECT_TIMEOUT);
    }

    #[tokio::test]
    async fn stalled_connect_is_not_retried_unless_asked_or_with_a_custom_client() {
        use std::sync::atomic::Ordering;

        let custom = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(200))
            .build()
            .expect("client");
        let http = ReqwestHttp::with_client(custom);
        for retry_stalled_connect in [false, true] {
            let (url, accepted, _received) = serve_frozen_tls();
            let request = post(&url, false).with_retry_stalled_connect(retry_stalled_connect);
            let failed = http.request_json(request).await;
            assert!(matches!(failed, Err(CoreError::Network(_))), "{failed:?}");
            settle().await;
            assert_eq!(accepted.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn maps_status_codes_to_typed_errors() {
        let auth = map_status_error(401, b"{\"error\":\"bad token\"}");
        assert!(matches!(auth, CoreError::Auth(_)));

        let perm = map_status_error(403, b"{\"error\":\"wrong_credential_type\"}");
        match perm {
            CoreError::Permission { code, .. } => {
                assert_eq!(code, PermissionCode::WrongCredentialType)
            }
            other => panic!("expected Permission, got {other:?}"),
        }

        assert!(matches!(map_status_error(404, b""), CoreError::NotFound(_)));
        assert!(matches!(map_status_error(400, b""), CoreError::BadRequest(_)));
        assert!(matches!(
            map_status_error(503, b"upstream down"),
            CoreError::Api { status: 503, .. }
        ));
    }

    #[test]
    fn empty_success_body_decodes_to_null() {
        assert_eq!(decode_body(b"").expect("null"), Value::Null);
    }

    #[test]
    fn extracts_control_plane_error_code() {
        let code = extract_error_code(b"{\"error\":\"scope_insufficient\"}");
        assert_eq!(code.as_deref(), Some("scope_insufficient"));
        assert_eq!(extract_error_code(b"not json"), None);
    }

    #[test]
    fn maps_verbs_to_reqwest_methods() {
        assert_eq!(to_method(HttpMethod::Get), reqwest::Method::GET);
        assert_eq!(to_method(HttpMethod::Post), reqwest::Method::POST);
        assert_eq!(to_method(HttpMethod::Patch), reqwest::Method::PATCH);
        assert_eq!(to_method(HttpMethod::Delete), reqwest::Method::DELETE);
    }
}
