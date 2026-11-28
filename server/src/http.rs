//! The read API over HTTP (`WAVE_AN_CONTRACT.md` sections 2.1, 2.2, 2.5, 6.2.1 and 6.3): one listener
//! beside Flight's, on loopback only in 0.1.0, serving `GET` with JSON bodies from `read.rs`.
//!
//! **Its own runtime.** The read API runs on a Tokio runtime of its own (`HttpConfig::worker_threads`
//! workers, and a blocking pool for the store's files, the catalog's reads and the decoding of parts),
//! never on the workers that serve Flight: a read, however wide, takes no time from a stream.
//!
//! **Bounded connections.** At most `max_connections` are open; one past them is answered `503 busy` at
//! once and closed. A connection that sends nothing for `idle_timeout` while no request is in progress
//! (a fresh one, or one kept alive between requests) is closed; one that started a request and has not
//! finished its head within `header_read_timeout` is closed; one whose client stops taking a body for
//! `write_timeout` is closed. These are kept by the connection's own reader and writer (`TimedIo`), since
//! axum 0.8.9's `serve` sets none of hyper's timers and hyper is not a dependency of this crate. A request
//! head ends at its blank line, which every request of this API (`GET`, no body) has.
//!
//! **Bounded memory.** A read holds one of `max_reads` permits from its first store request until its
//! body has been written or its connection is gone (the permit travels in the body), and a page of rows
//! is cut at 16 MiB while it is built (`read.rs`). So at most `max_reads` pages are held at once.
//!
//! **Who may read.** Every request but `/healthz` is checked for its host and `Origin` (D23, Q23, Q24):
//! the host is the request target's authority when the target is in absolute form (RFC 9112, section
//! 3.2.2), else the `Host` header. A host and an origin's host are compared with one rule, as text,
//! lowercased, with no normal form of the `url` crate in either (`127.1` is not `127.0.0.1`, and a name is
//! not converted to punycode). Every answer, refusals and errors included, refuses to be framed (D22,
//! Q25); no answer carries a CORS header. Reads have no token in 0.1.0 (D15).
//!
//! The stack is axum 0.8.9 with `http1` and `tokio` only (D9): one fallback handler routes every request
//! by its path, the query string is read with `url::form_urlencoded` and JSON is written by `read::Json`.
//! A request hyper cannot parse at all is answered by hyper itself, without the JSON error or the framing
//! headers.

use std::collections::VecDeque;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::response::Response;
use axum::Router;
use object_store::path::Path;
use object_store::ObjectStore;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::{Instant, Sleep};

use crate::read::{
    parse_rank, possible_run_id, ranks_token, Held, HeldRows, Index, Json, NoIndex, Query, ReadError, RowsQuery,
    RunsQuery, SeriesQuery, StoreReader, READ_API,
};

/// The `Host` names that pass with any port or none, compared without regard to case (Q23).
pub const ALLOWED_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "[::1]"];

/// The read API's port (D16): the address `--ui` turns on when no address is given (step 4).
pub const DEFAULT_ADDRESS: &str = "127.0.0.1:50052";

/// What the line for a port in use tells the user to give instead (D20).
pub const FREE_PORT_HINT: &str = "--http-listen 127.0.0.1:0";

/// The two headers on every answer (D22, Q25): the first for browsers that predate the second.
pub const FRAME_HEADERS: [(&str, &str); 2] = [
    ("x-frame-options", "DENY"),
    ("content-security-policy", "frame-ancestors 'none'"),
];

/// The pieces a body is handed to the connection in.
const BODY_CHUNK: usize = 64 * 1024;

/// The read API's settings, with their defaults. None of the durations or counts was measured beyond the
/// tests and the figures of the round two report; they are first choices.
#[derive(Clone, Debug)]
pub struct HttpConfig {
    /// Where it listens: `--http-listen`. Loopback only in 0.1.0 (`check_loopback`).
    pub listen: SocketAddr,
    /// The names `--allow-host` adds to [`ALLOWED_HOSTS`], each as `allow_host_name` gives it.
    pub allow_hosts: Vec<String>,
    /// How many reads of the store run at once, each from its first store request until its body is
    /// written. A request past them waits for one, at most `busy_after`, and is then `503 busy`. 4.
    pub max_reads: usize,
    /// 2 s (section 2.5).
    pub busy_after: Duration,
    /// `/healthz` waits at most this long for the store (`--store-retry-seconds`, 30 s by default).
    pub store_retry: Duration,
    /// Open HTTP connections at most; one past them is answered `503 busy` and closed. 128.
    pub max_connections: usize,
    /// A connection that has started a request must finish its head within this long. 10 s.
    pub header_read_timeout: Duration,
    /// A connection with no request in progress that sends nothing for this long is closed: a fresh one
    /// that never speaks, or one kept alive between requests. 5 s.
    pub idle_timeout: Duration,
    /// A connection whose client takes none of a body for this long is closed. 30 s.
    pub write_timeout: Duration,
    /// At SIGTERM, how long the read API waits for the requests in progress before it drops them. 5 s.
    pub shutdown_grace: Duration,
    /// The read API runtime's worker threads. 2.
    pub worker_threads: usize,
    /// `/v1/status`'s `store_id`, as the server read it at start. A read never writes `store.json`.
    pub store_id: Option<String>,
    /// `/v1/status`'s `protocol`: the binary's `PROTOCOL`.
    pub protocol: u32,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            listen: DEFAULT_ADDRESS.parse().expect("a socket address"),
            allow_hosts: Vec::new(),
            max_reads: 4,
            busy_after: Duration::from_secs(2),
            store_retry: Duration::from_secs(30),
            max_connections: 128,
            header_read_timeout: Duration::from_secs(10),
            idle_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(30),
            shutdown_grace: Duration::from_secs(5),
            worker_threads: 2,
            store_id: None,
            protocol: 0,
        }
    }
}

/// An address the read API may listen on in 0.1.0: loopback (`127.0.0.0/8` or `::1`), whatever the
/// token or `--allow-unauthenticated` say, since reads have no token before 0.2.0 (Q26).
pub fn check_loopback(address: &SocketAddr) -> Result<(), String> {
    if address.ip().is_loopback() {
        return Ok(());
    }
    Err(format!(
        "refusing --http-listen {address}: the read API listens on loopback (127.0.0.0/8 or ::1) until reads \
         have a token, in 0.2.0; give --http-listen 127.0.0.1:<port> and reach it over an SSH tunnel"
    ))
}

/// A name for `--allow-host`: a host as a `Host` header names it, without a port (`box.lan`,
/// `[fe80::1]`), lowercased.
pub fn allow_host_name(name: &str) -> Result<String, String> {
    let wanted = name.trim().to_ascii_lowercase();
    match host_name(&wanted) {
        Some(parsed) if parsed == wanted && !parsed.contains('/') && !parsed.chars().any(char::is_whitespace) => {
            Ok(parsed)
        }
        _ => Err(format!(
            "--allow-host {name:?}: give a host name without a port, such as box.lan or [fe80::1]"
        )),
    }
}

/// Binds the read API's listener. An address in use stops the server with a line that names it and
/// [`FREE_PORT_HINT`] (D20).
pub fn bind(address: SocketAddr) -> Result<std::net::TcpListener, String> {
    std::net::TcpListener::bind(address).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AddrInUse {
            format!("{address} is in use; to take a free port, give {FREE_PORT_HINT}")
        } else {
            format!("cannot listen on {address} for the read API: {error}")
        }
    })
}

/// The lines the server prints on standard output after Flight's (section 2.1, D18, D19, Q33): the bound
/// address, the URL with its scheme, and the tunnel hint when `SSH_CONNECTION` or `SSH_TTY` is set and
/// not empty. `env` reads a variable.
pub fn start_lines(bound: SocketAddr, env: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let host = match bound {
        SocketAddr::V4(address) => address.ip().to_string(),
        SocketAddr::V6(address) => format!("[{}]", address.ip()),
    };
    let port = bound.port();
    let mut lines = vec![format!("tensorquill-server http on {bound}"), format!("http://{bound}")];
    if ["SSH_CONNECTION", "SSH_TTY"]
        .iter()
        .any(|key| env(key).is_some_and(|value| !value.is_empty()))
    {
        lines.push(format!(
            "on your own machine: ssh -N -L {port}:{host}:{port} <user>@<server>"
        ));
    }
    lines
}

/// A host as a `Host` header or a target's authority gives it, lowercased, an IPv6 address in its
/// brackets; none for one that does not parse (a port that is not a number, an empty name, user
/// information). A trailing dot parses, and names no allowed host. The rule of `_host_name` in
/// `sdk/tests/test_wave_an_contract.py`.
pub fn host_name(value: &str) -> Option<String> {
    let text = value.trim().to_ascii_lowercase();
    if text.contains('@') {
        return None;
    }
    let (name, rest) = if text.starts_with('[') {
        let end = text.find(']')?;
        (&text[..=end], &text[end + 1..])
    } else {
        match text.find(':') {
            Some(at) => (&text[..at], &text[at..]),
            None => (text.as_str(), ""),
        }
    };
    if !rest.is_empty() {
        let port = rest.strip_prefix(':')?;
        if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
    }
    (!name.is_empty()).then(|| name.to_string())
}

/// An `Origin`'s host (RFC 6454's serialization: `scheme "://" host [":" port]`) when its scheme is
/// `http` or `https`, by the same rule as a `Host` ([`host_name`]); none for `null`, another scheme, or an
/// origin with a path.
pub fn origin_name(value: &str) -> Option<String> {
    let text = value.trim();
    let lower = text.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))?;
    if rest.contains('/') || rest.contains('?') || rest.contains('#') {
        return None;
    }
    host_name(rest)
}

/// The read API: its settings, the store it reads and the two seams of `read.rs`.
pub struct Api {
    config: HttpConfig,
    names: Vec<String>,
    reader: Arc<StoreReader>,
    index: Arc<dyn Index>,
    held: Option<Arc<dyn HeldRows>>,
    reads: Arc<Semaphore>,
}

impl Api {
    /// The read API over `store` at `root`, answering from the store alone (section 2.6) and with
    /// `held: null` (section 4) until [`Api::with_index`] and [`Api::with_held`] are given.
    pub fn new(config: HttpConfig, store: Arc<dyn ObjectStore>, root: Path) -> Self {
        let mut names: Vec<String> = ALLOWED_HOSTS.iter().map(|name| name.to_string()).collect();
        names.extend(config.allow_hosts.iter().map(|name| name.to_ascii_lowercase()));
        Self {
            reads: Arc::new(Semaphore::new(config.max_reads.max(1))),
            reader: Arc::new(StoreReader::new(store, root)),
            index: Arc::new(NoIndex),
            held: None,
            names,
            config,
        }
    }

    /// The index that serves the runs listing and the other reads it can: the catalog at the seam.
    pub fn with_index(mut self, index: Arc<dyn Index>) -> Self {
        self.index = index;
        self
    }

    /// The source of `held`: lane FR-4's counters at the seam.
    pub fn with_held(mut self, held: Arc<dyn HeldRows>) -> Self {
        self.held = Some(held);
        self
    }

    fn held(&self, run_id: &str, rank: i32) -> Option<Held> {
        self.held.as_ref().and_then(|held| held.held(run_id, rank))
    }

    async fn permit(&self) -> Result<OwnedSemaphorePermit, ReadError> {
        match tokio::time::timeout(self.config.busy_after, Arc::clone(&self.reads).acquire_owned()).await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(error)) => Err(ReadError::internal(error)),
            Err(_) => Err(ReadError::busy(self.config.busy_after)),
        }
    }
}

/// The read API running on its own runtime.
pub struct HttpServer {
    runtime: Option<tokio::runtime::Runtime>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    served: Option<tokio::task::JoinHandle<()>>,
    grace: Duration,
}

/// Starts the read API on `listener` (from [`bind`]) on a runtime of its own.
pub fn start(listener: std::net::TcpListener, api: Arc<Api>) -> std::io::Result<HttpServer> {
    let threads = api.config.worker_threads.max(1);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads)
        .max_blocking_threads(api.config.max_reads.max(1) + 2)
        .thread_name("tensorquill-http")
        .enable_all()
        .build()?;
    listener.set_nonblocking(true)?;
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let grace = api.config.shutdown_grace;
    let served = runtime.spawn(async move {
        let listener = match TcpListener::from_std(listener) {
            Ok(listener) => listener,
            Err(error) => {
                eprintln!("tensorquill-server: the read API cannot listen: {error}");
                return;
            }
        };
        if let Err(error) = serve(listener, api, async {
            let _ = stopped.await;
        })
        .await
        {
            eprintln!("tensorquill-server: the read API stopped: {error}");
        }
    });
    Ok(HttpServer {
        runtime: Some(runtime),
        stop: Some(stop),
        served: Some(served),
        grace,
    })
}

impl HttpServer {
    /// Stops taking connections, lets the requests in progress finish for at most the grace
    /// (`HttpConfig::shutdown_grace`), then drops every connection that is left and the runtime. True when
    /// every connection ended within the grace.
    pub async fn stop(mut self) -> bool {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        let ended = match self.served.take() {
            Some(served) => tokio::time::timeout(self.grace, served).await.is_ok(),
            None => true,
        };
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
        ended
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// Serves the read API on `listener` until `shutdown` resolves, then waits for the connections in
/// progress (a caller bounds the wait: [`HttpServer::stop`]). On the runtime it is polled on.
pub async fn serve(
    listener: TcpListener,
    api: Arc<Api>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let limited = Limited {
        listener,
        open: Arc::new(Semaphore::new(api.config.max_connections.max(1))),
        timeouts: Timeouts {
            header: api.config.header_read_timeout,
            idle: api.config.idle_timeout,
            write: api.config.write_timeout,
        },
    };
    let app = Router::new().fallback(handle).with_state(api);
    axum::serve(limited, app).with_graceful_shutdown(shutdown).await
}

#[derive(Clone, Copy, Debug)]
struct Timeouts {
    header: Duration,
    idle: Duration,
    write: Duration,
}

/// The listener with a cap on open connections: past it a connection is answered `503 busy` and closed at
/// once, so it holds no descriptor and the backlog does not fill.
struct Limited {
    listener: TcpListener,
    open: Arc<Semaphore>,
    timeouts: Timeouts,
}

/// What a connection past the cap is told, whatever it asked.
fn refusal() -> Vec<u8> {
    let body = ReadError::busy(Duration::ZERO).body().replace(
        "every read was in use for 0.0 s",
        "every connection of the read API is in use",
    );
    let mut head = format!(
        "HTTP/1.1 503 Service Unavailable\r\ncontent-type: application/json\r\nretry-after: 1\r\nconnection: close\r\ncontent-length: {}\r\n",
        body.len()
    );
    for (name, value) in FRAME_HEADERS {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend(body.into_bytes());
    bytes
}

impl axum::serve::Listener for Limited {
    type Io = TimedIo;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let (stream, address) = match self.listener.accept().await {
                Ok(accepted) => accepted,
                Err(error) => {
                    // Out of descriptors, or the peer gone before it was taken: wait a moment, as axum's own
                    // listener does, so the loop does not spin.
                    let _ = error;
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            };
            match Arc::clone(&self.open).try_acquire_owned() {
                Ok(permit) => {
                    let _ = stream.set_nodelay(true);
                    return (TimedIo::new(stream, permit, self.timeouts), address);
                }
                Err(_) => {
                    // Written without waiting: a client that does not read gets the close alone.
                    let _ = stream.try_write(&refusal());
                    drop(stream);
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// Where a connection is between requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for a request: since when, and since when its first byte came (none before it).
    Waiting { started: Option<Instant> },
    /// A request's head was read; `answered` once a byte of the answer was written.
    Serving { answered: bool },
}

/// A connection's stream with the read API's timeouts (the module's notes), and the connection's permit,
/// given back when the connection is dropped.
pub struct TimedIo {
    stream: TcpStream,
    _open: OwnedSemaphorePermit,
    timeouts: Timeouts,
    phase: Phase,
    /// The last byte read or written.
    active: Instant,
    /// How far the bytes read have come through a head's end, `\r\n\r\n`.
    matched: u8,
    read_timer: Option<Pin<Box<Sleep>>>,
    write_timer: Option<Pin<Box<Sleep>>>,
    write_waiting: Option<Instant>,
}

impl TimedIo {
    fn new(stream: TcpStream, open: OwnedSemaphorePermit, timeouts: Timeouts) -> Self {
        Self {
            stream,
            _open: open,
            timeouts,
            phase: Phase::Waiting { started: None },
            active: Instant::now(),
            matched: 0,
            read_timer: None,
            write_timer: None,
            write_waiting: None,
        }
    }

    fn read_deadline(&mut self) -> Option<Instant> {
        // hyper reads while it writes an answer, to see a close; a client that has stopped taking the
        // answer is the write timeout's, not the idle timeout's.
        if self.write_waiting.is_some() {
            return None;
        }
        if self.phase == (Phase::Serving { answered: true }) {
            self.phase = Phase::Waiting { started: None };
        }
        match self.phase {
            Phase::Waiting { started: None } => Some(self.active + self.timeouts.idle),
            Phase::Waiting { started: Some(started) } => Some(started + self.timeouts.header),
            Phase::Serving { .. } => None,
        }
    }

    fn take(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.active = Instant::now();
        for byte in bytes {
            if let Phase::Waiting { started: None } = self.phase {
                self.phase = Phase::Waiting {
                    started: Some(self.active),
                };
            }
            self.matched = match (self.matched, byte) {
                (0, b'\r') | (2, b'\r') => self.matched + 1,
                (1, b'\n') => 2,
                (3, b'\n') => 4,
                (_, b'\r') => 1,
                _ => 0,
            };
            if self.matched == 4 {
                self.matched = 0;
                if let Phase::Waiting { .. } = self.phase {
                    self.phase = Phase::Serving { answered: false };
                }
            }
        }
    }
}

fn timed_out(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::TimedOut, what.to_string())
}

/// Polls `timer` set to `deadline`: ready when the deadline has passed.
fn expired(timer: &mut Option<Pin<Box<Sleep>>>, deadline: Instant, cx: &mut Context<'_>) -> bool {
    if Instant::now() >= deadline {
        return true;
    }
    let timer = timer.get_or_insert_with(|| Box::pin(tokio::time::sleep_until(deadline)));
    if timer.deadline() != deadline {
        timer.as_mut().reset(deadline);
    }
    timer.as_mut().poll(cx).is_ready()
}

impl AsyncRead for TimedIo {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<std::io::Result<()>> {
        let this = &mut *self;
        let deadline = this.read_deadline();
        let before = buf.filled().len();
        match Pin::new(&mut this.stream).poll_read(cx, buf) {
            Poll::Ready(Ok(())) => {
                let read = buf.filled()[before..].to_vec();
                this.take(&read);
                Poll::Ready(Ok(()))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
            Poll::Pending => match deadline {
                Some(deadline) if expired(&mut this.read_timer, deadline, cx) => {
                    Poll::Ready(Err(timed_out("the read API's header or idle timeout")))
                }
                _ => Poll::Pending,
            },
        }
    }
}

impl TimedIo {
    fn wrote(&mut self, result: &Poll<std::io::Result<usize>>, cx: &mut Context<'_>) -> Option<std::io::Error> {
        match result {
            Poll::Ready(Ok(written)) if *written > 0 => {
                self.active = Instant::now();
                self.write_waiting = None;
                if let Phase::Serving { .. } = self.phase {
                    self.phase = Phase::Serving { answered: true };
                }
                None
            }
            Poll::Pending => {
                let since = *self.write_waiting.get_or_insert_with(Instant::now);
                expired(&mut self.write_timer, since + self.timeouts.write, cx)
                    .then(|| timed_out("the read API's write timeout"))
            }
            _ => None,
        }
    }
}

impl AsyncWrite for TimedIo {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<std::io::Result<usize>> {
        let this = &mut *self;
        let result = Pin::new(&mut this.stream).poll_write(cx, buf);
        match this.wrote(&result, cx) {
            Some(error) => Poll::Ready(Err(error)),
            None => result,
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let this = &mut *self;
        let result = Pin::new(&mut this.stream).poll_flush(cx);
        if result.is_pending() {
            let since = *this.write_waiting.get_or_insert_with(Instant::now);
            if expired(&mut this.write_timer, since + this.timeouts.write, cx) {
                return Poll::Ready(Err(timed_out("the read API's write timeout")));
            }
        }
        result
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let this = &mut *self;
        let result = Pin::new(&mut this.stream).poll_write_vectored(cx, bufs);
        match this.wrote(&result, cx) {
            Some(error) => Poll::Ready(Err(error)),
            None => result,
        }
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }
}

/// A body handed out in pieces, holding the read's permit until it is dropped: when the last piece has
/// been taken by the connection, or the connection is gone.
struct PermitBody {
    chunks: VecDeque<Bytes>,
    _permit: OwnedSemaphorePermit,
}

impl futures::Stream for PermitBody {
    type Item = Result<Bytes, std::convert::Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.chunks.pop_front().map(Ok))
    }
}

/// An answer: its status, its content type and its body, and the read's permit when it holds one.
struct Answer {
    status: u16,
    content_type: &'static str,
    body: String,
    permit: Option<OwnedSemaphorePermit>,
}

impl Answer {
    fn json(body: String) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body,
            permit: None,
        }
    }

    fn held(mut self, permit: OwnedSemaphorePermit) -> Self {
        self.permit = Some(permit);
        self
    }

    fn response(self) -> Response {
        let length = self.body.len();
        let body = match self.permit {
            Some(permit) => {
                let bytes = Bytes::from(self.body);
                let chunks = (0..bytes.len())
                    .step_by(BODY_CHUNK)
                    .map(|at| bytes.slice(at..(at + BODY_CHUNK).min(bytes.len())))
                    .collect();
                Body::from_stream(PermitBody {
                    chunks,
                    _permit: permit,
                })
            }
            None => Body::from(self.body),
        };
        Response::builder()
            .status(self.status)
            .header(header::CONTENT_TYPE, self.content_type)
            .header(header::CONTENT_LENGTH, length)
            .body(body)
            .unwrap_or_else(|_| Response::new(Body::empty()))
    }
}

async fn handle(State(api): State<Arc<Api>>, request: Request) -> Response {
    // The body is never read (every path is GET), and is not `Sync`: only the head is kept.
    let (request, _) = request.into_parts();
    let mut response = match answer(&api, &request).await {
        Ok(answer) => answer.response(),
        Err(error) => {
            // Section 2.5: the cause of an error is in the log, never in the body.
            if error.status >= 500 && error.code != "busy" {
                eprintln!("tensorquill-server: read API {}: {error}", request.uri.path());
            }
            error_response(&error)
        }
    };
    let headers = response.headers_mut();
    for (name, value) in FRAME_HEADERS {
        headers.insert(name, HeaderValue::from_static(value));
    }
    response
}

fn error_response(error: &ReadError) -> Response {
    let mut response = Answer {
        status: error.status,
        content_type: "application/json",
        body: error.body(),
        permit: None,
    }
    .response();
    if let Some(seconds) = error.retry_after {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(seconds));
    }
    if error.code == "method_not_allowed" {
        response
            .headers_mut()
            .insert(header::ALLOW, HeaderValue::from_static("GET, HEAD"));
    }
    response
}

/// The request's host, allowed (D23, Q23): the target's authority when the target is in absolute form
/// (RFC 9112, section 3.2.2), else the one `Host` header. None, several `Host` headers, or a host that
/// does not parse is `400 bad_request` (section 3.2); a host not allowed is `403 host_not_allowed`.
fn check_host(request: &Parts, names: &[String]) -> Result<(), ReadError> {
    let text = match request.uri.authority() {
        Some(authority) => authority.as_str().to_string(),
        None => {
            let mut hosts = request.headers.get_all(header::HOST).iter();
            let (Some(host), None) = (hosts.next(), hosts.next()) else {
                return Err(ReadError::new(400, "bad_request", "a request needs one Host header"));
            };
            host.to_str()
                .map_err(|_| ReadError::new(400, "bad_request", "the Host header is not text"))?
                .to_string()
        }
    };
    let name = host_name(&text)
        .ok_or_else(|| ReadError::new(400, "bad_request", format!("the host {text:?} does not parse")))?;
    if names.contains(&name) {
        return Ok(());
    }
    Err(ReadError::new(
        403,
        "host_not_allowed",
        format!("the host {text:?} is not one this server answers: localhost, 127.0.0.1, [::1], or a name given with --allow-host"),
    ))
}

/// An `Origin`, when the request has one, names an allowed host (Q24); `Origin: null` does not.
fn check_origin(headers: &HeaderMap, names: &[String]) -> Result<(), ReadError> {
    let mut origins = headers.get_all(header::ORIGIN).iter();
    let Some(origin) = origins.next() else {
        return Ok(());
    };
    let text = origin.to_str().unwrap_or("");
    let allowed = origins.next().is_none() && origin_name(text).is_some_and(|name| names.contains(&name));
    if allowed {
        return Ok(());
    }
    Err(ReadError::new(
        403,
        "origin_not_allowed",
        format!("Origin {text:?} is not a page this server answers"),
    ))
}

/// A path segment with its percent escapes decoded; none when they do not make UTF-8 text.
fn decode_segment(segment: &str) -> Option<String> {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'%' && at + 2 < bytes.len() {
            if let Ok(byte) = u8::from_str_radix(std::str::from_utf8(&bytes[at + 1..at + 3]).ok()?, 16) {
                out.push(byte);
                at += 3;
                continue;
            }
        }
        out.push(bytes[at]);
        at += 1;
    }
    String::from_utf8(out).ok()
}

/// `/healthz` (section 6.3): `200 ok` when the store answers within `store_retry` and still holds its
/// `store.json`, else `503 store_unavailable` with what was seen (the log has the store's own words).
async fn health(api: &Api) -> Result<Answer, ReadError> {
    let waited = api.config.store_retry;
    match tokio::time::timeout(waited, api.reader.probe()).await {
        Ok(Ok(())) => Ok(Answer {
            status: 200,
            content_type: "text/plain; charset=utf-8",
            body: "ok".into(),
            permit: None,
        }),
        Ok(Err(cause)) => {
            let mut error = ReadError::store(&cause);
            if cause.contains("has no store.json") {
                error.message = "the store's root holds no store.json: it was moved, deleted or wiped".into();
            } else {
                error.message = "the store refused the request; the server's log has the cause".into();
            }
            Err(error)
        }
        Err(_) => {
            let mut error = ReadError::store(format!("no answer within {:.0} s", waited.as_secs_f64()));
            error.message = format!(
                "the store gave no answer within {:.0} s (--store-retry-seconds)",
                waited.as_secs_f64()
            );
            Err(error)
        }
    }
}

async fn answer(api: &Api, request: &Parts) -> Result<Answer, ReadError> {
    if request.method != Method::GET && request.method != Method::HEAD {
        return Err(ReadError::new(
            405,
            "method_not_allowed",
            format!("{} is not served: every path of the read API is GET", request.method),
        ));
    }
    let path = request.uri.path();
    if path == "/healthz" {
        return health(api).await;
    }
    check_host(request, &api.names)?;
    check_origin(&request.headers, &api.names)?;
    let query = Query::parse(request.uri.query());
    let not_found = || ReadError::not_found("the read API has no such path");
    let segments: Vec<String> = path
        .strip_prefix('/')
        .unwrap_or(path)
        .split('/')
        .map(decode_segment)
        .collect::<Option<_>>()
        .ok_or_else(not_found)?;
    let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
    match segments.as_slice() {
        ["v1", "status"] => {
            query.only(&[])?;
            Ok(Answer::json(
                Json::obj()
                    .with("version", env!("CARGO_PKG_VERSION"))
                    .with("protocol", api.config.protocol)
                    .with("read_api", READ_API)
                    .with("store_id", api.config.store_id.clone())
                    .with("catalog", api.index.catalog())
                    .text(),
            ))
        }
        ["v1", "runs"] => {
            query.only(&["project", "state", "limit", "page_token"])?;
            let runs = RunsQuery {
                project: query.get("project").map(str::to_string),
                state: query.get("state").map(str::to_string),
                limit: query.int("limit", Some(100), 1, 1000)?.unwrap_or(100) as usize,
                page_token: query.get("page_token").map(str::to_string),
            };
            runs.cursor()?;
            let permit = api.permit().await?;
            let page = match api.index.runs_page(&runs).await? {
                Some(page) => page,
                None => api.reader.runs_page(&runs).await?,
            };
            let mut body = Json::obj().with("runs", Json::Arr(page.items));
            if let Some(token) = page.next_page_token {
                body.push("next_page_token", token);
            }
            Ok(Answer::json(body.text()).held(permit))
        }
        ["v1", "runs", run_id, rest @ ..] => {
            if !possible_run_id(run_id) {
                return Err(ReadError::run_not_found(run_id));
            }
            let permit = api.permit().await?;
            Ok(run_path(api, run_id, rest, &query).await?.held(permit))
        }
        _ => Err(not_found()),
    }
}

async fn run_path(api: &Api, run_id: &str, rest: &[&str], query: &Query) -> Result<Answer, ReadError> {
    let reader = &api.reader;
    let found = |json: Option<Json>| json.map(|json| Answer::json(json.text()));
    match rest {
        [] => {
            query.only(&[])?;
            if let Some(answer) = found(api.index.run(run_id).await?) {
                return Ok(answer);
            }
            found(reader.run_json(run_id).await?).ok_or_else(|| ReadError::run_not_found(run_id))
        }
        ["ranks"] => {
            query.only(&["limit", "page_token"])?;
            let limit = query.int("limit", Some(1000), 1, 10_000)?.unwrap_or(1000) as usize;
            let after = ranks_token(run_id, query.get("page_token"))?;
            if let Some(answer) = found(api.index.ranks_page(run_id, limit, after).await?) {
                return Ok(answer);
            }
            found(reader.ranks_json(run_id, limit, after).await?).ok_or_else(|| ReadError::run_not_found(run_id))
        }
        ["status"] => {
            query.only(&[])?;
            if reader.run_folders(run_id).await?.is_none() {
                return Err(ReadError::run_not_found(run_id));
            }
            Ok(Answer::json(reader.status_text(run_id).await?))
        }
        ["incidents"] => {
            query.only(&[])?;
            if let Some(answer) = found(api.index.incidents(run_id).await?) {
                return Ok(answer);
            }
            found(reader.incidents_json(run_id).await?).ok_or_else(|| ReadError::run_not_found(run_id))
        }
        ["ranks", rank, what @ ("report" | "series" | "rows")] => {
            let rank = parse_rank(rank)?;
            if *what == "report" {
                query.only(&[])?;
                if let Some(answer) = found(api.index.report(run_id, rank).await?) {
                    return Ok(answer);
                }
            }
            if reader.run_folders(run_id).await?.is_none() {
                return Err(ReadError::run_not_found(run_id));
            }
            if !reader.has_rank(run_id, rank).await? {
                return Err(ReadError::rank_not_found(run_id, rank));
            }
            match *what {
                "report" => found(reader.report_json(run_id, rank).await?).ok_or_else(|| {
                    ReadError::not_found(format!("rank {rank} of run {run_id:?} has no incidents.json yet"))
                }),
                "series" => {
                    let series = SeriesQuery::parse(query)?;
                    Ok(Answer::json(
                        reader.series(run_id, rank, &series, api.held(run_id, rank)).await?,
                    ))
                }
                _ => {
                    let rows = RowsQuery::parse(query)?;
                    Ok(Answer::json(
                        reader.rows(run_id, rank, &rows, api.held(run_id, rank)).await?,
                    ))
                }
            }
        }
        _ => Err(ReadError::not_found(
            "the read API has no such path under /v1/runs/{run_id}",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_loopback_address_is_taken() {
        for good in ["127.0.0.1:0", "127.0.0.2:50052", "[::1]:50052"] {
            assert!(check_loopback(&good.parse().unwrap()).is_ok(), "{good}");
        }
        for bad in [
            "0.0.0.0:50052",
            "192.168.1.5:50052",
            "[::]:50052",
            "[::ffff:127.0.0.1]:50052",
        ] {
            let refused = check_loopback(&bad.parse().unwrap()).unwrap_err();
            assert!(refused.contains("loopback") && refused.contains(bad), "{refused}");
        }
    }

    #[test]
    fn the_start_lines_name_the_address_the_url_and_under_ssh_the_tunnel() {
        let none = |_: &str| None;
        assert_eq!(
            start_lines("127.0.0.1:50052".parse().unwrap(), none),
            ["tensorquill-server http on 127.0.0.1:50052", "http://127.0.0.1:50052"]
        );
        let tty = |key: &str| (key == "SSH_TTY").then(|| "/dev/pts/3".to_string());
        assert_eq!(
            start_lines("[::1]:50052".parse().unwrap(), tty)[2],
            "on your own machine: ssh -N -L 50052:[::1]:50052 <user>@<server>"
        );
        let empty = |key: &str| (key == "SSH_CONNECTION").then(String::new);
        assert_eq!(start_lines("127.0.0.1:1".parse().unwrap(), empty).len(), 2);
    }

    #[test]
    fn a_host_parses_with_a_numeric_port_or_none() {
        assert_eq!(host_name("LocalHost:8080").as_deref(), Some("localhost"));
        assert_eq!(host_name("[::1]:50052").as_deref(), Some("[::1]"));
        assert_eq!(host_name("localhost.:1").as_deref(), Some("localhost."));
        for bad in [
            "localhost:http",
            "localhost:",
            "",
            ":80",
            "[::1",
            "a:b:c",
            "user@localhost",
        ] {
            assert_eq!(host_name(bad), None, "{bad}");
        }
        assert_eq!(allow_host_name("Box.Lan").as_deref(), Ok("box.lan"));
        assert!(allow_host_name("box.lan:8080").is_err());
        assert!(allow_host_name("").is_err());
    }

    #[test]
    fn an_origin_is_judged_by_the_host_rule_with_no_normal_form() {
        assert_eq!(origin_name("http://localhost:3000").as_deref(), Some("localhost"));
        assert_eq!(origin_name("HTTP://LOCALHOST").as_deref(), Some("localhost"));
        assert_eq!(origin_name("http://[::1]:50052").as_deref(), Some("[::1]"));
        assert_eq!(origin_name("https://box.lan").as_deref(), Some("box.lan"));
        assert_eq!(origin_name("http://127.1").as_deref(), Some("127.1"));
        for bad in [
            "null",
            "file://",
            "ws://localhost",
            "not a url",
            "http://localhost/x",
            "http://",
            "http://localhost:x",
        ] {
            assert_eq!(origin_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_segment_is_percent_decoded() {
        assert_eq!(decode_segment("a%20b").as_deref(), Some("a b"));
        assert_eq!(decode_segment("100%").as_deref(), Some("100%"));
        assert_eq!(decode_segment("%zz").as_deref(), Some("%zz"));
        assert_eq!(decode_segment("%ff"), None);
    }
}
