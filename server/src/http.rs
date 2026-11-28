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
//! finished its head within `header_read_timeout` is closed; one whose client takes no byte of a body for
//! `write_timeout` is closed, and one that takes no byte for `reclaim_after` while it holds a share of the
//! bodies' budget that another request waits for is closed then (its answer cut). The phases come from
//! what the service sees (a request is in progress from its handler's call until its body has been
//! taken whole and the connection then flushed), never from timers on the bytes; each connection's own timer task closes it at its
//! deadline by shutting its socket, whoever is polling it, since axum 0.8.9's `serve` sets none of hyper's
//! timers and hyper is not a dependency of this crate.
//!
//! **Pipelined requests and a half-close.** Every request of this API is a `GET` with no body, so its head
//! ends at its blank line. The connection counts the heads it has read and the requests its handler has
//! begun, and a request ends when its body has been taken whole and the connection then flushed: a
//! client's end of input is passed on to hyper only when no request is in progress and every head read
//! has begun, so requests sent in one write and then a half-close are each answered whole before hyper
//! sees the end (on it hyper drops an answer still owed and the bytes it has not written). A request with
//! a body, which this API never takes, leaves its body's bytes read as a head begun: after its answer the
//! connection is closed at the header timeout rather than at the client's end.
//!
//! **Bounded memory.** A page of rows reserves its upper bound from the bodies' budget (`body_budget`)
//! before it reads anything: [`read::PAGE_BYTES`], at which a page is cut while it is built, and
//! [`PAGE_WRAPPER`] for the rest of its body. It then takes one of `max_reads` permits, builds its body,
//! shrinks its reservation to the body's size (taking the rest, while it still holds its permit, when one
//! row alone or the wrapper went past the bound), and only then gives the permit back; the reservation
//! travels in the body until the connection has taken it or is gone. A page that cannot reserve within
//! `busy_after` is `503 busy` having built nothing. Any other answer is built under a permit and, when
//! its body is larger than [`SMALL_BODY`], takes its size from the budget before the permit is given
//! back. So every body above `SMALL_BODY` is within the budget, and the bytes the read API holds are at
//! most (`memory_bound`):
//!
//! `body_budget + max_reads × (2 × PAGE_BYTES + PARTS_AT_ONCE × P + D) + max_connections × (SMALL_BODY + 2 × 408 KiB)`
//!
//! where `P` is the largest stored object a read reads (a part is read whole), `D` one decoded batch (256
//! rows of the columns read), `2 × PAGE_BYTES` the rows a page holds while it is built, `PARTS_AT_ONCE`
//! (8) the objects a series reads at once, and 408 KiB hyper's read and write buffers of a connection (its
//! default `max_buf_size`, 417,792 bytes). With the defaults, parts of 1 MiB and rows of 1 KiB:
//! 64 + 4 × (32 + 8 + 0.25) + 128 × 1.8 = 455 MiB. Not in it: a document read (a run, its ranks, a report,
//! the incidents) holds the documents it renders, which the store's own sizes bound; a series holds its
//! kept points and a logged scalar's scalar-only points (`read.rs`, `StoreReader::series`), and every
//! point of a store whose rows are out of step order.
//!
//! **Fairness, for one user on loopback.** The read API promises that no client keeps the others from
//! reading for long by not reading: a client that has taken no byte of its body for `reclaim_after`
//! (5 s) gives up its share of the budget as soon as another request waits for one (its answer is cut
//! and its connection closed), and one that takes no byte for `write_timeout` (30 s) is closed in any
//! case. It does not promise that every request is served at once: a request waits at most `busy_after`
//! (2 s) and is then `503 busy` with `Retry-After`, so one that comes in the first 3 s of another's stall
//! is refused and is served when it asks again. With the defaults three pages of rows are built or held at
//! once (each reserves about 16 MiB of the 64 MiB); a page whose body turns out small gives its reservation
//! back once built.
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
use tokio::time::Instant;

use crate::read::{
    parse_rank, possible_run_id, ranks_token, Held, HeldRows, Index, Json, NoIndex, Query, ReadError, RowsQuery,
    RunsQuery, SeriesQuery, StoreReader, PAGE_BYTES, READ_API,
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

/// A body at most this long never waits for the bodies' budget: listings, statuses, reports, errors.
pub const SMALL_BODY: usize = 1024 * 1024;

/// What a page of rows reserves beyond [`PAGE_BYTES`] for the rest of its body: its brackets, its token
/// (which names the attempts it has seen) and `stored_through` and `held`.
pub const PAGE_WRAPPER: usize = 64 * 1024;

/// hyper's read and write buffers of one connection at most: its default `max_buf_size` (hyper 1.12,
/// `DEFAULT_MAX_BUFFER_SIZE`, 417,792 bytes) each.
pub const CONNECTION_BUFFERS: usize = 2 * 417_792;

/// The module's bound on the bytes the read API holds (its doc gives the terms): `largest_object` is the
/// largest stored object a read reads, a part being read whole, and `decoded_batch` one decoded batch of
/// the columns read (256 rows).
pub fn memory_bound(config: &HttpConfig, largest_object: usize, decoded_batch: usize) -> usize {
    config.body_budget
        + config.max_reads.max(1) * (2 * PAGE_BYTES + crate::read::PARTS_AT_ONCE * largest_object + decoded_batch)
        + config.max_connections.max(1) * (SMALL_BODY + CONNECTION_BUFFERS)
}

/// The read API's settings, with their defaults. None of the durations or counts was measured beyond the
/// tests and the figures of the round two report; they are first choices.
#[derive(Clone, Debug)]
pub struct HttpConfig {
    /// Where it listens: `--http-listen`. Loopback only in 0.1.0 (`check_loopback`).
    pub listen: SocketAddr,
    /// The names `--allow-host` adds to [`ALLOWED_HOSTS`], each as `allow_host_name` gives it.
    pub allow_hosts: Vec<String>,
    /// How many reads of the store run at once, each from its first store request until its body is
    /// built and its share of the budget taken (not written). A request past them waits for one, at most
    /// `busy_after`, and is then `503 busy`. 4.
    pub max_reads: usize,
    /// The bytes of large bodies (above [`SMALL_BODY`]) being built or written at once: a page of rows
    /// reserves its upper bound before it reads, any other large body takes its size once built; each
    /// waits at most `busy_after`, and is then `503 busy`. 64 MiB: three pages being built or written.
    pub body_budget: usize,
    /// A connection that holds a share of the budget and has taken no byte of its body for this long is
    /// closed, its answer cut, once another request waits for the budget. 5 s.
    pub reclaim_after: Duration,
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
            body_budget: 64 * 1024 * 1024,
            reclaim_after: Duration::from_secs(5),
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
    bodies: Arc<Semaphore>,
    /// The requests waiting for the bodies' budget, which every connection's timer watches (`reclaim_after`).
    waiting: tokio::sync::watch::Sender<usize>,
}

/// One request counted among those waiting for the budget while it lives.
struct Waiting<'a>(&'a tokio::sync::watch::Sender<usize>);

impl<'a> Waiting<'a> {
    fn new(waiting: &'a tokio::sync::watch::Sender<usize>) -> Self {
        waiting.send_modify(|count| *count += 1);
        Self(waiting)
    }
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.send_modify(|count| *count = count.saturating_sub(1));
    }
}

impl Api {
    /// The read API over `store` at `root`, answering from the store alone (section 2.6) and with
    /// `held: null` (section 4) until [`Api::with_index`] and [`Api::with_held`] are given.
    pub fn new(config: HttpConfig, store: Arc<dyn ObjectStore>, root: Path) -> Self {
        let mut names: Vec<String> = ALLOWED_HOSTS.iter().map(|name| name.to_string()).collect();
        names.extend(config.allow_hosts.iter().map(|name| name.to_ascii_lowercase()));
        Self {
            reads: Arc::new(Semaphore::new(config.max_reads.max(1))),
            bodies: Arc::new(Semaphore::new(config.body_budget.clamp(1, u32::MAX as usize))),
            waiting: tokio::sync::watch::channel(0).0,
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

    /// A share of the bodies' budget: `bytes` (at most the whole budget), waited for at most `within`, the
    /// request counted among those waiting meanwhile; `503 busy` past it.
    async fn take_budget(&self, bytes: usize, within: Duration) -> Result<OwnedSemaphorePermit, ReadError> {
        let share = self.share(bytes);
        if let Ok(budget) = Arc::clone(&self.bodies).try_acquire_many_owned(share as u32) {
            return Ok(budget);
        }
        let _waiting = Waiting::new(&self.waiting);
        match tokio::time::timeout(within, Arc::clone(&self.bodies).acquire_many_owned(share as u32)).await {
            Ok(Ok(budget)) => Ok(budget),
            Ok(Err(error)) => Err(ReadError::internal(error)),
            Err(_) => Err(ReadError::busy(self.config.busy_after)),
        }
    }

    fn share(&self, bytes: usize) -> usize {
        bytes.clamp(1, self.config.body_budget.clamp(1, u32::MAX as usize))
    }

    /// Builds an answer (the module's "Bounded memory"). A read whose body may be larger than
    /// [`SMALL_BODY`] gives its upper bound as `reserve` (a page of rows): that much of the bodies'
    /// budget is reserved before anything is read, or the read is `503 busy` within `busy_after` having
    /// built nothing. The body is built under one of the `max_reads` permits; a body larger than
    /// `SMALL_BODY` then holds exactly its size of the budget (the reservation shrunk, or the rest taken
    /// while the permit is still held), and only then is the permit given back.
    async fn read(
        &self,
        reserve: usize,
        build: impl Future<Output = Result<Answer, ReadError>>,
    ) -> Result<Answer, ReadError> {
        let began = Instant::now();
        let left = || self.config.busy_after.saturating_sub(began.elapsed());
        let mut held = match reserve > SMALL_BODY {
            true => Some(self.take_budget(reserve, self.config.busy_after).await?),
            false => None,
        };
        let permit = match tokio::time::timeout(left(), Arc::clone(&self.reads).acquire_owned()).await {
            Ok(Ok(permit)) => permit,
            Ok(Err(error)) => return Err(ReadError::internal(error)),
            Err(_) => return Err(ReadError::busy(self.config.busy_after)),
        };
        let mut answer = build.await?;
        if answer.body.len() > SMALL_BODY {
            let need = self.share(answer.body.len());
            let have = held.as_ref().map_or(0, OwnedSemaphorePermit::num_permits);
            if have > need {
                if let Some(budget) = held.as_mut() {
                    drop(budget.split(have - need));
                }
            } else if have < need {
                let more = self.take_budget(need - have, self.config.busy_after).await?;
                match held.as_mut() {
                    Some(budget) => budget.merge(more),
                    None => held = Some(more),
                }
            }
            answer.budget = held;
        } else {
            drop(held);
        }
        drop(permit);
        Ok(answer)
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
        refusing: Arc::new(Semaphore::new(REFUSALS_AT_ONCE)),
        timeouts: Timeouts {
            header: api.config.header_read_timeout,
            idle: api.config.idle_timeout,
            write: api.config.write_timeout,
            reclaim: api.config.reclaim_after,
        },
        waiting: api.waiting.subscribe(),
    };
    let app = Router::new().fallback(handle).with_state(api);
    axum::serve(limited, app.into_make_service_with_connect_info::<Connection>())
        .with_graceful_shutdown(shutdown)
        .await
}

#[derive(Clone, Copy, Debug)]
struct Timeouts {
    header: Duration,
    idle: Duration,
    write: Duration,
    reclaim: Duration,
}

/// Connections past the cap answered `503 busy` at once; past these too, a connection is closed unanswered.
const REFUSALS_AT_ONCE: usize = 32;

/// How long a connection past the cap is given to send its request head before it is told `503 busy`.
const REFUSAL_READ: Duration = Duration::from_millis(300);

/// The listener with a cap on open connections. A connection past it is answered `503 busy` by a small
/// task of its own: its request head is read and dropped (at most 16 KiB, for at most 300 ms), the answer
/// written, the write side shut, then the connection closed, so the client reads the answer rather than a
/// reset. At most 32 such tasks run at once; past them a connection is closed unanswered.
struct Limited {
    listener: TcpListener,
    open: Arc<Semaphore>,
    refusing: Arc<Semaphore>,
    timeouts: Timeouts,
    waiting: tokio::sync::watch::Receiver<usize>,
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

/// Answers a connection past the cap: its head read and dropped, `503 busy`, its write side shut.
async fn refuse(mut stream: TcpStream) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut seen = Vec::new();
    let _ = tokio::time::timeout(REFUSAL_READ, async {
        let mut buf = [0u8; 4096];
        while seen.len() < 16 * 1024 {
            match stream.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(read) => seen.extend_from_slice(&buf[..read]),
            }
            if seen.windows(4).any(|w| w == b"\r\n\r\n") || seen.windows(2).any(|w| w == b"\n\n") {
                break;
            }
        }
    })
    .await;
    let _ = tokio::time::timeout(REFUSAL_READ, async {
        let _ = stream.write_all(&refusal()).await;
        let _ = stream.shutdown().await;
        // What the client sends before it reads the answer is taken, so the close is not a reset.
        let mut buf = [0u8; 4096];
        while let Ok(read) = stream.read(&mut buf).await {
            if read == 0 {
                break;
            }
        }
    })
    .await;
}

impl axum::serve::Listener for Limited {
    type Io = TimedIo;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let (stream, address) = match self.listener.accept().await {
                Ok(accepted) => accepted,
                Err(_) => {
                    // Out of descriptors, or the peer gone before it was taken: wait a moment, as axum's own
                    // listener does, so the loop does not spin.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            };
            match Arc::clone(&self.open).try_acquire_owned() {
                Ok(permit) => {
                    let _ = stream.set_nodelay(true);
                    return (
                        TimedIo::new(stream, permit, self.timeouts, self.waiting.clone()),
                        address,
                    );
                }
                Err(_) => {
                    if let Ok(refusing) = Arc::clone(&self.refusing).try_acquire_owned() {
                        tokio::spawn(async move {
                            refuse(stream).await;
                            drop(refusing);
                        });
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// What a connection's stream, its timer and the service share. The phases come from what the service
/// sees, never from the bytes: a request is in progress from when the handler is called until its answer's
/// body has been taken whole by hyper and the connection then flushed; with none in progress the connection is idle, and its first
/// byte read since starts a request head.
struct Shared {
    timeouts: Timeouts,
    /// How many requests wait for the bodies' budget (`Api::waiting`).
    waiting: tokio::sync::watch::Receiver<usize>,
    state: std::sync::Mutex<ConnState>,
    changed: tokio::sync::Notify,
    #[cfg(unix)]
    fd: std::os::fd::RawFd,
}

struct ConnState {
    /// Requests whose answer has not been written to the socket yet (taken whole and flushed).
    in_flight: usize,
    /// When the connection last became idle: at its accept, and at each answer's end.
    idle_since: Instant,
    /// The first byte read since it became idle: a request head has started.
    head_since: Option<Instant>,
    /// Request heads read whole (each ends at its blank line), and requests the handler has begun: a head
    /// read and not begun is a request hyper holds and has not yet handed to the service.
    heads_read: u64,
    heads_begun: u64,
    /// A head has begun (a byte other than CR or LF) and its blank line is not read yet, and the line
    /// ends counted since its last other byte.
    in_head: bool,
    line_ends: u8,
    /// Bodies on this connection that hold a share of the bodies' budget.
    holds_budget: usize,
    /// Answers whose body hyper has taken whole and whose last bytes may still be in hyper's write buffer:
    /// each ends its request at the connection's next flush (`Shared::flushed`), so the client's end of
    /// input is not passed on while hyper holds bytes of an answer (on it hyper drops what it holds).
    taken: usize,
    /// Since when a write has waited for the client to take bytes.
    write_waiting: Option<Instant>,
    /// The client closed its side while a request was in progress: told to hyper once it is answered.
    eof_held: bool,
    /// A timer ran out: every read and write fails from now on.
    expired: bool,
    /// The stream is dropped (its descriptor closed or about to be).
    closed: bool,
    read_waker: Option<std::task::Waker>,
}

impl ConnState {
    /// A request is owed that the service has not begun: a head read whole and not begun, or one begun.
    fn head_owed(&self) -> bool {
        self.in_head || self.heads_read > self.heads_begun
    }

    /// Counts the heads that end in `bytes` (at a blank line: two line ends with only CRs between them,
    /// after a byte that is neither). Line ends before a head are passed over, as hyper passes them over.
    fn count_heads(&mut self, bytes: &[u8]) {
        for byte in bytes {
            match byte {
                b'\n' if self.in_head => {
                    self.line_ends += 1;
                    if self.line_ends == 2 {
                        self.heads_read += 1;
                        self.in_head = false;
                        self.line_ends = 0;
                    }
                }
                b'\n' | b'\r' => {}
                _ => {
                    self.in_head = true;
                    self.line_ends = 0;
                }
            }
        }
    }
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, ConnState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// When the connection is closed if nothing changes: the idle timeout from its last answer, the header
    /// timeout from a head's first byte, the write timeout from a write that waits, or the reclaim timeout
    /// from it when the connection holds a share of the budget and `waiting` requests want one; none while
    /// a request is being answered and its answer is not stuck.
    fn deadline(&self, state: &ConnState, waiting: usize) -> Option<Instant> {
        if state.closed || state.expired {
            return None;
        }
        if let Some(since) = state.write_waiting {
            let mut due = since + self.timeouts.write;
            if state.holds_budget > 0 && waiting > 0 {
                due = due.min(since + self.timeouts.reclaim);
            }
            return Some(due);
        }
        if state.in_flight > 0 {
            return None;
        }
        Some(match state.head_since {
            Some(since) => since + self.timeouts.header,
            None => state.idle_since + self.timeouts.idle,
        })
    }

    /// A request has reached the service.
    fn begin(&self) {
        let mut state = self.lock();
        state.in_flight += 1;
        state.heads_begun += 1;
        state.head_since = None;
        drop(state);
        self.changed.notify_one();
    }

    /// A request's body has been taken whole by hyper (or dropped with the connection): its request ends
    /// at the next flush.
    fn taken(&self) {
        self.lock().taken += 1;
    }

    /// The connection was flushed: every body taken before has been written to the socket.
    fn flushed(&self) {
        let taken = std::mem::take(&mut self.lock().taken);
        for _ in 0..taken {
            self.end();
        }
    }

    /// A request's answer has been written to the socket (or dropped with the connection).
    fn end(&self) {
        let mut state = self.lock();
        state.in_flight = state.in_flight.saturating_sub(1);
        if state.in_flight == 0 {
            let now = Instant::now();
            state.idle_since = now;
            // A pipelined head already read starts its header timeout now.
            state.head_since = state.head_owed().then_some(now);
        }
        let waker = state.read_waker.take();
        drop(state);
        self.changed.notify_one();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Closes the connection when its deadline passed: reads and writes fail, and on Unix the socket is
    /// shut both ways, so the client sees the close even when hyper is not reading.
    fn expire(&self) {
        let mut state = self.lock();
        if state.closed || state.expired {
            return;
        }
        state.expired = true;
        #[cfg(unix)]
        // SAFETY: the descriptor is the connection's own and still open: `closed` is set, under this lock,
        // before the stream that owns it is dropped.
        unsafe {
            libc::shutdown(self.fd, libc::SHUT_RDWR);
        }
        let waker = state.read_waker.take();
        drop(state);
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// The connection's own timer: it sleeps to the deadline and closes the connection then, whoever is
/// polling it. It ends with the connection.
async fn watch(shared: Arc<Shared>) {
    let mut waiting = shared.waiting.clone();
    let mut waiting_open = true;
    loop {
        let deadline = {
            let state = shared.lock();
            if state.closed || state.expired {
                return;
            }
            shared.deadline(&state, *waiting.borrow_and_update())
        };
        let sleep = async {
            match deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = sleep => {
                let state = shared.lock();
                let now_due = shared.deadline(&state, *waiting.borrow()).is_some_and(|due| due <= Instant::now());
                drop(state);
                if now_due {
                    shared.expire();
                    return;
                }
            }
            _ = shared.changed.notified() => {}
            changed = waiting.changed(), if waiting_open => waiting_open = changed.is_ok(),
        }
    }
}

/// The connection as the handler sees it (axum's `ConnectInfo`).
#[derive(Clone)]
pub struct Connection(Arc<Shared>);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, Limited>> for Connection {
    fn connect_info(stream: axum::serve::IncomingStream<'_, Limited>) -> Self {
        Connection(Arc::clone(&stream.io().shared))
    }
}

/// A connection's stream, with its permit (given back when the connection is dropped) and what it
/// shares with its timer and the service.
pub struct TimedIo {
    stream: TcpStream,
    _open: OwnedSemaphorePermit,
    shared: Arc<Shared>,
}

impl TimedIo {
    fn new(
        stream: TcpStream,
        open: OwnedSemaphorePermit,
        timeouts: Timeouts,
        waiting: tokio::sync::watch::Receiver<usize>,
    ) -> Self {
        let shared = Arc::new(Shared {
            timeouts,
            waiting,
            #[cfg(unix)]
            fd: std::os::fd::AsRawFd::as_raw_fd(&stream),
            state: std::sync::Mutex::new(ConnState {
                in_flight: 0,
                idle_since: Instant::now(),
                head_since: None,
                heads_read: 0,
                heads_begun: 0,
                in_head: false,
                line_ends: 0,
                holds_budget: 0,
                taken: 0,
                write_waiting: None,
                eof_held: false,
                expired: false,
                closed: false,
                read_waker: None,
            }),
            changed: tokio::sync::Notify::new(),
        });
        tokio::spawn(watch(Arc::clone(&shared)));
        Self {
            stream,
            _open: open,
            shared,
        }
    }
}

impl Drop for TimedIo {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.changed.notify_one();
    }
}

fn timed_out() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::TimedOut,
        "the read API's idle, header or write timeout",
    )
}

impl AsyncRead for TimedIo {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<std::io::Result<()>> {
        let this = &mut *self;
        {
            let mut state = this.shared.lock();
            if state.expired {
                return Poll::Ready(Err(timed_out()));
            }
            if state.eof_held {
                if state.in_flight == 0 && !state.head_owed() {
                    return Poll::Ready(Ok(()));
                }
                state.read_waker = Some(cx.waker().clone());
                return Poll::Pending;
            }
        }
        let before = buf.filled().len();
        match Pin::new(&mut this.stream).poll_read(cx, buf) {
            Poll::Ready(Ok(())) => {
                let read = buf.filled().len() - before;
                let mut state = this.shared.lock();
                if read == 0 {
                    // The client closed its side. With a request in progress, or a head read that the
                    // service has not begun (pipelined, or in hyper's buffer), hyper is told once every
                    // answer owed is written (hyper's own rule would drop the answer).
                    if state.in_flight > 0 || state.head_owed() {
                        state.eof_held = true;
                        state.read_waker = Some(cx.waker().clone());
                        drop(state);
                        this.shared.changed.notify_one();
                        return Poll::Pending;
                    }
                } else {
                    state.count_heads(&buf.filled()[before..]);
                    if state.in_flight == 0 && state.head_since.is_none() {
                        state.head_since = Some(Instant::now());
                        drop(state);
                        this.shared.changed.notify_one();
                    }
                }
                Poll::Ready(Ok(()))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
            Poll::Pending => {
                this.shared.lock().read_waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

impl TimedIo {
    fn wrote<T>(&self, result: &Poll<std::io::Result<T>>, progressed: bool) {
        let mut state = self.shared.lock();
        let before = state.write_waiting;
        match result {
            Poll::Ready(Ok(_)) if progressed => state.write_waiting = None,
            Poll::Pending => {
                state.write_waiting.get_or_insert_with(Instant::now);
            }
            _ => {}
        }
        let changed = before != state.write_waiting;
        drop(state);
        if changed {
            self.shared.changed.notify_one();
        }
    }

    fn check(&self) -> Option<std::io::Error> {
        self.shared.lock().expired.then(timed_out)
    }
}

impl AsyncWrite for TimedIo {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<std::io::Result<usize>> {
        if let Some(error) = self.check() {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_write(cx, buf);
        let progressed = matches!(result, Poll::Ready(Ok(written)) if written > 0);
        self.wrote(&result, progressed);
        result
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        if let Some(error) = self.check() {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_flush(cx);
        self.wrote(&result, true);
        if let Poll::Ready(Ok(())) = result {
            self.shared.flushed();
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
        if let Some(error) = self.check() {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_write_vectored(cx, bufs);
        let progressed = matches!(result, Poll::Ready(Ok(written)) if written > 0);
        self.wrote(&result, progressed);
        result
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }
}

/// A body handed out in pieces. It holds the request's place on its connection and, for a large body, its
/// share of the bodies' budget, both given up when it is dropped: when hyper has taken its last piece, or
/// the connection is gone. The budget is given back then; the request ends at the connection's next
/// flush (`Shared::taken`), which makes the connection idle.
struct HeldBody {
    chunks: VecDeque<Bytes>,
    _budget: Option<OwnedSemaphorePermit>,
    _request: Option<InFlight>,
}

impl Drop for HeldBody {
    fn drop(&mut self) {
        if let (Some(_), Some(request)) = (&self._budget, &self._request) {
            let mut state = request.0.lock();
            state.holds_budget = state.holds_budget.saturating_sub(1);
            drop(state);
            request.0.changed.notify_one();
        }
    }
}

impl futures::Stream for HeldBody {
    type Item = Result<Bytes, std::convert::Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.chunks.pop_front().map(Ok))
    }
}

/// A request in progress on its connection; when dropped (with its body), it ends at the next flush.
struct InFlight(Arc<Shared>);

impl InFlight {
    fn begin(connection: &Connection) -> Self {
        connection.0.begin();
        Self(Arc::clone(&connection.0))
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.taken();
    }
}

/// An answer: its status, its content type and its body, and its share of the bodies' budget when it is
/// large.
struct Answer {
    status: u16,
    content_type: &'static str,
    body: String,
    budget: Option<OwnedSemaphorePermit>,
}

impl Answer {
    fn json(body: String) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body,
            budget: None,
        }
    }

    fn response(self, request: Option<InFlight>) -> Response {
        let length = self.body.len();
        let bytes = Bytes::from(self.body);
        let chunks = (0..bytes.len())
            .step_by(BODY_CHUNK)
            .map(|at| bytes.slice(at..(at + BODY_CHUNK).min(bytes.len())))
            .collect();
        if let (Some(_), Some(request)) = (&self.budget, &request) {
            request.0.lock().holds_budget += 1;
            request.0.changed.notify_one();
        }
        let body = Body::from_stream(HeldBody {
            chunks,
            _budget: self.budget,
            _request: request,
        });
        Response::builder()
            .status(self.status)
            .header(header::CONTENT_TYPE, self.content_type)
            .header(header::CONTENT_LENGTH, length)
            .body(body)
            .unwrap_or_else(|_| Response::new(Body::empty()))
    }
}

async fn handle(
    State(api): State<Arc<Api>>,
    axum::extract::ConnectInfo(connection): axum::extract::ConnectInfo<Connection>,
    request: Request,
) -> Response {
    let in_flight = InFlight::begin(&connection);
    // The body is never read (every path is GET), and is not `Sync`: only the head is kept.
    let (request, _) = request.into_parts();
    let mut response = match answer(&api, &request).await {
        Ok(answer) => answer.response(Some(in_flight)),
        Err(error) => {
            // Section 2.5: the cause of an error is in the log, never in the body.
            if error.status >= 500 && error.code != "busy" {
                eprintln!("tensorquill-server: read API {}: {error}", request.uri.path());
            }
            error_response(&error, Some(in_flight))
        }
    };
    let headers = response.headers_mut();
    for (name, value) in FRAME_HEADERS {
        headers.insert(name, HeaderValue::from_static(value));
    }
    response
}

fn error_response(error: &ReadError, request: Option<InFlight>) -> Response {
    let mut response = Answer {
        status: error.status,
        content_type: "application/json",
        body: error.body(),
        budget: None,
    }
    .response(request);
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
            budget: None,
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
            api.read(0, async {
                let page = match api.index.runs_page(&runs).await? {
                    Some(page) => page,
                    None => api.reader.runs_page(&runs).await?,
                };
                let mut body = Json::obj().with("runs", Json::Arr(page.items));
                if let Some(token) = page.next_page_token {
                    body.push("next_page_token", token);
                }
                Ok(Answer::json(body.text()))
            })
            .await
        }
        ["v1", "runs", run_id, rest @ ..] => {
            if !possible_run_id(run_id) {
                return Err(ReadError::run_not_found(run_id));
            }
            // A page of rows reserves its upper bound before it reads (the module's "Bounded memory").
            let reserve = match rest {
                ["ranks", _, "rows"] => PAGE_BYTES + PAGE_WRAPPER,
                _ => 0,
            };
            api.read(reserve, run_path(api, run_id, rest, &query)).await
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
