//! The read API over HTTP (`WAVE_AN_CONTRACT.md` sections 2.1, 2.2, 2.5, 6.2.1 and 6.3): one listener
//! beside Flight's, on loopback only in 0.1.0, serving `GET` with JSON bodies from `read.rs`.
//!
//! **Its own runtime.** The read API runs on a Tokio runtime of its own (`HttpConfig::worker_threads`
//! workers, and a blocking pool for the store's files, the catalog's reads and the decoding of parts),
//! never on the workers that serve Flight: a read, however wide, takes no time from a stream.
//!
//! **Bounded connections.** At most `max_connections` are open; one past them is answered at once and
//! closed: `/healthz` as health is answered (section 6.3), any other request `503 busy`. A connection that
//! sends nothing for `idle_timeout` while no request is in progress (a fresh one, or one kept alive
//! between requests) is closed; one that started a request and has not finished its head within
//! `header_read_timeout` is closed; one whose client takes nothing of a body for `write_timeout` is closed
//! abortively (the module's "Fairness"). The phases come from what the service sees (a request is
//! in progress from its handler's call until its body has been taken whole and the connection then
//! flushed), never from timers on the bytes; each connection's own timer task closes it at its deadline
//! by shutting its socket, whoever is polling it, since axum 0.8.9's `serve` sets none of hyper's timers
//! and hyper is not a dependency of this crate.
//!
//! **Pipelined requests and a half-close.** Every request of this API but the judge's intake (below) is a `GET`
//! with no body, so its head ends at its blank line. The connection counts the heads it has read and the requests its handler has
//! begun, and a request ends when its body has been taken whole and the connection then flushed: a
//! client's end of input is passed on to hyper only when no request is in progress and every head read
//! has begun, so requests sent in one write and then a half-close are each answered whole before hyper
//! sees the end (on it hyper drops an answer still owed and the bytes it has not written). A request with
//! a body leaves its body's bytes read as a head begun: after its answer the connection would be closed at the
//! header timeout rather than at the client's end, so the judge's intake, which takes bodies, closes the
//! connection with each answer, and any other path never reads one.
//!
//! **Bounded memory.** Every read but a summary takes from the bodies' budget (`body_budget`), in one acquisition
//! before it decodes anything, an estimate of what it will hold: under a read permit it reads what sizes it (the
//! rank's listing, its parts' footers) and gives its working memory and its body. A page of rows: the rows it takes
//! of each part it reads, as wide as that part's footer says a row of the columns asked is once written as JSON, a
//! page and a quarter of that, the largest row group's columns asked as stored (a large part is read by those, a
//! small one whole) and a decoded batch of them twice, or twice the page while its body is written
//! (`read::StoreReader::rows_estimate`, every part the page reads sized from its own footer, read before the page
//! is admitted: 30 ms for 1,000 parts on local disk; a page reads at most `page_size` and one parts. A page held at
//! most 1.4 times what it reserved, and reserved at most 1.5 times what it held, against a counting allocator for
//! pages of 5 narrow rows, of 1 MiB, 16 MiB and 100 MB rows wherever their part sat among those the page read, and
//! each page of a one-row walk over them by token, on parts the server wrote; 1.6 times on a part written by pyarrow,
//! 500 rows of 100 KB, 79 MB reserved and 127 MB held). A series: the parts it reads at once, what its first pass keeps
//! of small parts, each scalars object's largest row group, its points; what it holds to sort points whose steps go
//! back (`read::SortHold`, 20 bytes a point, at most `body_budget` for the read, refused past it with
//! `503 store_unavailable`) is overdrawn on the overdraft lane while it is held. A status and a report are written
//! as they are read, compact (`read::DocumentStream`): a few pieces of 256 KiB, whatever the document's size. The
//! budget has two lanes (`Budget`): a read takes at most half of it from the shared lane, and what is past that
//! half from the overdraft lane, which holds at most `body_budget` in all, or one read's excess alone when that is
//! larger; so a read wider than the budget runs beside the others and always leaves them half. A share is waited
//! for holding nothing; if it is not free the permit and what was read are given back, the share is waited for (at
//! most `busy_after`, longer while shares come back, then `503 busy` having built nothing), and the estimate is
//! made again. The invariant (`Holding`, a debug assertion): a request waits for the budget holding neither a share
//! nor a permit, and a permit's holder never waits for the budget, so no two requests can each hold what the other
//! waits for. A read that finds it holds more than its estimate (a row wider than its footer said) overdraws the
//! overdraft lane without waiting. When the body is built the share is shrunk to it and travels with it until the
//! connection has taken it. A summary (a listing, a run, its ranks, its incidents) reserves nothing: it reads each
//! document as a stream into a digest of the keys it needs, a few at once, under its permit. `/v1/status` reserves
//! nothing either: on a server started with `--records` it holds the folder reader's totals and at most
//! `RECORDS_NAMED` (50) ranks behind and 50 files listed and not read, each a file's name and a sentence, a few
//! tens of kilobytes at most; they are taken under the reader's lock without copying every rank
//! (`folder::Progress::summary`: 39 µs for 10,000 ranks, the worst of 20 116 µs, release build, Nov 29, 2026). So
//! the bytes the read API holds are at most (`memory_bound`):
//!
//! `body_budget + overdraft + max_reads × D + max_connections × (SMALL_BODY + 2 × 408 KiB)`
//!
//! where `D` (`read::DIGESTS_AT_ONCE_BYTES`, 2.5 MiB) is a summary's digests at once, 408 KiB hyper's read and
//! write buffers of a connection (its default `max_buf_size`, 417,792 bytes), and `overdraft` the overdraft
//! lane: at most `body_budget`, or one read's excess over half the budget when that is larger (a page of one
//! 100 MB row), what series hold to sort (at most `body_budget` each, `max_reads` at once), and what estimates
//! fell short by (a row wider than its footers', a dictionary-encoded column, which footers give at its encoded
//! size: a 469 KB part whose strings decode to 1.8 GB). With the defaults and no overdraft: 64 + 4 × 2.5 +
//! 128 × 1.8 = 304 MiB. These are the bytes the read API holds, not the process's footprint: this Mac's allocator
//! keeps freed large blocks (the decoders' among them) in a cache it does not give back, so the process can
//! stand well above them (a client looping on a 100 MB row: 4.5 GB peak, 3.9 GB 5 s after, against 338 MB and
//! 4.5 MB with `MallocLargeCache=0`, Nov 28, 2026). Bodies are written in pieces of 1 MiB (`read::Pieces`), so
//! the bodies themselves do not grow that cache.
//!
//! **Fairness, for one user on loopback.** No client is cut for another read's sake: a client that holds a share of
//! the budget keeps it until its answer is written or the write timeout closes it. The one rule is that timeout: a
//! connection whose writes wait is closed abortively (`SO_LINGER` 0, no FIN) `write_timeout` (30 s) after the later
//! of when its write began to wait and when its client's kernel last took `PROGRESS_BYTES` more (the bytes its TCP
//! acknowledges, `send_queue`, looked at once a second while a write waits); a write the socket takes ends the
//! wait. Its writer is woken as well as its reader, so that hyper drops it at once and its client reads a reset. So
//! a client that takes nothing of an answer is closed 30 s after its kernel last took bytes into its receive
//! buffer, which on loopback with default buffers takes 1.2 to 2.6 MB at once: with a 4 s timeout the close came
//! 4.002 to 4.006 s after the answer's first byte in 40 runs (this Mac, Nov 29, 2026). Over a slower link the
//! kernel takes those bytes at the link's pace, and the 30 s count from when its buffer is full; on Linux the buffer
//! grows to `tcp_rmem`'s most (6 MB by default) in the same way (not run). A request that cannot be given its share
//! waits at most `busy_after` (2 s), longer while shares come back, and is then `503 busy` with a `Retry-After`
//! that says what the wait stands for (the time the overdraft lane's holder needs at its client's pace, when that
//! lane is what is not free; else the seconds waited). So clients that take an answer's head and then nothing keep
//! the reads that need their shares refused until the timeout closes them: with 64 such clients on 16 MiB pages (3
//! of them given one), another 16 MiB page was `503 busy` for 30 s and then served, while a one-row page was
//! answered throughout. Clients that read steadily with the default receive buffer kept their pages for 150 s at 4,
//! 16 and 64 KiB/s, and at 1 MB/s took their 16 MiB page whole (release build, this Mac, Nov 29, 2026); at 1 KiB/s
//! one was closed at 36 s (Nov 28): the server saw no 4 KiB more acknowledged for 30 s, why was not isolated.
//!
//! **Who may read.** Every request but `/healthz` is checked for its host and `Origin` (D23, Q23, Q24):
//! the host is the request target's authority when the target is in absolute form (RFC 9112, section
//! 3.2.2), else the `Host` header. A host and an origin's host are compared with one rule, as text,
//! lowercased, with no normal form of the `url` crate in either (`127.1` is not `127.0.0.1`, and a name is
//! not converted to punycode). Every answer, refusals and errors included, refuses to be framed (D22,
//! Q25); no answer carries a CORS header. Reads have no token in 0.1.0 (D15).
//!
//! **The judge's intake** (one-engine contract section 3, `judge.rs`). On a server given a judge's token (it ingests;
//! `--no-detect`, needed until Nov 30, 2026, changes nothing since), two paths take `PUT` with a JSON body: `/v1/judge/runs/{run_id}/ranks/{rank}/report` and
//! `/v1/judge/runs/{run_id}/cross-rank`, which the ingest stores and holds ([`Api::with_judge`]). Every request on
//! those two paths passes the `Host` and `Origin` rules above, then needs `Authorization: Bearer <token>` (`401`
//! without it; checked before any byte of the body is read), then `PUT` (`405`, `Allow: PUT`). Without a token a
//! `PUT` on either path is `404`, and nothing else changes: every other request, other paths under `/v1/judge` and
//! the two paths' other methods among them, is answered as before (`405` before the host is looked at, for a method
//! not `GET` or `HEAD`). With a token, every path but the two is answered as before too.
//!
//! A body is read whole before it is judged: past [`crate::judge::BODY_CAP`] (64 MiB), declared or sent, it is
//! `413`. The client's end of input is held back from hyper while a request is in progress, as for every request
//! ("Pipelined requests" above), so a request whose head and body have arrived is answered whole and acted on
//! whatever the client then does with its sending side (lane 2S's third round: letting the end through while a body
//! was read made hyper drop the answer it owed). The body's read watches for that end itself (`Shared::ended`): a
//! body not whole within 250 ms of it (`JUDGE_BODY_AFTER_END`) was cut by the client (closed, half-closed or killed
//! inside it) and is `400`; one of which nothing comes for [`JUDGE_BODY_IDLE`] (5 s), or that is not whole within
//! [`JUDGE_BODY_WHOLE`] (60 s), is `408`; and one still being read when the read API stops is `503 stopping` at
//! once, so a stop is not held up by it. One body is read and handled at a time; a second call waits for it at most
//! `busy_after` (2 s), then `503 busy`, so while a body stalls the others are refused until its 5 s run out. The
//! answer to every `PUT` on the two paths closes its connection (`Connection: close`): a body's bytes are not request
//! heads, and the connection's count of heads would otherwise take them for one. A refused `PUT` whose body was not
//! read and is at most [`SMALL_BODY`] is read (for at most a second) before the answer, so that its client reads the
//! answer rather than a reset.
//!
//! What a report costs, measured with a 64 MiB report of 2,164,789 one-line incidents (debug build, Apple M1 Pro,
//! macOS, Nov 30, 2026, the process's RSS): the intake itself reads the text as a stream and keeps no tree of it
//! ([`crate::judge::read_report`]; until lane 2S's second round a tree of it was built, many times the text): the
//! body, and each incident's kind as a string for the run state, 181 to 183 MiB at the most with the catalog and the
//! status file off (four runs, two of them after the third round made the reader strict). Each status pass then copies the kinds of every report held (`Ingest::write_statuses`, the run state),
//! 474 MiB at the most with the catalog off (one run); and the catalog parses the stored report whole, as it did the
//! server's own detectors' report: with both on, the default, 994 to 1,097 MiB at the most during the PUT and 1,486 to 2,451 MiB while
//! the report was then read back whole (`GET .../report`, five runs). This Mac's allocator keeps freed blocks: the
//! process stayed at 1.0 to 1.8 GB after. The text alone (64 MiB) and the kinds are what the intake adds; the rest is
//! what the status passes and the catalog spend on any report with that many incidents.
//!
//! **The page.** With `--ui` (`HttpConfig::ui`) the same handler serves the page's files (`crate::page`): `/` and
//! `/ui/<name>`, after the `Host` and `Origin` checks, `GET` and `HEAD` only, each with the page's
//! Content-Security-Policy in place of the bare `frame-ancestors 'none'` one. Without it those paths are `404` as
//! before.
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

use crate::judge::{JudgeIntake, JudgeToken, BODY_CAP};
use crate::read::{
    parse_rank, possible_run_id, ranks_token, text_off_the_workers, DocumentStream, Held, HeldRows, Index, Json,
    NoIndex, Pieces, Query, ReadError, RouterQuery, RowsQuery, RunsQuery, SeriesQuery, StoreReader, READ_API,
    STREAM_COST,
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

/// A body at most this long holds no share of the bodies' budget once built (the formula's
/// `max_connections × SMALL_BODY`): listings, statuses, small reports, errors.
pub const SMALL_BODY: usize = 1024 * 1024;

/// hyper's read and write buffers of one connection at most: its default `max_buf_size` (hyper 1.12,
/// `DEFAULT_MAX_BUFFER_SIZE`, 417,792 bytes) each.
pub const CONNECTION_BUFFERS: usize = 2 * 417_792;

/// The module's bound on the bytes the read API holds (its doc gives the terms), with the overdraft
/// given.
pub fn memory_bound(config: &HttpConfig, overdraft: usize) -> usize {
    config.body_budget
        + overdraft
        + config.max_reads.max(1) * crate::read::DIGESTS_AT_ONCE_BYTES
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
    /// The bytes the reads hold at once (the module's "Bounded memory"): each read but a summary takes
    /// its estimate before it decodes (at most half of it from the shared lane, the rest from the
    /// overdraft lane), and a body above [`SMALL_BODY`] its size until the connection has taken it.
    /// 64 MiB.
    pub body_budget: usize,
    /// How long a request waits for a read permit or a share of the budget before it is `503 busy`
    /// (section 2.5's 2 s); a wait for a share goes on while shares come back, at most four times this.
    pub busy_after: Duration,
    /// `/healthz` waits at most this long for the store (`--store-retry-seconds`, 30 s by default).
    pub store_retry: Duration,
    /// Open HTTP connections at most; one past them is answered and closed: `/healthz` as health is
    /// answered, any other request `503 busy`. 128.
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
    /// `--ui`: serve the page (`crate::page`) at `/` and its files under `/ui/`. Off by default, and then those paths
    /// are answered as before the page existed.
    pub ui: bool,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            listen: DEFAULT_ADDRESS.parse().expect("a socket address"),
            allow_hosts: Vec::new(),
            max_reads: 4,
            body_budget: 64 * 1024 * 1024,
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
            ui: false,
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

/// The line after the start lines when `--ui` serves the page: its address, with the slash the page's relative
/// paths need.
pub fn page_line(bound: SocketAddr) -> String {
    format!("tensorquill-server page on http://{bound}/")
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
    budget: Arc<Budget>,
    health: std::sync::Mutex<HealthSeen>,
    records: Option<crate::folder::Progress>,
    judge: Option<Judge>,
    /// Set as the read API stops ([`HttpServer::stop`]): a judge's body still being read is given up at once.
    closing: tokio::sync::watch::Sender<bool>,
}

/// The judge's intake as the API serves it: where what is given goes, the token, and the one body at a time.
struct Judge {
    intake: Arc<dyn JudgeIntake>,
    token: JudgeToken,
    bodies: Arc<Semaphore>,
    /// Whether the line that the intake refuses calls while the server stops has been written.
    said_stopping: std::sync::atomic::AtomicBool,
}

/// What the bodies' budget holds at one moment (`Api::budget_seen`): the shared lane's bytes and the
/// overdraft lane's, the answers being written that hold a share, and the bytes given back since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetSeen {
    pub used: usize,
    pub over: usize,
    pub holders: usize,
    pub given_back: u64,
}

/// What `/healthz` has seen of the store since the server started: whether its `store.json` was ever
/// there, and the last state it said in the log (each change is said once, not each request).
#[derive(Default)]
struct HealthSeen {
    made: bool,
    said: Option<String>,
}

/// What a request holds while it is answered: the invariant of the module's "Bounded memory" is that it
/// waits for the budget holding neither a share of it nor a read permit, so no two requests can each hold
/// what the other waits for.
#[derive(Default)]
struct Holding {
    budget: bool,
    permit: bool,
}

impl Holding {
    fn took(&mut self, budget: bool, permit: bool) {
        self.budget |= budget;
        self.permit |= permit;
    }

    fn gave_back(&mut self, budget: bool, permit: bool) {
        self.budget &= !budget;
        self.permit &= !permit;
    }

    fn before_waiting_for_budget(&self) {
        debug_assert!(
            !self.budget && !self.permit,
            "a request waits for the budget while it holds a share or a permit"
        );
    }
}

impl Api {
    /// The read API over `store` at `root`, answering from the store alone (section 2.6) and with
    /// `held: null` (section 4) until [`Api::with_index`] and [`Api::with_held`] are given.
    pub fn new(config: HttpConfig, store: Arc<dyn ObjectStore>, root: Path) -> Self {
        let mut names: Vec<String> = ALLOWED_HOSTS.iter().map(|name| name.to_string()).collect();
        names.extend(config.allow_hosts.iter().map(|name| name.to_ascii_lowercase()));
        // The address listened on, which `check_loopback` takes anywhere in 127.0.0.0/8 (AUDIT.md B-5, Dec 6, 2026).
        names.push(match config.listen {
            SocketAddr::V4(address) => address.ip().to_string(),
            SocketAddr::V6(address) => format!("[{}]", address.ip()),
        });
        Self {
            reads: Arc::new(Semaphore::new(config.max_reads.max(1))),
            budget: Arc::new(Budget::new(config.body_budget.max(1))),
            reader: Arc::new(StoreReader::new(store, root)),
            index: Arc::new(NoIndex),
            held: None,
            names,
            config,
            health: std::sync::Mutex::default(),
            records: None,
            judge: None,
            closing: tokio::sync::watch::Sender::new(false),
        }
    }

    /// The judge's intake (one-engine contract I1 to I7): `PUT /v1/judge/...` with `token` goes to `intake`, and
    /// `/v1/status` says `judge_intake: true`. Without it those paths are `404`.
    pub fn with_judge(mut self, intake: Arc<dyn JudgeIntake>, token: JudgeToken) -> Self {
        self.judge = Some(Judge {
            intake,
            token,
            bodies: Arc::new(Semaphore::new(1)),
            said_stopping: std::sync::atomic::AtomicBool::new(false),
        });
        self
    }

    /// The index that serves the runs listing and the other reads it can: the catalog at the seam.
    pub fn with_index(mut self, index: Arc<dyn Index>) -> Self {
        self.index = index;
        self
    }

    /// What the bodies' budget holds now, for tests and diagnostics (`BudgetSeen`).
    pub fn budget_seen(&self) -> BudgetSeen {
        let mut state = self.budget.lock();
        state.holders.retain(|(_, connection, _)| connection.strong_count() > 0);
        BudgetSeen {
            used: state.used,
            over: state.over,
            holders: state.holders.len(),
            given_back: self.budget.released_bytes(),
        }
    }

    /// The folder reader's progress, on a server started with `--records`: `/v1/status` shows it as `records`
    /// (`records_json`).
    pub fn with_records(mut self, progress: crate::folder::Progress) -> Self {
        self.records = Some(progress);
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

    async fn permit(&self, until: Instant) -> Result<OwnedSemaphorePermit, ReadError> {
        match tokio::time::timeout_at(until, Arc::clone(&self.reads).acquire_owned()).await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(error)) => Err(ReadError::internal(error)),
            Err(_) => Err(ReadError::busy(self.config.busy_after)),
        }
    }

    /// Builds an answer (the module's "Bounded memory"). Under a read permit, `estimate` reads what it
    /// needs to size the answer (listings, footers, a document's size), and gives the bytes the read will
    /// hold, its working memory and its body, and what it prepared. That much of the budget is taken in
    /// one acquisition: at once if it is free; else the permit and what was prepared are given back, the
    /// share is waited for holding nothing (at most `busy_after`, then `503 busy` having built nothing),
    /// and the estimate is made again under a new permit. `build` then runs under the permit; a body or a
    /// working set larger than its estimate overdraws the budget (it never waits for more), and the share
    /// is shrunk to the body's size before the permit is given back.
    async fn read<P, E, EF, B, BF>(&self, estimate: E, build: B) -> Result<Answer, ReadError>
    where
        E: Fn() -> EF,
        EF: Future<Output = Result<(usize, P), ReadError>>,
        B: FnOnce(P, &mut Grant) -> BF,
        BF: Future<Output = Result<Answer, ReadError>>,
    {
        let until = Instant::now() + self.config.busy_after;
        let mut holding = Holding::default();
        let mut permit = self.permit(until).await?;
        holding.took(false, true);
        let (need, mut prepared) = estimate().await?;
        // An estimate past half the budget takes the rest from the overdraft lane (`Budget::split`).
        let mut grant = match self.budget.try_take(need) {
            Some(grant) => grant,
            None => {
                drop(prepared);
                drop(permit);
                holding.gave_back(false, true);
                holding.before_waiting_for_budget();
                let mut grant = self.budget.take(need, until, self.config.busy_after).await?;
                holding.took(true, false);
                // Waiting for a permit while holding a share is allowed: a permit's holder never waits
                // for the budget. The wait for the share may have run past the first deadline while
                // shares came back (`Budget::take`): the permit has its own.
                permit = self.permit(until.max(Instant::now() + self.config.busy_after)).await?;
                holding.took(false, true);
                let (again, ready) = estimate().await?;
                if again > grant.bytes() {
                    grant.overdraw(again - grant.bytes());
                }
                prepared = ready;
                grant
            }
        };
        let mut answer = build(prepared, &mut grant).await?;
        let size = answer.body.len();
        if answer.stream.is_some() {
            // A body written as it is read holds its share until it ends.
            answer.budget = Some(grant);
        } else if size > SMALL_BODY {
            if size > grant.bytes() {
                grant.overdraw(size - grant.bytes());
            } else {
                grant.shrink(size);
            }
            answer.budget = Some(grant);
        } else {
            drop(grant);
        }
        drop(permit);
        Ok(answer)
    }
}

// --- the bodies' budget -------------------------------------------------------------------------

/// The budget of bytes the reads hold (`HttpConfig::body_budget`), in two lanes. A read takes its
/// estimate in one acquisition before it builds: at most half the budget from the shared lane (`used`,
/// at most `cap`), and what is past that half from the overdraft lane (`over`), which holds at most
/// `cap` more in all, or one read's excess alone when that is larger. So a read wider than the budget
/// runs beside the others, never in their place: half the budget is always left to them. A read that
/// finds it holds more than its estimate overdraws the overdraft lane without waiting. A share is waited
/// for only by a request that holds nothing (`Holding`); no holder is cut for a waiter's sake.
struct Budget {
    cap: usize,
    state: std::sync::Mutex<BudgetState>,
    released: tokio::sync::Notify,
    /// Bytes given back in all: a waiter waits on while they grow (`Budget::take`).
    given_back: std::sync::atomic::AtomicU64,
}

#[derive(Default)]
struct BudgetState {
    used: usize,
    over: usize,
    next: u64,
    /// The answers that hold a share, each with its connection and whether it holds overdraft (for the
    /// pace in `Retry-After`).
    holders: Vec<(u64, std::sync::Weak<Shared>, bool)>,
}

/// A share of the budget: its part of the shared lane and of the overdraft lane.
pub(crate) struct Grant {
    budget: Arc<Budget>,
    within: usize,
    over: usize,
    id: u64,
}

impl Budget {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            state: std::sync::Mutex::new(BudgetState::default()),
            released: tokio::sync::Notify::new(),
            given_back: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn released_bytes(&self) -> u64 {
        self.given_back.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BudgetState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// An estimate's two parts: at most half the budget shared, the rest overdraft.
    fn split(&self, bytes: usize) -> (usize, usize) {
        let within = bytes.min((self.cap / 2).max(1));
        (within, bytes - within)
    }

    fn fits(&self, state: &BudgetState, within: usize, over: usize) -> bool {
        state.used + within <= self.cap && (over == 0 || state.over == 0 || state.over + over <= self.cap)
    }

    fn grant(self: &Arc<Self>, state: &mut BudgetState, within: usize, over: usize) -> Grant {
        state.used += within;
        state.over += over;
        state.next += 1;
        Grant {
            budget: Arc::clone(self),
            within,
            over,
            id: state.next,
        }
    }

    /// `bytes` in its two lanes if they are free now; nothing at all for none.
    fn try_take(self: &Arc<Self>, bytes: usize) -> Option<Grant> {
        let (within, over) = self.split(bytes);
        let mut state = self.lock();
        self.fits(&state, within, over)
            .then(|| self.grant(&mut state, within, over))
    }

    /// `bytes` in its two lanes, waited for until `until` (then `503 busy`, its `Retry-After` what the wait
    /// stood for: the seconds a holder of the overdraft lane needs at the pace its client reads, when that
    /// lane is what is not free, else the seconds waited). While shares come back the wait goes on, up to
    /// four times `busy_after`.
    async fn take(self: &Arc<Self>, bytes: usize, until: Instant, waited: Duration) -> Result<Grant, ReadError> {
        let (within, over) = self.split(bytes);
        let began = Instant::now();
        let hard = began + 4 * waited;
        let mut until = until;
        let mut given_back = self.released_bytes();
        loop {
            let released = self.released.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            let retry = {
                let mut state = self.lock();
                if self.fits(&state, within, over) {
                    return Ok(self.grant(&mut state, within, over));
                }
                let shared_fits = state.used + within <= self.cap;
                shared_fits.then(|| self.overdraft_wait(&state)).flatten()
            };
            let now = Instant::now();
            let returned = self.released_bytes();
            if returned != given_back {
                given_back = returned;
                until = until.max((now + waited).min(hard));
            }
            if now >= until {
                let waited_for = now.saturating_duration_since(began).max(waited);
                let seconds = retry.unwrap_or(waited_for).as_secs_f64().ceil().max(1.0) as u64;
                return Err(ReadError::busy(waited_for).retry_in(seconds));
            }
            let wake = until.min(now + Duration::from_millis(250));
            tokio::select! {
                _ = &mut released => {}
                _ = tokio::time::sleep_until(wake) => {}
            }
        }
    }

    /// How long the overdraft lane's holders need yet, at the pace their clients take their answers.
    fn overdraft_wait(&self, state: &BudgetState) -> Option<Duration> {
        state
            .holders
            .iter()
            .filter(|(_, _, over)| *over)
            .filter_map(|(_, connection, _)| connection.upgrade()?.time_to_finish())
            .max()
    }

    /// Gives back `within` and `over`.
    fn release(&self, within: usize, over: usize) {
        let mut state = self.lock();
        state.used = state.used.saturating_sub(within);
        state.over = state.over.saturating_sub(over);
        drop(state);
        self.given_back
            .fetch_add((within + over) as u64, std::sync::atomic::Ordering::Relaxed);
        self.released.notify_waiters();
    }
}

/// What a series holds to sort points (`read::SortHold`), charged to the overdraft lane while it is held:
/// each new most is overdrawn at once, without waiting (as `Grant::overdraw`), and all of it is given back
/// when this is dropped, after the series is built or when its request is dropped first; a charge made
/// after that (the series' thread still running) is not taken.
struct SortCharge {
    budget: Arc<Budget>,
    charged: Arc<std::sync::Mutex<(usize, bool)>>,
}

impl SortCharge {
    fn new(budget: &Arc<Budget>) -> Self {
        Self {
            budget: Arc::clone(budget),
            charged: Arc::new(std::sync::Mutex::new((0, false))),
        }
    }

    fn hold(&self, cap: usize) -> crate::read::SortHold {
        let budget = Arc::clone(&self.budget);
        let charged = Arc::clone(&self.charged);
        crate::read::SortHold {
            cap,
            charge: Arc::new(move |most| {
                let mut state = budget.lock();
                let mut charged = charged.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if !charged.1 && most > charged.0 {
                    state.over += most - charged.0;
                    charged.0 = most;
                }
            }),
        }
    }
}

impl Drop for SortCharge {
    fn drop(&mut self) {
        let mut state = self.budget.lock();
        let mut charged = self.charged.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        charged.1 = true;
        let back = std::mem::take(&mut charged.0);
        state.over = state.over.saturating_sub(back);
        drop(charged);
        drop(state);
        if back > 0 {
            self.budget
                .given_back
                .fetch_add(back as u64, std::sync::atomic::Ordering::Relaxed);
            self.budget.released.notify_waiters();
        }
    }
}

impl Grant {
    fn bytes(&self) -> usize {
        self.within + self.over
    }

    /// Takes `more` in the overdraft lane without waiting: it may go past its cap until this is given
    /// back, and no other overdraft is given meanwhile.
    pub(crate) fn overdraw(&mut self, more: usize) {
        self.budget.lock().over += more;
        self.over += more;
    }

    /// Gives back what is past `to`, the overdraft first.
    fn shrink(&mut self, to: usize) {
        let past = self.bytes().saturating_sub(to);
        let over = past.min(self.over);
        let within = past - over;
        if past > 0 {
            self.budget.release(within, over);
            self.over -= over;
            self.within -= within;
        }
    }

    /// The answer holding this share is on `connection`, `length` bytes long (none for a stream): its
    /// client's pace is measured from now (`Shared::time_to_finish`, for `Retry-After`).
    fn hold_on(&self, connection: &Arc<Shared>, length: Option<usize>) {
        connection.answer_starts(length);
        self.budget
            .lock()
            .holders
            .push((self.id, Arc::downgrade(connection), self.over > 0));
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        let mut state = self.budget.lock();
        state.holders.retain(|(id, _, _)| *id != self.id);
        state.used = state.used.saturating_sub(self.within);
        state.over = state.over.saturating_sub(self.over);
        drop(state);
        self.budget
            .given_back
            .fetch_add(self.bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        self.budget.released.notify_waiters();
    }
}

/// The blocking pool's threads: each read, under its permit, runs its CPU work (decoding, merging,
/// writing JSON, parsing documents) on at most this many at once (`read::PARTS_AT_ONCE` document digests,
/// or one series or page), and these are left for the store's own file reads (`LocalFileSystem` runs
/// each on the blocking pool) and `/healthz`'s probe, so neither waits behind a read's CPU.
const BLOCKING_THREADS_PER_READ: usize = crate::read::PARTS_AT_ONCE + 1;
const BLOCKING_THREADS_SPARE: usize = 16;

/// The read API running on its own runtime.
pub struct HttpServer {
    api: Arc<Api>,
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
        .max_blocking_threads(BLOCKING_THREADS_PER_READ * api.config.max_reads.max(1) + BLOCKING_THREADS_SPARE)
        .thread_name("tensorquill-http")
        .enable_all()
        .build()?;
    listener.set_nonblocking(true)?;
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let grace = api.config.shutdown_grace;
    // Whether the store's `store.json` is there as the server starts, for what `/healthz` says later:
    // looked at once before the first request is taken, waiting at most a second.
    // On a thread of its own: `start` may be called from within another runtime.
    let found = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                runtime.block_on(async { tokio::time::timeout(Duration::from_secs(1), api.reader.probe()).await })
            })
            .join()
    });
    if matches!(found, Ok(Ok(Ok(())))) {
        let mut seen = api.health.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        seen.made = true;
        seen.said.get_or_insert_with(|| "the store answers".to_string());
    }
    let held = Arc::clone(&api);
    let served = runtime.spawn(async move {
        let listener = match TcpListener::from_std(listener) {
            Ok(listener) => listener,
            Err(error) => {
                crate::say_err!("tensorquill-server: the read API cannot listen: {error}");
                return;
            }
        };
        if let Err(error) = serve(listener, api, async {
            let _ = stopped.await;
        })
        .await
        {
            crate::say_err!("tensorquill-server: the read API stopped: {error}");
        }
    });
    Ok(HttpServer {
        api: held,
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
        // A judge's body still being read is given up now, not at the grace's end.
        self.api.closing.send_replace(true);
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
        refusing: Arc::new(std::sync::Mutex::new(Vec::new())),
        timeouts: Timeouts {
            header: api.config.header_read_timeout,
            idle: api.config.idle_timeout,
            write: api.config.write_timeout,
        },
        api: Arc::clone(&api),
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
}

/// Connections past the cap answered at once (`/healthz` as health is answered, any other request
/// `503 busy`). When all are taken, a new one takes the place of the oldest that has sent nothing; past
/// that, a connection is closed unanswered.
const REFUSALS_AT_ONCE: usize = 32;

/// How long a connection past the cap is given to send its request head before it is told `503 busy`.
const REFUSAL_READ: Duration = Duration::from_millis(300);

/// One connection past the cap being answered: what it has sent so far, when it came, and its task.
struct Refusal {
    health: Arc<std::sync::atomic::AtomicU8>,
    came: Instant,
    task: tokio::task::AbortHandle,
}

/// A refused connection's request so far: nothing sent yet, maybe `/healthz`'s, another's, or a whole
/// `/healthz` head being answered (the only one never displaced).
const SILENT: u8 = 0;
const MAYBE_HEALTH: u8 = 1;
const NOT_HEALTH: u8 = 2;
const HEALTH: u8 = 3;

/// The start of every request `refuse` answers as health.
const HEALTH_REQUEST: &[u8] = b"GET /healthz";

/// The listener with a cap on open connections. A connection past it is answered by a small task of its
/// own: its request head is read (at most 16 KiB, for at most 300 ms), the answer written (`/healthz`'s
/// own, or `503 busy`), the write side shut, then the connection closed, so the client reads the answer
/// rather than a reset. At most 32 such tasks run at once, a silent one giving its place to a new one.
/// The accept loop never stops: an error (out of descriptors) waits 50 ms and accepts again; while the
/// process has no descriptor to give, the kernel's listen queue fills and a client's connect is refused
/// by the kernel, not by this loop.
struct Limited {
    listener: TcpListener,
    open: Arc<Semaphore>,
    refusing: Arc<std::sync::Mutex<Vec<Refusal>>>,
    timeouts: Timeouts,
    api: Arc<Api>,
}

/// What a connection past the cap is told when it asks for anything but `/healthz`.
fn refusal() -> Vec<u8> {
    let body = ReadError::busy(Duration::ZERO).body().replace(
        "every read was in use for 0.0 s",
        "every connection of the read API is in use",
    );
    raw_answer("503 Service Unavailable", "application/json", &body, true)
}

/// An answer written by hand, with the framing headers, closing the connection.
fn raw_answer(status: &str, content_type: &str, body: &str, retry: bool) -> Vec<u8> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\nconnection: close\r\ncontent-length: {}\r\n",
        body.len()
    );
    if retry {
        head.push_str("retry-after: 1\r\n");
    }
    for (name, value) in FRAME_HEADERS {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend(body.as_bytes());
    bytes
}

/// Answers a connection past the cap: its head read, `/healthz` answered as health always is (section
/// 6.3) and any other request `503 busy`, its write side shut.
async fn refuse(mut stream: TcpStream, api: Arc<Api>, health: Arc<std::sync::atomic::AtomicU8>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut seen = Vec::new();
    let _ = tokio::time::timeout(REFUSAL_READ, async {
        let mut buf = [0u8; 4096];
        while seen.len() < 16 * 1024 {
            match stream.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    seen.extend_from_slice(&buf[..read]);
                    let shared = seen.len().min(HEALTH_REQUEST.len());
                    let maybe = seen[..shared] == HEALTH_REQUEST[..shared];
                    health.store(
                        if maybe { MAYBE_HEALTH } else { NOT_HEALTH },
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            }
            if seen.windows(4).any(|w| w == b"\r\n\r\n") || seen.windows(2).any(|w| w == b"\n\n") {
                break;
            }
        }
    })
    .await;
    let line = seen.split(|byte| *byte == b'\n').next().unwrap_or_default();
    let health_asked = line.starts_with(b"GET /healthz ") || line.starts_with(b"GET /healthz?");
    if health_asked {
        health.store(HEALTH, std::sync::atomic::Ordering::Relaxed);
    }
    let health = health_asked;
    let answer = if health {
        match health_answer(&api).await {
            Ok(answer) => raw_answer(
                "200 OK",
                answer.content_type,
                &answer.body.into_strings().concat(),
                false,
            ),
            Err(error) => raw_answer("503 Service Unavailable", "application/json", &error.body(), false),
        }
    } else {
        refusal()
    };
    let _ = tokio::time::timeout(REFUSAL_READ, async {
        let _ = stream.write_all(&answer).await;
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

impl Limited {
    /// Answers a connection past the cap in a place of its own, the oldest silent one's if all are taken.
    fn refuse(&self, stream: TcpStream) {
        let mut refusing = self.refusing.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        refusing.retain(|refusal| !refusal.task.is_finished());
        if refusing.len() >= REFUSALS_AT_ONCE {
            // Room is made by the oldest whose request is not health's; else by the oldest that has sent
            // nothing or whose head only begins as health's (not whole yet): a new connection, a health
            // check among them, is the newest and is not the one displaced. A whole `/healthz` head being
            // answered is never displaced, so a health check gets its place and keeps it.
            let state = |refusal: &Refusal| refusal.health.load(std::sync::atomic::Ordering::Relaxed);
            let oldest = |wanted: &dyn Fn(u8) -> bool| {
                refusing
                    .iter()
                    .enumerate()
                    .filter(|(_, refusal)| wanted(state(refusal)))
                    .min_by_key(|(_, refusal)| refusal.came)
                    .map(|(at, _)| at)
            };
            let place = oldest(&|state| state == NOT_HEALTH)
                .or_else(|| oldest(&|state| state == SILENT || state == MAYBE_HEALTH));
            match place {
                Some(place) => refusing.remove(place).task.abort(),
                None => return,
            }
        }
        let health = Arc::new(std::sync::atomic::AtomicU8::new(SILENT));
        let task = tokio::spawn(refuse(stream, Arc::clone(&self.api), Arc::clone(&health))).abort_handle();
        refusing.push(Refusal {
            health,
            came: Instant::now(),
            task,
        });
    }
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
                    return (TimedIo::new(stream, permit, self.timeouts), address);
                }
                Err(_) => self.refuse(stream),
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

/// What a connection's stream, its timer and the service share. The phases come from what the service
/// sees, never from the bytes: a request is in progress from when the handler is called until its answer's
/// body has been taken whole by hyper and the connection then flushed; with none in progress the
/// connection is idle, and its first byte read since starts a request head.
struct Shared {
    timeouts: Timeouts,
    state: std::sync::Mutex<ConnState>,
    changed: tokio::sync::Notify,
    /// The client has ended its side (its end of input was read), whether or not it was passed on to hyper: a
    /// judge's body read sees it ([`read_judge_body`]) while hyper does not.
    ended: tokio::sync::watch::Sender<bool>,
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
    /// Answers whose body hyper has taken whole and whose last bytes may still be in hyper's write buffer:
    /// each ends its request at the connection's next flush (`Shared::flushed`), so the client's end of
    /// input is not passed on while hyper holds bytes of an answer (on it hyper drops what it holds).
    taken: usize,
    /// Since when a write has waited for the client to take bytes, as last seen to make progress.
    write_waiting: Option<Instant>,
    /// The bytes the socket accepted, and those its TCP acknowledged (less its send queue, `send_queue`)
    /// when last seen to grow by `PROGRESS_BYTES`.
    written: u64,
    acknowledged: u64,
    /// The send queue when last looked at.
    queued: usize,
    /// The answer being written: its length when known, when it began, and the bytes acknowledged then
    /// (the pace its client takes it, for an honest `Retry-After`).
    answer_length: Option<u64>,
    answer_at: Instant,
    answer_acknowledged: u64,
    write_waker: Option<std::task::Waker>,
    /// The client closed its side while a request was in progress: told to hyper once it is answered.
    eof_held: bool,
    /// A timer ran out, or the connection was cut: every read and write fails from now on.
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

/// The bytes a socket holds that its peer has not acknowledged (`SO_NWRITE` on macOS, `TIOCOUTQ` on
/// Linux): when it falls, the client took bytes, whether or not the server could write since (the
/// socket's writable event lags a client that reads through a small window, as round four measured).
/// What a client must take for it to be seen to read (`Shared::sample`).
const PROGRESS_BYTES: u64 = 4096;

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn send_queue(fd: std::os::fd::RawFd) -> Option<usize> {
    let mut queued: libc::c_int = 0;
    let mut length = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: the descriptor is open (the caller holds the connection's lock and it is not closed), and
    // the value and its length are this frame's.
    let done = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_NWRITE,
            (&mut queued as *mut libc::c_int).cast(),
            &mut length,
        )
    };
    (done == 0).then(|| queued.max(0) as usize)
}

#[cfg(target_os = "linux")]
fn send_queue(fd: std::os::fd::RawFd) -> Option<usize> {
    let mut queued: libc::c_int = 0;
    // SAFETY: as above; TIOCOUTQ writes one int.
    let done = unsafe { libc::ioctl(fd, libc::TIOCOUTQ, &mut queued) };
    (done == 0).then(|| queued.max(0) as usize)
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "ios", target_os = "linux"))))]
fn send_queue(_fd: std::os::fd::RawFd) -> Option<usize> {
    None
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, ConnState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Looks at the socket's send queue: more bytes acknowledged than last time is progress (its time is
    /// now). A socket that accepts writes into a buffer that grows (this Mac's tuning of the send buffer)
    /// is not progress: only the client's acknowledgements are.
    fn sample(&self, state: &mut ConnState) {
        if state.closed {
            return;
        }
        #[cfg(unix)]
        if let Some(queued) = send_queue(self.fd) {
            state.queued = queued;
            // Progress is a whole `PROGRESS_BYTES` more acknowledged: a client that reads nothing still
            // has its kernel take a few bytes at a time (zero-window probes: 80 bytes in 5 s, measured on
            // this Mac on Nov 28, 2026), which is not reading.
            let acknowledged = state.written.saturating_sub(queued as u64);
            if acknowledged >= state.acknowledged + PROGRESS_BYTES {
                state.acknowledged = acknowledged;
                if state.write_waiting.is_some() {
                    state.write_waiting = Some(Instant::now());
                }
            }
        }
    }

    /// An answer holding a share begins: its client's pace is measured from now.
    fn answer_starts(&self, length: Option<usize>) {
        let mut state = self.lock();
        self.sample(&mut state);
        state.answer_at = Instant::now();
        state.answer_length = length.map(|length| length as u64);
        state.answer_acknowledged = state.written.saturating_sub(state.queued as u64);
    }

    /// How long the answer being written needs yet at the pace its client has taken it so far; none when
    /// its length or its pace is not known.
    fn time_to_finish(&self) -> Option<Duration> {
        let mut state = self.lock();
        self.sample(&mut state);
        let length = state.answer_length?;
        let taken = state
            .written
            .saturating_sub(state.queued as u64)
            .saturating_sub(state.answer_acknowledged);
        let elapsed = state.answer_at.elapsed().as_secs_f64();
        if taken == 0 || elapsed <= 0.0 {
            return None;
        }
        let pace = taken as f64 / elapsed;
        Some(Duration::from_secs_f64(
            (length.saturating_sub(taken) as f64 / pace).min(3600.0),
        ))
    }

    /// When the connection is closed if nothing changes: the idle timeout from its last answer, the header
    /// timeout from a head's first byte, the write timeout from the last progress of a write that waits;
    /// none while a request is being answered and its answer is not stuck.
    fn deadline(&self, state: &ConnState) -> Option<Instant> {
        if state.closed || state.expired {
            return None;
        }
        if let Some(since) = state.write_waiting {
            return Some(since + self.timeouts.write);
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

    /// Closes the connection: reads and writes fail from now on, and hyper is woken to drop it. An idle or
    /// a header timeout shuts the socket both ways (the client reads a clean end between answers). An
    /// answer cut (`abort`: the write timeout) closes it
    /// abortively: `SO_LINGER` 0 and no FIN, so the client reads a reset rather than an end it could tell
    /// from a whole answer only by counting.
    fn expire(&self, abort: bool) {
        let mut state = self.lock();
        if state.closed || state.expired {
            return;
        }
        state.expired = true;
        #[cfg(unix)]
        // SAFETY: the descriptor is the connection's own and still open: `closed` is set, under this lock,
        // before the stream that owns it is dropped. `linger` is this frame's.
        unsafe {
            if abort {
                let linger = libc::linger {
                    l_onoff: 1,
                    l_linger: 0,
                };
                libc::setsockopt(
                    self.fd,
                    libc::SOL_SOCKET,
                    libc::SO_LINGER,
                    (&linger as *const libc::linger).cast(),
                    std::mem::size_of::<libc::linger>() as libc::socklen_t,
                );
                libc::shutdown(self.fd, libc::SHUT_RD);
            } else {
                libc::shutdown(self.fd, libc::SHUT_RDWR);
            }
        }
        // Both wakers: hyper may be waiting to write (a client that takes nothing), not to read, and is to
        // find the connection gone at once rather than when the socket next takes a byte.
        let wakers = [state.read_waker.take(), state.write_waker.take()];
        drop(state);
        self.changed.notify_one();
        for waker in wakers.into_iter().flatten() {
            waker.wake();
        }
    }
}

/// The connection's own timer: it sleeps to the deadline and closes the connection then, whoever is
/// polling it; while a write waits it looks at the socket's send queue every second, so a client that
/// takes bytes is seen to (`Shared::sample`). It ends with the connection.
async fn watch(shared: Arc<Shared>) {
    loop {
        let (deadline, writing) = {
            let state = shared.lock();
            if state.closed || state.expired {
                return;
            }
            (shared.deadline(&state), state.write_waiting.is_some())
        };
        let wake = match (deadline, writing) {
            (Some(deadline), true) => Some(deadline.min(Instant::now() + Duration::from_secs(1))),
            (deadline, _) => deadline,
        };
        let sleep = async {
            match wake {
                Some(wake) => tokio::time::sleep_until(wake).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = sleep => {
                let mut state = shared.lock();
                shared.sample(&mut state);
                let due = shared.deadline(&state).is_some_and(|due| due <= Instant::now());
                let abort = state.write_waiting.is_some();
                drop(state);
                if due {
                    shared.expire(abort);
                    return;
                }
            }
            _ = shared.changed.notified() => {}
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
    fn new(stream: TcpStream, open: OwnedSemaphorePermit, timeouts: Timeouts) -> Self {
        let now = Instant::now();
        let shared = Arc::new(Shared {
            timeouts,
            #[cfg(unix)]
            fd: std::os::fd::AsRawFd::as_raw_fd(&stream),
            state: std::sync::Mutex::new(ConnState {
                in_flight: 0,
                idle_since: now,
                head_since: None,
                heads_read: 0,
                heads_begun: 0,
                in_head: false,
                line_ends: 0,
                taken: 0,
                write_waiting: None,
                written: 0,
                acknowledged: 0,
                queued: 0,
                answer_length: None,
                answer_at: now,
                answer_acknowledged: 0,
                write_waker: None,
                eof_held: false,
                expired: false,
                closed: false,
                read_waker: None,
            }),
            changed: tokio::sync::Notify::new(),
            ended: tokio::sync::watch::Sender::new(false),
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
                    this.shared.ended.send_replace(true);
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
    fn wrote<T>(&self, result: &Poll<std::io::Result<T>>, written: usize, cx: &Context<'_>) {
        let mut state = self.shared.lock();
        if result.is_pending() {
            state.write_waker = Some(cx.waker().clone());
        }
        let before = state.write_waiting;
        match result {
            Poll::Ready(Ok(_)) if written > 0 => {
                state.written += written as u64;
                state.write_waiting = None;
            }
            Poll::Pending if state.write_waiting.is_none() => {
                state.write_waiting = Some(Instant::now());
                self.shared.sample(&mut state);
            }
            _ => {}
        }
        let changed = before.is_some() != state.write_waiting.is_some();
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
        let written = match result {
            Poll::Ready(Ok(written)) => written,
            _ => 0,
        };
        self.wrote(&result, written, cx);
        result
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        if let Some(error) = self.check() {
            return Poll::Ready(Err(error));
        }
        let result = Pin::new(&mut self.stream).poll_flush(cx);
        self.wrote(&result, 0, cx);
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
        let written = match result {
            Poll::Ready(Ok(written)) => written,
            _ => 0,
        };
        self.wrote(&result, written, cx);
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
    _budget: Option<Grant>,
    _request: Option<InFlight>,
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
    body: Pieces,
    /// A body compiled into the binary (a file of the page), sent in place of `body`.
    bytes: Option<&'static [u8]>,
    /// Headers of its own beside the content type and length (the page's).
    headers: Vec<(&'static str, String)>,
    /// A body written as it is read from the store (a status, a report): sent in chunks, with no
    /// `Content-Length`, its share of the budget a few pieces.
    stream: Option<(DocumentStream, u64)>,
    budget: Option<Grant>,
}

impl Answer {
    fn json(body: impl Into<Pieces>) -> Self {
        Self {
            status: 200,
            content_type: "application/json",
            body: body.into(),
            bytes: None,
            headers: Vec::new(),
            stream: None,
            budget: None,
        }
    }

    fn streamed(stream: (DocumentStream, u64)) -> Self {
        Self {
            stream: Some(stream),
            ..Self::json(String::new())
        }
    }

    fn response(self, request: Option<InFlight>) -> Response {
        if let Some((stream, length)) = self.stream {
            if let (Some(grant), Some(request)) = (&self.budget, &request) {
                grant.hold_on(&request.0, Some(length as usize));
            }
            let body = Body::from_stream(HeldStream {
                stream,
                _budget: self.budget,
                _request: request,
            });
            // The length is the compact text's, counted by the first read of the same version.
            return Response::builder()
                .status(self.status)
                .header(header::CONTENT_TYPE, self.content_type)
                .header(header::CONTENT_LENGTH, length)
                .body(body)
                .unwrap_or_else(|_| Response::new(Body::empty()));
        }
        let pieces: Vec<Bytes> = match self.bytes {
            Some(bytes) => vec![Bytes::from_static(bytes)],
            None => self.body.into_strings().into_iter().map(Bytes::from).collect(),
        };
        let length: usize = pieces.iter().map(Bytes::len).sum();
        let mut chunks = VecDeque::new();
        for bytes in pieces {
            for at in (0..bytes.len()).step_by(BODY_CHUNK) {
                chunks.push_back(bytes.slice(at..(at + BODY_CHUNK).min(bytes.len())));
            }
        }
        if let (Some(grant), Some(request)) = (&self.budget, &request) {
            grant.hold_on(&request.0, Some(length));
        }
        let body = Body::from_stream(HeldBody {
            chunks,
            _budget: self.budget,
            _request: request,
        });
        let mut builder = Response::builder()
            .status(self.status)
            .header(header::CONTENT_TYPE, self.content_type);
        // A 304 has no body, and a length there would name the file's (RFC 9110, section 8.6): none is sent.
        if self.status != 304 {
            builder = builder.header(header::CONTENT_LENGTH, length);
        }
        for (name, value) in self.headers {
            builder = builder.header(name, value);
        }
        builder.body(body).unwrap_or_else(|_| Response::new(Body::empty()))
    }
}

/// A body written as it is read, holding its share and its request's place until it ends; a failure
/// of the store midway ends the body short, and hyper closes the connection.
struct HeldStream {
    stream: DocumentStream,
    _budget: Option<Grant>,
    _request: Option<InFlight>,
}

impl futures::Stream for HeldStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.poll_recv(cx)
    }
}

async fn handle(
    State(api): State<Arc<Api>>,
    axum::extract::ConnectInfo(connection): axum::extract::ConnectInfo<Connection>,
    request: Request,
) -> Response {
    let in_flight = InFlight::begin(&connection);
    // The body is read on the judge's paths alone (every other path is GET), and is not `Sync`: elsewhere only the
    // head is kept.
    let (request, body) = request.into_parts();
    // The intake's two paths: with the intake on, every request on them; without it, a PUT on them (`404`, I1).
    // Everything else, other paths under `/v1/judge` among them, is answered as without the intake.
    if let Some(target) = intake_path(request.uri.path()) {
        if api.judge.is_some() || request.method == Method::PUT {
            let mut response = judge_request(&api, &request, body, target, &connection.0, in_flight).await;
            let headers = response.headers_mut();
            for (name, value) in FRAME_HEADERS {
                headers.insert(name, HeaderValue::from_static(value));
            }
            return response;
        }
    }
    let mut response = match answer(&api, &request).await {
        Ok(answer) => answer.response(Some(in_flight)),
        Err(error) => {
            // Section 2.5: the cause of an error is in the log, never in the body.
            // `/healthz` says its own, once a change (`health_answer`).
            if error.status >= 500 && error.code != "busy" && request.uri.path() != "/healthz" {
                crate::say_err!("tensorquill-server: read API {}: {error}", request.uri.path());
            }
            error_response(&error, Some(in_flight))
        }
    };
    let headers = response.headers_mut();
    for (name, value) in FRAME_HEADERS {
        // The page's own policy holds `frame-ancestors 'none'` and is kept; every other answer has none of its own.
        if name == "content-security-policy" && headers.contains_key(name) {
            continue;
        }
        headers.insert(name, HeaderValue::from_static(value));
    }
    // Every answer on the page's paths, its refusals and errors among them, says not to sniff and to send no referrer.
    if api.config.ui && crate::page::is_page_path(request.uri.path()) {
        headers.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
        headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    }
    response
}

fn error_response(error: &ReadError, request: Option<InFlight>) -> Response {
    let mut response = Answer {
        status: error.status,
        content_type: "application/json",
        body: error.body().into(),
        bytes: None,
        headers: Vec::new(),
        stream: None,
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

/// How long the intake waits for the next piece of a body before it gives up on it (`408`, the connection closed).
pub const JUDGE_BODY_IDLE: Duration = Duration::from_secs(5);

/// The longest the intake reads one body (`408` past it): 64 MiB comes over loopback in well under a second.
pub const JUDGE_BODY_WHOLE: Duration = Duration::from_secs(60);

/// What a judge's request is for: one of the intake's two paths, with the run ID and the rank as the path gives them.
enum JudgeTarget {
    Report(String, String),
    CrossRank(String),
}

/// The intake path a request's path names, decoded as [`answer`] decodes paths; none for any other path, which the
/// read API answers as it does without the intake.
fn intake_path(path: &str) -> Option<JudgeTarget> {
    let segments: Vec<String> = path
        .strip_prefix('/')?
        .split('/')
        .map(decode_segment)
        .collect::<Option<_>>()?;
    let segments: Vec<&str> = segments.iter().map(String::as_str).collect();
    match segments.as_slice() {
        ["v1", "judge", "runs", run_id, "ranks", rank, "report"] => {
            Some(JudgeTarget::Report(run_id.to_string(), rank.to_string()))
        }
        ["v1", "judge", "runs", run_id, "cross-rank"] => Some(JudgeTarget::CrossRank(run_id.to_string())),
        _ => None,
    }
}

/// Whether the request carries the judge's token: one `Authorization` header whose scheme is `Bearer` (in any
/// case) and whose credentials are the token, compared in constant time.
fn authorized(headers: &HeaderMap, token: &JudgeToken) -> bool {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return false;
    };
    let bytes = value.as_bytes();
    let Some(space) = bytes.iter().position(|byte| *byte == b' ') else {
        return false;
    };
    let (scheme, rest) = bytes.split_at(space);
    if !scheme.eq_ignore_ascii_case(b"bearer") {
        return false;
    }
    let start = rest.iter().position(|byte| *byte != b' ').unwrap_or(rest.len());
    token.matches(&rest[start..])
}

/// A request on one of the intake's paths answered (one-engine contract I1 to I7): `204` with no body once the intake
/// took it, or the error. Every answer to a `PUT` closes its connection (the module's "The judge's intake"); a body
/// that was not read and is at most [`SMALL_BODY`] is read first, for at most a second.
async fn judge_request(
    api: &Api,
    request: &Parts,
    body: Body,
    target: JudgeTarget,
    shared: &Arc<Shared>,
    in_flight: InFlight,
) -> Response {
    let put = request.method == Method::PUT;
    let mut body = Some(body);
    let outcome = judge_answer(api, request, &mut body, target, shared).await;
    if let Some(rest) = body.take() {
        let declared = request
            .headers
            .get(header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok()?.parse::<usize>().ok());
        if declared.is_some_and(|length| length <= SMALL_BODY) {
            let _ = tokio::time::timeout(
                Duration::from_secs(1),
                read_judge_body(api, rest, declared.map(|length| length as u64), SMALL_BODY, shared),
            )
            .await;
        }
    }
    let mut response = match outcome {
        Ok(()) => Response::builder()
            .status(204)
            .body(Body::from_stream(HeldBody {
                chunks: VecDeque::new(),
                _budget: None,
                _request: Some(in_flight),
            }))
            .unwrap_or_else(|_| Response::new(Body::empty())),
        Err(error) => {
            if error.code == "stopping" {
                // One line a stop, however many calls it refuses.
                if let Some(judge) = &api.judge {
                    if !judge.said_stopping.swap(true, std::sync::atomic::Ordering::SeqCst) {
                        crate::say_err!(
                            "tensorquill-server: the judge's intake refuses calls from now: the server is stopping"
                        );
                    }
                }
            } else if error.status >= 500 && error.code != "busy" {
                crate::say_err!("tensorquill-server: judge intake {}: {error}", request.uri.path());
            }
            let mut response = error_response(&error, Some(in_flight));
            let headers = response.headers_mut();
            if error.status == 401 {
                headers.insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            }
            if error.code == "method_not_allowed" {
                headers.insert(header::ALLOW, HeaderValue::from_static("PUT"));
            }
            response
        }
    };
    if put {
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

fn body_cut() -> ReadError {
    ReadError::new(400, "bad_request", "the connection ended inside the body")
}

/// How long the rest of a body may take to come through hyper once the client has ended its side: what was sent
/// before the end is already read, so a body still not whole after this was cut by the client's end.
const JUDGE_BODY_AFTER_END: Duration = Duration::from_millis(250);

/// A judge's body read whole: `413` past `cap`; `400` when the client ends its side inside it (the body not
/// whole within [`JUDGE_BODY_AFTER_END`] of its end); `408` when no piece of it comes for [`JUDGE_BODY_IDLE`] or it is
/// not whole within [`JUDGE_BODY_WHOLE`]; `503 stopping` when the read API stops meanwhile. Room for a declared length
/// is taken at once, so the buffer is never grown by doubling.
///
/// The client's end of input is never passed to hyper here: as for every request, it reaches hyper only once the
/// answer is written (the module's "Pipelined requests"), so a body sent whole and then followed by a half-close is
/// answered whole. The read watches for the end itself (`Shared::ended`) and gives up the body only if the body is
/// then not whole.
async fn read_judge_body(
    api: &Api,
    body: Body,
    declared: Option<u64>,
    cap: usize,
    shared: &Arc<Shared>,
) -> Result<Vec<u8>, ReadError> {
    use futures::StreamExt;
    let mut closing = api.closing.subscribe();
    let stopped = async move {
        let _ = closing.wait_for(|closing| *closing).await;
    };
    tokio::pin!(stopped);
    let mut ended = shared.ended.subscribe();
    let mut ended_at: Option<Instant> = None;
    let whole = Instant::now() + JUDGE_BODY_WHOLE;
    let mut stream = body.into_data_stream();
    let mut out = Vec::with_capacity(declared.map_or(0, |length| length.min(cap as u64) as usize));
    loop {
        let mut until = (Instant::now() + JUDGE_BODY_IDLE).min(whole);
        if let Some(at) = ended_at {
            until = until.min(at + JUDGE_BODY_AFTER_END);
        }
        let next = tokio::select! {
            biased;
            () = &mut stopped => return Err(stopping()),
            next = tokio::time::timeout_at(until, stream.next()) => next,
            _ = ended.wait_for(|ended| *ended), if ended_at.is_none() => {
                ended_at = Some(Instant::now());
                continue;
            }
        };
        match next {
            Err(_) if ended_at.is_some() => return Err(body_cut()),
            Err(_) => {
                let why = if Instant::now() >= whole {
                    format!("the body was not whole within {} s", JUDGE_BODY_WHOLE.as_secs())
                } else {
                    format!("nothing of the body came for {} s", JUDGE_BODY_IDLE.as_secs())
                };
                return Err(ReadError::new(408, "request_timeout", why));
            }
            Ok(None) => return Ok(out),
            Ok(Some(Err(_))) => return Err(body_cut()),
            Ok(Some(Ok(piece))) => {
                if out.len() + piece.len() > cap {
                    return Err(too_large());
                }
                out.extend_from_slice(&piece);
            }
        }
    }
}

fn stopping() -> ReadError {
    let mut error = ReadError::new(503, "stopping", "the server is stopping");
    error.retry_after = Some(1);
    error
}

fn too_large() -> ReadError {
    ReadError::new(
        413,
        "too_large",
        format!(
            "the body is larger than the judge's intake takes ({} MiB)",
            BODY_CAP >> 20
        ),
    )
}

fn refused(refusal: crate::judge::Refusal) -> ReadError {
    ReadError::new(refusal.status, refusal.code, refusal.message)
}

async fn judge_answer(
    api: &Api,
    request: &Parts,
    body: &mut Option<Body>,
    target: JudgeTarget,
    shared: &Arc<Shared>,
) -> Result<(), ReadError> {
    // Without a token the two paths are not there (I1): a PUT is `404` whatever else it carries.
    let Some(judge) = &api.judge else {
        return Err(ReadError::not_found("the read API has no such path"));
    };
    check_host(request, &api.names)?;
    check_origin(&request.headers, &api.names)?;
    if !authorized(&request.headers, &judge.token) {
        return Err(ReadError::new(
            401,
            "unauthorized",
            "the judge's paths need the judge's token: Authorization: Bearer <token>",
        ));
    }
    if request.method != Method::PUT {
        return Err(ReadError::new(
            405,
            "method_not_allowed",
            format!("{} is not served: the judge's paths take PUT", request.method),
        ));
    }
    let rank = match &target {
        JudgeTarget::Report(_, rank) => Some(parse_rank(rank)?),
        JudgeTarget::CrossRank(_) => None,
    };
    Query::parse(request.uri.query()).only(&[])?;
    let declared = request
        .headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.parse::<u64>().ok());
    if declared.is_some_and(|length| length > BODY_CAP as u64) {
        return Err(too_large());
    }
    let waited = api.config.busy_after;
    let mut closing = api.closing.subscribe();
    let permit = tokio::select! {
        biased;
        _ = closing.wait_for(|closing| *closing) => return Err(stopping()),
        permit = tokio::time::timeout(waited, Arc::clone(&judge.bodies).acquire_owned()) => permit,
    };
    let _one = permit
        .map_err(|_| {
            let mut error = ReadError::new(
                503,
                "busy",
                format!(
                    "another of the judge's calls held the intake for the {:.1} s waited; try again",
                    waited.as_secs_f64()
                ),
            );
            error.retry_after = Some(1);
            error
        })?
        .map_err(ReadError::internal)?;
    let text = read_judge_body(api, body.take().unwrap_or_default(), declared, BODY_CAP, shared).await?;
    match (target, rank) {
        (JudgeTarget::Report(run_id, _), Some(rank)) => judge.intake.put_report(&run_id, rank, text).await,
        (target, _) => {
            let value: serde_json::Value = serde_json::from_slice(&text)
                .map_err(|error| ReadError::new(400, "bad_request", format!("the body is not JSON: {error}")))?;
            drop(text);
            let (JudgeTarget::CrossRank(run_id) | JudgeTarget::Report(run_id, _)) = target;
            judge.intake.put_cross_rank(&run_id, value).await
        }
    }
    .map_err(refused)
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

/// A path segment with its percent escapes decoded (a `%` not followed by two hex digits is kept as it is, as
/// `url` and `object_store` decode with the same crate); none when they do not make UTF-8 text.
fn decode_segment(segment: &str) -> Option<String> {
    percent_encoding::percent_decode_str(segment)
        .decode_utf8()
        .ok()
        .map(|text| text.into_owned())
}

/// The most ranks behind and files listed and not read that `/v1/status`'s `records` names; the rest are
/// counted (`behind_more`, `listed`).
pub const RECORDS_NAMED: usize = 50;

/// `/v1/status`'s `records`: the folder reader's totals, the first ranks behind (not caught up, or held up by a
/// problem) and the first files listed and not read, from [`crate::folder::Progress::summary`].
fn records_json(progress: &crate::folder::Progress) -> Json {
    let summary = progress.summary(RECORDS_NAMED);
    let behind: Vec<Json> = summary
        .behind
        .iter()
        .map(|rank| {
            Json::obj()
                .with("run_id", rank.run_id.as_str())
                .with("rank", rank.rank)
                .with("file", rank.file.as_str())
                .with("bytes_present", rank.bytes_present)
                .with("bytes_read", rank.bytes_read)
                .with("bytes_stored", rank.bytes_stored)
                .with("problem", rank.problem.clone())
        })
        .collect();
    let listed: Vec<Json> = summary
        .listed_first
        .iter()
        .map(|listed| {
            Json::obj()
                .with("file", listed.file.as_str())
                .with("reason", listed.reason.as_str())
        })
        .collect();
    Json::obj()
        .with("listings", summary.listings)
        .with("ranks", summary.ranks)
        .with("caught_up", summary.caught_up)
        .with("bytes_present", summary.bytes_present)
        .with("bytes_read", summary.bytes_read)
        .with("bytes_stored", summary.bytes_stored)
        .with("lines_skipped", summary.lines_skipped)
        .with("lines_left_out", summary.lines_left_out)
        .with("behind", Json::Arr(behind))
        .with("behind_more", summary.behind_more)
        .with("listed", summary.listed)
        .with("listed_first", Json::Arr(listed))
}

/// `/healthz` (section 6.3): `200 ok` when the store answers within `store_retry` and still holds its
/// `store.json`, else `503 store_unavailable` with what was seen (the log has the store's own words).
async fn health_answer(api: &Api) -> Result<Answer, ReadError> {
    let waited = api.config.store_retry;
    let outcome = match tokio::time::timeout(waited, api.reader.probe()).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(cause)) => {
            let made = api
                .health
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .made;
            let mut error = ReadError::store(&cause);
            error.message = if !cause.contains("has no store.json") {
                "the store refused the request; the server's log has the cause".into()
            } else if made {
                "the store's root holds no store.json: it was moved, deleted or wiped".into()
            } else {
                "the store has not been made yet: an ingest server makes it (tensorquill-server --store with \
                 --listen)"
                    .into()
            };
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
    };
    // The log says each change of what `/healthz` finds, once.
    let now = match &outcome {
        Ok(()) => "the store answers".to_string(),
        Err(error) => error.message.clone(),
    };
    let mut seen = api.health.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    seen.made |= outcome.is_ok();
    let first_ok = seen.said.is_none() && outcome.is_ok();
    if seen.said.as_deref() != Some(now.as_str()) {
        if !first_ok {
            match &outcome {
                Ok(()) => crate::say_err!("tensorquill-server: /healthz: {now}"),
                Err(error) => crate::say_err!("tensorquill-server: /healthz: {error}"),
            }
        }
        seen.said = Some(now);
    }
    drop(seen);
    outcome.map(|()| Answer {
        status: 200,
        content_type: "text/plain; charset=utf-8",
        body: Pieces::from("ok".to_string()),
        bytes: None,
        headers: Vec::new(),
        stream: None,
        budget: None,
    })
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
        return health_answer(api).await;
    }
    check_host(request, &api.names)?;
    check_origin(&request.headers, &api.names)?;
    if api.config.ui && crate::page::is_page_path(path) {
        return page_answer(path, &request.headers);
    }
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
            let mut status = Json::obj()
                .with("version", env!("CARGO_PKG_VERSION"))
                .with("protocol", api.config.protocol)
                .with("read_api", READ_API)
                .with("store_id", api.config.store_id.clone())
                .with("catalog", api.index.catalog())
                .with("judge_intake", api.judge.is_some());
            // Only a server with a folder reader has the key: every other's body is as before.
            if let Some(progress) = &api.records {
                status = status.with("records", records_json(progress));
            }
            Ok(Answer::json(status.text()))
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
            // A listing reads each run's documents as streams of small digests (`read.rs`), a few at once:
            // its working memory is their buffers, under its permit (the formula's `max_reads × D`), and
            // it reserves nothing; a body past `SMALL_BODY` overdraws the budget once written.
            let reserve = 0;
            api.read(
                || async move { Ok((reserve, ())) },
                |(), _| async {
                    let page = match api.index.runs_page(&runs).await? {
                        Some(page) => page,
                        None => api.reader.runs_page(&runs).await?,
                    };
                    let body = text_off_the_workers(move || {
                        let mut body = Json::obj().with("runs", Json::Arr(page.items));
                        if let Some(token) = page.next_page_token {
                            body.push("next_page_token", token);
                        }
                        body
                    })
                    .await?;
                    Ok(Answer::json(body))
                },
            )
            .await
        }
        ["v1", "runs", run_id, rest @ ..] => {
            if !possible_run_id(run_id) {
                return Err(ReadError::run_not_found(run_id));
            }
            run_path(api, run_id, rest, &query).await
        }
        _ => Err(not_found()),
    }
}

/// A file of the page (`--ui`, `crate::page`), or `404` for a path under `/ui/` that names none; `304` with no body
/// when `If-None-Match` names its tag. The query string is not read.
fn page_answer(path: &str, headers: &HeaderMap) -> Result<Answer, ReadError> {
    let file = crate::page::file_for(path).ok_or_else(|| ReadError::not_found("the page has no such file"))?;
    let tag = crate::page::etag(file);
    let unchanged = headers
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .any(|value| crate::page::matches(value, tag));
    Ok(Answer {
        status: if unchanged { 304 } else { 200 },
        content_type: file.content_type,
        body: Pieces::new(),
        bytes: if unchanged { None } else { Some(file.bytes) },
        headers: vec![
            ("cache-control", "no-cache".to_string()),
            ("etag", tag.to_string()),
            ("content-security-policy", crate::page::PAGE_CSP.to_string()),
            ("x-content-type-options", "nosniff".to_string()),
            ("referrer-policy", "no-referrer".to_string()),
        ],
        stream: None,
        budget: None,
    })
}

/// What a read of a run's summary reserves: nothing (its digests' buffers are under its permit, the
/// formula's `max_reads × D`; a body past `SMALL_BODY` overdraws the budget once written).
const SUMMARY_RESERVE: usize = 0;

async fn run_path(api: &Api, run_id: &str, rest: &[&str], query: &Query) -> Result<Answer, ReadError> {
    let reader = &api.reader;
    let found = |text: Option<String>| text.map(Answer::json);
    let summary = || async move { Ok((SUMMARY_RESERVE, ())) };
    match rest {
        [] => {
            query.only(&[])?;
            api.read(summary, |(), _| async {
                if let Some(answer) = found(api.index.run(run_id).await?) {
                    return Ok(answer);
                }
                found(reader.run_json(run_id).await?).ok_or_else(|| ReadError::run_not_found(run_id))
            })
            .await
        }
        ["ranks"] => {
            query.only(&["limit", "page_token"])?;
            let limit = query.int("limit", Some(1000), 1, 10_000)?.unwrap_or(1000) as usize;
            let after = ranks_token(run_id, query.get("page_token"))?;
            api.read(
                || async move { Ok((SUMMARY_RESERVE, ())) },
                |(), _| async move {
                    if let Some(answer) = found(api.index.ranks_page(run_id, limit, after).await?) {
                        return Ok(answer);
                    }
                    found(reader.ranks_json(run_id, limit, after).await?)
                        .ok_or_else(|| ReadError::run_not_found(run_id))
                },
            )
            .await
        }
        ["status"] => {
            query.only(&[])?;
            // The status is written as it is stored, compact, as it is read (`read::DocumentStream`): its
            // cost is a few pieces, whatever its size.
            api.read(
                || async move {
                    reader
                        .status_size(run_id)
                        .await?
                        .ok_or_else(|| ReadError::run_not_found(run_id))?;
                    Ok((STREAM_COST, ()))
                },
                |(), _| async move { Ok(Answer::streamed(reader.status_stream(run_id).await?)) },
            )
            .await
        }
        ["incidents"] => {
            query.only(&[])?;
            api.read(summary, |(), _| async {
                if let Some(answer) = found(api.index.incidents(run_id).await?) {
                    return Ok(answer);
                }
                found(reader.incidents_json(run_id).await?).ok_or_else(|| ReadError::run_not_found(run_id))
            })
            .await
        }
        ["ranks", rank, "report"] => {
            let rank = parse_rank(rank)?;
            query.only(&[])?;
            // A report is written from the store as it is stored, compact, as it is read, on either path
            // (the catalog's copy is the same document rewritten): its cost is a few pieces.
            api.read(
                || async move { Ok((STREAM_COST, ())) },
                |(), _| async move {
                    if reader.run_folders(run_id).await?.is_none() {
                        return Err(ReadError::run_not_found(run_id));
                    }
                    if !reader.has_rank(run_id, rank).await? {
                        return Err(ReadError::rank_not_found(run_id, rank));
                    }
                    reader
                        .report_stream(run_id, rank)
                        .await?
                        .map(Answer::streamed)
                        .ok_or_else(|| {
                            ReadError::not_found(format!("rank {rank} of run {run_id:?} has no incidents.json yet"))
                        })
                },
            )
            .await
        }
        ["ranks", rank, "router"] => {
            let rank = parse_rank(rank)?;
            let router = RouterQuery::parse(query)?;
            let router = &router;
            api.read(
                || async move {
                    if reader.run_folders(run_id).await?.is_none() {
                        return Err(ReadError::run_not_found(run_id));
                    }
                    if !reader.has_rank(run_id, rank).await? {
                        return Err(ReadError::rank_not_found(run_id, rank));
                    }
                    let prepared = reader.router_estimate(run_id, rank, router).await?;
                    Ok((prepared.cost(), prepared))
                },
                |prepared, _| async move {
                    Ok(Answer::json(
                        reader.router_prepared(router, api.held(run_id, rank), prepared).await?,
                    ))
                },
            )
            .await
        }
        ["ranks", rank, what @ ("series" | "rows")] => {
            let rank = parse_rank(rank)?;
            let checked = || async move {
                if reader.run_folders(run_id).await?.is_none() {
                    return Err(ReadError::run_not_found(run_id));
                }
                if !reader.has_rank(run_id, rank).await? {
                    return Err(ReadError::rank_not_found(run_id, rank));
                }
                Ok(())
            };
            if *what == "series" {
                let series = SeriesQuery::parse(query)?;
                let series = &series;
                api.read(
                    || async move {
                        checked().await?;
                        let prepared = reader.series_estimate(run_id, rank, series).await?;
                        Ok((prepared.cost(), prepared))
                    },
                    |prepared, _| async move {
                        let charge = SortCharge::new(&api.budget);
                        let body = reader
                            .series_prepared(
                                run_id,
                                rank,
                                series,
                                api.held(run_id, rank),
                                prepared,
                                charge.hold(api.budget.cap),
                            )
                            .await;
                        drop(charge);
                        Ok(Answer::json(body?))
                    },
                )
                .await
            } else {
                let rows = RowsQuery::parse(query)?;
                let rows = &rows;
                api.read(
                    || async move {
                        checked().await?;
                        let prepared = reader.rows_estimate(run_id, rank, rows).await?;
                        Ok((prepared.cost(), prepared))
                    },
                    |prepared, _| async move {
                        Ok(Answer::json(
                            reader
                                .rows_prepared(run_id, rank, rows, api.held(run_id, rank), prepared)
                                .await?,
                        ))
                    },
                )
                .await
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
    fn what_a_series_holds_to_sort_is_in_the_overdraft_lane_while_held_and_given_back_once() {
        let budget = Arc::new(Budget::new(100));
        let charge = SortCharge::new(&budget);
        let hold = charge.hold(100);
        (hold.charge)(30);
        assert_eq!(budget.lock().over, 30);
        (hold.charge)(10);
        assert_eq!(budget.lock().over, 30, "a smaller most charges nothing more");
        (hold.charge)(60);
        assert_eq!(budget.lock().over, 60);
        drop(charge);
        assert_eq!(budget.lock().over, 0);
        (hold.charge)(80);
        assert_eq!(
            budget.lock().over,
            0,
            "a charge after the request is dropped is not taken"
        );
    }

    /// The address `--http-listen` binds is a host the read API answers: 127.0.0.2 is taken by `check_loopback`, and
    /// until Dec 6, 2026 every request to the URL printed for it but `/healthz` was `403 host_not_allowed` (AUDIT.md
    /// B-5).
    #[test]
    fn the_address_listened_on_is_an_allowed_host() {
        for (listen, host) in [("127.0.0.2:50052", "127.0.0.2:50052"), ("127.0.0.9:1", "127.0.0.9")] {
            let config = HttpConfig {
                listen: listen.parse().unwrap(),
                ..HttpConfig::default()
            };
            let api = Api::new(config, Arc::new(object_store::memory::InMemory::new()), Path::from(""));
            let (parts, ()) = axum::http::Request::builder()
                .uri("/v1/runs")
                .header("host", host)
                .body(())
                .unwrap()
                .into_parts();
            assert!(check_host(&parts, &api.names).is_ok(), "{listen}");
            let (other, ()) = axum::http::Request::builder()
                .uri("/v1/runs")
                .header("host", "127.0.0.3")
                .body(())
                .unwrap()
                .into_parts();
            assert!(check_host(&other, &api.names).is_err(), "{listen}");
        }
    }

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
        // A sign is not a hex digit: "%+f" is three characters, not the byte 0x0F (u8::from_str_radix took the sign).
        assert_eq!(decode_segment("%+f").as_deref(), Some("%+f"));
        assert_eq!(decode_segment("%-0").as_deref(), Some("%-0"));
    }
}
