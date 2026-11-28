//! The read API over HTTP (`WAVE_AN_CONTRACT.md` sections 2.1, 2.2, 2.5, 6.2.1 and 6.3): one listener
//! beside Flight's, on loopback only in 0.1.0, serving `GET` with JSON bodies from `read.rs`.
//!
//! Every request but `/healthz` is checked for its `Host` and `Origin` (D23, Q23, Q24), since a page
//! in the user's browser can reach a loopback port by a name it rebinds to `127.0.0.1`; every answer,
//! refusals and errors included, refuses to be framed (D22, Q25); no answer carries a CORS header, so a
//! page of another origin cannot read one. Reads have no token in 0.1.0 (D15): `TENSORQUILL_TOKEN`
//! stays the `DoPut` token, and a request that carries one is answered as one that does not.
//!
//! The stack is axum 0.8.9 with `http1` and `tokio` only (D9): no `json`, `query` or `macros`
//! feature, so one fallback handler routes every request by its path, the query string is read with
//! `url::form_urlencoded` and JSON is written by `read::Json`. A request hyper cannot parse at all is
//! answered by hyper itself, without the JSON error or the two framing headers.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::response::Response;
use axum::Router;
use object_store::path::Path;
use object_store::ObjectStore;
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::read::{
    parse_rank, HeldRows, Json, Query, ReadError, RowsQuery, RunsListing, RunsQuery, SeriesQuery, StoreReader,
    StoreRuns, READ_API,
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

/// The read API's settings, with their defaults.
#[derive(Clone, Debug)]
pub struct HttpConfig {
    /// Where it listens: `--http-listen`. Loopback only in 0.1.0 (`check_loopback`).
    pub listen: SocketAddr,
    /// The names `--allow-host` adds to [`ALLOWED_HOSTS`], each as `allow_host_name` gives it.
    pub allow_hosts: Vec<String>,
    /// How many reads of the store run at once. A request past them waits for one, at most
    /// `busy_after`, and is then answered `503 busy` (section 2.5). 4 by default: not measured.
    pub max_reads: usize,
    /// 2 s (section 2.5).
    pub busy_after: Duration,
    /// `/healthz` answers `200 ok` when the store answered within this long, else asks it once and
    /// waits at most this long (section 6.3): `--store-retry-seconds`, 30 s by default.
    pub store_retry: Duration,
    /// `/v1/status`'s `store_id`, as the server read it at start (`Ingest::store_id`). A read never
    /// writes `store.json`.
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
            store_id: None,
            protocol: 0,
        }
    }
}

/// An address the read API may listen on in 0.1.0: loopback (`127.0.0.0/8` or `::1`), whatever the
/// token or `--allow-unauthenticated` say, since reads have no token before 0.2.0 (Q26). Flight's own
/// rule (`server::check_bind`) is not this one.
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
pub async fn bind(address: SocketAddr) -> Result<TcpListener, String> {
    TcpListener::bind(address).await.map_err(|error| {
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

/// A `Host` header's name, lowercased, an IPv6 address in its brackets; none for one that does not
/// parse (a port that is not a number, an empty name). A trailing dot parses, and names no allowed host.
/// The rule of `_host_name` in `sdk/tests/test_wave_an_contract.py`.
pub fn host_name(value: &str) -> Option<String> {
    let text = value.trim().to_ascii_lowercase();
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

/// An `Origin`'s host when its scheme is `http` or `https`, an IPv6 address in brackets; none for
/// `null` and anything else (Q24). The rule of `_origin_name` in the contract's test.
pub fn origin_name(value: &str) -> Option<String> {
    if value.trim() == "null" {
        return None;
    }
    let url = url::Url::parse(value.trim()).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    let host = url.host_str()?;
    if host.is_empty() {
        return None;
    }
    Some(host.to_ascii_lowercase())
}

/// The read API: its settings, the store it reads and the two seams of `read.rs`.
pub struct Api {
    config: HttpConfig,
    names: Vec<String>,
    reader: Arc<StoreReader>,
    runs: Arc<dyn RunsListing>,
    held: Option<Arc<dyn HeldRows>>,
    reads: Semaphore,
}

impl Api {
    /// The read API over `store` at `root`, answering from the store alone (section 2.6) and with
    /// `held: null` (section 4) until [`Api::with_runs`] and [`Api::with_held`] are given.
    pub fn new(config: HttpConfig, store: Arc<dyn ObjectStore>, root: Path) -> Self {
        let reader = Arc::new(StoreReader::new(store, root));
        let mut names: Vec<String> = ALLOWED_HOSTS.iter().map(|name| name.to_string()).collect();
        names.extend(config.allow_hosts.iter().map(|name| name.to_ascii_lowercase()));
        Self {
            reads: Semaphore::new(config.max_reads.max(1)),
            runs: Arc::new(StoreRuns::new(reader.clone())),
            held: None,
            names,
            reader,
            config,
        }
    }

    /// The source of `GET /v1/runs`: the catalog at the seam.
    pub fn with_runs(mut self, runs: Arc<dyn RunsListing>) -> Self {
        self.runs = runs;
        self
    }

    /// The source of `held`: lane FR-4's counters at the seam.
    pub fn with_held(mut self, held: Arc<dyn HeldRows>) -> Self {
        self.held = Some(held);
        self
    }

    fn held(&self, run_id: &str, rank: i32) -> Option<crate::read::Held> {
        self.held.as_ref().and_then(|held| held.held(run_id, rank))
    }

    async fn permit(&self) -> Result<SemaphorePermit<'_>, ReadError> {
        match tokio::time::timeout(self.config.busy_after, self.reads.acquire()).await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(error)) => Err(ReadError::internal(error)),
            Err(_) => Err(ReadError::busy(self.config.busy_after)),
        }
    }
}

/// Serves the read API on `listener` until `shutdown` resolves.
pub async fn serve(
    listener: TcpListener,
    api: Arc<Api>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let app = Router::new().fallback(handle).with_state(api);
    axum::serve(listener, app).with_graceful_shutdown(shutdown).await
}

async fn handle(State(api): State<Arc<Api>>, request: Request) -> Response {
    // The body is never read (every path is GET), and is not `Sync`: only the head is kept.
    let (request, _) = request.into_parts();
    let mut response = match answer(&api, &request).await {
        Ok(response) => response,
        Err(error) => {
            // Section 2.5: `internal` is anything else, and the log has the cause.
            if error.status == 500 {
                eprintln!("tensorquill-server: read API {}: {}", request.uri.path(), error.message);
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

fn json_response(status: u16, body: String) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn ok(body: Json) -> Response {
    json_response(200, body.text())
}

fn error_response(error: &ReadError) -> Response {
    let mut response = json_response(error.status, error.body());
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

/// The request's one `Host`, allowed (D23, Q23): none, several, or one that does not parse is
/// `400 bad_request` (RFC 9112, section 3.2); a name not allowed is `403 host_not_allowed`.
fn check_host(headers: &HeaderMap, names: &[String]) -> Result<(), ReadError> {
    let mut hosts = headers.get_all(header::HOST).iter();
    let (Some(host), None) = (hosts.next(), hosts.next()) else {
        return Err(ReadError::new(400, "bad_request", "a request needs one Host header"));
    };
    let text = host
        .to_str()
        .map_err(|_| ReadError::new(400, "bad_request", "the Host header is not text"))?;
    let name = host_name(text)
        .ok_or_else(|| ReadError::new(400, "bad_request", format!("the Host header {text:?} does not parse")))?;
    if names.contains(&name) {
        return Ok(());
    }
    Err(ReadError::new(
        403,
        "host_not_allowed",
        format!(
            "Host {text:?} is not one this server answers: localhost, 127.0.0.1, [::1], or a name given with --allow-host"
        ),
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

async fn health(api: &Api) -> Response {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
        - api.reader.last_answer_ms();
    let fresh = api.reader.last_answer_ms() > 0 && since <= api.config.store_retry.as_millis() as i64;
    let answered = fresh
        || tokio::time::timeout(api.config.store_retry, api.reader.probe())
            .await
            .unwrap_or(false);
    if answered {
        return Response::builder()
            .status(200)
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .body(Body::from("ok"))
            .unwrap_or_else(|_| Response::new(Body::empty()));
    }
    error_response(&ReadError::store(format!(
        "no answer within {:.0} s (--store-retry-seconds)",
        api.config.store_retry.as_secs_f64()
    )))
}

async fn answer(api: &Api, request: &Parts) -> Result<Response, ReadError> {
    if request.method != Method::GET && request.method != Method::HEAD {
        return Err(ReadError::new(
            405,
            "method_not_allowed",
            format!("{} is not served: every path of the read API is GET", request.method),
        ));
    }
    let path = request.uri.path();
    if path == "/healthz" {
        return Ok(health(api).await);
    }
    check_host(&request.headers, &api.names)?;
    check_origin(&request.headers, &api.names)?;
    let query = Query::parse(request.uri.query());
    let not_found = || ReadError::not_found(format!("the read API has no path {path:?}"));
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
            Ok(ok(Json::obj()
                .with("version", env!("CARGO_PKG_VERSION"))
                .with("protocol", api.config.protocol)
                .with("read_api", READ_API)
                .with("store_id", api.config.store_id.clone())
                .with("catalog", api.runs.catalog())))
        }
        ["v1", "runs"] => {
            query.only(&["project", "state", "limit", "page_token"])?;
            let runs = RunsQuery {
                project: query.get("project").map(str::to_string),
                state: query.get("state").map(str::to_string),
                limit: query.int("limit", Some(100), 1, 1000)?.unwrap_or(100) as usize,
                page_token: query.get("page_token").map(str::to_string),
            };
            let _permit = api.permit().await?;
            let page = api.runs.runs_page(&runs).await?;
            let mut body = Json::obj().with("runs", Json::Arr(page.items));
            if let Some(token) = page.next_page_token {
                body.push("next_page_token", token);
            }
            Ok(ok(body))
        }
        ["v1", "runs", run_id, rest @ ..] if !run_id.is_empty() => {
            let _permit = api.permit().await?;
            run_path(api, run_id, rest, &query).await
        }
        _ => Err(not_found()),
    }
}

async fn run_path(api: &Api, run_id: &str, rest: &[&str], query: &Query) -> Result<Response, ReadError> {
    let reader = &api.reader;
    if reader.run_folders(run_id).await?.is_none() {
        return Err(ReadError::run_not_found(run_id));
    }
    match rest {
        [] => {
            query.only(&[])?;
            Ok(ok(reader.run(run_id).await?))
        }
        ["ranks"] => {
            query.only(&["limit", "page_token"])?;
            let limit = query.int("limit", Some(1000), 1, 10_000)?.unwrap_or(1000) as usize;
            Ok(ok(reader.ranks_page(run_id, limit, query.get("page_token")).await?))
        }
        ["status"] => {
            query.only(&[])?;
            Ok(json_response(200, reader.status_text(run_id).await?))
        }
        ["incidents"] => {
            query.only(&[])?;
            Ok(ok(reader.incidents(run_id).await?))
        }
        ["ranks", rank, what @ ("report" | "series" | "rows")] => {
            let rank = parse_rank(rank)?;
            if !reader.has_rank(run_id, rank).await? {
                return Err(ReadError::rank_not_found(run_id, rank));
            }
            match *what {
                "report" => {
                    query.only(&[])?;
                    Ok(ok(reader.report(run_id, rank).await?))
                }
                "series" => {
                    let series = SeriesQuery::parse(query)?;
                    Ok(ok(reader.series(run_id, rank, &series, api.held(run_id, rank)).await?))
                }
                _ => {
                    let rows = RowsQuery::parse(query)?;
                    Ok(ok(reader.rows(run_id, rank, &rows, api.held(run_id, rank)).await?))
                }
            }
        }
        _ => Err(ReadError::not_found(format!(
            "the read API has no path under /v1/runs/{run_id} named {:?}",
            rest.join("/")
        ))),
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
        for bad in ["localhost:http", "localhost:", "", ":80", "[::1", "a:b:c"] {
            assert_eq!(host_name(bad), None, "{bad}");
        }
        assert_eq!(allow_host_name("Box.Lan").as_deref(), Ok("box.lan"));
        assert!(allow_host_name("box.lan:8080").is_err());
        assert!(allow_host_name("").is_err());
    }

    #[test]
    fn an_origin_names_its_host_for_http_and_https_only() {
        assert_eq!(origin_name("http://localhost:3000").as_deref(), Some("localhost"));
        assert_eq!(origin_name("http://[::1]:50052").as_deref(), Some("[::1]"));
        assert_eq!(origin_name("https://box.lan").as_deref(), Some("box.lan"));
        for bad in ["null", "file://", "ws://localhost", "not a url"] {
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
