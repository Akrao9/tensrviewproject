//! Listening, the Bearer-token check, and the rule for binding beyond loopback.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use arrow_flight::flight_service_server::FlightServiceServer;
use tokio::net::TcpListener;
use tonic::service::interceptor::InterceptedService;
use tonic::transport::server::TcpIncoming;
use tonic::transport::{Identity, Server, ServerTlsConfig};
use tonic::{Request, Status};

use crate::ingest::{Ingest, IngestService};
use crate::storage::Error;

mod limits;
pub use limits::{FlightIo, Limits, ReceiveBudget, SMALL, WINDOW};

/// A batch is at most 4 MiB of JSON lines on the sender; leave room for wide rows.
const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// A server that anyone on the network can reach must check a token of at least `judge::TOKEN_MIN` characters, unless
/// the operator says otherwise.
pub fn check_bind(address: &SocketAddr, token: Option<&str>, allow_unauthenticated: bool) -> Result<(), String> {
    let minimum = crate::judge::TOKEN_MIN;
    if !address.ip().is_loopback() {
        if let Some(tok) = token {
            if !tok.bytes().all(|byte| byte.is_ascii_graphic()) {
                return Err(format!(
                    "refusing to listen on {address} with a token holding a character that is not printable ASCII \
                     (a space or a control character among them)"
                ));
            }
            if tok.len() < minimum {
                return Err(format!(
                    "refusing to listen on {address} with a token of {} characters: beyond loopback TENSORQUILL_TOKEN needs at \
                     least {minimum}",
                    tok.len()
                ));
            }
        }
    }
    if address.ip().is_loopback() || token.is_some() || allow_unauthenticated {
        return Ok(());
    }
    Err(format!(
        "refusing to listen on {address} without authentication: set TENSORQUILL_TOKEN, \
         or pass --allow-unauthenticated, or listen on 127.0.0.1"
    ))
}

/// What the server says once at start when it listens beyond loopback with a token and no TLS: the token then travels
/// in cleartext, and anyone on the network path can read it and send rows. Said, not refused, so a setup that works
/// keeps working (from Dec 2, 2026).
pub fn cleartext_token(address: &SocketAddr, has_token: bool, has_tls: bool) -> Option<String> {
    (!address.ip().is_loopback() && has_token && !has_tls).then(|| {
        format!(
            "tensorquill-server: listening on {address} with a token and no TLS: the token travels in cleartext, and \
             anyone on the network path can read it and send rows; give --tls-cert and --tls-key (senders then use \
             grpcs://)"
        )
    })
}

fn check_token(request: Request<()>, token: Option<&str>) -> Result<Request<()>, Status> {
    let Some(token) = token else { return Ok(request) };
    let expected = format!("Bearer {token}");
    let given = request
        .metadata()
        .get("authorization")
        .map(|value| value.as_bytes())
        .unwrap_or_default();
    // Compared in constant time for equal lengths (aws-lc's CRYPTO_memcmp), so the time taken does not reveal how much
    // of a guess was right; a guess of another length is refused at once.
    if aws_lc_rs::constant_time::verify_slices_are_equal(given, expected.as_bytes()).is_ok() {
        Ok(request)
    } else {
        Err(Status::unauthenticated("missing or wrong Bearer token"))
    }
}

pub struct Tls {
    pub certificate_pem: Vec<u8>,
    pub key_pem: Vec<u8>,
}

/// `--keepalive-seconds`'s default: an HTTP/2 PING on a connection that has had nothing from its sender for this
/// long. A sender's client pings every 30 s itself (`flight.py`) and sends a batch at every flush, so a sender that is
/// there is seldom pinged.
pub const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
/// `--keepalive-timeout-seconds`'s default: a PING not answered within this long closes the connection.
pub const DEFAULT_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(20);

/// How the server finds a sender that went away without closing its connection: a host cut off from the network or
/// powered off, or a process stopped whole (SIGSTOP), sends no FIN and no RST, so without these a stream of it stays
/// open on the server for as long as one waits. A connection whose sender has sent nothing for `interval` is sent an
/// HTTP/2 PING, and one not answered within `timeout` is closed; its streams then end as a stream whose connection
/// closed does (`ingest::IngestService::do_put`), so the rank reads `reconnecting` and then `lost`. A sender that
/// is there answers from its gRPC library's own threads, whatever its training thread is doing.
///
/// TCP keepalive is set as well, idle for `interval` and then probes for about `timeout`, meant for a connection that
/// is not yet speaking HTTP/2 (the PINGs start once its handshake is done) and as a second check; while a PING is
/// unanswered, TCP sends no probes of its own. It was seen set on the server's sockets (`ss` in a Linux container,
/// Dec 1, 2026); a peer found gone by it alone was not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keepalive {
    /// None: no PING and no TCP keepalive, as before Dec 1, 2026 (`--keepalive-seconds 0`).
    pub interval: Option<Duration>,
    /// How long a PING's answer is waited for. It may be longer than `interval`: hyper sends no second PING while
    /// one is outstanding, so a sender gone is found `interval` and then `timeout` after it last sent.
    pub timeout: Duration,
}

impl Default for Keepalive {
    fn default() -> Self {
        Self {
            interval: Some(DEFAULT_KEEPALIVE_INTERVAL),
            timeout: DEFAULT_KEEPALIVE_TIMEOUT,
        }
    }
}

impl Keepalive {
    /// TCP keepalive: idle time, the time between probes and how many are sent, each in whole seconds of at least
    /// one, as the kernel takes them: four probes spread over the timeout.
    fn tcp(&self) -> (Option<Duration>, Option<Duration>, Option<u32>) {
        const PROBES: u32 = 4;
        let whole = |duration: Duration| Duration::from_secs(duration.as_secs_f64().ceil().max(1.0) as u64);
        match self.interval {
            Some(interval) => (Some(whole(interval)), Some(whole(self.timeout / PROBES)), Some(PROBES)),
            None => (None, None, None),
        }
    }
}

/// Serves `DoPut` on `listener` until `shutdown` resolves, with the default keepalive.
pub async fn serve(
    listener: TcpListener,
    ingest: Arc<Ingest>,
    token: Option<String>,
    tls: Option<Tls>,
    shutdown: impl Future<Output = ()>,
) -> Result<(), Error> {
    serve_with(listener, ingest, token, tls, Keepalive::default(), shutdown).await
}

/// Serves `DoPut` on `listener` until `shutdown` resolves, finding senders that went away by `keepalive`.
pub async fn serve_with(
    listener: TcpListener,
    ingest: Arc<Ingest>,
    token: Option<String>,
    tls: Option<Tls>,
    keepalive: Keepalive,
    shutdown: impl Future<Output = ()>,
) -> Result<(), Error> {
    let limits = Limits::default();
    let budget = ReceiveBudget::new(&limits);
    serve_limited(listener, ingest, token, tls, keepalive, limits, budget, shutdown).await
}

/// [`serve_with`] under `limits` (`server::limits`), reading messages under `budget` (made of `limits`; given apart
/// so that a caller can watch it).
#[allow(clippy::too_many_arguments)]
pub async fn serve_limited(
    listener: TcpListener,
    ingest: Arc<Ingest>,
    token: Option<String>,
    tls: Option<Tls>,
    keepalive: Keepalive,
    limits: Limits,
    budget: ReceiveBudget,
    shutdown: impl Future<Output = ()>,
) -> Result<(), Error> {
    let service = FlightServiceServer::new(IngestService::new(ingest)).max_decoding_message_size(MAX_MESSAGE_BYTES);
    let service = InterceptedService::new(service, move |request| check_token(request, token.as_deref()));
    let service = limits::Budgeted { inner: service, budget };
    let mut builder = Server::builder()
        .tcp_nodelay(true)
        .http2_adaptive_window(Some(false))
        .initial_connection_window_size(WINDOW)
        .initial_stream_window_size(WINDOW)
        .max_concurrent_streams(limits.streams)
        .http2_keepalive_interval(keepalive.interval)
        .http2_keepalive_timeout(Some(keepalive.timeout));
    if let Some(tls) = tls {
        let identity = Identity::from_pem(tls.certificate_pem, tls.key_pem);
        builder = builder.tls_config(ServerTlsConfig::new().identity(identity).timeout(limits.handshake))?;
    }
    // The builder's TCP options are not applied to connections from an incoming stream given to it (tonic 0.14's
    // `serve_with_incoming_shutdown`): the keepalive is set on the incoming stream itself. Its TCP_NODELAY is left
    // unset, as it was.
    let (idle, between, probes) = keepalive.tcp();
    let incoming = TcpIncoming::from(listener)
        .with_keepalive(idle)
        .with_keepalive_interval(between)
        .with_keepalive_retries(probes);
    let incoming = limits::Capped::new(incoming, &limits);
    builder
        .add_service(service)
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_loopback_bind_needs_a_token_or_an_explicit_flag() {
        let public: SocketAddr = "0.0.0.0:50051".parse().unwrap();
        let loopback: SocketAddr = "127.0.0.1:50051".parse().unwrap();
        let loopback6: SocketAddr = "[::1]:50051".parse().unwrap();
        let long = "t".repeat(crate::judge::TOKEN_MIN);
        assert!(check_bind(&public, None, false).is_err());
        assert!(check_bind(&public, Some(&long), false).is_ok());
        assert!(check_bind(&public, None, true).is_ok());
        assert!(check_bind(&loopback, None, false).is_ok());
        assert!(check_bind(&loopback6, None, false).is_ok());
    }

    /// Beyond loopback a sender's token needs as many characters as the judge's (`judge::TOKEN_MIN`, 32; `serve`
    /// makes one of 43), so a guessable one is not all that guards a listener anyone on the network can reach; on
    /// loopback any token is taken as before (AUDIT.md A-9, Dec 6, 2026).
    #[test]
    fn a_short_token_is_refused_beyond_loopback_only() {
        let public: SocketAddr = "0.0.0.0:50051".parse().unwrap();
        let loopback: SocketAddr = "127.0.0.1:50051".parse().unwrap();
        let short = "t".repeat(crate::judge::TOKEN_MIN - 1);
        let refused = check_bind(&public, Some(&short), false).unwrap_err();
        assert!(
            refused.contains("31 characters") && refused.contains("at least 32"),
            "{refused}"
        );
        assert!(!refused.contains(&short), "{refused}");
        assert!(check_bind(&public, Some("x"), false).is_err());
        assert!(check_bind(&loopback, Some("x"), false).is_ok());
        // --allow-unauthenticated does not let a short token through: a token given is checked.
        assert!(check_bind(&public, Some(&short), true).is_err());
        // Whitespace or control characters are refused beyond loopback even at TOKEN_MIN length.
        let spaces = " ".repeat(crate::judge::TOKEN_MIN);
        assert!(check_bind(&public, Some(&spaces), false).is_err());
        let with_tab = format!("{}\t", "t".repeat(crate::judge::TOKEN_MIN - 1));
        assert!(check_bind(&public, Some(&with_tab), false).is_err());
    }

    #[test]
    fn a_token_beyond_loopback_without_tls_is_said_and_not_refused() {
        let public: SocketAddr = "0.0.0.0:50051".parse().unwrap();
        let host: SocketAddr = "192.0.2.7:50051".parse().unwrap();
        let loopback: SocketAddr = "127.0.0.1:50051".parse().unwrap();
        let loopback6: SocketAddr = "[::1]:50051".parse().unwrap();
        for address in [public, host] {
            assert!(cleartext_token(&address, true, false).is_some_and(|line| line.contains("cleartext")));
            assert!(check_bind(&address, Some(&"t".repeat(crate::judge::TOKEN_MIN)), false).is_ok());
            assert_eq!(cleartext_token(&address, true, true), None);
            assert_eq!(cleartext_token(&address, false, false), None);
        }
        for address in [loopback, loopback6] {
            assert_eq!(cleartext_token(&address, true, false), None);
        }
    }

    #[test]
    fn token_comparison() {
        let given = |value: &str| {
            let mut request = Request::new(());
            request.metadata_mut().insert("authorization", value.parse().unwrap());
            check_token(request, Some("abc")).is_ok()
        };
        assert!(given("Bearer abc"));
        assert!(!given("Bearer abd"));
        assert!(!given("Bearer abcd"));
        assert!(check_token(Request::new(()), Some("abc")).is_err());
    }
}
