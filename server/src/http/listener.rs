//! The listener with a cap on open connections ([`Limited`], axum's `Listener`): a connection past the cap is answered by
//! a small task of its own, `/healthz` as health is answered and any other request `503 busy`, at most
//! `REFUSALS_AT_ONCE` at a time (`refuse`, `refusal`, `raw_answer`). As axum keeps its `Listener` in
//! `serve/listener.rs` beside `serve/mod.rs`.
//!
//! It uses tokio's listener and semaphore, the connection's stream (`TimedIo`), timeouts, framing headers and `Api` of
//! the parent, and `/healthz`'s answer of its sibling `routes`.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio::time::Instant;

use crate::read::ReadError;

use super::routes::health_answer;
use super::{Api, TimedIo, Timeouts, FRAME_HEADERS};

/// Connections past the cap answered at once (`/healthz` as health is answered, any other request
/// `503 busy`). When all are taken, a new one takes the place of the oldest that has sent nothing; past
/// that, a connection is closed unanswered.
const REFUSALS_AT_ONCE: usize = 32;

/// How long a connection past the cap is given to send its request head before it is told `503 busy`.
const REFUSAL_READ: Duration = Duration::from_millis(300);

/// One connection past the cap being answered: what it has sent so far, when it came, and its task.
pub(super) struct Refusal {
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
pub(super) struct Limited {
    pub(super) listener: TcpListener,
    pub(super) open: Arc<Semaphore>,
    pub(super) refusing: Arc<std::sync::Mutex<Vec<Refusal>>>,
    pub(super) timeouts: Timeouts,
    pub(super) api: Arc<Api>,
}

/// What a connection past the cap is told when it asks for anything but `/healthz`.
fn refusal() -> Vec<u8> {
    let body = ReadError::busy(Duration::ZERO).body().replace(
        "every read was in use for 0.0 s",
        "every connection of the read API is in use",
    );
    raw_answer("503 Service Unavailable", "application/json", body.as_bytes(), true)
}

/// An answer written by hand, with the framing headers, closing the connection.
fn raw_answer(status: &str, content_type: &str, body: &[u8], retry: bool) -> Vec<u8> {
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
    bytes.extend(body);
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
                &answer.body.into_pieces().concat(),
                false,
            ),
            Err(error) => raw_answer(
                "503 Service Unavailable",
                "application/json",
                error.body().as_bytes(),
                false,
            ),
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
