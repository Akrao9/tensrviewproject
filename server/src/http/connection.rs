//! One connection of the read API: what its stream, its timer and the service share ([`Shared`], `ConnState`), the
//! socket's send queue (`send_queue`, per platform), the connection's own timer (`watch`), and its stream with its
//! permit ([`TimedIo`], tokio's `AsyncRead` and `AsyncWrite`) and its address as the handler sees it
//! ([`Connection`], axum's `ConnectInfo`). As hyper keeps a connection's state in `proto/h1/conn.rs` (`Conn`) and tonic
//! the address a handler sees in `transport/server/conn.rs` (`Connected`, `TcpConnectInfo`).
//!
//! It uses tokio's I/O traits, `libc` for the send queue on Unix, the timeouts of the parent and the listener of its
//! sibling `listener`.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Instant;

use super::listener::Limited;
use super::Timeouts;

/// What a connection's stream, its timer and the service share. The phases come from what the service
/// sees, never from the bytes: a request is in progress from when the handler is called until its answer's
/// body has been taken whole by hyper and the connection then flushed; with none in progress the
/// connection is idle, and its first byte read since starts a request head.
pub(super) struct Shared {
    timeouts: Timeouts,
    state: std::sync::Mutex<ConnState>,
    changed: tokio::sync::Notify,
    /// The client has ended its side (its end of input was read), whether or not it was passed on to hyper: a
    /// judge's body read sees it ([`read_judge_body`]) while hyper does not.
    pub(super) ended: tokio::sync::watch::Sender<bool>,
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
    pub(super) fn answer_starts(&self, length: Option<usize>) {
        let mut state = self.lock();
        self.sample(&mut state);
        state.answer_at = Instant::now();
        state.answer_length = length.map(|length| length as u64);
        state.answer_acknowledged = state.written.saturating_sub(state.queued as u64);
    }

    /// How long the answer being written needs yet at the pace its client has taken it so far; none when
    /// its length or its pace is not known.
    pub(super) fn time_to_finish(&self) -> Option<Duration> {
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
    pub(super) fn begin(&self) {
        let mut state = self.lock();
        state.in_flight += 1;
        state.heads_begun += 1;
        state.head_since = None;
        drop(state);
        self.changed.notify_one();
    }

    /// A request's body has been taken whole by hyper (or dropped with the connection): its request ends
    /// at the next flush.
    pub(super) fn taken(&self) {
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
        {
            // SAFETY: the descriptor is the connection's own and still open: `closed` is set, under this lock,
            // before the stream that owns it is dropped.
            let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(self.fd) };
            let socket = socket2::SockRef::from(&fd);
            if abort {
                let _ = socket.set_linger(Some(Duration::ZERO));
                let _ = socket.shutdown(std::net::Shutdown::Read);
            } else {
                let _ = socket.shutdown(std::net::Shutdown::Both);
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
pub struct Connection(pub(super) Arc<Shared>);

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
    pub(super) fn new(stream: TcpStream, open: OwnedSemaphorePermit, timeouts: Timeouts) -> Self {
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
