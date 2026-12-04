//! What Flight connections may hold, whoever opens them: a client without the token is refused only once it sends a
//! request, so before that, and while a message is on its way, the limits here are all that bound it (Dec 2, 2026).
//!
//! - At most `connections` are open at once (`--max-connections`, by default what the process may open less what is
//!   kept back for the store, at most 8,192): one more is closed as soon as it is accepted, and the server says so on
//!   standard error at once and then at most once a minute, with how many it has closed. An error accepting one (out
//!   of descriptors) waits 50 ms before the next accept, so the loop does not spin.
//! - A connection that has not sent the HTTP/2 preface and the header of its first frame (33 bytes) within
//!   `handshake` is closed (`--handshake-seconds`); under TLS the TLS handshake is given the same time, and what
//!   follows it inside TLS is not timed here.
//! - A connection has at most `streams` streams open (`--max-streams-per-connection`; none was set before, so a
//!   client could open any number on one connection), and HTTP/2's flow-control windows are fixed at [`WINDOW`] for
//!   a connection and for each stream (hyper's adaptive window grew them to 16 MiB), so a connection can make the
//!   server hold at most that much it has not read.
//! - A message of [`SMALL`] bytes or more is read only once its whole length is taken from one budget of
//!   `receive_bytes` across every stream (`--receive-mib`); one larger than the whole budget takes all of it, is
//!   read all the same, and is said once a stream ([`Receiving::too_large`]). Past the budget a new message waits
//!   until a message before it has been taken by its stream, and one that has waited `wait` (10 s) is refused with
//!   `RESOURCE_EXHAUSTED`, which
//!   a sender of the SDK retries from its offset, as it retries a full quota. A message holds its share until its
//!   stream asks for more (by then it has gone to the rank's buffer, counted in the quota, or been refused), and a
//!   stream asks for its share only when it holds none, so no stream waits holding any. A stream that waits holds
//!   its connection's window, though: a stream beside it on the same connection that holds a share cannot finish
//!   its message until the one waiting is refused. A sender of the SDK has one stream a connection.
//!
//! So what senders' messages hold at once is at most `receive_bytes` (or one message larger than it, read alone),
//! plus, per connection, its window unread, plus,
//! per stream, the HTTP/2 frame that began a message waiting for the budget (16 KiB) and what the server keeps of
//! the stream. Only a client allowed to send (on loopback with no token, or with the token) can make it hold that;
//! the figures measured are in the server's README ("What senders' connections may hold"). Before, 16 streams
//! sending 60 MiB of a message of 63 MiB held 967 MB, and nothing bounded more of them.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{ready, Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::Stream;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::{AcquireError, OwnedSemaphorePermit, Semaphore};
use tonic::codegen::{http, Service};
use tonic::server::NamedService;
use tonic::transport::server::{Connected, TcpConnectInfo, TcpIncoming};
use tonic::Status;

/// The flow-control window of a connection and of each of its streams, fixed.
pub const WINDOW: u32 = 1024 * 1024;
/// A message shorter than this is read without the budget: a heartbeat, a schema message.
pub const SMALL: usize = 16 * 1024;
/// HTTP/2's client preface (24 bytes) and a frame's header (9 bytes): what a client sends first.
const STARTED: usize = 33;

/// See the module's own words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub connections: usize,
    pub streams: u32,
    pub receive_bytes: u32,
    pub handshake: Duration,
    /// How long a message waits for the budget before it is refused.
    pub wait: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            connections: 1024,
            streams: 100,
            receive_bytes: 128 * 1024 * 1024,
            handshake: Duration::from_secs(10),
            wait: Duration::from_secs(10),
        }
    }
}

/// The accepted connections, at most `connections` open at once.
pub(super) struct Capped {
    inner: TcpIncoming,
    open: Arc<Semaphore>,
    handshake: Duration,
    pause: Option<Pin<Box<tokio::time::Sleep>>>,
    said: Option<Instant>,
    /// The cap, and the connections closed at it since the server started, and when that was last said.
    cap: usize,
    closed: u64,
    closed_said: Option<Instant>,
}

impl Capped {
    pub(super) fn new(inner: TcpIncoming, limits: &Limits) -> Self {
        Self {
            inner,
            open: Arc::new(Semaphore::new(limits.connections.max(1))),
            handshake: limits.handshake,
            pause: None,
            said: None,
            cap: limits.connections.max(1),
            closed: 0,
            closed_said: None,
        }
    }

    /// A connection closed at the cap: counted, and said at once the first time, then at most once a minute with the
    /// count. Nothing else shows it: a rank whose connections are all closed here is in no status until one is taken.
    fn closed_at_the_cap(&mut self) {
        self.closed += 1;
        if self
            .closed_said
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(60))
        {
            self.closed_said = Some(Instant::now());
            crate::say_err!(
                "tensorquill-server: a Flight connection was closed at once: {} are open, the most --max-connections \
                 takes; {} closed so far since the start. Its sender tries again later; a rank none of whose \
                 connections is taken is in no status (said at once, then at most once a minute)",
                self.cap,
                self.closed
            );
        }
    }

    fn say(&mut self, what: &str) {
        if self.said.is_none_or(|at| at.elapsed() >= Duration::from_secs(60)) {
            self.said = Some(Instant::now());
            crate::say_err!("tensorquill-server: {what} (said at most once a minute)");
        }
    }
}

impl Stream for Capped {
    type Item = io::Result<FlightIo>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if let Some(pause) = &mut this.pause {
                ready!(pause.as_mut().poll(cx));
                this.pause = None;
            }
            match ready!(Pin::new(&mut this.inner).poll_next(cx)) {
                None => return Poll::Ready(None),
                Some(Err(error)) => {
                    this.say(&format!("cannot accept a Flight connection: {error}"));
                    this.pause = Some(Box::pin(tokio::time::sleep(Duration::from_millis(50))));
                }
                Some(Ok(stream)) => match this.open.clone().try_acquire_owned() {
                    Ok(open) => return Poll::Ready(Some(Ok(FlightIo::new(stream, open, this.handshake)))),
                    Err(_) => {
                        drop(stream);
                        this.closed_at_the_cap();
                    }
                },
            }
        }
    }
}

/// An accepted connection: its place among the open ones, and until it has started speaking, its deadline.
pub struct FlightIo {
    stream: TcpStream,
    _open: OwnedSemaphorePermit,
    starting: Option<(usize, Pin<Box<tokio::time::Sleep>>)>,
}

impl FlightIo {
    fn new(stream: TcpStream, open: OwnedSemaphorePermit, handshake: Duration) -> Self {
        Self {
            stream,
            _open: open,
            starting: Some((0, Box::pin(tokio::time::sleep(handshake)))),
        }
    }
}

impl Connected for FlightIo {
    type ConnectInfo = TcpConnectInfo;

    fn connect_info(&self) -> TcpConnectInfo {
        self.stream.connect_info()
    }
}

impl AsyncRead for FlightIo {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let this = &mut *self;
        let before = buf.filled().len();
        match Pin::new(&mut this.stream).poll_read(cx, buf) {
            Poll::Pending => {
                if let Some((_, deadline)) = &mut this.starting {
                    if deadline.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "the connection did not start HTTP/2 within --handshake-seconds",
                        )));
                    }
                }
                Poll::Pending
            }
            Poll::Ready(Ok(())) => {
                if let Some((seen, _)) = &mut this.starting {
                    *seen += buf.filled().len() - before;
                    if *seen >= STARTED {
                        this.starting = None;
                    }
                }
                Poll::Ready(Ok(()))
            }
            failed => failed,
        }
    }
}

impl AsyncWrite for FlightIo {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

/// The budget of bytes of messages being received, the most one message takes of it, and how long one waits.
#[derive(Clone, Debug)]
pub struct ReceiveBudget {
    free: Arc<Semaphore>,
    most: u32,
    wait: Duration,
}

impl ReceiveBudget {
    pub fn new(limits: &Limits) -> Self {
        Self {
            free: Arc::new(Semaphore::new(limits.receive_bytes as usize)),
            most: limits.receive_bytes.max(1),
            wait: limits.wait,
        }
    }

    /// Bytes of the budget not held by a message now.
    pub fn free(&self) -> usize {
        self.free.available_permits()
    }
}

/// A service whose requests' bodies are read under a [`ReceiveBudget`].
#[derive(Clone)]
pub(super) struct Budgeted<S> {
    pub(super) inner: S,
    pub(super) budget: ReceiveBudget,
}

impl<S: NamedService> NamedService for Budgeted<S> {
    const NAME: &'static str = S::NAME;
}

impl<S> Service<http::Request<tonic::body::Body>> for Budgeted<S>
where
    S: Service<http::Request<tonic::body::Body>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<tonic::body::Body>) -> Self::Future {
        let budget = self.budget.clone();
        self.inner
            .call(request.map(|body| tonic::body::Body::new(Receiving::new(body, budget))))
    }
}

type Taking = Pin<Box<dyn Future<Output = Result<OwnedSemaphorePermit, AcquireError>> + Send>>;

/// A request's body, read message by message (gRPC's frames: a flag byte, a length of four bytes, the message)
/// under the budget.
struct Receiving {
    inner: tonic::body::Body,
    budget: ReceiveBudget,
    /// The message's header as far as it has come, and how many of its five bytes.
    header: [u8; 5],
    have: usize,
    /// The bytes of the message still to come once its header is whole.
    left: usize,
    /// The share the message being read needs and has not taken yet, its taking, and when it is refused.
    owed: Option<u32>,
    taking: Option<(Taking, Pin<Box<tokio::time::Sleep>>)>,
    /// The share of the message being read.
    held: Option<OwnedSemaphorePermit>,
    /// The shares of messages read whole, given back when the stream asks for more.
    done: Vec<OwnedSemaphorePermit>,
    /// Whether a message larger than the whole budget has been said on this stream ([`Receiving::too_large`]).
    said_too_large: bool,
}

impl Receiving {
    fn new(inner: tonic::body::Body, budget: ReceiveBudget) -> Self {
        Self {
            inner,
            budget,
            header: [0; 5],
            have: 0,
            left: 0,
            owed: None,
            taking: None,
            held: None,
            done: Vec::new(),
            said_too_large: false,
        }
    }

    /// A message of `length` bytes that, with its 5-byte gRPC header, is larger than the whole budget: it takes the
    /// whole budget once all of it is
    /// free and is read as any other, so the server holds the budget and the bytes beyond it while it is read. Said on
    /// standard error the first time on a stream, naming its size and the budget; never refused for it (from Dec 4,
    /// 2026; until then it was taken with no word). Only a budget below the largest message the server decodes
    /// (`server::MAX_MESSAGE_BYTES`, 64 MiB) can meet one; a message declared larger than that is refused by the
    /// decoder once read, so it is not said here (it is no message this server reads).
    fn too_large(&mut self, length: u32) {
        if self.said_too_large {
            return;
        }
        self.said_too_large = true;
        let most = self.budget.most;
        let framed = u64::from(length) + 5;
        crate::say_err!(
            "tensorquill-server: a message of {framed} bytes with its 5-byte header on a Flight stream is larger than \
             --receive-mib {} ({most} bytes): it is read once the whole budget is free, and holds it and {} bytes \
             beyond it while it is read; give a larger --receive-mib for messages this size (said once a stream)",
            most / (1024 * 1024),
            framed - u64::from(most)
        );
    }

    /// Follows the messages through `data`.
    fn read(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            if self.have < 5 {
                let take = (5 - self.have).min(data.len());
                self.header[self.have..self.have + take].copy_from_slice(&data[..take]);
                self.have += take;
                data = &data[take..];
                if self.have == 5 {
                    let length = u32::from_be_bytes([self.header[1], self.header[2], self.header[3], self.header[4]]);
                    self.left = length as usize;
                    if self.left >= SMALL {
                        if u64::from(length) + 5 > u64::from(self.budget.most)
                            && length as usize <= super::MAX_MESSAGE_BYTES
                        {
                            self.too_large(length);
                        }
                        self.owed = Some(length.saturating_add(5).min(self.budget.most));
                    }
                    if self.left == 0 {
                        self.whole();
                    }
                }
                continue;
            }
            let take = self.left.min(data.len());
            self.left -= take;
            data = &data[take..];
            if self.left == 0 {
                self.whole();
            }
        }
    }

    /// The message being read has come whole: its share is given back at the stream's next ask.
    fn whole(&mut self) {
        self.have = 0;
        self.owed = None;
        if let Some(held) = self.held.take() {
            self.done.push(held);
        }
    }
}

impl http_body::Body for Receiving {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Status>>> {
        let this = &mut *self;
        this.done.clear();
        if let Some(owed) = this.owed {
            let (free, wait) = (this.budget.free.clone(), this.budget.wait);
            let (taking, until) = this.taking.get_or_insert_with(|| {
                (
                    Box::pin(free.acquire_many_owned(owed)),
                    Box::pin(tokio::time::sleep(wait)),
                )
            });
            let taken = match taking.as_mut().poll(cx) {
                Poll::Ready(taken) => taken,
                Poll::Pending => {
                    ready!(until.as_mut().poll(cx));
                    this.taking = None;
                    return Poll::Ready(Some(Err(Status::resource_exhausted(format!(
                        "the server's budget for messages being received (--receive-mib) stayed full for {:.0} s: \
                         send the message again",
                        wait.as_secs_f64()
                    )))));
                }
            };
            this.taking = None;
            this.owed = None;
            this.held = Some(taken.map_err(|_| Status::internal("the receive budget was closed"))?);
        }
        let frame = ready!(Pin::new(&mut this.inner).poll_frame(cx));
        if let Some(Ok(frame)) = &frame {
            if let Some(data) = frame.data_ref() {
                this.read(data);
            }
        }
        Poll::Ready(frame)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}
