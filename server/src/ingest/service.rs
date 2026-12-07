//! The Arrow Flight service ([`IngestService`]): `DoPut`, the actions (`heartbeat`, the judge's intake) and every other
//! call of `FlightService`, answered unimplemented, and the response stream of a `DoPut` ([`AckResponse`]) with the
//! guard that ends a stream's task ([`StreamEnd`]). It is the transport only, as arrow-flight keeps its server trait apart
//! from what serves it: every decision is the parent's ([`Ingest`](super::Ingest)), which this module calls and which
//! never calls back into it.

use super::heartbeat::kept_stack;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use arrow_flight::flight_service_server::FlightService;
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo, HandshakeRequest, HandshakeResponse,
    PollInfo, PutResult, SchemaResult, Ticket,
};
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{Request, Response, Status, Streaming};

use super::{
    integer_over, over_the_limit, AckSender, Heartbeat, Ingest, KeepaliveSlot, Key, StreamTally, NEXT_ACK, STREAM_FAULT,
};
use crate::watchdog::StreamClose;

/// How a `DoPut` stream ends whose request ended without error and whose response the transport dropped before its
/// end (`AckResponse`): as a stream whose connection closed.
const CONNECTION_GONE: &str = "the response was dropped before the call ended: its connection closed (a sender gone \
     that did not answer the keepalive pings, or one that left early) or the call was reset (a deadline that passed)";

/// A `DoPut` stream's response as the transport polls it. It says once whether it was polled to its end (`true`)
/// or dropped before (`false`), and keeps whether it is still held, for the stream's line.
///
/// A request body that ends is not enough to tell a sender's half-close from a connection that closed: when the
/// server closes a connection whose keepalive PING went unanswered, hyper ends each request body on it as if
/// the sender had half-closed (h2 resets its streams with `NO_ERROR`, which hyper 1.12 reads as the end of the
/// body), and a call reset by its sender with `NO_ERROR` reads the same. Its response tells them apart: after a
/// half-close the sender is still there to take the last acknowledgement and the call's end, so the transport
/// polls the response to its end; after a close, the response is dropped first.
struct AckResponse {
    acks: UnboundedReceiverStream<Result<PutResult, Status>>,
    /// The latest keep-alive answer not taken yet (`KeepaliveSlot`), given after the acknowledgements waiting.
    keepalive: Arc<KeepaliveSlot>,
    ended: Option<oneshot::Sender<bool>>,
    held: Arc<AtomicBool>,
}

impl futures::Stream for AckResponse {
    type Item = Result<PutResult, Status>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let next = match self.acks.poll_next_unpin(cx) {
            std::task::Poll::Ready(next) => next,
            std::task::Poll::Pending => {
                // Registered before the slot is looked at, so an answer offered meanwhile wakes this.
                self.keepalive.waker.register(cx.waker());
                return match self.keepalive.take() {
                    Some(answer) => std::task::Poll::Ready(Some(Ok(answer))),
                    None => std::task::Poll::Pending,
                };
            }
        };
        if next.is_none() {
            if let Some(ended) = self.ended.take() {
                let _ = ended.send(true);
            }
        }
        std::task::Poll::Ready(next)
    }
}

impl Drop for AckResponse {
    fn drop(&mut self) {
        self.held.store(false, Ordering::SeqCst);
        if let Some(ended) = self.ended.take() {
            let _ = ended.send(false);
        }
    }
}

/// Says on stderr how a `DoPut` stream ended (`Ingest::stream_closed`), once: when its task gives the
/// status, or, if the task panicked or was dropped before it could, when it goes.
struct StreamEnd {
    ingest: Arc<Ingest>,
    key: Option<Key>,
    tally: Arc<StreamTally>,
    /// The response is still held by the transport (`AckResponse`).
    response_held: Arc<AtomicBool>,
    /// Whether the response was held when the request ended without error: what the line says for such a stream,
    /// read before the response's end is waited for.
    held_at_end: Option<bool>,
    opened: Instant,
    said: bool,
}

impl StreamEnd {
    fn say(&mut self, status: Option<&Status>) {
        if std::mem::replace(&mut self.said, true) {
            return;
        }
        // Whether the response is open is read here, as the line is written, and means no more than
        // that. A client that resets its call (a deadline that passed) ends the request and has
        // its response dropped by the transport on another task, so such a call can be written as
        // open or as closed; a response written as open may close a moment later.
        let response_open = self
            .held_at_end
            .unwrap_or_else(|| self.response_held.load(Ordering::SeqCst));
        self.ingest.stream_closed(
            self.key.as_ref(),
            status,
            &self.tally,
            self.opened.elapsed(),
            response_open,
        );
    }
}

impl Drop for StreamEnd {
    fn drop(&mut self) {
        if !self.said {
            let status = if std::thread::panicking() {
                Status::internal("the stream's task panicked")
            } else {
                Status::aborted("the stream's task was dropped before it ended")
            };
            self.say(Some(&status));
        }
    }
}

/// The Flight service. Only `DoPut` is implemented.
pub struct IngestService {
    ingest: Arc<Ingest>,
}

impl IngestService {
    pub fn new(ingest: Arc<Ingest>) -> Self {
        Self { ingest }
    }
}

type Reply<T> = Result<Response<T>, Status>;
type ReplyStream<T> = BoxStream<'static, Result<T, Status>>;

fn unimplemented<T>() -> Reply<T> {
    Err(Status::unimplemented("tensorquill-server only accepts DoPut"))
}

#[tonic::async_trait]
impl FlightService for IngestService {
    type HandshakeStream = ReplyStream<HandshakeResponse>;
    type ListFlightsStream = ReplyStream<FlightInfo>;
    type DoGetStream = ReplyStream<FlightData>;
    type DoPutStream = ReplyStream<PutResult>;
    type DoActionStream = ReplyStream<arrow_flight::Result>;
    type ListActionsStream = ReplyStream<ActionType>;
    type DoExchangeStream = ReplyStream<FlightData>;

    async fn do_put(&self, request: Request<Streaming<FlightData>>) -> Reply<Self::DoPutStream> {
        let ingest = self.ingest.clone();
        let stream = request.into_inner();
        let (responses, acks) = mpsc::unbounded_channel();
        let (ended, response_ended) = oneshot::channel();
        let response_held = Arc::new(AtomicBool::new(true));
        let keepalive: Arc<KeepaliveSlot> = Arc::default();
        let response = AckResponse {
            acks: UnboundedReceiverStream::new(acks),
            keepalive: keepalive.clone(),
            ended: Some(ended),
            held: response_held.clone(),
        };
        let ack = AckSender {
            id: NEXT_ACK.fetch_add(1, Ordering::SeqCst),
            responses,
            keepalive,
            tally: Arc::new(StreamTally {
                acknowledged: std::sync::atomic::AtomicI64::new(-1),
                told: std::sync::atomic::AtomicI64::new(-1),
                claimed: std::sync::atomic::AtomicI64::new(-1),
                accepted: std::sync::atomic::AtomicI64::new(-1),
                ..StreamTally::default()
            }),
            idle_release: false,
        };
        tokio::spawn(async move {
            let mut end = StreamEnd {
                ingest: ingest.clone(),
                key: None,
                tally: ack.tally.clone(),
                response_held,
                held_at_end: None,
                opened: Instant::now(),
                said: false,
            };
            let stream_id = ingest.next_stream.fetch_add(1, Ordering::SeqCst);
            // A panic anywhere in the stream's task, the decode's too, is caught here (lane AR-4), so the
            // clean-up below runs as for any stream that ends in an error, and the client's call ends. The panic hook has
            // printed it, a fault of the server. Sound to catch (`AssertUnwindSafe`): what the task
            // may have left half changed is the rank's buffer, which `HeldBuffer` set back to what a
            // restart leaves as the panic unwound, before its lock was let go; the stream, its
            // decoder and the call are dropped; the mutexes the clean-up takes are taken whether a
            // panic poisoned them or not, each held only for one change of a map that a stop at any
            // point leaves whole.
            let run = std::panic::AssertUnwindSafe(ingest.run_stream(stream, &mut end.key, stream_id, &ack))
                .catch_unwind()
                .await;
            let panicked = run.is_err();
            let result = run.unwrap_or_else(|_| Err(Status::internal(STREAM_FAULT)));
            if panicked {
                // Told first: nothing below can then keep the call open, not even a clean-up that
                // panics in its turn.
                let _ = ack.responses.send(Err(Status::internal(STREAM_FAULT)));
            }
            match result {
                // The request ended with no error: a half-close, or the call's connection closed (`AckResponse`).
                // The response ends once no sender of it is left (this task's and the rank buffer's), and how it
                // ended decides: polled to its end, the stream ended as it ended; dropped, it is a stream whose
                // connection closed, as one that ends in an error, unless it carried the rank's end, which only
                // the sender sends and which counts once its rows are stored, as they are here.
                Ok(close) => {
                    end.held_at_end = Some(end.response_held.load(Ordering::SeqCst));
                    if let Some(key) = &end.key {
                        ingest.detach(key, &ack).await;
                    }
                    drop(ack);
                    let result = match (response_ended.await, close) {
                        (Ok(true), close) | (_, close @ StreamClose::Clean(Some(_))) => Ok(close),
                        _ => Err(Status::unavailable(CONNECTION_GONE)),
                    };
                    if let Some(key) = &end.key {
                        ingest.stream_ended(
                            key,
                            stream_id,
                            result.as_ref().map_or(StreamClose::Dropped, Clone::clone),
                        );
                    }
                    end.say(result.as_ref().err());
                }
                Err(status) => {
                    if let Some(key) = &end.key {
                        ingest.stream_ended(key, stream_id, StreamClose::Dropped);
                        ingest.detach(key, &ack).await;
                    }
                    end.say(Some(&status));
                    if !panicked {
                        let _ = ack.responses.send(Err(status));
                    }
                }
            }
        });
        Ok(Response::new(response.boxed()))
    }

    async fn handshake(&self, _: Request<Streaming<HandshakeRequest>>) -> Reply<Self::HandshakeStream> {
        unimplemented()
    }
    async fn list_flights(&self, _: Request<Criteria>) -> Reply<Self::ListFlightsStream> {
        unimplemented()
    }
    async fn get_flight_info(&self, _: Request<FlightDescriptor>) -> Reply<FlightInfo> {
        unimplemented()
    }
    async fn poll_flight_info(&self, _: Request<FlightDescriptor>) -> Reply<PollInfo> {
        unimplemented()
    }
    async fn get_schema(&self, _: Request<FlightDescriptor>) -> Reply<SchemaResult> {
        unimplemented()
    }
    async fn do_get(&self, _: Request<Ticket>) -> Reply<Self::DoGetStream> {
        unimplemented()
    }
    /// `heartbeat`: `{"run_id", "rank", "phase", "interval_seconds", "work", "stack", "attempt",
    /// "capture_stopped"}`, sent by the training process's own thread every few seconds, whether
    /// or not it is stepping. All but `run_id` and `rank` are optional (an older sender sends no
    /// `attempt` and no `capture_stopped`). A beat whose attempt is new and whose place in the
    /// rank's order cannot be stored is refused with `UNAVAILABLE` (contract 1).
    async fn do_action(&self, request: Request<Action>) -> Reply<Self::DoActionStream> {
        let action = request.into_inner();
        if action.r#type != "heartbeat" {
            return Err(Status::unimplemented(format!(
                "tensorquill-server knows the action `heartbeat`, not `{}`",
                action.r#type
            )));
        }
        let mut beat: Heartbeat = serde_json::from_slice(&action.body).map_err(|error| {
            match integer_over(&action.body, "rank", |rank| {
                rank < i64::from(crate::watchdog::MAX_RANKS)
            }) {
                Some(rank) => Status::invalid_argument(over_the_limit(rank, "the heartbeat is not taken")),
                None => Status::invalid_argument(format!("bad heartbeat: {error}")),
            }
        })?;
        if !crate::read::possible_run_id(&beat.run_id) || beat.rank < 0 {
            return Err(Status::invalid_argument("bad run_id or rank in the heartbeat"));
        }
        if !crate::watchdog::rank_taken(i64::from(beat.rank)) {
            return Err(Status::invalid_argument(over_the_limit(
                i64::from(beat.rank),
                "the heartbeat is not taken",
            )));
        }
        // A stack is what the sender says it is, so it is kept only as a JSON object of a
        // bounded size: it goes into the status file as it came.
        let stack = kept_stack(beat.stack.take(), action.body.len());
        self.ingest.beat(beat, stack).await?;
        let reply = arrow_flight::Result { body: "{}".into() };
        Ok(Response::new(futures::stream::once(async move { Ok(reply) }).boxed()))
    }
    async fn list_actions(&self, _: Request<Empty>) -> Reply<Self::ListActionsStream> {
        unimplemented()
    }
    async fn do_exchange(&self, _: Request<Streaming<FlightData>>) -> Reply<Self::DoExchangeStream> {
        unimplemented()
    }
}
