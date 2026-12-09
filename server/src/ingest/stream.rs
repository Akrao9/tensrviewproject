//! One `DoPut` stream of a rank, from its first message to its end line: the stream's task ([`Ingest::run_stream`]),
//! which reads one message ahead of the batch it takes ([`Ingest::take_batch`], a keep-alive read ahead answered at once,
//! `Ingest::keepalive_ahead`, `Ingest::answer_keepalive`), stores the run's manifest (`Ingest::store_manifest`), and at
//! its end stops acknowledging on it (`Ingest::detach`), tells the watchdog how it ended (`Ingest::stream_ended`,
//! `Ingest::reconcile_streams`) and writes its line on stderr (`Ingest::stream_closed`). Taking a batch's rows is
//! [`accept`](super::accept)'s; this module may use the parent's types and methods, the decoder
//! ([`decode`](super::decode)), the batch's metadata ([`metadata`](super::metadata)) and the proof's.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use arrow::record_batch::RecordBatch;
use arrow_flight::decode::{DecodedFlightData, DecodedPayload};
use arrow_flight::FlightData;
use futures::StreamExt;
use tonic::{Status, Streaming};

#[cfg(test)]
use super::injected;
use super::{
    after_a_fault, batch_metadata, check_unique_fields, end_keys, keepalive_of, parse_descriptor, proving, put_result,
    AckSender, Charge, Comeback, Decoder, Ingest, Key, OpenStream, StreamTally, MANIFEST_MAX_BYTES,
};
use crate::lock::locked;
use crate::watchdog::{RankEnd, StreamClose};

impl Ingest {
    /// A `DoPut` stream ended, with `status` (`None`: cleanly, once the request had ended). One line
    /// on stderr per ended stream (lane AD2; until Nov 21, 2026 only a stream that ended in an error
    /// had one, at most one per `STREAM_ERROR_LOG_INTERVAL` across the server, and the three runs in the
    /// plan whose streams ended with an h2 error were left with no cause): the run, the rank, the gRPC
    /// code and message, the cause the transport gave, the batches, rows and bytes received, the
    /// last offset acknowledged on the stream, whether the request had ended first (a half-close,
    /// or a reset hyper reads as one: a call whose deadline passed reads so, and is passed to the
    /// watchdog as a clean end, as before), whether the response was open when the line was
    /// written (the state seen then and no more: after a reset the transport closes the response
    /// on its own task, so such a call is written either way), and how long the stream was open. A rank's clean ends get at most one
    /// line per `STREAM_ERROR_LOG_INTERVAL`, and its errors, apart, as many; the ones held back are
    /// counted in the next. A stream that never named its rank shares one limit with every other.
    /// The message of a refused request is cut at its first `: `, after which a decoder's or JSON
    /// parser's words can quote the bytes the sender sent (RUST-18), and has no cause. An error is
    /// also counted in `stream_errors`.
    pub(super) fn stream_closed(
        &self,
        key: Option<&Key>,
        status: Option<&Status>,
        tally: &StreamTally,
        open: Duration,
        response_open: bool,
    ) {
        if status.is_some() {
            self.stream_errors.fetch_add(1, Ordering::SeqCst);
        }
        let now = Instant::now();
        let due = match key {
            Some(key) => locked(&self.end_log)
                .entry((key.clone(), status.is_some()))
                .or_default()
                .due(now),
            None => locked(&self.error_log).due(now),
        };
        let Some(held) = due else {
            return;
        };
        let stream = key.map_or_else(
            || "a stream that named no run".to_string(),
            |(run_id, rank)| format!("the stream of {run_id} rank {rank}"),
        );
        let how = match status {
            None => "ended (code Ok)".to_string(),
            Some(status) => {
                let message = status.message();
                let refused = status.code() == tonic::Code::InvalidArgument;
                let message = if refused {
                    message.split(": ").next().unwrap_or_default()
                } else {
                    message
                };
                let message: String = message.chars().take(200).collect();
                // The transport's own errors under the status: hyper's, then h2's or the socket's. A
                // status can wrap another whose words hold the whole message again; it is left out.
                let mut causes: Vec<String> = Vec::new();
                let mut source = std::error::Error::source(status);
                while let (false, Some(error)) = (refused, source) {
                    let words = error.to_string();
                    if !words.contains(status.message()) && !causes.contains(&words) {
                        causes.push(words);
                    }
                    source = error.source();
                }
                let cause: String = causes.join(": ").chars().take(300).collect();
                let cause = if cause.is_empty() {
                    String::new()
                } else {
                    format!(" (cause: {cause})")
                };
                format!("ended in an error (code {:?}): {message}{cause}", status.code())
            }
        };
        let acknowledged = match tally.acknowledged.load(Ordering::SeqCst) {
            offset if offset >= 0 => format!("acknowledged to offset {offset}"),
            _ => "nothing acknowledged".to_string(),
        };
        let held = match (held, status.is_some()) {
            (0, _) => String::new(),
            (held, true) => format!("; {held} more stream errors of this rank since the last line"),
            (held, false) => format!("; {held} more clean ends of this rank since the last line"),
        };
        crate::say_err!(
            "tensorquill-server: {stream} {how}; received {} batches, {} rows, {} bytes; {acknowledged}; the request {} ended first; the response was {}; open {:.1} s{held}",
            tally.batches.load(Ordering::SeqCst),
            tally.rows.load(Ordering::SeqCst),
            tally.bytes.load(Ordering::SeqCst),
            if tally.half_closed.load(Ordering::SeqCst) { "had" } else { "had not" },
            if response_open { "open" } else { "closed" },
            open.as_secs_f64(),
        );
    }

    /// Stops acknowledging on a stream that has ended, which also lets its response end. The
    /// offset it was owed goes with it: the next stream is told only its own (L4).
    pub(super) async fn detach(&self, key: &Key, ack: &AckSender) {
        let buffer = self.buffer(key);
        let mut buffer = self.hold(&buffer).await;
        if let Some(at) = buffer.owed.iter().position(|owed| owed.ack.same_channel(ack)) {
            buffer.owed.remove(at);
        }
        // Its counts not told go (another stream's stay); its rows waiting are stored and recorded, uncounted.
        proving::forget(&mut buffer, ack.id);
    }

    pub(super) async fn run_stream(
        &self,
        mut stream: Streaming<FlightData>,
        key: &mut Option<Key>,
        stream_id: u64,
        ack: &AckSender,
    ) -> Result<StreamClose, Status> {
        let mut decoder = Decoder::new();
        let mut named = false;
        // The end message (section 9 of the folder route's page): whether a batch declared it, and the
        // last end sent. It counts only once the request has ended without error and the rank's rows
        // are stored, below; on any error before that the stream is no end.
        let (mut declared, mut rank_end) = (false, None);
        let tally = &ack.tally;
        // A message read while the batch before it is still being taken (`queued`), and whether the request ended
        // then: the take is never dropped half done, and only one message is read ahead of it, so a keep-alive behind
        // a batch waiting on a slow store is answered at once (lane S2, contract point 9) and anything else waits its
        // turn in order.
        let mut queued: Option<Result<DecodedFlightData, Status>> = None;
        // The quota's charge of the message read ahead (decided Dec 5, 2026), given back once it is taken in turn.
        let mut queued_charge = Charge {
            used: &self.used,
            bytes: 0,
        };
        let mut ended = false;
        loop {
            let message = match queued.take() {
                Some(message) => {
                    queued_charge.release();
                    message?
                }
                None if ended => break,
                None => {
                    let Some(data) = stream.next().await else { break };
                    self.messages.fetch_add(1, Ordering::SeqCst);
                    // A message is read from the transport first, then decoded on its own (`Decoder`). A malformed
                    // batch ends the stream here with `INVALID_ARGUMENT`, before anything of it is counted,
                    // placed or kept, and `do_put` cleans up as for any stream that ends in an error.
                    let message = decoder.decode(data?)?;
                    let inner = &message.inner;
                    let bytes = inner.data_header.len() + inner.data_body.len() + inner.app_metadata.len();
                    tally.bytes.fetch_add(bytes as u64, Ordering::SeqCst);
                    message
                }
            };
            if key.is_none() {
                if let Some(descriptor) = &message.inner.flight_descriptor {
                    let parsed = parse_descriptor(descriptor)?;
                    // A stream is told to the watchdog at its opening, whatever its run's history; one of
                    // a rank of a run this server let go of brings the run back first, every rank it named
                    // with it, from what is remembered of it (`told`; nothing is read from the store).
                    self.told(&parsed, Comeback::Unknown, || {
                        self.watchdog.stream_opened(&parsed, Instant::now())
                    });
                    let mut streams = locked(&self.streams);
                    streams.entry(parsed.clone()).or_default().push(OpenStream {
                        id: stream_id,
                        attempt: None,
                        counted: true,
                    });
                    *key = Some(parsed);
                    #[cfg(test)]
                    injected::here(&key.as_ref().unwrap().0, injected::Point::HoldingStreams);
                    drop(streams);
                }
            }
            let DecodedPayload::RecordBatch(batch) = message.payload else {
                continue;
            };
            tally.batches.fetch_add(1, Ordering::SeqCst);
            tally.rows.fetch_add(batch.num_rows() as u64, Ordering::SeqCst);
            let key = key
                .as_ref()
                .ok_or_else(|| Status::invalid_argument("the first message needs a FlightDescriptor"))?;
            // The message read ahead of this batch is charged to the quota as it is read (decided Dec 5, 2026). Nothing
            // is read ahead until the batch has been taking 20 ms (a batch taken at once reads nothing ahead, and its
            // own charges come first) and the quota has room for a message of this batch's size; with the quota full
            // the stream waits there, looking again every 20 ms. A message read is charged whole.
            let inner = &message.inner;
            let allowance = inner.data_header.len() + inner.data_body.len() + inner.app_metadata.len();
            let mut armed = false;
            let take = self.take_batch(
                key,
                Some(stream_id),
                &mut named,
                batch,
                &message.inner.app_metadata,
                ack,
            );
            tokio::pin!(take);
            let (declares, end) = loop {
                tokio::select! {
                    biased;
                    taken = &mut take => break taken?,
                    _ = tokio::time::sleep(Duration::from_millis(20)), if queued.is_none() && !ended && !armed => {
                        armed = self.quota_room(allowance);
                    }
                    next = stream.next(), if queued.is_none() && !ended && armed => match next {
                        None => ended = true,
                        Some(data) => match data.and_then(|data| {
                            self.messages.fetch_add(1, Ordering::SeqCst);
                            decoder.decode(data)
                        }) {
                            Ok(message) => {
                                let inner = &message.inner;
                                let bytes = inner.data_header.len() + inner.data_body.len() + inner.app_metadata.len();
                                tally.bytes.fetch_add(bytes as u64, Ordering::SeqCst);
                                match self.keepalive_ahead(key, &message) {
                                    Some(keepalive) => {
                                        tally.batches.fetch_add(1, Ordering::SeqCst);
                                        self.answer_keepalive(keepalive, ack);
                                    }
                                    None => {
                                        // Charged whole, read already; given back when it is taken in turn.
                                        self.used.fetch_add(bytes, Ordering::SeqCst);
                                        queued_charge.bytes = bytes;
                                        queued = Some(Ok(message));
                                    }
                                }
                            }
                            Err(status) => queued = Some(Err(status)),
                        },
                    },
                }
            };
            declared |= declares;
            if let Some(end) = end {
                rank_end = Some(end);
            }
        }
        tally.half_closed.store(true, Ordering::SeqCst);
        if let Some(key) = key {
            if tally.faults.load(Ordering::SeqCst) != 0 {
                after_a_fault(&*self.buffer(key).lock().await, tally)?;
            }
            self.flush_key(key).await?; // end of stream
        }
        Ok(match (rank_end, declared) {
            (Some(end), _) => StreamClose::Clean(Some(end)),
            (None, true) => StreamClose::DeclaredWithoutEnd,
            (None, false) => StreamClose::Clean(None),
        })
    }

    /// One batch of a rank, as a stream takes it: its metadata read and checked against the rank, the
    /// attempt its first batch names placed as a claim (`named`; `stream_id` is the stream's, none for
    /// the folder's rows), the rows taken (`accept`), and its run manifest stored. Returns the end
    /// message's keys (`end_keys`), read once the batch is taken.
    pub(super) async fn take_batch(
        &self,
        key: &Key,
        stream_id: Option<u64>,
        named: &mut bool,
        batch: RecordBatch,
        app_metadata: &[u8],
        ack: &AckSender,
    ) -> Result<(bool, Option<RankEnd>), Status> {
        let mut metadata = batch_metadata(key, app_metadata)?;
        check_unique_fields(&batch)?;
        // A keep-alive is answered here, before anything of the batch is placed or taken: no lock, no store, no
        // watermark, and nothing told to the watchdog beyond the message having been received.
        if let Some(keepalive) = keepalive_of(&batch, &metadata) {
            self.answer_keepalive(keepalive, ack);
            return Ok((false, None));
        }
        if let (false, Some(sender)) = (*named, metadata.sender_attempt) {
            // The first batch names the attempt whose process sends the stream: a claim, placed in the rank's
            // order and then told to the watchdog as a heartbeat's attempt is (`attempt_seen`), so a newer
            // attempt owns the rank from its stream's first batch, a store query or a batch of an earlier
            // attempt's rows alike, as the order stored says and a restart reads. (Until Dec 3, 2026 the claim
            // was only placed: `attempts.json` named the newer attempt while the status went on showing the
            // earlier one and its `last_step` until a row of the newer attempt came, or the server started again.)
            self.place(key, Some(sender), &[]).await?;
            self.told(key, Comeback::Attempt(sender), || {
                self.watchdog.attempt_seen(key, sender, Instant::now())
            });
            if let Some(stream_id) = stream_id {
                if let Some(open) = locked(&self.streams)
                    .get_mut(key)
                    .and_then(|streams| streams.iter_mut().find(|open| open.id == stream_id))
                {
                    open.attempt = Some(sender);
                }
            }
            *named = true;
            self.reconcile_streams(key);
        }
        let question = batch.num_rows() == 0 && metadata.end_byte_offset == 0;
        self.accept(key, batch, &metadata, ack).await?;
        if !question {
            ack.tally.accepted.store(metadata.end_byte_offset, Ordering::SeqCst);
        }
        // After the rows, which matter more: a manifest that cannot be stored never
        // refuses a batch.
        if let Some(manifest) = metadata.run_manifest.take() {
            self.store_manifest(&key.0, manifest).await;
        }
        Ok(end_keys(app_metadata))
    }

    /// The keep-alive a message read ahead of a batch still being taken is (`run_stream`): a batch of no rows whose
    /// metadata is the rank's and names an integer `keepalive`. Anything else, a metadata that cannot be read among
    /// it, waits its turn and is read then as before.
    fn keepalive_ahead(&self, key: &Key, message: &DecodedFlightData) -> Option<i64> {
        let DecodedPayload::RecordBatch(batch) = &message.payload else {
            return None;
        };
        if batch.num_rows() != 0 {
            return None;
        }
        let metadata = batch_metadata(key, &message.inner.app_metadata).ok()?;
        check_unique_fields(batch).ok()?;
        keepalive_of(batch, &metadata)
    }

    /// Answers a keep-alive on its stream: `{"keepalive": k, "store_id"}`, the store's ID when this server has read
    /// it already (never read for this). Not an acknowledgement: no offset, and nothing counted as acknowledged.
    fn answer_keepalive(&self, keepalive: i64, ack: &AckSender) {
        let mut reply = serde_json::json!({"keepalive": keepalive});
        if let Some(id) = self.store_id.get() {
            reply["store_id"] = serde_json::json!(id);
        }
        // Held in the stream's one slot, a newer answer replacing an older one not taken (the sender may be gone, or
        // not reading: it asks again).
        ack.keepalive.offer(put_result(&reply));
    }

    /// Writes `runs/<run_id>/run.json` when the manifest is new for this run or differs from
    /// the one last written (a run started again under its run ID). The folder comes from the
    /// stream's descriptor, never from the manifest. One that is not an object, names another
    /// run or is too large is left out with a line on stderr, and so is a failed write, which
    /// the next stream's first batch tries again.
    async fn store_manifest(&self, run_id: &str, raw: Box<serde_json::value::RawValue>) {
        let raw_text = raw.get();
        // Reject oversized raw JSON before allocating a DOM tree (allow generous whitespace headroom up to 4x).
        if raw_text.len() > MANIFEST_MAX_BYTES * 4 {
            crate::say_err!(
                "tensorquill-server: the run manifest of {run_id} is {} bytes (limit {MANIFEST_MAX_BYTES}); not stored",
                raw_text.len()
            );
            return;
        }
        let Ok(manifest) = serde_json::from_str::<serde_json::Value>(raw_text) else {
            crate::say_err!("tensorquill-server: the run manifest of {run_id} is not valid JSON; not stored");
            return;
        };
        let Some(object) = manifest.as_object() else {
            crate::say_err!("tensorquill-server: the run manifest of {run_id} is not a JSON object; not stored");
            return;
        };
        if object
            .get("run_id")
            .is_some_and(|named| !named.is_null() && named.as_str() != Some(run_id))
        {
            crate::say_err!("tensorquill-server: the run manifest sent for {run_id} names another run; not stored");
            return;
        }
        let text = manifest.to_string();
        if text.len() > MANIFEST_MAX_BYTES {
            crate::say_err!(
                "tensorquill-server: the run manifest of {run_id} is {} bytes (limit {MANIFEST_MAX_BYTES}); not stored",
                text.len()
            );
            return;
        }
        if locked(&self.manifests).get(run_id) == Some(&text) {
            return;
        }
        match self.storage.write_manifest(run_id, &manifest).await {
            Ok(()) => {
                locked(&self.manifests).insert(run_id.to_string(), text);
            }
            Err(error) => crate::say_err!("tensorquill-server: cannot write the run manifest of {run_id}: {error}"),
        }
    }

    /// Records how a stream ended (`close`): cleanly, with or without its end, or not (an error or a
    /// drop, or a declared end that did not come). A stream of an attempt that does not own the rank no
    /// longer counts, and its end changes nothing (contract 1).
    pub(super) fn stream_ended(&self, key: &Key, stream_id: u64, close: StreamClose) {
        let counted = {
            let mut streams = locked(&self.streams);
            let open = streams.get_mut(key);
            let counted = open
                .as_ref()
                .and_then(|open| open.iter().find(|open| open.id == stream_id))
                .is_none_or(|open| open.counted);
            if let Some(open) = open {
                open.retain(|open| open.id != stream_id);
                if open.is_empty() {
                    streams.remove(key);
                }
            }
            counted
        };
        if counted {
            self.watchdog.stream_closed(key, close, Instant::now());
        }
    }

    /// Every open stream of the rank that names an attempt other than its owner stops counting.
    pub(super) fn reconcile_streams(&self, key: &Key) {
        let Some(owner) = self.watchdog.owner(key) else {
            return;
        };
        let now = Instant::now();
        let mut streams = locked(&self.streams);
        for open in streams.get_mut(key).into_iter().flatten() {
            if open.counted && open.attempt.is_some_and(|attempt| attempt != owner) {
                open.counted = false;
                self.watchdog.stream_superseded(key, now);
            }
        }
    }
}
