//! The decode of a `DoPut` stream's messages, after arrow-flight's own `decode.rs`: the stream's decoder ([`Decoder`]),
//! which tells a record batch from a dictionary batch, the status a decode error ends a stream with ([`stream_error`]:
//! `MALFORMED_BATCH`, which stays in the parent where the SDK's tests read it, for every record batch Arrow refuses),
//! and [`decode_put`], a whole `DoPut` decoded to the batches the stream would take, for the fuzz target and tests. It
//! may use the parent's stream key and metadata check and the rows' ([`rows`](super::rows)); nothing here holds a rank or touches the store.

use arrow::record_batch::RecordBatch;
use arrow_flight::decode::{DecodedFlightData, DecodedPayload, FlightDataDecoder};
use arrow_flight::error::FlightError;
use arrow_flight::FlightData;
use futures::{FutureExt, StreamExt};
use tonic::Status;

use super::rows::decoded_rows;
use super::{batch_metadata, check_unique_fields, parse_descriptor, DecodedRows, Key, MALFORMED_BATCH};

/// The status a stream ends with when a message of it cannot be decoded. A record batch Arrow's IPC reader
/// refuses (`arrow-flight`'s "Error decoding ipc RecordBatch", or the decoder's own check of its header) is
/// `MALFORMED_BATCH`, the text the SDK's sender knows (`flight.MALFORMED_BATCH`).
fn stream_error(error: FlightError) -> Status {
    match error {
        FlightError::Tonic(status) => *status,
        FlightError::Arrow(_) => Status::invalid_argument(MALFORMED_BATCH),
        FlightError::DecodeError(text) if text.starts_with("Error decoding ipc RecordBatch") => {
            Status::invalid_argument(MALFORMED_BATCH)
        }
        other => Status::invalid_argument(other.to_string()),
    }
}

/// Arrow Flight's decoder, given a stream's messages one at a time. `run_stream` and `decode_put` both decode
/// through it.
///
/// The decoder reads from a channel this holds the sending end of: [`Decoder::decode`] puts one message
/// in and polls the decoder once, synchronously. The poll reaches the message at once, so it runs Arrow's reader
/// and nothing of the transport. A message that only changes the decoder's state (a dictionary batch) is refused: the SDK
/// sends none, and what the decoder keeps of one, a delta most of all, is outside the quota (AUDIT.md B-6, Dec 6,
/// 2026). Until Dec 6, 2026 the poll ran under a guard that caught a panic of Arrow's reader (`decode_guard`, lane
/// AR-4, AQ5-R1 and AQ5-R2). In 60.2.0 `arrow-ipc` refuses AQ5-R1's messages with an error, and `arrow-data` takes
/// AQ5-R2's buffers that are longer than their values need (arrow-rs#11944), so those decode to the rows sent. A panic
/// left anywhere in a stream's task is caught by `do_put`'s own `catch_unwind`.
pub(super) struct Decoder {
    feed: futures::channel::mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    decoder: FlightDataDecoder,
}

impl Decoder {
    pub(super) fn new() -> Self {
        let (feed, messages) = futures::channel::mpsc::unbounded();
        Self {
            feed,
            decoder: FlightDataDecoder::new(messages),
        }
    }

    /// `data` decoded, or the status the stream ends with: `INVALID_ARGUMENT` for a dictionary batch, or the
    /// decoder's own error (`stream_error`: `MALFORMED_BATCH` for a record batch Arrow refuses).
    pub(super) fn decode(&mut self, data: FlightData) -> Result<DecodedFlightData, Status> {
        if self.feed.unbounded_send(Ok(data)).is_err() {
            return Err(Status::internal("the stream's decoder has ended"));
        }
        match self.decoder.next().now_or_never() {
            Some(Some(decoded)) => decoded.map_err(stream_error),
            // Waiting for the next message (a dictionary batch was read), or, which cannot be while this
            // holds the channel, the decoder's end.
            Some(None) | None => Err(Status::invalid_argument(
                "a dictionary batch, which this server does not take; send columns without dictionary encoding",
            )),
        }
    }
}

/// One data batch of a `DoPut` stream as [`decode_put`] gives it.
#[derive(Debug)]
pub struct DecodedBatch {
    pub run_id: String,
    pub rank: i32,
    /// The batch metadata's version.
    pub schema_version: i64,
    pub end_byte_offset: i64,
    /// The step rows, cut where the attempt changes: what the rank's buffer is given.
    pub step_rows: Vec<(i64, RecordBatch)>,
    /// The scalar-only rows, cut the same way.
    pub scalar_rows: Vec<(i64, RecordBatch)>,
    /// Rows dropped and counted, by the key they lacked.
    pub dropped: Vec<(&'static str, u64)>,
    /// The attempts of the rows kept, in the order they first appear.
    pub attempts: Vec<i64>,
}

/// The decode of one `DoPut` stream without a server: the messages a client sends in (a descriptor,
/// a schema, record batches with their `app_metadata`), each data batch's rows out as the server takes
/// them apart before placing or keeping anything. The first error ends it, with the status the
/// stream would end with. Made for tests that drive the decode with generated bytes (lane AQ-5, SV7):
/// it calls what `run_stream` and `accept` call, in their order (`Decoder`, `parse_descriptor`,
/// `batch_metadata`, `decoded_rows`), and nothing of a store, a watchdog or an acknowledgement. A batch
/// Arrow's reader refuses gives the status `run_stream` ends its stream with.
pub fn decode_put(messages: Vec<FlightData>) -> Result<Vec<DecodedBatch>, Status> {
    let mut decoder = Decoder::new();
    let mut key: Option<Key> = None;
    let mut out = Vec::new();
    for data in messages {
        let message = decoder.decode(data)?;
        if key.is_none() {
            if let Some(descriptor) = &message.inner.flight_descriptor {
                key = Some(parse_descriptor(descriptor)?);
            }
        }
        let DecodedPayload::RecordBatch(batch) = message.payload else {
            continue;
        };
        let key = key
            .as_ref()
            .ok_or_else(|| Status::invalid_argument("the first message needs a FlightDescriptor"))?;
        let metadata = batch_metadata(key, &message.inner.app_metadata)?;
        check_unique_fields(&batch)?;
        let question = batch.num_rows() == 0 && metadata.end_byte_offset == 0;
        let rows = if question {
            DecodedRows::default()
        } else {
            decoded_rows(batch).map_err(|refused| refused.status)?
        };
        out.push(DecodedBatch {
            run_id: key.0.clone(),
            rank: key.1,
            schema_version: metadata.schema_version,
            end_byte_offset: metadata.end_byte_offset,
            step_rows: rows.pieces,
            scalar_rows: rows.scalar_pieces,
            dropped: rows.dropped,
            attempts: rows.attempts,
        });
    }
    Ok(out)
}
