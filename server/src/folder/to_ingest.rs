//! [`FolderSink`] over the ingest of this lane's base: the server's own Flight service, called in this process.
//!
//! Each rank's rows go on a `DoPut` stream and each beat in a `heartbeat` action, exactly as a sender's do,
//! through [`IngestService`]'s `FlightService` methods. The client is `arrow_flight`'s generated
//! `FlightServiceClient` over the generated `FlightServiceServer` as a service in memory: no listener, no
//! socket and no transport (section 1.3, Q3 a: with `--records` there is no Flight listener), so what ingest
//! does with a row, an acknowledgement or a beat is what it does for a stream. An acknowledgement comes only
//! once the rows it covers are stored, as for any stream (`ingest.rs`'s module text); the folder reader
//! moves a file's offset on nothing else (F4).
//!
//! How the folder's other calls are made of a stream's: a beat file's look is a heartbeat when its
//! `(attempt, beat)` changed since the last look ([`BeatLooks`]: the watchdog judges a heartbeat stale after
//! the larger of three intervals and 30 s, the beat file's window); the end the folder says goes as the
//! stream's last batch, of no row, with `rank_end`, every batch carrying `end_version: 1` (section 9), sent at
//! [`RankRows::close`]. What a stream cannot say is not passed on: an end gone again, a rank's liveness, the
//! lines counted and a second writer's files wait for lane FR-4's entries (`folder/to_ingest_fr4.rs`).
//!
//! The decode limit of the in-process service is lifted (the network listener's is 64 MiB, `server.rs`):
//! the limit guards the server against a peer, and here the peer is the server's own reader, whose batches
//! are at most `FolderConfig::batch_bytes` of lines but for one line read whole past it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arrow::record_batch::RecordBatch;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::flight_service_server::FlightServiceServer;
use arrow_flight::utils::batches_to_flight_data;
use arrow_flight::{Action, FlightData, FlightDescriptor, PutResult};
use futures::FutureExt;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::beside::{parse_beat, BeatLooks};
use super::follow::END_VERSION;
use super::sink::{FolderSink, RankKey, RankRows};
use crate::convert::BATCH_SCHEMA_VERSION;
use crate::ingest::{Ingest, IngestService};

type InProcess = FlightServiceServer<IngestService>;
type Ends = Arc<Mutex<HashMap<RankKey, Value>>>;

/// The folder reader's way into `ingest`: see the module.
#[derive(Clone)]
pub struct IngestSink {
    client: FlightServiceClient<InProcess>,
    /// The end each rank's folder says, sent when its rows close.
    ends: Ends,
    looks: Arc<Mutex<HashMap<RankKey, BeatLooks>>>,
}

impl IngestSink {
    pub fn new(ingest: Arc<Ingest>) -> Self {
        let service = FlightServiceServer::new(IngestService::new(ingest))
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX);
        let client = FlightServiceClient::new(service)
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX);
        Self {
            client,
            ends: Arc::default(),
            looks: Arc::default(),
        }
    }
}

fn status(status: tonic::Status) -> String {
    format!("{}: {}", status.code(), status.message())
}

/// One rank's `DoPut` stream in this process.
pub struct IngestStream {
    key: RankKey,
    messages: Option<mpsc::UnboundedSender<FlightData>>,
    acks: tonic::Streaming<PutResult>,
    acknowledged: Option<u64>,
    failed: Option<String>,
    sent: u64,
    ends: Ends,
}

impl IngestStream {
    fn send(&mut self, batch: &RecordBatch, metadata: &Value) -> Result<(), String> {
        let messages = self.messages.as_ref().ok_or("the stream was closed")?;
        // One message for the batch whatever its size: a batch cut in pieces would carry its end offset on
        // each, and ingest could acknowledge it after the first. `batches_to_flight_data` encodes a batch of no
        // row too (the end batch), which `FlightDataEncoder` leaves out.
        let encoded = batches_to_flight_data(&batch.schema(), [batch]).map_err(|error| error.to_string())?;
        let metadata = serde_json::to_vec(metadata).map_err(|error| error.to_string())?;
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = metadata.clone().into();
            messages.send(message).map_err(|_| "the stream has ended".to_string())?;
        }
        Ok(())
    }

    fn take(&mut self, result: PutResult) -> Result<(), String> {
        let body: Value = serde_json::from_slice(&result.app_metadata)
            .map_err(|error| format!("an acknowledgement that is not JSON: {error}"))?;
        let position = body
            .get("end_byte_offset")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("an acknowledgement with no end_byte_offset: {body}"))?;
        self.acknowledged = self.acknowledged.max(Some(position));
        Ok(())
    }
}

impl RankRows for IngestStream {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), String> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        self.sent = self.sent.max(metadata["end_byte_offset"].as_u64().unwrap_or(0));
        self.send(&batch, &metadata)
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, String> {
        while self.failed.is_none() {
            match self.acks.message().now_or_never() {
                None => break,
                Some(Ok(Some(result))) => {
                    if let Err(error) = self.take(result) {
                        self.failed = Some(error);
                    }
                }
                Some(Ok(None)) => self.failed = Some("the stream has ended".to_string()),
                Some(Err(error)) => self.failed = Some(status(error)),
            }
        }
        match &self.failed {
            Some(error) => Err(error.clone()),
            None => Ok(self.acknowledged),
        }
    }

    /// A stream cannot ask for its rows to be stored before its end or the timed flush: what is acknowledged.
    async fn flush(&mut self) -> Result<Option<u64>, String> {
        self.acknowledged()
    }

    async fn close(mut self) -> Result<Option<u64>, String> {
        let end = self
            .ends
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.key);
        if let Some(end) = end {
            let metadata = serde_json::json!({
                "schema_version": BATCH_SCHEMA_VERSION,
                "run_id": self.key.run_id,
                "rank": self.key.rank,
                "min_step": null,
                "max_step": null,
                "end_byte_offset": self.sent,
                "start_byte_offset": self.sent,
                "end_version": END_VERSION,
                "rank_end": end,
            });
            self.send(&RecordBatch::new_empty(crate::convert::schema()), &metadata)?;
        }
        self.messages = None; // the input ends: what a sender's done_writing() does
        loop {
            match self.acks.message().await {
                Ok(Some(result)) => self.take(result)?,
                Ok(None) => return Ok(self.acknowledged),
                Err(error) => return Err(status(error)),
            }
        }
    }
}

impl FolderSink for IngestSink {
    type Rows = IngestStream;

    async fn rows(&self, key: &RankKey) -> Result<IngestStream, String> {
        let (messages, outgoing) = mpsc::unbounded_channel();
        // The schema message opens the stream with its descriptor, as a sender's do_put sends it first.
        let mut opening = batches_to_flight_data(&crate::convert::schema(), std::iter::empty::<&RecordBatch>())
            .map_err(|error| error.to_string())?;
        let mut first = opening.remove(0);
        first.flight_descriptor = Some(FlightDescriptor::new_path(vec![
            "runs".into(),
            key.run_id.clone(),
            format!("rank={}", key.rank),
        ]));
        messages
            .send(first)
            .map_err(|_| "the stream could not be opened".to_string())?;
        let mut client = self.client.clone();
        let acks = client
            .do_put(UnboundedReceiverStream::new(outgoing))
            .await
            .map_err(status)?
            .into_inner();
        Ok(IngestStream {
            key: key.clone(),
            messages: Some(messages),
            acks,
            acknowledged: None,
            failed: None,
            sent: 0,
            ends: self.ends.clone(),
        })
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        let found = parse_beat(bytes);
        let Some(beat) = found.found() else {
            return Ok(false);
        };
        let changed = {
            let mut looks = self.looks.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            looks.entry(key.clone()).or_default().look(Some(beat))
        };
        if !changed {
            return Ok(false);
        }
        let body = beat.heartbeat(&key.run_id, key.rank);
        let action = Action {
            r#type: "heartbeat".into(),
            body: serde_json::to_vec(&body).map_err(|error| error.to_string())?.into(),
        };
        let mut client = self.client.clone();
        let mut replies = client.do_action(action).await.map_err(status)?.into_inner();
        while replies.message().await.map_err(status)?.is_some() {}
        Ok(true)
    }

    /// Kept for the rank's rows to send at their close; an end gone again has no stream word, and is forgotten.
    async fn end(&self, key: &RankKey, end: Option<&Value>, _attempt: Option<i64>) -> Result<bool, String> {
        let mut ends = self.ends.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match end {
            Some(end) => ends.insert(key.clone(), end.clone()),
            None => ends.remove(key),
        };
        Ok(end.is_some())
    }

    fn liveness(&self, _key: &RankKey, _not_checked: Option<&str>) {}

    fn lines_counted(&self, _key: &RankKey, _skipped: u64, _left_out: u64) {}

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}
