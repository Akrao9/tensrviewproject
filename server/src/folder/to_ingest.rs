//! [`FolderSink`] over today's ingest: the server's own Flight service, called in this process.
//!
//! Each rank's rows go on a `DoPut` stream and each beat in a `heartbeat` action, exactly as a sender's do,
//! through [`IngestService`]'s `FlightService` methods. The client is `arrow_flight`'s generated
//! `FlightServiceClient` over the generated `FlightServiceServer` as a service in memory: no listener, no
//! socket and no transport (section 1.3, Q3 a: with `--records` there is no Flight listener), so what ingest
//! does with a row, an acknowledgement or a beat is what it does for a stream. An acknowledgement comes only
//! once the rows it covers are stored, as for any stream (`ingest.rs`'s module text); the folder reader
//! moves a file's offset on nothing else (F4).
//!
//! The decode limit of the in-process service is lifted (the network listener's is 64 MiB, `server.rs`):
//! the limit guards the server against a peer, and here the peer is the server's own reader, whose batches
//! are at most `FolderConfig::batch_bytes` of lines but for one line read whole past it.
//!
//! What today's ingest has no call for is not passed on: [`FolderSink::liveness`],
//! [`FolderSink::lines_counted`] and [`FolderSink::writers`] do nothing here, until lane FR-4's calls
//! exist (the lane's report, "For the seam").

use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::flight_service_server::FlightServiceServer;
use arrow_flight::utils::batches_to_flight_data;
use arrow_flight::{Action, FlightData, FlightDescriptor, PutResult};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::sink::{Ack, FolderSink, Liveness, RankKey, RankStream};
use crate::ingest::{Ingest, IngestService};

type InProcess = FlightServiceServer<IngestService>;

/// The folder reader's way into `ingest`: see the module.
#[derive(Clone)]
pub struct IngestSink {
    client: FlightServiceClient<InProcess>,
}

impl IngestSink {
    pub fn new(ingest: Arc<Ingest>) -> Self {
        let service = FlightServiceServer::new(IngestService::new(ingest))
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX);
        let client = FlightServiceClient::new(service)
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX);
        Self { client }
    }
}

/// One rank's `DoPut` stream in this process.
pub struct IngestStream {
    messages: Option<mpsc::UnboundedSender<FlightData>>,
    acks: tonic::Streaming<PutResult>,
}

fn ack_of(result: PutResult) -> Result<Ack, String> {
    let body: serde_json::Value = serde_json::from_slice(&result.app_metadata)
        .map_err(|error| format!("an acknowledgement that is not JSON: {error}"))?;
    let position = body
        .get("end_byte_offset")
        .and_then(serde_json::Value::as_i64)
        .and_then(|offset| u64::try_from(offset).ok())
        .ok_or_else(|| format!("an acknowledgement with no end_byte_offset: {body}"))?;
    Ok(Ack { position, body })
}

impl RankStream for IngestStream {
    async fn send(&mut self, batch: RecordBatch, metadata: serde_json::Value) -> Result<(), String> {
        let messages = self.messages.as_ref().ok_or("the stream was finished")?;
        // One message for the batch whatever its size: a batch cut in pieces would carry its end offset on
        // each, and ingest could acknowledge it after the first. `batches_to_flight_data` encodes a batch of no
        // row too (the end batch), which `FlightDataEncoder` leaves out.
        let encoded = batches_to_flight_data(&batch.schema(), [&batch]).map_err(|error| error.to_string())?;
        let metadata = serde_json::to_vec(&metadata).map_err(|error| error.to_string())?;
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = metadata.clone().into();
            messages.send(message).map_err(|_| "the stream has ended".to_string())?;
        }
        Ok(())
    }

    async fn next_ack(&mut self) -> Option<Result<Ack, String>> {
        match self.acks.message().await {
            Ok(Some(result)) => Some(ack_of(result)),
            Ok(None) => None,
            Err(status) => Some(Err(format!("{}: {}", status.code(), status.message()))),
        }
    }

    async fn finish(mut self) -> Result<Vec<Ack>, String> {
        self.messages = None; // the input ends: what a sender's done_writing() does
        let mut acks = Vec::new();
        while let Some(ack) = self.next_ack().await {
            acks.push(ack?);
        }
        Ok(acks)
    }
}

impl FolderSink for IngestSink {
    type Stream = IngestStream;

    async fn open(&self, key: &RankKey) -> Result<IngestStream, String> {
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
            .map_err(|status| format!("{}: {}", status.code(), status.message()))?
            .into_inner();
        Ok(IngestStream {
            messages: Some(messages),
            acks,
        })
    }

    async fn beat(&self, _key: &RankKey, body: &serde_json::Value) -> Result<(), String> {
        let action = Action {
            r#type: "heartbeat".into(),
            body: serde_json::to_vec(body).map_err(|error| error.to_string())?.into(),
        };
        let mut client = self.client.clone();
        let mut replies = client
            .do_action(action)
            .await
            .map_err(|status| format!("{}: {}", status.code(), status.message()))?
            .into_inner();
        while replies
            .message()
            .await
            .map_err(|status| format!("{}: {}", status.code(), status.message()))?
            .is_some()
        {}
        Ok(())
    }

    fn liveness(&self, _key: &RankKey, _liveness: &Liveness) {}

    fn lines_counted(&self, _key: &RankKey, _skipped: u64, _left_out: u64) {}

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}
