//! An independent review of f57b7b29 (Dec 5, 2026): the sequences that showed a fault, each failing at f57b7b29.
//! Run against d300a101's server source as well: the refusal's offset and the gap findings fail there too (older than
//! the round: lane AD2, Nov 21, 2026, and lane S2's cached listing, Dec 4); the steps stored twice pass there and are
//! new in this round (`ledger::is_unreadable` now takes the permission denied of max_step's directory walk for an
//! unreadable object, and the watermark is then read from a listing that passed every object over). Tests only.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::Path as FsPath;
use std::time::Duration;

use arrow::array::{Array, Int64Array, RecordBatch};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

use super::support::*;

/// A client stream of RUN rank 0 that keeps every reply, error included.
pub(crate) struct Client {
    messages: Option<mpsc::UnboundedSender<Result<FlightData, FlightError>>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
    /// Each batch sent: (start, end, rows).
    pub batches: Vec<(i64, i64, u64)>,
}

pub(crate) async fn client(address: &str) -> Client {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let (messages, outgoing) = mpsc::unbounded_channel();
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), RUN.into(), "rank=0".into()]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(schema(true))
        .build(futures::stream::empty())
        .try_collect()
        .await
        .unwrap();
    for message in opening {
        messages.send(Ok(message)).unwrap();
    }
    let acks = match flight.do_put(UnboundedReceiverStream::new(outgoing)).await {
        Ok(acks) => acks,
        Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
    };
    Client {
        messages: Some(messages),
        acks,
        batches: Vec::new(),
    }
}

impl Client {
    async fn push_batch(&mut self, batch: RecordBatch, metadata: String) {
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter([Ok(batch)]))
            .try_collect()
            .await
            .unwrap();
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = metadata.clone().into();
            if let Some(messages) = &self.messages {
                let _ = messages.send(Ok(message));
            }
        }
    }

    /// Lines from..to of source, one version 3 batch.
    pub async fn send(&mut self, source: &Source, from: usize, to: usize) {
        self.batches
            .push((source.starts[from], source.starts[to], (to - from) as u64));
        self.push_batch(batch(&source.rows(from..to)), source.metadata(from, to, &[]))
            .await;
    }

    /// Lines from..to whose metadata claims one more line than the rows hold: refused for its tiling.
    pub async fn send_untiled(&mut self, source: &Source, from: usize, to: usize) {
        self.push_batch(batch(&source.rows(from..to)), source.metadata(from, to + 1, &[]))
            .await;
    }

    pub fn keepalive(&mut self, k: i64) {
        let empty = RecordBatch::new_empty(schema(true));
        let metadata =
            format!("{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":0,\"keepalive\":{k}}}");
        for mut message in arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
            .unwrap()
            .into_iter()
            .skip(1)
        {
            message.app_metadata = metadata.clone().into();
            if let Some(messages) = &self.messages {
                let _ = messages.send(Ok(message));
            }
        }
    }

    /// The next reply within limit: Some(Ok(json)), Some(Err(status)), or None (none came, or the stream ended).
    pub async fn next(&mut self, limit: Duration) -> Option<Result<Value, tonic::Status>> {
        match tokio::time::timeout(limit, self.acks.next()).await {
            Ok(Some(Ok(result))) => Some(Ok(serde_json::from_slice(&result.app_metadata).unwrap())),
            Ok(Some(Err(FlightError::Tonic(status)))) => Some(Err(*status)),
            Ok(Some(Err(other))) => Some(Err(tonic::Status::unknown(other.to_string()))),
            Ok(None) | Err(_) => None,
        }
    }

    /// Ends the requests and reads every reply to the stream's end.
    pub async fn finish(mut self) -> (Vec<Value>, Option<tonic::Status>, Vec<(i64, i64, u64)>) {
        self.messages = None;
        let mut replies = Vec::new();
        let mut error = None;
        loop {
            match tokio::time::timeout(Duration::from_secs(30), self.acks.next()).await {
                Ok(Some(Ok(result))) => replies.push(serde_json::from_slice(&result.app_metadata).unwrap()),
                Ok(Some(Err(FlightError::Tonic(status)))) => {
                    error = Some(*status);
                    break;
                }
                Ok(Some(Err(other))) => {
                    error = Some(tonic::Status::unknown(other.to_string()));
                    break;
                }
                Ok(None) => break,
                Err(_) => panic!("the stream did not end within 30 s"),
            }
        }
        (replies, error, self.batches)
    }
}

/// All seven counts of one reply's verdicts, summed (None: not an acknowledgement with counts).
fn counted(reply: &Value) -> Option<u64> {
    reply["verdicts"]
        .as_object()
        .map(|verdicts| verdicts.values().map(|count| count.as_u64().unwrap()).sum())
}

/// Invariants A and C at every acknowledgement of one stream. Returns (rows told, last offset).
pub(crate) fn check_each_ack(
    label: &str,
    replies: &[Value],
    batches: &[(i64, i64, u64)],
) -> Result<(u64, i64), String> {
    let mut told = 0u64;
    let mut last = -1i64;
    for (index, reply) in replies.iter().enumerate() {
        if reply.get("refused").is_some() {
            return Err(format!("{label}: reply {index} refuses: {reply}"));
        }
        if reply.get("keepalive").is_some() && reply.get("end_byte_offset").is_none() {
            continue;
        }
        let Some(rows) = counted(reply) else {
            return Err(format!("{label}: reply {index} has no verdicts: {reply}"));
        };
        let offset = reply["end_byte_offset"].as_i64().unwrap();
        if offset < last {
            return Err(format!(
                "{label}: reply {index} goes back from {last} to {offset}: {replies:?}"
            ));
        }
        if !batches.iter().any(|(_, end, _)| *end == offset) {
            return Err(format!(
                "{label}: reply {index} acknowledges {offset}, the end of none of its batches {batches:?}: {replies:?}"
            ));
        }
        told += rows;
        let covered: u64 = batches
            .iter()
            .filter(|(_, end, _)| *end <= offset)
            .map(|(_, _, rows)| rows)
            .sum();
        if told != covered {
            return Err(format!(
                "{label}: at reply {index} (offset {offset}) the counts told sum to {told}, the rows its batches at or \
                 below it hold are {covered}; batches {batches:?}; replies {replies:?}"
            ));
        }
        last = offset;
    }
    Ok((told, last))
}

/// Every (attempt, step) of the part objects under root (scalars objects left out), with how many times each.
pub(crate) fn part_steps(root: &FsPath) -> BTreeMap<(i64, i64), usize> {
    let dir = root.join("runs").join(RUN).join("rank=0");
    let mut found = BTreeMap::new();
    let mut pending = vec![dir];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            if !(name.starts_with("part-") && name.ends_with(".parquet")) {
                continue;
            }
            let file = std::fs::File::open(&path).unwrap();
            for batch in ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap() {
                let batch = batch.unwrap();
                let steps = batch.column_by_name("step").unwrap();
                let steps = steps.as_any().downcast_ref::<Int64Array>().unwrap();
                let attempts = batch.column_by_name("attempt").unwrap();
                let attempts = attempts.as_any().downcast_ref::<Int64Array>().unwrap();
                for row in 0..batch.num_rows() {
                    *found.entry((attempts.value(row), steps.value(row))).or_insert(0) += 1;
                }
            }
        }
    }
    found
}

fn base(n: i64) -> Source {
    Source::plain((0..n).map(|n| step(n, 0.5)).collect())
}

fn shifted(n: i64) -> Source {
    let mut recs = vec![scalar(0, 0, 0.125)];
    recs.extend((0..n).map(|n| step(n, 0.5)));
    Source::plain(recs)
}

#[cfg(unix)]
fn chmod(path: &FsPath, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

/// C: a stream whose first batch is refused for its tiling while two other streams of the rank, in two byte spaces,
/// have been told their offsets: what offset is the refused stream told?
#[tokio::test]
async fn r5_a_refused_first_batch_is_told_its_own_offset_not_another_stream_s() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let src = base(12);
    let other = shifted(12);
    let mut a = client(&server.address).await;
    a.send(&src, 0, 10).await;
    let reply = a.next(Duration::from_secs(10)).await.unwrap().unwrap();
    assert_eq!(reply["end_byte_offset"].as_i64(), Some(src.starts[10]));
    let mut b = client(&server.address).await;
    b.send(&other, 0, 4).await;
    let reply = b.next(Duration::from_secs(10)).await.unwrap().unwrap();
    assert_eq!(reply["end_byte_offset"].as_i64(), Some(other.starts[4]));
    let mut x = client(&server.address).await;
    x.send_untiled(&src, 0, 8).await;
    let reply = x.next(Duration::from_secs(10)).await.unwrap();
    let reply = match reply {
        Ok(reply) => reply,
        Err(status) => panic!("no message before the refusal: {status:?}"),
    };
    eprintln!(
        "REVIEW5 refusal told to x: {reply} (a told {}, b told {})",
        src.starts[10], other.starts[4]
    );
    assert!(
        reply["end_byte_offset"].as_i64() == Some(0),
        "x, which has had nothing accepted, is told another stream's offset: {reply}; a was told {}, b {}",
        src.starts[10],
        other.starts[4]
    );
}

/// The attempt's folder loses its search bit for a moment (mode 644: listed, no object opened, nothing written);
/// once it is 755 again, a replay of rows in a part that was never damaged is replayed, not unproven.
#[cfg(unix)]
#[tokio::test]
async fn r5_a_moment_of_permission_denied_on_the_folder_does_not_make_sound_parts_unproven() {
    let dir = tempfile::tempdir().unwrap();
    let src = base(30);
    {
        let server = crate::lane_aa3_support::start(dir.path()).await;
        let mut a = client(&server.address).await;
        a.send(&src, 0, 10).await;
        let (_, error, _) = a.finish().await;
        assert!(error.is_none());
        server.ingest.shutdown().await.unwrap();
    }
    let folder = attempt_dir(dir.path(), ATTEMPT);
    let server = crate::lane_aa3_support::start(dir.path()).await;
    // The attempt is opened (ledger, list) by new rows first.
    let mut b = client(&server.address).await;
    b.send(&src, 10, 12).await;
    let reply = b.next(Duration::from_secs(10)).await.unwrap().unwrap();
    assert_eq!(reply["verdicts"]["stored"], json!(2), "{reply}");
    chmod(&folder, 0o644);
    let mut c = client(&server.address).await;
    c.send(&src, 0, 5).await;
    let during = c.next(Duration::from_secs(10)).await;
    chmod(&folder, 0o755);
    eprintln!("REVIEW5 replay while the folder is 644: {during:?}");
    let mut d = client(&server.address).await;
    d.send(&src, 0, 5).await;
    let after = d.next(Duration::from_secs(10)).await;
    eprintln!("REVIEW5 replay after the folder is 755 again: {after:?}");
    server.ingest.shutdown().await.unwrap();
    let found = findings(dir.path(), ATTEMPT);
    eprintln!("REVIEW5 findings: {found:?}");
    let after = after.unwrap().expect("judged");
    assert_eq!(
        after["verdicts"]["replayed"],
        json!(5),
        "a sound part is unproven for the rest of the server's life: {after}; findings {found:?}"
    );
}

/// A server takes the rank up while the attempt's folder has lost its search bit (mode 644: readdir works, no
/// object can be stat'ed or opened, so LocalFileSystem's listing passes every object over). Once the folder is 755
/// again, a replay of stored rows must not be stored a second time.
#[cfg(unix)]
#[tokio::test]
async fn r5_a_listing_taken_while_the_folder_is_644_does_not_store_steps_twice() {
    let dir = tempfile::tempdir().unwrap();
    let src = base(30);
    {
        let server = crate::lane_aa3_support::start(dir.path()).await;
        let mut a = client(&server.address).await;
        a.send(&src, 0, 10).await;
        let (_, error, _) = a.finish().await;
        assert!(error.is_none());
        server.ingest.shutdown().await.unwrap();
    }
    let folder = attempt_dir(dir.path(), ATTEMPT);
    chmod(&folder, 0o644);
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let mut b = client(&server.address).await;
    b.send(&src, 0, 5).await;
    let during = b.next(Duration::from_secs(10)).await;
    eprintln!("REVIEW5 replay on a server taken up while the folder is 644: {during:?}");
    chmod(&folder, 0o755);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut c = client(&server.address).await;
    c.send(&src, 0, 5).await;
    let after = c.next(Duration::from_secs(10)).await;
    eprintln!("REVIEW5 the same replay once the folder is 755: {after:?}");
    let _ = c.finish().await;
    server.ingest.shutdown().await.unwrap();
    let steps = part_steps(dir.path());
    let twice: Vec<_> = steps.iter().filter(|(_, n)| **n > 1).collect();
    eprintln!("REVIEW5 objects {:?}", objects(dir.path(), ATTEMPT));
    assert!(
        twice.is_empty(),
        "steps stored twice: {twice:?}; objects {:?}",
        objects(dir.path(), ATTEMPT)
    );
}
