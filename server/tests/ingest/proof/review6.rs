//! An independent review of 2e75fe27 (lane S2's round 5, Dec 5, 2026): three sequences that fail at 2e75fe27, and
//! fail at f57b7b29 as well (older than the round). Run on an Apple M1 Pro, Dec 5, 2026. Tests only.
//!
//! - A part with no ledger folder beside it (a crash between an attempt's first part and its first ledger entry)
//!   taken up while the attempt's folder is mode 644: LocalFileSystem's walk passes every object over without an
//!   error, `Storage::max_step` answers none, the watermark is kept before the ledger's open fails, and once the
//!   folder is 755 a replay is stored a second time. Opening the attempt's ledger before the watermark is read
//!   (`accept_attempt`, `accept_scalars`) makes it pass, the rest of the ingest program passing.
//! - The ledger's folder mode 644 when a server takes the rank up: the listing passes every entry over, the ledger
//!   is taken as having none, and once the folder is 755 the server meets its own predecessor's entry 1, takes it
//!   for another server's and acknowledges nothing more for the rank until it is restarted.
//! - A refusal of a batch that names no start (metadata version 1 or 2) on a stream told nothing carries, as its
//!   `end_byte_offset`, the offset last told another stream of the rank, though `confirm_refusal`'s doc says the
//!   message's own offset is what this stream was told, else 0.

#![allow(dead_code)]

use std::path::Path as FsPath;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

use super::review5::client;
use super::support::*;

fn base(n: i64) -> Source {
    Source::plain((0..n).map(|n| step(n, 0.5)).collect())
}

#[cfg(unix)]
fn chmod(path: &FsPath, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

fn rank_dir(root: &FsPath) -> std::path::PathBuf {
    root.join("runs").join(RUN).join("rank=0")
}

fn twice(root: &FsPath) -> Vec<((i64, i64), usize)> {
    readable_steps(root).into_iter().filter(|(_, n)| *n > 1).collect()
}

/// Every (attempt, step) of the readable part objects of the attempt, with how many times each.
fn readable_steps(root: &FsPath) -> std::collections::BTreeMap<(i64, i64), usize> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let mut found = std::collections::BTreeMap::new();
    for name in objects(root, ATTEMPT).into_iter().filter(|n| n.starts_with("part-")) {
        let Ok(file) = std::fs::File::open(attempt_dir(root, ATTEMPT).join(&name)) else {
            continue;
        };
        let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else {
            continue;
        };
        for batch in builder.build().unwrap() {
            let batch = batch.unwrap();
            let steps = batch
                .column_by_name("step")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .clone();
            let attempts = batch
                .column_by_name("attempt")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .clone();
            for row in 0..batch.num_rows() {
                *found.entry((attempts.value(row), steps.value(row))).or_insert(0) += 1;
            }
        }
    }
    found
}

async fn store_rows(root: &FsPath, src: &Source, from: usize, to: usize) {
    let server = crate::lane_aa3_support::start(root).await;
    let mut a = client(&server.address).await;
    a.send(src, from, to).await;
    let (_, error, _) = a.finish().await;
    assert!(error.is_none(), "{error:?}");
    server.ingest.shutdown().await.unwrap();
}

/// A crash between a part and the attempt's first ledger entry leaves the part and no ledger folder (simulated by
/// removing the folder after a clean store). A server takes the rank up while the attempt's folder is mode 644: a
/// replay is refused (UNAVAILABLE). Once the folder is 755 again the same replay must not be stored a second time.
#[cfg(unix)]
#[tokio::test]
async fn r6_a_part_without_a_ledger_folder_taken_up_while_644_is_not_stored_twice() {
    let dir = tempfile::tempdir().unwrap();
    let src = base(30);
    store_rows(dir.path(), &src, 0, 10).await;
    let folder = attempt_dir(dir.path(), ATTEMPT);
    std::fs::remove_dir_all(folder.join("ledger")).unwrap();
    chmod(&folder, 0o644);
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let mut b = client(&server.address).await;
    b.send(&src, 0, 5).await;
    let during = b.next(Duration::from_secs(10)).await;
    eprintln!("REVIEW6 no-ledger replay while 644: {during:?}");
    chmod(&folder, 0o755);
    let mut c = client(&server.address).await;
    c.send(&src, 0, 5).await;
    let after = c.next(Duration::from_secs(10)).await;
    eprintln!("REVIEW6 no-ledger replay after 755: {after:?}");
    let _ = c.finish().await;
    server.ingest.shutdown().await.unwrap();
    eprintln!("REVIEW6 objects {:?}", objects(dir.path(), ATTEMPT));
    let twice = twice(dir.path());
    assert!(
        twice.is_empty(),
        "steps stored twice: {twice:?}; objects {:?}",
        objects(dir.path(), ATTEMPT)
    );
}

/// The ledger's folder mode 644 (listed, no entry stat'ed: LocalFileSystem passes every entry over) when a server
/// takes the rank up, then 755: new rows must be stored once and acknowledged, and a later server must find every
/// stored row a replay.
#[cfg(unix)]
#[tokio::test]
#[ignore = "a recorded limit, not built: a ledger folder that cannot be listed at take-up stops its rank until a restart; no row is lost and the replay after a restart is told replayed (review of Dec 5, 2026)"]
async fn r6_ledger_folder_644_at_take_up() {
    for mode in [0o000, 0o311, 0o555, 0o644] {
        let dir = tempfile::tempdir().unwrap();
        let src = base(30);
        store_rows(dir.path(), &src, 0, 10).await;
        let ledger = attempt_dir(dir.path(), ATTEMPT).join("ledger");
        chmod(&ledger, mode);
        let server = crate::lane_aa3_support::start(dir.path()).await;
        let mut b = client(&server.address).await;
        b.send(&src, 10, 12).await;
        let during = b.next(Duration::from_secs(10)).await;
        chmod(&ledger, 0o755);
        let mut answers = Vec::new();
        let mut stored_once = false;
        for _ in 0..3 {
            let mut c = client(&server.address).await;
            c.send(&src, 10, 15).await;
            let after = c.next(Duration::from_secs(10)).await;
            let _ = c.finish().await;
            stored_once |= matches!(&after, Some(Ok(v)) if v["end_byte_offset"].as_i64() == Some(src.starts[15]));
            answers.push(format!("{after:?}"));
            if stored_once {
                break;
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        let down = server.ingest.shutdown().await;
        eprintln!("REVIEW6 ledger {mode:o}: shutdown {down:?}");
        drop(server);
        let server = crate::lane_aa3_support::start(dir.path()).await;
        let mut e = client(&server.address).await;
        e.send(&src, 0, 15).await;
        let replay = e.next(Duration::from_secs(10)).await;
        let _ = e.finish().await;
        let _ = server.ingest.shutdown().await;
        eprintln!(
            "REVIEW6 ledger {mode:o}: during {during:?}\n  after {answers:?}\n  restart replay {replay:?}\n  objects {:?}\n  findings {:?}",
            objects(dir.path(), ATTEMPT),
            findings(dir.path(), ATTEMPT)
        );
        let twice = twice(dir.path());
        assert!(twice.is_empty(), "ledger {mode:o}: steps stored twice: {twice:?}");
        assert!(
            stored_once,
            "ledger {mode:o}: new rows never acknowledged once the folder is 755: {answers:?}"
        );
        let replay = replay.unwrap().expect("judged");
        assert_eq!(replay["verdicts"]["replayed"], json!(15), "ledger {mode:o}: {replay}");
    }
}

// --- refusals of a client that names no start (metadata version 1 and 2) ---------------------------------------

const RRUN: &str = "run-proof";

fn plain_schema(text: bool) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", if text { DataType::Utf8 } else { DataType::Int64 }, false),
    ]))
}

fn plain_rows(steps: &[i64], text: bool) -> RecordBatch {
    let n = steps.len();
    let step: ArrayRef = if text {
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        ))
    } else {
        Arc::new(Int64Array::from(steps.to_vec()))
    };
    RecordBatch::try_new(
        plain_schema(text),
        vec![
            Arc::new(Int32Array::from(vec![1; n])) as ArrayRef,
            Arc::new(StringArray::from(vec![RRUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![ATTEMPT; n])),
            step,
        ],
    )
    .unwrap()
}

async fn put(
    address: &str,
    batch: RecordBatch,
    version: i32,
    claim: Option<i64>,
    end: i64,
) -> (Vec<Value>, Option<tonic::Status>) {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let (messages, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), RRUN.into(), "rank=0".into()]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(batch.schema())
        .build(futures::stream::empty())
        .try_collect()
        .await
        .unwrap();
    for message in opening {
        messages.send(Ok(message)).unwrap();
    }
    let mut metadata = json!({"schema_version": version, "run_id": RRUN, "rank": 0, "min_step": null, "max_step": null, "end_byte_offset": end});
    if let Some(claim) = claim {
        metadata["start_byte_offset"] = json!(claim);
    }
    let metadata = metadata.to_string();
    for mut message in arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata = metadata.clone().into();
        messages.send(Ok(message)).unwrap();
    }
    drop(messages);
    let mut acks: BoxStream<'static, Result<PutResult, FlightError>> =
        match client.do_put(UnboundedReceiverStream::new(outgoing)).await {
            Ok(acks) => acks,
            Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
        };
    let (mut replies, mut status) = (Vec::new(), None);
    loop {
        match tokio::time::timeout(Duration::from_secs(20), acks.next())
            .await
            .expect("no reply")
        {
            Some(Ok(result)) => replies.push(serde_json::from_slice(&result.app_metadata).unwrap()),
            Some(Err(FlightError::Tonic(ended))) => {
                status = Some(*ended);
                break;
            }
            Some(Err(other)) => panic!("{other}"),
            None => break,
        }
    }
    (replies, status)
}

/// A stream of one file is told 300. A client of metadata version 1 or 2 that names no start, on a stream of its
/// own (another file), sends a batch the server refuses for good. Its refusal's end_byte_offset, which such a
/// client reads as an acknowledgement, is to be what this stream was told (nothing: 0), as confirm_refusal's doc
/// says, never 300, another stream's offset.
#[tokio::test]
#[ignore = "a recorded limit, kept by decision: a batch that claims no start, on a stream told nothing, is named from the rank's last told offset, for senders from before start_byte_offset (confirm_refusal's doc)"]
async fn r6_a_claimless_refusal_does_not_carry_another_stream_s_offset() {
    for version in [1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let server = crate::lane_aa3_support::start(dir.path()).await;
        let (replies, status) = put(&server.address, plain_rows(&[0, 1, 2], false), version, Some(0), 300).await;
        assert!(status.is_none(), "{status:?} {replies:?}");
        let (replies, status) = put(&server.address, plain_rows(&[3, 4], true), version, None, 120).await;
        eprintln!("REVIEW6 claimless v{version} refusal: {replies:?} {status:?}");
        let told = replies
            .iter()
            .find(|r| r.get("refused").is_some())
            .expect("a refusal")
            .clone();
        assert_eq!(
            told["end_byte_offset"].as_i64(),
            Some(0),
            "v{version}: the refused stream was told nothing, yet: {told}"
        );
    }
}
