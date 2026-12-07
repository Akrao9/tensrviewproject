//! Lane S2, the coordinator's decisions after the second review (Dec 5, 2026): an object that cannot be read never
//! stops a rank; replays held against the buffer are charged to the quota and count toward the flush; one row, one
//! verdict, whichever way round it is compared; a gzip member's line count is fixed by the first batch that names it;
//! dropped findings go under the rank's real attempt; and the cases the review did not run (a lost race with
//! replays held, scalar replays held, settlement on the folder route).

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{Float64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use serde_json::{json, Value};
use tensorquill_server::ingest::IngestConfig;
use tensorquill_server::proof::{hex, sha256, Place};

use super::support::*;
use crate::lane_aa3_support::{self, Put};

fn five() -> Source {
    Source::plain((0..5).map(|n| step(n, 0.5)).collect())
}

/// The stored or sent form of five rows: protocol 5's columns alone, or with a column the other form lacks holding a
/// value (`lr`, as a sender with a typed column the other keeps elsewhere sends it), so that the two cannot be compared;
/// with or without the hash.
#[derive(Clone, Copy, Debug)]
struct Form {
    comparable: bool,
    hashed: bool,
}

/// `rows` with a column `lr` of 0.1 in every row.
fn with_lr(rows: RecordBatch) -> RecordBatch {
    let mut fields: Vec<Field> = rows
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.push(Field::new("lr", DataType::Float64, true));
    let mut columns = rows.columns().to_vec();
    columns.push(Arc::new(Float64Array::from(vec![0.1; rows.num_rows()])));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// Opens a stream for `form` and sends the five rows of `source` in it.
async fn send_form(server: &lane_aa3_support::TestServer, source: &Source, form: Form) -> Put {
    let rows = source.rows(0..5);
    let (batch_of, metadata) = if form.hashed {
        (batch(&rows), source.metadata(0, 5, &[]))
    } else {
        (plain_batch(&source.recs), v2_metadata(0, source.starts[5]))
    };
    let batch_of = if form.comparable { batch_of } else { with_lr(batch_of) };
    let mut put = lane_aa3_support::open(&server.address, RUN, 0, batch_of.schema()).await;
    put.send_meta(batch_of, &metadata).await;
    put
}

/// One row, one verdict (decided Dec 5, 2026): for each cell of (sent hashed?, stored hashed?, rows comparable?), the
/// same rows sent again are judged the same against a part and against the buffer. Since lane S3 (Dec 5, 2026) the
/// rows are compared in every cell, hashed or not: replayed when they can be compared, unproven when they cannot.
/// Until then both hashed was replayed on the hashes and places alone. (Until Dec 6, 2026 the rows that could not be
/// compared were of protocol 4's layout, which the server no longer takes.)
#[tokio::test]
async fn each_cell_of_the_verdict_table_is_the_same_against_a_part_and_against_the_buffer() {
    let source = five();
    let mut cells = Vec::new();
    for sent_hash in [true, false] {
        for stored_hash in [true, false] {
            for same in [true, false] {
                let stored = Form {
                    comparable: true,
                    hashed: stored_hash,
                };
                let sent = Form {
                    comparable: same,
                    hashed: sent_hash,
                };
                let expected = if same { [0, 5, 0, 0, 0, 0] } else { [0, 0, 0, 0, 0, 5] };
                // Against a part.
                let dir = tempfile::tempdir().unwrap();
                let server = lane_aa3_support::start(dir.path()).await;
                let mut first = send_form(&server, &source, stored).await;
                first.reply().await.unwrap();
                let mut again = send_form(&server, &source, sent).await;
                let part = verdicts(&again.reply().await.unwrap());
                // Against the buffer.
                let dir = tempfile::tempdir().unwrap();
                let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
                let _first = send_form(&server, &source, stored).await;
                wait_held(&server).await;
                let again = send_form(&server, &source, sent).await;
                tokio::time::sleep(Duration::from_millis(200)).await;
                let buffer = summed(&finish(again).await);
                cells.push(((sent_hash, stored_hash, same), part, buffer, expected));
            }
        }
    }
    let wrong: Vec<_> = cells
        .iter()
        .filter(|(_, part, buffer, expected)| part != expected || buffer != expected)
        .collect();
    assert!(
        wrong.is_empty(),
        "(sent hashed, stored hashed, comparable), part, buffer, expected: {wrong:#?}"
    );
}

/// Replays held against the buffer are charged to the quota (decided Dec 5, 2026): what the server holds never
/// passes it, a full quota stores the rank's rows (and settles what is held with them) to make room, and every
/// record is counted once in the end.
#[tokio::test]
async fn replays_held_against_the_buffer_are_charged_to_the_quota() {
    let dir = tempfile::tempdir().unwrap();
    let quota = 64 * 1024;
    let server = lane_aa3_support::start_with(
        dir.path(),
        IngestConfig {
            quota_bytes: quota,
            ..held_config()
        },
    )
    .await;
    let source = five();
    let mut put = open(&server, false).await;
    put.send_meta(plain_batch(&source.recs), &v2_metadata(0, source.starts[5]))
        .await;
    wait_held(&server).await;
    let mut most = 0;
    for _ in 0..200 {
        put.send_meta(plain_batch(&source.recs), &v2_metadata(0, source.starts[5]))
            .await;
        most = most.max(server.ingest.buffered_bytes());
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    most = most.max(server.ingest.buffered_bytes());
    assert!(most <= quota, "{most} bytes held past a quota of {quota}");
    let replies = finish(put).await;
    // The quota filled with held replays stored the rows before the stream's end: more than its last
    // acknowledgement.
    assert!(replies.len() > 1, "{replies:?}");
    let sum = summed(&replies);
    assert_eq!(sum.iter().sum::<u64>(), 5 * 201, "{sum:?}");
    assert_eq!(sum[0], 5, "{sum:?}");
}

/// Held replays count toward `flush_steps`: five rows held and three replays of them (twenty rows waiting) store the
/// part at a flush of twenty, and its acknowledgement counts them.
#[tokio::test]
async fn held_replays_count_toward_the_flush_by_size() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(
        dir.path(),
        IngestConfig {
            flush_steps: 20,
            ..held_config()
        },
    )
    .await;
    let source = five();
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    for _ in 0..3 {
        source.send(&mut put, 0, 5).await;
    }
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [5, 15, 0, 0, 0, 0], "{reply}");
}

/// Scalar rows sent again while their twins wait in the buffer are held and settled with them: three replayed, one a
/// conflict, recorded naming the scalars object.
#[tokio::test]
async fn scalar_replays_held_against_the_buffer_are_settled_with_them() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let recs: Vec<Rec> = [step(0, 0.5)]
        .into_iter()
        .chain((0..4).map(|n| scalar(n, 3, 0.5)))
        .collect();
    let source = Source::plain(recs);
    let mut changed = source.recs.clone();
    changed[2].loss = 0.9;
    let changed = Source::plain(changed);
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    changed.send(&mut put, 1, 5).await;
    let sum = summed(&finish(put).await);
    assert_eq!(sum, [5, 3, 1, 0, 0, 0], "{sum:?}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0]["seq"].clone(), found[0]["file"].clone()),
        (json!(1), json!("scalars-00000000-00000003.parquet"))
    );
}

/// A lost race (another writer's ledger entry) with replays held: nothing is acknowledged and nothing of this
/// server's is published, the held replays included.
#[tokio::test]
async fn a_lost_race_with_replays_held_acknowledges_and_publishes_nothing() {
    use std::sync::Arc;
    use tensorquill_server::ledger::{Additions, Ledger, Writer};
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = five();
    let other = Source::plain((0..5).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    wait_held(&server).await;
    other.send(&mut put, 0, 5).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let storage = tensorquill_server::storage::Storage::new(
        Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap()),
        "".into(),
    );
    let store_id = storage.store_id().await.unwrap();
    let mut ledger = Ledger::open(&storage, RUN, 0, ATTEMPT, Writer::new("f".repeat(32), store_id))
        .await
        .unwrap();
    ledger.append(Additions::default()).await.unwrap();
    put.end_requests();
    let refused = loop {
        match put.reply().await {
            Ok(reply) => assert!(reply.get("verdicts").is_none(), "{reply}"),
            Err(status) => break status,
        }
    };
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(ledger_entries(dir.path(), ATTEMPT).len(), 1);
    assert!(findings(dir.path(), ATTEMPT).is_empty());
}

/// A gzip member's line count is fixed by the first batch that names it (decided Dec 5, 2026): a later batch that
/// names another count for the same member is refused whole, INVALID_ARGUMENT naming source_lines, also after a
/// restart (the count is kept in the ledger); and a line of the member never received, sent later, is late.
#[tokio::test]
async fn a_member_named_with_another_line_count_is_refused_and_its_missing_line_is_late() {
    let dir = tempfile::tempdir().unwrap();
    let id = hex(&sha256(b"a gzip source"));
    let row = |step_no: i64, line: i32, lines: i32| {
        let rec = step(step_no, 0.5);
        let text = rec.line();
        Row {
            hash: Some(sha256(&text[..text.len() - 1])),
            place: Some(Place {
                start: 0,
                end: 100,
                line,
                lines,
            }),
            rec,
        }
    };
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        put.send_meta(
            batch(&[row(10, 0, 3)]),
            &v3_metadata(0, 100, &id, json!([[0, 100, 1], [0, 100, 2]])),
        )
        .await;
        assert_eq!(verdicts(&put.reply().await.unwrap()), [1, 0, 0, 0, 0, 0]);
        put.send_meta(batch(&[row(20, 1, 2)]), &v3_metadata(0, 100, &id, json!([[0, 100, 0]])))
            .await;
        let (said, status) = refused_as(&mut put).await;
        assert_eq!(said["refused"]["column"], json!("source_lines"), "{said}");
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        assert!(status.message().contains("source_lines"), "{}", status.message());
    }
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(batch(&[row(20, 1, 2)]), &v3_metadata(0, 100, &id, json!([[0, 100, 0]])))
        .await;
    let (said, _) = refused_as(&mut put).await;
    assert_eq!(
        said["refused"]["column"],
        json!("source_lines"),
        "after a restart: {said}"
    );
    let mut put = open(&server, true).await;
    put.send_meta(
        batch(&[row(5, 2, 3)]),
        &v3_metadata(0, 100, &id, json!([[0, 100, 0], [0, 100, 1]])),
    )
    .await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 0, 0, 0, 1, 0]);
}

async fn refused_as(put: &mut Put) -> (Value, tonic::Status) {
    let said = put.reply().await.expect("the refusal before the status");
    let status = put.reply().await.expect_err("the stream ends refused");
    (said, status)
}

/// A dropped row of a batch that names no sender_attempt (and no attempt of its own) is recorded under the attempt
/// the rank's rows are stored under (decided Dec 5, 2026); with no attempt known at all the batch is refused.
#[tokio::test]
async fn a_dropped_row_goes_under_the_rank_s_attempt_and_with_none_known_the_batch_is_refused() {
    use arrow::array::{ArrayRef, Int64Array};
    use std::sync::Arc;
    let null_attempt_and_step = |source: &Source| {
        let whole = batch(&source.rows(0..1));
        let mut columns: Vec<ArrayRef> = whole.columns().to_vec();
        columns[3] = Arc::new(Int64Array::from(vec![None::<i64>]));
        columns[4] = Arc::new(Int64Array::from(vec![None::<i64>]));
        arrow::record_batch::RecordBatch::try_new(whole.schema(), columns).unwrap()
    };
    let source = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    // No attempt known: refused, nothing recorded.
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    put.send_meta(null_attempt_and_step(&source), &source.metadata(0, 1, &[]))
        .await;
    let status = loop {
        if let Err(status) = put.reply().await {
            break status;
        }
    };
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(!dir
        .path()
        .join("runs")
        .join(RUN)
        .join("rank=0")
        .join("attempt=0")
        .exists());
    // The rank's rows stored under ATTEMPT first: the dropped row's finding goes there.
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    source.send(&mut put, 1, 5).await;
    put.reply().await.unwrap();
    let later = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    put.send_meta(null_attempt_and_step(&later), &later.metadata(0, 1, &[]))
        .await;
    let reply = put.reply().await.unwrap();
    assert_eq!(dropped(&reply), 1, "{reply}");
    let found = findings(dir.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0]["kind"].clone(), found[0]["reason"].clone()),
        (json!("dropped"), json!("step"))
    );
    assert!(!dir
        .path()
        .join("runs")
        .join(RUN)
        .join("rank=0")
        .join("attempt=0")
        .exists());
}

/// An unreadable object met at an attempt's first use (after a restart: its ledger lists it nowhere) is a finding
/// `unproven` naming it, with no key, recorded once; new rows of the attempt are stored, and lines only that object
/// could hold are unproven (decided Dec 5, 2026).
#[tokio::test]
async fn an_unreadable_object_after_a_restart_is_one_finding_and_new_rows_are_stored() {
    let dir = tempfile::tempdir().unwrap();
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 5, 8).await;
        put.reply().await.unwrap();
    }
    std::fs::write(
        attempt_dir(dir.path(), ATTEMPT).join("part-00000000-00000004.parquet"),
        b"not parquet",
    )
    .unwrap();
    for _ in 0..2 {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 8, 10).await;
        let reply = put.reply().await.unwrap();
        assert!(verdicts(&reply)[0] <= 2, "{reply}");
        source.send(&mut put, 0, 5).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 5], "{reply}");
    }
    let found = findings(dir.path(), ATTEMPT);
    let of_object: Vec<&Value> = found.iter().filter(|finding| finding.get("step").is_none()).collect();
    assert_eq!(
        of_object,
        vec![&json!({"kind": "unproven", "attempt": ATTEMPT, "file": "part-00000000-00000004.parquet"})],
        "{found:?}"
    );
}

/// Settlement on the folder route: rows the server's reader of a records folder took, still waiting in the buffer,
/// and the same lines sent over Flight with the same places and hashes: the sent rows are held against the folder's
/// and settled with them at the timed flush, replayed, with one part, one receipt of the whole file and no finding.
/// Since lane S3 (Dec 5, 2026) the values are compared too, so the rows sent are those the sender makes of the lines
/// (`converted`, the folder route's own converter); until then they were the tests' own short rows, other values
/// under the same hashes, and read replayed.
#[tokio::test]
async fn lines_sent_again_over_rows_the_folder_route_holds_are_settled_with_them() {
    use std::sync::Arc;
    use tensorquill_server::folder::offset::OffsetStore;
    use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
    use tensorquill_server::folder::{run, FolderConfig, Progress};
    let records = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let source = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    std::fs::write(records.path().join(format!("{RUN}.rank0.jsonl")), source.bytes()).unwrap();
    let server = lane_aa3_support::start_with(
        store.path(),
        IngestConfig {
            flush_steps: usize::MAX,
            flush_interval: Duration::from_secs(2),
            ..IngestConfig::default()
        },
    )
    .await;
    let mut folder = FolderConfig::new(records.path());
    folder.list_interval = Duration::from_millis(50);
    folder.poll_interval = Duration::from_millis(50);
    folder.cores = Some(2);
    folder.filesystem = Some(tensorquill_server::catalog::place::FsKind::Local);
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        folder,
        Arc::new(Fr4Sink::new(server.ingest.clone())),
        Arc::new(OffsetStore::local(&store.path().join("offsets")).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    wait_held(&server).await;
    let rows = converted(&source, 0, 6);
    let mut put = lane_aa3_support::open(&server.address, RUN, 0, rows.schema()).await;
    put.send_meta(rows, &source.metadata(0, 6, &[])).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 6, 0, 0, 0, 0], "{reply}");
    let _ = stop.send(());
    let _ = task.await;
    assert_eq!(
        objects(store.path(), ATTEMPT),
        vec!["part-00000000-00000005.parquet".to_string()]
    );
    assert!(findings(store.path(), ATTEMPT).is_empty());
    let entries = ledger_entries(store.path(), ATTEMPT);
    assert_eq!(
        entries.last().unwrap()["receipts"][source.source_id()],
        json!([[0, source.starts[6]]])
    );
}
