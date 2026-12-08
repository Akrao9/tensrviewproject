//! A batch refused for its rows (a key column of another type, a negative step) on a stream (from the review of Dec 6,
//! 2026 of the server taking batch metadata version 3 alone): it is counted once by where it begins in its source, the
//! lowest place of its rows whatever their order; each of its rows is recorded in its attempt's ledger as a finding
//! `refused` with its place and hash and the refusal's sentence, which carries no cell's value; a batch whose proof
//! columns cannot be read records nothing; and the same refusal after a restart is recorded once.

use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use arrow::datatypes::{Field, Schema};
use serde_json::{json, Value};

use super::support::*;
use crate::lane_aa3_support::{self, Put};

/// `batch` with its column `name` replaced by `column` (of the column's own type).
fn replaced(batch: &RecordBatch, name: &str, column: ArrayRef) -> RecordBatch {
    let at = batch.schema().index_of(name).unwrap();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields[at] = Field::new(name, column.data_type().clone(), true);
    let mut columns = batch.columns().to_vec();
    columns[at] = column;
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// The rows of lines `lines` of `source` with `step` as text: refused naming `step`, every row placed and hashed.
fn text_steps(source: &Source, lines: &[usize]) -> RecordBatch {
    let rows = batch(&source.rows(lines.iter().copied()));
    let steps: Vec<String> = lines.iter().map(|line| format!("step {line}")).collect();
    replaced(&rows, "step", Arc::new(StringArray::from(steps)))
}

/// Sends `batch` with `metadata` on a stream of its own and waits for the status that ends it.
async fn refused(server: &lane_aa3_support::TestServer, batch: RecordBatch, metadata: &str) -> tonic::Status {
    let mut put: Put = lane_aa3_support::open(&server.address, RUN, 0, batch.schema()).await;
    put.send_meta(batch, metadata).await;
    loop {
        if let Err(status) = put.reply().await {
            return status;
        }
    }
}

fn refused_batches(server: &lane_aa3_support::TestServer) -> Value {
    crate::support::rank_entry(&server.ingest, RUN)["refused_batches"].clone()
}

fn five() -> Source {
    Source::plain((0..5).map(|n| step(n, 0.5)).collect())
}

/// The same refused bytes sent again with their rows in another order are counted once: a batch is counted by the
/// lowest place of its rows. Before the fix it was counted by its first row's place, so the batch sent again with
/// line 1 first began past the furthest refused and was counted again.
#[tokio::test]
async fn a_refused_batch_sent_again_with_its_rows_out_of_order_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let status = refused(&server, text_steps(&source, &[0, 1]), &source.metadata(0, 2, &[])).await;
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert_eq!(refused_batches(&server), json!(1));
    let status = refused(&server, text_steps(&source, &[1, 0]), &source.metadata(0, 2, &[])).await;
    assert!(status.message().contains("`step`"), "{}", status.message());
    assert_eq!(refused_batches(&server), json!(1));
    // A batch that begins past it is counted.
    refused(&server, text_steps(&source, &[3, 2]), &source.metadata(2, 4, &[])).await;
    assert_eq!(refused_batches(&server), json!(2));
}

/// The rank's places of refused batches in the status's restart carry.
fn carried_refusals(server: &lane_aa3_support::TestServer) -> Value {
    let statuses = server.ingest.watchdog_statuses();
    statuses[RUN]["restart"][0]["refused_at"].clone()
}

/// A non-empty `source_id` that is not 64 lowercase hex digits is hashed to a fixed 65-byte `"~<sha256>"` key,
/// never stored as raw sender text: 50 batches naming distinct 200-byte invalid sources are each counted distinctly
/// (while the same invalid source resent is deduplicated) and at most `REFUSALS_KEPT` places are remembered in the
/// carry. 40 more batches of well-formed distinct sources are each counted as well, keeping the carry bounded at
/// `REFUSALS_KEPT`.
#[tokio::test]
async fn refusals_of_made_up_or_many_sources_leave_a_bounded_carry() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    for n in 0..50 {
        let mut metadata: Value = serde_json::from_str(&source.metadata(0, 2, &[])).unwrap();
        metadata["skipped"] = json!("not a list");
        metadata["source_id"] = json!(format!("{n:0>200}"));
        let status = refused(&server, batch(&source.rows(0..2)), &metadata.to_string()).await;
        assert!(status.message().contains("skipped"), "{}", status.message());
    }
    // Sending the first invalid source again is deduplicated (remembered under its hashed key).
    let mut again: Value = serde_json::from_str(&source.metadata(0, 2, &[])).unwrap();
    again["skipped"] = json!("not a list");
    again["source_id"] = json!(format!("{:0>200}", 0));
    let _ = refused(&server, batch(&source.rows(0..2)), &again.to_string()).await;
    assert_eq!(refused_batches(&server), json!(50));
    let carried = carried_refusals(&server);
    let skipped = carried["skipped"].as_object().unwrap();
    assert_eq!(skipped.len(), tensorquill_server::watchdog::REFUSALS_KEPT, "{carried}");
    assert!(
        skipped.keys().all(|k| k.starts_with('~') && k.len() == 65),
        "invalid source keys must be fixed-size hashes, not raw sender text: {carried}"
    );
    for n in 0..40 {
        let mut metadata: Value = serde_json::from_str(&source.metadata(0, 2, &[])).unwrap();
        metadata["source_id"] = json!(format!("{n:064x}"));
        refused(&server, text_steps(&source, &[0, 1]), &metadata.to_string()).await;
    }
    assert_eq!(refused_batches(&server), json!(90));
    let carried = carried_refusals(&server);
    let kept: usize = carried
        .as_object()
        .unwrap()
        .values()
        .map(|sources| sources.as_object().unwrap().len())
        .sum();
    assert_eq!(kept, tensorquill_server::watchdog::REFUSALS_KEPT, "{carried}");
}

/// A server process, killed when dropped, so a test that fails leaves none running.
struct Running(std::process::Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The binary over the store `root`, writing `watchdog.json` every 50 ms, its standard error kept; and its address.
fn binary(root: &std::path::Path, state: &std::path::Path) -> (Running, String) {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state)
        .env("XDG_CACHE_HOME", state.join("cache"))
        .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0.05", "--store"])
        .arg(root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.as_mut().unwrap())
        .read_line(&mut line)
        .unwrap();
    let address = line.trim().strip_prefix("tensorquill-server listening on ").unwrap();
    let address = format!("http://{address}");
    (Running(child), address)
}

/// `batch` sent with `metadata` to the server at `address`, on a stream of its own, to the status that ends it.
async fn refused_by(address: &str, batch: RecordBatch, metadata: &str) {
    let mut put: Put = lane_aa3_support::open(address, RUN, 0, batch.schema()).await;
    put.send_meta(batch, metadata).await;
    while put.reply().await.is_ok() {}
}

/// An unreadable place in the restart carry's `refused_at` is passed over and the rest kept, with one line on
/// standard error naming what was passed over (from the review of Dec 6, 2026: one unreadable value dropped the whole
/// map, so the rank counted again, silently, every refusal it had remembered). Through the binary, which restores the
/// store's statuses at start.
#[tokio::test]
async fn an_unreadable_place_in_the_restart_carry_is_passed_over_and_the_rest_kept_and_said() {
    use std::io::Read;
    let (dir, state) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let source = five();
    let status_file = dir.path().join("runs").join(RUN).join("watchdog.json");
    let written = |want: Value| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let status: Value = std::fs::read(&status_file)
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .unwrap_or(Value::Null);
            if status["ranks"][0]["refused_batches"] == want {
                return status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "refused_batches never {want}: {status}"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };
    let (first, address) = binary(dir.path(), state.path());
    refused_by(&address, text_steps(&source, &[0, 1]), &source.metadata(0, 2, &[])).await;
    let mut status = written(json!(1));
    drop(first);
    let carried = &mut status["restart"][0]["refused_at"];
    carried["step"]["made-up"] = json!("not a place");
    carried["attempt"] = json!(5);
    std::fs::write(&status_file, serde_json::to_vec(&status).unwrap()).unwrap();
    let (mut child, address) = binary(dir.path(), state.path());
    // The same refused bytes again: remembered, so not counted again; then a batch past them, which is.
    refused_by(&address, text_steps(&source, &[0, 1]), &source.metadata(0, 2, &[])).await;
    refused_by(&address, text_steps(&source, &[2, 3]), &source.metadata(2, 4, &[])).await;
    let status = written(json!(2));
    let _ = child.0.kill();
    let _ = child.0.wait();
    let mut stderr = String::new();
    child.0.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
    assert_eq!(status["ranks"][0]["refused_batch_keys"], json!({"step": 2}), "{status}");
    let said: Vec<&str> = stderr.lines().filter(|line| line.contains("refused_at")).collect();
    assert_eq!(said.len(), 1, "{stderr}");
    assert!(said[0].contains("made-up") && said[0].contains("attempt"), "{stderr}");
}

/// `metadata` (a version 3 batch's) naming the sender's attempt, which a refused row is recorded under.
fn with_attempt(metadata: &str) -> String {
    let mut metadata: Value = serde_json::from_str(metadata).unwrap();
    metadata["sender_attempt"] = json!(ATTEMPT);
    metadata.to_string()
}

/// The findings `refused` of every ledger entry of the attempt, each as often as entries hold it.
fn refused_findings(root: &std::path::Path) -> Vec<Value> {
    ledger_entries(root, ATTEMPT)
        .iter()
        .flat_map(|entry| entry["findings"].as_array().cloned().unwrap_or_default())
        .filter(|finding| finding["kind"] == "refused")
        .collect()
}

/// A stream's batch of several rows refused for its rows (here its step column is text) has each row recorded in its
/// attempt's ledger as a finding `refused`: its source, place, hash and the refusal's sentence, written before the
/// refusal is answered. Until this test, only four folder tests failed when the stream's record_refused was taken out.
#[tokio::test]
async fn each_row_of_a_stream_s_refused_batch_is_recorded_as_a_finding_refused() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let status = refused(
        &server,
        text_steps(&source, &[0, 1, 2]),
        &with_attempt(&source.metadata(0, 3, &[])),
    )
    .await;
    let found = refused_findings(dir.path());
    let want: Vec<Value> = (0..3)
        .map(|line| {
            let place = source.place(line);
            json!({"kind": "refused", "source_id": source.source_id(), "place": [place.start, place.end, 0],
                   "attempt": ATTEMPT, "sent_sha256": tensorquill_server::proof::hex(&source.hash(line)),
                   "reason": status.message()})
        })
        .collect();
    assert_eq!(found, want);
}

/// A batch whose proof columns cannot be read as their types is refused and records nothing: it has no place or hash
/// to record (the doc of `record_refused` said such a refusal was recorded).
#[tokio::test]
async fn a_batch_whose_proof_columns_cannot_be_read_records_no_finding() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let rows = batch(&source.rows(0..3));
    let starts = Arc::new(StringArray::from(vec!["0", "1", "2"]));
    let status = refused(
        &server,
        replaced(&rows, "source_start", starts),
        &with_attempt(&source.metadata(0, 3, &[])),
    )
    .await;
    assert!(
        status.message().contains("`source_start` is Utf8"),
        "{}",
        status.message()
    );
    // A batch stored after it writes the attempt's next entry: no finding comes with it.
    let mut put = open(&server, true).await;
    put.send_meta(batch(&source.rows(0..3)), &with_attempt(&source.metadata(0, 3, &[])))
        .await;
    put.reply().await.expect("an acknowledgement");
    assert!(!ledger_entries(dir.path(), ATTEMPT).is_empty());
    assert_eq!(refused_findings(dir.path()), Vec::<Value>::new());
}

/// A batch refused for a negative step (a refusal that names no column, so no refused range is confirmed) has its rows
/// recorded before its refusal is answered, with no later batch: until Dec 7, 2026 they waited for the attempt's next
/// entry, and with none they stayed in memory and were lost at a restart.
#[tokio::test]
async fn the_rows_of_a_batch_refused_for_a_negative_step_are_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let rows = batch(&source.rows(0..2));
    let negative = replaced(&rows, "step", Arc::new(arrow::array::Int64Array::from(vec![-7, 1])));
    let status = refused(&server, negative, &with_attempt(&source.metadata(0, 2, &[]))).await;
    assert!(status.message().contains("negative"), "{}", status.message());
    let found = refused_findings(dir.path());
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!(found[0]["step"], json!(-7), "{found:?}");
}

/// A finding's reason is the refusal's sentence, built from the server's words, the batch's schema (column and field
/// names and types) and a step or `seq` number, which is a key (the finding names it in its own field too); never a
/// cell's value. Rows that hold marked text and a marked float are refused for a negative step and, as text, for their
/// step column's type: no finding holds either mark.
#[tokio::test]
async fn no_cell_value_reaches_a_finding_s_reason() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = five();
    let marked = |rows: RecordBatch| {
        let n = rows.num_rows();
        let rows = replaced(
            &rows,
            "extra_json",
            Arc::new(StringArray::from(vec!["{\"secret\": \"CELL-TEXT-MARK\"}"; n])),
        );
        replaced(
            &rows,
            "grad_norm",
            Arc::new(arrow::array::Float64Array::from(vec![0.987654321; n])),
        )
    };
    let negative = replaced(
        &batch(&source.rows(0..2)),
        "step",
        Arc::new(arrow::array::Int64Array::from(vec![-7, 1])),
    );
    let status = refused(&server, marked(negative), &with_attempt(&source.metadata(0, 2, &[]))).await;
    assert!(status.message().contains("-7"), "{}", status.message());
    let text = replaced(
        &batch(&source.rows(2..4)),
        "step",
        Arc::new(StringArray::from(vec!["STEP-TEXT-MARK"; 2])),
    );
    refused(&server, marked(text), &with_attempt(&source.metadata(2, 4, &[]))).await;
    let found = refused_findings(dir.path());
    assert_eq!(found.len(), 4, "{found:?}");
    let written = serde_json::to_string(&found).unwrap();
    for mark in ["CELL-TEXT-MARK", "STEP-TEXT-MARK", "987654321"] {
        assert!(!written.contains(mark), "{mark} in {written}");
    }
}

/// The same batch refused for its rows after a restart records nothing again (note 7b of the review of Dec 6, 2026): a
/// new server's handle seeds what it knows from the ledger's newest checkpoint and the deltas after it, and the ledger
/// dedupes every finding at its append against every checkpoint (`tests/ledger/proof_findings.rs` holds that for
/// findings older than the newest checkpoint). Each finding is written once, by the first server.
#[tokio::test]
async fn a_refused_batch_sent_again_after_a_restart_is_recorded_once() {
    let dir = tempfile::tempdir().unwrap();
    let source = five();
    let metadata = with_attempt(&source.metadata(0, 3, &[]));
    for _ in 0..2 {
        let server = lane_aa3_support::start(dir.path()).await;
        refused(&server, text_steps(&source, &[0, 1, 2]), &metadata).await;
        // A batch stored after it writes an entry, which would carry a finding recorded again.
        let mut put = open(&server, true).await;
        put.send_meta(batch(&source.rows(3..5)), &with_attempt(&source.metadata(3, 5, &[])))
            .await;
        put.reply().await.expect("an acknowledgement");
    }
    let found = refused_findings(dir.path());
    assert_eq!(found.len(), 3, "{found:?}");
}
