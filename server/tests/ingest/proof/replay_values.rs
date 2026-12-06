//! Lane S3 (Dec 5, 2026): the values of a row sent again are compared on every replay. Until lane S3 a row at or
//! below the watermark whose sent and stored hashes were both at hand was judged on them alone (the same hash and place,
//! replayed), and its values were never read: on the Flight route the hash and the place are the sender's word, so a
//! row sent again with one metric changed and the first send's hash and place read `replayed`. Each test here sends such
//! a row at one of the three places a replay is judged: against a part or scalars object stored (`Ingest::judge`),
//! against the rows still in the buffer (held, then settled when their object is created) and against the object a
//! create met under its name (`Differs`, `Ingest::against_object`); each must read `conflict`, recorded in the ledger,
//! and again after a restart. Run on an Apple M1 Pro, Dec 5, 2026.

use serde_json::{json, Value};

use super::support::*;
use crate::lane_aa3_support;

/// The rows of `source` with line `at`'s value changed and its hash and place as the first send's.
fn forged(source: &Source, at: usize) -> Vec<Row> {
    let mut rows = source.rows(0..source.recs.len());
    rows[at].rec.loss = 0.9;
    rows
}

/// `rows` sent as lines `0..rows.len()` of `source`, in one version 3 batch.
async fn send_rows(put: &mut lane_aa3_support::Put, source: &Source, rows: &[Row]) {
    put.send_meta(batch(rows), &source.metadata(0, rows.len(), &[])).await;
}

/// The one finding of the attempt, a conflict on the line `at` of `source`, whose sent and stored hashes are the same
/// hash (the values differ), naming `file`; `key` is `step` or `seq`.
fn the_conflict(root: &std::path::Path, source: &Source, at: usize, key: (&str, i64), file: &str) {
    let found = findings(root, ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    let place = source.place(at);
    let hash = tensorquill_server::proof::hex(&source.hash(at));
    let mut wanted = json!({
        "kind": "conflict", "source_id": source.source_id(), "place": [place.start, place.end, 0],
        "attempt": ATTEMPT, "sent_sha256": hash, "stored_sha256": hash, "file": file,
    });
    wanted[key.0] = json!(key.1);
    assert_eq!(found[0], wanted);
}

/// Writes `rows` as the object `name` of the attempt, behind the server's back.
fn plant(root: &std::path::Path, name: &str, rows: &[Row]) {
    let dir = attempt_dir(root, ATTEMPT);
    std::fs::create_dir_all(&dir).unwrap();
    let file = std::fs::File::create(dir.join(name)).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema(true), None).unwrap();
    writer.write(&batch(rows)).unwrap();
    writer.close().unwrap();
}

fn steps(n: i64) -> Source {
    Source::plain((0..n).map(|n| step(n, 0.5)).collect())
}

fn scalars(n: i64) -> Source {
    Source::plain((0..n).map(|n| scalar(n, 100 + n, 0.5)).collect())
}

/// A step row first, then scalar rows seq 0 to `n - 1`: a batch of scalar rows alone is stored at once, one with a step
/// row is held.
fn step_and_scalars(n: i64) -> Source {
    Source::plain(
        [step(0, 0.5)]
            .into_iter()
            .chain((0..n).map(|n| scalar(n, 10, 0.5)))
            .collect(),
    )
}

/// Against a stored part: the row with its value changed is a conflict, recorded once with the stored hash (the
/// same as the sent one) and the part's name, and judged the same after a restart; the part is not replaced.
#[tokio::test]
async fn a_step_row_sent_again_with_the_stored_hash_and_another_value_is_a_conflict_against_its_part() {
    let dir = tempfile::tempdir().unwrap();
    let source = steps(5);
    let forged = forged(&source, 2);
    for server in 0..2 {
        let server_ = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server_, true).await;
        if server == 0 {
            source.send(&mut put, 0, 5).await;
            assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
        }
        send_rows(&mut put, &source, &forged).await;
        let reply: Value = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "server {server}: {reply}");
        the_conflict(dir.path(), &source, 2, ("step", 2), "part-00000000-00000004.parquet");
    }
    assert_eq!(
        objects(dir.path(), ATTEMPT),
        vec!["part-00000000-00000004.parquet".to_string()]
    );
}

/// The same for scalar rows, judged on their seq against the scalars object.
#[tokio::test]
async fn a_scalar_row_sent_again_with_the_stored_hash_and_another_value_is_a_conflict_against_its_object() {
    let dir = tempfile::tempdir().unwrap();
    let source = scalars(5);
    let forged = forged(&source, 3);
    for server in 0..2 {
        let server_ = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server_, true).await;
        if server == 0 {
            source.send(&mut put, 0, 5).await;
            assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
        }
        send_rows(&mut put, &source, &forged).await;
        let reply: Value = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "server {server}: {reply}");
        the_conflict(dir.path(), &source, 3, ("seq", 3), "scalars-00000000-00000004.parquet");
    }
}

/// Against the rows still in the buffer: the replay is held with them, and once they are stored it is the conflict,
/// naming their part; after a restart the same replay is judged against the part, and is a conflict again.
#[tokio::test]
async fn a_step_row_sent_again_while_its_twin_is_buffered_is_a_conflict_once_settled() {
    let dir = tempfile::tempdir().unwrap();
    let source = steps(5);
    let forged = forged(&source, 2);
    {
        let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 5).await;
        wait_held(&server).await;
        send_rows(&mut put, &source, &forged).await;
        let replies = finish(put).await;
        assert_eq!(summed(&replies), [5, 4, 1, 0, 0, 0], "{replies:?}");
        server.ingest.shutdown().await.unwrap();
    }
    the_conflict(dir.path(), &source, 2, ("step", 2), "part-00000000-00000004.parquet");
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    send_rows(&mut put, &source, &forged).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
    the_conflict(dir.path(), &source, 2, ("step", 2), "part-00000000-00000004.parquet");
}

/// The same for scalar rows held with a step row.
#[tokio::test]
async fn a_scalar_row_sent_again_while_its_twin_is_buffered_is_a_conflict_once_settled() {
    let dir = tempfile::tempdir().unwrap();
    let source = step_and_scalars(3);
    let forged = forged(&source, 2);
    {
        let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 4).await;
        wait_held(&server).await;
        send_rows(&mut put, &source, &forged).await;
        let replies = finish(put).await;
        assert_eq!(summed(&replies), [4, 3, 1, 0, 0, 0], "{replies:?}");
        server.ingest.shutdown().await.unwrap();
    }
    the_conflict(dir.path(), &source, 2, ("seq", 1), "scalars-00000000-00000002.parquet");
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    send_rows(&mut put, &source, &forged).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 3, 1, 0, 0, 0], "{reply}");
    the_conflict(dir.path(), &source, 2, ("seq", 1), "scalars-00000000-00000002.parquet");
}

/// Against the object a create met under its name (`Differs`): an object that holds the buffered rows' hashes and places
/// with one value changed. The buffered row of that key, and the same row sent again and held with it (the same line
/// as its twin), are conflicts; the rest are replayed. After a restart the buffered rows sent again are judged against
/// that object: the same.
#[tokio::test]
async fn buffered_and_held_step_rows_settled_against_an_object_with_the_same_hashes_and_another_value_are_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let source = steps(5);
    {
        let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 5).await;
        wait_held(&server).await;
        source.send(&mut put, 0, 5).await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        plant(dir.path(), "part-00000000-00000004.parquet", &forged(&source, 2));
        let replies = finish(put).await;
        assert_eq!(summed(&replies), [0, 8, 2, 0, 0, 0], "{replies:?}");
        server.ingest.shutdown().await.unwrap();
    }
    the_conflict(dir.path(), &source, 2, ("step", 2), "part-00000000-00000004.parquet");
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 4, 1, 0, 0, 0], "{reply}");
    the_conflict(dir.path(), &source, 2, ("step", 2), "part-00000000-00000004.parquet");
}

/// The same for scalar rows, against a scalars object met under its name.
#[tokio::test]
async fn buffered_scalar_rows_settled_against_an_object_with_the_same_hashes_and_another_value_are_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let source = step_and_scalars(3);
    {
        let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 4).await;
        wait_held(&server).await;
        plant(
            dir.path(),
            "scalars-00000000-00000002.parquet",
            &forged(&source, 2)[1..4],
        );
        let replies = finish(put).await;
        assert_eq!(summed(&replies), [1, 2, 1, 0, 0, 0], "{replies:?}");
        server.ingest.shutdown().await.unwrap();
    }
    the_conflict(dir.path(), &source, 2, ("seq", 1), "scalars-00000000-00000002.parquet");
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 4).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 3, 1, 0, 0, 0], "{reply}");
}
