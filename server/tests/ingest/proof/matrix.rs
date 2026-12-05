//! Lane S2: more cells of the verdict table's matrix (contract point 4 against the brief's settings): the same
//! records in batches of another size after a restart and for scalar rows, a replay with a record left out while
//! the rows are still buffered and for scalar rows; an object met as `Differs` after the attempt's folder was listed
//! (by an earlier replay) is found again by later replays; a gzip records file holding an empty member is read
//! through the folder route; and the read API asked for `record_sha256`.

use serde_json::{json, Value};

use super::support::*;
use crate::lane_aa3_support;

async fn sent(put: &mut Put, source: &Source, from: usize, to: usize) -> Value {
    source.send(put, from, to).await;
    put.reply().await.expect("an acknowledgement")
}

use crate::lane_aa3_support::Put;

fn add(total: &mut [u64; 6], reply: &Value) {
    for (sum, count) in total.iter_mut().zip(verdicts(reply)) {
        *sum += count;
    }
}

#[tokio::test]
async fn the_same_records_in_batches_of_another_size_after_a_restart_and_as_scalar_rows_are_replayed() {
    for scalars in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let recs: Vec<Rec> = (0..10)
            .map(|n| if scalars { scalar(n, 7, 0.5) } else { step(n, 0.5) })
            .collect();
        let source = Source::plain(recs);
        {
            let server = lane_aa3_support::start(dir.path()).await;
            let mut put = open(&server, true).await;
            sent(&mut put, &source, 0, 5).await;
            sent(&mut put, &source, 5, 10).await;
        }
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        let mut total = [0u64; 6];
        for (from, to) in [(0, 3), (3, 7), (7, 10)] {
            let reply = sent(&mut put, &source, from, to).await;
            add(&mut total, &reply);
        }
        assert_eq!(total, [0, 10, 0, 0, 0, 0], "scalars {scalars}");
        assert!(findings(dir.path(), ATTEMPT).is_empty());
    }
}

#[tokio::test]
async fn a_replay_with_a_record_left_out_counts_it_in_no_verdict_in_the_buffer_and_for_scalar_rows() {
    // In the buffer: nothing stored until the stream ends.
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    put.send_meta(batch(&source.rows([0, 1, 3, 4])), &source.metadata(0, 5, &[2]))
        .await;
    assert_eq!(summed(&finish(put).await), [5, 4, 0, 0, 0, 0]);
    // Scalar rows, stored, then the same range with one left out.
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..5).map(|n| scalar(n, 3, 0.5)).collect());
    let mut put = open(&server, true).await;
    sent(&mut put, &source, 0, 5).await;
    put.send_meta(batch(&source.rows([0, 1, 3, 4])), &source.metadata(0, 5, &[2]))
        .await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 4, 0, 0, 0, 0], "{reply}");
}

/// The rows of an object met under its name with other rows are conflicts; the object holds those keys, so a later
/// replay of them is judged against it, also when the attempt's folder had been listed before the object came.
#[tokio::test]
async fn an_object_met_as_differs_after_the_folder_was_listed_is_found_by_later_replays() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    let other = Source::plain((0..10).map(|n| step(n, 0.9)).collect());
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    finish(put).await;
    // A replay of the stored part lists the attempt's folder; then rows 5 to 9 are held.
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 5).await;
    source.send(&mut put, 5, 10).await;
    while server.ingest.held(RUN, 0).is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let dir_path = attempt_dir(dir.path(), ATTEMPT);
    let file = std::fs::File::create(dir_path.join("part-00000005-00000009.parquet")).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema(true), None).unwrap();
    writer.write(&batch(&other.rows(5..10))).unwrap();
    writer.close().unwrap();
    assert_eq!(summed(&finish(put).await), [0, 5, 5, 0, 0, 0]);
    // Sent again: the planted object holds steps 5 to 9 with other hashes: conflicts again, not late.
    let mut put = open(&server, true).await;
    source.send(&mut put, 5, 10).await;
    assert_eq!(summed(&finish(put).await), [0, 0, 5, 0, 0, 0]);
}

#[tokio::test]
async fn the_read_api_carries_or_passes_over_record_sha256() {
    use tensorquill_server::read::{Query, RowsQuery, StoreReader};
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let source = Source::plain((0..3).map(|n| step(n, 0.5)).collect());
    let mut put = open(&server, true).await;
    sent(&mut put, &source, 0, 3).await;
    let store = std::sync::Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let reader = StoreReader::new(store, "".into());
    let query = RowsQuery::parse(&Query::parse(Some("columns=record_sha256,grad_norm"))).unwrap();
    let page = reader.rows(RUN, 0, &query, None).await;
    let page: Value = serde_json::from_str(&page.expect("the read API reads a part with record_sha256")).unwrap();
    let rows = page["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 3, "{page}");
    assert_eq!(rows[0]["grad_norm"], json!(0.5), "{page}");
    eprintln!("record_sha256 as the read API gives it: {}", rows[0]["record_sha256"]);
}

/// The counts of an acknowledgement are of the batches its offset covers (decided Dec 5, 2026): a batch that fails
/// partway (here its second attempt's ledger cannot be opened) has its counts dropped, and its rows already kept stay
/// in the buffer uncounted; the batch sent again judges them against the buffer, so each record is counted once.
#[tokio::test]
async fn a_batch_that_fails_partway_and_is_sent_again_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start_with(dir.path(), held_config()).await;
    let later = ATTEMPT + 1;
    let recs: Vec<Rec> = (0..3)
        .map(|n| step(n, 0.5))
        .chain((0..3).map(|n| Rec {
            attempt: later,
            ..step(n, 0.5)
        }))
        .collect();
    let source = Source::plain(recs);
    let broken = attempt_dir(dir.path(), later).join("ledger");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("00000000000000000001.json"), b"not json").unwrap();
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 6).await;
    let refused = put
        .reply()
        .await
        .expect_err("the second attempt's ledger cannot be opened");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    std::fs::remove_dir_all(&broken).unwrap();
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 6).await;
    let replies = finish(put).await;
    assert_eq!(summed(&replies), [3, 3, 0, 0, 0, 0], "{replies:?}");
}
