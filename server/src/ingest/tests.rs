//! The unit tests of `ingest.rs`, moved out of its inline `mod tests`; they use everything of the parent
//! (`use super::*`).

use super::heartbeat::{kept_stack, MAX_HEARTBEAT_STACK_BYTES};
use super::statuses::status_refresh_due;
use super::*;

#[test]
fn a_heartbeats_stack_is_kept_only_as_an_object_of_a_bounded_size() {
    let stack = serde_json::json!({"threads": []});
    assert_eq!(
        kept_stack(Some(stack.clone()), MAX_HEARTBEAT_STACK_BYTES),
        Some(stack.clone())
    );
    assert_eq!(kept_stack(Some(stack), MAX_HEARTBEAT_STACK_BYTES + 1), None);
    assert_eq!(kept_stack(Some(serde_json::json!("x".repeat(10))), 100), None);
    assert_eq!(kept_stack(None, 100), None);
}

/// RUST-18. One stream-error line per interval; the errors between are counted in the next.
#[test]
fn stream_error_lines_are_held_to_one_per_interval() {
    let t0 = Instant::now();
    let mut log = ErrorLog::default();
    assert_eq!(log.due(t0), Some(0));
    assert_eq!(log.due(t0 + Duration::from_secs(1)), None);
    assert_eq!(log.due(t0 + Duration::from_secs(9)), None);
    assert_eq!(log.due(t0 + STREAM_ERROR_LOG_INTERVAL), Some(2));
    assert_eq!(log.due(t0 + STREAM_ERROR_LOG_INTERVAL * 3), Some(0));
}

#[test]
fn status_refresh_due_absorbs_tick_jitter_without_short_circuiting_tests() {
    let thirty = Duration::from_secs(30);
    assert!(!status_refresh_due(Duration::from_secs(20), thirty));
    assert!(status_refresh_due(Duration::from_millis(29_999), thirty));
    assert!(status_refresh_due(thirty, thirty));

    let short = Duration::from_millis(150);
    assert!(!status_refresh_due(Duration::from_millis(10), short));
    assert!(status_refresh_due(Duration::from_millis(140), short));
    assert!(status_refresh_due(Duration::from_millis(200), short));
}
/// Note 7c of the review of Dec 6, 2026: the folder reader drops its rows at a typed refusal and keeps their pending
/// batches for the next rows (`folder/follow.rs`, `put`), whose acknowledgement covers every row then held for the
/// rank. Had a panic's reset of the rank's buffer dropped rows the first rows put and left unstored, the next rows'
/// acknowledgement would save the offset past them (the first rows would have been told, at their next put,
/// `after_a_fault`, but the reader no longer has them). Every typed refusal of the row path stores what the rank
/// holds before it is answered (`confirm_refusal` for one naming a column, `accept` for one naming none, since Dec
/// 7, 2026), so the pending batches carried over are of stored rows and a reset after the refusal drops none of them.
/// Here the refusal names no column (a negative step): before Dec 7 it stored nothing first, and steps 0 to 2 were
/// lost under the next rows' acknowledgement of 70. Left: a refusal whose flush fails (a store error) leaves the rows
/// held, and the reader's carry-over is then still exposed to a reset.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_held_before_a_typed_refusal_are_stored_so_a_reset_after_it_loses_none() {
    use super::injected::{self, Point};
    use super::test_support::{proved, schema, stored_steps, v3_metadata};
    let run = "review-7c-reset";
    let rows_of = |steps: std::ops::Range<i64>| {
        let text: String = steps
            .clone()
            .map(|step| {
                let row = serde_json::json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": 1,
                                                 "step": step, "ts": step as f64, "grad_norm": 1.0});
                format!("{row}\n")
            })
            .collect();
        let mut reader = arrow::json::ReaderBuilder::new(schema())
            .with_batch_size(steps.clone().count())
            .build(std::io::Cursor::new(text))
            .unwrap();
        reader.next().unwrap().unwrap()
    };
    let put = |steps: std::ops::Range<i64>, start: i64, end: i64| {
        let rows = rows_of(steps.clone());
        let metadata = v3_metadata(run, 0, start, end, rows.num_rows())
            .to_string()
            .into_bytes();
        (proved(&rows, start, end), metadata)
    };
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let config = IngestConfig {
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(crate::storage::Storage::new(store, "".into()), config);
    let mut first = ingest.folder_rows(run, 0).unwrap();
    let (batch, metadata) = put(0..3, 0, 30);
    first.put(batch, &metadata).await.unwrap();
    let (batch, metadata) = put(-1..1, 30, 50);
    let refused = first.put(batch, &metadata).await.unwrap_err();
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    drop(first);
    injected::arm(run, Point::Accept);
    let panicked = {
        let ingest = ingest.clone();
        let (batch, metadata) = put(3..5, 50, 70);
        tokio::spawn(async move { ingest.folder_rows(run, 0).unwrap().put(batch, &metadata).await })
    };
    assert!(panicked.await.unwrap_err().is_panic());
    let mut next = ingest.folder_rows(run, 0).unwrap();
    let (batch, metadata) = put(3..5, 50, 70);
    next.put(batch, &metadata).await.unwrap();
    assert_eq!(next.flush().await.unwrap(), Some(70));
    assert_eq!(stored_steps(dir.path(), run), vec![0, 1, 2, 3, 4]);
}
