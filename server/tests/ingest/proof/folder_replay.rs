//! Lane S2: the verdicts through the folder route. The server's own reader of a records folder sends the record
//! proof as a sender does, so reading a file again from its start (another offsets folder: as after its offset was
//! lost) replays every record, and a file whose value changed under the same bytes' length is a conflict recorded
//! in the ledger.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tensorquill_server::folder::offset::OffsetStore;
use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
use tensorquill_server::folder::{run, FolderConfig, Progress};
use tensorquill_server::ingest::{Ingest, IngestConfig};

use super::support::*;

/// Reads the records folder `records` into the store `store` until `bytes` are stored, its offsets kept in
/// `offsets`.
async fn read_folder(records: &Path, store: &Path, offsets: &Path, bytes: u64) {
    let config = IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_millis(50),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(crate::support::storage(store), config);
    let flusher = ingest.spawn_flusher();
    let mut folder = FolderConfig::new(records);
    folder.list_interval = Duration::from_millis(50);
    folder.poll_interval = Duration::from_millis(50);
    folder.cores = Some(2);
    folder.filesystem = Some(tensorquill_server::catalog::place::FsKind::Local);
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        folder,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(offsets).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !progress
        .snapshot()
        .ranks
        .first()
        .is_some_and(|rank| rank.bytes_stored == bytes)
    {
        assert!(
            std::time::Instant::now() < deadline,
            "not stored: {:?}",
            progress.snapshot()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let _ = stop.send(());
    let _ = task.await;
    flusher.abort();
}

/// A gzip member of no text (a `gzip` tool's, between two of records) is a unit with no line: skipped whole, so
/// the batch's places still tile its bytes and the records after it are stored.
#[tokio::test]
async fn a_gzip_file_with_an_empty_member_is_read_through() {
    use std::io::Write;
    let gz = |text: &[u8]| {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(text).unwrap();
        encoder.finish().unwrap()
    };
    let records = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let source = Source::plain((0..4).map(|n| step(n, 0.5)).collect());
    let mut bytes = gz(&source.lines[..2].concat());
    bytes.extend(gz(b""));
    bytes.extend(gz(&source.lines[2..].concat()));
    std::fs::write(records.path().join(format!("{RUN}.rank0.jsonl.gz")), &bytes).unwrap();
    read_folder(
        records.path(),
        store.path(),
        &store.path().join("offsets"),
        bytes.len() as u64,
    )
    .await;
    let stored: Vec<String> = objects(store.path(), ATTEMPT);
    assert_eq!(stored, vec!["part-00000000-00000003.parquet".to_string()]);
}

#[tokio::test]
async fn a_file_read_again_is_replayed_and_a_changed_value_is_a_conflict() {
    let records = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let source = Source::plain((0..6).map(|n| step(n, 0.5)).collect());
    let file = records.path().join(format!("{RUN}.rank0.jsonl"));
    std::fs::write(&file, source.bytes()).unwrap();
    let size = source.bytes().len() as u64;
    read_folder(records.path(), store.path(), &store.path().join("offsets-a"), size).await;
    assert_eq!(
        objects(store.path(), ATTEMPT),
        vec!["part-00000000-00000005.parquet".to_string()]
    );
    // The same file from its start: every record replayed, nothing found.
    read_folder(records.path(), store.path(), &store.path().join("offsets-b"), size).await;
    assert!(findings(store.path(), ATTEMPT).is_empty());
    assert_eq!(objects(store.path(), ATTEMPT).len(), 1);
    // Step 4's value changed, its line as long: a conflict, and nothing stored is replaced.
    let mut recs = source.recs.clone();
    recs[4].loss = 0.9;
    let changed = Source::plain(recs);
    assert_eq!(changed.starts, source.starts);
    std::fs::write(&file, changed.bytes()).unwrap();
    read_folder(records.path(), store.path(), &store.path().join("offsets-c"), size).await;
    let found = findings(store.path(), ATTEMPT);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (
            found[0]["kind"].clone(),
            found[0]["step"].clone(),
            found[0]["source_id"].clone()
        ),
        (json!("conflict"), json!(4), json!(source.source_id()))
    );
}
