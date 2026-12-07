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
//!
//! Until Dec 6, 2026 it also held, ignored as a recorded limit, a refusal of a batch of metadata version 1 or 2 that
//! named no start; the server no longer takes those versions. A refused stream told nothing is told 0 under version 3
//! (`refusal_offsets.rs`).

#![allow(dead_code)]

use std::path::Path as FsPath;
use std::time::Duration;

use arrow::array::Int64Array;
use serde_json::json;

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
