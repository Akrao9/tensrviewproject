//! Review of lane S1 at 32549234: tests that show a fault. Each fails at that tip.

#[path = "../ledger/support.rs"]
#[allow(dead_code)]
mod support;

use std::sync::atomic::Ordering;

use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use tensorquill_server::ledger::{Additions, Appended, EntryKind, FileEntry, FileKind, Ledger, Writer};

use support::{names_under, Double};

const LEDGER: &str = "root/runs/r/rank=0/attempt=1/ledger";

fn writer(name: &str) -> Writer {
    Writer::new(name, "0123456789abcdef0123456789abcdef")
}

fn file(key: &str, first: i64, last: i64, rows: u64) -> FileEntry {
    FileEntry {
        key: key.to_string(),
        kind: FileKind::Part,
        first,
        last,
        rows,
        bytes: 1000,
        hashed: true,
        adopted: false,
    }
}

/// An entry named with the largest u64 (data read from the store) is opened, and the next append computes
/// last + 1, which panics in a debug build (ledger.rs, append) and wraps to entry 0 in a release build.
#[tokio::test]
async fn an_entry_numbered_u64_max_makes_the_next_append_an_error_not_a_panic() {
    let double = Double::memory();
    let storage = support::storage(double.clone());
    let n = u64::MAX;
    let body = format!(
        r#"{{"ledger":1,"n":{n},"kind":"checkpoint","folds":{},"writer":{{"server":"x","store_id":"y"}},"at_ms":0}}"#,
        n - 1
    );
    double
        .inner
        .put(
            &Path::from(format!("{LEDGER}/{n:020}.json")),
            PutPayload::from(body.into_bytes()),
        )
        .await
        .unwrap();
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer("a"), None).await.unwrap();
    assert_eq!(ledger.state().last, u64::MAX);
    let appended =
        futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(ledger.append(Additions::default()))).await;
    assert!(
        matches!(appended, Ok(Err(_))),
        "an append after entry u64::MAX must be an error: {:?}",
        appended
            .as_ref()
            .map(|r| r.as_ref().map_err(|e| e.to_string()))
            .map_err(|_| "panicked")
    );
}

/// One append per new part, as a caller recording each flush would make. With a checkpoint of the whole state
/// forced every 256 entries, the bytes written to the ledger grow with the square of the parts: at 20,000 parts
/// 100.8 MB in all for a state of 2.4 MB (measured on an M-series Mac, Dec 5, 2026, in memory).
#[tokio::test]
async fn the_ledger_bytes_written_stay_within_a_constant_of_the_state() {
    let double = Double::memory();
    let storage = support::storage(double.clone());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer("a"), None).await.unwrap();
    let n = 20_000i64;
    let mut checkpoints = 0;
    for i in 0..n {
        let mut additions = Additions::default();
        additions
            .receipts
            .insert("source".into(), vec![[i * 100, i * 100 + 100]]);
        additions.files.push(file(
            &format!("part-{:08}-{:08}.parquet", i * 10, i * 10 + 9),
            i * 10,
            i * 10 + 9,
            10,
        ));
        if let Appended::Written {
            kind: EntryKind::Checkpoint,
            ..
        } = ledger.append(additions).await.unwrap()
        {
            checkpoints += 1;
        }
    }
    let metas: Vec<object_store::ObjectMeta> =
        futures::TryStreamExt::try_collect(double.inner.list(Some(&Path::from(LEDGER))))
            .await
            .unwrap();
    let total: u64 = metas.iter().map(|m| m.size).sum();
    let largest = metas.iter().map(|m| m.size).max().unwrap();
    assert!(
        total < 8 * largest,
        "{n} parts, {checkpoints} checkpoints: {total} bytes written for a state of {largest} bytes"
    );
}

/// The probe's first create is stored and its reply lost: the probe fails, as it should, but returns before its
/// removal, so the probe object stays at the store's root.
#[tokio::test]
async fn a_probe_whose_first_reply_is_lost_leaves_no_object() {
    let double = Double::memory();
    double.knobs.land_then_fail.store(1, Ordering::SeqCst);
    assert!(support::storage(double.clone()).probe_create_only().await.is_err());
    let left = names_under(double.inner.as_ref(), "").await;
    assert!(left.is_empty(), "{left:?}");
}
