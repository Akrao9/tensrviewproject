//! The review of lane S1 at 32549234 (Dec 5, 2026) and the changes it asked for. A checkpoint holds receipts,
//! unplaced ranges, findings and the totals whole, but only the files listed since the previous checkpoint, with
//! `prev` naming that one, so that the bytes written grow with the run and not with its square (20,000 one-part
//! appends wrote 100.8 MB for a state of 2.4 MB before); every file is read on demand by walking `prev`
//! (`Ledger::all_files`). An entry number with no room after it is an error, not a panic. Entries that are not
//! what their name and their neighbours say are errors that name the object. A probe whose first reply was lost
//! leaves no object. A file taken from the store is marked `adopted` and makes no receipt. The hard-link refusal is
//! told from a permission failure by the operating system's error where there is one. An `attempt` column of
//! another type is reported missing.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use tensorquill_server::ledger::{
    Additions, Appended, EntryKind, FileEntry, FileKind, Ledger, Writer, CHECKPOINT_EVERY,
};
use tensorquill_server::storage::Storage;

use crate::support::{bytes_of, names_under, part_batch, storage, Double};

const LEDGER: &str = "root/runs/r/rank=0/attempt=1/ledger";

fn writer(name: &str) -> Writer {
    Writer::new(name, "0123456789abcdef0123456789abcdef")
}

fn entry_path(n: u64) -> Path {
    Path::from(format!("{LEDGER}/{n:020}.json"))
}

fn one_part(i: i64) -> Additions {
    let mut receipts = BTreeMap::new();
    receipts.insert("source".to_string(), vec![[i * 100, i * 100 + 100]]);
    Additions {
        files: vec![FileEntry {
            key: format!("part-{:08}-{:08}.parquet", i * 10, i * 10 + 9),
            kind: FileKind::Part,
            first: i * 10,
            last: i * 10 + 9,
            rows: 10,
            bytes: 1000,
            hashed: true,
            adopted: false,
        }],
        receipts,
        ..Additions::default()
    }
}

async fn open(storage: &Storage, who: &str) -> Result<Ledger, tensorquill_server::storage::Error> {
    Ledger::open(storage, "r", 0, 1, writer(who), None).await
}

async fn entry_json(store: &dyn ObjectStore, n: u64) -> serde_json::Value {
    serde_json::from_slice(&bytes_of(store, &entry_path(n)).await).unwrap()
}

async fn put(store: &dyn ObjectStore, n: u64, body: impl Into<Vec<u8>>) {
    store.put(&entry_path(n), PutPayload::from(body.into())).await.unwrap();
}

/// `n` one-part appends: the bytes written, the size of one delta, what an open reads, and every file read back.
async fn write_cost(n: i64) {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    for i in 0..n {
        ledger.append(one_part(i)).await.unwrap();
    }
    let metas: Vec<object_store::ObjectMeta> = double
        .inner
        .list(Some(&Path::from(LEDGER)))
        .try_collect()
        .await
        .unwrap();
    assert_eq!(metas.len() as i64, n, "every entry kept");
    let total: u64 = metas.iter().map(|meta| meta.size).sum();
    // One delta's size: the largest delta written.
    let mut delta = 0;
    for meta in &metas {
        let entry: serde_json::Value =
            serde_json::from_slice(&bytes_of(double.inner.as_ref(), &meta.location).await).unwrap();
        if entry["kind"] == "delta" {
            delta = delta.max(meta.size);
        }
    }
    eprintln!(
        "{n} one-part appends: {total} bytes written, a delta of at most {delta} bytes, {:.2} times n deltas",
        total as f64 / (n as u64 * delta) as f64
    );
    assert!(
        total <= 3 * n as u64 * delta,
        "{n} appends wrote {total} bytes, a delta {delta}"
    );
    assert!(
        ledger.state().files.len() as u64 <= 2 * CHECKPOINT_EVERY,
        "the state holds {} files",
        ledger.state().files.len()
    );
    assert_eq!(ledger.state().totals.part.files, n as u64);
    assert_eq!(ledger.state().totals.part.rows, 10 * n as u64);
    assert_eq!(ledger.state().totals.part.first, Some(0));
    assert_eq!(ledger.state().totals.part.last, Some(n * 10 - 1));
    double.reset_reads();
    let reopened = open(&storage, "b").await.unwrap();
    let (gets, _) = double.reads();
    assert!(gets as u64 <= CHECKPOINT_EVERY, "{gets} objects read by open");
    assert_eq!(reopened.state(), ledger.state());
    let keys: Vec<String> = reopened
        .all_files()
        .await
        .unwrap()
        .map_ok(|file| file.key)
        .try_collect()
        .await
        .unwrap();
    let expected: Vec<String> = (0..n).map(|i| one_part(i).files[0].key.clone()).collect();
    assert_eq!(keys, expected, "every file once, in the order listed");
}

/// Measured on an Apple M1 Pro, Dec 5, 2026, in memory: printed by the test (`--nocapture`).
#[tokio::test]
async fn two_thousand_one_part_appends_write_bytes_linear_in_the_run() {
    write_cost(2_000).await;
}

#[tokio::test]
async fn twenty_thousand_one_part_appends_write_bytes_linear_in_the_run() {
    write_cost(20_000).await;
}

/// A checkpoint holds `prev` (null for the first) and the totals, and only the files listed since the previous one.
#[tokio::test]
async fn a_checkpoint_names_its_previous_one_and_holds_only_the_files_since() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    let mut checkpoints = Vec::new();
    for i in 0..600 {
        if let Appended::Written {
            n,
            kind: EntryKind::Checkpoint,
        } = ledger.append(one_part(i)).await.unwrap()
        {
            checkpoints.push(n);
        }
    }
    assert!(checkpoints.len() >= 3, "{checkpoints:?}");
    let first = entry_json(double.inner.as_ref(), checkpoints[0]).await;
    assert_eq!(first["prev"], serde_json::Value::Null);
    assert!(
        first.as_object().unwrap().contains_key("prev"),
        "prev is written, null, for the first"
    );
    for pair in checkpoints.windows(2) {
        let later = entry_json(double.inner.as_ref(), pair[1]).await;
        assert_eq!(later["prev"], pair[0]);
        assert_eq!(
            later["files"].as_array().unwrap().len() as u64,
            pair[1] - pair[0],
            "the files since the previous"
        );
        assert_eq!(later["totals"]["part"]["files"], pair[1]);
    }
    let delta = entry_json(double.inner.as_ref(), checkpoints[0] + 1).await;
    assert_eq!(delta["kind"], "delta");
    assert!(!delta.as_object().unwrap().contains_key("prev"));
    assert!(!delta.as_object().unwrap().contains_key("totals"));
}

/// Ledgers of 600 one-part entries whose newest checkpoint's `prev` is broken: missing, a delta, or forward.
async fn broken_prev(break_it: impl Fn(&serde_json::Value, &[u64]) -> (u64, Option<Vec<u8>>)) -> (String, Vec<u64>) {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    let mut checkpoints = Vec::new();
    for i in 0..600 {
        if let Appended::Written {
            n,
            kind: EntryKind::Checkpoint,
        } = ledger.append(one_part(i)).await.unwrap()
        {
            checkpoints.push(n);
        }
    }
    let newest = *checkpoints.last().unwrap();
    let json = entry_json(double.inner.as_ref(), newest).await;
    let (target, body) = break_it(&json, &checkpoints);
    match body {
        Some(body) => put(double.inner.as_ref(), target, body).await,
        None => double.inner.delete(&entry_path(target)).await.unwrap(),
    }
    // Bounded in time, so that a walk that would not end fails the test instead of hanging it.
    let error = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        match open(&storage, "b").await {
            Err(error) => error.to_string(),
            Ok(reopened) => match reopened.all_files().await {
                Err(error) => error.to_string(),
                Ok(stream) => stream
                    .try_collect::<Vec<_>>()
                    .await
                    .expect_err("a broken prev is an error")
                    .to_string(),
            },
        }
    })
    .await
    .expect("the walk of prev ends");
    (error, checkpoints)
}

#[tokio::test]
async fn a_prev_that_is_missing_is_an_error_naming_it() {
    let (error, checkpoints) = broken_prev(|_, checkpoints| (checkpoints[checkpoints.len() - 2], None)).await;
    let missing = entry_path(checkpoints[checkpoints.len() - 2]);
    assert!(error.contains(missing.as_ref()), "{error}");
}

#[tokio::test]
async fn a_prev_that_names_a_delta_is_an_error_naming_it() {
    let (error, checkpoints) = broken_prev(|json, checkpoints| {
        let newest = *checkpoints.last().unwrap();
        let mut json = json.clone();
        json["prev"] = serde_json::json!(newest - 1);
        (newest, Some(serde_json::to_vec(&json).unwrap()))
    })
    .await;
    let delta = entry_path(checkpoints.last().unwrap() - 1);
    assert!(error.contains(delta.as_ref()), "{error}");
}

#[tokio::test]
async fn a_prev_that_points_forward_is_an_error_naming_the_checkpoint() {
    for ahead in [0, 7] {
        let (error, checkpoints) = broken_prev(|json, checkpoints| {
            let newest = *checkpoints.last().unwrap();
            let mut json = json.clone();
            json["prev"] = serde_json::json!(newest + ahead);
            (newest, Some(serde_json::to_vec(&json).unwrap()))
        })
        .await;
        let newest = entry_path(*checkpoints.last().unwrap());
        assert!(error.contains(newest.as_ref()), "{error}");
    }
}

/// An entry named with the largest u64 (read from the store): the next append is an error naming the object, not
/// a panic on `last + 1` in a debug build or a wrap to entry 0 in a release build. (The review's first fault.)
#[tokio::test]
async fn an_entry_numbered_u64_max_makes_the_next_append_an_error_not_a_panic() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let n = u64::MAX;
    put(
        double.inner.as_ref(),
        n,
        format!(
            r#"{{"ledger":1,"n":{n},"kind":"checkpoint","folds":{},"prev":null,"writer":{{"server":"x","store_id":"y"}},"at_ms":0}}"#,
            n - 1
        ),
    )
    .await;
    let appended = match open(&storage, "a").await {
        Err(error) => Ok(Err(error)),
        Ok(mut ledger) => {
            futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(ledger.append(Additions::default()))).await
        }
    };
    match appended {
        Ok(Err(error)) => assert!(error.to_string().contains(entry_path(n).as_ref()), "{error}"),
        Ok(Ok(appended)) => panic!("appended after u64::MAX: {appended:?}"),
        Err(_) => panic!("panicked"),
    }
}

/// From a known checkpoint numbered u64::MAX - 1, the next append writes entry u64::MAX, and the one after is an
/// error naming that entry (`checked_add`), not a panic or a wrap to 0.
#[tokio::test]
async fn the_append_after_entry_u64_max_is_an_error_naming_it() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let n = u64::MAX - 1;
    put(
        double.inner.as_ref(),
        n,
        format!(
            r#"{{"ledger":1,"n":{n},"kind":"checkpoint","folds":{},"prev":null,"writer":{{"server":"x","store_id":"y"}},"at_ms":0,"totals":{{"part":{{"files":0,"rows":0,"bytes":0,"first":null,"last":null}},"scalars":{{"files":0,"rows":0,"bytes":0,"first":null,"last":null}}}}}}"#,
            n - 1
        ),
    )
    .await;
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer("a"), Some(n)).await.unwrap();
    assert!(matches!(
        ledger.append(Additions::default()).await.unwrap(),
        Appended::Written { n: u64::MAX, .. }
    ));
    let error = ledger.append(Additions::default()).await.unwrap_err().to_string();
    assert!(error.contains(entry_path(u64::MAX).as_ref()), "{error}");
}

/// The probe's first create is stored and its reply lost: the probe fails and leaves no object. (The review's third
/// fault.)
#[tokio::test]
async fn a_probe_whose_first_reply_is_lost_leaves_no_object() {
    let double = Double::memory();
    double.knobs.land_then_fail.store(1, Ordering::SeqCst);
    assert!(storage(double.clone()).probe_create_only().await.is_err());
    let left = names_under(double.inner.as_ref(), "").await;
    assert!(left.is_empty(), "{left:?}");
}

/// A ledger of three entries (a checkpoint and two deltas), and the error of opening it once entry `n` holds `body`.
async fn tampered(n: u64, body: impl Fn(&[u8]) -> Vec<u8>) -> String {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    // A first entry larger than the next two, so that they are deltas.
    let mut first = Additions::default();
    for i in 0..20 {
        first.files.extend(one_part(i).files);
    }
    ledger.append(first).await.unwrap();
    ledger.append(one_part(20)).await.unwrap();
    ledger.append(one_part(21)).await.unwrap();
    assert_eq!(entry_json(double.inner.as_ref(), 3).await["kind"], "delta");
    let held = bytes_of(double.inner.as_ref(), &entry_path(n)).await;
    put(double.inner.as_ref(), n, body(&held)).await;
    open(&storage, "b").await.err().expect("refused").to_string()
}

#[tokio::test]
async fn an_entry_whose_n_is_not_its_name_is_an_error_naming_it() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    let mut first = Additions::default();
    for i in 0..20 {
        first.files.extend(one_part(i).files);
    }
    ledger.append(first).await.unwrap();
    ledger.append(one_part(20)).await.unwrap();
    ledger.append(one_part(21)).await.unwrap();
    let two = bytes_of(double.inner.as_ref(), &entry_path(2)).await;
    put(double.inner.as_ref(), 3, two.to_vec()).await;
    let error = open(&storage, "b").await.err().expect("refused").to_string();
    assert!(error.contains(entry_path(3).as_ref()), "{error}");
}

#[tokio::test]
async fn a_newest_entry_empty_truncated_or_not_json_is_an_error_naming_it() {
    for (what, body) in [
        (
            "empty",
            Box::new(|_: &[u8]| Vec::new()) as Box<dyn Fn(&[u8]) -> Vec<u8>>,
        ),
        ("truncated", Box::new(|held: &[u8]| held[..held.len() / 2].to_vec())),
        ("not JSON", Box::new(|_: &[u8]| b"not json".to_vec())),
    ] {
        let error = tampered(3, body).await;
        assert!(error.contains(entry_path(3).as_ref()), "{what}: {error}");
    }
}

#[tokio::test]
async fn a_delta_whose_folds_is_a_delta_zero_or_later_is_an_error_naming_an_entry() {
    for (folds, named) in [(2u64, 2u64), (0, 3), (5, 3)] {
        let error = tampered(3, |held| {
            let mut json: serde_json::Value = serde_json::from_slice(held).unwrap();
            json["folds"] = serde_json::json!(folds);
            serde_json::to_vec(&json).unwrap()
        })
        .await;
        assert!(error.contains(entry_path(named).as_ref()), "folds {folds}: {error}");
    }
}

/// A hole in the numbering before the newest checkpoint, which an open does not read: the listing shows it.
#[tokio::test]
async fn a_hole_in_the_numbering_is_an_error_naming_the_missing_entry() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    for i in 0..600 {
        ledger.append(one_part(i)).await.unwrap();
    }
    double.inner.delete(&entry_path(5)).await.unwrap();
    let error = open(&storage, "b").await.err().expect("refused").to_string();
    assert!(error.contains(entry_path(5).as_ref()), "{error}");
}

/// 257 entries from one checkpoint: no writer makes that, and an open refuses it.
#[tokio::test]
async fn two_hundred_fifty_seven_entries_from_one_checkpoint_are_an_error_naming_the_newest() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let writer = r#""writer":{"server":"x","store_id":"y"},"at_ms":0"#;
    put(
        double.inner.as_ref(),
        1,
        format!(r#"{{"ledger":1,"n":1,"kind":"checkpoint","folds":0,"prev":null,{writer}}}"#),
    )
    .await;
    for n in 2..=257u64 {
        put(
            double.inner.as_ref(),
            n,
            format!(r#"{{"ledger":1,"n":{n},"kind":"delta","folds":1,{writer}}}"#),
        )
        .await;
    }
    let error = open(&storage, "b").await.err().expect("refused").to_string();
    assert!(error.contains(entry_path(257).as_ref()), "{error}");
}

/// 600 real parts, one entry each, then one more part with no entry: the orphan is found by walking `prev` past
/// the older checkpoints, marked adopted, and none once an entry lists it. The listing `orphans` makes names the
/// attempt's objects, not the ledger's 600 entries.
#[tokio::test]
async fn an_orphan_behind_several_checkpoints_is_found_by_walking_prev() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    for i in 0..600i64 {
        let created = storage
            .create_part("r", 0, 1, &[part_batch(1, &[i], &[1.0])], i, i)
            .await
            .unwrap();
        let file = FileEntry {
            key: created.location.filename().unwrap().to_string(),
            kind: FileKind::Part,
            first: i,
            last: i,
            rows: created.rows,
            bytes: created.bytes,
            hashed: created.hashed,
            adopted: false,
        };
        ledger
            .append(Additions {
                files: vec![file],
                ..Additions::default()
            })
            .await
            .unwrap();
    }
    assert!(ledger.state().prev.is_some(), "more than one checkpoint");
    assert!(ledger.orphans().await.unwrap().is_empty());
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[600], &[1.0])], 600, 600)
        .await
        .unwrap();
    double.knobs.listed.store(0, Ordering::SeqCst);
    let orphans = ledger.orphans().await.unwrap();
    let listed = double.knobs.listed.load(Ordering::SeqCst);
    assert!(listed <= 601 + 1, "{listed} objects listed for 601 parts");
    assert_eq!(orphans.len(), 1, "{orphans:?}");
    assert_eq!(orphans[0].key, "part-00000600-00000600.parquet");
    assert!(orphans[0].adopted);
    ledger
        .append(Additions {
            files: orphans,
            ..Additions::default()
        })
        .await
        .unwrap();
    assert!(ledger.orphans().await.unwrap().is_empty());
    assert!(open(&storage, "b").await.unwrap().orphans().await.unwrap().is_empty());
}

/// A missing `prev` reached by the walk itself: opened from the newest checkpoint, whose listing does not show the
/// hole, `all_files` names the missing checkpoint.
#[tokio::test]
async fn a_missing_prev_found_by_the_walk_is_an_error_naming_it() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await.unwrap();
    for i in 0..600 {
        ledger.append(one_part(i)).await.unwrap();
    }
    let (newest, prev) = (ledger.state().checkpoint, ledger.state().prev.unwrap());
    double.inner.delete(&entry_path(prev)).await.unwrap();
    let reopened = Ledger::open(&storage, "r", 0, 1, writer("b"), Some(newest))
        .await
        .unwrap();
    let error = match reopened.all_files().await {
        Err(error) => error.to_string(),
        Ok(stream) => stream
            .try_collect::<Vec<_>>()
            .await
            .expect_err("a missing prev is an error")
            .to_string(),
    };
    assert!(error.contains(entry_path(prev).as_ref()), "{error}");
}

/// A part of a store from before the ledger, and an orphan, are marked adopted and make no receipt or unplaced
/// range; a file written through an entry carries no mark.
#[tokio::test]
async fn files_taken_from_the_store_are_adopted_and_make_no_receipt() {
    let double = Double::memory();
    let storage = storage(double.clone());
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[0, 1], &[1.0, 2.0])], 0, 1)
        .await
        .unwrap();
    let mut ledger = open(&storage, "a").await.unwrap();
    assert!(ledger.state().adopt.iter().all(|file| file.adopted));
    ledger.append(one_part(100)).await.unwrap();
    let one = entry_json(double.inner.as_ref(), 1).await;
    let files = one["files"].as_array().unwrap();
    assert_eq!(files.len(), 2);
    let adopted: Vec<(&str, Option<bool>)> = files
        .iter()
        .map(|file| {
            (
                file["key"].as_str().unwrap(),
                file.get("adopted").and_then(|mark| mark.as_bool()),
            )
        })
        .collect();
    assert_eq!(
        adopted,
        [
            ("part-00000000-00000001.parquet", Some(true)),
            ("part-00001000-00001009.parquet", None)
        ]
    );
    assert_eq!(
        one["receipts"],
        serde_json::json!({"source": [[10000, 10100]]}),
        "the adopted part makes no receipt"
    );
    assert_eq!(one["unplaced"], serde_json::json!([]));
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[2, 3], &[1.0, 2.0])], 2, 3)
        .await
        .unwrap();
    let orphans = ledger.orphans().await.unwrap();
    assert_eq!(orphans.len(), 1);
    assert!(orphans[0].adopted);
}

/// The hard link's failure told apart by the operating system's error: a filesystem without hard links, a
/// permission refusal, and a failure that exposes no error number, which names both causes.
#[tokio::test]
async fn the_probes_hard_link_failure_is_told_apart_by_its_error_number() {
    for (errno, no_links, permission) in [
        (libc::ENOTSUP, true, false),
        (libc::EACCES, false, true),
        (0, true, true),
    ] {
        let double = Double::memory();
        double.knobs.link_fails.store(true, Ordering::SeqCst);
        double.knobs.link_errno.store(errno, Ordering::SeqCst);
        let said = storage(double.clone())
            .probe_create_only()
            .await
            .unwrap_err()
            .to_string();
        assert!(!said.contains('\n'), "{said}");
        assert_eq!(said.contains("has no hard links"), no_links, "errno {errno}: {said}");
        assert_eq!(said.contains("may not write"), permission, "errno {errno}: {said}");
        assert!(said.contains("Unable to rename file"), "{said}");
        assert!(names_under(double.inner.as_ref(), "").await.is_empty());
    }
}

/// An `attempt` column of another type, or none, is reported missing; the folder's attempt is taken.
#[tokio::test]
async fn an_attempt_column_of_another_type_is_reported_missing() {
    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;
    let double = Double::memory();
    let storage = storage(double.clone());
    let typed = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("attempt", DataType::Utf8, false),
            Field::new("step", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["one", "one"])),
            Arc::new(Int64Array::from(vec![0, 1])),
        ],
    )
    .unwrap();
    let bare = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("step", DataType::Int64, false)])),
        vec![Arc::new(Int64Array::from(vec![5, 6]))],
    )
    .unwrap();
    for (batch, first, last) in [(typed, 0, 1), (bare, 5, 6)] {
        let path = storage.write_part("r", 0, 3, &[batch], first, last).await.unwrap();
        let proofs = storage.part_proofs(&path).await.unwrap();
        assert_eq!(proofs.missing.first(), Some(&"attempt"), "{:?}", proofs.missing);
        assert!(proofs.rows.iter().all(|row| row.attempt == 3));
        assert_eq!(proofs.rows.len(), 2);
    }
}
