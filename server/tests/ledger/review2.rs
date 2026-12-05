//! The second review of lane S1 at 660cbd39 (Dec 5, 2026) and the changes it asked for. Two handles of one process
//! shared the writer token, so a stale handle took the other's entries as its own and listed a file again, which made
//! the totals count it twice and `orphans` hide a stored part: the token that tells an entry's writer is now drawn
//! per handle. A file met in the window with other facts is refused, and a window that holds a key twice keeps
//! `orphans` off its short cut. A checkpoint without totals is refused. The probe on a folder the server may not
//! write says so with the way out. The walk of `prev` stops at a link that does not go back.

use std::collections::BTreeMap;
use std::time::Duration;

use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use tensorquill_server::ledger::{Additions, Appended, FileEntry, FileKind, Ledger, Writer};
use tensorquill_server::storage::Storage;

use crate::support::{bytes_of, part_batch, storage, Double};

const LEDGER: &str = "root/runs/r/rank=0/attempt=1/ledger";

fn writer(name: &str) -> Writer {
    Writer::new(name, "0123456789abcdef0123456789abcdef")
}

fn entry_path(n: u64) -> Path {
    Path::from(format!("{LEDGER}/{n:020}.json"))
}

fn receipt(i: i64) -> Additions {
    let mut receipts = BTreeMap::new();
    receipts.insert("s".to_string(), vec![[i * 100, i * 100 + 100]]);
    Additions {
        receipts,
        ..Additions::default()
    }
}

/// A real part of steps first..=last, and its entry as a caller lists it on `Outcome::New`.
async fn real_part(storage: &Storage, first: i64, last: i64) -> FileEntry {
    let steps: Vec<i64> = (first..=last).collect();
    let values: Vec<f64> = steps.iter().map(|step| *step as f64).collect();
    let created = storage
        .create_part("r", 0, 1, &[part_batch(1, &steps, &values)], first, last)
        .await
        .unwrap();
    FileEntry {
        key: created.location.filename().unwrap().to_string(),
        kind: FileKind::Part,
        first,
        last,
        rows: created.rows,
        bytes: created.bytes,
        hashed: false,
        adopted: false,
    }
}

async fn all_keys(ledger: &Ledger) -> Vec<String> {
    ledger
        .all_files()
        .await
        .unwrap()
        .map_ok(|file| file.key)
        .try_collect()
        .await
        .unwrap()
}

/// Two handles of one process, with one `Writer`: a stale handle told of an orphan that the other has since listed
/// loses the race for the next entry instead of taking the other's entries as its own, and the file is listed once.
/// (The second review's second test, as it was written.)
#[tokio::test]
async fn a_stale_handle_of_one_process_loses_the_race_and_lists_nothing_twice() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let me = writer("same-process");
    let mut first = Ledger::open(&storage, "r", 0, 1, me.clone(), None).await.unwrap();
    first.append(receipt(0)).await.unwrap();
    let mut fresh = Ledger::open(&storage, "r", 0, 1, me.clone(), None).await.unwrap();
    let mut stale = Ledger::open(&storage, "r", 0, 1, me.clone(), None).await.unwrap();
    let x = real_part(&storage, 0, 9).await;
    let told = stale.orphans().await.unwrap();
    assert_eq!(told.len(), 1);
    fresh
        .append(Additions {
            files: vec![x.clone()],
            ..Additions::default()
        })
        .await
        .unwrap();
    for i in 1..600 {
        fresh.append(receipt(i)).await.unwrap();
    }
    let appended = stale
        .append(Additions {
            files: told,
            ..Additions::default()
        })
        .await
        .unwrap();
    assert_eq!(appended, Appended::LostRace { n: 2, winner: me });
    let reopened = Ledger::open(&storage, "r", 0, 1, writer("c"), None).await.unwrap();
    let keys = all_keys(&reopened).await;
    assert_eq!(keys.iter().filter(|key| **key == x.key).count(), 1, "listed once");
    assert_eq!(reopened.state().totals.files(), 1);
}

/// Each entry carries the handle's own token beside the process's writer, drawn at open.
#[tokio::test]
async fn each_handle_writes_a_token_of_its_own() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut one = Ledger::open(&storage, "r", 0, 1, writer("p"), None).await.unwrap();
    one.append(receipt(0)).await.unwrap();
    let mut two = Ledger::open(&storage, "r", 0, 1, writer("p"), None).await.unwrap();
    two.append(receipt(1)).await.unwrap();
    let handle = |n: u64| {
        let double = double.clone();
        async move {
            let json: serde_json::Value =
                serde_json::from_slice(&bytes_of(double.inner.as_ref(), &entry_path(n)).await).unwrap();
            json["writer"]["handle"].as_str().unwrap().to_string()
        }
    };
    let (first, second) = (handle(1).await, handle(2).await);
    assert_eq!(first.len(), 32);
    assert_ne!(first, second);
}

/// A key met in the window with other facts is refused, naming the key; with the same facts it is listed once.
#[tokio::test]
async fn a_key_in_the_window_with_other_facts_is_refused_naming_it() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer("a"), None).await.unwrap();
    let a = real_part(&storage, 0, 9).await;
    ledger
        .append(Additions {
            files: vec![a.clone()],
            ..Additions::default()
        })
        .await
        .unwrap();
    let last = ledger.state().last;
    let mut other = a.clone();
    other.rows += 1;
    let error = ledger
        .append(Additions {
            files: vec![other],
            ..Additions::default()
        })
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains(&a.key), "{error}");
    assert_eq!(ledger.state().last, last, "nothing written");
    ledger
        .append(Additions {
            files: vec![a.clone()],
            ..Additions::default()
        })
        .await
        .unwrap();
    assert_eq!(ledger.state().totals.files(), 1);
    assert_eq!(all_keys(&ledger).await, std::slice::from_ref(&a.key));
}

/// A window holding a key twice (a checkpoint written so) keeps `orphans` off its short cut, so a stored part in no
/// entry is still found though the counts agree.
#[tokio::test]
async fn a_window_holding_a_key_twice_does_not_hide_an_orphan() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer("a"), None).await.unwrap();
    let a = real_part(&storage, 0, 9).await;
    ledger
        .append(Additions {
            files: vec![a.clone()],
            ..Additions::default()
        })
        .await
        .unwrap();
    let mut json: serde_json::Value =
        serde_json::from_slice(&bytes_of(double.inner.as_ref(), &entry_path(1)).await).unwrap();
    let listed = json["files"][0].clone();
    json["files"] = serde_json::json!([listed.clone(), listed]);
    json["totals"]["part"]["files"] = serde_json::json!(2);
    double
        .inner
        .put(&entry_path(1), PutPayload::from(serde_json::to_vec(&json).unwrap()))
        .await
        .unwrap();
    let b = real_part(&storage, 10, 19).await;
    let reopened = Ledger::open(&storage, "r", 0, 1, writer("b"), None).await.unwrap();
    assert_eq!(reopened.state().totals.files(), 2);
    let orphans: Vec<String> = reopened
        .orphans()
        .await
        .unwrap()
        .into_iter()
        .map(|file| file.key)
        .collect();
    assert_eq!(orphans, [b.key]);
}

/// A checkpoint with `prev` and without `totals` is refused, naming it; one without `prev` says that only builds
/// before Dec 5, 2026 wrote such entries.
#[tokio::test]
async fn a_checkpoint_without_totals_or_prev_is_refused_naming_it() {
    let writer_json = r#""writer":{"server":"x","store_id":"y"},"at_ms":0"#;
    for (body, said) in [
        (
            format!(r#"{{"ledger":1,"n":1,"kind":"checkpoint","folds":0,"prev":null,{writer_json}}}"#),
            "totals",
        ),
        (
            format!(
                r#"{{"ledger":1,"n":1,"kind":"checkpoint","folds":0,{writer_json},"totals":{{"part":{{"files":0,"rows":0,"bytes":0,"first":null,"last":null}},"scalars":{{"files":0,"rows":0,"bytes":0,"first":null,"last":null}}}}}}"#
            ),
            "before Dec 5, 2026",
        ),
    ] {
        let double = Double::memory();
        let storage = storage(double.clone());
        double
            .inner
            .put(&entry_path(1), PutPayload::from(body.into_bytes()))
            .await
            .unwrap();
        let error = Ledger::open(&storage, "r", 0, 1, writer("a"), None)
            .await
            .err()
            .expect("refused")
            .to_string();
        assert!(error.contains(entry_path(1).as_ref()), "{error}");
        assert!(error.contains(said), "{said:?} not in {error}");
    }
}

/// The probe on a folder the server may not write fails at its staging file, before any hard link: it says the
/// server may not write there, with the way out, and claims nothing of hard links.
#[tokio::test]
async fn the_probe_on_a_folder_it_may_not_write_says_so_with_the_way_out() {
    use std::sync::atomic::Ordering;
    for errno in [libc::EACCES, libc::EROFS] {
        let double = Double::memory();
        double.knobs.open_fails_errno.store(errno, Ordering::SeqCst);
        let said = storage(double.clone())
            .probe_create_only()
            .await
            .unwrap_err()
            .to_string();
        assert!(said.contains("may not write"), "errno {errno}: {said}");
        assert!(!said.contains("hard link"), "errno {errno}: {said}");
    }
}

/// The same on a real read-only folder (Unix: mode 0555, as the user running the tests, who is not root).
#[cfg(unix)]
#[tokio::test]
async fn the_probe_on_a_read_only_local_folder_says_so_with_the_way_out() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;
    let folder = tempfile::tempdir().unwrap();
    let store_dir = folder.path().join("store");
    std::fs::create_dir(&store_dir).unwrap();
    let store: Arc<dyn ObjectStore> =
        Arc::new(object_store::local::LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    std::fs::set_permissions(&store_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let said = Storage::new(store, Path::from("")).probe_create_only().await;
    std::fs::set_permissions(&store_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    let said = said.unwrap_err().to_string();
    assert!(said.contains("may not write"), "{said}");
}

/// A prev that does not go back (itself, or a cycle) ends the walk with an error naming the checkpoint, within a
/// bound of time even were the check made when an entry is read taken away.
#[tokio::test]
async fn a_prev_that_does_not_go_back_ends_the_walk_with_an_error() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer("a"), None).await.unwrap();
    for i in 0..600 {
        ledger.append(receipt(i)).await.unwrap();
    }
    let newest = ledger.state().checkpoint;
    let prev = ledger.state().prev.unwrap();
    // The older checkpoint names the newest as its previous one: a cycle.
    let mut json: serde_json::Value =
        serde_json::from_slice(&bytes_of(double.inner.as_ref(), &entry_path(prev)).await).unwrap();
    json["prev"] = serde_json::json!(newest);
    double
        .inner
        .put(&entry_path(prev), PutPayload::from(serde_json::to_vec(&json).unwrap()))
        .await
        .unwrap();
    let walked = tokio::time::timeout(Duration::from_secs(10), async {
        let reopened = Ledger::open(&storage, "r", 0, 1, writer("b"), Some(newest)).await?;
        let stream = reopened.all_files().await?;
        stream.try_collect::<Vec<_>>().await.map(|_| ())
    })
    .await
    .expect("the walk ends");
    let error = walked.expect_err("a cycle is an error").to_string();
    assert!(error.contains(entry_path(prev).as_ref()), "{error}");
}
