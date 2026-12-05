//! Second review of lane S1 at 660cbd39: tests that show a fault, each failing there. A key listed twice makes the
//! totals count one file twice, and orphans()'s short cut, which compares counts, then hides a stored part in no entry.

#[path = "../ledger/support.rs"]
#[allow(dead_code)]
mod support;

use std::collections::BTreeMap;

use futures::TryStreamExt;
use tensorquill_server::ledger::{Additions, FileEntry, FileKind, Ledger, Writer};
use tensorquill_server::storage::Storage;

use support::{part_batch, Double};

fn writer(name: &str) -> Writer {
    Writer::new(name, "0123456789abcdef0123456789abcdef")
}

fn receipt(i: i64) -> Additions {
    let mut receipts = BTreeMap::new();
    receipts.insert("s".to_string(), vec![[i * 100, i * 100 + 100]]);
    Additions {
        receipts,
        ..Additions::default()
    }
}

async fn open(storage: &Storage, who: &str) -> Ledger {
    Ledger::open(storage, "r", 0, 1, writer(who), None).await.unwrap()
}

/// A real part of steps first..=last, and its entry as the caller would list it on Outcome::New.
async fn real_part(storage: &Storage, first: i64, last: i64) -> FileEntry {
    let steps: Vec<i64> = (first..=last).collect();
    let values: Vec<f64> = steps.iter().map(|s| *s as f64).collect();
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
        .map_ok(|f| f.key)
        .try_collect()
        .await
        .unwrap()
}

/// A caller that lists a key again after it has left the window (against the rule "add a file only on
/// Outcome::New") makes the totals count one file twice; the next part stored with no entry is then not found by
/// orphans(), whose short cut compares counts.
#[tokio::test]
async fn fault_a_key_listed_twice_hides_an_orphan() {
    let double = Double::memory();
    let storage = support::storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    let a = real_part(&storage, 0, 9).await;
    ledger
        .append(Additions {
            files: vec![a.clone()],
            ..Additions::default()
        })
        .await
        .unwrap();
    for i in 0..300 {
        ledger.append(receipt(i)).await.unwrap();
    }
    assert!(
        ledger.state().checkpoint > 1,
        "a second checkpoint, so a's key has left the window"
    );
    ledger
        .append(Additions {
            files: vec![a.clone()],
            ..Additions::default()
        })
        .await
        .unwrap();
    let b = real_part(&storage, 10, 19).await; // stored, no entry: an orphan
    let orphans = ledger.orphans().await.unwrap();
    let keys = all_keys(&ledger).await;
    eprintln!(
        "listed {keys:?}, totals {}, orphans {:?}",
        ledger.state().totals.files(),
        orphans.iter().map(|f| &f.key).collect::<Vec<_>>()
    );
    assert_eq!(
        orphans.iter().map(|f| f.key.clone()).collect::<Vec<_>>(),
        vec![b.key.clone()],
        "the part with no entry is an orphan"
    );
}

/// The same with no rule broken by the caller: two handles of one process (one writer token). The stale one is told
/// that a part is an orphan, the other lists it, two checkpoints pass, and the stale one then appends the orphan it was
/// told of: it takes the other's entries as its own and lists the key again.
#[tokio::test]
async fn fault_a_stale_handle_of_one_process_lists_an_orphan_twice() {
    let double = Double::memory();
    let storage = support::storage(double.clone());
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
    let reopened = open(&storage, "c").await;
    let keys = all_keys(&reopened).await;
    eprintln!(
        "stale append {appended:?}; listed {keys:?}; totals {}",
        reopened.state().totals.files()
    );
    assert_eq!(keys.iter().filter(|k| **k == x.key).count(), 1, "listed once");
}
