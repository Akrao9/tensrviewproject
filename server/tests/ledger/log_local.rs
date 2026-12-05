//! The ledger on a local folder (lane S1, Dec 4, 2026), where a create is a hard link, `list_with_offset` is
//! `LocalFileSystem`'s own and the ledger's folder does not exist until its first entry: open, append and reopen;
//! two writers on one entry; an attempt stored before the ledger; orphans; and an open from a known checkpoint
//! after enough entries to pass a checkpoint every 256.

use std::collections::BTreeMap;
use std::sync::Arc;

use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use tensorquill_server::ledger::{Additions, Appended, Ledger, Writer, CHECKPOINT_EVERY};
use tensorquill_server::storage::Storage;

use crate::support::{part_batch, storage};

fn local() -> (tempfile::TempDir, Storage) {
    let folder = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(folder.path()).unwrap());
    (folder, storage(store))
}

fn writer(name: &str) -> Writer {
    Writer::new(name, "0123456789abcdef0123456789abcdef")
}

fn receipt(source: &str, start: i64, end: i64) -> Additions {
    let mut receipts = BTreeMap::new();
    receipts.insert(source.to_string(), vec![[start, end]]);
    Additions {
        receipts,
        ..Additions::default()
    }
}

async fn open(storage: &Storage, who: &str, known: Option<u64>) -> Ledger {
    Ledger::open(storage, "r", 0, 1, writer(who), known).await.unwrap()
}

#[tokio::test]
async fn on_a_local_folder_entries_are_appended_raced_and_reopened() {
    let (folder, storage) = local();
    let mut a = open(&storage, "a", None).await;
    assert_eq!(a.state().last, 0, "no ledger folder yet");
    assert!(matches!(
        a.append(receipt("s", 0, 10)).await.unwrap(),
        Appended::Written { n: 1, .. }
    ));
    let mut b = open(&storage, "b", None).await;
    assert!(matches!(
        a.append(receipt("a", 0, 1)).await.unwrap(),
        Appended::Written { n: 2, .. }
    ));
    assert_eq!(
        b.append(receipt("b", 0, 1)).await.unwrap(),
        Appended::LostRace {
            n: 2,
            winner: writer("a")
        }
    );
    let state = open(&storage, "c", None).await.state().clone();
    assert_eq!(&state, a.state());
    assert!(!state.receipts.contains_key("b"));
    let ledger = folder.path().join("root/runs/r/rank=0/attempt=1/ledger");
    let mut names: Vec<String> = std::fs::read_dir(&ledger)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["00000000000000000001.json", "00000000000000000002.json"],
        "no staging file left"
    );
}

#[tokio::test]
async fn on_a_local_folder_both_writers_at_once_give_one_winner() {
    for round in 0..10 {
        let (_folder, storage) = local();
        let mut a = open(&storage, "a", None).await;
        let mut b = open(&storage, "b", None).await;
        let (left, right) = futures::join!(a.append(receipt("a", 0, 1)), b.append(receipt("b", 0, 1)));
        let won = [left.unwrap(), right.unwrap()]
            .iter()
            .filter(|appended| matches!(appended, Appended::Written { .. }))
            .count();
        assert_eq!(won, 1, "round {round}");
    }
}

#[tokio::test]
async fn on_a_local_folder_an_attempt_from_before_the_ledger_and_an_orphan() {
    let (_folder, storage) = local();
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[0, 1], &[1.0, 2.0])], 0, 1)
        .await
        .unwrap();
    let mut ledger = open(&storage, "a", None).await;
    assert_eq!(ledger.state().adopt.len(), 1);
    ledger.append(Additions::default()).await.unwrap();
    assert_eq!(open(&storage, "b", None).await.state().files.len(), 1);
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[2, 3], &[1.0, 2.0])], 2, 3)
        .await
        .unwrap();
    let orphans = ledger.orphans().await.unwrap();
    assert_eq!(orphans.len(), 1);
    assert_eq!(orphans[0].key, "part-00000002-00000003.parquet");
}

#[tokio::test]
async fn on_a_local_folder_a_known_checkpoint_opens_the_same_state() {
    let (_folder, storage) = local();
    let mut ledger = open(&storage, "a", None).await;
    for i in 0..600i64 {
        let mut additions = receipt("s", i * 10, i * 10 + 10);
        additions.files.push(tensorquill_server::ledger::FileEntry {
            key: format!("part-{:08}-{:08}.parquet", i, i),
            kind: tensorquill_server::ledger::FileKind::Part,
            first: i,
            last: i,
            rows: 1,
            bytes: 100,
            hashed: false,
            adopted: false,
        });
        ledger.append(additions).await.unwrap();
    }
    let checkpoint = ledger.state().checkpoint;
    assert!(
        checkpoint > CHECKPOINT_EVERY,
        "a checkpoint past the first 256: {checkpoint}"
    );
    assert!(ledger.state().last > checkpoint, "deltas after it");
    assert_eq!(open(&storage, "b", Some(checkpoint)).await.state(), ledger.state());
    assert_eq!(open(&storage, "b", None).await.state(), ledger.state());
}
