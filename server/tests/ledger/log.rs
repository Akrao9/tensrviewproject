//! The ledger (lane S1, Dec 4, 2026; contract point 5): per run, rank and attempt, numbered entries
//! `ledger/<n:020>.json`, each created once and never rewritten. Two writers on one entry: one wins, the other is
//! told and publishes nothing more. A put whose reply was lost is one entry. An attempt stored before the ledger
//! existed opens with its objects to be listed by the first entry, a checkpoint. A part stored and in no entry is
//! listed as an orphan. A long ledger opens by reading a bounded part of it.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use tensorquill_server::ledger::{
    Additions, Appended, EntryKind, FileEntry, FileKind, Finding, FindingKind, Ledger, Writer, CHECKPOINT_EVERY,
};
use tensorquill_server::storage::Storage;

use crate::support::{bytes_of, names_under, part_batch, proof_batch, scalars_batch, storage, Double};

const LEDGER: &str = "root/runs/r/rank=0/attempt=1/ledger";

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

fn file(key: &str, first: i64, last: i64) -> FileEntry {
    FileEntry {
        key: key.to_string(),
        kind: FileKind::Part,
        first,
        last,
        rows: (last - first + 1) as u64,
        bytes: 1000,
        hashed: true,
        adopted: false,
    }
}

async fn open(storage: &Storage, who: &str) -> Ledger {
    Ledger::open(storage, "r", 0, 1, writer(who), None).await.unwrap()
}

async fn entry(store: &dyn ObjectStore, n: u64) -> serde_json::Value {
    let path = Path::from(format!("{LEDGER}/{n:020}.json"));
    serde_json::from_slice(&bytes_of(store, &path).await).unwrap()
}

#[tokio::test]
async fn entries_are_numbered_objects_and_a_reopened_ledger_holds_what_was_appended() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    assert_eq!(ledger.state().last, 0);
    // Twenty files in the first entry, so that the next, smaller, is a delta: one larger than the checkpoint
    // before it would be written as a checkpoint.
    let mut first = receipt("s1", 0, 100);
    for at in 0..20 {
        first.files.push(file(
            &format!("part-{:08}-{:08}.parquet", at * 10, at * 10 + 9),
            at * 10,
            at * 10 + 9,
        ));
    }
    assert_eq!(
        ledger.append(first).await.unwrap(),
        Appended::Written {
            n: 1,
            kind: EntryKind::Checkpoint
        }
    );
    let mut second = receipt("s1", 100, 250);
    second.unplaced.push([0, 50]);
    second.findings.push(Finding {
        kind: FindingKind::Late,
        source_id: Some("s1".into()),
        place: Some([100, 120, 0]),
        attempt: 1,
        step: Some(3),
        seq: None,
        sent_sha256: Some("ab".repeat(32)),
        stored_sha256: None,
        file: None,
        reason: None,
    });
    assert_eq!(
        ledger.append(second).await.unwrap(),
        Appended::Written {
            n: 2,
            kind: EntryKind::Delta
        }
    );
    assert_eq!(
        names_under(double.inner.as_ref(), LEDGER).await,
        [
            format!("{LEDGER}/00000000000000000001.json"),
            format!("{LEDGER}/00000000000000000002.json")
        ]
    );
    let one = entry(double.inner.as_ref(), 1).await;
    assert_eq!(one["ledger"], 1);
    assert_eq!(one["n"], 1);
    assert_eq!(one["kind"], "checkpoint");
    assert_eq!(one["folds"], 0);
    assert_eq!(one["writer"]["server"], "a");
    assert_eq!(one["writer"]["store_id"], "0123456789abcdef0123456789abcdef");
    assert!(one["at_ms"].as_i64().unwrap() > 0);
    assert_eq!(one["files"].as_array().unwrap().len(), 20);
    assert_eq!(one["files"][0]["key"], "part-00000000-00000009.parquet");
    assert_eq!(one["files"][0]["kind"], "part");
    assert_eq!(one["receipts"]["s1"], serde_json::json!([[0, 100]]));
    let two = entry(double.inner.as_ref(), 2).await;
    assert_eq!(two["kind"], "delta");
    assert_eq!(two["folds"], 1, "a delta names the checkpoint it extends");
    assert_eq!(two["files"], serde_json::json!([]), "a delta holds only what it adds");
    assert_eq!(two["receipts"]["s1"], serde_json::json!([[100, 250]]));
    assert_eq!(two["findings"][0]["kind"], "late");
    assert_eq!(two["findings"][0]["place"], serde_json::json!([100, 120, 0]));
    // Opened again: the receipts joined, everything else as appended.
    let again = open(&storage, "b").await;
    let state = again.state();
    assert_eq!(state.last, 2);
    assert_eq!(state.last_writer, Some(writer("a")));
    assert_eq!(state.receipts["s1"], vec![[0, 250]]);
    assert_eq!(state.unplaced, vec![[0, 50]]);
    assert_eq!(state.findings.len(), 1);
    assert_eq!(state.files.len(), 20);
    assert_eq!(state, ledger.state());
}

#[tokio::test]
async fn two_writers_on_one_entry_one_wins_and_the_loser_publishes_nothing_more() {
    let double = Double::memory();
    let storage = storage(double.clone());
    open(&storage, "a").await.append(receipt("s", 0, 10)).await.unwrap();
    let mut a = open(&storage, "a").await;
    let mut b = open(&storage, "b").await;
    assert_eq!(
        a.append(receipt("from-a", 0, 10)).await.unwrap(),
        Appended::Written {
            n: 2,
            kind: EntryKind::Delta
        }
    );
    assert_eq!(
        b.append(receipt("from-b", 0, 10)).await.unwrap(),
        Appended::LostRace {
            n: 2,
            winner: writer("a")
        }
    );
    let puts = double.knobs.puts.load(Ordering::SeqCst);
    assert!(matches!(
        b.append(receipt("from-b", 10, 20)).await.unwrap(),
        Appended::LostRace { .. }
    ));
    assert_eq!(
        double.knobs.puts.load(Ordering::SeqCst),
        puts,
        "the loser writes nothing more"
    );
    assert!(
        !b.state().receipts.contains_key("from-b"),
        "the loser's state does not hold its entry"
    );
    let state = open(&storage, "c").await.state().clone();
    assert!(state.receipts.contains_key("from-a"));
    assert!(!state.receipts.contains_key("from-b"));
    assert_eq!(state.last, 2);
}

/// Both at once, many times: exactly one of the two is written each time.
#[tokio::test]
async fn two_writers_appending_at_once_give_one_winner() {
    for round in 0..20 {
        let double = Double::memory();
        let storage = storage(double.clone());
        let mut a = open(&storage, "a").await;
        let mut b = open(&storage, "b").await;
        let (left, right) = futures::join!(a.append(receipt("a", 0, 1)), b.append(receipt("b", 0, 1)));
        let (left, right) = (left.unwrap(), right.unwrap());
        let won = [&left, &right]
            .iter()
            .filter(|appended| matches!(appended, Appended::Written { .. }))
            .count();
        assert_eq!(won, 1, "round {round}: {left:?} {right:?}");
        let state = open(&storage, "c").await.state().clone();
        assert_eq!(state.receipts.len(), 1, "round {round}");
        assert_eq!(names_under(double.inner.as_ref(), LEDGER).await.len(), 1);
    }
}

/// The put of an entry lands and its reply is lost: the same append again is that entry, and the ledger holds it
/// once.
#[tokio::test]
async fn an_entry_whose_reply_was_lost_is_one_entry_when_appended_again() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    ledger.append(receipt("s", 0, 10)).await.unwrap();
    double.knobs.land_then_fail.store(1, Ordering::SeqCst);
    let mut lost = receipt("s", 10, 20);
    lost.files.push(file("part-00000010-00000019.parquet", 10, 19));
    assert!(ledger.append(lost.clone()).await.is_err());
    assert!(
        matches!(ledger.append(lost).await.unwrap(), Appended::Written { n: 2, .. }),
        "the entry that landed is entry 2"
    );
    assert_eq!(names_under(double.inner.as_ref(), LEDGER).await.len(), 2);
    let state = open(&storage, "b").await.state().clone();
    assert_eq!(state.last, 2);
    assert_eq!(state.receipts["s"], vec![[0, 20]]);
    assert_eq!(state.files.len(), 1);
    assert_eq!(&state, ledger.state());
}

/// The put of an entry lands and its reply is lost, and this writer then appends something else: its own entry is
/// taken as written (it is), and the new one goes after it.
#[tokio::test]
async fn an_own_entry_found_under_the_next_number_is_taken_and_the_new_one_follows() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    ledger.append(receipt("s", 0, 10)).await.unwrap();
    double.knobs.land_then_fail.store(1, Ordering::SeqCst);
    assert!(ledger.append(receipt("s", 10, 20)).await.is_err());
    assert!(matches!(
        ledger.append(receipt("t", 0, 5)).await.unwrap(),
        Appended::Written { n: 3, .. }
    ));
    let state = open(&storage, "b").await.state().clone();
    assert_eq!(state.receipts["s"], vec![[0, 20]]);
    assert_eq!(state.receipts["t"], vec![[0, 5]]);
    assert_eq!(&state, ledger.state());
}

/// A store of today: parts and a scalars object, no ledger. Opened, nothing is written; the first entry is a
/// checkpoint that lists them, hashed only where the part has `record_sha256`, with no source range, so nothing
/// stored before the ledger is lost or called a gap.
#[tokio::test]
async fn an_attempt_stored_before_the_ledger_is_listed_by_its_first_entry_a_checkpoint() {
    let double = Double::memory();
    let storage = storage(double.clone());
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[0, 1, 2], &[1.0, 2.0, 3.0])], 0, 2)
        .await
        .unwrap();
    storage
        .write_part("r", 0, 1, &[proof_batch(1, &[3, 4], None, 8)], 3, 4)
        .await
        .unwrap();
    storage
        .write_scalars("r", 0, 1, &[scalars_batch(1, &[0, 1], &[5.0, 6.0])], 0, 1)
        .await
        .unwrap();
    // Another attempt's part is not this attempt's.
    storage
        .write_part("r", 0, 2, &[part_batch(2, &[0], &[1.0])], 0, 0)
        .await
        .unwrap();
    let puts = double.knobs.puts.load(Ordering::SeqCst);
    let mut ledger = open(&storage, "a").await;
    assert_eq!(double.knobs.puts.load(Ordering::SeqCst), puts, "opening writes nothing");
    assert_eq!(ledger.state().last, 0);
    let adopt: Vec<(&str, FileKind, i64, i64, u64, bool)> = ledger
        .state()
        .adopt
        .iter()
        .map(|file| {
            (
                file.key.as_str(),
                file.kind,
                file.first,
                file.last,
                file.rows,
                file.hashed,
            )
        })
        .collect();
    assert_eq!(
        adopt,
        [
            ("part-00000000-00000002.parquet", FileKind::Part, 0, 2, 3, false),
            ("part-00000003-00000004.parquet", FileKind::Part, 3, 4, 2, true),
            ("scalars-00000000-00000001.parquet", FileKind::Scalars, 0, 1, 2, false),
        ]
    );
    assert_eq!(
        ledger.append(Additions::default()).await.unwrap(),
        Appended::Written {
            n: 1,
            kind: EntryKind::Checkpoint
        }
    );
    let one = entry(double.inner.as_ref(), 1).await;
    assert_eq!(one["files"].as_array().unwrap().len(), 3);
    // Taken from the store, so marked adopted, with no receipt and no unplaced range (the coordinator's word of
    // Dec 5, 2026, in place of the contract's "source ranges unplaced").
    assert!(one["files"]
        .as_array()
        .unwrap()
        .iter()
        .all(|file| file["adopted"] == true));
    assert_eq!(one["receipts"], serde_json::json!({}));
    assert_eq!(one["unplaced"], serde_json::json!([]));
    let state = open(&storage, "b").await.state().clone();
    assert_eq!(state.files.len(), 3);
    assert!(state.adopt.is_empty());
    assert!(open(&storage, "b").await.orphans().await.unwrap().is_empty());
}

/// A part stored after the last entry, with no entry of its own (a crash between the two), is listed as an orphan
/// until an entry lists it.
#[tokio::test]
async fn a_part_in_no_entry_is_an_orphan_until_an_entry_lists_it() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    ledger.append(receipt("s", 0, 10)).await.unwrap();
    assert!(ledger.orphans().await.unwrap().is_empty());
    storage
        .write_part("r", 0, 1, &[proof_batch(1, &[0, 1, 2, 3], None, 8)], 0, 3)
        .await
        .unwrap();
    storage
        .write_part("r", 0, 2, &[part_batch(2, &[0], &[1.0])], 0, 0)
        .await
        .unwrap();
    let orphans = ledger.orphans().await.unwrap();
    assert_eq!(orphans.len(), 1, "{orphans:?}");
    let orphan = &orphans[0];
    assert_eq!(orphan.key, "part-00000000-00000003.parquet");
    assert_eq!(
        (orphan.kind, orphan.first, orphan.last, orphan.rows),
        (FileKind::Part, 0, 3, 4)
    );
    assert!(orphan.hashed);
    assert!(orphan.bytes > 0);
    // Reopened, the orphan is still found; once an entry lists it, it is none.
    let mut reopened = open(&storage, "a").await;
    assert_eq!(reopened.orphans().await.unwrap(), orphans);
    reopened
        .append(Additions {
            files: orphans.clone(),
            ..Additions::default()
        })
        .await
        .unwrap();
    assert!(reopened.orphans().await.unwrap().is_empty());
    assert!(open(&storage, "b").await.orphans().await.unwrap().is_empty());
}

/// 10,000 appends of small deltas whose state stays small (receipts that join): every entry is kept, and
/// opening reads at most `CHECKPOINT_EVERY` objects and at most the newest checkpoint, plus deltas of at most the
/// larger of that checkpoint and 64 KiB, plus one delta: here under 80 KiB. (Until the review of Dec 5, 2026 the
/// deltas were held to the checkpoint's own size, under 4 KiB here, which wrote a checkpoint nearly every other
/// entry.)
#[tokio::test]
async fn ten_thousand_small_deltas_open_by_a_bounded_read() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    for i in 0..10_000i64 {
        ledger.append(receipt("s", i * 10, i * 10 + 10)).await.unwrap();
    }
    assert_eq!(names_under(double.inner.as_ref(), LEDGER).await.len(), 10_000);
    double.reset_reads();
    let reopened = open(&storage, "b").await;
    let (gets, bytes) = double.reads();
    assert_eq!(reopened.state().last, 10_000);
    assert_eq!(reopened.state().receipts["s"], vec![[0, 100_000]]);
    assert!(gets as u64 <= CHECKPOINT_EVERY, "{gets} objects read");
    assert!(bytes <= 80 * 1024, "{bytes} bytes read");
    assert_eq!(reopened.state(), ledger.state());
}

/// 10,000 appends that each add a file: opening still reads at most `CHECKPOINT_EVERY` objects, and at most the
/// newest checkpoint plus deltas of at most the larger of it and 64 KiB plus one delta; every file is read back on
/// demand.
#[tokio::test]
async fn ten_thousand_growing_deltas_open_by_a_bounded_read() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = open(&storage, "a").await;
    let mut last_checkpoint = 0;
    for i in 0..10_000i64 {
        let mut additions = receipt("s", i * 10, i * 10 + 10);
        additions.files.push(file(
            &format!("part-{:08}-{:08}.parquet", i * 10, i * 10 + 9),
            i * 10,
            i * 10 + 9,
        ));
        if let Appended::Written {
            n,
            kind: EntryKind::Checkpoint,
        } = ledger.append(additions).await.unwrap()
        {
            last_checkpoint = n;
        }
    }
    let checkpoint = Path::from(format!("{LEDGER}/{last_checkpoint:020}.json"));
    let checkpoint_bytes = double.inner.head(&checkpoint).await.unwrap().size;
    double.reset_reads();
    let reopened = open(&storage, "b").await;
    let (gets, bytes) = double.reads();
    assert!(gets as u64 <= CHECKPOINT_EVERY, "{gets} objects read");
    assert!(
        bytes <= checkpoint_bytes + checkpoint_bytes.max(64 * 1024) + 4096,
        "{bytes} bytes read, checkpoint {checkpoint_bytes}"
    );
    let every: Vec<_> = futures::TryStreamExt::try_collect(reopened.all_files().await.unwrap())
        .await
        .unwrap();
    assert_eq!(every.len(), 10_000);
    assert_eq!(reopened.state(), ledger.state());
    // Opened from the checkpoint the caller knows, by listing after it only.
    let from = Ledger::open(&storage, "r", 0, 1, writer("c"), Some(last_checkpoint))
        .await
        .unwrap();
    assert_eq!(from.state(), ledger.state());
}

/// Nothing that lists a rank's objects takes a ledger entry for a part or a scalars object.
#[tokio::test]
async fn the_listings_of_a_rank_do_not_take_ledger_entries() {
    let double = Double::memory();
    let storage = storage(double.clone());
    storage
        .write_part("r", 0, 1, &[part_batch(1, &[0, 1], &[1.0, 2.0])], 0, 1)
        .await
        .unwrap();
    let mut ledger = open(&storage, "a").await;
    ledger.append(receipt("s", 0, 10)).await.unwrap();
    ledger.append(receipt("s", 10, 20)).await.unwrap();
    // A ledger folder in an attempt that has no part.
    let mut other = Ledger::open(&storage, "r", 0, 3, writer("a"), None).await.unwrap();
    other.append(receipt("s", 0, 10)).await.unwrap();
    assert_eq!(storage.rank_parts("r", 0).await.unwrap().len(), 1);
    assert_eq!(storage.max_step("r", 0, 1).await.unwrap(), Some(1));
    assert_eq!(storage.max_seq("r", 0, 1).await.unwrap(), None);
    assert_eq!(storage.stored_attempts("r", 0).await.unwrap(), [1]);
    assert_eq!(storage.attempts_with_rows("r", 0).await.unwrap(), [1]);
    assert_eq!(storage.rank_objects("r", 0).await.unwrap().len(), 1);
}

/// An entry that is not this server's version is an error that names it, never read as empty.
#[tokio::test]
async fn an_entry_of_another_version_is_an_error() {
    let double = Double::memory();
    let storage = storage(double.clone());
    double
        .inner
        .put(
            &Path::from(format!("{LEDGER}/00000000000000000001.json")),
            PutPayload::from_static(br#"{"ledger":2,"n":1}"#),
        )
        .await
        .unwrap();
    let error = Ledger::open(&storage, "r", 0, 1, writer("a"), None)
        .await
        .err()
        .expect("refused");
    assert!(error.to_string().contains("00000000000000000001.json"), "{error}");
}

#[test]
fn a_process_has_one_writer_token_of_128_bits() {
    let one = Writer::of_this_process("id").unwrap();
    let two = Writer::of_this_process("id").unwrap();
    assert_eq!(one, two);
    assert_eq!(one.server.len(), 32);
    assert!(one
        .server
        .bytes()
        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()));
    assert_eq!(one.store_id, "id");
}
