//! Lane S2's additions to the ledger (Dec 5, 2026, decided by the coordinator after the review of lane S2): two more
//! kinds of finding, `unproven` (a record whose stored twin cannot be compared) and `dropped` (a row of a
//! version 3 batch that could not be stored, with the reason), recorded, deduplicated and read back as the others
//! are; and receipts of single lines of a gzip member (`receipt_lines`, `[start, end, line]` by source), kept until
//! a receipt of the whole member covers them.

use std::collections::BTreeMap;

use tensorquill_server::ledger::{Additions, Finding, FindingKind, Ledger, Writer};

use crate::support::{storage, Double};

fn writer() -> Writer {
    Writer::new("a", "0123456789abcdef0123456789abcdef")
}

fn finding(kind: FindingKind, step: i64, reason: Option<&str>) -> Finding {
    Finding {
        kind,
        source_id: Some("s".into()),
        place: Some([0, 80, 0]),
        attempt: 1,
        step: Some(step),
        seq: None,
        sent_sha256: Some("ab".repeat(32)),
        stored_sha256: None,
        file: None,
        reason: reason.map(String::from),
    }
}

#[tokio::test]
async fn unproven_and_dropped_findings_are_recorded_once_and_read_back() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    let unproven = finding(FindingKind::Unproven, 3, None);
    let dropped = finding(FindingKind::Dropped, 4, Some("step"));
    let additions = Additions {
        findings: vec![unproven.clone(), dropped.clone(), unproven.clone()],
        ..Additions::default()
    };
    ledger.append(additions.clone()).await.unwrap();
    ledger.append(additions).await.unwrap();
    let reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert_eq!(reopened.state().findings, vec![unproven, dropped]);
    let names = crate::support::names_under(double.as_ref(), "root/runs/r/rank=0/attempt=1/ledger").await;
    let first = crate::support::bytes_of(double.as_ref(), &object_store::path::Path::from(names[0].as_str())).await;
    let first: serde_json::Value = serde_json::from_slice(&first).unwrap();
    let kinds: Vec<&str> = first["findings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|finding| finding["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["unproven", "dropped"]);
    assert_eq!(first["findings"][1]["reason"], "step");
    assert!(first["findings"][0].get("reason").is_none(), "{first}");
}

#[tokio::test]
async fn line_receipts_are_kept_until_a_receipt_of_their_member_covers_them() {
    let storage = storage(Double::memory());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    let mut lines = BTreeMap::new();
    lines.insert("s".to_string(), vec![[0, 50, 2], [0, 50, 0], [60, 90, 1], [0, 50, 0]]);
    ledger
        .append(Additions {
            receipt_lines: lines,
            ..Additions::default()
        })
        .await
        .unwrap();
    assert_eq!(
        ledger.state().receipt_lines["s"],
        vec![[0, 50, 0], [0, 50, 2], [60, 90, 1]]
    );
    let reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert_eq!(
        reopened.state().receipt_lines["s"],
        vec![[0, 50, 0], [0, 50, 2], [60, 90, 1]]
    );
    // The whole member [0, 50) received: its lines are covered and go; the other member's line stays.
    let mut receipts = BTreeMap::new();
    receipts.insert("s".to_string(), vec![[0, 50]]);
    let mut ledger = reopened;
    ledger
        .append(Additions {
            receipts,
            ..Additions::default()
        })
        .await
        .unwrap();
    assert_eq!(ledger.state().receipt_lines["s"], vec![[60, 90, 1]]);
    let reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert_eq!(reopened.state().receipt_lines["s"], vec![[60, 90, 1]]);
    assert_eq!(reopened.state().receipts["s"], vec![[0, 50]]);
}

fn dropped_finding(step: i64) -> Finding {
    Finding {
        kind: FindingKind::Dropped,
        source_id: Some("s".into()),
        place: Some([step * 100, step * 100 + 100, 0]),
        attempt: 1,
        step: None,
        seq: None,
        sent_sha256: Some(format!("{step:064x}")),
        stored_sha256: None,
        file: None,
        reason: Some("step".into()),
    }
}

/// The ledger stays bounded with many findings as it does with files (decided Dec 5, 2026): 20,000 findings in 40
/// appends of 500 write no entry larger than a few appends' findings (three since Dec 6, 2026: an entry without
/// the `unplaced` key is 14 bytes shorter, so one more delta fits under a checkpoint, and the state then holds a
/// checkpoint of three appends and at most two deltas, 2,500 findings), an append's time does not grow, the state
/// holds the findings of about one checkpoint, the totals count them by kind, and after an open the same 20,000
/// appended again add no entry.
#[tokio::test]
async fn twenty_thousand_findings_keep_each_entry_and_the_state_near_one_append() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    let batch = |at: i64| Additions {
        findings: (at * 500..at * 500 + 500).map(dropped_finding).collect(),
        ..Additions::default()
    };
    let one_batch = serde_json::to_vec(&batch(0).findings).unwrap().len();
    let mut times = Vec::new();
    for at in 0..40 {
        let started = std::time::Instant::now();
        ledger.append(batch(at)).await.unwrap();
        times.push(started.elapsed().as_secs_f64());
    }
    let names = crate::support::names_under(double.as_ref(), "root/runs/r/rank=0/attempt=1/ledger").await;
    let mut largest = 0;
    for name in &names {
        let bytes = crate::support::bytes_of(double.as_ref(), &object_store::path::Path::from(name.as_str())).await;
        largest = largest.max(bytes.len());
    }
    assert!(
        largest < 4 * one_batch,
        "largest entry {largest} bytes, one append's findings {one_batch}"
    );
    let first: f64 = times[..5].iter().sum();
    let last: f64 = times[35..].iter().sum();
    assert!(
        last < 4.0 * first + 0.05,
        "appends grew from {first:.4} s to {last:.4} s (5 each)"
    );
    let reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert!(
        reopened.state().findings.len() <= 2_500,
        "{}",
        reopened.state().findings.len()
    );
    assert_eq!(reopened.state().totals.findings.dropped, 20_000);
    let entries = names.len();
    let mut reopened = reopened;
    for at in 0..40 {
        let appended = reopened.append(batch(at)).await.unwrap();
        assert!(
            matches!(appended, tensorquill_server::ledger::Appended::Unchanged { .. }),
            "{appended:?}"
        );
    }
    let after = crate::support::names_under(double.as_ref(), "root/runs/r/rank=0/attempt=1/ledger").await;
    assert_eq!(after.len(), entries);
}

/// A ledger whose checkpoints hold every finding whole (lane S2's rounds before Dec 5, 2026) still opens and dedupes:
/// the same findings appended again add no entry.
#[tokio::test]
async fn a_ledger_whose_checkpoints_hold_every_finding_still_dedupes() {
    use object_store::ObjectStoreExt;
    let double = Double::memory();
    let storage = storage(double.clone());
    let findings: Vec<serde_json::Value> = (0..3)
        .map(|step| serde_json::to_value(dropped_finding(step)).unwrap())
        .collect();
    let writer_json = serde_json::json!({"server": "a", "store_id": "0123456789abcdef0123456789abcdef"});
    for (n, prev) in [(1u64, serde_json::Value::Null), (2, serde_json::json!(1))] {
        let entry = serde_json::json!({"ledger": 1, "n": n, "kind": "checkpoint", "folds": n - 1, "prev": prev,
            "writer": writer_json, "at_ms": 0, "totals": {"part": {"files": 0, "rows": 0, "bytes": 0, "first": null,
            "last": null}, "scalars": {"files": 0, "rows": 0, "bytes": 0, "first": null, "last": null}},
            "files": [], "receipts": {}, "findings": findings});
        double
            .put(
                &object_store::path::Path::from(format!("root/runs/r/rank=0/attempt=1/ledger/{n:020}.json")),
                serde_json::to_vec(&entry).unwrap().into(),
            )
            .await
            .unwrap();
    }
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    let appended = ledger
        .append(Additions {
            findings: (0..3).map(dropped_finding).collect(),
            ..Additions::default()
        })
        .await
        .unwrap();
    assert!(
        matches!(appended, tensorquill_server::ledger::Appended::Unchanged { .. }),
        "{appended:?}"
    );
}

/// A gzip member's line count, fixed by the first batch that names it (decided Dec 5, 2026), is kept in
/// member_lines while the member is taken in part, read back after an open, and goes with its lines once a receipt
/// of the whole member covers it.
#[tokio::test]
async fn member_line_counts_are_kept_until_their_member_is_received_whole() {
    let storage = storage(Double::memory());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    let mut members = BTreeMap::new();
    members.insert("s".to_string(), vec![[0, 50, 3], [60, 90, 2]]);
    ledger
        .append(Additions {
            member_lines: members,
            ..Additions::default()
        })
        .await
        .unwrap();
    let mut reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert_eq!(reopened.state().member_lines["s"], vec![[0, 50, 3], [60, 90, 2]]);
    let mut receipts = BTreeMap::new();
    receipts.insert("s".to_string(), vec![[0, 50]]);
    reopened
        .append(Additions {
            receipts,
            ..Additions::default()
        })
        .await
        .unwrap();
    let reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert_eq!(reopened.state().member_lines["s"], vec![[60, 90, 2]]);
}

/// An object of the attempt that cannot be read (not Parquet) does not stop the ledger (decided Dec 5, 2026): an
/// attempt with no entry opens with it named in `unreadable` and not adopted, and `orphans` names it there too.
#[tokio::test]
async fn an_unreadable_object_is_named_and_passed_over_at_open_and_by_orphans() {
    use object_store::ObjectStoreExt;
    let double = Double::memory();
    let storage = storage(double.clone());
    double
        .put(
            &object_store::path::Path::from("root/runs/r/rank=0/attempt=1/part-00000000-00000004.parquet"),
            bytes::Bytes::from_static(b"not parquet").into(),
        )
        .await
        .unwrap();
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert!(ledger.state().adopt.is_empty());
    assert_eq!(
        ledger.state().unreadable,
        vec!["part-00000000-00000004.parquet".to_string()]
    );
    ledger.append(Additions::default()).await.unwrap();
    let (orphans, unreadable) = ledger.orphans_and_unreadable().await.unwrap();
    assert!(orphans.is_empty());
    assert_eq!(unreadable, vec!["part-00000000-00000004.parquet".to_string()]);
}

/// A gzip member's lines received across a checkpoint (300 entries between its first line and its last) join into its
/// range once each is in, and the line receipts and the member's count go, read back after an open.
#[tokio::test]
async fn a_member_received_across_a_checkpoint_joins_once_every_line_is_in() {
    let storage = storage(Double::memory());
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    let line = |line: i64| {
        let mut lines = BTreeMap::new();
        lines.insert("s".to_string(), vec![[0, 50, line]]);
        let mut members = BTreeMap::new();
        members.insert("s".to_string(), vec![[0, 50, 2]]);
        Additions {
            receipt_lines: lines,
            member_lines: members,
            ..Additions::default()
        }
    };
    ledger.append(line(0)).await.unwrap();
    for at in 0..300 {
        let mut receipts = BTreeMap::new();
        receipts.insert("t".to_string(), vec![[at * 10, at * 10 + 5]]);
        ledger
            .append(Additions {
                receipts,
                ..Additions::default()
            })
            .await
            .unwrap();
    }
    let mut reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert!(reopened.state().checkpoint > 1, "a checkpoint between");
    assert_eq!(reopened.state().receipt_lines["s"], vec![[0, 50, 0]]);
    assert_eq!(reopened.state().member_lines["s"], vec![[0, 50, 2]]);
    let mut whole = line(1);
    whole.receipts.insert("s".to_string(), vec![[0, 50]]);
    reopened.append(whole).await.unwrap();
    let reopened = Ledger::open(&storage, "r", 0, 1, writer()).await.unwrap();
    assert_eq!(reopened.state().receipts["s"], vec![[0, 50]]);
    assert!(!reopened.state().receipt_lines.contains_key("s"));
    assert!(!reopened.state().member_lines.contains_key("s"));
}

/// What an error of reading one stored object is, by kind (decided Dec 5, 2026, after the review of the joined tip):
/// a missing object is not unreadable (it is missing); bytes fetched that do not decode, and permission denied on the
/// get of the one object (the store's own `PermissionDenied`, or the local disk's I/O error of that kind), are
/// unreadable; every other failure of the store (a timeout, a connection, a 5xx, `Generic`, `Unauthenticated`) is
/// not: it is tried again.
#[test]
fn an_error_reading_one_object_is_unreadable_by_its_kind() {
    use tensorquill_server::ledger::is_unreadable;
    let boxed = |error: object_store::Error| -> Box<dyn std::error::Error + Send + Sync> { Box::new(error) };
    let io = |kind: std::io::ErrorKind| -> Box<dyn std::error::Error + Send + Sync> {
        Box::new(std::io::Error::new(kind, "from the disk"))
    };
    let cases: Vec<(&str, Box<dyn std::error::Error + Send + Sync>, bool)> = vec![
        (
            "not found",
            boxed(object_store::Error::NotFound {
                path: "p".into(),
                source: "gone".into(),
            }),
            false,
        ),
        (
            "permission denied",
            boxed(object_store::Error::PermissionDenied {
                path: "p".into(),
                source: "403".into(),
            }),
            true,
        ),
        (
            "the local disk's permission denied",
            boxed(object_store::Error::Generic {
                store: "LocalFileSystem",
                source: io(std::io::ErrorKind::PermissionDenied),
            }),
            true,
        ),
        (
            "unauthenticated",
            boxed(object_store::Error::Unauthenticated {
                path: "p".into(),
                source: "401".into(),
            }),
            false,
        ),
        (
            "a timeout",
            boxed(object_store::Error::Generic {
                store: "S3",
                source: io(std::io::ErrorKind::TimedOut),
            }),
            false,
        ),
        (
            "a 5xx",
            boxed(object_store::Error::Generic {
                store: "S3",
                source: "503 Slow Down".into(),
            }),
            false,
        ),
        (
            "bytes that do not decode",
            "Parquet magic bytes not found in footer".into(),
            true,
        ),
        (
            "the disk's permission denied, no store error",
            io(std::io::ErrorKind::PermissionDenied),
            true,
        ),
    ];
    for (name, error, unreadable) in cases {
        let object = object_store::path::Path::from("runs/r/rank=0/attempt=1/part-00000000-00000004.parquet");
        assert_eq!(is_unreadable(&object, error.as_ref()), unreadable, "{name}");
    }
}
