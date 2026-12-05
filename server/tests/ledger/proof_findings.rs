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
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer(), None).await.unwrap();
    let unproven = finding(FindingKind::Unproven, 3, None);
    let dropped = finding(FindingKind::Dropped, 4, Some("step"));
    let additions = Additions {
        findings: vec![unproven.clone(), dropped.clone(), unproven.clone()],
        ..Additions::default()
    };
    ledger.append(additions.clone()).await.unwrap();
    ledger.append(additions).await.unwrap();
    let reopened = Ledger::open(&storage, "r", 0, 1, writer(), None).await.unwrap();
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
    let mut ledger = Ledger::open(&storage, "r", 0, 1, writer(), None).await.unwrap();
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
    let reopened = Ledger::open(&storage, "r", 0, 1, writer(), None).await.unwrap();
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
    let reopened = Ledger::open(&storage, "r", 0, 1, writer(), None).await.unwrap();
    assert_eq!(reopened.state().receipt_lines["s"], vec![[60, 90, 1]]);
    assert_eq!(reopened.state().receipts["s"], vec![[0, 50]]);
}
