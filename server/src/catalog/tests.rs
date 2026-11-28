//! The events' hook in `storage.rs` (`WAVE_AN_CONTRACT.md` section 1.4): one event after each put has
//! returned, none for a put that failed, and a put that never waits on or fails for the catalog.

use std::sync::Arc;

use arrow::array::{Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStoreExt, PutPayload};
use serde_json::json;

use super::events::{channel, CatalogEvent, Message};
use crate::storage::{AttemptOrder, Storage};

/// A step batch in protocol 5's layout (it has `record_version`).
fn steps(range: std::ops::Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("record_version", DataType::Int32, true),
    ]));
    let count = range.end - range.start;
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(range)),
            Arc::new(Int32Array::from_iter_values((0..count).map(|_| 2))),
        ],
    )
    .unwrap()
}

/// Scalar-only rows numbered `seqs`.
fn seqs(range: std::ops::Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("seq", DataType::Int64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(range.clone().map(|seq| seq * 10))),
            Arc::new(Int64Array::from_iter_values(range)),
        ],
    )
    .unwrap()
}

fn events_of(inbox: &mut super::events::CatalogInbox) -> Vec<CatalogEvent> {
    let receiver = inbox.receiver.as_mut().unwrap();
    let mut out = Vec::new();
    while let Ok(message) = receiver.try_recv() {
        if let Message::Event { event, .. } = message {
            out.push(event);
        }
    }
    out
}

/// Each of the seven puts offers its event, in the order the puts returned, with what was put; a put
/// that fails offers none.
#[tokio::test]
async fn every_put_offers_its_event_once_it_has_returned_and_a_failed_one_none() {
    let store = Arc::new(InMemory::new());
    let (events, mut inbox) = channel(64);
    let storage = Storage::new(store.clone(), Path::from("root")).with_events(events);
    let id = storage.store_id().await.unwrap();
    assert_eq!(
        storage.store_id().await.unwrap(),
        id,
        "read, not written, the second time"
    );
    storage
        .write_status("r", &json!({"run_id": "r", "written_at_ms": 5}))
        .await
        .unwrap();
    storage.write_manifest("r", &json!({"project": "p"})).await.unwrap();
    storage.write_incidents("r", 0, &json!({"last_step": 3})).await.unwrap();
    storage
        .write_attempts("r", 0, &AttemptOrder::legacy(&[7], None))
        .await
        .unwrap();
    let part = storage.write_part("r", 0, 7, &[steps(0..4)], 0, 3).await.unwrap();
    storage.write_scalars("r", 0, 7, &[seqs(0..2)], 0, 1).await.unwrap();
    // Met under its name with the same range: stored, so offered, with nothing new to count.
    storage.write_scalars("r", 0, 7, &[seqs(0..2)], 0, 1).await.unwrap();
    // A name that holds something else: the put fails, and nothing is offered.
    let taken = Path::from("root/runs/r/rank=0/attempt=7/scalars-00000009-00000009.parquet");
    store
        .put(&taken, PutPayload::from_static(b"not parquet"))
        .await
        .unwrap();
    assert!(storage.write_scalars("r", 0, 7, &[seqs(9..10)], 9, 9).await.is_err());
    let found = events_of(&mut inbox);
    let names: Vec<&str> = found
        .iter()
        .map(|event| match event {
            CatalogEvent::StoreId { .. } => "store",
            CatalogEvent::Status { .. } => "status",
            CatalogEvent::Manifest { .. } => "manifest",
            CatalogEvent::Report { .. } => "report",
            CatalogEvent::Attempts { .. } => "attempts",
            CatalogEvent::Part { .. } => "part",
            CatalogEvent::Scalars { .. } => "scalars",
        })
        .collect();
    assert_eq!(
        names,
        ["store", "store", "status", "manifest", "report", "attempts", "part", "scalars", "scalars"]
    );
    let CatalogEvent::Status { document, .. } = &found[2] else {
        unreachable!()
    };
    let stored = store
        .get(&Path::from("root/runs/r/watchdog.json"))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(document, &stored, "the bytes that were put");
    match &found[6] {
        CatalogEvent::Part {
            key,
            first_step,
            last_step,
            rows,
            bytes,
            layout,
            attempt,
            ..
        } => {
            assert_eq!(key, part.as_ref());
            assert_eq!(
                (*first_step, *last_step, *rows, *attempt, *layout),
                (0, 3, 4, 7, Some(5))
            );
            let size = store.head(&part).await.unwrap().size;
            assert_eq!(*bytes, size);
        }
        other => panic!("{other:?}"),
    }
    match (&found[7], &found[8]) {
        (
            CatalogEvent::Scalars {
                first_seq: 0,
                last_seq: 1,
                rows: Some(2),
                bytes: Some(_),
                ..
            },
            CatalogEvent::Scalars {
                rows: None,
                bytes: None,
                ..
            },
        ) => {}
        other => panic!("{other:?}"),
    }
}

/// A channel with no room takes the first offer and counts the rest; every put still stores its
/// object and returns `Ok`. A storage made without events offers nothing, and one whose inbox was
/// dropped unstarted counts nothing.
#[tokio::test]
async fn a_put_with_no_room_for_its_event_still_stores_and_returns() {
    let store = Arc::new(InMemory::new());
    let (events, inbox) = channel(1);
    let storage = Storage::new(store.clone(), Path::from("root")).with_events(events.clone());
    for run in ["a", "b", "c"] {
        storage
            .write_status(run, &json!({"run_id": run, "written_at_ms": 1}))
            .await
            .unwrap();
    }
    storage.write_part("a", 0, 1, &[steps(0..2)], 0, 1).await.unwrap();
    assert_eq!(events.stale(), 3);
    let mut runs = storage.list_runs().await.unwrap();
    runs.sort();
    assert_eq!(runs, ["a", "b", "c"]);
    drop(inbox);
    storage
        .write_status("d", &json!({"run_id": "d", "written_at_ms": 1}))
        .await
        .unwrap();
    assert_eq!(events.stale(), 3, "no catalog: nothing counted");
    let plain = Storage::new(store, Path::from("root"));
    plain.write_status("e", &json!({})).await.unwrap();
}
