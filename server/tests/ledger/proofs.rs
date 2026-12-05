//! `Storage::part_proofs` (lane S1, Dec 4, 2026): for one part or scalars object, the key columns, `record_sha256`
//! and the four place columns, read alone. Every part stored before the proof has neither: the result says so
//! instead of failing.

use std::sync::Arc;

use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use tensorquill_server::storage::{ObjectFamily, ProofPlace};

use crate::support::{fake_sha, part_batch, proof_batch, scalars_batch, storage, Double};

const ALL_FIVE: [&str; 5] = [
    "record_sha256",
    "source_start",
    "source_end",
    "source_line",
    "source_lines",
];

#[tokio::test]
async fn a_part_with_the_proofs_columns_gives_each_rows_key_hash_and_place() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let path = storage
        .write_part("r", 0, 4, &[proof_batch(4, &[10, 11, 12, 13], Some(2), 8)], 10, 13)
        .await
        .unwrap();
    let proofs = storage.part_proofs(&path).await.unwrap();
    assert_eq!(proofs.location, path);
    assert_eq!(proofs.family, ObjectFamily::Part);
    assert!(proofs.hashed && proofs.placed);
    assert!(proofs.missing.is_empty());
    let keys: Vec<(i64, Option<i64>)> = proofs.rows.iter().map(|row| (row.attempt, row.key)).collect();
    assert_eq!(keys, [(4, Some(10)), (4, Some(11)), (4, Some(12)), (4, Some(13))]);
    assert_eq!(proofs.rows[0].sha256, Some(fake_sha(10)));
    assert_eq!(proofs.rows[3].sha256, Some(fake_sha(13)));
    assert_eq!(
        proofs.rows[1].place,
        Some(ProofPlace {
            start: 100,
            end: 199,
            line: 0,
            lines: 1
        })
    );
    // The row stored with a null hash and place.
    assert_eq!(proofs.rows[2].sha256, None);
    assert_eq!(proofs.rows[2].place, None);
}

#[tokio::test]
async fn a_part_without_them_gives_its_keys_and_says_what_it_lacks() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let path = storage
        .write_part("r", 0, 1, &[part_batch(1, &[0, 1, 2], &[1.0, 2.0, 3.0])], 0, 2)
        .await
        .unwrap();
    let proofs = storage.part_proofs(&path).await.unwrap();
    assert!(!proofs.hashed && !proofs.placed);
    assert_eq!(proofs.missing, ALL_FIVE);
    let keys: Vec<Option<i64>> = proofs.rows.iter().map(|row| row.key).collect();
    assert_eq!(keys, [Some(0), Some(1), Some(2)]);
    assert!(proofs
        .rows
        .iter()
        .all(|row| row.sha256.is_none() && row.place.is_none()));
}

#[tokio::test]
async fn a_scalars_objects_key_is_its_seq() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let path = storage
        .write_scalars("r", 0, 1, &[scalars_batch(1, &[5, 6], &[1.0, 2.0])], 5, 6)
        .await
        .unwrap();
    let proofs = storage.part_proofs(&path).await.unwrap();
    assert_eq!(proofs.family, ObjectFamily::Scalars);
    let keys: Vec<Option<i64>> = proofs.rows.iter().map(|row| row.key).collect();
    assert_eq!(keys, [Some(5), Some(6)]);
    assert_eq!(proofs.missing, ALL_FIVE);
}

/// Only the columns asked for are read: a part with a wide payload column is read for far fewer bytes than it
/// holds.
#[tokio::test]
async fn only_the_key_hash_and_place_columns_are_read() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let steps: Vec<i64> = (0..200).collect();
    let path = storage
        .write_part("r", 0, 1, &[proof_batch(1, &steps, None, 4096)], 0, 199)
        .await
        .unwrap();
    let size = double.inner.head(&path).await.unwrap().size;
    double.reset_reads();
    let proofs = storage.part_proofs(&path).await.unwrap();
    let (_, bytes) = double.reads();
    assert_eq!(proofs.rows.len(), 200);
    assert!(bytes * 4 < size, "{bytes} bytes read of {size}");
}

/// A name that is no part and no scalars object is refused by name.
#[tokio::test]
async fn an_object_that_is_no_part_is_refused() {
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let storage = storage(store.clone());
    let path = Path::from("root/runs/r/rank=0/attempt=1/ledger/00000000000000000001.json");
    store
        .put(&path, object_store::PutPayload::from_static(b"{}"))
        .await
        .unwrap();
    let error = storage.part_proofs(&path).await.unwrap_err();
    assert!(error.to_string().contains(path.as_ref()), "{error}");
}
