//! Create-only parts and scalars objects (lane S1, Dec 4, 2026). Until then `Storage::write_part` was a plain put, so
//! a second write of a part's name replaced it, also with other values or fewer rows; and `write_scalars` compared
//! only the first and last `seq` of an object it met, so changed values or a missing middle row passed as a replay.
//! Now both create only, and an object met under the name is compared row by row: the same rows are the earlier put
//! that landed, other rows are refused by `CreateRefused::Differs` and the stored object stays as it was.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use arrow::array::RecordBatch;
use object_store::ObjectStore;
use tensorquill_server::storage::{CreateRefused, ObjectFamily, Outcome};

use crate::support::{both_stores, bytes_of, names_under, part_batch, scalars_batch, storage, Double};

fn values(n: usize) -> Vec<f64> {
    (0..n).map(|i| 1.0 + i as f64 / 8.0).collect()
}

fn steps(range: std::ops::Range<i64>) -> Vec<i64> {
    range.collect()
}

/// The refusal inside a write's error, which the caller finds by downcasting.
fn refusal(error: &tensorquill_server::storage::Error) -> &CreateRefused {
    error
        .downcast_ref::<CreateRefused>()
        .unwrap_or_else(|| panic!("not a CreateRefused: {error}"))
}

#[tokio::test]
async fn a_part_written_again_with_other_values_is_refused_and_the_stored_part_is_unchanged() {
    for (name, store, _folder) in both_stores() {
        let storage = storage(store.clone());
        let first = part_batch(1, &steps(0..10), &values(10));
        let path = storage.write_part("r", 0, 1, &[first], 0, 9).await.unwrap();
        let before = bytes_of(store.as_ref(), &path).await;
        let mut changed = values(10);
        changed[4] += 0.5;
        let error = storage
            .write_part("r", 0, 1, &[part_batch(1, &steps(0..10), &changed)], 0, 9)
            .await
            .unwrap_err();
        match refusal(&error) {
            CreateRefused::Differs { location, family, said } => {
                assert_eq!(location, &path, "{name}");
                assert_eq!(*family, ObjectFamily::Part, "{name}");
                assert!(said.contains(path.as_ref()), "{name}: {said}");
            }
            other => panic!("{name}: {other:?}"),
        }
        assert_eq!(bytes_of(store.as_ref(), &path).await, before, "{name}");
        // The clearer entry says the same without an error.
        let created = storage
            .create_part("r", 0, 1, &[part_batch(1, &steps(0..10), &changed)], 0, 9)
            .await
            .unwrap();
        assert!(
            matches!(created.outcome, Outcome::Differs(CreateRefused::Differs { .. })),
            "{name}: {created:?}"
        );
        assert_eq!(created.rows, 10, "{name}: the stored object's rows");
        assert_eq!(bytes_of(store.as_ref(), &path).await, before, "{name}");
    }
}

#[tokio::test]
async fn a_part_written_again_with_fewer_or_more_rows_is_refused_both_ways() {
    for (name, store, _folder) in both_stores() {
        let storage = storage(store.clone());
        let all = steps(0..10);
        let mut fewer = all.clone();
        fewer.remove(5);
        // Fewer rows over more, then more rows over fewer (another attempt, so another name holds them).
        for (attempt, stored, again) in [(1, &all, &fewer), (2, &fewer, &all)] {
            let path = storage
                .write_part(
                    "r",
                    0,
                    attempt,
                    &[part_batch(attempt, stored, &values(stored.len()))],
                    0,
                    9,
                )
                .await
                .unwrap();
            let before = bytes_of(store.as_ref(), &path).await;
            let error = storage
                .write_part(
                    "r",
                    0,
                    attempt,
                    &[part_batch(attempt, again, &values(again.len()))],
                    0,
                    9,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(refusal(&error), CreateRefused::Differs { .. }),
                "{name}: {error}"
            );
            assert_eq!(
                bytes_of(store.as_ref(), &path).await,
                before,
                "{name} attempt {attempt}"
            );
        }
    }
}

#[tokio::test]
async fn a_part_written_again_with_the_same_rows_is_success_and_one_object() {
    for (name, store, _folder) in both_stores() {
        let storage = storage(store.clone());
        let rows = part_batch(1, &steps(0..10), &values(10));
        let created = storage
            .create_part("r", 0, 1, std::slice::from_ref(&rows), 0, 9)
            .await
            .unwrap();
        assert_eq!(created.outcome, Outcome::New, "{name}");
        assert_eq!(created.rows, 10);
        assert!(!created.hashed);
        let before = bytes_of(store.as_ref(), &created.location).await;
        // The same rows in other batches: the rows are compared, not the batches or the bytes.
        let (head, tail) = (rows.slice(0, 3), rows.slice(3, 7));
        let again = storage.create_part("r", 0, 1, &[head, tail], 0, 9).await.unwrap();
        assert_eq!(again.outcome, Outcome::Same, "{name}");
        assert_eq!(again.location, created.location);
        assert_eq!(again.rows, 10);
        assert_eq!(again.bytes, before.len() as u64);
        storage.write_part("r", 0, 1, &[rows], 0, 9).await.unwrap();
        assert_eq!(bytes_of(store.as_ref(), &created.location).await, before, "{name}");
        assert_eq!(
            names_under(store.as_ref(), "root").await,
            ["root/runs/r/rank=0/attempt=1/part-00000000-00000009.parquet"],
            "{name}"
        );
    }
}

/// A NaN is the same value as itself when the rows are compared: a replay of a step whose loss was NaN is no
/// conflict.
#[tokio::test]
async fn rows_holding_nan_and_nulls_are_the_same_rows_again() {
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let storage = storage(store);
    let schema = part_batch(1, &[0], &[0.0]).schema();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(arrow::array::Int64Array::from(vec![1, 1, 1])),
            Arc::new(arrow::array::Int64Array::from(vec![0, 1, 2])),
            Arc::new(arrow::array::Float64Array::from(vec![Some(f64::NAN), None, Some(-0.0)])),
            Arc::new(arrow::array::StringArray::from(vec![None, Some("x"), Some("")])),
        ],
    )
    .unwrap();
    assert_eq!(
        storage
            .create_part("r", 0, 1, std::slice::from_ref(&batch), 0, 2)
            .await
            .unwrap()
            .outcome,
        Outcome::New
    );
    assert_eq!(
        storage.create_part("r", 0, 1, &[batch], 0, 2).await.unwrap().outcome,
        Outcome::Same
    );
}

/// Rows as the sender makes them from a records file (`convert::convert_lines`, the typed layout of protocol 5,
/// with JSON text in `extra_json`): the same lines again are the same rows; one value changed is not.
#[tokio::test]
async fn rows_converted_from_records_are_the_same_again_and_differ_by_one_value() {
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let storage = storage(store.clone());
    let lines: Vec<String> = (0..20)
        .map(|step| {
            format!(
                r#"{{"schema_version":1,"run_id":"r","rank":0,"attempt":1,"step":{step},"loss":{},"grad_norm":0.5,"lr":0.001,"note":"x","extra":{{"k":[1,2,{step}]}}}}"#,
                2.0 / (step as f64 + 1.0)
            )
        })
        .collect();
    let convert = |lines: &[String]| {
        tensorquill_server::convert::convert_lines(lines.iter().map(|line| line.as_bytes()), "r")
            .unwrap()
            .batch
    };
    let batch = convert(&lines);
    assert_eq!(batch.num_rows(), 20);
    let created = storage
        .create_part("r", 0, 1, std::slice::from_ref(&batch), 0, 19)
        .await
        .unwrap();
    assert_eq!(created.outcome, Outcome::New);
    let before = bytes_of(store.as_ref(), &created.location).await;
    assert_eq!(
        storage
            .create_part("r", 0, 1, &[convert(&lines)], 0, 19)
            .await
            .unwrap()
            .outcome,
        Outcome::Same
    );
    let mut changed = lines.clone();
    changed[7] = changed[7].replace("\"grad_norm\":0.5", "\"grad_norm\":0.75");
    assert_ne!(changed[7], lines[7]);
    let differs = storage
        .create_part("r", 0, 1, &[convert(&changed)], 0, 19)
        .await
        .unwrap();
    assert!(matches!(differs.outcome, Outcome::Differs(_)), "{differs:?}");
    let mut extra = lines.clone();
    extra[3] = extra[3].replace("[1,2,3]", "[1,2,4]");
    assert_ne!(extra[3], lines[3]);
    let differs = storage.create_part("r", 0, 1, &[convert(&extra)], 0, 19).await.unwrap();
    assert!(
        matches!(differs.outcome, Outcome::Differs(_)),
        "a value inside extra_json: {differs:?}"
    );
    assert_eq!(bytes_of(store.as_ref(), &created.location).await, before);
}

#[tokio::test]
async fn a_scalars_object_with_the_same_ends_and_a_changed_value_is_refused_both_ways() {
    for (name, store, _folder) in both_stores() {
        let storage = storage(store.clone());
        let seqs = [0, 1, 2, 3];
        let plain = [1.0, 2.0, 3.0, 4.0];
        let changed = [1.0, 2.0, 3.5, 4.0];
        for (attempt, stored, again) in [(1, &plain, &changed), (2, &changed, &plain)] {
            let path = storage
                .write_scalars("r", 0, attempt, &[scalars_batch(attempt, &seqs, stored)], 0, 3)
                .await
                .unwrap();
            let before = bytes_of(store.as_ref(), &path).await;
            let error = storage
                .write_scalars("r", 0, attempt, &[scalars_batch(attempt, &seqs, again)], 0, 3)
                .await
                .unwrap_err();
            match refusal(&error) {
                CreateRefused::Differs { location, family, .. } => {
                    assert_eq!(location, &path);
                    assert_eq!(*family, ObjectFamily::Scalars);
                }
                other => panic!("{name}: {other:?}"),
            }
            assert_eq!(bytes_of(store.as_ref(), &path).await, before, "{name}");
            // The same rows again: stored.
            storage
                .write_scalars("r", 0, attempt, &[scalars_batch(attempt, &seqs, stored)], 0, 3)
                .await
                .unwrap();
        }
    }
}

#[tokio::test]
async fn a_scalars_object_missing_a_middle_row_is_refused_both_ways() {
    for (name, store, _folder) in both_stores() {
        let storage = storage(store.clone());
        let whole: (Vec<i64>, Vec<f64>) = (vec![0, 1, 2, 3, 4], vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let holed: (Vec<i64>, Vec<f64>) = (vec![0, 1, 3, 4], vec![0.0, 1.0, 3.0, 4.0]);
        for (attempt, stored, again) in [(1, &whole, &holed), (2, &holed, &whole)] {
            let path = storage
                .write_scalars("r", 0, attempt, &[scalars_batch(attempt, &stored.0, &stored.1)], 0, 4)
                .await
                .unwrap();
            let before = bytes_of(store.as_ref(), &path).await;
            let error = storage
                .write_scalars("r", 0, attempt, &[scalars_batch(attempt, &again.0, &again.1)], 0, 4)
                .await
                .unwrap_err();
            assert!(
                matches!(refusal(&error), CreateRefused::Differs { .. }),
                "{name}: {error}"
            );
            assert_eq!(bytes_of(store.as_ref(), &path).await, before, "{name}");
        }
    }
}

/// A store that cannot create conditionally gets no part and no scalars object: the write says so, and nothing is
/// written. Until Dec 4, 2026 a part was put plainly there, and a scalars object after a look (`head`), so two
/// writers could both write.
#[tokio::test]
async fn without_a_conditional_create_nothing_is_written_and_the_error_says_so() {
    let double = Double::memory();
    double.knobs.no_create.store(true, Ordering::SeqCst);
    let storage = storage(double.clone());
    let error = storage
        .write_part("r", 0, 1, &[part_batch(1, &[0, 1], &[1.0, 2.0])], 0, 1)
        .await
        .unwrap_err();
    assert!(matches!(refusal(&error), CreateRefused::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains("AWS_CONDITIONAL_PUT"), "{error}");
    let error = storage
        .write_scalars("r", 0, 1, &[scalars_batch(1, &[0, 1], &[1.0, 2.0])], 0, 1)
        .await
        .unwrap_err();
    assert!(matches!(refusal(&error), CreateRefused::NotSupported { .. }), "{error}");
    assert!(names_under(double.inner.as_ref(), "").await.is_empty());
}

/// A put that the store committed and then reported as failed: tried again with the same rows, it is stored (the
/// earlier put landed), and one object holds them.
#[tokio::test]
async fn a_put_that_landed_before_its_failure_is_the_same_rows_on_the_retry() {
    let double = Double::memory();
    let storage = storage(double.clone());
    let rows = part_batch(1, &steps(0..5), &values(5));
    double.knobs.land_then_fail.store(1, Ordering::SeqCst);
    assert!(storage
        .write_part("r", 0, 1, std::slice::from_ref(&rows), 0, 4)
        .await
        .is_err());
    let created = storage
        .create_part("r", 0, 1, std::slice::from_ref(&rows), 0, 4)
        .await
        .unwrap();
    assert_eq!(created.outcome, Outcome::Same);
    double.knobs.land_then_fail.store(1, Ordering::SeqCst);
    let scalars = scalars_batch(1, &[0, 1, 2], &[1.0, 2.0, 3.0]);
    assert!(storage
        .write_scalars("r", 0, 1, std::slice::from_ref(&scalars), 0, 2)
        .await
        .is_err());
    storage.write_scalars("r", 0, 1, &[scalars], 0, 2).await.unwrap();
    assert_eq!(names_under(double.inner.as_ref(), "root").await.len(), 2);
}
