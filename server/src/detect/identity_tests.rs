//! Lane D of wave AF (Nov 21, 2026): the offline `detect` and `detect --run` against section 1 of
//! `WAVE_AF_CONTRACT.md` (a record's identity fields), and section 5 (the offline report against
//! the live one). The binary's own exit status and line are in `sdk/tests/test_detect_refuses_identity_fields.py`.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Builder, Int32Array, Int64Array, MapBuilder, StringArray, StringBuilder};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;

use super::test_support::{stream, usual};
use super::{detect_run, detect_stream};

/// A row's identity fields: (rank, attempt, step, schema_version), each of which may be null.
type Identity = (Option<i32>, Option<i64>, Option<i64>, Option<i32>);

/// One row per entry of `rows`, every column nullable, with a `train/loss` scalar.
fn batch(rows: &[Identity]) -> RecordBatch {
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for _ in rows {
        scalars.keys().append_value("train/loss");
        scalars.values().append_value(1.0);
        scalars.append(true).unwrap();
    }
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "schema_version",
            Arc::new(rows.iter().map(|row| row.3).collect::<Int32Array>()),
        ),
        (
            "run_id",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|_| "r"))),
        ),
        ("rank", Arc::new(rows.iter().map(|row| row.0).collect::<Int32Array>())),
        (
            "attempt",
            Arc::new(rows.iter().map(|row| row.1).collect::<Int64Array>()),
        ),
        ("step", Arc::new(rows.iter().map(|row| row.2).collect::<Int64Array>())),
        ("scalars", Arc::new(scalars.finish())),
    ];
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, array)| array).collect(),
    )
    .unwrap()
}

fn good(step: i64) -> Identity {
    (Some(0), Some(0), Some(step), Some(1))
}

/// Both offline modes' answer to `batches`: `detect` (one rank) and `detect --run`.
fn both(batches: &[RecordBatch]) -> (Result<serde_json::Value, String>, Result<serde_json::Value, String>) {
    (
        detect_stream(stream(batches).as_slice(), &usual()),
        detect_run(batches, &usual()),
    )
}

/// Section 1: a negative `rank`, `attempt` or `step`, and a `schema_version` that is not 0, 1 or 2,
/// refuse the input in both modes with one line that names the column, the value and the row
/// (counted across the batches given). Fails on the base (`1ca26d4`): each was judged, a report of
/// one step (and for the rank, `rank: -3`).
#[test]
fn a_negative_identity_value_or_an_unsupported_version_refuses_the_input_naming_column_value_and_row() {
    for (row, name, value) in [
        ((Some(-3), Some(0), Some(1), Some(1)), "rank", "-3"),
        ((Some(0), Some(-3), Some(1), Some(1)), "attempt", "-3"),
        ((Some(0), Some(0), Some(-3), Some(1)), "step", "-3"),
        ((Some(0), Some(0), Some(1), Some(99)), "schema_version", "99"),
        ((Some(0), Some(0), Some(1), Some(-3)), "schema_version", "-3"),
        ((Some(0), Some(0), Some(1), Some(3)), "schema_version", "3"),
    ] {
        // One record alone, as the case of `cases.json` gives it.
        let (one, run) = both(&[batch(&[row])]);
        for (mode, answer) in [("detect", one), ("detect --run", run)] {
            let error = answer.expect_err(&format!("{mode} judged {name} {value}"));
            assert!(
                error.starts_with(&format!("row 1: {name} is {value}")),
                "{mode}, {name} {value}: {error}"
            );
            assert!(!error.contains('\n'), "one line: {error}");
            if name == "schema_version" {
                // Protocol 5's row version 2 is read since wave AL (lane AL-3).
                assert!(error.contains("versions 0, 1 and 2"), "{error}");
            }
        }
    }
}

/// The row named is the row's place in the whole input, counted across its batches.
#[test]
fn the_row_named_is_counted_across_the_batches() {
    let batches = [
        batch(&[good(0), good(1)]),
        batch(&[(Some(0), Some(0), Some(-3), Some(1)), good(3)]),
    ];
    let (one, run) = both(&batches);
    for answer in [one, run] {
        assert!(answer.unwrap_err().starts_with("row 3: step is -3"));
    }
}

/// A null in a nullable key column names its row and column. `schema_version` is among the columns
/// checked for a null, which the base did not check (a null version was judged).
#[test]
fn a_null_identity_value_names_its_row_and_column() {
    for (row, name) in [
        ((None, Some(0), Some(1), Some(1)), "rank"),
        ((Some(0), None, Some(1), Some(1)), "attempt"),
        ((Some(0), Some(0), None, Some(1)), "step"),
        ((Some(0), Some(0), Some(1), None), "schema_version"),
    ] {
        let batches = [batch(&[good(0), row])];
        let (one, run) = both(&batches);
        for (mode, answer) in [("detect", one), ("detect --run", run)] {
            let error = answer.expect_err(&format!("{mode} judged a null {name}"));
            assert!(error.starts_with(&format!("row 2: {name} is null")), "{mode}: {error}");
        }
    }
}

/// Pins: valid values read as before. Version 0 (what `flight.py` writes for a record that names
/// none) and 1 are read; a stream with no `schema_version` column is read; rank, attempt and step
/// of 0 are read.
#[test]
fn valid_identity_values_are_judged_as_before() {
    let batches = [batch(&[(Some(0), Some(0), Some(0), Some(0)), good(1), good(2)])];
    let (one, run) = both(&batches);
    let one = one.unwrap();
    assert_eq!(
        (&one["rank"], &one["steps"]),
        (&serde_json::json!(0), &serde_json::json!(3))
    );
    assert_eq!(run.unwrap()["reports"][0]["steps"], 3);
    let without = batches[0].project(&[1, 2, 3, 4, 5]).unwrap();
    assert!(without.column_by_name("schema_version").is_none());
    let (one, run) = both(&[without]);
    assert_eq!(one.unwrap()["steps"], 3);
    assert_eq!(run.unwrap()["reports"][0]["steps"], 3);
}

// --- the key columns as the Rust reader reads them (lane V7) ---------------------------------------

mod key_columns {
    //! Lane V7's tests (Nov 19, 2026): one test per row of `OPEN_BUGS.md` this lane fixed in the
    //! detectors, each failing on the lane's base commit (66b52d7). Here RS16 and RS10.

    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
    use serde_json::json;

    use crate::detect::test_support::{batch, keys, stream, usual};
    use crate::detect::{detect_run, detect_stream, judge, RankDetectors};

    // --- RS16 / RUST-14 ------------------------------------------------------------------------

    /// RS16: the largest int64 step is a step like any other, not "no cutoff".
    #[test]
    fn rs16_the_largest_step_is_read() {
        let detectors = judge(0, &[batch(keys(&[0, i64::MAX]))], &usual()).unwrap();
        assert_eq!((detectors.rows(), detectors.last_step()), (2, Some(i64::MAX)));
        let report = detect_stream(&stream(&[batch(keys(&[i64::MAX]))])[..], &usual()).unwrap();
        assert_eq!((&report["steps"], &report["last_step"]), (&json!(1), &json!(i64::MAX)));
        let run = detect_run(&[batch(keys(&[i64::MAX]))], &usual()).unwrap();
        assert_eq!(run["reports"][0]["steps"], 1);
        // An attempt that starts at the largest step cuts the one before it there, and itself nowhere.
        let earlier = batch(keys(&[0, 1]));
        let mut later = keys(&[i64::MAX]);
        later[2].1 = Arc::new(Int64Array::from(vec![2]));
        let detectors = judge(0, &[earlier, batch(later)], &usual()).unwrap();
        assert_eq!((detectors.rows(), detectors.last_step()), (3, Some(i64::MAX)));
        let mut observed = RankDetectors::new(&usual());
        observed.observe(&batch(keys(&[i64::MAX])));
        assert_eq!(observed.rows(), 1);
    }

    // --- RS10 / RUST-11 ------------------------------------------------------------------------

    /// RS10: both offline modes refuse a null run, rank, step or attempt, and an attempt column
    /// that is not int64, one field wrong at a time. An attempt column left out is attempt 0.
    #[test]
    fn rs10_the_offline_modes_refuse_null_or_mistyped_keys() {
        let good = || keys(&[0, 1]);
        let mut cases: Vec<(&str, Vec<(&str, ArrayRef)>)> = Vec::new();
        let mut null_run = good();
        null_run[0].1 = Arc::new(StringArray::from(vec![Some("run"), None]));
        cases.push(("run_id", null_run));
        let mut null_rank = good();
        null_rank[1].1 = Arc::new(Int32Array::from(vec![Some(0), None]));
        cases.push(("rank", null_rank));
        let mut null_attempt = good();
        null_attempt[2].1 = Arc::new(Int64Array::from(vec![Some(1), None]));
        cases.push(("attempt", null_attempt));
        let mut text_attempt = good();
        text_attempt[2].1 = Arc::new(StringArray::from(vec!["1", "1"]));
        cases.push(("attempt", text_attempt));
        let mut null_step = good();
        null_step[3].1 = Arc::new(Int64Array::from(vec![Some(0), None]));
        cases.push(("step", null_step));
        for (field, columns) in cases {
            let rows = batch(columns);
            let error = detect_stream(&stream(std::slice::from_ref(&rows))[..], &usual())
                .err()
                .unwrap_or_else(|| panic!("detect accepted a wrong {field}"));
            assert!(error.contains(field), "detect, {field}: {error}");
            let error = detect_run(std::slice::from_ref(&rows), &usual())
                .err()
                .unwrap_or_else(|| panic!("detect --run accepted a wrong {field}"));
            assert!(error.contains(field), "detect --run, {field}: {error}");
        }
        // A sender from before the attempt column: attempt 0, in both modes.
        let mut legacy = good();
        legacy.remove(2);
        let rows = batch(legacy);
        let report = detect_stream(&stream(std::slice::from_ref(&rows))[..], &usual()).unwrap();
        assert_eq!((&report["attempt"], &report["steps"]), (&json!(0), &json!(2)));
        let run = detect_run(&[rows], &usual()).unwrap();
        assert_eq!(run["reports"][0]["attempt"], 0);
    }
}
