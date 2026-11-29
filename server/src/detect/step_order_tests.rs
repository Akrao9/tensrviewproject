//! The order a rank's rows are read in: within an attempt by step, whatever order the rows came in, and
//! attempts in the order they first appear.
//!
//! Lane W3's tests (Nov 19, 2026): the detector rules this lane changed, on rows built here, so
//! `cargo test` holds them without the SDK. `sdk/tests/test_lane_w3_detector_rules.py` holds the
//! same rules through both engines.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Builder, ListBuilder};
use arrow::record_batch::RecordBatch;
use serde_json::Value;

use super::test_support::{attempt_keys, batch, usual};
use super::{judge, resolve};

fn floats(values: &[f64]) -> ArrayRef {
    Arc::new(arrow::array::Float64Array::from(values.to_vec()))
}

fn lrs(values: &[f64]) -> ArrayRef {
    let mut lists = ListBuilder::new(Float64Builder::new());
    for value in values {
        lists.values().append_value(*value);
        lists.append(true);
    }
    Arc::new(lists.finish())
}

fn incidents(batches: &[RecordBatch]) -> Vec<Value> {
    judge(0, batches, &usual()).unwrap().incidents()
}

fn of_kind<'a>(found: &'a [Value], kind: &str) -> Vec<&'a Value> {
    found.iter().filter(|incident| incident["kind"] == kind).collect()
}

// --- one step order within an attempt (E5, DET-10, RUST-05) -----------------------------------

#[test]
fn e5_the_first_fault_is_the_lowest_step_not_the_first_row() {
    let rows = [(1, 3), (1, 4), (1, 9), (1, 0), (1, 1), (1, 2)];
    let mut columns = attempt_keys(&rows);
    columns.push(("grad_norm", floats(&[1.0, 1.0, f64::NAN, 1.0, 1.0, f64::NAN])));
    let found = incidents(&[batch(columns)]);
    assert_eq!(of_kind(&found, "non_finite")[0]["step"], 2, "{found:?}");
}

#[test]
fn rust05_a_resume_is_compared_at_the_attempts_lowest_step() {
    // Attempt 2's rows come as 15, 16, 17, 12, 13, 14, with another rate at 12.
    let mut rows: Vec<(i64, i64)> = (0..21).map(|step| (1, step)).collect();
    rows.extend([15, 16, 17, 12, 13, 14].map(|step| (2, step)));
    let rates: Vec<f64> = rows
        .iter()
        .map(|(attempt, step)| if (*attempt, *step) == (2, 12) { 0.5 } else { 0.1 })
        .collect();
    let mut columns = attempt_keys(&rows);
    columns.push(("lr", lrs(&rates)));
    let found = incidents(&[batch(columns)]);
    assert_eq!(of_kind(&found, "resume_lr_change")[0]["step"], 12, "{found:?}");
}

#[test]
fn rust05_a_numbering_restart_is_seen_whatever_row_comes_first() {
    let mut rows: Vec<(i64, i64)> = (0..10).map(|step| (1, step)).collect();
    rows.extend([5, 6, 0, 1, 2].map(|step| (2, step)));
    let found = incidents(&[batch(attempt_keys(&rows))]);
    assert_eq!(of_kind(&found, "repeated_steps")[0]["step"], 0, "{found:?}");
}

// --- contract 1, the offline half ---------------------------------------------------------------

#[test]
fn contract1_attempts_are_read_in_the_order_they_first_appear() {
    // A = 900 writes 0 to 101, then B = 2 resumes at 30: B owns the rank, whatever its number.
    let mut rows: Vec<(i64, i64)> = (0..102).map(|step| (900, step)).collect();
    rows.extend((30..36).map(|step| (2, step)));
    let detectors = judge(0, &[batch(attempt_keys(&rows))], &usual()).unwrap();
    assert_eq!(
        (detectors.attempt(), detectors.last_step(), detectors.rows()),
        (2, Some(35), 36)
    );
    assert_eq!(
        resolve(&[(900, 0), (2, 30)]),
        std::collections::BTreeMap::from([(900, Some(30)), (2, None)])
    );
}
