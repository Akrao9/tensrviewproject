//! What the detectors read of a probe record: an `attention` that is not an object, and the head
//! entries' trends.
//!
//! Lane AO-4's tests (wave AO): two findings on the Rust detectors; the first, BUG-01, is held in
//! `wide_count_tests.rs`.
//!
//! - BUG-10: a probe whose `attention` is not an object (`null`, a list, a number, text, a bool)
//!   failed the whole probe's parse, so its `error` or `not_run` was lost and the attention kinds
//!   read `not_configured` where Python reads them `unavailable`. Such an `attention` is now no
//!   attention, as Python's `isinstance(attention, dict)` reads it, and the rest of the probe is read.
//!
//! The same cases run through the binary against Python's detectors in
//! `sdk/tests/test_engines_int64_router_and_probe.py`.

use std::sync::Arc;

use arrow::array::{Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::json;

use super::test_support::usual;
use super::{judge, ATTN_KINDS};

/// One row per step from 0, each with the probe text given (or no probe).
fn probe_batch(probes: &[Option<&str>]) -> RecordBatch {
    let schema = Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("probe_json", DataType::Utf8, true),
    ]);
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(StringArray::from_iter_values(probes.iter().map(|_| "run"))),
            Arc::new(Int32Array::from_iter_values(probes.iter().map(|_| 0))),
            Arc::new(Int64Array::from_iter_values(probes.iter().map(|_| 1))),
            Arc::new(Int64Array::from_iter_values(0..probes.len() as i64)),
            Arc::new(StringArray::from(probes.to_vec())),
        ],
    )
    .unwrap()
}

// --- BUG-10 ------------------------------------------------------------------------------------

/// A failed probe whose `attention` is not an object: Python counts the probe and its failure
/// (`isinstance(probe, dict)`, `"error" in probe`), and reads no attention of it.
#[test]
fn a_failed_probe_whose_attention_is_not_an_object_is_a_failed_probe() {
    for attention in ["null", "[1]", "3", "\"text\"", "true", "[]"] {
        let text = format!(r#"{{"error":"CUDA OOM","attention":{attention}}}"#);
        let detectors = judge(0, &[probe_batch(&[Some(&text)])], &usual()).unwrap();
        let reason = "1 of 1 probe failed, the first at step 0: CUDA OOM";
        let entry = json!({"check": "probe", "kinds": ATTN_KINDS, "reason": reason, "step": 0});
        assert_eq!(detectors.not_checked().last(), Some(&entry), "attention {attention}");
        let checks = detectors.kind_checks();
        for kind in ATTN_KINDS {
            assert_eq!(checks[kind]["value"], "unavailable", "{kind}, attention {attention}");
        }
    }
}

/// The capture's note that the probe is not run, with an `attention` that is not an object: the
/// note is read (Python reads `not_run` before anything else), and it is no probe asked.
#[test]
fn a_not_run_probe_whose_attention_is_not_an_object_says_it_is_not_run() {
    let same_without = judge(0, &[probe_batch(&[Some(r#"{"not_run":"sharded model"}"#)])], &usual()).unwrap();
    for attention in ["null", "[1]", "0"] {
        let text = format!(r#"{{"not_run":"sharded model","attention":{attention}}}"#);
        let detectors = judge(0, &[probe_batch(&[Some(&text)])], &usual()).unwrap();
        assert_eq!(
            detectors.not_checked(),
            same_without.not_checked(),
            "attention {attention}"
        );
        assert_eq!(
            detectors.kind_checks(),
            same_without.kind_checks(),
            "attention {attention}"
        );
    }
    let probe = &same_without.not_checked()[2];
    assert_eq!(probe["check"], "probe", "{probe}");
}

/// A probe that did not fail and whose `attention` is not an object is a probe asked that recorded
/// no attention, as one with no `attention` key is.
#[test]
fn a_probe_whose_attention_is_not_an_object_is_one_with_no_attention() {
    let none = judge(0, &[probe_batch(&[Some("{}")])], &usual()).unwrap();
    for attention in ["null", "[1]", "3", "\"text\"", "false"] {
        let text = format!(r#"{{"attention":{attention}}}"#);
        let detectors = judge(0, &[probe_batch(&[Some(&text)])], &usual()).unwrap();
        assert_eq!(detectors.not_checked(), none.not_checked(), "attention {attention}");
        assert_eq!(detectors.kind_checks(), none.kind_checks(), "attention {attention}");
    }
}

/// A key given twice keeps its last value, as `json.loads` does, whichever of the two is an object.
#[test]
fn an_attention_given_twice_is_its_last_value() {
    let good = r#"{"blocks.0.attn":{"entropy_share":[0.6,0.62],"max_logit":[2.0,2.1]}}"#;
    let once = format!(r#"{{"attention":{good}}}"#);
    let read = judge(0, &[probe_batch(&[Some(once.as_str()); 5])], &usual()).unwrap();
    assert_eq!(read.kind_checks()["attention_collapse"]["records"], 5);
    let last_good = format!(r#"{{"attention":null,"attention":{good}}}"#);
    let detectors = judge(0, &[probe_batch(&[Some(last_good.as_str()); 5])], &usual()).unwrap();
    assert_eq!(detectors.kind_checks(), read.kind_checks());
    let last_null = format!(r#"{{"attention":{good},"attention":null}}"#);
    let none = judge(0, &[probe_batch(&[Some("{}"); 5])], &usual()).unwrap();
    let detectors = judge(0, &[probe_batch(&[Some(last_null.as_str()); 5])], &usual()).unwrap();
    assert_eq!(detectors.kind_checks(), none.kind_checks());
}

// --- the head entries (lane Y2, L15) ---------------------------------------------------------------

mod head_trends {
    //! Lane Y2's tests (Nov 20, 2026): the report carries Python's `head_trends` (L15).

    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;
    use serde_json::{json, Value};

    use crate::detect::{judge, Thresholds};

    /// Rows with only a `probe_json` column beside the keys.
    fn probe_rows(rows: &[(i64, Option<Value>)]) -> RecordBatch {
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "run_id",
                Arc::new(StringArray::from_iter_values(rows.iter().map(|_| "y2"))),
            ),
            ("rank", Arc::new(Int32Array::from_iter_values(rows.iter().map(|_| 0)))),
            (
                "attempt",
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|_| 1))),
            ),
            ("step", Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0)))),
            (
                "probe_json",
                Arc::new(StringArray::from(
                    rows.iter()
                        .map(|r| r.1.as_ref().map(Value::to_string))
                        .collect::<Vec<_>>(),
                )),
            ),
        ];
        let fields: Vec<Field> = columns
            .iter()
            .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
            .collect();
        RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns.into_iter().map(|(_, a)| a).collect(),
        )
        .unwrap()
    }

    /// L15: the report carries Python's `head_trends`, made from the probes' head entries.
    #[test]
    fn l15_the_report_carries_the_probes_head_trends() {
        let head = |norm: f64, more: Value| {
            let mut head = json!({"module": "lm_head", "norm": norm, "mean": 0.1, "gap": true});
            head.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            json!({"head": head})
        };
        let rows = [
            (0, Some(head(4.0, json!({})))),
            (1, None),
            (2, Some(head(2.0, json!({"overflow_positions": 2})))),
            (3, Some(json!({"error": null, "head": {"norm": 100.0}}))),
            (
                4,
                Some(json!({"head": {"not_read": "no position", "overflow_positions": 5}})),
            ),
            (
                5,
                Some(head(3.0, json!({"module": "model.lm_head", "overflow_positions": 1.0}))),
            ),
        ];
        let detectors = judge(0, &[probe_rows(&rows)], &Arc::<Thresholds>::default()).unwrap();
        let report = crate::detect::report("y2", 0, &detectors, 0);
        assert_eq!(
            report["head_trends"],
            json!({
                "probes": 4, "read": 3, "module": "model.lm_head", "first_step": 0, "latest_step": 5,
                "numbers": {
                    "norm": {"first": 4.0, "latest": 3.0, "lowest": 2.0, "highest": 4.0, "probes": 3},
                    "mean": {"first": 0.1, "latest": 0.1, "lowest": 0.1, "highest": 0.1, "probes": 3},
                },
                "not_read": {"probes": 1, "first_step": 4, "reason": "no position"},
                "overflow_positions": {"probes": 2, "positions": 7, "most": 5, "first_step": 2, "latest_step": 4},
            })
        );
        let none = judge(
            0,
            &[probe_rows(&[(0, None), (1, Some(json!({"attention": {}})))])],
            &Arc::<Thresholds>::default(),
        )
        .unwrap();
        assert_eq!(crate::detect::report("y2", 0, &none, 0)["head_trends"], Value::Null);
    }
}
