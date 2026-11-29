//! What the report says of a mixture-of-experts router: its `moe_source`, and `moe_routing` while a
//! router has recorded no tokens.
//!
//! Lane AJ-3's tests (Nov 22, 2026): A8 of `OPEN_BUGS.md` section 15. The report's `moe_source`
//! says what Python's `evidence.moe_source` says for the same records: of each router, the first
//! entry that is an object, holding only its `form` and `point` (an empty object kept as it is);
//! an entry that is not an object is passed over, so a later record can still name the router.
//! `sdk/tests/test_raw_report_against_python.py` holds the same records through both engines.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};

use super::{judge, report, Thresholds};

/// Rows of (attempt, step, `extra_json`).
fn rows(rows: &[(i64, i64, Value)]) -> RecordBatch {
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "run_id",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|_| "run"))),
        ),
        ("rank", Arc::new(Int32Array::from_iter_values(rows.iter().map(|_| 0)))),
        (
            "attempt",
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|(attempt, ..)| *attempt))),
        ),
        (
            "step",
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|(_, step, _)| *step))),
        ),
        (
            "extra_json",
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|(.., extra)| extra.to_string()),
            )),
        ),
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

/// The raw report of one attempt's rows, each row's `moe_source` as given (steps 0, 1, ...).
fn reported(sources: &[Value]) -> Value {
    let given: Vec<(i64, i64, Value)> = sources
        .iter()
        .enumerate()
        .map(|(step, source)| (1, step as i64, json!({"moe_source": source})))
        .collect();
    report_of(&given)
}

fn report_of(given: &[(i64, i64, Value)]) -> Value {
    let detectors = judge(0, &[rows(given)], &Arc::<Thresholds>::default()).unwrap();
    report("run", 0, &detectors, 0)
}

#[test]
fn a8_only_objects_and_only_form_and_point_are_kept() {
    // The case the author named: an extra key dropped, a string dropped, an empty object kept.
    let found = reported(&[json!({"r0": {"form": "scores", "extra": 123}, "r1": "bad", "r2": {}})]);
    assert_eq!(
        found["moe_source"],
        json!({"r0": {"form": "scores"}, "r2": {}}),
        "{found}"
    );
}

#[test]
fn a8_the_first_object_wins_and_a_non_object_does_not_hold_the_router() {
    let found = reported(&[
        json!({"r1": "bad"}),
        json!({"r1": {"form": "f", "point": "dispatched", "x": 1}}),
        json!({"r1": {"form": "g", "point": "requested"}}),
    ]);
    assert_eq!(
        found["moe_source"],
        json!({"r1": {"form": "f", "point": "dispatched"}}),
        "{found}"
    );
}

#[test]
fn a8_an_empty_object_first_still_wins_over_a_later_full_one() {
    let found = reported(&[json!({"r1": {}}), json!({"r1": {"form": "f", "point": "dispatched"}})]);
    assert_eq!(found["moe_source"], json!({"r1": {}}), "{found}");
}

#[test]
fn a8_nothing_kept_leaves_the_key_out_of_the_report() {
    let found = reported(&[json!({"r1": 5, "r2": "bad", "r3": [1], "r4": null}), json!("not a map")]);
    let report = found.as_object().unwrap();
    assert!(!report.contains_key("moe_source"), "{found}");
}

#[test]
fn a8_a_superseded_row_does_not_name_the_router() {
    // Attempt 1 reaches step 3; attempt 2 resumes at step 1, so attempt 1's step 2 does not count.
    let found = report_of(&[
        (1, 0, json!({"moe_source": {"r1": "bad"}})),
        (1, 2, json!({"moe_source": {"r1": {"form": "a", "point": "requested"}}})),
        (1, 3, json!({})),
        (
            2,
            1,
            json!({"moe_source": {"r1": {"form": "b", "point": "dispatched", "y": 2}}}),
        ),
        (2, 2, json!({})),
    ]);
    assert_eq!(
        found["moe_source"],
        json!({"r1": {"form": "b", "point": "dispatched"}}),
        "{found}"
    );
}

#[test]
fn a8_a_well_formed_source_is_kept_as_written() {
    let source = json!({"router.0": {"form": "scores", "point": "unknown"}, "router.1": {"form": "indices", "point": "dispatched"}});
    let found = reported(&[
        source.clone(),
        json!({"router.0": {"form": "other", "point": "requested"}}),
    ]);
    assert_eq!(found["moe_source"], source, "{found}");
}

// --- wave AG, section 8: a router recorded with no tokens -----------------------------------------

mod moe_routing {
    //! Lane D of wave AF (Nov 21, 2026): section 8 of `WAVE_AF_CONTRACT.md` (wave AG), a router recorded
    //! with no tokens.

    use std::sync::Arc;

    use serde_json::{json, Value};

    use super::super::test_support::stored;
    use super::super::{RankDetectors, Thresholds};

    fn record(step: i64, a: [i64; 4], b: [i64; 4]) -> Value {
        json!({"attempt": 1, "step": step, "moe": {"blocks.1.router": b, "blocks.0.router": a},
               "moe_top_k": {"blocks.0.router": 2, "blocks.1.router": 2}})
    }

    fn entry(detectors: &RankDetectors) -> Option<Value> {
        detectors
            .not_checked()
            .into_iter()
            .find(|item| item["check"] == "moe_routing")
    }

    /// On a live rank the judgement is made on what has arrived: the entry is there while a router
    /// the rows name has had only zeros, names only the routers not read, sorted by name, and goes at
    /// a router's first tokens. While no router was read the two MoE kinds are `unavailable` with the
    /// entry's check and reason; once one is, they are judged (`checked`) and the entry names the rest.
    #[test]
    fn the_entry_is_there_while_a_router_had_only_zeros_and_goes_at_its_first_tokens() {
        let thresholds = Arc::new(Thresholds::default());
        let mut live = RankDetectors::new(&thresholds);
        live.append(1, &stored(&[record(0, [0; 4], [0; 4]), record(1, [0; 4], [0; 4])]));
        let reason = "router blocks.0.router recorded no tokens on any step: its routing was not read; \
                      router blocks.1.router recorded no tokens on any step: its routing was not read";
        assert_eq!(
            entry(&live),
            Some(
                json!({"check": "moe_routing", "kinds": ["moe_imbalance", "starved_experts"],
                        "routers": ["blocks.0.router", "blocks.1.router"], "reason": reason})
            )
        );
        let kinds = live.kind_checks();
        for kind in ["moe_imbalance", "starved_experts"] {
            assert_eq!(
                (&kinds[kind]["value"], &kinds[kind]["check"], &kinds[kind]["reason"]),
                (&json!("unavailable"), &json!("moe_routing"), &json!(reason)),
                "{kind}"
            );
        }
        // blocks.1.router routes tokens: the kinds are judged, and the entry names blocks.0.router.
        live.append(1, &stored(&[record(2, [0; 4], [5, 3, 2, 6])]));
        let only = "router blocks.0.router recorded no tokens on any step: its routing was not read";
        assert_eq!(entry(&live).unwrap()["routers"], json!(["blocks.0.router"]));
        assert_eq!(entry(&live).unwrap()["reason"], only);
        let kinds = live.kind_checks();
        assert_eq!(
            (&kinds["moe_imbalance"]["value"], &kinds["starved_experts"]["value"]),
            (&json!("checked"), &json!("checked"))
        );
        // Then blocks.0.router too: no entry.
        live.append(1, &stored(&[record(3, [4, 4, 4, 4], [5, 3, 2, 6])]));
        assert_eq!(entry(&live), None);
        // Its place: right after the refused routers' entry, before `update_size` (Python's order);
        // here with neither, after the system entries.
        let mut again = RankDetectors::new(&thresholds);
        again.append(1, &stored(&[record(0, [0; 4], [0; 4])]));
        let checks: Vec<Value> = again.not_checked().iter().map(|item| item["check"].clone()).collect();
        assert_eq!(checks.last(), Some(&json!("moe_routing")), "{checks:?}");
    }
}
