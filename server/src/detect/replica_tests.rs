//! The cross-rank comparison of replicas (`detect/replica.rs`), held to the replica observation contract's
//! cases in `sdk/tests/fixtures/replica/`.
//!
//! Lane Z3 of the SDK-22 wave (Nov 20, 2026): the replica observation contract's cases
//! (`sdk/tests/fixtures/replica/`), read by the server's comparison (`detect/replica.rs`).

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Builder, Int64Array, ListBuilder, MapBuilder, StringArray, StringBuilder};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};

use super::replica::{compare, record_from_json, records_from_batch, Bounds, Comparison};

const FILES: [&str; 2] = ["no_incident_cases.json", "incident_cases.json"];

/// Every case: (file, name, records, expected, tolerance).
fn cases() -> Vec<(String, String, Vec<Value>, Value, f64)> {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/replica");
    let mut out = Vec::new();
    for file in FILES {
        let text = std::fs::read_to_string(folder.join(file)).expect("the contract's cases");
        let document: Value = serde_json::from_str(&text).unwrap();
        let tolerance = document["tolerance"].as_f64().unwrap();
        for (name, body) in document["cases"].as_object().unwrap() {
            assert!(body["says"].is_string(), "{name}");
            out.push((
                file.to_string(),
                name.clone(),
                body["records"].as_array().unwrap().clone(),
                body["expected"].clone(),
                tolerance,
            ));
        }
    }
    out
}

/// What section 4a's `earlier_cases` says attribution adds to an earlier case: an empty list for
/// a case it does not name (an absent key and an empty list are the same there).
fn earlier_attribution(name: &str) -> Value {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/replica");
    let text = std::fs::read_to_string(folder.join("attribution_cases.json")).expect("section 4a's cases");
    let document: Value = serde_json::from_str(&text).unwrap();
    document["earlier_cases"]
        .get(name)
        .cloned()
        .unwrap_or_else(|| json!([]))
}

/// A result compared as section 4a says ("For the engines that build this"): everything but
/// `attribution` with the earlier file, and `attribution` with `earlier_cases`.
pub(super) fn split_attribution(mut result: Value) -> (Value, Value) {
    let attribution = result
        .as_object_mut()
        .and_then(|result| result.remove("attribution"))
        .unwrap_or_else(|| json!([]));
    (result, attribution)
}

/// Whether a result is the earlier file's, with section 4a's attribution beside it.
fn matches(got: Value, name: &str, expected: &Value) -> bool {
    let (rest, attribution) = split_attribution(got);
    &rest == expected && attribution == earlier_attribution(name)
}

/// An attempt's place in its rank's order: where it first appears in the case (contract 1's order).
pub(super) fn first_seen(records: &[Value]) -> HashMap<(i64, i64), usize> {
    let mut places = HashMap::new();
    let mut next: HashMap<i64, usize> = HashMap::new();
    for record in records {
        let key = (record["rank"].as_i64().unwrap(), record["attempt"].as_i64().unwrap());
        if let std::collections::hash_map::Entry::Vacant(slot) = places.entry(key) {
            let at = next.entry(key.0).or_default();
            slot.insert(*at);
            *at += 1;
        }
    }
    places
}

#[test]
fn every_case_of_the_contract_gives_its_expected_result() {
    let all = cases();
    assert_eq!(all.len(), 39, "the contract has 39 cases");
    let mut wrong = Vec::new();
    for (file, name, records, expected, tolerance) in &all {
        let got = compare(records, *tolerance);
        if !matches(got.clone(), name, expected) {
            let attribution = earlier_attribution(name);
            wrong.push(format!(
                "{file}:{name}\n  got      {got}\n  expected {expected}\n  with attribution {attribution}"
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of 39 cases differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The server's records arrive in any order across ranks; a rank's attempts keep their place in
/// its order. Each case is fed in several orders, with the server's default bounds, and must give
/// the same result.
#[test]
fn every_case_gives_its_result_in_any_order_of_arrival() {
    for (file, name, records, expected, tolerance) in cases() {
        let places = first_seen(&records);
        let place = |rank: i64, attempt: i64| places.get(&(rank, attempt)).copied();
        let n = records.len();
        let mut orders: Vec<Vec<usize>> = vec![(0..n).collect(), (0..n).rev().collect()];
        orders.extend((1..n).map(|shift| (0..n).map(|at| (at + shift) % n).collect()));
        let mut by_rank: Vec<usize> = (0..n).collect();
        by_rank.sort_by_key(|at| std::cmp::Reverse(records[*at]["rank"].as_i64()));
        orders.push(by_rank);
        for order in orders {
            let mut comparison = Comparison::new(tolerance, Bounds::default());
            for at in &order {
                comparison.insert(record_from_json(&records[*at], tolerance).unwrap(), &place);
            }
            assert!(
                matches(comparison.result(), &name, &expected),
                "{file}:{name} in the order {order:?}: {}",
                comparison.result()
            );
        }
    }
}

/// One rank's records as a batch in the shape the server stores (`flight.py`'s `record_to_row`):
/// `replica_spread` in its map column, `replica` and `replica_spread_scope` in `extra_json`.
pub(super) fn batch(records: &[&Value]) -> RecordBatch {
    let steps = Int64Array::from(records.iter().map(|r| r["step"].as_i64()).collect::<Vec<_>>());
    let attempts = Int64Array::from(records.iter().map(|r| r["attempt"].as_i64()).collect::<Vec<_>>());
    let mut spreads = MapBuilder::new(None, StringBuilder::new(), ListBuilder::new(Float64Builder::new()));
    let mut extra = Vec::new();
    for record in records {
        let mut extra_keys = serde_json::Map::new();
        for key in ["replica", "replica_spread_scope"] {
            if let Some(value) = record.get(key) {
                extra_keys.insert(key.into(), value.clone());
            }
        }
        match record.get("replica_spread").and_then(Value::as_object) {
            Some(table) => {
                for (name, values) in table {
                    spreads.keys().append_value(name);
                    for value in values.as_array().unwrap() {
                        spreads.values().values().append_value(value.as_f64().unwrap());
                    }
                    spreads.values().append(true);
                }
                spreads.append(true).unwrap();
            }
            None => spreads.append(false).unwrap(),
        }
        extra.push((!extra_keys.is_empty()).then(|| Value::Object(extra_keys).to_string()));
    }
    let spreads = spreads.finish();
    RecordBatch::try_from_iter(vec![
        ("step", Arc::new(steps) as ArrayRef),
        ("attempt", Arc::new(attempts) as ArrayRef),
        ("replica_spread", Arc::new(spreads) as ArrayRef),
        ("extra_json", Arc::new(StringArray::from(extra)) as ArrayRef),
    ])
    .unwrap()
}

/// The same cases read from stored batches, one batch per rank and attempt, ranks in turn.
#[test]
fn every_case_gives_its_result_from_stored_batches() {
    for (file, name, records, expected, tolerance) in cases() {
        let places = first_seen(&records);
        let place = |rank: i64, attempt: i64| places.get(&(rank, attempt)).copied();
        let mut comparison = Comparison::new(tolerance, Bounds::default());
        let mut parts: Vec<((i64, i64), Vec<&Value>)> = Vec::new();
        for record in &records {
            let key = (record["rank"].as_i64().unwrap(), record["attempt"].as_i64().unwrap());
            match parts.iter_mut().find(|(held, _)| *held == key) {
                Some((_, rows)) => rows.push(record),
                None => parts.push((key, vec![record])),
            }
        }
        for ((rank, _), rows) in &parts {
            for record in records_from_batch(&batch(rows), *rank, tolerance) {
                comparison.insert(record, &place);
            }
        }
        assert!(
            matches(comparison.result(), &name, &expected),
            "{file}:{name}: {}",
            comparison.result()
        );
    }
}

fn record(rank: i64, step: i64, w: f64, group: &[i64]) -> Value {
    json!({"run_id": "r1", "rank": rank, "attempt": 1_795_000_000_000_i64 + rank, "step": step,
        "replica": {"v": 1, "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": group, "device": "cuda",
            "projection": "name-v1", "signature": "fold64-v1",
            "params": {"w": {"shape": [8, 4], "dtype": "float32", "fp": [w, 1.0, 0.5], "sig": "7"}}}})
}

fn feed(comparison: &mut Comparison, records: &[Value]) {
    for record in records {
        comparison.insert(record_from_json(record, comparison.tolerance()).unwrap(), &|_, _| {
            Some(0)
        });
    }
}

/// Unfinished cells past the byte bound are let go: they stay `insufficient`, a rank that reports
/// for them later is counted and not compared, and nothing of them reads as `complete`.
#[test]
fn an_unfinished_step_past_the_byte_bound_stays_insufficient_and_says_so() {
    let one = record(0, 99, 3.5, &[0, 1]);
    let size = one["replica"].to_string().len();
    let bounds = Bounds {
        held_bytes: size * 2,
        ..Bounds::default()
    };
    let mut comparison = Comparison::new(1e-6, bounds);
    feed(
        &mut comparison,
        &[record(0, 99, 3.5, &[0, 1]), record(0, 199, 3.5, &[0, 1])],
    );
    assert_eq!(comparison.held_bytes(), size * 2);
    feed(&mut comparison, &[record(0, 299, 3.5, &[0, 1])]);
    assert!(comparison.held_bytes() <= size * 2);
    // Rank 1 arrives for all three; step 99 was let go, so only 199 and 299 are compared.
    feed(
        &mut comparison,
        &[
            record(1, 99, 3.6, &[0, 1]),
            record(1, 199, 3.6, &[0, 1]),
            record(1, 299, 3.5, &[0, 1]),
        ],
    );
    let result = comparison.result();
    let steps = result["steps"].as_array().unwrap();
    assert_eq!(steps[0]["step"], 99);
    assert_eq!(steps[0]["coverage"], "insufficient");
    assert_eq!(steps[0]["missing"], json!([1]));
    assert_eq!(
        (steps[1]["coverage"].clone(), steps[1]["fingerprints"].clone()),
        (json!("complete"), json!("drift"))
    );
    assert_eq!(steps[2]["fingerprints"], "agree");
    assert_eq!(
        result["omitted"]["frozen"],
        json!([{"launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "step": 99, "why": "held_bytes", "rows_not_compared": 1}])
    );
    let raised: Vec<i64> = result["replica_drift"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["step"].as_i64().unwrap())
        .collect();
    assert_eq!(raised, vec![199]);
    // Judged observations are let go too, once the bound needs the room; nothing is held past it.
    assert!(comparison.held_bytes() <= size * 2);
}

/// Steps past the listing bound are forgotten, least recently touched first; their incidents stay.
#[test]
fn steps_past_the_listing_bound_are_counted_and_their_incidents_kept() {
    let bounds = Bounds {
        listed_steps: 2,
        kept_incidents: 1,
        ..Bounds::default()
    };
    let mut comparison = Comparison::new(1e-6, bounds);
    for step in [99, 199, 299, 399] {
        feed(
            &mut comparison,
            &[record(0, step, 3.5, &[0, 1]), record(1, step, 3.6, &[0, 1])],
        );
    }
    let result = comparison.result();
    let listed: Vec<i64> = result["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["step"].as_i64().unwrap())
        .collect();
    assert_eq!(listed, vec![299, 399]);
    let raised: Vec<i64> = result["replica_drift"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["step"].as_i64().unwrap())
        .collect();
    assert_eq!(raised, vec![99, 299, 399]);
    assert_eq!(result["omitted"], json!({"steps": 2, "replica_drift": 1}));
}

/// A restart takes up what was written: the same result, no verdict or incident lost. A rank that
/// reports after it for a cell left `insufficient` is counted, not compared; a new launch is judged.
#[test]
fn a_restart_keeps_every_verdict_written_before_it() {
    for (file, name, records, expected, tolerance) in cases() {
        // What the server writes: the earlier file's result with section 4a's attribution beside it.
        let mut expected = expected;
        let attribution = earlier_attribution(&name);
        if !attribution.as_array().unwrap().is_empty() {
            expected["attribution"] = attribution;
        }
        let mut written = json!({"v": 1, "tolerance": tolerance});
        written
            .as_object_mut()
            .unwrap()
            .extend(expected.as_object().unwrap().clone());
        let mut restored = Comparison::new(tolerance, Bounds::default());
        restored.restore(&written);
        assert_eq!(restored.result(), expected, "{file}:{name}");
        let _ = records;
    }
    let mut before = Comparison::new(1e-6, Bounds::default());
    feed(
        &mut before,
        &[
            record(0, 99, 3.5, &[0, 1]),
            record(0, 199, 3.5, &[0, 1]),
            record(1, 199, 3.6, &[0, 1]),
        ],
    );
    let written = before.status_object();
    let mut after = Comparison::new(1e-6, Bounds::default());
    after.restore(&written);
    assert_eq!(after.status_object(), written);
    let mut late = record(1, 99, 3.6, &[0, 1]);
    feed(&mut after, &[late.clone()]);
    let mut other = record(0, 99, 3.5, &[0, 1]);
    other["replica"]["launch"] = json!("b09d7e6f5a4c4b3a8f2e1d0c9b8a7f65");
    late["replica"]["launch"] = json!("b09d7e6f5a4c4b3a8f2e1d0c9b8a7f65");
    feed(&mut after, &[other, late]);
    let result = after.result();
    let at_99: Vec<&Value> = result["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["step"] == 99)
        .collect();
    assert_eq!(at_99[0]["coverage"], "insufficient", "{result}");
    assert_eq!(at_99[1]["launch"], "b09d7e6f5a4c4b3a8f2e1d0c9b8a7f65");
    assert_eq!(at_99[1]["fingerprints"], "drift");
    assert_eq!(
        result["omitted"]["frozen"],
        json!([{"launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "step": 99, "why": "restart", "rows_not_compared": 1}])
    );
    assert_eq!(result["replica_drift"].as_array().unwrap().len(), 2);
}

/// A non-finite fingerprint written as a string reads as not finite; an unknown string too.
#[test]
fn a_fingerprint_written_as_a_string_is_read() {
    let mut a = record(0, 99, 3.5, &[0, 1]);
    let mut b = record(1, 99, 3.5, &[0, 1]);
    a["replica"]["params"]["w"]["fp"] = json!([3.5, "inf", 0.5]);
    b["replica"]["params"]["w"]["fp"] = json!([3.5, "1.0", 0.5]);
    let result = compare(&[a, b], 1e-6);
    assert_eq!(result["steps"][0]["fingerprints"], "drift");
}

/// The server's run state counts a drift raised from observations, once each; one raised from a
/// gathered spread is counted from the rank's own report, as before, and not again.
#[test]
fn the_run_state_counts_a_drift_raised_from_observations() {
    let reports = std::collections::BTreeMap::new();
    let mut status = json!({"summary": "active", "server_running": true, "ranks": [], "incidents": [],
        "replica": {"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [
            {"step": 99, "parameters": ["w"], "source": "replica", "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": [0, 1]},
            {"step": 99, "parameters": ["w"], "source": "replica_spread"}]}});
    let state = crate::watchdog::run_state(&status, &reports, true);
    assert_eq!(state["state"], "unhealthy");
    assert_eq!(state["reasons"][0]["kinds"], json!(["replica_drift"]));
    assert_eq!(state["reasons"][0]["detail"], "1 incident listed: replica_drift");
    status["replica"]["replica_drift"] = json!([{"step": 99, "parameters": ["w"], "source": "replica_spread"}]);
    let state = crate::watchdog::run_state(&status, &reports, true);
    assert!(
        state["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["code"] != "incidents"),
        "{state}"
    );
}

/// A late rank's backlog for steps no longer listed is counted, not listed again: it cannot bring
/// an old step back as `insufficient` (naming ranks that did report) or push a recent step out.
#[test]
fn a_backlog_for_a_forgotten_step_is_counted_not_listed() {
    let bounds = Bounds {
        listed_steps: 2,
        ..Bounds::default()
    };
    let mut comparison = Comparison::new(1e-6, bounds);
    for step in [99, 199, 299, 399, 499] {
        feed(&mut comparison, &[record(0, step, 3.5, &[0, 1])]);
    }
    feed(
        &mut comparison,
        &[record(1, 99, 3.5, &[0, 1]), record(1, 199, 3.5, &[0, 1])],
    );
    let result = comparison.result();
    let listed: Vec<i64> = result["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["step"].as_i64().unwrap())
        .collect();
    assert_eq!(listed, vec![399, 499], "{result}");
    assert_eq!(result["omitted"], json!({"steps": 3, "late_rows": 2}));
    feed(
        &mut comparison,
        &[record(1, 399, 3.5, &[0, 1]), record(1, 499, 3.6, &[0, 1])],
    );
    let result = comparison.result();
    assert_eq!(result["steps"][0]["fingerprints"], "agree");
    assert_eq!(result["steps"][1]["fingerprints"], "drift");
    // A new launch at a forgotten step number is a new cell, judged as any other.
    let mut new = record(0, 99, 3.5, &[0, 1]);
    new["replica"]["launch"] = json!("b09d7e6f5a4c4b3a8f2e1d0c9b8a7f65");
    feed(&mut comparison, &[new]);
    assert_eq!(
        comparison.result()["steps"][0]["launch"],
        "b09d7e6f5a4c4b3a8f2e1d0c9b8a7f65"
    );
}

/// What the `replica` object weighs at the listing bound: 256 steps, 290 parameters (as one recorded
/// capture names), 8 ranks; clean, and the worst case where every parameter drifts and differs and
/// every record also holds a gathered spread of every parameter.
/// `cargo test --lib size_at_the_bounds -- --ignored --nocapture`
#[test]
#[ignore = "a measurement, not a check"]
fn size_at_the_bounds() {
    let observation = |rank: i64, step: i64, drift: bool| {
        let params: serde_json::Map<String, Value> = (0..290)
            .map(|at| {
                let norm = if drift && rank == 1 { 3.6 } else { 3.5 };
                let sig = if drift && rank == 1 {
                    "1"
                } else {
                    "-4611686018427387904"
                };
                (
                    format!("model.layers.{at}.mlp.down_proj.weight"),
                    json!({"shape": [4096, 11008], "dtype": "bfloat16", "fp": [norm, -1.25, 0.75], "sig": sig}),
                )
            })
            .collect();
        let mut record = json!({"run_id": "r1", "rank": rank, "attempt": 1_795_000_000_000_i64 + rank, "step": step,
            "replica": {"v": 1, "launch": "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47", "group": (0..8).collect::<Vec<i64>>(),
                "device": "cuda", "projection": "name-v1", "signature": "fold64-v1", "params": params}});
        if drift {
            let table: serde_json::Map<String, Value> = (0..290)
                .map(|at| {
                    (
                        format!("model.layers.{at}.mlp.down_proj.weight"),
                        json!([0.01, 0.01, 0.01]),
                    )
                })
                .collect();
            record["replica_spread"] = json!(table);
        }
        record
    };
    eprintln!(
        "one observation: {} bytes of JSON",
        observation(0, 99, false)["replica"].to_string().len()
    );
    for drift in [false, true] {
        let mut comparison = Comparison::new(1e-6, Bounds::default());
        for step in 0..300 {
            let records: Vec<Value> = (0..8).map(|rank| observation(rank, 99 + 100 * step, drift)).collect();
            feed(&mut comparison, &records);
        }
        let text = comparison.status_object().to_string();
        eprintln!(
            "drift on every parameter: {drift}: replica object {} bytes, {} steps listed, observation JSON held {} bytes",
            text.len(),
            comparison.result()["steps"].as_array().unwrap().len(),
            comparison.held_bytes()
        );
    }
}

// --- which rank a drift is attributed to (D1) ---------------------------------------------------

mod attribution {
    //! Lane AB2 of wave AB (Nov 20, 2026): the server's side of `REPLICA_OBSERVATION_CONTRACT.md`,
    //! section 4a (D1, which rank a replica drift is attributed to; cases in
    //! `sdk/tests/fixtures/replica/attribution_cases.json`).

    use serde_json::{json, Value};

    use super::{batch, first_seen, split_attribution};
    use crate::detect::replica::{compare, record_from_json, records_from_batch, Bounds, Comparison};

    fn attribution_document() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../sdk/tests/fixtures/replica/attribution_cases.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("section 4a's cases")).unwrap()
    }

    /// Every case of section 4a: (name, records, expected, tolerance).
    fn attribution_cases() -> Vec<(String, Vec<Value>, Value, f64)> {
        let document = attribution_document();
        let tolerance = document["tolerance"].as_f64().unwrap();
        document["cases"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, body)| {
                assert!(body["says"].is_string(), "{name}");
                (
                    name.clone(),
                    body["records"].as_array().unwrap().clone(),
                    body["expected"].clone(),
                    tolerance,
                )
            })
            .collect()
    }

    /// The coverage of each step entry, apart from what was compared (`_coverage` in
    /// `test_replica_attribution_contract.py`).
    fn coverage(result: &Value) -> Value {
        let keys = ["step", "launch", "group", "coverage", "missing", "why", "ranks"];
        let entries: Vec<Value> = result["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| {
                let kept: serde_json::Map<String, Value> = keys
                    .iter()
                    .filter_map(|key| entry.get(*key).map(|value| (key.to_string(), value.clone())))
                    .collect();
                Value::Object(kept)
            })
            .collect();
        json!(entries)
    }

    /// The three expectations of a case, each checked apart: coverage, attribution and the number of
    /// incidents. None when all three hold, else what differs.
    fn differs(result: &Value, expected: &Value) -> Option<String> {
        let mut wrong = Vec::new();
        if coverage(result) != expected["coverage"] {
            wrong.push(format!(
                "coverage {} expected {}",
                coverage(result),
                expected["coverage"]
            ));
        }
        let (_, attribution) = split_attribution(result.clone());
        if attribution != expected["attribution"] {
            wrong.push(format!(
                "attribution {attribution} expected {}",
                expected["attribution"]
            ));
        }
        let incidents = result["replica_drift"].as_array().unwrap().len();
        if json!(incidents) != expected["incidents"] {
            wrong.push(format!("incidents {incidents} expected {}", expected["incidents"]));
        }
        (!wrong.is_empty()).then(|| wrong.join("\n    "))
    }

    /// Every case `earlier_cases` names is one of the 39 earlier cases, so none is left uncompared by a
    /// misspelt name, and each named one has an entry.
    #[test]
    fn every_earlier_case_named_exists() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/replica");
        let mut earlier = std::collections::BTreeSet::new();
        for file in ["no_incident_cases.json", "incident_cases.json"] {
            let document: Value = serde_json::from_str(&std::fs::read_to_string(folder.join(file)).unwrap()).unwrap();
            earlier.extend(document["cases"].as_object().unwrap().keys().cloned());
        }
        assert_eq!(earlier.len(), 39);
        let named = attribution_document()["earlier_cases"].as_object().unwrap().clone();
        assert_eq!(named.len(), 14);
        for (name, entries) in named {
            assert!(earlier.contains(&name), "{name}");
            assert!(!entries.as_array().unwrap().is_empty(), "{name}");
        }
    }

    /// A list present only when it has an entry: a result with no difference is spelled as before.
    #[test]
    fn a_result_with_no_difference_has_no_attribution_key() {
        for (name, records, expected, tolerance) in attribution_cases() {
            let result = compare(&records, tolerance);
            let empty = expected["attribution"].as_array().unwrap().is_empty();
            assert_eq!(result.get("attribution").is_none(), empty, "{name}: {result}");
        }
    }

    /// The server's rows arrive in any order across ranks; each case gives the same three answers, in
    /// the order given too, and each order's result is what `compare` gives on the finished list.
    #[test]
    fn every_attribution_case_holds_in_any_order_of_arrival() {
        let all = attribution_cases();
        assert_eq!(all.len(), 27, "section 4a has 27 cases");
        for (name, records, expected, tolerance) in all {
            let places = first_seen(&records);
            let place = |rank: i64, attempt: i64| places.get(&(rank, attempt)).copied();
            let n = records.len();
            let mut orders: Vec<Vec<usize>> = vec![(0..n).collect(), (0..n).rev().collect()];
            orders.extend((1..n).map(|shift| (0..n).map(|at| (at + shift) % n).collect()));
            for order in orders {
                let mut comparison = Comparison::new(tolerance, Bounds::default());
                for at in &order {
                    comparison.insert(record_from_json(&records[*at], tolerance).unwrap(), &place);
                }
                let result = comparison.result();
                assert_eq!(differs(&result, &expected), None, "{name} in the order {order:?}");
                // And exactly what a reader of the finished list says.
                assert_eq!(result, compare(&records, tolerance), "{name} in the order {order:?}");
            }
        }
    }

    /// The same cases read from stored batches, one batch per rank and attempt.
    #[test]
    fn every_attribution_case_holds_from_stored_batches() {
        for (name, records, expected, tolerance) in attribution_cases() {
            let places = first_seen(&records);
            let place = |rank: i64, attempt: i64| places.get(&(rank, attempt)).copied();
            let mut comparison = Comparison::new(tolerance, Bounds::default());
            let mut parts: Vec<((i64, i64), Vec<&Value>)> = Vec::new();
            for record in &records {
                let key = (record["rank"].as_i64().unwrap(), record["attempt"].as_i64().unwrap());
                match parts.iter_mut().find(|(held, _)| *held == key) {
                    Some((_, rows)) => rows.push(record),
                    None => parts.push((key, vec![record])),
                }
            }
            for ((rank, _), rows) in &parts {
                for record in records_from_batch(&batch(rows), *rank, tolerance) {
                    comparison.insert(record, &place);
                }
            }
            assert_eq!(differs(&comparison.result(), &expected), None, "{name}");
        }
    }

    /// `attribution` survives a restart: taken up from the object written, every entry stays.
    #[test]
    fn attribution_survives_a_restore_from_the_written_object() {
        for (name, records, _, tolerance) in attribution_cases() {
            let mut before = Comparison::new(tolerance, Bounds::default());
            let places = first_seen(&records);
            for record in &records {
                before.insert(record_from_json(record, tolerance).unwrap(), &|rank, attempt| {
                    places.get(&(rank, attempt)).copied()
                });
            }
            let written = before.status_object();
            let mut after = Comparison::new(tolerance, Bounds::default());
            after.restore(&written);
            assert_eq!(after.status_object(), written, "{name}");
            // Through the text the server writes, too.
            let text: Value = serde_json::from_str(&written.to_string()).unwrap();
            let mut again = Comparison::new(tolerance, Bounds::default());
            again.restore(&text);
            assert_eq!(again.status_object(), written, "{name}");
        }
    }

    const LAUNCH: &str = "2f6c1a9e4b7d4c1e9a3f6b8d0e1c2a47";

    fn observation(rank: i64, attempt: i64, step: i64, w: f64) -> Value {
        json!({"run_id": "r1", "rank": rank, "attempt": attempt, "step": step,
        "replica": {"v": 1, "launch": LAUNCH, "group": [0, 1, 2], "device": "cuda",
            "projection": "name-v1", "signature": "fold64-v1",
            "params": {"w": {"shape": [8, 4], "dtype": "float32", "fp": [w, 1.0, 0.5],
                "sig": if w == 3.5 { "7" } else { "8" }}}}})
    }

    fn rank_1_named(step: i64) -> Value {
        json!([
            {"step": step, "launch": LAUNCH, "group": [0, 1, 2], "parameter": "w", "by": "fingerprints",
                "verdict": "attributed", "outliers": [1]},
            {"step": step, "launch": LAUNCH, "group": [0, 1, 2], "parameter": "w", "by": "signatures",
                "verdict": "attributed", "outliers": [1]},
        ])
    }

    /// The cell's verdict is kept once its observations are let go for the byte bound; its
    /// attribution is kept with it, so a step judged again (a gathered spread arriving) still names it.
    #[test]
    fn attribution_is_kept_when_the_observations_are_let_go() {
        let size = observation(0, 10, 99, 3.5)["replica"].to_string().len();
        let bounds = Bounds {
            held_bytes: size * 3,
            ..Bounds::default()
        };
        let mut comparison = Comparison::new(1e-6, bounds);
        let place = |_: i64, _: i64| Some(0);
        for record in [
            observation(0, 10, 99, 3.5),
            observation(1, 11, 99, 3.6),
            observation(2, 12, 99, 3.5),
        ] {
            comparison.insert(record_from_json(&record, 1e-6).unwrap(), &place);
        }
        assert_eq!(comparison.result()["attribution"], rank_1_named(99));
        // A row of another step needs the room: the judged cell's observations go first.
        comparison.insert(record_from_json(&observation(0, 10, 199, 3.5), 1e-6).unwrap(), &place);
        assert_eq!(comparison.held_bytes(), size);
        let spread = json!({"rank": 0, "attempt": 10, "step": 99, "replica_spread": {"v": [0.0]}});
        comparison.insert(record_from_json(&spread, 1e-6).unwrap(), &place);
        let result = comparison.result();
        assert_eq!(result["attribution"], rank_1_named(99), "{result}");
        assert_eq!(result.get("omitted"), None, "{result}");
    }

    /// A launch and step frozen because an earlier attempt's backlog arrived after the others'
    /// observations were let go (`re_pair`) keeps the attribution it had, as it keeps its entries.
    #[test]
    fn a_frozen_launch_and_step_keeps_its_attribution() {
        let size = observation(0, 10, 99, 3.5)["replica"].to_string().len();
        let bounds = Bounds {
            held_bytes: size * 3,
            ..Bounds::default()
        };
        let mut comparison = Comparison::new(1e-6, bounds);
        // Rank 1's attempt 5 comes before its attempt 11 in its order.
        let place = |rank: i64, attempt: i64| Some(if rank == 1 && attempt == 11 { 1 } else { 0 });
        for record in [
            observation(0, 10, 99, 3.5),
            observation(1, 11, 99, 3.6),
            observation(2, 12, 99, 3.5),
            observation(0, 10, 199, 3.5),
        ] {
            comparison.insert(record_from_json(&record, 1e-6).unwrap(), &place);
        }
        comparison.insert(record_from_json(&observation(1, 5, 99, 3.5), 1e-6).unwrap(), &place);
        let result = comparison.result();
        assert_eq!(result["omitted"]["frozen"][0]["why"], "re_pair", "{result}");
        assert_eq!(result["attribution"], rank_1_named(99), "{result}");
    }

    /// A step past the listing bound is forgotten with its attribution: the incidents are kept, as
    /// before, and `omitted` counts the step as before.
    #[test]
    fn a_forgotten_step_takes_its_attribution_with_it() {
        let bounds = Bounds {
            listed_steps: 1,
            ..Bounds::default()
        };
        let mut comparison = Comparison::new(1e-6, bounds);
        let place = |_: i64, _: i64| Some(0);
        for step in [99, 199] {
            for (rank, w) in [(0, 3.5), (1, 3.6), (2, 3.5)] {
                comparison.insert(
                    record_from_json(&observation(rank, 10 + rank, step, w), 1e-6).unwrap(),
                    &place,
                );
            }
        }
        let result = comparison.result();
        assert_eq!(result["attribution"], rank_1_named(199), "{result}");
        assert_eq!(result["replica_drift"].as_array().unwrap().len(), 2);
        assert_eq!(result["omitted"], json!({"steps": 1}));
        // Taken up after a restart, the same.
        let mut after = Comparison::new(1e-6, bounds);
        after.restore(&comparison.status_object());
        assert_eq!(after.result(), result);
    }

    /// The listing bound counts the attribution entries in a step's bytes.
    #[test]
    fn the_listed_bytes_count_the_attribution() {
        let mut plain = Comparison::new(1e-6, Bounds::default());
        let place = |_: i64, _: i64| Some(0);
        for (rank, w) in [(0, 3.5), (1, 3.6), (2, 3.5)] {
            plain.insert(
                record_from_json(&observation(rank, 10 + rank, 99, w), 1e-6).unwrap(),
                &place,
            );
        }
        let result = plain.result();
        let entries: usize = ["steps", "replica_drift"]
            .iter()
            .flat_map(|key| result[*key].as_array().unwrap().iter())
            .map(|item| item.to_string().len() + 1)
            .sum();
        // A bound that holds the entries and incidents but not the attribution beside them forgets
        // the older of two such steps.
        let bounds = Bounds {
            listed_bytes: 2 * entries + 1,
            ..Bounds::default()
        };
        let mut bounded = Comparison::new(1e-6, bounds);
        for step in [99, 199] {
            for (rank, w) in [(0, 3.5), (1, 3.6), (2, 3.5)] {
                bounded.insert(
                    record_from_json(&observation(rank, 10 + rank, step, w), 1e-6).unwrap(),
                    &place,
                );
            }
        }
        assert_eq!(bounded.result()["omitted"]["steps"], 1, "{}", bounded.result());
    }
}

// --- WAVE_AF_CONTRACT.md section 6: the cross-rank state's maps ------------------------------------

mod replica_maps {
    //! Lane D of wave AF (Nov 21, 2026): section 6 of `WAVE_AF_CONTRACT.md` (RS-05), the cross-rank
    //! state's maps that nothing pruned.

    use serde_json::{json, Value};

    use super::super::replica::{record_from_json, Bounds, Comparison};

    const LAUNCH: &str = "L";
    const LISTED: usize = 8;
    const STEPS: i64 = 400;

    fn observation(rank: i64, attempt: i64, step: i64, w: f64) -> Value {
        json!({"run_id": "r1", "rank": rank, "attempt": attempt, "step": step,
            "replica": {"v": 1, "launch": LAUNCH, "group": [0, 1, 2], "device": "cuda",
                "projection": "name-v1", "signature": "fold64-v1",
                "params": {"w": {"shape": [8, 4], "dtype": "float32", "fp": [w, 1.0, 0.5],
                    "sig": if w == 3.5 { "7" } else { "8" }}}}})
    }

    /// A long run of three ranks, `STEPS` steps, with the listing bound at `LISTED` steps: rank 1
    /// drifts every 50th step; near the end an earlier attempt of rank 1 (its backlog, first in its
    /// order) arrives for the last steps and takes the launch, so the steps it has rows at are judged
    /// again. Returns the comparison after each step.
    fn long_run(mut each: impl FnMut(i64, &Comparison)) -> Comparison {
        let bounds = Bounds {
            listed_steps: LISTED,
            ..Bounds::default()
        };
        let mut comparison = Comparison::new(1e-6, bounds);
        // Rank 1's attempt 5 comes before its attempt 11.
        let place = |rank: i64, attempt: i64| Some(if rank == 1 && attempt == 11 { 1 } else { 0 });
        for step in 0..STEPS {
            for rank in 0..3 {
                let w = if rank == 1 && step % 50 == 0 { 3.6 } else { 3.5 };
                comparison.insert(
                    record_from_json(&observation(rank, 10 + rank, step, w), 1e-6).unwrap(),
                    &place,
                );
            }
            if step >= STEPS - 4 {
                comparison.insert(record_from_json(&observation(1, 5, step, 3.5), 1e-6).unwrap(), &place);
            }
            each(step, &comparison);
        }
        comparison
    }

    /// RS-05: `rows_at` ((launch, rank) to the steps it has rows at, read only to judge again the
    /// listed steps of a launch whose owner changes) is pruned by the rule the comparison's steps are
    /// pruned by: a step forgotten past the listing bound leaves it. Its size stays within the listed
    /// steps; on the base (`1ca26d4`) it held every step of the run, one entry per launch, rank and
    /// step (1200 after 400 steps of 3 ranks; the backlog's rows are at steps rank 1 already has). `owners` and `forgotten` are not
    /// pruned (no rule to follow; the lane's notes): their sizes are asserted as they are.
    #[test]
    fn rows_at_stays_within_the_listed_steps_over_a_long_run() {
        let mut largest = 0;
        let comparison = long_run(|_, comparison| largest = largest.max(comparison.map_sizes().0));
        let (rows_at, owners, forgotten) = comparison.map_sizes();
        // At most the listed steps, for each launch and rank, and the step just being taken.
        assert!(
            largest <= (LISTED + 1) * 3 + 4,
            "rows_at held {largest} entries at most"
        );
        assert!(rows_at <= LISTED * 3 + 4, "rows_at holds {rows_at}");
        // One owner per launch and rank, whatever the length.
        assert_eq!(owners, 3);
        // One entry per step forgotten: kept for the run's length, by design (a late row is counted).
        assert_eq!(forgotten, STEPS as usize - LISTED);
    }

    /// The verdicts are the base's: the result of the same rows equals what `1ca26d4` gave, kept in
    /// `lane_af_d_replica_base.json` (written by this test on the base with `LANE_AF_D_WRITE_BASE` set).
    #[test]
    fn the_result_of_a_long_run_is_the_bases() {
        let comparison = long_run(|_, _| {});
        let result = comparison.result();
        let status = comparison.status_object();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/detect/lane_af_d_replica_base.json");
        if std::env::var_os("LANE_AF_D_WRITE_BASE").is_some() {
            std::fs::write(
                &path,
                serde_json::to_string_pretty(&json!({"result": result, "status": status})).unwrap(),
            )
            .unwrap();
        }
        let base: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(result, base["result"]);
        assert_eq!(status, base["status"]);
        // The case judges something: the drifted steps still listed, and the incidents kept.
        assert!(!result["replica_drift"].as_array().unwrap().is_empty(), "{result}");
    }
}
