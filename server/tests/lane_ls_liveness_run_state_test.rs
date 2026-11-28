//! The liveness seam of wave AS: the server's `liveness_not_checked` reason held to the cases it shares
//! with the SDK (`sdk/tests/fixtures/ranks_unknown/cases.json`, its `liveness_not_checked` object, read
//! too by `sdk/tests/test_lane_ls_liveness_run_state.py`). A rank of a records folder whose liveness cannot
//! be judged has `liveness: "not_checked"` and `liveness_reason` in its entry, and [`run_state`] then
//! has a `degraded` reason naming `rank_silent` and `job_stalled` (WAVE_AS_CONTRACT.md section 5.4,
//! Q10 (a)). The cases hold Python's `run_state` to the shape lane FR-4 gave the server. Tests only: the
//! server's behaviour is unchanged.

use std::collections::BTreeMap;

use serde_json::{json, Value};
use tensorquill_server::watchdog::{run_state, RankReport, LISTED_RANKS};

fn document() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/ranks_unknown/cases.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// Spans `[first, last]`, both ends included, as the case file writes rank lists.
fn expand(spans: &Value) -> Vec<i64> {
    spans
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|span| span[0].as_i64().unwrap()..=span[1].as_i64().unwrap())
        .collect()
}

/// The status a case gives: each item of `ranks` written for every rank of its span, over the defaults.
fn status_of(given: &Value) -> Value {
    let mut entries: Vec<Value> = Vec::new();
    for item in given["ranks"].as_array().unwrap() {
        for rank in item["span"][0].as_i64().unwrap()..=item["span"][1].as_i64().unwrap() {
            let mut entry = json!({"rank": rank, "attempt": 1, "last_step": 19, "state": "active"});
            for (key, value) in item.as_object().unwrap() {
                if key != "span" {
                    entry[key] = value.clone();
                }
            }
            entries.push(entry);
        }
    }
    json!({
        "summary": given["summary"], "world_size": given["world_size"], "ranks": entries, "missing_ranks": [],
        "incidents": given.get("incidents").cloned().unwrap_or_else(|| json!([])),
    })
}

/// A current report of attempt 1 for each judged rank, with the checks the case gives it as not made.
fn reports_of(given: &Value) -> BTreeMap<i32, RankReport> {
    expand(&given["judged"])
        .into_iter()
        .map(|rank| {
            let not_checked = given["not_checked"][rank.to_string()]
                .as_array()
                .map(|checks| checks.iter().map(|check| check.as_str().unwrap().to_string()).collect())
                .unwrap_or_default();
            let report = RankReport {
                kinds: Vec::new(),
                not_checked,
                attempt: 1,
                last_step: Some(19),
                behind: false,
            };
            (i32::try_from(rank).unwrap(), report)
        })
        .collect()
}

fn read_by_rust(case: &Value) -> bool {
    case.get("engines")
        .is_none_or(|engines| engines.as_array().unwrap().iter().any(|engine| engine == "rust"))
}

#[test]
fn the_cap_is_the_case_file_s() {
    assert_eq!(document()["cap"], json!(LISTED_RANKS));
}

#[test]
fn the_shared_cases_give_the_written_run_state() {
    let document = document();
    let cases = document["liveness_not_checked"]["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 11);
    let mut read = 0;
    for (name, case) in cases.iter().filter(|(_, case)| read_by_rust(case)) {
        read += 1;
        let given = &case["given"];
        let state = run_state(&status_of(given), &reports_of(given), true);
        let expected = &case["expected"];
        assert_eq!(state["state"], expected["state"], "{name}: {state}");
        let codes: Vec<&Value> = state["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .map(|reason| &reason["code"])
            .collect();
        let written = if expected["codes"].is_object() {
            &expected["codes"]["rust"]
        } else {
            &expected["codes"]
        };
        assert_eq!(json!(codes), *written, "{name}: {state}");
        let found = state["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .find(|reason| reason["code"] == "liveness_not_checked");
        match expected["liveness"].as_object() {
            None => assert!(found.is_none(), "{name}: {state}"),
            Some(reason) => {
                let mut reason = Value::Object(reason.clone());
                reason["ranks"] = json!(expand(&reason["ranks"]));
                assert_eq!(found, Some(&reason), "{name}");
            }
        }
    }
    assert_eq!(read, 10, "every case but the one with no status");
}
