//! The batch hashes of `data_json` (C16): a hash's kind is the text before its first `:`, and hashes of two
//! kinds are never compared.
//!
//! Lane V7's tests (Nov 19, 2026): one test per row of `OPEN_BUGS.md` this lane fixed in the
//! detectors, each failing on the lane's base commit (66b52d7). Here C16, the Rust reader.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};

use super::test_support::{batch, keys, usual};
use super::{detect_run, judge};

// --- C16, the Rust reader --------------------------------------------------------------------

/// The shared fixture of lane V2 (`sdk/tests/fixtures/c16-batch-hash-versions.json`, a
/// byte-identical copy of the one at V2's commit 59222b0).
const C16_FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../sdk/tests/fixtures/c16-batch-hash-versions.json"
));

/// The reason both engines give when a resume's batch hash has no earlier hash of its kind.
const C16_REASON: &str = "the batch hashes before and after the resume are of different kinds";

/// A fixture case's records as one batch per rank, in the order given (grouped by attempt).
fn c16_batches(records: &[Value]) -> std::collections::BTreeMap<i64, RecordBatch> {
    let mut by_rank: std::collections::BTreeMap<i64, Vec<&Value>> = Default::default();
    for record in records {
        by_rank
            .entry(record["rank"].as_i64().unwrap())
            .or_default()
            .push(record);
    }
    by_rank
        .into_iter()
        .map(|(rank, rows)| {
            let columns: Vec<(&str, ArrayRef)> = vec![
                (
                    "run_id",
                    Arc::new(StringArray::from_iter_values(
                        rows.iter().map(|row| row["run_id"].as_str().unwrap()),
                    )),
                ),
                (
                    "rank",
                    Arc::new(Int32Array::from_iter_values(
                        rows.iter().map(|row| row["rank"].as_i64().unwrap() as i32),
                    )),
                ),
                (
                    "attempt",
                    Arc::new(Int64Array::from_iter_values(
                        rows.iter().map(|row| row["attempt"].as_i64().unwrap()),
                    )),
                ),
                (
                    "step",
                    Arc::new(Int64Array::from_iter_values(
                        rows.iter().map(|row| row["step"].as_i64().unwrap()),
                    )),
                ),
                (
                    "data_json",
                    Arc::new(StringArray::from_iter_values(
                        rows.iter().map(|row| row["data"].to_string()),
                    )),
                ),
            ];
            (rank, batch(columns))
        })
        .collect()
}

/// C16: every case of the shared fixture gets its verdict. Hashes of two kinds are never a
/// match and never a difference; a resume between them is "not compared", in `not_checked`.
#[test]
fn c16_hashes_of_two_kinds_are_not_compared() {
    let fixture: Value = serde_json::from_str(C16_FIXTURE).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let detector = case["detector"].as_str().unwrap();
        let batches = c16_batches(case["records"].as_array().unwrap());
        let (incidents, not_checked): (Vec<Value>, Vec<Value>) = if detector == "duplicate_batches" {
            let all: Vec<RecordBatch> = batches.values().cloned().collect();
            let run = detect_run(&all, &usual()).unwrap();
            // `compared`: both ranks are listed as compared, or neither is.
            let listed = if case["compared"] == true {
                json!([0, 1])
            } else {
                json!([])
            };
            assert_eq!(run["ranks_compared"], listed, "{name}");
            (run["incidents"].as_array().unwrap().clone(), Vec::new())
        } else {
            assert_eq!(batches.len(), 1, "{name}");
            let (rank, rows) = batches.iter().next().unwrap();
            let detectors = judge(*rank as i32, std::slice::from_ref(rows), &usual()).unwrap();
            (detectors.incidents(), detectors.not_checked())
        };
        let found: Vec<&Value> = incidents.iter().filter(|i| i["kind"] == detector).collect();
        match case["incident"].as_object() {
            None => assert!(found.is_empty(), "{name}: {found:?}"),
            Some(expected) => {
                assert_eq!(found.len(), 1, "{name}: {incidents:?}");
                for (key, value) in expected {
                    let got = if key == "finding" {
                        &found[0]["changes"][0]["finding"]
                    } else {
                        &found[0][key]
                    };
                    assert_eq!(got, value, "{name}: {key} in {}", found[0]);
                }
            }
        }
        if detector == "resume_data_mismatch" {
            let skipped: Vec<&Value> = not_checked.iter().filter(|i| i["check"] == "resume_data").collect();
            if case["compared"] == false {
                assert_eq!(skipped.len(), 1, "{name}: {not_checked:?}");
                assert_eq!(skipped[0]["reason"], C16_REASON, "{name}");
                assert_eq!(skipped[0]["step"], 3, "{name}");
            } else {
                assert!(skipped.is_empty(), "{name}: {skipped:?}");
            }
        }
    }
}

/// One rank's rows as (step, batch hash or none), each drawing one batch.
fn hashed(rows: &[(i64, Option<&str>)]) -> RecordBatch {
    let steps: Vec<i64> = rows.iter().map(|(step, _)| *step).collect();
    let mut columns = keys(&steps);
    columns.push((
        "data_json",
        Arc::new(StringArray::from_iter_values(rows.iter().map(|(_, hash)| match hash {
            Some(hash) => json!({"batches": 1, "batch_hash": hash}).to_string(),
            None => json!({"batches": 1}).to_string(),
        }))),
    ));
    batch(columns)
}

/// C16, `data_stalled`: a hash of another kind than the one before it is treated exactly as a
/// missing hash, so the row after it is not compared with it either.
#[test]
fn c16_a_change_of_hash_kind_stalls_as_a_missing_hash_does() {
    let (legacy, new) = ("5330bfb822ed0aaf", "v2:cd09ce7a08834a9e");
    let stall = |at_one: Option<&str>| {
        let mut rows = vec![(0, Some(legacy)), (1, at_one)];
        rows.extend((2..7).map(|step| (step, Some(new))));
        let detectors = judge(0, &[hashed(&rows)], &usual()).unwrap();
        detectors
            .incidents()
            .into_iter()
            .find(|incident| incident["kind"] == "data_stalled")
    };
    let missing = stall(None).expect("a stall after the missing hash");
    assert_eq!((&missing["step"], &missing["through_step"]), (&json!(3), &json!(5)));
    assert_eq!(stall(Some(new)), Some(missing));
}

/// C16, `ranks_compared`: with two or more hashed ranks, a rank is listed only when another
/// rank wrote a hash of a kind it wrote too. A lone hashed rank was compared with none, and is not
/// listed (`STEP_AND_EVIDENCE_CONTRACT.md`, section 2; rewritten by lane AB2).
#[test]
fn c16_ranks_compared_lists_ranks_with_a_kind_in_common() {
    use std::collections::BTreeMap;
    let window = |hashes: &[&str]| -> BTreeMap<i64, (Option<i64>, String)> {
        hashes
            .iter()
            .enumerate()
            .map(|(step, hash)| (step as i64, (None, hash.to_string())))
            .collect()
    };
    let (a, b) = ("5330bfb822ed0aaf", "v2:cd09ce7a08834a9e");
    let ranks = BTreeMap::from([(0, window(&[a])), (1, window(&[b])), (2, window(&[]))]);
    assert_eq!(super::ranks_compared(&ranks), Vec::<i32>::new());
    let ranks = BTreeMap::from([(0, window(&[a])), (1, window(&[b])), (2, window(&[a, b]))]);
    assert_eq!(super::ranks_compared(&ranks), vec![0, 1, 2]);
    let ranks = BTreeMap::from([(0, window(&[b])), (1, window(&[a])), (3, window(&[b]))]);
    assert_eq!(super::ranks_compared(&ranks), vec![0, 3]);
    let ranks = BTreeMap::from([(0, window(&[b])), (1, window(&[b])), (2, window(&[a]))]);
    assert_eq!(super::ranks_compared(&ranks), vec![0, 1]);
    // One rank with hashes, beside one without: compared with no other rank, so not listed.
    let ranks = BTreeMap::from([(0, window(&[a])), (1, window(&[]))]);
    assert_eq!(super::ranks_compared(&ranks), Vec::<i32>::new());
    assert_eq!(super::ranks_compared(&BTreeMap::new()), Vec::<i32>::new());
}

// --- the SDK's v3 hashes (lane X4) ------------------------------------------------------------------

mod v3_hashes {
    //! Lane X4's tests (Nov 19, 2026): the Rust reader of `detect/data.rs` given the SDK's `v3:` batch
    //! hashes (C16, open part). The reader needs no change for them (a hash's kind is the text before
    //! its first `:`); these hold it to the Python reader's verdicts on the hashes the SDK now writes.

    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;
    use serde_json::{json, Value};

    use crate::detect::{detect_run, judge, Thresholds};

    /// `tensorquill.batch_hash` at lane X4's commit: `[1, 1]` (a `v2` batch the fix leaves as it
    /// was, and what the `v2` writer wrote for `[1, True]`), `[1, True]` (now `v3`), and three others.
    const OLD_MIXED: &str = "v2:bb153dc27acf9bbf";
    const NEW_MIXED: &str = "v3:a8d6c9c56c1210a5";
    const HEAD: [&str; 3] = ["v2:bb662acaf71e051a", "v2:97c1f05b13600cd6", "v2:5d4875daabc8de23"];
    const KINDS_DIFFER: &str = "the batch hashes before and after the resume are of different kinds";

    /// One rank's rows as (attempt, step, batch hash), each drawing one batch.
    fn rows(rank: i32, rows: &[(i64, i64, &str)]) -> RecordBatch {
        let columns: Vec<(&str, ArrayRef)> = vec![
            (
                "run_id",
                Arc::new(StringArray::from_iter_values(rows.iter().map(|_| "x4"))),
            ),
            (
                "rank",
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|_| rank))),
            ),
            (
                "attempt",
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
            ),
            ("step", Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1)))),
            (
                "data_json",
                Arc::new(StringArray::from_iter_values(
                    rows.iter()
                        .map(|r| json!({"batches": 1, "batch_hash": r.2}).to_string()),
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

    /// Attempt 0 draws `HEAD` and then `at_step_3`; attempt 1 resumes at step 3 and draws `[1, True]`
    /// with this writer. A `v2` hash there (the old writer's `[1, True]`) is not compared; a `v3` one is,
    /// and matches.
    #[test]
    fn c16_a_resume_across_the_mixed_batch_fix_is_not_compared_and_one_after_it_is() {
        for (at_step_3, compared) in [(OLD_MIXED, false), (NEW_MIXED, true)] {
            let batch = rows(
                0,
                &[
                    (0, 0, HEAD[0]),
                    (0, 1, HEAD[1]),
                    (0, 2, HEAD[2]),
                    (0, 3, at_step_3),
                    (1, 3, NEW_MIXED),
                ],
            );
            let detectors = judge(0, &[batch], &Arc::<Thresholds>::default()).unwrap();
            let incidents = detectors.incidents();
            assert!(
                !incidents.iter().any(|i| i["kind"] == "resume_data_mismatch"),
                "{at_step_3}: {incidents:?}"
            );
            let skipped: Vec<Value> = detectors
                .not_checked()
                .into_iter()
                .filter(|i| i["check"] == "resume_data")
                .collect();
            if compared {
                assert!(skipped.is_empty(), "{skipped:?}");
            } else {
                assert_eq!(skipped.len(), 1, "{skipped:?}");
                assert_eq!(skipped[0]["reason"], KINDS_DIFFER);
            }
        }
    }

    /// Two ranks drawing the same `v3` batches are a duplicate; a `v2` rank and a `v3` rank are not
    /// compared.
    #[test]
    fn c16_v3_hashes_are_compared_only_with_v3_hashes_across_ranks() {
        fn same(hash: &str) -> [(i64, i64, &str); 4] {
            [(0, 0, hash), (0, 1, hash), (0, 2, hash), (0, 3, hash)]
        }
        let both_v3 = [rows(0, &same(NEW_MIXED)), rows(1, &same(NEW_MIXED))];
        let run = detect_run(&both_v3, &Arc::<Thresholds>::default()).unwrap();
        assert_eq!(run["ranks_compared"], json!([0, 1]));
        assert!(run["incidents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["kind"] == "duplicate_batches"));
        let two_kinds = [rows(0, &same(OLD_MIXED)), rows(1, &same(NEW_MIXED))];
        let run = detect_run(&two_kinds, &Arc::<Thresholds>::default()).unwrap();
        assert_eq!(run["ranks_compared"], json!([]));
        assert!(!run["incidents"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["kind"] == "duplicate_batches"));
    }
}
