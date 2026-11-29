//! The rules that read a parameter map row against row: `update_spike` over the parameters both rows
//! name, and `non_finite`, `update_spike` and `stalled_weights` beside a gradient entry that is
//! missing or refused.
//!
//! Lane Y2's tests (Nov 20, 2026): `update_spike` compares only the parameters both of the rows
//! it compares name (L13). The same records as `sdk/tests/test_update_spike_shared_parameters.py`, which also
//! holds this engine to Python's on them.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Float64Array, Float64Builder, Int32Array, Int64Array, MapBuilder, StringArray, StringBuilder,
};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};

use super::{judge, Thresholds};

/// One row: its step, total gradient norm and each parameter's update RMS.
type Row = (i64, f64, Vec<(&'static str, f64)>);

fn batch(rows: &[Row]) -> RecordBatch {
    let mut sizes = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for (_, _, own) in rows {
        for (name, size) in own {
            sizes.keys().append_value(name);
            sizes.values().append_value(*size);
        }
        sizes.append(true).unwrap();
    }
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
            "grad_norm",
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.1))),
        ),
        ("update_rms", Arc::new(sizes.finish())),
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

/// The largest update moves 0.001 a step; `extra` are more parameters, held still.
fn quiet(count: i64, start: i64, extra: &[(&'static str, f64)]) -> Vec<Row> {
    (start..start + count)
        .map(|at| {
            let mut own = vec![("big", 0.010 + 0.001 * (at % 2) as f64), ("small", 0.002)];
            own.extend_from_slice(extra);
            (at, 1.0, own)
        })
        .collect()
}

fn spikes(rows: &[Row], window: usize) -> Vec<Value> {
    let thresholds = Arc::new(Thresholds::parse(&json!({"update_window": window}).to_string()).unwrap());
    judge(0, &[batch(rows)], &thresholds)
        .unwrap()
        .incidents()
        .into_iter()
        .filter(|incident| incident["kind"] == "update_spike")
        .collect()
}

#[test]
fn l13_a_parameter_that_appears_raises_no_update_spike() {
    for window in [4_usize, 100] {
        let mut rows = quiet(window as i64 + 2, 0, &[]);
        rows.push((
            window as i64 + 2,
            5.0,
            vec![("big", 0.010), ("small", 0.002), ("late", 0.300)],
        ));
        assert_eq!(spikes(&rows, window), Vec::<Value>::new(), "window {window}");
    }
}

#[test]
fn l13_a_parameter_that_goes_away_raises_none_either() {
    let mut rows: Vec<Row> = (0..6)
        .map(|at| {
            let moved = 0.001 * (at % 2) as f64;
            (
                at,
                1.0,
                vec![("big", 0.010 + moved), ("small", 0.002), ("late", 0.300 + moved)],
            )
        })
        .collect();
    rows.push((6, 5.0, vec![("big", 0.010), ("small", 0.002)]));
    assert_eq!(spikes(&rows, 4), Vec::<Value>::new());
}

#[test]
fn l13_a_spike_on_a_parameter_both_rows_name_still_fires() {
    let mut rows = quiet(6, 0, &[]);
    rows.push((6, 5.0, vec![("big", 0.010), ("small", 0.300), ("late", 0.900)]));
    let found = spikes(&rows, 4);
    assert_eq!(found.len(), 1, "{found:?}");
    let hit = &found[0];
    assert_eq!(
        (&hit["step"], &hit["spike_steps"], &hit["spike_count"]),
        (&json!(6), &json!([6]), &json!(1))
    );
    // Over the two parameters both rows name: 0.3, not 0.9.
    assert_eq!((&hit["update_rms"], &hit["previous"]), (&json!(0.3), &json!(0.011)));
    assert!((hit["change"].as_f64().unwrap() - 0.289).abs() < 1e-12);
    let named: Vec<&Value> = hit["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| &p["name"])
        .collect();
    assert_eq!(named, [&json!("small"), &json!("big")]);
}

#[test]
fn l13_after_it_appears_the_new_parameter_is_compared_like_any_other() {
    let mut rows = quiet(6, 0, &[]);
    rows.push((6, 5.0, vec![("big", 0.010), ("small", 0.002), ("late", 0.300)]));
    // It moves 0.001 a step, and is then the largest on both sides.
    rows.extend((7..11).map(|at| {
        (
            at,
            1.0,
            vec![
                ("big", 0.010),
                ("small", 0.002),
                ("late", 0.300 + 0.001 * (at % 2) as f64),
            ],
        )
    }));
    rows.push((11, 5.0, vec![("big", 0.010), ("small", 0.002), ("late", 0.900)]));
    let found = spikes(&rows, 4);
    let seen: Vec<(Value, Value, Value)> = found
        .iter()
        .map(|s| (s["step"].clone(), s["update_rms"].clone(), s["previous"].clone()))
        .collect();
    assert_eq!(seen, [(json!(11), json!(0.9), json!(0.3))]);
    assert_eq!(found[0]["parameters"][0]["name"], "late");
}

#[test]
fn l13_rows_that_share_no_parameter_are_not_compared() {
    let mut rows = quiet(6, 0, &[]);
    rows.push((6, 5.0, vec![("other", 5.0)]));
    rows.push((7, 1.0, vec![("other", 5.001)]));
    rows.push((8, 5.0, vec![("other", 5.3)]));
    let found = spikes(&rows, 4);
    let seen: Vec<(Value, Value)> = found
        .iter()
        .map(|s| (s["step"].clone(), s["previous"].clone()))
        .collect();
    assert_eq!(seen, [(json!(8), json!(5.001))]);
}

/// A row's step, each parameter's update RMS and each parameter's gradient norm.
type GradsRow = (i64, Vec<(&'static str, f64)>, Vec<(&'static str, f64)>);

/// Rows as `batch` makes them, with each row's `grad_norms` and the total their root of squares.
fn grads_batch(rows: &[GradsRow]) -> RecordBatch {
    let mut sizes = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    let mut norms = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for (_, own, grads) in rows {
        for (name, size) in own {
            sizes.keys().append_value(name);
            sizes.values().append_value(*size);
        }
        sizes.append(true).unwrap();
        for (name, norm) in grads {
            norms.keys().append_value(name);
            norms.values().append_value(*norm);
        }
        norms.append(true).unwrap();
    }
    let totals = rows
        .iter()
        .map(|(_, _, grads)| grads.iter().map(|(_, v)| v * v).sum::<f64>().sqrt());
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
        ("grad_norm", Arc::new(Float64Array::from_iter_values(totals))),
        ("update_rms", Arc::new(sizes.finish())),
        ("grad_norms", Arc::new(norms.finish())),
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

/// L13: the gradient rise is taken over the parameters both rows name, so a new parameter that
/// carries most of the gradient raises no `update_spike` through the rise alone.
#[test]
fn l13_the_gradient_rise_is_taken_over_the_shared_parameters() {
    let thresholds = Arc::new(Thresholds::parse(r#"{"update_window": 4}"#).unwrap());
    let quiet = |at: i64| {
        (
            at,
            vec![("big", 0.010 + 0.001 * (at % 2) as f64), ("small", 0.002)],
            vec![("big", 0.6), ("small", 0.8)],
        )
    };
    let found = |last: GradsRow| {
        let mut rows: Vec<_> = (0..6).map(quiet).collect();
        rows.push(last);
        judge(0, &[grads_batch(&rows)], &thresholds)
            .unwrap()
            .incidents()
            .into_iter()
            .filter(|incident| incident["kind"] == "update_spike")
            .collect::<Vec<Value>>()
    };
    let new = found((
        6,
        vec![("big", 0.010), ("small", 0.002), ("late", 0.010)],
        vec![("big", 0.6), ("small", 0.8), ("late", 500.0)],
    ));
    assert_eq!(new, Vec::<Value>::new());
    // The same rise of the whole total over unchanged parameters is a rise.
    let same = found((
        6,
        vec![("big", 0.010), ("small", 0.002)],
        vec![("big", 0.6), ("small", 500.0)],
    ));
    assert_eq!(same.len(), 1, "{same:?}");
    // A spike with a new parameter reports the shared totals.
    let hit = found((
        6,
        vec![("big", 0.010), ("small", 0.300), ("late", 0.010)],
        vec![("big", 0.6), ("small", 4.8), ("late", 100.0)],
    ));
    assert_eq!(hit.len(), 1, "{hit:?}");
    let shared = (0.36_f64 + 23.04).sqrt();
    assert!((hit[0]["grad_norm"].as_f64().unwrap() - shared).abs() < 1e-12 * shared);
    assert!((hit[0]["grad_norm_before"].as_f64().unwrap() - 1.0).abs() < 1e-12);
}

// --- an incomplete `grad_norms` (lane AJ-3) ----------------------------------------------------

mod refused_entries {
    //! Lane AJ-3's tests (Nov 22, 2026), `OPEN_BUGS.md` section 15: a refused or missing entry of
    //! `grad_norms`.

    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, Float64Array, Float64Builder, Int32Array, Int64Array, ListBuilder, MapBuilder, StringArray,
        StringBuilder,
    };
    use arrow::datatypes::{Field, Schema};
    use arrow::record_batch::RecordBatch;
    use serde_json::{json, Value};

    use crate::detect::{judge, Thresholds};

    // --- an incomplete `grad_norms` (the author, Nov 22, 2026) -----------------------------------
    //
    // `WAVE_AJ_CONTRACT.md` section 1 (lane AJ-1, 9cf73e7): `grad_norms` keeps a refused entry in the
    // column as null, its raw value in `extra_json` under `grad_norms`; a name Arrow cannot encode
    // cannot sit in the column even as null, and travels in `extra_json` alone. The rows here are
    // built in both forms, so raw Rust is checked without the sender. The author's terms: valid
    // sibling gradients stay visible to `non_finite`; when either side of an `update_spike`
    // comparison had a refused gradient entry, the whole totals are compared (the existing
    // fallback), so a missing entry cannot make a rise; a stalled weight's streak resets on a
    // refused gradient, as Python's reading of the raw `true` does. The expected results are written
    // out: the same records with the bad entry deleted are not a control here, since deleting it
    // also deletes the evidence that the map was incomplete.

    /// One row as the sender stores it: the typed `grad_norms` (None: the column is null; a None
    /// norm: null), the refused entries in `extra_json` (None: no `extra_json`), `grad_norm`,
    /// `update_rms` of `a`, and `weights_unchanged` (None: no weight check).
    struct Row<'a> {
        grads: Option<Vec<(&'a str, Option<f64>)>>,
        refused: Option<Value>,
        grad_norm: Option<f64>,
        update: Option<f64>,
        unchanged: Option<Vec<&'a str>>,
    }

    fn row<'a>(grads: &[(&'a str, f64)], grad_norm: f64, update: f64) -> Row<'a> {
        Row {
            grads: Some(grads.iter().map(|(name, norm)| (*name, Some(*norm))).collect()),
            refused: None,
            grad_norm: Some(grad_norm),
            update: Some(update),
            unchanged: None,
        }
    }

    fn stored(given: &[Row]) -> RecordBatch {
        let n = given.len();
        let mut grads = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        let mut updates = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        let mut lists = ListBuilder::new(StringBuilder::new());
        for row in given {
            match &row.grads {
                Some(entries) => {
                    for (name, norm) in entries {
                        grads.keys().append_value(name);
                        grads.values().append_option(*norm);
                    }
                    grads.append(true).unwrap();
                }
                None => grads.append(false).unwrap(),
            }
            match row.update {
                Some(size) => {
                    updates.keys().append_value("a");
                    updates.values().append_value(size);
                    updates.append(true).unwrap();
                }
                None => updates.append(false).unwrap(),
            }
            match &row.unchanged {
                Some(names) => {
                    for name in names {
                        lists.values().append_value(name);
                    }
                    lists.append(true);
                }
                None => lists.append(false),
            }
        }
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("run_id", Arc::new(StringArray::from_iter_values((0..n).map(|_| "run")))),
            ("rank", Arc::new(Int32Array::from_iter_values((0..n).map(|_| 0)))),
            ("attempt", Arc::new(Int64Array::from_iter_values((0..n).map(|_| 1)))),
            ("step", Arc::new(Int64Array::from_iter_values(0..n as i64))),
            (
                "grad_norm",
                Arc::new(Float64Array::from(
                    given.iter().map(|row| row.grad_norm).collect::<Vec<_>>(),
                )),
            ),
            ("grad_norms", Arc::new(grads.finish())),
            ("update_rms", Arc::new(updates.finish())),
            ("weights_unchanged", Arc::new(lists.finish())),
            (
                "extra_json",
                Arc::new(StringArray::from(
                    given
                        .iter()
                        .map(|row| {
                            row.refused
                                .as_ref()
                                .map(|refused| json!({"grad_norms": refused}).to_string())
                        })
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
            columns.into_iter().map(|(_, array)| array).collect(),
        )
        .unwrap()
    }

    fn kind(given: &[Row], kind: &str) -> Vec<Value> {
        let thresholds = Arc::new(Thresholds::parse(r#"{"update_window": 3}"#).unwrap());
        let detectors = judge(0, &[stored(given)], &thresholds).unwrap();
        detectors
            .incidents()
            .into_iter()
            .filter(|incident| incident["kind"] == kind)
            .collect()
    }

    const ALL: [(&str, f64); 3] = [("a", 3.0), ("b", 4.0), ("c", 12.0)];
    const SHARED: [(&str, f64); 2] = [("a", 3.0), ("b", 4.0)];

    /// How `c`'s refused gradient is stored: as null in the column beside its raw value in
    /// `extra_json`, or (a name Arrow cannot encode) in `extra_json` alone.
    #[derive(Clone, Copy, Debug)]
    enum Form {
        Null,
        ExtraOnly,
    }

    const FORMS: [Form; 2] = [Form::Null, Form::ExtraOnly];

    /// A row naming a and b, with `c`'s gradient refused (raw `refused_as`) in `form`.
    fn refused_c(
        form: Form,
        shared: &[(&'static str, f64)],
        refused_as: Value,
        grad_norm: f64,
        update: f64,
    ) -> Row<'static> {
        let mut row = row(shared, grad_norm, update);
        if let (Form::Null, Some(grads)) = (form, row.grads.as_mut()) {
            grads.push(("c", None));
        }
        row.refused = Some(json!({"c": refused_as}));
        row
    }

    /// Steps 0 to 3 name a, b and c (whole norm 13) with updates that change by 0.01, which fills a
    /// window of 3; `last` is step 4, where the update jumps to 2.0.
    fn steady_then(last: Row<'static>) -> Vec<Row<'static>> {
        let mut rows: Vec<Row> = [1.0, 1.01, 1.0, 1.01]
            .iter()
            .map(|size| row(&ALL, 13.0, *size))
            .collect();
        rows.push(last);
        rows
    }

    #[test]
    fn incomplete_grads_on_the_later_side_compare_the_whole_totals() {
        // Step 4's whole norm is still 13 (c is 12 there too, refused as `true`). Whole totals: 13
        // against 13, no rise, so no threshold and no incident. Split over a and b alone it would be
        // 13 against 5 (a and b's share of step 3), a rise of 8 that flags the jump.
        for form in FORMS {
            let found = kind(
                &steady_then(refused_c(form, &SHARED, json!(true), 13.0, 2.0)),
                "update_spike",
            );
            assert!(found.is_empty(), "{form:?}: {found:?}");
        }
    }

    #[test]
    fn a_parameter_left_out_without_a_refusal_is_still_split() {
        // The rule as it stands (B3, unchanged): with c simply not recorded at step 4 the totals are
        // split, 13 against 5, and the jump is flagged. This is the row above without its refusal,
        // and it reads differently on purpose.
        let found = kind(&steady_then(row(&SHARED, 13.0, 2.0)), "update_spike");
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0]["step"], 4);
        assert_eq!(found[0]["grad_norm"], 13.0);
        assert!(
            (found[0]["grad_norm_before"].as_f64().unwrap() - 5.0).abs() < 1e-12,
            "{}",
            found[0]
        );
    }

    #[test]
    fn incomplete_grads_on_the_earlier_side_compare_the_whole_totals() {
        // Step 3 refused c; step 4 names all three with a whole norm of sqrt(2644). Whole totals:
        // sqrt(2644) against 13. Split, step 4 would read 50 (a and b alone) against 13.
        let whole = 2644f64.sqrt();
        for form in FORMS {
            let mut rows: Vec<Row> = [1.0, 1.01, 1.0].iter().map(|size| row(&ALL, 13.0, *size)).collect();
            rows.push(refused_c(form, &SHARED, json!("12"), 13.0, 1.01));
            rows.push(row(&[("a", 30.0), ("b", 40.0), ("c", 12.0)], whole, 2.0));
            let found = kind(&rows, "update_spike");
            assert_eq!(found.len(), 1, "{form:?}: {found:?}");
            assert_eq!(found[0]["step"], 4);
            assert_eq!(found[0]["grad_norm"], whole, "{form:?}");
            assert_eq!(found[0]["grad_norm_before"], 13.0, "{form:?}");
        }
    }

    #[test]
    fn a_valid_sibling_of_a_refused_gradient_is_still_non_finite() {
        for form in FORMS {
            let mut grads = vec![("good", Some(f64::NAN))];
            if let Form::Null = form {
                grads.push(("bad", None));
            }
            let given = [Row {
                grads: Some(grads),
                refused: Some(json!({"bad": true})),
                grad_norm: Some(1.0),
                update: None,
                unchanged: None,
            }];
            let found = kind(&given, "non_finite");
            assert_eq!(found.len(), 1, "{form:?}: {found:?}");
            assert_eq!(found[0]["step"], 0);
            assert_eq!(found[0]["gradients"], json!(["good"]), "{form:?}: {}", found[0]);
        }
    }

    /// How `c`'s gradient is given at step 2 of four weight checks.
    #[derive(Clone, Copy, Debug)]
    enum AtTwo {
        Refused(Form),
        Absent,
        Null,
    }

    /// `c` listed unchanged at every check with a gradient of 0.5, `d` always changing; step 2 as `at_2`.
    fn checks(at_2: AtTwo) -> Vec<Row<'static>> {
        (0..4)
            .map(|step| {
                let mut grads = vec![("d", Some(0.5))];
                let mut refused = None;
                match (step, at_2) {
                    (2, AtTwo::Refused(form)) => {
                        if let Form::Null = form {
                            grads.push(("c", None));
                        }
                        refused = Some(json!({"c": true}));
                    }
                    (2, AtTwo::Absent) => {}
                    (2, AtTwo::Null) => grads.push(("c", None)),
                    _ => grads.push(("c", Some(0.5))),
                }
                Row {
                    grads: Some(grads),
                    refused,
                    grad_norm: None,
                    update: None,
                    unchanged: Some(vec!["c"]),
                }
            })
            .collect()
    }

    #[test]
    fn a_refused_gradient_resets_the_streak() {
        // The contract (section 1): a stalled weight's streak resets on a refused gradient, in either
        // form, as on a null one: c has only one check in a row at step 3, and no stall.
        for at_2 in [AtTwo::Refused(Form::Null), AtTwo::Refused(Form::ExtraOnly), AtTwo::Null] {
            let found = kind(&checks(at_2), "stalled_weights");
            assert!(found.is_empty(), "{at_2:?}: {found:?}");
        }
    }

    #[test]
    fn an_absent_gradient_still_holds_the_streak() {
        // Lane W3's contract 2, unchanged: listed without a gradient (and nothing refused) holds the
        // streak, so c reaches three checks at step 3.
        let found = kind(&checks(AtTwo::Absent), "stalled_weights");
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0]["step"], 3);
        assert_eq!(found[0]["parameters"], json!(["c"]));
    }
}

// --- a stalled weight's streak (lane W3, E1) ---------------------------------------------------

mod weight_streak {
    //! Lane W3's tests (Nov 19, 2026): the detector rules this lane changed, on rows built here, so
    //! `cargo test` holds them without the SDK. `sdk/tests/test_lane_w3_detector_rules.py` holds the
    //! same rules through both engines. Here contract 2 (E1).

    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Builder, ListBuilder, MapBuilder, StringBuilder};
    use arrow::record_batch::RecordBatch;
    use serde_json::Value;

    use crate::detect::judge;
    use crate::detect::test_support::{attempt_keys, batch, usual};

    /// A `grad_norms` map per row: each row's (name, norm) pairs.
    fn grad_norms(rows: &[Vec<(&str, f64)>]) -> ArrayRef {
        let mut norms = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        for row in rows {
            for (name, norm) in row {
                norms.keys().append_value(name);
                norms.values().append_value(*norm);
            }
            norms.append(true).unwrap();
        }
        Arc::new(norms.finish())
    }

    /// A `weights_unchanged` list per row; `None` is a row with no weight check.
    fn unchanged(rows: &[Option<Vec<&str>>]) -> ArrayRef {
        let mut lists = ListBuilder::new(StringBuilder::new());
        for row in rows {
            match row {
                Some(names) => {
                    for name in names {
                        lists.values().append_value(name);
                    }
                    lists.append(true);
                }
                None => lists.append(false),
            }
        }
        Arc::new(lists.finish())
    }

    fn incidents(batches: &[RecordBatch]) -> Vec<Value> {
        judge(0, batches, &usual()).unwrap().incidents()
    }

    fn of_kind<'a>(found: &'a [Value], kind: &str) -> Vec<&'a Value> {
        found.iter().filter(|incident| incident["kind"] == kind).collect()
    }

    // --- contract 2 (E1) --------------------------------------------------------------------------

    /// The weight checks of one parameter `p`: (unchanged, has a gradient).
    fn checks(rows: &[(bool, bool)]) -> RecordBatch {
        let steps: Vec<(i64, i64)> = (0..rows.len() as i64).map(|step| (1, step)).collect();
        let mut columns = attempt_keys(&steps);
        let grads: Vec<Vec<(&str, f64)>> = rows
            .iter()
            .map(|(_, grad)| if *grad { vec![("p", 0.5)] } else { vec![] })
            .collect();
        let lists: Vec<Option<Vec<&str>>> = rows
            .iter()
            .map(|(same, _)| Some(if *same { vec!["p"] } else { vec![] }))
            .collect();
        columns.push(("grad_norms", grad_norms(&grads)));
        columns.push(("weights_unchanged", unchanged(&lists)));
        batch(columns)
    }

    #[test]
    fn e1_a_change_without_a_gradient_breaks_the_streak_and_a_later_stall_still_fires() {
        // The audit's case: unchanged with a gradient at 0 and 1, changed with none at 2, unchanged
        // with a gradient at 3. Three in a row at 3 until lane W3.
        let audit = [(true, true), (true, true), (false, false), (true, true)];
        assert!(of_kind(&incidents(&[checks(&audit)]), "stalled_weights").is_empty());
        // The acceptance case: two more unchanged checks with a gradient, and the stall fires at 5.
        let mut rows = audit.to_vec();
        rows.extend([(true, true), (true, true)]);
        let found = incidents(&[checks(&rows)]);
        let stalled = of_kind(&found, "stalled_weights");
        assert_eq!(stalled.len(), 1, "{found:?}");
        assert_eq!(stalled[0]["step"], 5);
        assert_eq!(stalled[0]["onsets"][0]["trained_before"], 1, "{}", stalled[0]);
    }

    #[test]
    fn e1_listed_without_a_gradient_holds_the_streak() {
        // Contract 2, A: not asked to move then, so neither counts nor breaks.
        let rows = [(true, true), (true, true), (true, false), (true, true)];
        let found = incidents(&[checks(&rows)]);
        assert_eq!(of_kind(&found, "stalled_weights")[0]["step"], 3);
    }
}
