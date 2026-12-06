//! Lane S3, step 1 (Dec 5, 2026): before the values of every replay are compared, is an honest replay `Same` under
//! `proof::round_trip` and `proof::compare_rows`? Until lane S3 that code ran only where a side had no hash. Each
//! case is a records line made into a row of protocol 5's layout by the folder route's converter
//! (`convert::convert_lines`, the sender's mapping made in Rust), stored as a part holds it (the whole batch through one
//! Parquet round trip) and sent as `Ingest::judge` takes it (the rows picked, in another order, through another), then
//! compared both ways; and the same over a real stream with batches that carry no hash, so that the server compares
//! the rows itself. Decided here: a NaN equals a NaN (the bits are compared, and every NaN a line gives is one NaN);
//! -0.0 and 0.0 differ (they are different lines); a column one side lacks is the same as a null on the other.
//! Run on an Apple M1 Pro, Dec 5, 2026. Tests only.

use std::sync::Arc;

use arrow::array::RecordBatch;
use tensorquill_server::convert::convert_lines;
use tensorquill_server::proof::{compare_pairs, compare_rows, round_trip, take_rows, Compared};

use super::support::*;
use crate::lane_aa3_support;

const HEAD: &str = r#""run_id":"run-proof","rank":0,"attempt":1733000000000"#;

/// A step record of record version 1 at `step`, with `rest` (keys and values, a leading comma included).
fn line(step: i64, rest: &str) -> String {
    format!(r#"{{"schema_version":1,{HEAD},"step":{step}{rest}}}"#)
}

/// The rows the folder route's converter makes of `lines` (protocol 5's layout); every line becomes a row.
fn rows(lines: &[String]) -> RecordBatch {
    let converted = convert_lines(lines.iter().map(|line| line.as_bytes()), RUN).unwrap();
    assert_eq!(
        converted.batch.num_rows(),
        lines.len(),
        "a line was not made a row: {lines:?}"
    );
    converted.batch
}

/// Each row of `stored` against the row of `sent` made from the same place, as `judge` compares them: the stored rows
/// through one Parquet round trip whole, the sent rows picked in reverse order through another; and the other way
/// round. Both directions must agree.
fn compared(stored: &RecordBatch, sent: &RecordBatch) -> Vec<Compared> {
    let n = stored.num_rows();
    let held = round_trip(stored).unwrap();
    let picked: Vec<usize> = (0..n).rev().collect();
    let these = round_trip(&take_rows(sent, &picked).unwrap()).unwrap();
    let found: Vec<Compared> = (0..n)
        .map(|row| {
            let at = n - 1 - row;
            let one = compare_rows(&held, row, &these, at);
            let other = compare_rows(&these, at, &held, row);
            assert_eq!(one, other, "row {row}: the comparison depends on its direction");
            one
        })
        .collect();
    // The judge compares many rows at once (`compare_pairs`, lane S3): the same answers, both ways.
    let pairs: Vec<(usize, usize)> = (0..n).map(|row| (row, n - 1 - row)).collect();
    assert_eq!(
        compare_pairs(&held, &these, &pairs),
        found,
        "compare_pairs against compare_rows"
    );
    let back: Vec<(usize, usize)> = pairs.iter().map(|(one, other)| (*other, *one)).collect();
    assert_eq!(
        compare_pairs(&these, &held, &back),
        found,
        "compare_pairs the other way round"
    );
    found
}

/// The cases of step 1: a name, the line stored and the line sent again.
fn cases() -> Vec<(&'static str, String, String)> {
    let same = |name: &'static str, step: i64, rest: &str| (name, line(step, rest), line(step, rest));
    let i64_max = i64::MAX;
    vec![
        same("NaN as the token NaN", 0, r#","grad_norm":NaN"#),
        same(
            "NaN as the sink's text",
            1,
            r#","grad_norm":"nan","scalars":{"loss":"nan"}"#,
        ),
        same("+inf and -inf as tokens", 2, r#","grad_norm":Infinity,"ts":-Infinity"#),
        same(
            "+inf and -inf as the sink's text",
            3,
            r#","grad_norm":"inf","ts":"-inf""#,
        ),
        same("-0.0 against itself", 4, r#","grad_norm":-0.0,"scalars":{"loss":-0.0}"#),
        same(
            "i64 extremes in a list map",
            5,
            r#","moe_counts":{"router.0":[9223372036854775807,-9223372036854775808,0]}"#,
        ),
        same(
            "floats whose shortest text is long",
            6,
            r#","grad_norm":0.30000000000000004,"ts":5e-324,"lr":[1.7976931348623157e308,2.2250738585072014e-308,1e-320],"scalars":{"loss":0.1}"#,
        ),
        same(
            "null in a typed column",
            7,
            r#","grad_norm":null,"lr":null,"scalars":null"#,
        ),
        same(
            "nested extra_json",
            8,
            r#","custom":{"a":[1,{"b":null}],"z":"x","deep":{"e":{"f":[1.5,"s",1e300,-0.0]}}},"big":123456789012345678901234567890"#,
        ),
        same("extra_json keys in one order", 9, r#","zz":1,"aa":{"y":2,"b":3}"#),
        same(
            "empty strings and an empty map",
            10,
            r#","note":"","data":{"tag":""},"scalars":{},"lr":[]"#,
        ),
        same(
            "layers and moe_stats with NaN, inf and -0.0 inside",
            11,
            r#","layers":{"l0":{"mean":NaN,"std":-0.0,"abs_max":Infinity,"zero_frac":0.0},"l1":{"mean":1.5}},"moe_stats":{"r0":{"routed_tokens":9223372036854775807,"entropy":NaN}}"#,
        ),
        same(
            "a probe, a system and a checkpoint object",
            12,
            r#","probe":{"step":12,"loss":NaN,"maps":{"attn":[[1.0,NaN],[-0.0]]}},"system":{"gpu":[1,2]},"checkpoint":{"path":"a/b"}"#,
        ),
        (
            "the step at i64::MAX",
            line(i64_max, r#","grad_norm":1.0"#),
            line(i64_max, r#","grad_norm":1.0"#),
        ),
        (
            "a scalar row (non-null seq)",
            format!(
                r#"{{"schema_version":2,"record":"scalars",{HEAD},"step":3,"seq":7,"scalars":{{"eval/loss":1.25,"n":NaN}}}}"#
            ),
            format!(
                r#"{{"schema_version":2,"record":"scalars",{HEAD},"step":3,"seq":7,"scalars":{{"eval/loss":1.25,"n":NaN}}}}"#
            ),
        ),
        (
            "a scalar row at seq i64::MAX",
            format!(
                r#"{{"schema_version":2,"record":"scalars",{HEAD},"step":3,"seq":9223372036854775807,"scalars":{{"x":-0.0}}}}"#
            ),
            format!(
                r#"{{"schema_version":2,"record":"scalars",{HEAD},"step":3,"seq":9223372036854775807,"scalars":{{"x":-0.0}}}}"#
            ),
        ),
        // Pairs of different lines whose rows the rule decides.
        (
            "-0.0 against 0.0",
            line(20, r#","grad_norm":0.0"#),
            line(20, r#","grad_norm":-0.0"#),
        ),
        (
            "null against the key absent",
            line(21, r#","grad_norm":null"#),
            line(21, ""),
        ),
        (
            "an empty map against the key absent",
            line(22, r#","scalars":{}"#),
            line(22, ""),
        ),
        (
            "an empty string against null",
            line(23, r#","note":"""#),
            line(23, r#","note":null"#),
        ),
        (
            "extra_json keys in another order",
            line(24, r#","zz":1,"aa":2"#),
            line(24, r#","aa":2,"zz":1"#),
        ),
        (
            "map entries in another order",
            line(25, r#","scalars":{"a":1.0,"b":2.0}"#),
            line(25, r#","scalars":{"b":2.0,"a":1.0}"#),
        ),
        (
            "NaN token against the sink's nan",
            line(26, r#","grad_norm":NaN"#),
            line(26, r#","grad_norm":"nan""#),
        ),
        (
            "1 against 1.0 in a float column",
            line(27, r#","grad_norm":1"#),
            line(27, r#","grad_norm":1.0"#),
        ),
        (
            "1 against 1.0 in extra_json",
            line(28, r#","n":1"#),
            line(28, r#","n":1.0"#),
        ),
    ]
}

/// What step 1 decided each case reads as.
fn expected(name: &str) -> Compared {
    match name {
        "-0.0 against 0.0" | "an empty map against the key absent" | "an empty string against null" => {
            Compared::Differs
        }
        "map entries in another order" | "1 against 1.0 in extra_json" => Compared::Differs,
        _ => Compared::Same,
    }
}

#[test]
fn an_honest_replay_of_each_case_is_the_same_row_and_the_decided_pairs_read_as_decided() {
    let cases = cases();
    let stored = rows(&cases.iter().map(|case| case.1.clone()).collect::<Vec<_>>());
    let sent = rows(&cases.iter().map(|case| case.2.clone()).collect::<Vec<_>>());
    let found = compared(&stored, &sent);
    let mut wrong = Vec::new();
    for ((name, _, _), found) in cases.iter().zip(&found) {
        eprintln!("STEP1 {name}: {found:?}");
        if *found != expected(name) {
            wrong.push(format!("{name}: {found:?}, not {:?}", expected(name)));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One line made rows by two mappings: a sender that gained a typed column for a key the stored row keeps in
/// `extra_json` (as an SDK of a later release could). The stored row lacks the column and holds the value in its
/// `extra_json`; the row sent holds it in the column. They cannot be compared, so the replay is unproven, never a
/// conflict (decided in lane S3, Dec 5, 2026: a value in a column only one side has means two mappings, not another
/// record; a sender that forges such a row gains nothing, an unproven record fails its `close()` as a conflict does).
/// A null there is still the same as the column absent.
#[test]
fn a_value_in_a_column_only_one_side_has_makes_the_rows_incomparable() {
    use arrow::array::StringArray;
    use arrow::datatypes::Schema;
    let typed = rows(&[line(0, r#","grad_norm":0.5"#)]);
    let schema = typed.schema();
    let keep: Vec<usize> = (0..schema.fields().len())
        .filter(|at| schema.field(*at).name() != "grad_norm")
        .collect();
    let fields: Vec<_> = keep.iter().map(|at| schema.field(*at).clone()).collect();
    let mut columns: Vec<_> = keep.iter().map(|at| typed.column(*at).clone()).collect();
    let extra = fields.iter().position(|field| field.name() == "extra_json").unwrap();
    columns[extra] = Arc::new(StringArray::from(vec![Some(r#"{"grad_norm":0.5}"#)]));
    let older = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    assert_eq!(compared(&older, &typed), vec![Compared::Incomparable]);
    assert_eq!(compared(&typed, &older), vec![Compared::Incomparable]);
    let without = rows(&[line(0, "")]);
    let bare = without.project(&keep).unwrap();
    assert_eq!(
        compared(&bare, &without),
        vec![Compared::Same],
        "a null where the column is absent"
    );
}

/// JSON text is compared as text: an `extra_json` whose keys come in another order is another row. The sender and the
/// folder route both write it with its keys sorted (`flight._json`, and the case "extra_json keys in another order"
/// above), so an honest replay of one line never meets it; a sender that does not sort them would.
#[test]
fn extra_json_text_with_its_keys_in_another_order_differs() {
    use arrow::array::StringArray;
    let base = rows(&[line(0, "")]);
    let with = |text: &str| {
        let at = base.schema().index_of("extra_json").unwrap();
        let mut columns = base.columns().to_vec();
        columns[at] = Arc::new(StringArray::from(vec![text]));
        RecordBatch::try_new(base.schema(), columns).unwrap()
    };
    let one = with(r#"{"aa":2,"zz":1}"#);
    let other = with(r#"{"zz":1,"aa":2}"#);
    assert_eq!(compared(&one, &one), vec![Compared::Same]);
    assert_eq!(compared(&one, &other), vec![Compared::Differs]);
}

/// A column of one name and two types makes the rows incomparable even where a column before it differs (lane S3: the
/// types are looked at before any value), so rows that cannot be compared are never told to differ.
#[test]
fn a_column_of_another_type_makes_rows_incomparable_whatever_differs_before_it() {
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    let base = rows(&[line(0, r#","grad_norm":1.0"#)]);
    let other = rows(&[line(0, r#","grad_norm":2.0"#)]);
    let mut fields: Vec<Field> = other
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    let mut columns = other.columns().to_vec();
    let at = other.schema().index_of("extra_json").unwrap();
    fields[at] = Field::new("extra_json", DataType::Int64, true);
    columns[at] = Arc::new(Int64Array::from(vec![Some(1)]));
    let retyped = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    assert_eq!(compared(&base, &retyped), vec![Compared::Incomparable]);
    let _ = StringArray::from(vec![""]);
}

/// The rows of protocol 4's layout (JSON text in place of the typed columns) against themselves are the same, with
/// and without the proof columns on one side; against protocol 5's layout they cannot be compared.
#[test]
fn protocol_4_s_layout_against_itself_is_the_same_and_against_protocol_5_s_incomparable() {
    let source = Source::plain(
        (0..4)
            .map(|n| step(n, [0.5, f64::NAN, -0.0, f64::INFINITY][n as usize]))
            .collect(),
    );
    let bare = protocol_4_rows(&source.recs, None);
    let proved = protocol_4_rows(&source.recs, Some(&source.rows(0..4)));
    assert_eq!(compared(&bare, &bare), vec![Compared::Same; 4]);
    assert_eq!(compared(&proved, &bare), vec![Compared::Same; 4]);
    assert_eq!(compared(&bare, &proved), vec![Compared::Same; 4]);
    let typed = batch(&source.rows(0..4));
    let held = round_trip(&bare).unwrap();
    let these = round_trip(&typed).unwrap();
    for row in 0..4 {
        assert_eq!(compare_rows(&held, row, &these, row), Compared::Incomparable);
    }
}

/// The same lines over a real stream, in batches that carry no hash (metadata version 2), so the server compares the
/// rows itself: each case sent again (the pairs of different lines left out) is replayed, none a conflict, none
/// unproven, and so are the scalar rows.
#[tokio::test]
async fn the_cases_sent_again_without_hashes_over_a_stream_are_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let lines: Vec<String> = cases()
        .into_iter()
        .filter(|case| case.1 == case.2)
        .map(|case| case.1)
        .collect();
    let batch = rows(&lines);
    let schema: Arc<arrow::datatypes::Schema> = batch.schema();
    let mut put = lane_aa3_support::open(&server.address, RUN, 0, schema).await;
    let end: i64 = lines.iter().map(|line| line.len() as i64 + 1).sum();
    put.send_meta(batch.clone(), &v2_metadata(0, end)).await;
    let first = put.reply().await.unwrap();
    assert_eq!(verdicts(&first), [lines.len() as u64, 0, 0, 0, 0, 0], "{first}");
    put.send_meta(batch, &v2_metadata(0, end)).await;
    let again = put.reply().await.unwrap();
    assert_eq!(verdicts(&again), [0, lines.len() as u64, 0, 0, 0, 0], "{again}");
    assert_eq!(
        findings(dir.path(), ATTEMPT),
        Vec::<serde_json::Value>::new(),
        "{again}"
    );
}
