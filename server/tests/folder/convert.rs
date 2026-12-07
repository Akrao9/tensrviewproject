//! Lane FR-1 of the folder route (`WAVE_AS_CONTRACT.md` section 2): the line-to-row converter,
//! `tensorquill_server::convert`, held to today's sender.
//!
//! - Every `convert_*` case of `sdk/tests/fixtures/folder_route/cases.json`: the line, through
//!   `convert::convert_lines`, gives the sender's skip, left-out count, `moved` keys and row (section 2.1,
//!   Q1 (a)). Rows are compared as `make_cases.encode_row` writes them, each value with its type (1 is not
//!   1.0, -0.0 is not 0.0), the JSON text columns as JSON values with each object's key order (section
//!   2.4, Q2 (a)).
//! - Every `lines_*` case: `convert::read_lines` reads the lines `flight.read_lines` reads, and the offset
//!   after them; the file of both kinds of record is one batch whose scalar-only row is not a training step.
//! - Each row made is one ingest takes: the batch, sent as a `DoPut` stream of metadata version 3, through
//!   `ingest::decode_put`, the calls a stream's batch goes through before anything is placed or kept (the proof of
//!   its rows' places is checked after them, when the batch is taken, so no place is given here).
//! - More lines than the cases hold (`MORE` below): what today's `flight.py` made of each on Python 3.12.3,
//!   Nov 28, 2026, computed through `make_cases.conversion_case` by a scratch script and written here, for
//!   the risks the lane's estimate named (UTF-16 and UTF-32, surrogates, number text, duplicate keys,
//!   values past a column), and the nesting and integer limits written out by hand below.
//!
//! Two tests are ignored, run by hand with the recorded captures, which are not in this repository:
//! `f3_convert_a_records_file` (contract F3, driven by `experiments/folder-route/converter_f3.py`) and
//! `f2_conversion_rate` (F2, release build).

use std::path::{Path, PathBuf};
use std::time::Instant;

use arrow::array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, ListArray, MapArray, StringArray,
    StructArray,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::{FlightData, FlightDescriptor};
use futures::TryStreamExt;
use serde_json::{json, Map, Value};
use tensorquill_server::convert::{self, convert_chunk, convert_lines, read_lines, same_values};
use tensorquill_server::ingest::{decode_put, DecodedBatch};

const TEXT_COLUMNS: [&str; 5] = [
    "extra_json",
    "data_json",
    "checkpoint_json",
    "system_json",
    "probe_json",
];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/folder_route/cases.json")
}

fn cases() -> Vec<Value> {
    let text = std::fs::read_to_string(fixture()).expect("cases.json is read");
    let document: Value = serde_json::from_str(&text).expect("cases.json is JSON");
    document["cases"].as_array().expect("a list of cases").clone()
}

fn of_kind(kind: &str) -> Vec<Value> {
    cases().into_iter().filter(|case| case["kind"] == kind).collect()
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).expect("hex"))
        .collect()
}

/// A case's line: its text, or its bytes in hex where they are not UTF-8.
fn line_bytes(case: &Value) -> Vec<u8> {
    match case.get("line_hex") {
        Some(Value::String(text)) => hex(text),
        _ => case["line"].as_str().expect("a line").as_bytes().to_vec(),
    }
}

/// A float as cases.json writes it: a number, or `{"$float": ...}` for one that is not finite.
fn float(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        json!({"$float": if value.is_nan() { "nan" } else if value > 0.0 { "inf" } else { "-inf" }})
    }
}

/// One value of an Arrow array as `batch.to_pylist()` then `make_cases.encode` write it: a map as its
/// `[key, value]` pairs in their stored order, a struct as an object of its fields that are not null, a
/// null item of a list or a map as null.
fn encode(array: &dyn Array, at: usize) -> Value {
    if array.is_null(at) {
        return Value::Null;
    }
    let any = array.as_any();
    match array.data_type() {
        DataType::Int32 => json!(any.downcast_ref::<Int32Array>().unwrap().value(at)),
        DataType::Int64 => json!(any.downcast_ref::<Int64Array>().unwrap().value(at)),
        DataType::Float64 => float(any.downcast_ref::<Float64Array>().unwrap().value(at)),
        DataType::Float32 => float(f64::from(any.downcast_ref::<Float32Array>().unwrap().value(at))),
        DataType::Boolean => json!(any.downcast_ref::<BooleanArray>().unwrap().value(at)),
        DataType::Utf8 => json!(any.downcast_ref::<StringArray>().unwrap().value(at)),
        DataType::List(_) => {
            let items = any.downcast_ref::<ListArray>().unwrap().value(at);
            Value::Array((0..items.len()).map(|item| encode(items.as_ref(), item)).collect())
        }
        DataType::Map(_, _) => {
            let map = any.downcast_ref::<MapArray>().unwrap();
            let entries = map.value(at);
            let (keys, values) = (entries.column(0), entries.column(1));
            Value::Array(
                (0..entries.len())
                    .map(|entry| json!([encode(keys.as_ref(), entry), encode(values.as_ref(), entry)]))
                    .collect(),
            )
        }
        DataType::Struct(fields) => {
            let value = any.downcast_ref::<StructArray>().unwrap();
            let mut object = Map::new();
            for (field, column) in fields.iter().zip(value.columns()) {
                if !column.is_null(at) {
                    object.insert(field.name().clone(), encode(column.as_ref(), at));
                }
            }
            Value::Object(object)
        }
        other => panic!("no column of type {other} in protocol 5's layout"),
    }
}

/// A row as `make_cases.encode_row` writes it: every column that is not null.
fn encoded_row(batch: &RecordBatch, at: usize) -> Map<String, Value> {
    let mut row = Map::new();
    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
        if !column.is_null(at) {
            row.insert(field.name().clone(), encode(column.as_ref(), at));
        }
    }
    row
}

/// Two values as `same_row` compares them (`json.dumps` of each): a number with its type, an integer never
/// a float, a float by its bits (so -0.0 is not 0.0).
fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            _ if a.is_f64() != b.is_f64() => false,
            (Some(x), Some(y)) if a.is_f64() => x.to_bits() == y.to_bits(),
            _ => a == b,
        },
        (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b)),
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| same_json(value, other)))
        }
        _ => a == b,
    }
}

/// The differences between a row made here and the row a case holds, by section 2.4: the JSON text
/// columns as JSON values with their key order, every other column as `same_json`.
fn row_differences(got: &Map<String, Value>, want: &Map<String, Value>) -> Vec<String> {
    let mut differences = Vec::new();
    for key in got.keys().chain(want.keys().filter(|key| !got.contains_key(*key))) {
        let (a, b) = (got.get(key), want.get(key));
        let same = match (a, b) {
            (Some(Value::String(a)), Some(Value::String(b))) if TEXT_COLUMNS.contains(&key.as_str()) => {
                same_values(a.as_bytes(), b.as_bytes()) == Some(true)
            }
            (Some(a), Some(b)) => same_json(a, b),
            _ => false,
        };
        if !same {
            differences.push(format!("{key}: made {a:?}, the sender's {b:?}"));
        }
    }
    differences
}

/// A case's line through the converter, against what the case holds: the skip, the left-out count, the
/// `moved` keys and the row. Returns what differs.
fn check_conversion(case: &Value) -> Vec<String> {
    let name = case["name"].as_str().unwrap();
    let line = line_bytes(case);
    let run_id = case["run_id"].as_str().unwrap();
    let converted = convert_lines([line.as_slice()], run_id).expect("the batch is made");
    let mut differences = Vec::new();
    let mut expect = |what: &str, got: Value, want: &Value| {
        if !same_json(&got, want) {
            differences.push(format!("{name}: {what} {got}, the sender's {want}"));
        }
    };
    expect("skipped", json!(converted.lines_skipped), &case["skipped"]);
    expect("left out", json!(converted.lines_left_out), &case["left_out"]);
    let moved: Vec<&str> = converted.moved.iter().map(|(_, key)| *key).collect();
    expect("moved", json!(moved), &case["moved"]);
    // The lines left out, by their place and the field the sender names: MORE holds the sender's own
    // (`rows_to_send`'s `refused`, by `parse_lines`' places); cases.json holds the field
    // `record_to_row` refuses, which is the sender's for a line the sender leaves out.
    let left_out: Vec<Value> = converted
        .left_out
        .iter()
        .map(|left| json!([left.line, left.field]))
        .collect();
    match (case.get("left_out_fields"), &case["record_to_row"]["refuses"]) {
        (Some(want), _) => expect("left-out fields", json!(left_out), want),
        (None, Value::String(field)) if case["left_out"] == 1 => {
            expect("left-out fields", json!(left_out), &json!([[0, field]]))
        }
        _ => {}
    }
    // The training steps: the rows' with no `seq` (`rows_to_send`'s second value).
    let steps = match (case.get("training_steps"), &case["row"]) {
        (Some(want), _) => want.clone(),
        (None, Value::Object(row)) if row.get("seq").is_none() => json!([row["step"]]),
        _ => json!([]),
    };
    expect("training steps", json!(converted.training_steps), &steps);
    match (&case["row"], converted.batch.num_rows()) {
        (Value::Null, 0) => {}
        (Value::Object(want), 1) => {
            let got = encoded_row(&converted.batch, 0);
            differences.extend(row_differences(&got, want).into_iter().map(|d| format!("{name}: {d}")));
        }
        (want, rows) => differences.push(format!("{name}: {rows} rows made, the sender's row {want}")),
    }
    differences
}

/// The batch as a `DoPut` stream of run `run_id`, rank 0: the descriptor and the schema, then the batch
/// with metadata version 3, through `ingest::decode_put`.
fn through_ingest(batch: &RecordBatch, run_id: &str, end: i64) -> Result<Vec<DecodedBatch>, tonic::Status> {
    futures::executor::block_on(async {
        let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run_id.into(), "rank=0".into()]);
        let mut messages: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .with_schema(convert::schema())
            .build(futures::stream::empty())
            .try_collect()
            .await
            .unwrap();
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter([Ok(batch.clone())]))
            .try_collect()
            .await
            .unwrap();
        let metadata = json!({
            "schema_version": tensorquill_server::proof::PROOF_SCHEMA_VERSION, "run_id": run_id, "rank": 0,
            "start_byte_offset": 0, "end_byte_offset": end, "skipped": [],
            "source_id": tensorquill_server::proof::hex(&tensorquill_server::proof::sha256(run_id.as_bytes())),
        });
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = serde_json::to_vec(&metadata).unwrap().into();
            messages.push(message);
        }
        decode_put(messages)
    })
}

fn rows_of(pieces: &[(i64, RecordBatch)]) -> usize {
    pieces.iter().map(|(_, batch)| batch.num_rows()).sum()
}

#[test]
fn every_conversion_case_gives_the_sender_s_row_and_counts() {
    let cases = of_kind("conversion");
    assert!(cases.len() >= 35, "the conversion cases are read");
    let differences: Vec<String> = cases.iter().flat_map(check_conversion).collect();
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[test]
fn every_convert_and_lines_case_is_held_here() {
    let held = ["conversion", "lines", "mixed"];
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        if name.starts_with("convert_") || name.starts_with("lines_") {
            assert!(
                held.contains(&case["kind"].as_str().unwrap()),
                "{name} is of a kind this file holds"
            );
            assert_eq!(case["section"], 2, "{name}");
        }
    }
    assert_eq!(of_kind("lines").len(), 3);
    assert_eq!(of_kind("mixed").len(), 1);
}

#[test]
fn each_row_made_is_one_ingest_takes() {
    for case in of_kind("conversion") {
        let name = case["name"].as_str().unwrap();
        let run_id = case["run_id"].as_str().unwrap();
        let line = line_bytes(&case);
        let converted = convert_lines([line.as_slice()], run_id).unwrap();
        let decoded = through_ingest(&converted.batch, run_id, line.len() as i64 + 1)
            .unwrap_or_else(|status| panic!("{name}: ingest refuses the batch: {status}"));
        // Arrow Flight's encoder sends no message for a batch of no row.
        if converted.batch.num_rows() == 0 && case["row"].is_null() {
            assert!(decoded
                .iter()
                .all(|batch| batch.step_rows.is_empty() && batch.scalar_rows.is_empty()));
            continue;
        }
        let [batch] = decoded.as_slice() else {
            panic!("{name}: one batch")
        };
        let (steps, scalars) = (rows_of(&batch.step_rows), rows_of(&batch.scalar_rows));
        match &case["row"] {
            Value::Null => assert_eq!((steps, scalars, batch.dropped.len()), (0, 0, 0), "{name}"),
            row if row["schema_version"] != 2 => {
                // A record version the package does not read: sent, and the server drops and counts it.
                assert_eq!(batch.dropped, vec![("unsupported_schema_version", 1)], "{name}");
                assert_eq!((steps, scalars), (0, 0), "{name}");
            }
            row if row.get("seq").is_some() => assert_eq!((steps, scalars), (0, 1), "{name}"),
            _ => {
                assert_eq!((steps, scalars), (1, 0), "{name}");
                assert!(batch.dropped.is_empty(), "{name}: {:?}", batch.dropped);
                assert_eq!(
                    converted.training_steps,
                    vec![case["row"]["step"].as_i64().unwrap()],
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn each_lines_case_reads_the_lines_and_the_offset_the_sender_reads() {
    for case in of_kind("lines") {
        let name = case["name"].as_str().unwrap();
        let max_bytes = case["max_bytes"].as_u64().unwrap() as usize;
        let mut offset = 0;
        for read in case["reads"].as_array().unwrap() {
            let file = read["file"].as_str().unwrap().as_bytes();
            let (lines, taken) = read_lines(&file[offset..], convert::SENDER_MAX_LINES, max_bytes);
            let lines: Vec<&str> = lines.iter().map(|line| std::str::from_utf8(line).unwrap()).collect();
            let want: Vec<&str> = read["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap())
                .collect();
            assert_eq!(lines, want, "{name}");
            offset += taken;
            assert_eq!(offset as u64, read["offset"].as_u64().unwrap(), "{name}");
        }
    }
}

#[test]
fn the_line_cap_and_a_long_line_read_as_the_sender_reads_them() {
    let data = b"a\nbb\nccc\n";
    assert_eq!(read_lines(data, 2, 100), (vec![&b"a"[..], b"bb"], 5));
    assert_eq!(read_lines(data, 0, 100), (vec![], 0));
    // The window ends inside "ccc": that line waits for the next read.
    assert_eq!(read_lines(data, 50, 7), (vec![&b"a"[..], b"bb"], 5));
    // No newline in the window and the window full: the first line, whole.
    assert_eq!(read_lines(b"abcdef\ngh\n", 50, 3), (vec![&b"abcdef"[..]], 7));
    assert_eq!(read_lines(b"abcdef", 50, 3), (vec![], 0));
    assert_eq!(read_lines(b"ab", 50, 3), (vec![], 0));
    assert_eq!(read_lines(b"", 50, 3), (vec![], 0));
}

#[test]
fn a_file_of_step_and_scalar_only_records_is_one_batch() {
    let [case] = of_kind("mixed").try_into().unwrap();
    let run_id = case["run_id"].as_str().unwrap();
    let file = case["file"].as_str().unwrap().as_bytes();
    let chunk = convert_chunk(file, run_id, convert::SENDER_MAX_LINES, convert::SENDER_MAX_BYTES).unwrap();
    assert_eq!(chunk.consumed, file.len());
    let converted = &chunk.converted;
    assert_eq!(json!(converted.lines_skipped), case["skipped"]);
    assert_eq!(json!(converted.lines_left_out), case["left_out"]);
    assert_eq!(json!(converted.training_steps), case["training_steps"]);
    let rows: Vec<Value> = (0..converted.batch.num_rows())
        .map(|at| {
            let row = encoded_row(&converted.batch, at);
            json!({"step": row["step"], "seq": row.get("seq").unwrap_or(&Value::Null),
                   "record_version": row.get("record_version").unwrap_or(&Value::Null)})
        })
        .collect();
    assert_eq!(json!(rows), case["rows"]);
    let decoded = through_ingest(&converted.batch, run_id, file.len() as i64).unwrap();
    let [batch] = decoded.as_slice() else {
        panic!("one batch")
    };
    assert_eq!((rows_of(&batch.step_rows), rows_of(&batch.scalar_rows)), (3, 1));
}

#[test]
fn lines_all_skipped_still_move_the_offset() {
    let data = b"{\"run_id\":\"other\",\"step\":0}\nnot json\n   \n{\"run_id\":\"r\",\"st";
    let chunk = convert_chunk(data, "r", 50, 1 << 20).unwrap();
    assert_eq!(
        (chunk.lines, chunk.consumed),
        (3, data.len() - b"{\"run_id\":\"r\",\"st".len())
    );
    assert_eq!(
        (chunk.converted.lines_skipped, chunk.converted.batch.num_rows()),
        (2, 0)
    );
    assert_eq!(chunk.converted.batch.schema(), convert::schema());
    let decoded = through_ingest(&chunk.converted.batch, "r", chunk.consumed as i64).unwrap();
    assert!(decoded.iter().all(|batch| rows_of(&batch.step_rows) == 0));
}

#[test]
fn a_record_left_out_is_named_by_its_line_and_field() {
    let lines: [&[u8]; 3] = [
        b"{\"run_id\":\"r\",\"step\":-1}",
        b"{\"run_id\":\"r\",\"step\":1}",
        b"{\"run_id\":\"r\",\"rank\":1.0,\"step\":2}",
    ];
    let converted = convert_lines(lines, "r").unwrap();
    assert_eq!(converted.lines_left_out, 2);
    let named: Vec<(usize, &str)> = converted.left_out.iter().map(|left| (left.line, left.field)).collect();
    assert_eq!(named, vec![(0, "step"), (2, "rank")]);
    assert_eq!(converted.training_steps, vec![1]);
}

/// More lines than cases.json holds, each with what today's `flight.py` made of it (see the module).
const MORE: &str = r#"[
{"name":"x_utf16_le","about":"a UTF-16-LE line with no byte order mark","run_id":"fr-x-utf16-le","line_hex":"7b00220073006300680065006d0061005f00760065007200730069006f006e0022003a0031002c002200720075006e005f006900640022003a002200660072002d0078002d00750074006600310036002d006c00650022002c002200720061006e006b0022003a0030002c00220061007400740065006d007000740022003a0031003700360034003200300031003600300030003000300030002c002200730074006500700022003a0030002c0022007400730022003a0031002e0035002c00220067007200610064005f006e006f0072006d0022003a0030002e00320035007d00","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf16-le","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_utf16_be","about":"a UTF-16-BE line","run_id":"fr-x-utf16-be","line_hex":"007b00220073006300680065006d0061005f00760065007200730069006f006e0022003a0031002c002200720075006e005f006900640022003a002200660072002d0078002d00750074006600310036002d006200650022002c002200720061006e006b0022003a0030002c00220061007400740065006d007000740022003a0031003700360034003200300031003600300030003000300030002c002200730074006500700022003a0030002c0022007400730022003a0031002e0035002c00220067007200610064005f006e006f0072006d0022003a0030002e00320035007d","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf16-be","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_utf16_bom","about":"a UTF-16 line with its byte order mark","run_id":"fr-x-utf16-bom","line_hex":"fffe7b00220073006300680065006d0061005f00760065007200730069006f006e0022003a0031002c002200720075006e005f006900640022003a002200660072002d0078002d00750074006600310036002d0062006f006d0022002c002200720061006e006b0022003a0030002c00220061007400740065006d007000740022003a0031003700360034003200300031003600300030003000300030002c002200730074006500700022003a0030002c0022007400730022003a0031002e0035002c00220067007200610064005f006e006f0072006d0022003a0030002e00320035007d00","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf16-bom","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_utf32_le","about":"a UTF-32-LE line","run_id":"fr-x-utf32-le","line_hex":"7b00000022000000730000006300000068000000650000006d000000610000005f00000076000000650000007200000073000000690000006f0000006e000000220000003a000000310000002c0000002200000072000000750000006e0000005f0000006900000064000000220000003a0000002200000066000000720000002d000000780000002d00000075000000740000006600000033000000320000002d0000006c00000065000000220000002c0000002200000072000000610000006e0000006b000000220000003a000000300000002c00000022000000610000007400000074000000650000006d0000007000000074000000220000003a000000310000003700000036000000340000003200000030000000310000003600000030000000300000003000000030000000300000002c0000002200000073000000740000006500000070000000220000003a000000300000002c000000220000007400000073000000220000003a000000310000002e000000350000002c00000022000000670000007200000061000000640000005f0000006e0000006f000000720000006d000000220000003a000000300000002e00000032000000350000007d000000","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf32-le","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_utf32_be","about":"a UTF-32-BE line","run_id":"fr-x-utf32-be","line_hex":"0000007b00000022000000730000006300000068000000650000006d000000610000005f00000076000000650000007200000073000000690000006f0000006e000000220000003a000000310000002c0000002200000072000000750000006e0000005f0000006900000064000000220000003a0000002200000066000000720000002d000000780000002d00000075000000740000006600000033000000320000002d0000006200000065000000220000002c0000002200000072000000610000006e0000006b000000220000003a000000300000002c00000022000000610000007400000074000000650000006d0000007000000074000000220000003a000000310000003700000036000000340000003200000030000000310000003600000030000000300000003000000030000000300000002c0000002200000073000000740000006500000070000000220000003a000000300000002c000000220000007400000073000000220000003a000000310000002e000000350000002c00000022000000670000007200000061000000640000005f0000006e0000006f000000720000006d000000220000003a000000300000002e00000032000000350000007d","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf32-be","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_utf32_bom","about":"a UTF-32 line with its byte order mark","run_id":"fr-x-utf32-bom","line_hex":"fffe00007b00000022000000730000006300000068000000650000006d000000610000005f00000076000000650000007200000073000000690000006f0000006e000000220000003a000000310000002c0000002200000072000000750000006e0000005f0000006900000064000000220000003a0000002200000066000000720000002d000000780000002d00000075000000740000006600000033000000320000002d000000620000006f0000006d000000220000002c0000002200000072000000610000006e0000006b000000220000003a000000300000002c00000022000000610000007400000074000000650000006d0000007000000074000000220000003a000000310000003700000036000000340000003200000030000000310000003600000030000000300000003000000030000000300000002c0000002200000073000000740000006500000070000000220000003a000000300000002c000000220000007400000073000000220000003a000000310000002e000000350000002c00000022000000670000007200000061000000640000005f0000006e0000006f000000720000006d000000220000003a000000300000002e00000032000000350000007d000000","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf32-bom","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_utf16_odd_length","about":"an odd length is not UTF-16","run_id":"fr-x-utf16-odd-length","line_hex":"7b00220073006300680065006d0061005f00760065007200730069006f006e0022003a0031002c002200720075006e005f006900640022003a002200660072002d0078002d00750074006600310036002d006f00640064002d006c0065006e0067007400680022002c002200720061006e006b0022003a0030002c00220061007400740065006d007000740022003a0031003700360034003200300031003600300030003000300030002c002200730074006500700022003a0030002c0022007400730022003a0031002e0035002c00220067007200610064005f006e006f0072006d0022003a0030002e00320035007d0020","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_utf16_spaces","about":"spaces in UTF-16 are not blank to bytes.strip","run_id":"fr-x-utf16-spaces","line_hex":"200020002000","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_utf16_lone_surrogate","about":"a lone surrogate in UTF-16 text","run_id":"fr-x-utf16-lone-surrogate","line_hex":"7b00220073006300680065006d0061005f00760065007200730069006f006e0022003a0031002c002200720075006e005f006900640022003a002200660072002d0078002d00750074006600310036002d006c006f006e0065002d0073007500720072006f00670061007400650022002c002200720061006e006b0022003a0030002c00220061007400740065006d007000740022003a0031003700360034003200300031003600300030003000300030002c002200730074006500700022003a0030002c0022007400730022003a0031002e0035002c00220067007200610064005f006e006f0072006d0022003a0030002e00320035002c002200780022003a00220000de22007d00","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf16-lone-surrogate","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ude00\"}"}},
{"name":"x_utf32_surrogates_unpaired","about":"two surrogates in UTF-32 stay two code points","run_id":"fr-x-utf32-surrogates-unpaired","line_hex":"7b00000022000000730000006300000068000000650000006d000000610000005f00000076000000650000007200000073000000690000006f0000006e000000220000003a000000310000002c0000002200000072000000750000006e0000005f0000006900000064000000220000003a0000002200000066000000720000002d000000780000002d00000075000000740000006600000033000000320000002d000000730000007500000072000000720000006f00000067000000610000007400000065000000730000002d000000750000006e000000700000006100000069000000720000006500000064000000220000002c0000002200000072000000610000006e0000006b000000220000003a000000300000002c00000022000000610000007400000074000000650000006d0000007000000074000000220000003a000000310000003700000036000000340000003200000030000000310000003600000030000000300000003000000030000000300000002c0000002200000073000000740000006500000070000000220000003a000000300000002c000000220000007400000073000000220000003a000000310000002e000000350000002c00000022000000670000007200000061000000640000005f0000006e0000006f000000720000006d000000220000003a000000300000002e00000032000000350000002c0000002200000078000000220000003a000000220000003dd8000000de0000220000007d000000","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-utf32-surrogates-unpaired","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ud83d\\ude00\"}"}},
{"name":"x_utf32_past_10ffff","about":"a code point past U+10FFFF is not UTF-32","run_id":"fr-x-utf32-past-10ffff","line_hex":"7b00000022000000730000006300000068000000650000006d000000610000005f00000076000000650000007200000073000000690000006f0000006e000000220000003a000000310000002c0000002200000072000000750000006e0000005f0000006900000064000000220000003a0000002200000066000000720000002d000000780000002d00000075000000740000006600000033000000320000002d000000700000006100000073000000740000002d000000310000003000000066000000660000006600000066000000220000002c0000002200000072000000610000006e0000006b000000220000003a000000300000002c00000022000000610000007400000074000000650000006d0000007000000074000000220000003a000000310000003700000036000000340000003200000030000000310000003600000030000000300000003000000030000000300000002c0000002200000073000000740000006500000070000000220000003a000000300000002c000000220000007400000073000000220000003a000000310000002e000000350000002c00000022000000670000007200000061000000640000005f0000006e0000006f000000720000006d000000220000003a000000300000002e00000032000000350000002c0000002200000078000000220000003a0000002200000000001100220000007d000000","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_raw_utf8_surrogate","about":"a surrogate written in UTF-8 is read (surrogatepass) and travels","run_id":"fr-x-raw-utf8-surrogate","line_hex":"7b22736368656d615f76657273696f6e223a312c2272756e5f6964223a2266722d782d7261772d757466382d737572726f67617465222c2272616e6b223a302c22617474656d7074223a313736343230313630303030302c2273746570223a302c227473223a312e352c22677261645f6e6f726d223a302e32352c2278223a22eda080227d","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-raw-utf8-surrogate","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ud800\"}"}},
{"name":"x_raw_utf8_surrogate_in_a_list","about":"the same in weights_unchanged: Arrow refuses it","run_id":"fr-x-raw-utf8-surrogate-in-a-list","line_hex":"7b22736368656d615f76657273696f6e223a312c2272756e5f6964223a2266722d782d7261772d757466382d737572726f676174652d696e2d612d6c697374222c2272616e6b223a302c22617474656d7074223a313736343230313630303030302c2273746570223a302c227473223a312e352c22677261645f6e6f726d223a302e32352c22776569676874735f756e6368616e676564223a5b2261222c22eda080225d7d","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["weights_unchanged"],"row":{"schema_version":2,"run_id":"fr-x-raw-utf8-surrogate-in-a-list","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"weights_unchanged\":[\"a\",\"\\ud800\"]}"}},
{"name":"x_raw_utf8_surrogate_pair","about":"two UTF-8 surrogates stay two code points","run_id":"fr-x-raw-utf8-surrogate-pair","line_hex":"7b22736368656d615f76657273696f6e223a312c2272756e5f6964223a2266722d782d7261772d757466382d737572726f676174652d70616972222c2272616e6b223a302c22617474656d7074223a313736343230313630303030302c2273746570223a302c227473223a312e352c22677261645f6e6f726d223a302e32352c2278223a22eda0bdedb880227d","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-raw-utf8-surrogate-pair","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ud83d\\ude00\"}"}},
{"name":"x_two_byte_order_marks","about":"a second byte order mark is not whitespace","run_id":"fr-x-two-byte-order-marks","line":"\ufeff\ufeff{\"schema_version\":1,\"run_id\":\"fr-x-two-byte-order-marks\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_overlong_utf8","about":"an overlong UTF-8 form is not UTF-8","run_id":"fr-x-overlong-utf8","line_hex":"7b22736368656d615f76657273696f6e223a312c2272756e5f6964223a2266722d782d6f7665726c6f6e672d75746638222c2272616e6b223a302c22617474656d7074223a313736343230313630303030302c2273746570223a302c227473223a312e352c22677261645f6e6f726d223a302e32352c2278223a22c0af227d","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_escaped_pair","about":"a high and a low surrogate escape are one code point","run_id":"fr-x-escaped-pair","line":"{\"schema_version\":1,\"run_id\":\"fr-x-escaped-pair\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"\\ud83d\\ude00\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-escaped-pair","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ud83d\\ude00\"}"}},
{"name":"x_escaped_high_then_letter","about":"a high escape before another escape stays alone","run_id":"fr-x-escaped-high-then-letter","line":"{\"schema_version\":1,\"run_id\":\"fr-x-escaped-high-then-letter\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"\\ud83d\\u0041\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-escaped-high-then-letter","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ud83dA\"}"}},
{"name":"x_escaped_low_then_high","about":"a low then a high escape: two lone surrogates","run_id":"fr-x-escaped-low-then-high","line":"{\"schema_version\":1,\"run_id\":\"fr-x-escaped-low-then-high\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"\\uDE00\\uD83D\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-escaped-low-then-high","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"\\ude00\\ud83d\"}"}},
{"name":"x_escaped_pair_as_a_map_name","about":"a pair escape in a scalars name is held","run_id":"fr-x-escaped-pair-as-a-map-name","line":"{\"schema_version\":1,\"run_id\":\"fr-x-escaped-pair-as-a-map-name\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{\"\\ud83d\\ude00\":1}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-escaped-pair-as-a-map-name","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"scalars":[["\ud83d\ude00",1.0]],"record_version":1}},
{"name":"x_lone_surrogate_as_a_map_name","about":"a lone surrogate in a scalars name travels alone, moved","run_id":"fr-x-lone-surrogate-as-a-map-name","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lone-surrogate-as-a-map-name\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{\"\\ud800\":1,\"ok\":2}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["scalars"],"row":{"schema_version":2,"run_id":"fr-x-lone-surrogate-as-a-map-name","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"scalars":[["ok",2.0]],"record_version":1,"extra_json":"{\"scalars\":{\"\\ud800\":1}}"}},
{"name":"x_lone_surrogate_as_a_layer_name","about":"a layers name Arrow cannot hold travels whole, moved","run_id":"fr-x-lone-surrogate-as-a-layer-name","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lone-surrogate-as-a-layer-name\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"layers\":{\"\\ud800\":{\"mean\":1},\"b\":{\"mean\":2}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["layers"],"row":{"schema_version":2,"run_id":"fr-x-lone-surrogate-as-a-layer-name","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"layers":[["b",{"mean":2.0}]],"record_version":1,"extra_json":"{\"layers\":{\"\\ud800\":{\"mean\":1}}}"}},
{"name":"x_lone_surrogate_as_a_grad_norms_name","about":"grad_norms: a name Arrow cannot hold is not held as null","run_id":"fr-x-lone-surrogate-as-a-grad-norms-name","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lone-surrogate-as-a-grad-norms-name\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"grad_norms\":{\"\\ud800\":1,\"b\":true}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["grad_norms"],"row":{"schema_version":2,"run_id":"fr-x-lone-surrogate-as-a-grad-norms-name","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"grad_norms":[["b",null]],"record_version":1,"extra_json":"{\"grad_norms\":{\"b\":true,\"\\ud800\":1}}"}},
{"name":"x_lone_surrogate_in_a_probe_label","about":"a probe label Arrow cannot hold keeps its map in probe_json","run_id":"fr-x-lone-surrogate-in-a-probe-label","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lone-surrogate-in-a-probe-label\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"attention\":{\"\\ud800\":{\"map\":[[0.5]]}}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-lone-surrogate-in-a-probe-label","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"attention\":{\"\\ud800\":{\"map\":[[0.5]]}}}","record_version":1}},
{"name":"x_control_character","about":"a tab inside a string refuses the line","run_id":"fr-x-control-character","line":"{\"schema_version\":1,\"run_id\":\"fr-x-control-character\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"a\tb\"}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_delete_character","about":"U+007F is not a control character to JSON","run_id":"fr-x-delete-character","line":"{\"schema_version\":1,\"run_id\":\"fr-x-delete-character\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"a\u007fb\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-delete-character","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"a\\u007fb\"}"}},
{"name":"x_vertical_tab_line","about":"a vertical tab alone is blank to bytes.strip","run_id":"fr-x-vertical-tab-line","line":"\u000b","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_form_feed_after","about":"a form feed after the record is not JSON whitespace","run_id":"fr-x-form-feed-after","line":"{\"schema_version\":1,\"run_id\":\"fr-x-form-feed-after\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}\f","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_tab_before","about":"a tab before the record is","run_id":"fr-x-tab-before","line":"\t{\"schema_version\":1,\"run_id\":\"fr-x-tab-before\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-tab-before","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1}},
{"name":"x_nul_after","about":"a NUL byte after the record","run_id":"fr-x-nul-after","line_hex":"7b22736368656d615f76657273696f6e223a312c2272756e5f6964223a2266722d782d6e756c2d6166746572222c2272616e6b223a302c22617474656d7074223a313736343230313630303030302c2273746570223a302c227473223a312e352c22677261645f6e6f726d223a302e32357d00","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_trailing_comma","about":"a trailing comma","run_id":"fr-x-trailing-comma","line":"{\"schema_version\":1,\"run_id\":\"fr-x-trailing-comma\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_leading_zero","about":"01 is not a number","run_id":"fr-x-leading-zero","line":"{\"schema_version\":1,\"run_id\":\"fr-x-leading-zero\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":01}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_bare_point","about":"1. is not a number","run_id":"fr-x-bare-point","line":"{\"schema_version\":1,\"run_id\":\"fr-x-bare-point\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":1.}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_bare_exponent","about":"1e is not a number","run_id":"fr-x-bare-exponent","line":"{\"schema_version\":1,\"run_id\":\"fr-x-bare-exponent\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":1e}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_plus_sign","about":"+1 is not a number","run_id":"fr-x-plus-sign","line":"{\"schema_version\":1,\"run_id\":\"fr-x-plus-sign\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":+1}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_negative_nan","about":"-NaN is not a literal","run_id":"fr-x-negative-nan","line":"{\"schema_version\":1,\"run_id\":\"fr-x-negative-nan\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":-NaN}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_lowercase_infinity","about":"infinity is not a literal","run_id":"fr-x-lowercase-infinity","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lowercase-infinity\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":infinity}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_arabic_digit","about":"a digit that is not ASCII","run_id":"fr-x-arabic-digit","line":"{\"schema_version\":1,\"run_id\":\"fr-x-arabic-digit\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\u0661}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_slash_escape","about":"an escaped slash","run_id":"fr-x-slash-escape","line":"{\"schema_version\":1,\"run_id\":\"fr-x-slash-escape\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"a\\/b\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-slash-escape","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"x\":\"a/b\"}"}},
{"name":"x_bad_escape","about":"an escape JSON does not have","run_id":"fr-x-bad-escape","line":"{\"schema_version\":1,\"run_id\":\"fr-x-bad-escape\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"\\x\"}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_short_unicode_escape","about":"a unicode escape of three digits","run_id":"fr-x-short-unicode-escape","line":"{\"schema_version\":1,\"run_id\":\"fr-x-short-unicode-escape\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"x\":\"\\u12\"}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_negative_zero","about":"-0 is the integer 0, so ts is +0.0; -0.0 is kept","run_id":"fr-x-negative-zero","line":"{\"schema_version\":1,\"run_id\":\"fr-x-negative-zero\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":-0,\"grad_norm\":-0.0}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-negative-zero","rank":0,"attempt":1764201600000,"step":0,"ts":0.0,"grad_norm":-0.0,"record_version":1}},
{"name":"x_float_text","about":"Python's float text in extra_json","run_id":"fr-x-float-text","line":"{\"schema_version\":1,\"run_id\":\"fr-x-float-text\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"zz\":[0,-0.0,1e16,1e-5,123456789.125,1e22,0.0001,2.0,100.0,1e300,5e-324,1.7976931348623157e308,0.1,1E+2,1.5e-3]}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-float-text","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"zz\":[0,-0.0,1e+16,1e-05,123456789.125,1e+22,0.0001,2.0,100.0,1e+300,5e-324,1.7976931348623157e+308,0.1,100.0,0.0015]}"}},
{"name":"x_huge_exponent","about":"an exponent of 21 digits is an infinity, or zero","run_id":"fr-x-huge-exponent","line":"{\"schema_version\":1,\"run_id\":\"fr-x-huge-exponent\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1e999999999999999999999,\"grad_norm\":1e-999999999999999999999}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-huge-exponent","rank":0,"attempt":1764201600000,"step":0,"ts":{"$float":"inf"},"grad_norm":0.0,"record_version":1}},
{"name":"x_ts_an_integer_too_large_for_a_float","about":"ts of 400 digits: an OverflowError, moved","run_id":"fr-x-ts-an-integer-too-large-for-a-float","line":"{\"schema_version\":1,\"run_id\":\"fr-x-ts-an-integer-too-large-for-a-float\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999,\"grad_norm\":0.25}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["ts"],"row":{"schema_version":2,"run_id":"fr-x-ts-an-integer-too-large-for-a-float","rank":0,"attempt":1764201600000,"step":0,"grad_norm":0.25,"record_version":1,"extra_json":"{\"ts\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999}"}},
{"name":"x_lr_an_integer_too_large_for_a_float","about":"lr: the whole list travels, moved","run_id":"fr-x-lr-an-integer-too-large-for-a-float","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lr-an-integer-too-large-for-a-float\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"lr\":[1,9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999]}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["lr"],"row":{"schema_version":2,"run_id":"fr-x-lr-an-integer-too-large-for-a-float","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"lr\":[1,9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999]}"}},
{"name":"x_lr_type_before_overflow","about":"lr: the first refusal is a type's, so not moved","run_id":"fr-x-lr-type-before-overflow","line":"{\"schema_version\":1,\"run_id\":\"fr-x-lr-type-before-overflow\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"lr\":[true,9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999]}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-lr-type-before-overflow","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"lr\":[true,9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999]}"}},
{"name":"x_scalars_too_large","about":"scalars: an entry too large travels alone, moved","run_id":"fr-x-scalars-too-large","line":"{\"schema_version\":1,\"run_id\":\"fr-x-scalars-too-large\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{\"a\":1,\"b\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["scalars"],"row":{"schema_version":2,"run_id":"fr-x-scalars-too-large","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"scalars":[["a",1.0]],"record_version":1,"extra_json":"{\"scalars\":{\"b\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999}}"}},
{"name":"x_scalars_only_too_large","about":"scalars: with nothing held the whole map travels","run_id":"fr-x-scalars-only-too-large","line":"{\"schema_version\":1,\"run_id\":\"fr-x-scalars-only-too-large\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{\"b\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["scalars"],"row":{"schema_version":2,"run_id":"fr-x-scalars-only-too-large","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"scalars\":{\"b\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999}}"}},
{"name":"x_scalars_null_and_text","about":"scalars: null is held as null, 'nan' as NaN, other text travels","run_id":"fr-x-scalars-null-and-text","line":"{\"schema_version\":1,\"run_id\":\"fr-x-scalars-null-and-text\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{\"a\":null,\"b\":\"nan\",\"c\":\"x\"}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-scalars-null-and-text","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"scalars":[["a",null],["b",{"$float":"nan"}]],"record_version":1,"extra_json":"{\"scalars\":{\"c\":\"x\"}}"}},
{"name":"x_scalars_only_a_bool","about":"scalars: a bool alone leaves an empty map","run_id":"fr-x-scalars-only-a-bool","line":"{\"schema_version\":1,\"run_id\":\"fr-x-scalars-only-a-bool\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{\"flag\":true}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-scalars-only-a-bool","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"scalars":[],"record_version":1,"extra_json":"{\"scalars\":{\"flag\":true}}"}},
{"name":"x_scalars_empty","about":"scalars: an empty map","run_id":"fr-x-scalars-empty","line":"{\"schema_version\":1,\"run_id\":\"fr-x-scalars-empty\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":{}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-scalars-empty","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"scalars":[],"record_version":1}},
{"name":"x_scalars_not_an_object","about":"scalars: a list travels whole","run_id":"fr-x-scalars-not-an-object","line":"{\"schema_version\":1,\"run_id\":\"fr-x-scalars-not-an-object\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"scalars\":[1]}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-scalars-not-an-object","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"scalars\":[1]}"}},
{"name":"x_grad_norms_mixed","about":"grad_norms: a refused entry stays as null","run_id":"fr-x-grad-norms-mixed","line":"{\"schema_version\":1,\"run_id\":\"fr-x-grad-norms-mixed\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"grad_norms\":{\"a\":1,\"b\":true,\"c\":\"inf\"}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-grad-norms-mixed","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"grad_norms":[["a",1.0],["b",null],["c",{"$float":"inf"}]],"record_version":1,"extra_json":"{\"grad_norms\":{\"b\":true}}"}},
{"name":"x_grad_norms_all_refused","about":"grad_norms: a refused entry alone stays as null","run_id":"fr-x-grad-norms-all-refused","line":"{\"schema_version\":1,\"run_id\":\"fr-x-grad-norms-all-refused\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"grad_norms\":{\"b\":true}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-grad-norms-all-refused","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"grad_norms":[["b",null]],"record_version":1,"extra_json":"{\"grad_norms\":{\"b\":true}}"}},
{"name":"x_grad_norms_empty","about":"grad_norms: an empty map","run_id":"fr-x-grad-norms-empty","line":"{\"schema_version\":1,\"run_id\":\"fr-x-grad-norms-empty\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"grad_norms\":{}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-grad-norms-empty","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"grad_norms":[],"record_version":1}},
{"name":"x_weight_norms_all_refused","about":"weight_norms: nothing held, the whole map travels","run_id":"fr-x-weight-norms-all-refused","line":"{\"schema_version\":1,\"run_id\":\"fr-x-weight-norms-all-refused\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"weight_norms\":{\"b\":true}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-weight-norms-all-refused","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"weight_norms\":{\"b\":true}}"}},
{"name":"x_update_rms_null_entry","about":"update_rms: null is held as null","run_id":"fr-x-update-rms-null-entry","line":"{\"schema_version\":1,\"run_id\":\"fr-x-update-rms-null-entry\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"update_rms\":{\"a\":null}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-update-rms-null-entry","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"update_rms":[["a",null]],"record_version":1}},
{"name":"x_moe_top_k_null","about":"moe_top_k: null travels alone","run_id":"fr-x-moe-top-k-null","line":"{\"schema_version\":1,\"run_id\":\"fr-x-moe-top-k-null\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"moe_top_k\":{\"a\":null,\"b\":1}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-moe-top-k-null","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"moe_top_k":[["b",1]],"record_version":1,"extra_json":"{\"moe_top_k\":{\"a\":null}}"}},
{"name":"x_moe_top_k_bool","about":"moe_top_k: a bool is not an integer","run_id":"fr-x-moe-top-k-bool","line":"{\"schema_version\":1,\"run_id\":\"fr-x-moe-top-k-bool\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"moe_top_k\":{\"a\":true,\"b\":1}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-moe-top-k-bool","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"moe_top_k":[["b",1]],"record_version":1,"extra_json":"{\"moe_top_k\":{\"a\":true}}"}},
{"name":"x_moe_counts_past_int64","about":"moe: a count past Int64 travels, moved","run_id":"fr-x-moe-counts-past-int64","line":"{\"schema_version\":1,\"run_id\":\"fr-x-moe-counts-past-int64\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"moe\":{\"a\":[1,9223372036854775808],\"b\":[2]}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["moe"],"row":{"schema_version":2,"run_id":"fr-x-moe-counts-past-int64","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"moe_counts":[["b",[2]]],"record_version":1,"extra_json":"{\"moe\":{\"a\":[1,9223372036854775808]}}"}},
{"name":"x_moe_counts_a_float","about":"moe: a float count travels, not moved","run_id":"fr-x-moe-counts-a-float","line":"{\"schema_version\":1,\"run_id\":\"fr-x-moe-counts-a-float\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"moe\":{\"a\":[1.0],\"b\":[2]}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-moe-counts-a-float","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"moe_counts":[["b",[2]]],"record_version":1,"extra_json":"{\"moe\":{\"a\":[1.0]}}"}},
{"name":"x_replica_spread","about":"replica_spread: lists of floats, null held, a bool refused","run_id":"fr-x-replica-spread","line":"{\"schema_version\":1,\"run_id\":\"fr-x-replica-spread\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"replica_spread\":{\"a\":[1,null,\"nan\"],\"b\":[true]}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-replica-spread","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"replica_spread":[["a",[1.0,null,{"$float":"nan"}]]],"record_version":1,"extra_json":"{\"replica_spread\":{\"b\":[true]}}"}},
{"name":"x_layers_field_too_large_null_and_unknown","about":"layers: an overflow, a null and an unknown field","run_id":"fr-x-layers-field-too-large-null-and-unknown","line":"{\"schema_version\":1,\"run_id\":\"fr-x-layers-field-too-large-null-and-unknown\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"layers\":{\"a\":{\"mean\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999,\"std\":null,\"extra\":1}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["layers"],"row":{"schema_version":2,"run_id":"fr-x-layers-field-too-large-null-and-unknown","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"layers":[["a",{}]],"record_version":1,"extra_json":"{\"layers\":{\"a\":{\"extra\":1,\"mean\":9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999,\"std\":null}}}"}},
{"name":"x_layers_nan_text_and_int","about":"layers: the sink's 'nan' and an integer field","run_id":"fr-x-layers-nan-text-and-int","line":"{\"schema_version\":1,\"run_id\":\"fr-x-layers-nan-text-and-int\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"layers\":{\"a\":{\"mean\":\"nan\",\"std\":1,\"abs_max\":-0,\"zero_frac\":\"inf\"}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-layers-nan-text-and-int","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"layers":[["a",{"mean":{"$float":"nan"},"std":1.0,"abs_max":0.0,"zero_frac":{"$float":"inf"}}]],"record_version":1}},
{"name":"x_layers_empty","about":"layers: an empty map","run_id":"fr-x-layers-empty","line":"{\"schema_version\":1,\"run_id\":\"fr-x-layers-empty\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"layers\":{}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-layers-empty","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"layers":[],"record_version":1}},
{"name":"x_layers_a_list","about":"layers: a list travels whole","run_id":"fr-x-layers-a-list","line":"{\"schema_version\":1,\"run_id\":\"fr-x-layers-a-list\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"layers\":[1]}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-layers-a-list","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"layers\":[1]}"}},
{"name":"x_moe_stats_float_and_past_int64","about":"moe_stats: 16.0 is not Int64; past Int64 is moved","run_id":"fr-x-moe-stats-float-and-past-int64","line":"{\"schema_version\":1,\"run_id\":\"fr-x-moe-stats-float-and-past-int64\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"moe_stats\":{\"a\":{\"routed_tokens\":16.0,\"dead_experts\":9223372036854775808}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":["moe_stats"],"row":{"schema_version":2,"run_id":"fr-x-moe-stats-float-and-past-int64","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"moe_stats":[["a",{}]],"record_version":1,"extra_json":"{\"moe_stats\":{\"a\":{\"dead_experts\":9223372036854775808,\"routed_tokens\":16.0}}}"}},
{"name":"x_probe_not_an_object","about":"a probe that is a list is all probe_json","run_id":"fr-x-probe-not-an-object","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-not-an-object\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":[1,2]}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-not-an-object","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"[1,2]","record_version":1}},
{"name":"x_probe_map_not_float32","about":"a map of 0.1 stays; one of exact values and the sink's text moves","run_id":"fr-x-probe-map-not-float32","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-map-not-float32\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"attention\":{\"a\":{\"map\":[[0.1]],\"x\":1},\"b\":{\"map\":[[0.5,\"nan\",1e400,16777216,-0.0]]}}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-map-not-float32","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"attention\":{\"a\":{\"map\":[[0.1]],\"x\":1},\"b\":{}}}","probe_maps":[["b",[[0.5,{"$float":"nan"},{"$float":"inf"},16777216.0,-0.0]]]],"record_version":1}},
{"name":"x_probe_map_integer_past_float32","about":"16777217 is not exactly a float32","run_id":"fr-x-probe-map-integer-past-float32","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-map-integer-past-float32\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"attention\":{\"a\":{\"map\":[[16777217]]}}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-map-integer-past-float32","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"attention\":{\"a\":{\"map\":[[16777217]]}}}","record_version":1}},
{"name":"x_probe_map_past_float32_range","about":"1e39 is past float32's range","run_id":"fr-x-probe-map-past-float32-range","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-map-past-float32-range\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"attention\":{\"a\":{\"map\":[[1e39]]}}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-map-past-float32-range","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"attention\":{\"a\":{\"map\":[[1e+39]]}}}","record_version":1}},
{"name":"x_probe_map_empty_grid","about":"an empty map moves","run_id":"fr-x-probe-map-empty-grid","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-map-empty-grid\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"attention\":{\"a\":{\"map\":[]}}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-map-empty-grid","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"attention\":{\"a\":{}}}","probe_maps":[["a",[]]],"record_version":1}},
{"name":"x_probe_histograms_out_of_order","about":"histograms whose keys are not in order all stay","run_id":"fr-x-probe-histograms-out-of-order","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-histograms-out-of-order\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"histograms\":{\"a\":{\"lo\":0,\"hi\":1,\"counts\":[1],\"nonfinite\":0},\"b\":{\"hi\":1,\"lo\":0,\"counts\":[1],\"nonfinite\":0}}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-histograms-out-of-order","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"histograms\":{\"a\":{\"lo\":0,\"hi\":1,\"counts\":[1],\"nonfinite\":0},\"b\":{\"hi\":1,\"lo\":0,\"counts\":[1],\"nonfinite\":0}}}","record_version":1}},
{"name":"x_probe_histograms_empty","about":"an empty histograms stays","run_id":"fr-x-probe-histograms-empty","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-histograms-empty\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"histograms\":{}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-histograms-empty","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"histograms\":{}}","record_version":1}},
{"name":"x_probe_histograms_held","about":"histograms held, with text lo","run_id":"fr-x-probe-histograms-held","line":"{\"schema_version\":1,\"run_id\":\"fr-x-probe-histograms-held\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"probe\":{\"step\":1,\"histograms\":{\"a\":{\"lo\":\"-inf\",\"hi\":2,\"counts\":[1,2],\"nonfinite\":3}},\"z\":null}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-probe-histograms-held","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"probe_json":"{\"step\":1,\"z\":null}","probe_histograms":[["a",{"lo":{"$float":"-inf"},"hi":2.0,"counts":[1,2],"nonfinite":3}]],"record_version":1}},
{"name":"x_data_nan_and_infinity","about":"data_json: non-finite floats are the sink's text","run_id":"fr-x-data-nan-and-infinity","line":"{\"schema_version\":1,\"run_id\":\"fr-x-data-nan-and-infinity\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"data\":{\"b\":NaN,\"a\":[Infinity]}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-data-nan-and-infinity","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"data_json":"{\"a\":[\"inf\"],\"b\":\"nan\"}","record_version":1}},
{"name":"x_data_a_number","about":"data_json of a plain number","run_id":"fr-x-data-a-number","line":"{\"schema_version\":1,\"run_id\":\"fr-x-data-a-number\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"data\":5}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-data-a-number","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"data_json":"5","record_version":1}},
{"name":"x_checkpoint_and_system","about":"checkpoint_json and system_json, sorted","run_id":"fr-x-checkpoint-and-system","line":"{\"schema_version\":1,\"run_id\":\"fr-x-checkpoint-and-system\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"checkpoint\":{\"z\":1,\"a\":{\"y\":2,\"b\":3}},\"system\":{\"gpu\":[{\"t\":1}]}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-checkpoint-and-system","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"checkpoint_json":"{\"a\":{\"b\":3,\"y\":2},\"z\":1}","system_json":"{\"gpu\":[{\"t\":1}]}","record_version":1}},
{"name":"x_seq_and_record_on_a_step_record","about":"on a step record seq and record travel","run_id":"fr-x-seq-and-record-on-a-step-record","line":"{\"schema_version\":1,\"run_id\":\"fr-x-seq-and-record-on-a-step-record\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"seq\":1,\"record\":\"x\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-seq-and-record-on-a-step-record","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"record\":\"x\",\"seq\":1}"}},
{"name":"x_scalar_only_nulls","about":"a scalar-only record's ts and grad_norm null travel","run_id":"fr-x-scalar-only-nulls","line":"{\"schema_version\":2,\"record\":\"scalars\",\"run_id\":\"fr-x-scalar-only-nulls\",\"step\":0,\"seq\":1,\"ts\":null,\"grad_norm\":null,\"scalars\":{\"a\":1}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-scalar-only-nulls","rank":0,"attempt":0,"step":0,"scalars":[["a",1.0]],"seq":1,"record_version":2,"extra_json":"{\"grad_norm\":null,\"ts\":null}"}},
{"name":"x_scalar_only_no_seq","about":"a scalar-only record with no seq is left out","run_id":"fr-x-scalar-only-no-seq","line":"{\"schema_version\":2,\"record\":\"scalars\",\"run_id\":\"fr-x-scalar-only-no-seq\",\"step\":0}","skipped":0,"left_out":1,"left_out_fields":[[0,"seq"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_scalar_only_negative_seq","about":"a negative seq is left out","run_id":"fr-x-scalar-only-negative-seq","line":"{\"schema_version\":2,\"record\":\"scalars\",\"run_id\":\"fr-x-scalar-only-negative-seq\",\"step\":0,\"seq\":-1}","skipped":0,"left_out":1,"left_out_fields":[[0,"seq"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_schema_version_text","about":"schema_version as text is left out","run_id":"fr-x-schema-version-text","line":"{\"schema_version\":\"1\",\"run_id\":\"fr-x-schema-version-text\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":1,"left_out_fields":[[0,"schema_version"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_schema_version_true","about":"schema_version true is left out","run_id":"fr-x-schema-version-true","line":"{\"schema_version\":true,\"run_id\":\"fr-x-schema-version-true\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":1,"left_out_fields":[[0,"schema_version"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_schema_version_null","about":"schema_version null is left out","run_id":"fr-x-schema-version-null","line":"{\"schema_version\":null,\"run_id\":\"fr-x-schema-version-null\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":1,"left_out_fields":[[0,"schema_version"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_schema_version_whole_float","about":"schema_version 1.0 is left out","run_id":"fr-x-schema-version-whole-float","line":"{\"schema_version\":1.0,\"run_id\":\"fr-x-schema-version-whole-float\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":1,"left_out_fields":[[0,"schema_version"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_schema_version_past_int32","about":"schema_version past Int32 is left out","run_id":"fr-x-schema-version-past-int32","line":"{\"schema_version\":2147483648,\"run_id\":\"fr-x-schema-version-past-int32\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":1,"left_out_fields":[[0,"schema_version"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_schema_version_negative","about":"schema_version -1 is sent with that row version","run_id":"fr-x-schema-version-negative","line":"{\"schema_version\":-1,\"run_id\":\"fr-x-schema-version-negative\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":-1,"run_id":"fr-x-schema-version-negative","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":-1}},
{"name":"x_schema_version_zero","about":"schema_version 0","run_id":"fr-x-schema-version-zero","line":"{\"schema_version\":0,\"run_id\":\"fr-x-schema-version-zero\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-schema-version-zero","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":0}},
{"name":"x_rank_true","about":"rank true is left out","run_id":"fr-x-rank-true","line":"{\"schema_version\":1,\"run_id\":\"fr-x-rank-true\",\"rank\":true,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":0,"left_out":1,"left_out_fields":[[0,"rank"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_rank_and_attempt_absent","about":"no rank and no attempt: 0 and 0","run_id":"fr-x-rank-and-attempt-absent","line":"{\"run_id\":\"fr-x-rank-and-attempt-absent\",\"step\":5}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[5],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-rank-and-attempt-absent","rank":0,"attempt":0,"step":5}},
{"name":"x_step_absent","about":"no step is left out","run_id":"fr-x-step-absent","line":"{\"run_id\":\"fr-x-step-absent\"}","skipped":0,"left_out":1,"left_out_fields":[[0,"step"]],"training_steps":[],"moved":[],"row":null},
{"name":"x_run_id_given_twice","about":"the last run_id is the record's","run_id":"fr-x-run-id-given-twice","line":"{\"run_id\":\"x\",\"step\":0,\"run_id\":\"fr-x-run-id-given-twice\"}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-run-id-given-twice","rank":0,"attempt":0,"step":0}},
{"name":"x_run_id_not_text","about":"a run_id that is a number","run_id":"fr-x-run-id-not-text","line":"{\"run_id\":1,\"step\":0}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_key_given_three_times","about":"a key three times: the last value, the first place","run_id":"fr-x-key-given-three-times","line":"{\"schema_version\":1,\"run_id\":\"fr-x-key-given-three-times\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"custom\":{\"b\":1,\"a\":2,\"b\":3,\"c\":4,\"b\":5,\"d\":6,\"e\":7,\"f\":8,\"g\":9,\"h\":10,\"b\":11}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-key-given-three-times","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"custom\":{\"a\":2,\"b\":11,\"c\":4,\"d\":6,\"e\":7,\"f\":8,\"g\":9,\"h\":10}}"}},
{"name":"x_large_object_with_a_repeat","about":"a repeat in an object of more than eight keys","run_id":"fr-x-large-object-with-a-repeat","line":"{\"schema_version\":1,\"run_id\":\"fr-x-large-object-with-a-repeat\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"layers\":{\"l0\":{\"mean\":0},\"l1\":{\"mean\":1},\"l2\":{\"mean\":2},\"l3\":{\"mean\":3},\"l4\":{\"mean\":4},\"l5\":{\"mean\":5},\"l6\":{\"mean\":6},\"l7\":{\"mean\":7},\"l8\":{\"mean\":8},\"l9\":{\"mean\":9},\"l10\":{\"mean\":10},\"l11\":{\"mean\":11},\"l3\":{\"mean\":99}}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-large-object-with-a-repeat","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"layers":[["l0",{"mean":0.0}],["l1",{"mean":1.0}],["l2",{"mean":2.0}],["l3",{"mean":99.0}],["l4",{"mean":4.0}],["l5",{"mean":5.0}],["l6",{"mean":6.0}],["l7",{"mean":7.0}],["l8",{"mean":8.0}],["l9",{"mean":9.0}],["l10",{"mean":10.0}],["l11",{"mean":11.0}]],"record_version":1}},
{"name":"x_non_ascii_key_order","about":"keys sorted by code point, a surrogate before U+E000 and after U+D7FF","run_id":"fr-x-non-ascii-key-order","line":"{\"schema_version\":1,\"run_id\":\"fr-x-non-ascii-key-order\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25,\"custom\":{\"\ue000\":1,\"\\ud800\":2,\"\ud7ff\":3,\"\ud83d\ude00\":4,\"a\":5}}","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-non-ascii-key-order","rank":0,"attempt":1764201600000,"step":0,"ts":1.5,"grad_norm":0.25,"record_version":1,"extra_json":"{\"custom\":{\"a\":5,\"\\ud7ff\":3,\"\\ud800\":2,\"\\ue000\":1,\"\\ud83d\\ude00\":4}}"}},
{"name":"x_whitespace_inside","about":"JSON whitespace between tokens","run_id":"fr-x-whitespace-inside","line":"{ \"run_id\" :\t\"fr-x-whitespace-inside\" ,\r\n\"step\": 0 , \"lr\" : [ 1 , 2 ] }","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[0],"moved":[],"row":{"schema_version":2,"run_id":"fr-x-whitespace-inside","rank":0,"attempt":0,"step":0,"lr":[1.0,2.0]}},
{"name":"x_empty_line","about":"an empty line is passed over","run_id":"fr-x-empty-line","line":"","skipped":0,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_just_a_string","about":"a JSON string is not an object","run_id":"fr-x-just-a-string","line":"\"abc\"","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null},
{"name":"x_two_objects","about":"two objects on a line","run_id":"fr-x-two-objects","line":"{\"schema_version\":1,\"run_id\":\"fr-x-two-objects\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}{\"schema_version\":1,\"run_id\":\"fr-x-two-objects\",\"rank\":0,\"attempt\":1764201600000,\"step\":0,\"ts\":1.5,\"grad_norm\":0.25}","skipped":1,"left_out":0,"left_out_fields":[],"training_steps":[],"moved":[],"row":null}
]"#;

#[test]
fn more_lines_give_the_sender_s_row_and_counts() {
    let more: Vec<Value> = serde_json::from_str(MORE).expect("MORE is JSON");
    assert!(more.len() >= 100);
    let differences: Vec<String> = more.iter().flat_map(check_conversion).collect();
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

fn record_with(key_and_value: &str) -> Vec<u8> {
    format!("{{\"run_id\":\"r\",\"step\":0,{key_and_value}}}").into_bytes()
}

fn extra_json_of(line: &[u8]) -> Option<String> {
    let converted = convert_lines([line], "r").unwrap();
    if converted.batch.num_rows() == 0 {
        return None;
    }
    let row = encoded_row(&converted.batch, 0);
    Some(row["extra_json"].as_str().unwrap().to_string())
}

#[test]
fn an_integer_of_4300_digits_is_kept_and_one_of_4301_refuses_the_line() {
    // Python 3.12.3 (measured Nov 28, 2026): int() takes 4,300 digits and refuses 4,301, sign apart.
    for digits in [format!("7{}", "0".repeat(4299)), format!("-7{}", "0".repeat(4299))] {
        let line = record_with(&format!("\"big\":{digits}"));
        assert_eq!(extra_json_of(&line), Some(format!("{{\"big\":{digits}}}")));
    }
    let line = record_with(&format!("\"big\":7{}", "0".repeat(4300)));
    let converted = convert_lines([line.as_slice()], "r").unwrap();
    assert_eq!((converted.lines_skipped, converted.batch.num_rows()), (1, 0));
    assert_eq!(convert::MAX_INT_DIGITS, 4300);
}

#[test]
fn a_line_nested_past_the_limit_is_skipped_and_counted() {
    // The record's own object is one level: an array nested MAX_DEPTH - 1 deep inside it is read.
    let inner = convert::MAX_DEPTH - 1;
    let deep = format!("{}{}", "[".repeat(inner), "]".repeat(inner));
    let line = record_with(&format!("\"deep\":{deep}"));
    assert_eq!(extra_json_of(&line), Some(format!("{{\"deep\":{deep}}}")));
    let deeper = format!("{}{}", "[".repeat(inner + 1), "]".repeat(inner + 1));
    let line = record_with(&format!("\"deep\":{deeper}"));
    let converted = convert_lines([line.as_slice()], "r").unwrap();
    assert_eq!((converted.lines_skipped, converted.batch.num_rows()), (1, 0));
    // The same for objects, and a line of a million brackets is refused without overflowing the stack.
    let objects = format!("{}1{}", "{\"a\":".repeat(inner), "}".repeat(inner));
    assert!(extra_json_of(&record_with(&format!("\"deep\":{objects}"))).is_some());
    let huge = "[".repeat(1_000_000);
    assert_eq!(convert_lines([huge.as_bytes()], "r").unwrap().lines_skipped, 1);
}

/// An object of `count` keys `k0`, `k1`, ... whose key `k1` is given again last, with the value 7.
fn many_keys(count: usize) -> String {
    let mut text: String = (0..count).map(|at| format!("\"k{at}\":{at},")).collect();
    text.push_str("\"k1\":7");
    format!("{{{text}}}")
}

#[test]
fn a_key_given_twice_among_many_takes_linear_time() {
    // 200,000 keys with one repeat, at the top level and inside scalars. With a rescan of every key kept
    // for every entry, 80,000 keys took 6.1 s and 380,000 took 126 s in a release build (the round-1 code,
    // measured by the coordinator's reviewer); Python reads either in under 0.1 s. The bound is loose for
    // a debug build on a loaded runner.
    let count = 200_000;
    let object = many_keys(count);
    let top = format!("{{\"run_id\":\"r\",\"step\":0,{}}}", &object[1..object.len() - 1]);
    let scalars = record_with(&format!("\"scalars\":{object}"));
    let start = Instant::now();
    let converted = convert_lines([top.as_bytes(), scalars.as_slice()], "r").unwrap();
    let took = start.elapsed();
    assert!(took.as_secs_f64() < 30.0, "{count} keys took {took:?}");
    assert_eq!(converted.batch.num_rows(), 2);
    // The last value at the first place: k1 is second, and 7.
    let extra: Value = serde_json::from_str(encoded_row(&converted.batch, 0)["extra_json"].as_str().unwrap()).unwrap();
    assert_eq!(extra.as_object().unwrap().len(), count);
    assert_eq!(extra["k1"], 7);
    let scalars = &encoded_row(&converted.batch, 1)["scalars"];
    assert_eq!(scalars.as_array().unwrap().len(), count);
    assert_eq!(scalars[1], json!(["k1", 7.0]));
    assert_eq!(scalars[2], json!(["k2", 2.0]));
}

#[test]
fn the_text_columns_are_python_s_text() {
    // Not required (Q2 (a) compares values), but the writer gives Python's bytes for every case here.
    let line = record_with(
        "\"zz\":[0,-0.0,1e16,1e-5,123456789.125,1e22,0.0001,2.0,100.0,1e300,5e-324,0.1,1E+2,1.5e-3,-2.5e-7]",
    );
    assert_eq!(
        extra_json_of(&line).unwrap(),
        "{\"zz\":[0,-0.0,1e+16,1e-05,123456789.125,1e+22,0.0001,2.0,100.0,1e+300,5e-324,0.1,100.0,0.0015,-2.5e-07]}"
    );
    // Python's repr at an exact tie between two shortest texts: the even last digit (float32 values).
    let line = record_with("\"zz\":[-1.21747589111328125,1866301781974575.25,0.125,2.5e-1,1.0000001192092896]");
    assert_eq!(
        extra_json_of(&line).unwrap(),
        "{\"zz\":[-1.2174758911132812,1866301781974575.2,0.125,0.25,1.0000001192092896]}"
    );
    let mut differ = 0;
    for case in of_kind("conversion") {
        let line = line_bytes(&case);
        let converted = convert_lines([line.as_slice()], case["run_id"].as_str().unwrap()).unwrap();
        if let (Value::Object(want), 1) = (&case["row"], converted.batch.num_rows()) {
            let got = encoded_row(&converted.batch, 0);
            for column in TEXT_COLUMNS {
                differ += usize::from(got.get(column) != want.get(column));
            }
        }
    }
    assert_eq!(differ, 0, "text columns not byte for byte Python's");
}

// --- F3 and F2, run by hand (see the module) ---

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} names a file")))
}

/// F3, the Rust half: converts the records file `FR1_RECORDS` of run `FR1_RUN_ID` in the sender's batches
/// (50 lines, 4 MiB) and writes the batches to the Arrow IPC file `FR1_RUST_IPC` and the counts beside it
/// (`.json`). `experiments/folder-route/converter_f3.py` runs it and compares with the sender's batches.
/// When `FR1_SENDER_IPC` names the sender's batches, they are compared here too, row by row.
#[test]
#[ignore = "run by hand: needs a records file (contract F3)"]
fn f3_convert_a_records_file() {
    let records = std::fs::read(env_path("FR1_RECORDS")).unwrap();
    let run_id = std::env::var("FR1_RUN_ID").expect("FR1_RUN_ID names the run");
    let out = env_path("FR1_RUST_IPC");
    let mut writer =
        arrow::ipc::writer::FileWriter::try_new(std::fs::File::create(&out).unwrap(), &convert::schema()).unwrap();
    let (mut offset, mut lines, mut skipped, mut left_out, mut rows) = (0, 0, 0, 0, 0);
    let mut moved: Vec<Value> = Vec::new();
    let mut batches: Vec<Value> = Vec::new();
    let mut made: Vec<RecordBatch> = Vec::new();
    loop {
        let chunk = convert_chunk(
            &records[offset..],
            &run_id,
            convert::SENDER_MAX_LINES,
            convert::SENDER_MAX_BYTES,
        )
        .unwrap();
        if chunk.lines == 0 {
            break;
        }
        let converted = &chunk.converted;
        batches.push(json!({
            "lines": chunk.lines, "end": offset + chunk.consumed, "rows": converted.batch.num_rows(),
            "skipped": converted.lines_skipped, "left_out": converted.lines_left_out,
            "left_out_lines": converted.left_out.iter().map(|left| json!([lines + left.line, left.field])).collect::<Vec<_>>(),
            "training_steps": converted.training_steps,
            "moved": converted.moved.iter().map(|(step, key)| json!([step, key])).collect::<Vec<_>>(),
        }));
        offset += chunk.consumed;
        lines += chunk.lines;
        skipped += chunk.converted.lines_skipped;
        left_out += chunk.converted.lines_left_out;
        rows += chunk.converted.batch.num_rows();
        moved.extend(chunk.converted.moved.iter().map(|(step, key)| json!([step, key])));
        writer.write(&chunk.converted.batch).unwrap();
        made.push(chunk.converted.batch);
    }
    writer.finish().unwrap();
    let counts = json!({"lines": lines, "offset": offset, "rows": rows, "skipped": skipped, "left_out": left_out,
                        "moved": moved, "batches": batches});
    std::fs::write(out.with_extension("json"), counts.to_string()).unwrap();
    println!(
        "F3 rust: {lines} lines, {} batches, {rows} rows, {skipped} skipped, {left_out} left out, {} moved",
        made.len(),
        moved.len()
    );
    let Some(sender) = std::env::var_os("FR1_SENDER_IPC") else {
        return;
    };
    let reader = arrow::ipc::reader::FileReader::try_new(std::fs::File::open(sender).unwrap(), None).unwrap();
    assert_eq!(
        reader.schema(),
        convert::schema(),
        "the sender's schema, field by field"
    );
    let theirs: Vec<RecordBatch> = reader.map(|batch| batch.unwrap()).collect();
    let rows_of = |batches: &[RecordBatch]| batches.iter().map(RecordBatch::num_rows).collect::<Vec<_>>();
    assert_eq!(rows_of(&made), rows_of(&theirs), "the rows of each batch");
    let ours: Vec<Map<String, Value>> = made
        .iter()
        .flat_map(|b| (0..b.num_rows()).map(|at| encoded_row(b, at)))
        .collect();
    let sent: Vec<Map<String, Value>> = theirs
        .iter()
        .flat_map(|b| (0..b.num_rows()).map(|at| encoded_row(b, at)))
        .collect();
    assert_eq!(ours.len(), sent.len(), "rows");
    let differences: Vec<String> = ours
        .iter()
        .zip(&sent)
        .flat_map(|(a, b)| row_differences(a, b))
        .collect();
    println!(
        "F3 rust comparison: {} rows, {} differences",
        ours.len(),
        differences.len()
    );
    assert!(
        differences.is_empty(),
        "{}",
        differences.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
}

/// F2: MB of lines a second on one core, converting each records file named in `FR1_RECORDS` (separated
/// by `:`) whole, in the sender's batches and in batches of 500 lines, five times each; the best and the
/// median. Run in a release build: `cargo test --release --test folder -- --ignored f2`.
#[test]
#[ignore = "run by hand in a release build: needs records files (contract F2)"]
fn f2_conversion_rate() {
    let names = std::env::var("FR1_RECORDS").expect("FR1_RECORDS names the files");
    let run_id = std::env::var("FR1_RUN_ID").ok();
    let names: Vec<&str> = names.split(':').collect();
    let folder = common_folder(&names);
    for name in names {
        let records = std::fs::read(name).unwrap();
        let run_id = run_id.clone().unwrap_or_else(|| first_run_id(&records));
        for (lines_cap, label) in [(convert::SENDER_MAX_LINES, "50 lines"), (500, "500 lines")] {
            let mut rates: Vec<f64> = (0..5)
                .map(|_| {
                    let start = Instant::now();
                    let mut offset = 0;
                    let mut rows = 0;
                    while offset < records.len() {
                        let chunk =
                            convert_chunk(&records[offset..], &run_id, lines_cap, convert::SENDER_MAX_BYTES).unwrap();
                        if chunk.lines == 0 {
                            break;
                        }
                        offset += chunk.consumed;
                        rows += chunk.converted.batch.num_rows();
                    }
                    assert!(rows > 0, "{name}: no row made");
                    offset as f64 / 1e6 / start.elapsed().as_secs_f64()
                })
                .collect();
            rates.sort_by(f64::total_cmp);
            println!(
                "F2 {}: {:.1} MB, batches of {label}: best {:.1} MB/s, median {:.1} MB/s",
                Path::new(name)
                    .strip_prefix(&folder)
                    .unwrap_or(Path::new(name))
                    .display(),
                records.len() as f64 / 1e6,
                rates[4],
                rates[2]
            );
        }
    }
}

/// The deepest folder that holds every one of `names`, so each prints as its path below it.
fn common_folder(names: &[&str]) -> PathBuf {
    let mut folder = Path::new(names[0]).parent().unwrap_or(Path::new("")).to_path_buf();
    while !names.iter().all(|name| Path::new(name).starts_with(&folder)) {
        if !folder.pop() {
            break;
        }
    }
    folder
}

/// The run ID of a records file's first line that names one.
fn first_run_id(records: &[u8]) -> String {
    records
        .split(|byte| *byte == b'\n')
        .find_map(|line| {
            serde_json::from_slice::<Value>(line)
                .ok()?
                .get("run_id")?
                .as_str()
                .map(String::from)
        })
        .expect("a line names its run")
}
