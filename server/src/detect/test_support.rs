//! Helpers shared by the detectors' unit tests (the `#[cfg(test)]` modules beside this one), each
//! written once here where several test files had the same copy.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Float64Builder, Int32Array, Int32Builder, Int64Array, Int64Builder,
    ListBuilder, MapBuilder, StringArray, StringBuilder,
};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::Value;

use super::data::detect_run;
use super::Thresholds;

/// The server's default thresholds.
pub(super) fn usual() -> Arc<Thresholds> {
    Arc::default()
}

/// `batches` written as one Arrow IPC stream, as the offline `detect` reads its input.
pub(super) fn stream(batches: &[RecordBatch]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut writer = arrow::ipc::writer::StreamWriter::try_new(&mut out, &batches[0].schema()).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();
    drop(writer);
    out
}

/// The key columns of rows of rank 0, attempt 1, at `steps`.
pub(super) fn keys(steps: &[i64]) -> Vec<(&'static str, ArrayRef)> {
    vec![
        (
            "run_id",
            Arc::new(StringArray::from_iter_values(steps.iter().map(|_| "run"))) as ArrayRef,
        ),
        ("rank", Arc::new(Int32Array::from_iter_values(steps.iter().map(|_| 0)))),
        (
            "attempt",
            Arc::new(Int64Array::from_iter_values(steps.iter().map(|_| 1))),
        ),
        ("step", Arc::new(Int64Array::from_iter_values(steps.iter().copied()))),
    ]
}

/// The key columns of rows of rank 0 at (attempt, step).
pub(super) fn attempt_keys(rows: &[(i64, i64)]) -> Vec<(&'static str, ArrayRef)> {
    vec![
        (
            "run_id",
            Arc::new(StringArray::from_iter_values(rows.iter().map(|_| "run"))) as ArrayRef,
        ),
        ("rank", Arc::new(Int32Array::from_iter_values(rows.iter().map(|_| 0)))),
        (
            "attempt",
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|(attempt, _)| *attempt))),
        ),
        (
            "step",
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|(_, step)| *step))),
        ),
    ]
}

/// A batch of the given columns, every one nullable.
pub(super) fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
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

/// A number as a case writes it; `"nan"` and the like as the strings the capture writes.
pub(super) fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}

/// The record keys with a column of their own, as `_FIELDS` in `flight.py` names them, that these
/// cases hold; and the key columns. Every other key travels in `extra_json`.
const OWN: [&str; 16] = [
    "run_id",
    "rank",
    "attempt",
    "step",
    "grad_norm",
    "clip_grad_norm",
    "step_skipped",
    "grad_norms",
    "update_rms",
    "weight_norms",
    "lr",
    "layers",
    "moe",
    "moe_top_k",
    "scalars",
    "probe",
];

fn float_map(records: &[Value], key: &str) -> ArrayRef {
    let mut map = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for record in records {
        match record.get(key).and_then(Value::as_object) {
            Some(table) => {
                for (name, value) in table {
                    map.keys().append_value(name);
                    map.values().append_option(number(value));
                }
                map.append(true).unwrap();
            }
            None => map.append(false).unwrap(),
        }
    }
    Arc::new(map.finish())
}

/// One rank's records stored as the server stores them (`flight.py`'s `record_to_row`: the keys with
/// a column in their column, `layers` and `probe` as JSON text, every other key in `extra_json`).
pub(super) fn stored(records: &[Value]) -> RecordBatch {
    let n = records.len();
    let float = |key: &str| -> ArrayRef {
        Arc::new(Float64Array::from(
            records.iter().map(|r| r.get(key).and_then(number)).collect::<Vec<_>>(),
        ))
    };
    let mut lr = ListBuilder::new(Float64Builder::new());
    let mut counts = MapBuilder::new(None, StringBuilder::new(), ListBuilder::new(Int64Builder::new()));
    let mut top_k = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
    let mut extra = Vec::new();
    for record in records {
        match record.get("lr").and_then(Value::as_array) {
            Some(rates) => {
                for rate in rates {
                    lr.values().append_option(number(rate));
                }
                lr.append(true);
            }
            None => lr.append(false),
        }
        match record.get("moe").and_then(Value::as_object) {
            Some(routers) => {
                for (name, experts) in routers {
                    counts.keys().append_value(name);
                    for count in experts.as_array().unwrap() {
                        counts.values().values().append_value(count.as_i64().unwrap());
                    }
                    counts.values().append(true);
                }
                counts.append(true).unwrap();
            }
            None => counts.append(false).unwrap(),
        }
        match record.get("moe_top_k").and_then(Value::as_object) {
            Some(routers) => {
                for (name, k) in routers {
                    top_k.keys().append_value(name);
                    top_k.values().append_value(k.as_i64().unwrap() as i32);
                }
                top_k.append(true).unwrap();
            }
            None => top_k.append(false).unwrap(),
        }
        let rest: serde_json::Map<String, Value> = record
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, _)| !OWN.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        extra.push((!rest.is_empty()).then(|| Value::Object(rest).to_string()));
    }
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("run_id", Arc::new(StringArray::from(vec!["ad8"; n]))),
        (
            "rank",
            Arc::new(Int32Array::from_iter_values(
                records.iter().map(|r| r["rank"].as_i64().unwrap_or(0) as i32),
            )),
        ),
        (
            "attempt",
            Arc::new(Int64Array::from_iter_values(
                records.iter().map(|r| r["attempt"].as_i64().unwrap_or(0)),
            )),
        ),
        (
            "step",
            Arc::new(Int64Array::from_iter_values(
                records.iter().map(|r| r["step"].as_i64().unwrap()),
            )),
        ),
        ("grad_norm", float("grad_norm")),
        ("clip_grad_norm", float("clip_grad_norm")),
        (
            "step_skipped",
            Arc::new(BooleanArray::from(
                records
                    .iter()
                    .map(|r| r.get("step_skipped").and_then(Value::as_bool))
                    .collect::<Vec<_>>(),
            )),
        ),
        ("grad_norms", float_map(records, "grad_norms")),
        ("update_rms", float_map(records, "update_rms")),
        ("scalars", float_map(records, "scalars")),
        ("weight_norms", float_map(records, "weight_norms")),
        ("lr", Arc::new(lr.finish())),
        (
            "layers_json",
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.get("layers").map(Value::to_string))
                    .collect::<Vec<_>>(),
            )),
        ),
        (
            "probe_json",
            Arc::new(StringArray::from(
                records
                    .iter()
                    .map(|r| r.get("probe").map(Value::to_string))
                    .collect::<Vec<_>>(),
            )),
        ),
        ("moe_counts", Arc::new(counts.finish())),
        ("moe_top_k", Arc::new(top_k.finish())),
        ("extra_json", Arc::new(StringArray::from(extra))),
    ];
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(*name, array.data_type().clone(), *name != "run_id"))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, array)| array).collect(),
    )
    .unwrap()
}

/// The same report as `tensorquill-server detect --run` writes it, in the run's `reports`.
pub(super) fn through_run(records: &[Value]) -> Value {
    let run = detect_run(&[stored(records)], &Arc::new(Thresholds::default())).unwrap();
    run["reports"][0].clone()
}
