//! What a row's cells hold, read from a decoded Parquet batch: a number, an integer or a string at a row
//! (`number`, `integer`, `text`), a map's entry (`map_entry`), a number written as JSON text by the capture
//! (`json_number`), [`Cell`], a cell written by serde_json, and the values a series reads of a logged scalar, a
//! map of structs and an attention module (`scalar_value`, `struct_entry`, `attention_value`).
//!
//! It uses arrow's arrays and serde's serializer, and `Json` of its sibling `json`; nothing of the store.

use arrow::array::{Array, AsArray, MapArray, StructArray};
use arrow::datatypes::{
    DataType, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type, UInt64Type,
    UInt8Type,
};
use arrow::record_batch::RecordBatch;
use serde::ser::{Serialize, Serializer};

use super::json::{serialize_f32, serialize_f64, Json};

pub(super) fn text_of_array(array: &dyn Array, row: usize) -> Option<&str> {
    text(array, row)
}

/// A number from a numeric column at `row`; none for a null or another type.
pub(super) fn number(array: &dyn Array, row: usize) -> Option<f64> {
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    match array.data_type() {
        DataType::Float64 => Some(array.as_primitive::<Float64Type>().value(row)),
        DataType::Float32 => Some(f64::from(array.as_primitive::<Float32Type>().value(row))),
        DataType::Int64 => Some(array.as_primitive::<Int64Type>().value(row) as f64),
        DataType::Int32 => Some(f64::from(array.as_primitive::<Int32Type>().value(row))),
        _ => None,
    }
}

pub(super) fn integer(array: &dyn Array, row: usize) -> Option<i64> {
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    match array.data_type() {
        DataType::Int64 => Some(array.as_primitive::<Int64Type>().value(row)),
        DataType::Int32 => Some(array.as_primitive::<Int32Type>().value(row).into()),
        _ => None,
    }
}

pub(super) fn text(array: &dyn Array, row: usize) -> Option<&str> {
    if row >= array.len() || array.is_null(row) {
        return None;
    }
    match array.data_type() {
        DataType::Utf8 => Some(array.as_string::<i32>().value(row)),
        DataType::LargeUtf8 => Some(array.as_string::<i64>().value(row)),
        DataType::Utf8View => Some(array.as_string_view().value(row)),
        _ => None,
    }
}

/// The value of map `map` at `row` under the string key `key` (the first such entry), as an index into
/// its values.
pub(super) fn map_entry(map: &MapArray, row: usize, key: &str) -> Option<usize> {
    if row >= map.len() || map.is_null(row) {
        return None;
    }
    let offsets = map.value_offsets();
    let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
    let keys = map.keys();
    (start..end).find(|at| text(keys.as_ref(), *at) == Some(key))
}

/// A number read from JSON text as the capture writes one: a JSON number, or "nan", "inf", "-inf".
pub(super) fn json_number(value: &serde_json::Value) -> Option<f64> {
    match value {
        serde_json::Value::Number(number) => number.as_f64(),
        serde_json::Value::String(text) => match text.as_str() {
            "nan" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}

/// A cell of a Parquet column, written by serde_json: maps and structs as objects in their stored order
/// (D1), lists as arrays, non-finite floats as the SDK's strings. A type with no JSON form of its own is
/// written as the text Arrow displays for it.
pub(super) struct Cell<'a>(pub(super) &'a dyn Array, pub(super) usize);

impl Serialize for Cell<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        fn list<S: Serializer>(serializer: S, values: &dyn Array) -> Result<S::Ok, S::Error> {
            serializer.collect_seq((0..values.len()).map(|at| Cell(values, at)))
        }
        let Cell(array, row) = *self;
        if row >= array.len() || array.is_null(row) {
            return serializer.serialize_unit();
        }
        match array.data_type() {
            DataType::Boolean => serializer.serialize_bool(array.as_boolean().value(row)),
            DataType::Int8 => serializer.serialize_i8(array.as_primitive::<Int8Type>().value(row)),
            DataType::Int16 => serializer.serialize_i16(array.as_primitive::<Int16Type>().value(row)),
            DataType::Int32 => serializer.serialize_i32(array.as_primitive::<Int32Type>().value(row)),
            DataType::Int64 => serializer.serialize_i64(array.as_primitive::<Int64Type>().value(row)),
            DataType::UInt8 => serializer.serialize_u8(array.as_primitive::<UInt8Type>().value(row)),
            DataType::UInt16 => serializer.serialize_u16(array.as_primitive::<UInt16Type>().value(row)),
            DataType::UInt32 => serializer.serialize_u32(array.as_primitive::<UInt32Type>().value(row)),
            DataType::UInt64 => serializer.serialize_u64(array.as_primitive::<UInt64Type>().value(row)),
            DataType::Float32 => serialize_f32(serializer, array.as_primitive::<Float32Type>().value(row)),
            DataType::Float64 => serialize_f64(serializer, array.as_primitive::<Float64Type>().value(row)),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => match text(array, row) {
                Some(text) => serializer.serialize_str(text),
                None => serializer.serialize_unit(),
            },
            DataType::List(_) => list(serializer, array.as_list::<i32>().value(row).as_ref()),
            DataType::LargeList(_) => list(serializer, array.as_list::<i64>().value(row).as_ref()),
            DataType::FixedSizeList(_, _) => list(serializer, array.as_fixed_size_list().value(row).as_ref()),
            DataType::Struct(_) => {
                let fields = array.as_struct();
                serializer.collect_map(
                    fields
                        .fields()
                        .iter()
                        .zip(fields.columns())
                        .map(|(field, column)| (field.name(), Cell(column.as_ref(), row))),
                )
            }
            DataType::Map(_, _) => {
                let map = array.as_map();
                let offsets = map.value_offsets();
                let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
                let (keys, values) = (map.keys().as_ref(), map.values().as_ref());
                if matches!(
                    keys.data_type(),
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) {
                    serializer
                        .collect_map((start..end).map(|at| (text(keys, at).unwrap_or_default(), Cell(values, at))))
                } else {
                    serializer.collect_seq((start..end).map(|at| [Cell(keys, at), Cell(values, at)]))
                }
            }
            _ => {
                let options = arrow::util::display::FormatOptions::default();
                match arrow::util::display::ArrayFormatter::try_new(array, &options) {
                    Ok(formatter) => serializer.collect_str(&formatter.value(row)),
                    Err(_) => serializer.serialize_unit(),
                }
            }
        }
    }
}

/// A logged scalar's value at a row as Python's `row_to_record` rebuilds it (`flight.py`): the
/// `scalars` map, with `extra_json`'s `scalars` laid over it, an entry there standing over the map's
/// (an integer the column holds only rounded, a Boolean, a value the column cannot hold at all). A
/// null is no value, as `merged_scalar_points` takes it.
pub(super) fn scalar_value(batch: &RecordBatch, row: usize, key: &str) -> Option<Json> {
    let extra = batch
        .column_by_name("extra_json")
        .and_then(|column| text(column.as_ref(), row))
        .filter(|extra| extra.contains("\"scalars\""))
        .and_then(|extra| Json::parse(extra.as_bytes()));
    if let Some(Json::Obj(scalars)) = extra.as_ref().and_then(|extra| extra.get("scalars")) {
        if let Some((_, value)) = scalars.iter().find(|(name, _)| name == key) {
            return (!value.is_null()).then(|| value.clone());
        }
    }
    let map = batch.column_by_name("scalars")?.as_map_opt()?;
    let at = map_entry(map, row, key)?;
    number(map.values().as_ref(), at).map(Json::Float)
}

/// `owner.field` of a map of structs. A part with no such map column gives no point: one of protocol 4's layout (its
/// `layers_json` and `moe_stats_json` held the statistics as JSON text), which only a build before Dec 6, 2026 stored.
pub(super) fn struct_entry(batch: &RecordBatch, row: usize, column: &str, owner: &str, field: &str) -> Option<f64> {
    let map = batch.column_by_name(column)?.as_map_opt()?;
    let at = map_entry(map, row, owner)?;
    let values: &StructArray = map.values().as_struct_opt()?;
    number(values.column_by_name(field)?.as_ref(), at)
}

/// An attention module's statistic of a probe's light part (`probe_json`), as `evidence._attention_values` reads
/// it: the mean of the finite `entropy_share` of its heads, or the largest finite `max_logit`; none when no head
/// has a finite one (a probe that failed, or rows all masked).
pub(super) fn attention_value(probe: &str, module: &str, stat: &str) -> Option<f64> {
    let document: serde_json::Value = serde_json::from_str(probe).ok()?;
    let heads = document.get("attention")?.get(module)?.get(stat)?.as_array()?;
    let finite: Vec<f64> = heads
        .iter()
        .filter_map(json_number)
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return None;
    }
    if stat == "max_logit" {
        return finite.into_iter().reduce(f64::max);
    }
    Some(finite.iter().sum::<f64>() / finite.len() as f64)
}
