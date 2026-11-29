//! Helpers that several of this program's modules share, kept once: protocol 5's row layout, rows of steps
//! and their batch, the Arrow IPC stream `detect` reads and lane AR-4's AQ5-R1 stream cut short, the map type,
//! and the default thresholds.

use std::io::Cursor;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};
use tensorquill_server::detect::Thresholds;

pub(crate) fn schema() -> Arc<Schema> {
    let scalars = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Float64, true),
            ])),
            false,
        )),
        false,
    );
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, true),
        Field::new("run_id", DataType::Utf8, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("attempt", DataType::Int64, true),
        Field::new("step", DataType::Int64, true),
        Field::new("ts", DataType::Float64, true),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("scalars", scalars, true),
        Field::new("seq", DataType::Int64, true),
        Field::new("record_version", DataType::Int32, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]))
}

pub(crate) fn steps(run: &str, steps: std::ops::Range<i64>) -> Vec<Value> {
    steps
        .map(|step| {
            json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": 1, "step": step,
                   "ts": step as f64, "grad_norm": 1.0, "record_version": 1})
        })
        .collect()
}

pub(crate) fn batch(rows: &[Value]) -> RecordBatch {
    let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size(rows.len().max(1))
        .build(Cursor::new(text))
        .unwrap();
    reader.next().unwrap().unwrap()
}

/// `rows` as one Arrow IPC stream, as `detect` reads them.
pub(crate) fn ipc(rows: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut writer = arrow::ipc::writer::StreamWriter::try_new(&mut out, &schema()).unwrap();
    writer.write(&batch(rows)).unwrap();
    writer.finish().unwrap();
    drop(writer);
    out
}

/// AQ5-R1 in an Arrow IPC stream: `rows` as one stream whose record batch header says its body is
/// half as long as the buffers it names reach, and whose body is cut to that. The stream reader reads
/// the shorter body and the decode of its buffers runs past it.
pub(crate) fn ipc_cut_short(rows: &[Value]) -> Vec<u8> {
    let whole = ipc(rows);
    // Each message: 0xFFFFFFFF, the header's length, the header (a flatbuffer `Message`), its body.
    let message_at = |at: usize| -> (usize, usize) {
        assert_eq!(whole[at..at + 4], [0xff; 4]);
        let length = u32::from_le_bytes(whole[at + 4..at + 8].try_into().unwrap()) as usize;
        (at + 8, length)
    };
    let (schema_header, schema_length) = message_at(0);
    let (header_at, header_length) = message_at(schema_header + schema_length);
    let mut header = whole[header_at..header_at + header_length].to_vec();
    let message = arrow::ipc::root_as_message(&header).unwrap();
    assert!(message.header_as_record_batch().is_some());
    let body = message.bodyLength() as usize;
    let half = (body / 2) & !7;
    // `bodyLength`, the `Message` table's fourth field, found through the table's vtable.
    let u16_at = |at: usize| u16::from_le_bytes(header[at..at + 2].try_into().unwrap()) as usize;
    let table = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
    let back = i32::from_le_bytes(header[table..table + 4].try_into().unwrap()) as isize;
    let vtable = (table as isize - back) as usize;
    let at = table + u16_at(vtable + 4 + 2 * 3);
    assert_eq!(i64::from_le_bytes(header[at..at + 8].try_into().unwrap()), body as i64);
    header[at..at + 8].copy_from_slice(&(half as i64).to_le_bytes());
    assert_eq!(arrow::ipc::root_as_message(&header).unwrap().bodyLength(), half as i64);
    let body_at = header_at + header_length;
    let mut out = whole[..header_at].to_vec();
    out.extend_from_slice(&header);
    out.extend_from_slice(&whole[body_at..body_at + half]);
    out.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0]);
    out
}

pub(crate) fn map_of(value: DataType) -> DataType {
    DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", value, true),
            ])),
            false,
        )),
        false,
    )
}

pub(crate) fn thresholds() -> Arc<Thresholds> {
    Arc::new(Thresholds::default())
}
