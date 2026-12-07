//! Helpers shared by the ingest unit tests (the `#[cfg(test)]` modules beside this one): protocol 5's
//! rows, a server in this process, and what it stored.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{FixedSizeBinaryArray, Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use super::{Ingest, IngestConfig};
use crate::proof::{hex, sha256, PROOF_COLUMNS};
use crate::server::serve;
use crate::storage::Storage;

/// Protocol 5's columns for rows of a step, a total gradient norm and scalars.
pub(super) fn schema() -> Arc<Schema> {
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

/// `batch` as a sender of batch metadata version 3 sends it (the design of Dec 6, 2026, "The test rewrite"), with
/// the five proof columns, its rows the records of the bytes `[start, end)` of the source: lines of a plain file of
/// equal length when the bytes divide evenly among the rows (row `i` the bytes `[start + i * w, start + (i + 1) * w)`,
/// line 0 of 1), so that a row sent again from its own offset in another cut is sent at the place it was first sent;
/// otherwise the lines of one made-up gzip-style member `[start, end)`, line `i` of the batch's rows. Both are places
/// `tests/ingest/proof/support.rs`'s `Source` gives. Each row's hash is the SHA-256 of the row as one JSON line, as
/// Arrow's JSON writer writes it. `batch` has no proof column of its own.
pub(super) fn proved(batch: &RecordBatch, start: i64, end: i64) -> RecordBatch {
    let mut writer = arrow::json::LineDelimitedWriter::new(Vec::new());
    writer.write(batch).unwrap();
    writer.finish().unwrap();
    let text = writer.into_inner();
    let hashes: Vec<[u8; 32]> = text
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(sha256)
        .collect();
    let rows = batch.num_rows();
    assert_eq!(hashes.len(), rows);
    let lines = i32::try_from(rows).unwrap();
    let width = (end - start) / rows.max(1) as i64;
    let even = rows > 0 && width > 0 && width * rows as i64 == end - start;
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.extend([
        Field::new(PROOF_COLUMNS[0], DataType::FixedSizeBinary(32), true),
        Field::new(PROOF_COLUMNS[1], DataType::Int64, true),
        Field::new(PROOF_COLUMNS[2], DataType::Int64, true),
        Field::new(PROOF_COLUMNS[3], DataType::Int32, true),
        Field::new(PROOF_COLUMNS[4], DataType::Int32, true),
    ]);
    let mut columns = batch.columns().to_vec();
    columns.extend([
        Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(hashes.iter().map(Some), 32).unwrap()) as _,
        Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|row| match even {
            true => start + row * width,
            false => start,
        }))) as _,
        Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|row| match even {
            true => start + (row + 1) * width,
            false => end,
        }))) as _,
        Arc::new(Int32Array::from_iter_values((0..lines).map(|line| {
            if even {
                0
            } else {
                line
            }
        }))) as _,
        Arc::new(Int32Array::from(vec![if even { 1 } else { lines }; rows])) as _,
    ]);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// The metadata of a version 3 batch of `rows` rows over `[start, end)` of rank `rank` of `run`: its source is the
/// run and rank's own (`source_id`, the SHA-256 of `run/rank`), and a batch of no rows over bytes names them
/// skipped.
pub(super) fn v3_metadata(run: &str, rank: i32, start: i64, end: i64, rows: usize) -> Value {
    let skipped = if rows == 0 && start < end {
        json!([[start, end]])
    } else {
        json!([])
    };
    json!({"schema_version": 3, "run_id": run, "rank": rank, "min_step": null, "max_step": null,
           "start_byte_offset": start, "end_byte_offset": end,
           "source_id": hex(&sha256(format!("{run}/{rank}").as_bytes())), "skipped": skipped})
}

/// The steps of every row stored for rank 0 of `run`, read from its part files, in order: a part's
/// name is taken from the buffer's bounds, which a half-changed buffer can make wrong.
pub(super) fn stored_steps(root: &Path, run: &str) -> Vec<i64> {
    let mut steps = Vec::new();
    let mut folders = vec![root.join("runs").join(run).join("rank=0")];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("part-") && name.ends_with(".parquet"))
            {
                let file = std::fs::File::open(&path).unwrap();
                let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap()
                    .build()
                    .unwrap();
                for batch in reader {
                    let batch = batch.unwrap();
                    let column = batch.column_by_name("step").unwrap();
                    let column = column.as_any().downcast_ref::<arrow::array::Int64Array>().unwrap();
                    steps.extend(column.values().iter().copied());
                }
            }
        }
    }
    steps.sort_unstable();
    steps
}

/// A server in this process, on a free port, storing under its root.
pub(super) struct Server {
    pub(super) address: String,
    pub(super) ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
}

/// Serves `config` over Flight on a free port of 127.0.0.1, storing under `root`, until the
/// [`Server`] given back is dropped.
pub(super) async fn serve_in_process(root: &Path, config: IngestConfig) -> Server {
    let store = Arc::new(LocalFileSystem::new_with_prefix(root).unwrap());
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, None, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    Server {
        address,
        ingest,
        _stop: stop,
    }
}
