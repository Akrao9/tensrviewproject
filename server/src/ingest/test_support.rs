//! Helpers shared by the ingest unit tests (the `#[cfg(test)]` modules beside this one): protocol 5's
//! rows, a server in this process, and what it stored.

use std::path::Path;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, Schema};
use object_store::local::LocalFileSystem;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use super::{Ingest, IngestConfig};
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
