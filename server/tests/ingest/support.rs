//! Helpers that several of this program's modules share, kept once: protocol 5's row layout for the
//! columns the tests need, a rank's entry in a run's status, and a store over a local folder.

use std::path::Path;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, Schema};
use object_store::local::LocalFileSystem;
use serde_json::Value;
use tensorquill_server::ingest::Ingest;
use tensorquill_server::storage::Storage;

/// Protocol 5's row for the columns these tests need (sections 3 and 4.4): row version 2, the
/// record's own version in `record_version`, `scalars` as a map, and `seq`, null on a step row.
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

/// The rank's entry in the run's status as the server holds it now.
pub(crate) fn rank_entry(ingest: &Ingest, run: &str) -> Value {
    let statuses = ingest.watchdog_statuses();
    let status = statuses.get(run).unwrap_or_else(|| panic!("no status of {run}"));
    status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|rank| rank["rank"] == 0)
        .cloned()
        .unwrap()
}

pub(crate) fn storage(root: &Path) -> Storage {
    Storage::new(Arc::new(LocalFileSystem::new_with_prefix(root).unwrap()), "".into())
}
