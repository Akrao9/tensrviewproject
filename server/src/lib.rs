//! `tensorquill-server`: receives each rank's step records over Arrow Flight `DoPut`, drops
//! rows it already has for `(run_id, rank, step)`, and writes immutable Zstd Parquet parts
//! through `object_store`.

pub mod catalog;
pub mod convert;
pub mod decode_guard;
pub mod folder;
pub mod http;
pub mod ingest;
pub mod judge;
pub mod ledger;
mod lock;
pub mod page;
pub mod proof;
pub mod read;
#[cfg(feature = "query")]
pub mod scan;
pub mod server;
pub mod storage;
pub mod store_lock;
pub mod watchdog;
