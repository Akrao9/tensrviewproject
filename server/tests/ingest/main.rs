//! The ingest server's live path: rows sent over a real `DoPut` stream and stored under a local folder, the
//! status (`watchdog.json`) and the reports written beside them, refusals and restarts, scalar-only rows, the
//! limit on ranks, the store ID, and what a judge gives through its intake. Each module's own doc says which
//! rule or bug its tests hold.

#[path = "../lane_aa3_support/mod.rs"]
mod lane_aa3_support;

mod attempt_order;
mod finished_run_state;
mod key_columns;
mod liveness_reason;
mod proof;
mod rank_limit;
mod refusals_in_a_row;
mod refused_after_restart;
mod scalar_rows;
mod server;
mod status_written_at_once;
mod store_id;
mod support;
