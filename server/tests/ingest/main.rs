//! The ingest server's live path: rows sent over a real `DoPut` stream and stored under a local folder, the
//! status (`watchdog.json`) and the reports written beside them, refusals and restarts, scalar-only rows, the
//! limit on ranks, the store ID, and the replica result offline and live. Each module's own doc says which
//! rule or bug its tests hold.

#[path = "../lane_aa3_support/mod.rs"]
mod lane_aa3_support;

mod attempt_order;
mod finished_run_state;
mod key_columns;
mod liveness_reason;
mod offline_matches_live;
mod rank_limit;
mod refusals_in_a_row;
mod refused_after_restart;
mod replica_live;
mod replica_offline;
mod scalar_rows;
mod server;
mod status_written_at_once;
mod store_id;
mod support;
mod trend_cost;
mod trend_memo;
