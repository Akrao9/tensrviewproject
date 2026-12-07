//! The decode of what a client or a user gives: generated and mutated input, record batches Arrow's reader
//! cannot decode on the live stream, protocol 5's typed layout, JSON columns that hold integers too large for a
//! float, and the `protocol` number. Each module's own doc says which rule or bug its tests hold.

#[path = "../lane_aa3_support/mod.rs"]
mod lane_aa3_support;

/// The batch and metadata of a version 3 sender (`proved`, `v3_metadata`), shared with the ingest tests.
#[allow(dead_code)]
#[path = "../ingest/support.rs"]
mod ingest_support;

mod generated_input;
mod json_columns;
mod protocol5_layout;
mod protocol_number;
mod support;
mod undecodable_batches;
