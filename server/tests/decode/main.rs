//! The decode of what a client or a user gives: generated and mutated input, record batches Arrow's reader
//! cannot decode (on the live stream and offline), protocol 5's typed layout beside protocol 4's, row versions
//! under batch metadata version 1, JSON columns that hold integers too large for a float, and the
//! `protocol` number. Each module's own doc says which rule or bug its tests hold.

#[path = "../lane_aa3_support/mod.rs"]
mod lane_aa3_support;

mod generated_input;
mod json_columns;
mod offline_undecodable;
mod protocol5_layout;
mod protocol_number;
mod row_versions_under_v1;
mod support;
mod undecodable_batches;
