//! The line-to-row converter of the folder route (`WAVE_AS_CONTRACT.md` section 2), its interface only: what
//! it is to make is held by `server/tests/lane_fr1_convert_test.rs`, written first, which fails until the
//! converter is built.

use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;

const NOT_BUILT: &str = "the converter is not built yet (lane FR-1)";

pub const MAX_DEPTH: usize = 900;
pub const MAX_INT_DIGITS: usize = 4300;
pub const BATCH_SCHEMA_VERSION: i64 = 2;
pub const SENDER_MAX_LINES: usize = 50;
pub const SENDER_MAX_BYTES: usize = 4 * 1024 * 1024;

pub fn schema() -> SchemaRef {
    unimplemented!("{NOT_BUILT}")
}

pub fn same_values(_a: &[u8], _b: &[u8]) -> Option<bool> {
    unimplemented!("{NOT_BUILT}")
}

pub fn read_lines(_data: &[u8], _max_lines: usize, _max_bytes: usize) -> (Vec<&[u8]>, usize) {
    unimplemented!("{NOT_BUILT}")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeftOut {
    pub line: usize,
    pub field: &'static str,
}

#[derive(Debug)]
pub struct Converted {
    pub batch: RecordBatch,
    pub training_steps: Vec<i64>,
    pub lines_skipped: u64,
    pub lines_left_out: u64,
    pub left_out: Vec<LeftOut>,
    pub moved: Vec<(i64, &'static str)>,
}

pub fn convert_lines<'l>(_lines: impl IntoIterator<Item = &'l [u8]>, _run_id: &str) -> Result<Converted, ArrowError> {
    unimplemented!("{NOT_BUILT}")
}

#[derive(Debug)]
pub struct Chunk {
    pub converted: Converted,
    pub consumed: usize,
    pub lines: usize,
}

pub fn convert_chunk(_data: &[u8], _run_id: &str, _max_lines: usize, _max_bytes: usize) -> Result<Chunk, ArrowError> {
    unimplemented!("{NOT_BUILT}")
}
