//! What a read will hold, estimated before it reads: the floors and per-item sizes a reservation of the read API's
//! budget is made of, what a series holds to sort ([`SortHold`]), a part's shape as a page's estimate sizes it
//! ([`PartShape`]), and what a page of rows or a series read and will hold ([`RowsPrepared`], [`SeriesPrepared`]).
//!
//! It uses the rank's view (`RankView`) and `ReadError` through the parent, and `crate::storage`'s
//! `FOOTER_PREFETCH_BYTES`; nothing of the store itself.

use std::collections::HashMap;
use std::sync::Arc;

use object_store::path::Path;

use crate::storage::FOOTER_PREFETCH_BYTES;

use super::{RankView, ReadError};

/// The least a read reserves of the budget: a listing's or a status's body and buffers.
pub(super) const RESERVE_FLOOR_BYTES: usize = 64 * 1024;

/// What a page of rows reserves beyond its rows: brackets, token, `stored_through` and `held`.
pub(super) const PAGE_WRAPPER_BYTES: usize = 64 * 1024;

/// A row's identity as JSON (`run_id`, `rank`, `attempt`, `step` and their names).
pub(super) const ROW_IDENTITY_BYTES: usize = 96;

/// A part this small is fetched whole by its footer's read (`FOOTER_PREFETCH_BYTES`): a series decodes
/// it in its first pass and keeps its points for the second.
pub const SMALL_PART: u64 = FOOTER_PREFETCH_BYTES as u64;

/// What a series' first pass keeps of small parts' points for its second.
pub const KEEP_BYTES: usize = 16 * 1024 * 1024;

/// A point held in memory (its step, its value and their place in a vector), taken as this many bytes.
pub const POINT_BYTES: usize = 64;

/// What a series may hold of points to sort (objects whose steps go back, or a store read with every
/// point held): at most `cap` bytes at once, counted for the whole read, not for each object; each new
/// most is told to `charge` while it is held, which the read API overdraws on the read's share
/// (`http.rs`), so those bytes are counted in the budget while the series holds them.
#[derive(Clone)]
pub struct SortHold {
    pub cap: usize,
    pub charge: Arc<dyn Fn(usize) + Send + Sync>,
}

impl SortHold {
    /// At most `cap` bytes, charged to nothing.
    pub fn uncharged(cap: usize) -> Self {
        Self {
            cap,
            charge: Arc::new(|_| {}),
        }
    }
}

/// A point of a scalars object whose steps go back, held to be sorted: its step, its number and its
/// place (a value that is not a number is held beside, in a map).
pub const SORTED_POINT_BYTES: usize = 20;

/// How many bytes of JSON a byte of a column's uncompressed Parquet becomes: a string or bytes column
/// about its own size (its quotes, few escapes), a number about three times (an 8-byte double is up to
/// 24 characters). Nested columns are counted by their leaves.
pub(super) fn json_width(physical: parquet::basic::Type) -> f64 {
    match physical {
        parquet::basic::Type::BYTE_ARRAY | parquet::basic::Type::FIXED_LEN_BYTE_ARRAY => 1.1,
        _ => 3.0,
    }
}

/// What a page of rows read and will hold: the rank's view, its attempts' places, the parts the page may read in
/// its order (`RankView::candidates`, before a page token's step is applied) and its cost in bytes.
pub struct RowsPrepared {
    pub(super) view: RankView,
    pub(super) positions: HashMap<i64, usize>,
    pub(super) order: Vec<usize>,
    pub(super) cost: usize,
}

/// The most bytes a part's footer may count for a row's width, a row group fetched or a batch decoded (2^60, an
/// exbibyte, on a 64-bit host; far past any part a server writes): a footer that counts more cannot be the store's, and with one past it
/// the page's estimate, and the budget it is taken from, could count past what a `usize` holds.
pub(super) const LARGEST_SHAPE: usize = usize::MAX / 16;

/// A part whose footer counts more bytes than [`LARGEST_SHAPE`], or more than an `i64` holds: unreadable.
pub(super) fn past_counting(location: &Path) -> ReadError {
    ReadError::unreadable(location, "its footer counts more bytes than any part holds")
}

/// A part as a page's estimate sizes it (`StoreReader::part_shape`): a row's JSON width, the bytes a scan
/// fetches of its largest row group, and a decoded batch.
#[derive(Clone, Copy, Default)]
pub(super) struct PartShape {
    pub(super) width: usize,
    pub(super) fetch: usize,
    pub(super) batch: usize,
}

/// What decoding a part holds whatever its size (its readers' and codec's buffers): 0.95 MB live at the peak
/// of a page of five narrow rows from a part of 50, against a counting allocator (Nov 29, 2026).
pub(super) const DECODE_FLOOR_BYTES: usize = 1024 * 1024;

/// The footers a page's estimate reads at once, ahead of its walk over the parts. A page reads at most
/// `page_size` and one parts (each holds a row at least), and its estimate reads each one's footer and no other,
/// each footer's read started only when it is among the next `FOOTERS_AT_ONCE` of those. On Dec 11, 2026 (Apple
/// silicon, local disk) a one-row page of a rank of 200 one-row parts read 16 footers before this bound and 2 after.
pub(super) const FOOTERS_AT_ONCE: usize = 16;

impl RowsPrepared {
    pub fn cost(&self) -> usize {
        self.cost
    }
}

/// What a series read and will hold: the rank's view, the parts it reads in its order (`RankView::candidates`) and
/// its cost in bytes.
pub struct SeriesPrepared {
    pub(super) view: RankView,
    pub(super) order: Vec<usize>,
    pub(super) cost: usize,
}

impl SeriesPrepared {
    pub fn cost(&self) -> usize {
        self.cost
    }
}
