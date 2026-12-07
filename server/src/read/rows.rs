//! `GET .../rows` (section 3.2): a page of a complete scan of a rank by step range with named columns. What it asks
//! for ([`RowsQuery`]), what a scan keeps of a part's rows and in what order ([`Plan`], `ScanRow`, `Scanned`), a
//! part read whole or by its row groups (`Source`, `decode`), and the methods of `StoreReader` that estimate a page
//! from the parts' footers and then read it.
//!
//! It uses the parent's `StoreReader`, the rank's view of `rank_view`, the sizes of `hold`, the cells of `cells`,
//! parquet's readers and `crate::storage::ObjectFile`.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt};
use object_store::path::Path;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use parquet::file::metadata::ParquetMetaDataReader;
use serde::ser::{SerializeMap, Serializer};

use crate::storage::{FooterSuffixFetch, ObjectFile, FOOTER_PREFETCH_BYTES};

use super::cells::{integer, text_of_array, Cell};
use super::error::ReadError;
use super::hold::{
    json_width, past_counting, PartShape, RowsPrepared, DECODE_FLOOR_BYTES, FOOTERS_AT_ONCE, LARGEST_SHAPE,
    PAGE_WRAPPER_BYTES, ROW_IDENTITY_BYTES, SMALL_PART,
};
use super::json::{Json, Pieces, ALWAYS_WRITTEN};
use super::query::{token_from, token_of, token_query, Query};
use super::rank_view::RankObject;
use super::seams::{held_json, Held};
use super::{blocking, StoreReader, PAGE_BYTES, SCAN_BATCH_ROWS};

/// What `.../rows` asks for (section 3.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowsQuery {
    pub columns: Vec<String>,
    pub from_step: Option<i64>,
    pub to_step: Option<i64>,
    /// 1 to 10,000; 1,000 by default.
    pub page_size: usize,
    pub page_token: Option<String>,
    pub all: bool,
}

const IDENTITY: [&str; 4] = ["run_id", "rank", "attempt", "step"];

impl RowsQuery {
    pub fn parse(query: &Query) -> Result<Self, ReadError> {
        query.only(&["columns", "from_step", "to_step", "page_size", "page_token", "attempts"])?;
        let (from_step, to_step) = query.steps()?;
        let mut columns: Vec<String> = Vec::new();
        for name in query.get("columns").unwrap_or("").split(',').map(str::trim) {
            if !name.is_empty() && !IDENTITY.contains(&name) && !columns.iter().any(|known| known == name) {
                columns.push(name.to_string());
            }
        }
        Ok(Self {
            columns,
            from_step,
            to_step,
            page_size: query.int("page_size", Some(1000), 1, 10_000)?.unwrap_or(1000) as usize,
            page_token: query.get("page_token").map(str::to_string),
            all: query.attempts()?,
        })
    }

    /// What a token is bound to: its run and rank, and every parameter but the page's size and the
    /// token.
    fn fingerprint(&self, run_id: &str, rank: i32) -> String {
        format!(
            "{run_id}|{rank}|{}|{:?}|{:?}|{}",
            self.columns.join(","),
            self.from_step,
            self.to_step,
            if self.all { "all" } else { "resolved" }
        )
    }
}

pub(super) fn in_range(step: i64, from: Option<i64>, to: Option<i64>) -> bool {
    from.is_none_or(|from| step >= from) && to.is_none_or(|to| step < to)
}

/// An object's range meets `[from, to)`.
pub(super) fn meets(object: &RankObject, from: Option<i64>, to: Option<i64>) -> bool {
    from.is_none_or(|from| object.last >= from) && to.is_none_or(|to| object.first < to)
}

/// Decodes the columns `wanted` of a Parquet object (those it has) batch by batch, handing each batch to
/// `each` until it says to stop; gives the object's own top-level column names. On the blocking pool.
pub(super) fn decode(
    bytes: Bytes,
    wanted: &[String],
    mut each: impl FnMut(&RecordBatch) -> bool,
) -> Result<Vec<String>, String> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).map_err(|error| error.to_string())?;
    let names: Vec<String> = builder
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    let kept: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| wanted.iter().any(|wanted| wanted == *name))
        .map(|(index, _)| index)
        .collect();
    let mask = ProjectionMask::roots(builder.parquet_schema(), kept);
    let reader = builder
        .with_projection(mask)
        .with_batch_size(SCAN_BATCH_ROWS)
        .build()
        .map_err(|error| error.to_string())?;
    for batch in reader {
        if !each(&batch.map_err(|error| error.to_string())?) {
            break;
        }
    }
    Ok(names)
}

/// A part as a page's scan reads it: its bytes whole, or by ranges, a row group's columns asked at a time.
enum Source {
    Whole(Bytes),
    Ranges(ObjectFile, tokio::runtime::Handle),
}

impl Source {
    /// As `decode`: the columns `wanted` batch by batch to `each`, and the part's top-level column names.
    /// On the blocking pool (a part read by ranges waits there for its row groups).
    fn decode(self, wanted: &[String], mut each: impl FnMut(&RecordBatch) -> bool) -> Result<Vec<String>, String> {
        let (file, handle) = match self {
            Source::Whole(bytes) => return decode(bytes, wanted, each),
            Source::Ranges(file, handle) => (file, handle),
        };
        let builder = handle
            .block_on(parquet::arrow::ParquetRecordBatchStreamBuilder::new(file))
            .map_err(|error| error.to_string())?;
        let names: Vec<String> = builder
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect();
        let kept: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, name)| wanted.iter().any(|wanted| wanted == *name))
            .map(|(index, _)| index)
            .collect();
        let mask = ProjectionMask::roots(builder.parquet_schema(), kept);
        let mut stream = builder
            .with_projection(mask)
            .with_batch_size(SCAN_BATCH_ROWS)
            .build()
            .map_err(|error| error.to_string())?;
        while let Some(batch) = handle.block_on(stream.next()) {
            if !each(&batch.map_err(|error| error.to_string())?) {
                break;
            }
        }
        Ok(names)
    }
}

/// One scanned row: its place in the scan's order, and its JSON text, a string of its own. A page's rows
/// are many middle-sized strings, which this Mac's allocator gives back to its own pools after a page;
/// one string a part (tried on Nov 28, 2026) left the server's footprint about twice as high under four
/// wide readers, the freed large blocks being kept in the allocator's cache.
struct ScanRow {
    key: (usize, i64),
    attempt: i64,
    step: i64,
    text: Vec<u8>,
}

impl ScanRow {
    fn len(&self) -> usize {
        self.text.len() + 1
    }
}

/// Sorts rows and keeps what a page can use: the rows the page writes (at most `page_size`, and no row
/// after the first that takes it past `PAGE_BYTES`, the writer's rule in `rows_prepared`) and the one
/// row after them, which says there is more: a page whose one row is wider than `PAGE_BYTES` still
/// carries the token for the rest (sections 2.4 and 3.2). Gives whether the page is full (a row is
/// known past it).
fn trim_rows(rows: &mut Vec<ScanRow>, page_size: usize) -> bool {
    rows.sort_by_key(|row| row.key);
    let mut size = 0usize;
    let mut written = 0usize;
    for row in rows.iter() {
        if written >= page_size || (written > 0 && size + row.len() > PAGE_BYTES) {
            break;
        }
        size += row.len();
        written += 1;
    }
    rows.truncate((written + 1).min(rows.len()));
    rows.len() > written
}

/// What a scan holds between parts: the rows kept.
#[derive(Default)]
struct Scanned {
    rows: Vec<ScanRow>,
}

impl Scanned {
    /// Sorts the rows and keeps what a page can use: at most `page_size + 1` rows, and no row after the
    /// first that takes the page past `PAGE_BYTES`. Gives whether the page is full.
    fn trim(&mut self, page_size: usize) -> bool {
        trim_rows(&mut self.rows, page_size)
    }
}

/// What a scan keeps of a part's rows, and in what order (section 3.2).
struct Plan {
    run_id: String,
    rank: i32,
    columns: Vec<String>,
    from: Option<i64>,
    to: Option<i64>,
    all: bool,
    cutoffs: HashMap<i64, Option<i64>>,
    positions: HashMap<i64, usize>,
    /// The key of the token's row: the page starts after it.
    after: Option<(usize, i64)>,
    page_size: usize,
}

impl Plan {
    fn key(&self, attempt: i64, step: i64) -> (usize, i64) {
        if self.all {
            (self.positions.get(&attempt).copied().unwrap_or(usize::MAX), step)
        } else {
            (0, step)
        }
    }

    fn wanted(&self, attempt: i64, step: i64) -> bool {
        in_range(step, self.from, self.to)
            && (self.all
                || self
                    .cutoffs
                    .get(&attempt)
                    .copied()
                    .flatten()
                    .is_none_or(|cut| step < cut))
            && self.after.is_none_or(|after| self.key(attempt, step) > after)
    }

    /// The rows of one part this page can use, each written as JSON into a text of its own, in the
    /// part's order, at most a page of them (rows and bytes) while the part's rows come in order; added
    /// to `scanned`. Gives the part's columns.
    fn scan(&self, source: Source, attempt: i64, scanned: &mut Scanned) -> Result<Vec<String>, String> {
        let mut rows: Vec<ScanRow> = Vec::new();
        let mut size = 0usize;
        // Once the rows kept fill a page, the last of them bounds the rows worth making.
        let mut bound: Option<(usize, i64)> = None;
        let mut wanted: Vec<String> = IDENTITY.iter().map(|name| name.to_string()).collect();
        wanted.extend(self.columns.iter().cloned());
        let mut last_len = 256usize;
        let names = source.decode(&wanted, |batch| {
            let Some(steps) = batch.column_by_name("step") else {
                return true;
            };
            let runs = batch.column_by_name("run_id");
            let ranks = batch.column_by_name("rank");
            let named: Vec<Option<&ArrayRef>> = self.columns.iter().map(|name| batch.column_by_name(name)).collect();
            for row in 0..batch.num_rows() {
                let Some(step) = integer(steps.as_ref(), row) else {
                    continue;
                };
                if !self.wanted(attempt, step) {
                    continue;
                }
                let key = self.key(attempt, step);
                if bound.is_some_and(|bound| key > bound) {
                    continue;
                }
                // Sized from the row before, so a row's text is one allocation.
                let mut text = Vec::with_capacity(last_len + last_len / 8);
                let run_id = runs
                    .and_then(|runs| text_of_array(runs.as_ref(), row))
                    .unwrap_or(&self.run_id);
                let rank = ranks
                    .and_then(|ranks| integer(ranks.as_ref(), row))
                    .unwrap_or(self.rank.into());
                let mut writer = serde_json::Serializer::new(&mut text);
                let written = (|| {
                    let mut object = writer.serialize_map(None)?;
                    object.serialize_entry("run_id", run_id)?;
                    object.serialize_entry("rank", &rank)?;
                    object.serialize_entry("attempt", &attempt)?;
                    object.serialize_entry("step", &step)?;
                    for (name, column) in self.columns.iter().zip(&named) {
                        object.serialize_entry(name, &column.map(|column| Cell(column.as_ref(), row)))?;
                    }
                    object.end()
                })();
                written.expect(ALWAYS_WRITTEN);
                last_len = text.len();
                size += text.len() + 1;
                rows.push(ScanRow {
                    key,
                    attempt,
                    step,
                    text,
                });
                // Every row of the part is looked at, in whatever order the part holds them (one another
                // tool wrote need not be in step order); what is held stays within a page and a quarter.
                if rows.len() > self.page_size + 1 + self.page_size / 4 + 1 || size > PAGE_BYTES + PAGE_BYTES / 4 {
                    let full = trim_rows(&mut rows, self.page_size);
                    size = rows.iter().map(ScanRow::len).sum();
                    bound = full.then(|| rows.last().map(|row| row.key)).flatten();
                }
            }
            true
        })?;
        scanned.rows.extend(rows);
        Ok(names)
    }
}

impl StoreReader {
    /// `GET .../rows`: a page of a complete scan by step range with named columns (section 3.2). The
    /// parts are read in the scan's order, each in batches, and the page stops at `page_size` rows or
    /// `PAGE_BYTES` of JSON while it is built; the rows are made and the body written on the blocking pool.
    pub async fn rows(
        &self,
        run_id: &str,
        rank: i32,
        query: &RowsQuery,
        held: Option<Held>,
    ) -> Result<String, ReadError> {
        let prepared = self.rows_estimate(run_id, rank, query).await?;
        let body = self.rows_prepared(run_id, rank, query, held, prepared).await?;
        String::from_utf8(body.into_pieces().concat()).map_err(ReadError::internal)
    }

    /// What a page of rows will hold, from the rank's listing and the footers of the parts it reads, before
    /// any value is decoded: the rows it takes of each part (`page_size` and one in all, as many as the
    /// page's bytes take, at most the rows the part's name gives in range), each as wide as the part's
    /// footer gives a row of the columns asked written as JSON (`json_width`); a page and a quarter of
    /// that (the rows a scan holds), the largest row group's columns asked as stored (only they are
    /// fetched) and a batch of them decoded, twice; or twice the page, while the body is written.
    pub async fn rows_estimate(&self, run_id: &str, rank: i32, query: &RowsQuery) -> Result<RowsPrepared, ReadError> {
        let view = self.rank_view(run_id, rank).await?;
        let mut parts: Vec<&RankObject> = view
            .parts
            .iter()
            .filter(|part| meets(part, query.from_step, query.to_step))
            .filter(|part| {
                query.all
                    || view
                        .cutoffs
                        .get(&part.attempt)
                        .copied()
                        .flatten()
                        .is_none_or(|cut| part.first < cut)
            })
            .collect();
        let positions = view.positions();
        let key_of = |attempt: i64, step: i64| {
            if query.all {
                (positions.get(&attempt).copied().unwrap_or(usize::MAX), step)
            } else {
                (0, step)
            }
        };
        parts.sort_by_key(|part| key_of(part.attempt, part.first));
        // A page after a token starts past the token's row, as `rows_prepared` reads it (a token it refuses
        // is refused there).
        let after: Option<(usize, i64)> = query
            .page_token
            .as_deref()
            .and_then(|token| token_from(token).ok())
            .and_then(|document| {
                let attempt = document.get("a").and_then(Json::as_i64)?;
                let step = document.get("s").and_then(Json::as_i64)?;
                Some(key_of(attempt, step))
            });
        parts.retain(|part| after.is_none_or(|after| key_of(part.attempt, part.last) > after));
        // The parts the page reads, in order, until its rows and its bytes are filled, each sized from its own
        // footer (`part_shape`), `FOOTERS_AT_ONCE` of them read ahead of the walk: every part the page reads
        // is sized, wherever its wide part sits among them.
        // As the writer takes them: rows while the page has room (its first row whatever its size), then
        // one row past them, which tells it a token is owed.
        let (mut written, mut size) = (0u64, 0u64);
        let mut page = 0usize;
        let mut largest = PartShape::default();
        let columns = &query.columns;
        let pending: Vec<BoxFuture<'_, Result<PartShape, ReadError>>> = parts
            .iter()
            .map(|part| self.part_shape(part, columns).boxed())
            .collect();
        let mut shapes = futures::stream::iter(pending).buffered(FOOTERS_AT_ONCE);
        for part in parts.iter() {
            let Some(shape) = shapes.next().await else {
                break;
            };
            let shape = shape?;
            let mut first = query.from_step.map_or(part.first, |from| part.first.max(from));
            if let Some((position, step)) = after {
                if key_of(part.attempt, first) <= (position, step) {
                    first = first.max(step + 1);
                }
            }
            let last = query.to_step.map_or(part.last, |to| part.last.min(to - 1));
            // In i128: a part from step 0 to i64::MAX holds more steps than i64 counts.
            let in_part = u64::try_from((i128::from(last) - i128::from(first) + 1).max(0)).unwrap_or(u64::MAX);
            largest = PartShape {
                width: largest.width.max(shape.width),
                fetch: largest.fetch.max(shape.fetch),
                batch: largest.batch.max(shape.batch),
            };
            let width = shape.width.max(1) as u64;
            let room = (query.page_size as u64).saturating_sub(written);
            let fits = if written == 0 {
                (PAGE_BYTES as u64 / width).max(1)
            } else {
                (PAGE_BYTES as u64).saturating_sub(size) / width
            };
            let take = in_part.min(room).min(fits);
            written += take;
            size += take * width;
            page += (take * width) as usize;
            if take < in_part {
                // The row past the page's, from this part.
                page += width as usize;
                break;
            }
        }
        drop(shapes);
        let page = page + PAGE_WRAPPER_BYTES;
        // While it scans: the rows kept (a page and a quarter), the row group fetched and a decoded batch,
        // the batch's pages decompressed beside it; while it writes: the rows and the body they are copied
        // into. Measured against a counting allocator (`read_api_page_memory`).
        let scan = page + page / 4 + largest.fetch + 2 * largest.batch;
        let cost = scan.max(2 * page) + DECODE_FLOOR_BYTES;
        Ok(RowsPrepared { view, cost })
    }

    /// A part's shape for a page, from its footer: a row's JSON width (the columns asked by their
    /// uncompressed bytes a row, each `json_width` times, and their names, with the identity); the largest
    /// row group's columns read (the asked and the identity) as stored, which a scan fetches (a small part
    /// is fetched whole); and a batch of them decoded (`SCAN_BATCH_ROWS` of that row group's rows).
    async fn part_shape(&self, part: &RankObject, columns: &[String]) -> Result<PartShape, ReadError> {
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path: &part.location,
                size: part.size,
            })
            .await
            .map_err(|error| ReadError::unreadable(&part.location, error))?;
        let rows = metadata.file_metadata().num_rows().max(1) as f64;
        let schema = metadata.file_metadata().schema_descr();
        let mut bytes = 0f64;
        let mut read: Vec<usize> = Vec::new();
        for at in 0..schema.num_columns() {
            let column = schema.column(at);
            let Some(root) = column.path().parts().first() else {
                continue;
            };
            let asked = columns.iter().any(|name| name == root);
            if asked || IDENTITY.contains(&root.as_str()) {
                read.push(at);
            }
            if !asked {
                continue;
            }
            let uncompressed = metadata
                .row_groups()
                .iter()
                .try_fold(0i64, |sum, group| sum.checked_add(group.column(at).uncompressed_size()))
                .ok_or_else(|| past_counting(&part.location))?;
            bytes += uncompressed.max(0) as f64 * json_width(column.physical_type());
        }
        let names: usize = columns.iter().map(|name| name.len() + 4).sum();
        let (mut fetch, mut batch) = (0usize, 0usize);
        for group in metadata.row_groups() {
            let sum = |size: fn(&parquet::file::metadata::ColumnChunkMetaData) -> i64| {
                read.iter()
                    .try_fold(0i64, |sum, at| sum.checked_add(size(group.column(*at)).max(0)))
                    .and_then(|sum| usize::try_from(sum).ok())
                    .ok_or_else(|| past_counting(&part.location))
            };
            let stored = sum(parquet::file::metadata::ColumnChunkMetaData::compressed_size)?;
            let decoded = sum(parquet::file::metadata::ColumnChunkMetaData::uncompressed_size)?;
            let group_rows = group.num_rows().max(1) as usize;
            fetch = fetch.max(stored);
            batch = batch.max((decoded / group_rows).saturating_mul(group_rows.min(SCAN_BATCH_ROWS)));
        }
        if part.size <= SMALL_PART {
            fetch = part.size as usize;
        }
        // A width past what a `usize` holds is held as its largest, and refused below.
        let width = ((bytes / rows) as usize).saturating_add(names + ROW_IDENTITY_BYTES);
        if [width, fetch, batch].iter().any(|size| *size > LARGEST_SHAPE) {
            return Err(past_counting(&part.location));
        }
        Ok(PartShape { width, fetch, batch })
    }

    /// `GET .../rows` with what `rows_estimate` read.
    pub async fn rows_prepared(
        &self,
        run_id: &str,
        rank: i32,
        query: &RowsQuery,
        held: Option<Held>,
        prepared: RowsPrepared,
    ) -> Result<Pieces, ReadError> {
        let view = prepared.view;
        let fingerprint = query.fingerprint(run_id, rank);
        let positions = view.positions();
        let key_of = |attempt: i64, step: i64| {
            if query.all {
                (positions.get(&attempt).copied().unwrap_or(usize::MAX), step)
            } else {
                (0, step)
            }
        };
        let after: Option<(usize, i64)> = match &query.page_token {
            Some(token) => {
                let document = token_from(token)?;
                token_query(&document, &fingerprint)?;
                let (Some(attempt), Some(step)) = (
                    document.get("a").and_then(Json::as_i64),
                    document.get("s").and_then(Json::as_i64),
                ) else {
                    return Err(ReadError::bad_parameter("page_token", "not a token this server gave"));
                };
                let now = if query.all {
                    view.view_all(attempt)
                } else {
                    Some(view.view(step))
                };
                if now.as_ref() != document.get("view") {
                    return Err(ReadError::view_changed());
                }
                Some(key_of(attempt, step))
            }
            None => None,
        };
        let plan = Arc::new(Plan {
            run_id: run_id.to_string(),
            rank,
            columns: query.columns.clone(),
            from: query.from_step,
            to: query.to_step,
            all: query.all,
            cutoffs: view.cutoffs.clone(),
            positions: positions.clone(),
            after,
            page_size: query.page_size,
        });
        let mut parts: Vec<RankObject> = view
            .parts
            .iter()
            .filter(|part| meets(part, query.from_step, query.to_step))
            .filter(|part| {
                query.all
                    || view
                        .cutoffs
                        .get(&part.attempt)
                        .copied()
                        .flatten()
                        .is_none_or(|cut| part.first < cut)
            })
            .filter(|part| after.is_none_or(|after| key_of(part.attempt, part.last) > after))
            .cloned()
            .collect();
        parts.sort_by_key(|part| key_of(part.attempt, part.first));
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut read: BTreeSet<Path> = BTreeSet::new();
        let mut scanned = Scanned::default();
        let mut full = false;
        for part in &parts {
            let last_key = scanned.rows.last().map(|last| last.key);
            if full && last_key.is_some_and(|last| key_of(part.attempt, part.first) > last) {
                break;
            }
            // A small part is fetched whole; a larger one by the row groups' columns the page reads.
            let source = if part.size <= SMALL_PART {
                Source::Whole(self.object_bytes(part).await?)
            } else {
                Source::Ranges(
                    ObjectFile {
                        store: Arc::clone(&self.store),
                        path: part.location.clone(),
                        size: part.size,
                    },
                    tokio::runtime::Handle::current(),
                )
            };
            let (plan, attempt, mut holding) = (Arc::clone(&plan), part.attempt, std::mem::take(&mut scanned));
            let page_size = query.page_size;
            let (names, kept, now_full) = blocking(move || {
                let names = plan.scan(source, attempt, &mut holding)?;
                let full = holding.trim(page_size);
                Ok::<_, String>((names, holding, full))
            })
            .await?
            .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
            scanned = kept;
            full = now_full;
            read.insert(part.location.clone());
            seen.extend(names);
        }
        // A column no part of the rank has is refused (section 3.2); the parts not read are asked by their
        // footers only when a named column was in none of the parts read.
        let mut missing: Vec<&String> = query.columns.iter().filter(|name| !seen.contains(*name)).collect();
        if !missing.is_empty() {
            for part in view.parts.iter().filter(|part| !read.contains(&part.location)) {
                seen.extend(self.part_columns(part).await?);
                missing.retain(|name| !seen.contains(*name));
                if missing.is_empty() {
                    break;
                }
            }
        }
        if let Some(name) = missing.first() {
            return Err(ReadError::unknown_column(name));
        }
        let page_size = query.page_size;
        let all = query.all;
        let stored_through = view.stored_through();
        blocking(move || {
            // Written in pieces, each row's own text (written by serde_json in `scan`) given back once
            // written: the rows and the body together hold about a page. The page's own keys around them
            // are fixed text; its values are written by serde_json.
            let mut body = Pieces::new();
            let total = scanned.rows.len();
            body.push(b"{\"rows\":[");
            let mut size = 0usize;
            let mut written = 0usize;
            let mut last: Option<(i64, i64)> = None;
            for row in scanned.rows.iter_mut() {
                if written >= page_size || (written > 0 && size + row.len() > PAGE_BYTES) {
                    break;
                }
                if written > 0 {
                    body.push(b",");
                }
                size += row.len();
                body.push(&std::mem::take(&mut row.text));
                written += 1;
                last = Some((row.attempt, row.step));
            }
            body.push(b"]");
            if let (true, Some((attempt, step))) = (total > written, last) {
                let view_now = if all {
                    view.view_all(attempt).unwrap_or(Json::Null)
                } else {
                    view.view(step)
                };
                let token = token_of(
                    &Json::obj()
                        .with("v", 1i64)
                        .with("q", fingerprint.as_str())
                        .with("a", attempt)
                        .with("s", step)
                        .with("view", view_now),
                );
                body.push(b",\"next_page_token\":");
                serde_json::to_writer(&mut body, &token).expect(ALWAYS_WRITTEN);
            }
            body.push(b",\"stored_through\":");
            serde_json::to_writer(&mut body, &stored_through).expect(ALWAYS_WRITTEN);
            body.push(b",\"held\":");
            serde_json::to_writer(&mut body, &held_json(held)).expect(ALWAYS_WRITTEN);
            body.push(b"}");
            drop(scanned);
            body
        })
        .await
    }
}
