//! Parquet footers and ranged reads of the store's objects: [`ObjectFile`], an object read by ranges for Parquet's
//! stream reader, [`FooterSuffixFetch`], a footer read from the end of an object, and the highest step or `seq` of
//! an attempt read from its parts' footer statistics (`Storage::max_step`, `Storage::max_seq`). The read API's
//! scans and series read parts through `ObjectFile` too. As parquet's `async_reader` keeps its object store reader
//! (`store.rs`) and its footer fetches (`metadata.rs`) in modules of their own.
//!
//! It uses `object_store`'s ranged gets, parquet's metadata reader, the name tests of its sibling `names`, and the
//! parent's `Storage` and `SEQ`.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, TryFutureExt, TryStreamExt};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::async_reader::{MetadataFetch, MetadataSuffixFetch};
use parquet::arrow::ProjectionMask;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::statistics::Statistics;

use super::names::{is_part, is_scalars, name_max_step, name_seqs};
use super::{Error, Storage, SEQ};

/// The first read from the end of a part. The server's own parts have footers of about
/// 7.2 to 7.7 KiB (measured Nov 14, 2026 on router-only and full captures), and longer
/// statistics or more columns make them grow; 64 KiB leaves room and stays small next to
/// a part. A larger footer costs a second read, never a wrong answer.
pub(crate) const FOOTER_PREFETCH_BYTES: usize = 64 * 1024;

/// The leaf of a Parquet schema whose path is `name`, a top-level column.
pub(crate) fn leaf_index(schema: &parquet::schema::types::SchemaDescriptor, name: &str) -> Option<usize> {
    schema
        .columns()
        .iter()
        .position(|column| column.path().string() == name)
}

fn to_parquet_err(err: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(err))
}

/// An object of the store read by ranges, for Parquet's stream reader (a row group's columns at a time), its footer
/// read as [`FooterSuffixFetch`] reads it. The read API's scans and series read parts through it too.
pub(crate) struct ObjectFile {
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) path: Path,
    pub(crate) size: u64,
}

impl parquet::arrow::async_reader::AsyncFileReader for ObjectFile {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            self.store
                .get_range(&self.path, range)
                .await
                .map_err(|error| ParquetError::External(Box::new(error)))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        _options: Option<&'a parquet::arrow::arrow_reader::ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<parquet::file::metadata::ParquetMetaData>>> {
        async move {
            let metadata = ParquetMetaDataReader::new()
                .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
                .load_via_suffix_and_finish(FooterSuffixFetch {
                    store: self.store.as_ref(),
                    path: &self.path,
                    size: self.size,
                })
                .await?;
            Ok(Arc::new(metadata))
        }
        .boxed()
    }
}

/// A Parquet footer read from the end of an object (`max_step`, `max_seq`, and the read API's column
/// check in `read.rs`).
pub(crate) struct FooterSuffixFetch<'a> {
    pub(crate) store: &'a dyn ObjectStore,
    pub(crate) path: &'a Path,
    pub(crate) size: u64,
}

impl MetadataFetch for FooterSuffixFetch<'_> {
    fn fetch(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        self.store.get_range(self.path, range).map_err(to_parquet_err).boxed()
    }
}

impl MetadataSuffixFetch for FooterSuffixFetch<'_> {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let options = GetOptions {
            range: Some(GetRange::Suffix(suffix as u64)),
            ..Default::default()
        };
        async move {
            match self.store.get_opts(self.path, options).await {
                Ok(response) => response.bytes().await.map_err(to_parquet_err),
                Err(object_store::Error::NotSupported { .. }) => {
                    let start = self.size.saturating_sub(suffix as u64);
                    self.store
                        .get_range(self.path, start..self.size)
                        .await
                        .map_err(to_parquet_err)
                }
                Err(err) => Err(to_parquet_err(err)),
            }
        }
        .boxed()
    }
}

impl Storage {
    /// The highest step already stored for this attempt of this rank, from the `step` column statistics in
    /// the Parquet footers. Only the parts whose file name claims the highest last step are
    /// opened; a part whose name gives no step range is always opened.
    ///
    /// A failure of the listing is an error of the store, whatever its kind (lane S2, round 5, Dec 5, 2026): the
    /// caller answers UNAVAILABLE and keeps nothing, and the next batch lists again. Only the read of one named part's
    /// footer can find that part unreadable (`ledger::is_unreadable`, asked about that part alone): its name's last
    /// step is taken for it (a part whose name gives none adds nothing). Until round 5 the caller asked
    /// `is_unreadable` about whatever this returned, so a listing refused for permission (a folder of mode 644)
    /// read as an unreadable part, and the watermark came from another listing that had passed every object over:
    /// none, kept for the server's life, and rows stored twice.
    ///
    /// The parts are those [`rank_parts`](Self::rank_parts) lists (`part-*.parquet`),
    /// and no other file: a row that only some other file holds would be below the watermark,
    /// dropped by ingest, and never read (RS09, lane V7, Nov 19, 2026). A part whose footer has
    /// no statistics for the step column is read for its step column.
    pub async fn max_step(&self, run_id: &str, rank: i32, attempt: i64) -> Result<Option<i64>, Error> {
        let dir = self.attempt_dir(run_id, rank, attempt);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut named: Vec<(Option<i64>, Path, u64)> = objects
            .into_iter()
            .filter(|object| is_part(&object.location))
            .map(|object| (name_max_step(&object.location), object.location, object.size))
            .collect();
        let newest = named.iter().filter_map(|(step, _, _)| *step).max();
        named.retain(|(step, _, _)| step.is_none() || *step == newest);
        let mut max = None;
        for (step, path, size) in named {
            let held = match self.footer_max(&path, size, "step").await {
                Ok(held) => held,
                Err(error) if crate::ledger::is_unreadable(&path, error.as_ref()) => step,
                Err(error) => return Err(error),
            };
            max = max.max(held);
        }
        Ok(max)
    }

    /// The highest `seq` already stored for this attempt of this rank: its scalar-only rows' own
    /// watermark (`WAVE_AL_CONTRACT.md` section 4.5), from the names of the attempt's
    /// `scalars-<first>-<last>.parquet` objects, the highest last `seq` they name. An object whose
    /// name gives no `seq` range is read by its footer (the `seq` column's statistics, or the column
    /// itself without them), as `max_step` reads a part. None when the attempt has no such object. As in
    /// `max_step`, a failure of the listing is an error of the store, and only one named object's footer can be
    /// unreadable: such an object, whose name gives no range, adds nothing.
    pub async fn max_seq(&self, run_id: &str, rank: i32, attempt: i64) -> Result<Option<i64>, Error> {
        let dir = self.attempt_dir(run_id, rank, attempt);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut max = None;
        for object in objects.into_iter().filter(|object| is_scalars(&object.location)) {
            let held = match name_seqs(&object.location) {
                Some((_, last)) => Some(last),
                None => match self.footer_max(&object.location, object.size, SEQ).await {
                    Ok(held) => held,
                    Err(error) if crate::ledger::is_unreadable(&object.location, error.as_ref()) => None,
                    Err(error) => return Err(error),
                },
            };
            max = max.max(held);
        }
        Ok(max)
    }

    /// The highest value of the Int64 column `name` in the Parquet file at `path` of `size` bytes, from
    /// the row-group statistics in its footer, or from the column itself where they are missing; none
    /// when the file has no such column.
    async fn footer_max(&self, path: &Path, size: u64, name: &str) -> Result<Option<i64>, Error> {
        // The default PageIndexPolicy::Skip: the row-group statistics in the footer hold
        // the step range, so the page indexes, stored before the footer, are never fetched.
        // (Loading them after a suffix read sliced the wrong bytes before parquet 60.0,
        // arrow-rs#11207, fixed by #11208; the pinned 60.2.0 has the fix.)
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path,
                size,
            })
            .await?;
        let Some(column) = leaf_index(metadata.file_metadata().schema_descr(), name) else {
            return Ok(None);
        };
        let mut max = None;
        let mut complete = true;
        for row_group in metadata.row_groups() {
            match row_group.column(column).statistics() {
                Some(Statistics::Int64(stats)) if stats.max_opt().is_some() => {
                    max = max.max(stats.max_opt().copied());
                }
                // No statistics, or none for this row group (all its values null, which no
                // writer makes for a step, gives none too): its values are read.
                _ => complete = complete && row_group.num_rows() == 0,
            }
        }
        if !complete {
            max = max.max(self.highest_step(path, column).await?);
        }
        Ok(max)
    }

    /// The highest value in a part's Int64 column (leaf `column`, its step or `seq`), read alone.
    async fn highest_step(&self, path: &Path, column: usize) -> Result<Option<i64>, Error> {
        use arrow::array::{Array, Int64Array};
        let bytes = self.store.get(path).await?.bytes().await?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
        let mask = ProjectionMask::leaves(builder.parquet_schema(), [column]);
        let mut max = None;
        for batch in builder.with_projection(mask).build()? {
            let batch = batch?;
            if let Some(steps) = batch.column(0).as_any().downcast_ref::<Int64Array>() {
                max = max.max(steps.iter().flatten().max());
            }
        }
        Ok(max)
    }
}
