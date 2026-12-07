use std::sync::Arc;

use arrow::array::{Array, FixedSizeBinaryArray, Int32Array, Int64Array, RecordBatch};
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};

#[cfg(doc)]
use super::Storage;
use super::{is_part, is_scalars, leaf_index, Error, ObjectFamily, ObjectFile, SEQ};

/// The attempt of the folder an object is in (`attempt=<a>/<name>`), 0 when its folder is no attempt's.
fn folder_attempt(location: &Path) -> i64 {
    let parts: Vec<_> = location.parts().collect();
    parts
        .len()
        .checked_sub(2)
        .and_then(|at| parts[at].as_ref().strip_prefix("attempt=")?.parse().ok())
        .unwrap_or(0)
}

/// The Int64 or Int32 column `name` of `batch`, by position in the projection; an error naming the object if
/// it has another type.
fn int64<'b>(batch: &'b RecordBatch, name: &str, location: &Path) -> Result<Option<&'b Int64Array>, Error> {
    match batch.column_by_name(name) {
        None => Ok(None),
        Some(column) => column
            .as_any()
            .downcast_ref::<Int64Array>()
            .map(Some)
            .ok_or_else(|| format!("{location}: its column {name} is {}, not Int64", column.data_type()).into()),
    }
}

fn int32<'b>(batch: &'b RecordBatch, name: &str, location: &Path) -> Result<Option<&'b Int32Array>, Error> {
    match batch.column_by_name(name) {
        None => Ok(None),
        Some(column) => column
            .as_any()
            .downcast_ref::<Int32Array>()
            .map(Some)
            .ok_or_else(|| format!("{location}: its column {name} is {}, not Int32", column.data_type()).into()),
    }
}

pub(super) async fn read(store: Arc<dyn ObjectStore>, location: &Path, size: Option<u64>) -> Result<PartProofs, Error> {
    let (family, key) = if is_part(location) {
        (ObjectFamily::Part, "step")
    } else if is_scalars(location) {
        (ObjectFamily::Scalars, SEQ)
    } else {
        return Err(format!("{location} is neither a part nor a scalars object").into());
    };
    // The object's size, for the footer's place: asked for (HEAD) unless the caller has just asked (round 6).
    let size = match size {
        Some(size) => size,
        None => store.head(location).await?.size,
    };
    let file = ObjectFile {
        store,
        path: location.clone(),
        size,
    };
    let builder = ParquetRecordBatchStreamBuilder::new(file).await?;
    let wanted: Vec<&str> = ["attempt", key, RECORD_SHA256]
        .into_iter()
        .chain(PLACE_COLUMNS)
        .collect();
    let schema = builder.parquet_schema();
    let leaves: Vec<usize> = wanted.iter().filter_map(|name| leaf_index(schema, name)).collect();
    let has = |name: &str| leaf_index(schema, name).is_some();
    if !has(key) {
        return Err(format!("{location} has no {key} column").into());
    }
    let hashed = has(RECORD_SHA256);
    let placed = PLACE_COLUMNS.iter().all(|name| has(name));
    let mut missing: Vec<&'static str> = std::iter::once(RECORD_SHA256)
        .chain(PLACE_COLUMNS)
        .filter(|name| !has(name))
        .collect();
    let has_attempt = has("attempt");
    let mask = ProjectionMask::leaves(schema, leaves);
    let batches: Vec<RecordBatch> = builder.with_projection(mask).build()?.try_collect().await?;
    let attempt_here = folder_attempt(location);
    // An `attempt` column that is absent or not Int64 is reported missing and the folder's attempt taken: the
    // folder names the attempt the object was written for, so nothing of the proof rests on the column.
    let attempt_typed = batches
        .first()
        .and_then(|batch| batch.column_by_name("attempt"))
        .map_or(has_attempt, |column| {
            column.as_any().downcast_ref::<Int64Array>().is_some()
        });
    if !has_attempt || !attempt_typed {
        missing.insert(0, "attempt");
    }
    let mut rows = Vec::new();
    for batch in &batches {
        let attempts = if attempt_typed {
            int64(batch, "attempt", location)?
        } else {
            None
        };
        let keys = int64(batch, key, location)?.ok_or_else(|| format!("{location} has no {key} column"))?;
        let shas = match batch.column_by_name(RECORD_SHA256) {
            None => None,
            Some(column) => Some(
                column
                    .as_any()
                    .downcast_ref::<FixedSizeBinaryArray>()
                    .filter(|shas| shas.value_length() == 32)
                    .ok_or_else(|| {
                        format!(
                            "{location}: its column {RECORD_SHA256} is {}, not FixedSizeBinary(32)",
                            column.data_type()
                        )
                    })?,
            ),
        };
        let starts = int64(batch, PLACE_COLUMNS[0], location)?;
        let ends = int64(batch, PLACE_COLUMNS[1], location)?;
        let lines = int32(batch, PLACE_COLUMNS[2], location)?;
        let counts = int32(batch, PLACE_COLUMNS[3], location)?;
        for row in 0..batch.num_rows() {
            let attempt = attempts
                .filter(|attempts| !attempts.is_null(row))
                .map_or(attempt_here, |attempts| attempts.value(row));
            let sha256 = shas.filter(|shas| !shas.is_null(row)).map(|shas| {
                let mut sha = [0u8; 32];
                sha.copy_from_slice(shas.value(row));
                sha
            });
            let place = match (starts, ends, lines, counts) {
                (Some(starts), Some(ends), Some(lines), Some(counts))
                    if !(starts.is_null(row) || ends.is_null(row) || lines.is_null(row) || counts.is_null(row)) =>
                {
                    Some(ProofPlace {
                        start: starts.value(row),
                        end: ends.value(row),
                        line: lines.value(row),
                        lines: counts.value(row),
                    })
                }
                _ => None,
            };
            rows.push(ProofRow {
                attempt,
                key: (!keys.is_null(row)).then(|| keys.value(row)),
                sha256,
                place,
            });
        }
    }
    Ok(PartProofs {
        location: location.clone(),
        family,
        rows,
        hashed,
        placed,
        missing,
    })
}

/// The place of a record in its source, from a part's four place columns (contract point 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofPlace {
    pub start: i64,
    pub end: i64,
    pub line: i32,
    pub lines: i32,
}

/// One row of a part or scalars object as [`Storage::part_proofs`] reads it: its key, and its hash and place
/// where the object has them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofRow {
    pub attempt: i64,
    /// The row's step (a part) or `seq` (a scalars object); none for a row whose key column is null.
    pub key: Option<i64>,
    pub sha256: Option<[u8; 32]>,
    pub place: Option<ProofPlace>,
}

/// The key, hash and place columns of one stored object, in row order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartProofs {
    pub location: Path,
    pub family: ObjectFamily,
    pub rows: Vec<ProofRow>,
    /// Whether the object has the `record_sha256` column (every part stored before Dec 2026 has not).
    pub hashed: bool,
    /// Whether the object has all four place columns.
    pub placed: bool,
    /// The columns of `attempt`, `record_sha256`, `source_start`, `source_end`, `source_line` and `source_lines` the
    /// object does not have (`attempt` also when it is not Int64; the folder's attempt is then taken), in that
    /// order: empty for an object written with the proof.
    pub missing: Vec<&'static str>,
}

/// The column of a record's SHA-256 (contract point 1): `FixedSizeBinary(32)`, nullable.
pub const RECORD_SHA256: &str = "record_sha256";

/// The four place columns (contract point 2), in the order [`PartProofs::missing`] names them after
/// [`RECORD_SHA256`].
pub const PLACE_COLUMNS: [&str; 4] = ["source_start", "source_end", "source_line", "source_lines"];
