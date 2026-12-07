//! Create-only writes (`PutMode::Create`, since Dec 4, 2026, lane S1): a part, a scalars object or a ledger entry is
//! created only if no object has its name, and a name met is compared row by row with what was to be written
//! ([`Outcome`], [`Created`], [`CreateRefused`]). Also the probe, at start, of whether the store refuses to create
//! an object whose name is taken (`Storage::probe_create_only`). As influxdb3_write keeps the persister, which writes
//! the store's Parquet files and documents, apart from the paths it writes them under.
//!
//! It uses `object_store`'s conditional put, parquet's writer and reader, the parent's `Storage`, `new_store_id` and
//! `SEQ`, `RECORD_SHA256` of its sibling `proofs`, and `libc`'s error numbers for the probe's sentence.

use arrow::record_batch::RecordBatch;
use bytes::Bytes;
use object_store::path::Path;
use object_store::{ObjectStoreExt, PutMode, PutOptions, PutPayload};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::catalog::events::CatalogEvent;

use super::proofs::RECORD_SHA256;
use super::{new_store_id, Error, ObjectFamily, Storage, SCALARS_PREFIX, SEQ};

/// Why a create-only write of a part or a scalars object was refused ([`Storage::write_part`],
/// [`Storage::write_scalars`]). Returned inside the crate's boxed [`Error`], so a caller tells it from a store
/// error with `error.downcast_ref::<CreateRefused>()`. Nothing was written or replaced in either case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreateRefused {
    /// An object of that name is stored and holds other rows than those written (compared as decoded rows, not
    /// as file bytes): other values, fewer or more rows, or other columns. `said` is the sentence.
    Differs {
        location: Path,
        family: ObjectFamily,
        said: String,
    },
    /// The store answered that it cannot create an object only when none of its name exists (`NotImplemented`
    /// to `PutMode::Create`, as S3 with conditional puts turned off does). [`Storage::probe_create_only`] at the
    /// start keeps a server off such a store; this is what a write says if it meets one anyway.
    NotSupported { location: Path, said: String },
}

impl std::fmt::Display for CreateRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CreateRefused::Differs { said, .. } | CreateRefused::NotSupported { said, .. } => f.write_str(said),
        }
    }
}

impl std::error::Error for CreateRefused {}

/// What a create-only write found under the object's name ([`Storage::create_part`], [`Storage::create_scalars`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// No object had the name: these rows are stored now.
    New,
    /// An object of the name holds the same rows: an earlier put of them landed (a put that reported failure
    /// after the store had committed it, tried again). Nothing was written.
    Same,
    /// An object of the name holds other rows; nothing was written or replaced.
    Differs(CreateRefused),
}

/// A create-only write's result: the object's name, what was found, and the object's rows and bytes as stored
/// (for `Same` and `Differs`, those of the object already there).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Created {
    pub location: Path,
    pub outcome: Outcome,
    pub rows: u64,
    pub bytes: u64,
    /// Whether the rows written have the `record_sha256` column (the ledger's `hashed`).
    pub hashed: bool,
}

/// The name every probe object of [`Storage::probe_create_only`] starts with; the rest is 32 lowercase hex digits
/// and `.json`.
pub const PROBE_PREFIX: &str = "create-probe-";

/// Whether `name` is a probe object's: `create-probe-<32 lowercase hex digits>.json`.
pub(super) fn is_probe(name: &str) -> bool {
    name.strip_prefix(PROBE_PREFIX)
        .and_then(|rest| rest.strip_suffix(".json"))
        .is_some_and(|hex| hex.len() == 32 && hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
}

impl Created {
    /// The location for `New` and `Same`; the refusal, boxed, for `Differs`: what `write_part` and
    /// `write_scalars` return.
    pub fn into_written(self) -> Result<Path, Error> {
        match self.outcome {
            Outcome::Differs(refused) => Err(Box::new(refused)),
            Outcome::New | Outcome::Same => Ok(self.location),
        }
    }
}

/// The rows of a Parquet file, every column, as one batch.
fn decode_whole(bytes: Bytes) -> Result<RecordBatch, Error> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let schema = builder.schema().clone();
    let batches = builder.build()?.collect::<Result<Vec<_>, _>>()?;
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

/// How `stored` differs from `written`, first difference only: other columns (by name and type), another number of
/// rows, or the first column and row whose values differ (Arrow's equality: nulls and values, floats by their bits).
/// None when they are the same rows.
fn rows_differ(stored: &RecordBatch, written: &RecordBatch) -> Option<String> {
    let columns = |batch: &RecordBatch| -> Vec<String> {
        batch
            .schema()
            .fields()
            .iter()
            .map(|field| format!("{} {}", field.name(), field.data_type()))
            .collect()
    };
    let (held, these) = (columns(stored), columns(written));
    if held != these {
        return Some(format!(
            "other columns: stored {}; written {}",
            held.join(", "),
            these.join(", ")
        ));
    }
    if stored.num_rows() != written.num_rows() {
        return Some(format!(
            "{} rows stored, {} written",
            stored.num_rows(),
            written.num_rows()
        ));
    }
    let schema = stored.schema();
    for (index, field) in schema.fields().iter().enumerate() {
        let (held, these) = (stored.column(index), written.column(index));
        if held.to_data() == these.to_data() {
            continue;
        }
        let row = (0..held.len())
            .find(|&row| held.slice(row, 1).to_data() != these.slice(row, 1).to_data())
            .unwrap_or(0);
        let key = [SEQ, "step"]
            .iter()
            .find_map(|name| key_at(written, name, row).map(|value| format!(", {name} {value}")))
            .unwrap_or_default();
        return Some(format!("column {} differs first at row {row}{key}", field.name()));
    }
    None
}

/// The value of the Int64 column `name` at `row`, if the batch has it and it is not null there.
fn key_at(batch: &RecordBatch, name: &str, row: usize) -> Option<i64> {
    use arrow::array::{Array, Int64Array};
    let column = batch.column_by_name(name)?.as_any().downcast_ref::<Int64Array>()?;
    (!column.is_null(row)).then(|| column.value(row))
}

/// The lowest and highest value of the Int64 column `name`; none without the column or a value in it.
fn key_range(batch: &RecordBatch, name: &str) -> Option<(i64, i64)> {
    use arrow::array::Int64Array;
    let column = batch.column_by_name(name)?.as_any().downcast_ref::<Int64Array>()?;
    let values = column.iter().flatten();
    values.fold(None, |range, value| {
        Some(range.map_or((value, value), |(low, high): (i64, i64)| {
            (low.min(value), high.max(value))
        }))
    })
}

/// The operating system's error number of the first `std::io::Error` in `error`'s chain of sources, itself included.
fn io_errno(error: &(dyn std::error::Error + 'static)) -> Option<i32> {
    let mut at: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = at {
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            return io.raw_os_error();
        }
        at = error.source();
    }
    None
}

/// The sentence of a probe that failed with `error`: why, and the way out.
fn probe_refusal(path: &Path, error: object_store::Error) -> String {
    match error {
        object_store::Error::NotImplemented { .. } => format!(
            "the store cannot create an object only when no object of its name exists (it answered the probe {path} \
             that a conditional create is not supported), and every part, scalars object and ledger entry is written \
             that way so that nothing stored is ever replaced: on S3 turn conditional puts on \
             (AWS_CONDITIONAL_PUT=etag, its default, on a service that honours If-None-Match), or keep the store on a \
             local filesystem with hard links"
        ),
        object_store::Error::Generic {
            store: "LocalFileSystem",
            ref source,
        } if source.to_string().starts_with("Unable to rename file") => {
            // `LocalFileSystem` gives this text for any failure of its hard link but an existing name: a filesystem
            // without hard links, and a refusal of permission alike. The operating system's error number, which its
            // error keeps as its source, tells them apart where it is there.
            let io = source
                .source()
                .and_then(|inner| inner.downcast_ref::<std::io::Error>())
                .or_else(|| source.downcast_ref::<std::io::Error>());
            match io.and_then(std::io::Error::raw_os_error) {
                Some(errno) if [libc::ENOTSUP, libc::EOPNOTSUPP, libc::ENOSYS].contains(&errno) => format!(
                    "the store's local filesystem has no hard links, which a create-only write needs (the probe \
                     {path} gave \"{source}\", as an exFAT volume did on Dec 4, 2026): keep the store on a \
                     filesystem with hard links, such as APFS, ext4 or XFS"
                ),
                Some(errno) if [libc::EACCES, libc::EROFS].contains(&errno) => format!(
                    "the server may not write the probe {path} in the store's folder (\"{source}\"): give the server's \
                     user write access to the store's folder, or keep the store where it may write"
                ),
                _ => format!(
                    "the store's local filesystem refused the hard link that a create-only write needs (the probe \
                     {path} gave \"{source}\"), either because it has no hard links (an exFAT volume answered so on \
                     Dec 4, 2026) or because the server may not write there: keep the store on a filesystem with hard \
                     links, such as APFS, ext4 or XFS, in a folder the server's user may write"
                ),
            }
        }
        // Any other step of a local put (the staging file, its folder) refused for permission or a read-only
        // filesystem, before any hard link is tried.
        object_store::Error::Generic {
            store: "LocalFileSystem",
            ref source,
        } if io_errno(source.as_ref()).is_some_and(|errno| [libc::EACCES, libc::EROFS].contains(&errno)) => format!(
            "the server may not write the probe {path} in the store's folder (\"{source}\"): give the server's user write \
             access to the store's folder, or keep the store where it may write"
        ),
        other => format!("the store could not be tried for create-only writes: the probe {path} gave {other}"),
    }
}

/// `batches` as the bytes of one Parquet file, compressed as every part is.
fn parquet_bytes(batches: &[RecordBatch]) -> Result<Vec<u8>, Error> {
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, batches[0].schema(), Some(properties))?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(bytes)
}

impl Storage {
    /// Writes `batches` as one immutable part, `attempt=<a>/part-<min_step:08>-<max_step:08>.parquet`, and returns its
    /// path. All batches share a schema. The part is created only if no object has its name ([`Storage::create_part`]):
    /// one met there that holds the same rows is these rows stored by an earlier put and is `Ok`; one that holds other
    /// rows is the error [`CreateRefused::Differs`], and the stored part stays as it was. Until Dec 4, 2026 this was a
    /// plain put, and a second write of a name replaced the part, also with other values or fewer rows.
    pub async fn write_part(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        min_step: i64,
        max_step: i64,
    ) -> Result<Path, Error> {
        let created = self
            .create_part(run_id, rank, attempt, batches, min_step, max_step)
            .await?;
        created.into_written()
    }

    /// Writes `batches`, scalar-only rows of one attempt whose `seq` rises from `first_seq` to
    /// `last_seq`, as `attempt=<a>/scalars-<first_seq:08>-<last_seq:08>.parquet` (`WAVE_AL_CONTRACT.md`
    /// section 4.5), and returns its path. All batches share a schema.
    ///
    /// The object is created only if there is none of that name ([`Storage::create_scalars`]), so a stored object is
    /// never replaced. A create that meets an existing object compares its rows with these: the same rows are these
    /// rows stored (a `PUT` that reported failure after storing them, tried again under the same name), and `Ok`;
    /// other rows are the error [`CreateRefused::Differs`], and the caller keeps the rows. Until Dec 4, 2026 only the
    /// first and last `seq` were compared, so changed values or a missing middle row passed; and a backend that
    /// cannot create conditionally was asked whether the object existed and then written plainly, which is now the
    /// error [`CreateRefused::NotSupported`].
    pub async fn write_scalars(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        first_seq: i64,
        last_seq: i64,
    ) -> Result<Path, Error> {
        let created = self
            .create_scalars(run_id, rank, attempt, batches, first_seq, last_seq)
            .await?;
        created.into_written()
    }

    /// Writes `batches` as one part, created only if no object has its name, and says what it found there
    /// ([`Outcome`]): `New`, `Same` (an earlier put of these rows landed) or `Differs` (nothing written). The
    /// catalog is offered the part for `New` and `Same`. An error is a store error, or
    /// [`CreateRefused::NotSupported`] for a backend that cannot create conditionally.
    pub async fn create_part(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        min_step: i64,
        max_step: i64,
    ) -> Result<Created, Error> {
        let path = self
            .attempt_dir(run_id, rank, attempt)
            .join(format!("part-{min_step:08}-{max_step:08}.parquet"));
        let these = format!("step {min_step} to {max_step}");
        let created = self.create_object(&path, ObjectFamily::Part, batches, &these).await?;
        if !matches!(created.outcome, Outcome::Differs(_)) {
            self.offer(|| CatalogEvent::Part {
                run_id: run_id.to_string(),
                rank,
                attempt,
                key: path.to_string(),
                last_step: max_step,
            });
        }
        Ok(created)
    }

    /// Writes `batches` as one scalars object, created only if no object has its name, and says what it found there
    /// ([`Outcome`]), as [`Storage::create_part`] does. The catalog is offered the object for `New`
    /// and `Same`.
    pub async fn create_scalars(
        &self,
        run_id: &str,
        rank: i32,
        attempt: i64,
        batches: &[RecordBatch],
        first_seq: i64,
        last_seq: i64,
    ) -> Result<Created, Error> {
        let path = self
            .attempt_dir(run_id, rank, attempt)
            .join(format!("{SCALARS_PREFIX}{first_seq:08}-{last_seq:08}.parquet"));
        let these = format!("seq {first_seq} to {last_seq}");
        let created = self
            .create_object(&path, ObjectFamily::Scalars, batches, &these)
            .await?;
        if matches!(created.outcome, Outcome::Differs(_)) {
            return Ok(created);
        }
        self.offer(|| CatalogEvent::Scalars {
            run_id: run_id.to_string(),
            rank,
            attempt,
            key: path.to_string(),
        });
        Ok(created)
    }

    /// Creates the object `path` of `family` from `batches` (`PutMode::Create`: a hard link on local disk,
    /// `If-None-Match: *` on S3, a generation match on GCS). On `AlreadyExists` the stored object is read and its
    /// rows compared with these, decoded from the bytes this write would have stored so that both sides go through
    /// the same Parquet round trip: names, types and values of every column, row by row (a NaN equals itself, as
    /// Arrow compares values by their bits). `these` says the rows' range in the refusal.
    async fn create_object(
        &self,
        path: &Path,
        family: ObjectFamily,
        batches: &[RecordBatch],
        these: &str,
    ) -> Result<Created, Error> {
        let bytes = Bytes::from(parquet_bytes(batches)?);
        let rows: u64 = batches.iter().map(|batch| batch.num_rows() as u64).sum();
        let hashed = batches
            .first()
            .is_some_and(|batch| batch.schema().field_with_name(RECORD_SHA256).is_ok());
        let create = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self.store.put_opts(path, PutPayload::from(bytes.clone()), create).await {
            Ok(_) => {
                return Ok(Created {
                    location: path.clone(),
                    outcome: Outcome::New,
                    rows,
                    bytes: bytes.len() as u64,
                    hashed,
                })
            }
            Err(object_store::Error::AlreadyExists { .. }) => {}
            Err(object_store::Error::NotImplemented { .. }) => {
                return Err(Box::new(CreateRefused::NotSupported {
                    location: path.clone(),
                    said: format!(
                        "cannot write {path}: the store cannot create an object only when no object of its name \
                         exists (a conditional create is not supported), and the server never replaces a stored \
                         part or scalars object; on S3 turn conditional puts on (AWS_CONDITIONAL_PUT=etag, its \
                         default, on a service that honours If-None-Match), or keep the store on a local filesystem \
                         with hard links"
                    ),
                }))
            }
            Err(error) => return Err(error.into()),
        }
        let stored = self.store.get(path).await?.bytes().await?;
        let stored_size = stored.len() as u64;
        let (held, stored_rows) = match decode_whole(stored) {
            Ok(held) => {
                let count = held.num_rows() as u64;
                (Ok(held), count)
            }
            Err(error) => (Err(error), 0),
        };
        let written = decode_whole(bytes)?;
        let differs = match &held {
            Ok(held) => rows_differ(held, &written),
            Err(error) => Some(format!("it cannot be read as Parquet: {error}")),
        };
        let outcome = match differs {
            None => Outcome::Same,
            Some(reason) => {
                let holds = match family {
                    ObjectFamily::Part => "other rows".to_string(),
                    ObjectFamily::Scalars => held.as_ref().ok().and_then(|held| key_range(held, SEQ)).map_or_else(
                        || "no seq".to_string(),
                        |(first, last)| format!("seq {first} to {last}"),
                    ),
                };
                Outcome::Differs(CreateRefused::Differs {
                    location: path.clone(),
                    family,
                    said: format!(
                        "{path} already exists and holds {holds}, not these rows of {these} ({reason}); the rows \
                         are kept and nothing is replaced"
                    ),
                })
            }
        };
        Ok(Created {
            location: path.clone(),
            outcome,
            rows: stored_rows,
            bytes: stored_size,
            hashed,
        })
    }

    /// Whether the store refuses to create an object whose name is taken, which every part, scalars object and
    /// ledger entry is written by: one probe object, `create-probe-<32 hex digits>.json` at the store's root, is
    /// created twice under one fresh name, and the store passes only if the first create succeeds and the second is
    /// refused with `AlreadyExists`. The probe is removed afterwards when the store lets it be (a removal that fails
    /// is not an error: the object is a few bytes, and a later sweep of staging files never takes it for one).
    ///
    /// Fails with one sentence that says why and the way out for a store that answers `NotImplemented` (S3 with
    /// conditional puts off), for one whose second create succeeds (a service that ignores `If-None-Match`, or the
    /// GCS emulator, which ignores the generation precondition), and for a local filesystem whose hard link fails (an
    /// exFAT volume answered "Unable to rename file: Operation not supported" on Dec 4, 2026). Any other error is the
    /// store's own, said as such. Meant for the start, before the first write; nothing calls it yet.
    pub async fn probe_create_only(&self) -> Result<(), Error> {
        let name = format!("{PROBE_PREFIX}{}.json", new_store_id()?);
        let path = self.root.clone().join(name.as_str());
        let create = || PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        let payload = || PutPayload::from(Bytes::from_static(b"{\"probe\": \"tensorquill-server\"}"));
        let first = self.store.put_opts(&path, payload(), create()).await;
        let second = match first {
            Ok(_) => Some(self.store.put_opts(&path, payload(), create()).await),
            Err(_) => None,
        };
        // Removed on every way out, also when the first create's reply was lost after it landed: a probe left
        // behind is harmless, but not to be left on purpose. A removal that fails is not said.
        let _ = self.store.delete(&path).await;
        let second = match (first, second) {
            (Err(error), _) => return Err(probe_refusal(&path, error).into()),
            (Ok(_), Some(second)) => second,
            (Ok(_), None) => unreachable!("a second create follows a first that succeeded"),
        };
        match second {
            Err(object_store::Error::AlreadyExists { .. }) => Ok(()),
            Ok(_) => Err(format!(
                "the store let a second create of the probe {path} succeed over the first, so it cannot keep a stored \
                 part from being replaced (a service that ignores If-None-Match, or the GCS emulator, which ignores \
                 the generation precondition, does this): use a service that honours conditional writes (on S3 \
                 AWS_CONDITIONAL_PUT=etag on one that honours If-None-Match) or a local filesystem with hard links"
            )
            .into()),
            Err(error) => Err(probe_refusal(&path, error).into()),
        }
    }

    /// Creates the ledger entry at `path` from `bytes` (`PutMode::Create`), for `ledger.rs`, so that every object under
    /// an attempt's folder is written here: true when it is created, false when an object of that name exists (its
    /// caller reads it). A backend that cannot create conditionally is [`CreateRefused::NotSupported`].
    pub(crate) async fn create_ledger_entry(&self, path: &Path, bytes: Bytes) -> Result<bool, Error> {
        let create = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self.store.put_opts(path, PutPayload::from(bytes), create).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::AlreadyExists { .. }) => Ok(false),
            Err(object_store::Error::NotImplemented { .. }) => Err(Box::new(CreateRefused::NotSupported {
                location: path.clone(),
                said: format!(
                    "cannot write the ledger entry {path}: the store cannot create an object only when no object of \
                     its name exists (a conditional create is not supported); on S3 turn conditional puts on \
                     (AWS_CONDITIONAL_PUT=etag, its default, on a service that honours If-None-Match), or keep the \
                     store on a local filesystem with hard links"
                ),
            })),
            Err(error) => Err(error.into()),
        }
    }
}
