//! What the ledger program's modules share: store doubles that answer a create as a store we cannot run here would
//! (no conditional create, a second create that succeeds, a filesystem without hard links, a put that lands and then
//! reports failure), a counter of reads, and the rows the tests write.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use arrow::array::{ArrayRef, FixedSizeBinaryArray, Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt, PutMode,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tensorquill_server::storage::Storage;

/// How a double answers.
#[derive(Default)]
pub struct Knobs {
    /// A create (`PutMode::Create`) is `NotImplemented`, as on S3 with conditional puts turned off.
    pub no_create: AtomicBool,
    /// A create is written as a plain put: a second create of one name succeeds, as on a service that ignores
    /// `If-None-Match` or on the GCS emulator, which ignores the generation precondition.
    pub create_overwrites: AtomicBool,
    /// A create fails as `LocalFileSystem` fails it on a filesystem without hard links (an exFAT volume on Dec 4,
    /// 2026: "Unable to rename file: Operation not supported").
    pub link_fails: AtomicBool,
    /// The operating system's error number under that failure (`std::io::Error::from_raw_os_error`, which
    /// `LocalFileSystem` keeps as the source of its error); 0 for a failure that exposes none.
    pub link_errno: AtomicI32,
    /// Every put fails before its hard link, at the staging file, as `LocalFileSystem` fails on a folder the server
    /// may not write: `UnableToOpenFile` with this error number as its source; 0 for off.
    pub open_fails_errno: AtomicI32,
    /// The next this-many puts whose path holds `only_paths_with` (all when empty) are stored, and then reported
    /// as failed: the reply was lost.
    pub land_then_fail: AtomicUsize,
    pub only_paths_with: std::sync::Mutex<String>,
    pub puts: AtomicUsize,
    /// Objects returned by listings (`list`, `list_with_offset` and the objects of `list_with_delimiter`).
    pub listed: AtomicUsize,
    /// Reads of objects (whole or ranges, not a `head`) and the bytes they returned.
    pub gets: AtomicUsize,
    pub got_bytes: AtomicU64,
}

#[derive(Debug)]
pub struct Double {
    pub inner: Arc<dyn ObjectStore>,
    pub knobs: Arc<Knobs>,
}

impl fmt::Debug for Knobs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Knobs")
    }
}

impl fmt::Display for Double {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Double({})", self.inner)
    }
}

impl Double {
    pub fn over(inner: Arc<dyn ObjectStore>) -> Arc<Double> {
        Arc::new(Double {
            inner,
            knobs: Arc::new(Knobs::default()),
        })
    }

    pub fn memory() -> Arc<Double> {
        Double::over(Arc::new(InMemory::new()))
    }

    pub fn reset_reads(&self) {
        self.knobs.gets.store(0, Ordering::SeqCst);
        self.knobs.got_bytes.store(0, Ordering::SeqCst);
    }

    pub fn reads(&self) -> (usize, u64) {
        (
            self.knobs.gets.load(Ordering::SeqCst),
            self.knobs.got_bytes.load(Ordering::SeqCst),
        )
    }
}

/// The error `LocalFileSystem` gives when its hard link fails for a reason other than an existing name: its own
/// `UnableToRenameFile`, which `object_store` hands on as `Generic` with the store `LocalFileSystem`.
/// With an error number its source is the `std::io::Error`, as `LocalFileSystem`'s own error keeps it; without one it
/// says what an exFAT volume said and exposes no source.
#[derive(Debug)]
struct UnableToRename(Option<std::io::Error>);

impl fmt::Display for UnableToRename {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(io) => write!(f, "Unable to rename file: {io}"),
            None => write!(f, "Unable to rename file: Operation not supported (os error 45)"),
        }
    }
}

impl std::error::Error for UnableToRename {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.as_ref().map(|io| io as &(dyn std::error::Error + 'static))
    }
}

/// `LocalFileSystem`'s `UnableToOpenFile` of a staging file: its text, and the io error as its source.
#[derive(Debug)]
struct UnableToOpen {
    path: String,
    io: std::io::Error,
}

impl fmt::Display for UnableToOpen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Unable to open file {}#1: {}", self.path, self.io)
    }
}

impl std::error::Error for UnableToOpen {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.io)
    }
}

impl ObjectStore for Double {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        payload: PutPayload,
        mut opts: PutOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<PutResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        async move {
            self.knobs.puts.fetch_add(1, Ordering::SeqCst);
            let errno = self.knobs.open_fails_errno.load(Ordering::SeqCst);
            if errno != 0 {
                return Err(object_store::Error::Generic {
                    store: "LocalFileSystem",
                    source: Box::new(UnableToOpen {
                        path: location.to_string(),
                        io: std::io::Error::from_raw_os_error(errno),
                    }),
                });
            }
            if matches!(opts.mode, PutMode::Create) {
                if self.knobs.no_create.load(Ordering::SeqCst) {
                    return Err(object_store::Error::NotImplemented {
                        operation: "`put_opts` with mode `PutMode::Create` when conditional put is disabled".into(),
                        implementer: self.to_string(),
                    });
                }
                if self.knobs.link_fails.load(Ordering::SeqCst) {
                    return Err(object_store::Error::Generic {
                        store: "LocalFileSystem",
                        source: Box::new(UnableToRename(match self.knobs.link_errno.load(Ordering::SeqCst) {
                            0 => None,
                            errno => Some(std::io::Error::from_raw_os_error(errno)),
                        })),
                    });
                }
                if self.knobs.create_overwrites.load(Ordering::SeqCst) {
                    opts.mode = PutMode::Overwrite;
                }
            }
            let only = self.knobs.only_paths_with.lock().unwrap().clone();
            let chosen = only.is_empty() || location.as_ref().contains(only.as_str());
            if chosen
                && self
                    .knobs
                    .land_then_fail
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1))
                    .is_ok()
            {
                self.inner.put_opts(location, payload, opts).await?;
                return Err(object_store::Error::Generic {
                    store: "Double",
                    source: "stored, then the reply was lost".into(),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }
        .boxed()
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        options: GetOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<GetResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        async move {
            // A `head` is a `get_opts` too, with no body: not a read of the object's bytes.
            let head = options.head;
            let result = self.inner.get_opts(location, options).await;
            if let (Ok(got), false) = (&result, head) {
                self.knobs.gets.fetch_add(1, Ordering::SeqCst);
                self.knobs
                    .got_bytes
                    .fetch_add(got.range.end - got.range.start, Ordering::SeqCst);
            }
            result
        }
        .boxed()
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let knobs = self.knobs.clone();
        self.inner
            .list(prefix)
            .inspect_ok(move |_| {
                knobs.listed.fetch_add(1, Ordering::SeqCst);
            })
            .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let knobs = self.knobs.clone();
        self.inner
            .list_with_offset(prefix, offset)
            .inspect_ok(move |_| {
                knobs.listed.fetch_add(1, Ordering::SeqCst);
            })
            .boxed()
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 Path>,
    ) -> BoxFuture<'async_trait, object_store::Result<ListResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        async move {
            let listing = self.inner.list_with_delimiter(prefix).await?;
            self.knobs.listed.fetch_add(listing.objects.len(), Ordering::SeqCst);
            Ok(listing)
        }
        .boxed()
    }

    fn copy_opts<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 Path,
        to: &'life2 Path,
        options: CopyOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.copy_opts(from, to, options)
    }
}

/// The two stores a create differs on: in memory, and a local folder (a hard link). The folder lives as long as
/// the returned guard.
pub fn both_stores() -> Vec<(&'static str, Arc<dyn ObjectStore>, Option<tempfile::TempDir>)> {
    let folder = tempfile::tempdir().unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(folder.path()).unwrap());
    vec![
        ("memory", Arc::new(InMemory::new()) as Arc<dyn ObjectStore>, None),
        ("local", local, Some(folder)),
    ]
}

pub fn storage(store: Arc<dyn ObjectStore>) -> Storage {
    Storage::new(store, Path::from("root"))
}

/// The bytes of a stored object.
pub async fn bytes_of(store: &dyn ObjectStore, location: &Path) -> bytes::Bytes {
    store.get(location).await.unwrap().bytes().await.unwrap()
}

/// Every object under `prefix`, by name.
pub async fn names_under(store: &dyn ObjectStore, prefix: &str) -> Vec<String> {
    let prefix = Path::from(prefix);
    let mut names: Vec<String> = store
        .list(Some(&prefix))
        .map_ok(|meta| meta.location.to_string())
        .try_collect()
        .await
        .unwrap();
    names.sort();
    names
}

/// Training rows: `attempt`, `step`, a value and a name per row.
pub fn part_batch(attempt: i64, steps: &[i64], values: &[f64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("loss", DataType::Float64, true),
        Field::new("note", DataType::Utf8, true),
    ]));
    let notes: Vec<String> = steps.iter().map(|step| format!("row {step}")).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![attempt; steps.len()])),
            Arc::new(Int64Array::from(steps.to_vec())),
            Arc::new(Float64Array::from(values.to_vec())),
            Arc::new(StringArray::from(notes)),
        ],
    )
    .unwrap()
}

/// Scalar-only rows: `attempt`, `step`, `seq` and a value.
pub fn scalars_batch(attempt: i64, seqs: &[i64], values: &[f64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("seq", DataType::Int64, true),
        Field::new("value", DataType::Float64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![attempt; seqs.len()])),
            Arc::new(Int64Array::from(vec![1000; seqs.len()])),
            Arc::new(Int64Array::from(seqs.to_vec())),
            Arc::new(Float64Array::from(values.to_vec())),
        ],
    )
    .unwrap()
}

/// The SHA-256 a test gives row `i`: not a real hash of anything, only 32 bytes that differ by row.
pub fn fake_sha(i: i64) -> [u8; 32] {
    let mut sha = [0u8; 32];
    sha[..8].copy_from_slice(&i.to_be_bytes());
    sha[31] = 0xab;
    sha
}

/// Training rows with the proof's columns (contract points 1 and 2): `record_sha256` and the four place columns,
/// with row `at_null` (if any) holding a null hash and a null place, beside a wide payload column.
pub fn proof_batch(attempt: i64, steps: &[i64], at_null: Option<usize>, payload_bytes: usize) -> RecordBatch {
    let n = steps.len();
    let keep = |i: usize| Some(i) != at_null;
    let shas: Vec<Option<[u8; 32]>> = (0..n).map(|i| keep(i).then(|| fake_sha(steps[i]))).collect();
    let sha_array =
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(shas.iter().map(|sha| sha.as_ref()), 32).unwrap();
    let starts: Vec<Option<i64>> = (0..n).map(|i| keep(i).then_some(i as i64 * 100)).collect();
    let ends: Vec<Option<i64>> = (0..n).map(|i| keep(i).then_some(i as i64 * 100 + 99)).collect();
    let lines: Vec<Option<i32>> = (0..n).map(|i| keep(i).then_some(0)).collect();
    let counts: Vec<Option<i32>> = (0..n).map(|i| keep(i).then_some(1)).collect();
    let payload: Vec<String> = (0..n)
        .map(|i| {
            let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (i as u64);
            (0..payload_bytes)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    char::from(b'a' + (state % 26) as u8)
                })
                .collect()
        })
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("record_sha256", DataType::FixedSizeBinary(32), true),
        Field::new("source_start", DataType::Int64, true),
        Field::new("source_end", DataType::Int64, true),
        Field::new("source_line", DataType::Int32, true),
        Field::new("source_lines", DataType::Int32, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![attempt; n])),
        Arc::new(Int64Array::from(steps.to_vec())),
        Arc::new(StringArray::from(payload)),
        Arc::new(sha_array),
        Arc::new(Int64Array::from(starts)),
        Arc::new(Int64Array::from(ends)),
        Arc::new(Int32Array::from(lines)),
        Arc::new(Int32Array::from(counts)),
    ];
    RecordBatch::try_new(schema, columns).unwrap()
}
