use std::fmt;
use std::sync::Mutex;

use arrow::array::{Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::{
    CopyOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOptions, PutOptions, PutResult,
};

use super::*;

#[derive(Debug)]
struct SpyStore {
    inner: Arc<dyn ObjectStore>,
    gets: Mutex<Vec<Option<GetRange>>>,
    reject_suffix: bool,
    /// A create that fails if the object exists (`PutMode::Create`) is `NotImplemented`, as on S3
    /// with conditional puts turned off.
    no_conditional_create: bool,
}

impl SpyStore {
    fn new(inner: Arc<dyn ObjectStore>, reject_suffix: bool) -> Self {
        Self {
            inner,
            gets: Mutex::new(Vec::new()),
            reject_suffix,
            no_conditional_create: false,
        }
    }

    fn without_conditional_create(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            no_conditional_create: true,
            ..Self::new(inner, false)
        }
    }

    fn clear_gets(&self) {
        self.gets.lock().unwrap().clear();
    }

    fn recorded_gets(&self) -> Vec<Option<GetRange>> {
        self.gets.lock().unwrap().clone()
    }
}

impl fmt::Display for SpyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpyStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for SpyStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if self.no_conditional_create && matches!(opts.mode, PutMode::Create) {
            return Err(object_store::Error::NotImplemented {
                operation: "`put_opts` with mode `PutMode::Create` when conditional put is disabled".into(),
                implementer: self.to_string(),
            });
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        self.gets.lock().unwrap().push(options.range.clone());
        if self.reject_suffix && matches!(options.range, Some(GetRange::Suffix(_))) {
            return Err(object_store::Error::NotSupported {
                source: "suffix range unsupported".into(),
            });
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn make_batch(steps: Range<i64>, payload_bytes: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let step_values: Vec<i64> = steps.collect();
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let payloads: Vec<String> = step_values
        .iter()
        .map(|_| {
            let mut s = String::with_capacity(payload_bytes);
            for _ in 0..payload_bytes {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let ch = (b'A' + ((state >> 32) % 26) as u8) as char;
                s.push(ch);
            }
            s
        })
        .collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(step_values)),
            Arc::new(StringArray::from(payloads)),
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn max_step_uses_single_suffix_range_on_local_filesystem() {
    let tmp = tempfile::tempdir().unwrap();
    let local = Arc::new(LocalFileSystem::new_with_prefix(tmp.path()).unwrap());
    let spy = Arc::new(SpyStore::new(local, false));
    let storage = Storage::new(spy.clone(), Path::from("prefix"));

    let batch = make_batch(0..300, 512);
    let path = storage.write_part("run-1", 0, 1, &[batch], 0, 299).await.unwrap();
    let meta = spy.head(&path).await.unwrap();
    assert!(
        meta.size > FOOTER_PREFETCH_BYTES as u64,
        "expected part > {} bytes, got {}",
        FOOTER_PREFETCH_BYTES,
        meta.size
    );
    spy.clear_gets();

    let max = storage.max_step("run-1", 0, 1).await.unwrap();
    assert_eq!(max, Some(299));
    assert_eq!(
        spy.recorded_gets(),
        vec![Some(GetRange::Suffix(FOOTER_PREFETCH_BYTES as u64))]
    );
}

#[tokio::test]
async fn max_step_reads_tiny_and_unnamed_parts_via_suffix_only() {
    let spy = Arc::new(SpyStore::new(Arc::new(InMemory::new()), false));
    let storage = Storage::new(spy.clone(), Path::from("root"));

    storage
        .write_part("run-1", 0, 1, &[make_batch(0..10, 8)], 0, 9)
        .await
        .unwrap();
    storage
        .write_part("run-1", 0, 1, &[make_batch(10..20, 8)], 10, 19)
        .await
        .unwrap();

    // Also place a part whose name gives no step range. (Until lane V7, Nov 19, 2026, this
    // was `legacy.parquet`, which `rank_parts` never lists: RS09.)
    let custom_path = storage.attempt_dir("run-1", 0, 1).join("part-legacy.parquet");
    let custom_batch = make_batch(20..30, 8);
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, custom_batch.schema(), None).unwrap();
    writer.write(&custom_batch).unwrap();
    writer.close().unwrap();
    spy.put(&custom_path, PutPayload::from(Bytes::from(buf))).await.unwrap();

    let max = storage.max_step("run-1", 0, 1).await.unwrap();
    assert_eq!(max, Some(29));
    // Only the newest named part and the unnamed part should be opened, both via suffix.
    assert_eq!(
        spy.recorded_gets(),
        vec![
            Some(GetRange::Suffix(FOOTER_PREFETCH_BYTES as u64)),
            Some(GetRange::Suffix(FOOTER_PREFETCH_BYTES as u64)),
        ]
    );
}

#[tokio::test]
async fn max_step_falls_back_to_bounded_range_when_suffix_unsupported() {
    let spy = Arc::new(SpyStore::new(Arc::new(InMemory::new()), true));
    let storage = Storage::new(spy.clone(), Path::from("root"));

    let batch = make_batch(0..300, 512);
    let path = storage.write_part("run-1", 0, 1, &[batch], 0, 299).await.unwrap();
    let meta = spy.head(&path).await.unwrap();
    assert!(meta.size > FOOTER_PREFETCH_BYTES as u64);
    spy.clear_gets();

    let max = storage.max_step("run-1", 0, 1).await.unwrap();
    assert_eq!(max, Some(299));
    assert_eq!(
        spy.recorded_gets(),
        vec![
            Some(GetRange::Suffix(FOOTER_PREFETCH_BYTES as u64)),
            Some(GetRange::Bounded((meta.size - FOOTER_PREFETCH_BYTES as u64)..meta.size)),
        ]
    );
}

#[tokio::test]
async fn max_step_handles_footer_larger_than_prefetch_hint() {
    let spy = Arc::new(SpyStore::new(Arc::new(InMemory::new()), false));
    let storage = Storage::new(spy.clone(), Path::from("root"));

    // Many small batches written as separate row groups produce a Thrift footer larger than the first read.
    let batches: Vec<RecordBatch> = (0..1200).map(|step| make_batch(step..step + 1, 8)).collect();
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(1)).build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batches[0].schema(), Some(properties)).unwrap();
    for batch in &batches {
        writer.write(batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let path = storage
        .attempt_dir("run-1", 0, 1)
        .join("part-00000000-00001199.parquet");
    spy.put(&path, PutPayload::from(Bytes::from(buf))).await.unwrap();

    let max = storage.max_step("run-1", 0, 1).await.unwrap();
    assert_eq!(max, Some(1199));
    let gets = spy.recorded_gets();
    assert_eq!(
        gets.len(),
        2,
        "expected initial prefetch + exact footer suffix: {gets:?}"
    );
    assert_eq!(gets[0], Some(GetRange::Suffix(FOOTER_PREFETCH_BYTES as u64)));
    assert!(matches!(
        gets[1],
        Some(GetRange::Suffix(n)) if n > FOOTER_PREFETCH_BYTES as u64
    ));
}

#[cfg(all(feature = "s3", feature = "gcs"))]
fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

#[cfg(all(feature = "s3", feature = "gcs"))]
#[test]
fn only_the_providers_own_variables_reach_the_builder() {
    let kept = provider_env(
        env(&[
            ("AWS_REGION", "eu-west-1"),
            ("AWS_ENDPOINT_URL", "http://127.0.0.1:9"),
            // The builders accept these bare names; a stray variable must not set them.
            ("TOKEN", "x"),
            ("REGION", "x"),
            ("ENDPOINT", "x"),
            ("BUCKET", "x"),
            ("PATH", "/bin"),
            ("TENSORQUILL_TOKEN", "x"),
            ("GOOGLE_APPLICATION_CREDENTIALS", "/k.json"),
        ]),
        "AWS_",
    );
    assert_eq!(
        kept,
        env(&[("aws_region", "eu-west-1"), ("aws_endpoint_url", "http://127.0.0.1:9")])
    );
    let google = provider_env(
        env(&[("GOOGLE_BASE_URL", "http://127.0.0.1:9"), ("AWS_REGION", "x")]),
        "GOOGLE_",
    );
    assert_eq!(google, env(&[("google_base_url", "http://127.0.0.1:9")]));
}

#[cfg(all(feature = "s3", feature = "gcs"))]
#[test]
fn cloud_locations_build_without_touching_the_network_and_say_what_is_wrong() {
    let options = StoreOptions::default();
    // Building a store reads no credentials and sends nothing: the first request does.
    let s3 = Storage::open("s3://bucket/some/prefix", env(&[("AWS_REGION", "eu-west-1")]), &options).unwrap();
    assert_eq!(s3.root.as_ref(), "some/prefix");
    assert!(s3.store.to_string().contains("bucket"), "{}", s3.store);
    let gcs = Storage::open(
        "gs://bucket/some/prefix",
        env(&[("GOOGLE_SKIP_SIGNATURE", "true")]),
        &options,
    )
    .unwrap();
    assert_eq!(gcs.root.as_ref(), "some/prefix");
    assert!(gcs.store.to_string().contains("bucket"), "{}", gcs.store);
    // An emulator on plain HTTP needs the flag; the error names the variables, not their values.
    let plain = env(&[
        ("AWS_ENDPOINT_URL", "http://127.0.0.1:9"),
        ("AWS_ACCESS_KEY_ID", "key-id"),
        ("AWS_SECRET_ACCESS_KEY", "SECRET-VALUE"),
    ]);
    let error = Storage::open("s3://bucket", plain.clone(), &options)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("AWS_ALLOW_HTTP") && !error.contains("SECRET-VALUE"),
        "{error}"
    );
    // Any value `object_store` reads as true allows it; the others do not.
    for yes in ["true", "TRUE", "1", "yes", "on", "y"] {
        let mut allowed = plain.clone();
        allowed.push(("AWS_ALLOW_HTTP".into(), yes.into()));
        let built = Storage::open("s3://bucket", allowed, &options);
        assert!(built.is_ok(), "{yes}: {:?}", built.err());
    }
    for no in ["false", "0", ""] {
        let mut refused = plain.clone();
        refused.push(("AWS_ALLOW_HTTP".into(), no.into()));
        assert!(Storage::open("s3://bucket", refused, &options).is_err(), "{no:?}");
    }
    // Other schemes are not stores this server writes.
    for location in ["az://container/p", "memory:///", "https://example.com/p"] {
        assert!(Storage::open(location, env(&[]), &options).is_err(), "{location}");
    }
}

/// A store on local disk syncs what it writes unless told not to (`--no-fsync`). Read from `object_store`'s own
/// `LocalFileSystem`, whose debug form names its setting.
#[test]
fn a_local_store_syncs_what_it_writes_unless_told_not_to() {
    let dir = tempfile::tempdir().unwrap();
    let opened = |options: &StoreOptions| {
        let storage = Storage::open(dir.path().to_str().unwrap(), Vec::new(), options).unwrap();
        format!("{:?}", storage.object_store())
    };
    let default = opened(&StoreOptions::default());
    assert!(default.contains("fsync: true"), "{default}");
    let off = opened(&StoreOptions {
        fsync: false,
        ..StoreOptions::default()
    });
    assert!(off.contains("fsync: false"), "{off}");
}

#[cfg(not(any(feature = "s3", feature = "gcs")))]
#[test]
fn a_build_without_cloud_stores_says_so() {
    for location in ["s3://bucket/p", "gs://bucket/p"] {
        let error = Storage::open(location, Vec::new(), &StoreOptions::default())
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("no S3 support") || error.contains("no GCS support"),
            "{error}"
        );
    }
}

/// L3 (lane AA3, Nov 20, 2026): servers that start on an empty store at once end with one ID,
/// the one written first, and a store's ID is read back as written.
#[tokio::test]
async fn servers_starting_at_once_on_an_empty_store_end_with_one_store_id() {
    let store = Arc::new(InMemory::new());
    let servers: Vec<Storage> = (0..8)
        .map(|_| Storage::new(store.clone(), Path::from("prefix")))
        .collect();
    let ids = futures::future::try_join_all(servers.iter().map(Storage::store_id))
        .await
        .unwrap();
    assert!(ids.iter().all(|id| id == &ids[0]), "{ids:?}");
    assert_eq!(ids[0].len(), 32);
    let written: serde_json::Value = serde_json::from_slice(
        &store
            .get(&Path::from("prefix/store.json"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(written["store_id"], ids[0]);
    assert_eq!(servers[0].store_id().await.unwrap(), ids[0]);
    // Another root in the same bucket is another store.
    let beside = Storage::new(store.clone(), Path::from("other"))
        .store_id()
        .await
        .unwrap();
    assert_ne!(beside, ids[0]);
}

/// L3 follow-up (author's review of the trial merge, Nov 20, 2026): a backend that cannot create
/// `store.json` atomically writes none. Until then it wrote one plainly and read it back, so two
/// servers starting at once could each write, each read back its own, and acknowledge two IDs for
/// one store.
#[tokio::test]
async fn without_a_conditional_create_an_empty_store_gets_no_id_and_nothing_is_written() {
    let inner = Arc::new(InMemory::new());
    let spy = Arc::new(SpyStore::without_conditional_create(inner.clone()));
    let error = Storage::new(spy, Path::from("prefix"))
        .store_id()
        .await
        .unwrap_err()
        .to_string();
    for said in [
        "store.json",
        "two servers",
        r#"{"store_id": "#,
        "AWS_CONDITIONAL_PUT=etag",
    ] {
        assert!(error.contains(said), "{said:?} not in {error}");
    }
    let written: Vec<_> = inner.list(None).try_collect().await.unwrap();
    assert!(written.is_empty(), "{written:?}");
}

/// The same backend holding a valid `store.json` (one an operator put there): its ID is returned.
#[tokio::test]
async fn without_a_conditional_create_a_provisioned_store_id_is_used() {
    let inner = Arc::new(InMemory::new());
    let id = "0123456789abcdef0123456789abcdef";
    inner
        .put(
            &Path::from("prefix/store.json"),
            PutPayload::from(format!(r#"{{"store_id": "{id}"}}"#).into_bytes()),
        )
        .await
        .unwrap();
    let spy = Arc::new(SpyStore::without_conditional_create(inner.clone()));
    assert_eq!(Storage::new(spy, Path::from("prefix")).store_id().await.unwrap(), id);
}

/// Two servers that start at once on the empty store: neither gets an ID, and the store stays
/// empty, so no sender is ever told two IDs for it.
#[tokio::test]
async fn without_a_conditional_create_two_servers_on_an_empty_store_get_no_id() {
    let inner = Arc::new(InMemory::new());
    let servers: Vec<Storage> = (0..2)
        .map(|_| {
            Storage::new(
                Arc::new(SpyStore::without_conditional_create(inner.clone())),
                Path::from("prefix"),
            )
        })
        .collect();
    let (a, b) = futures::join!(servers[0].store_id(), servers[1].store_id());
    assert!(a.is_err() && b.is_err(), "{a:?} {b:?}");
    let written: Vec<_> = inner.list(None).try_collect().await.unwrap();
    assert!(written.is_empty(), "{written:?}");
}

/// A `store.json` that names no ID is an error, and is left as it is: replacing it would give
/// the store a new ID and make every sender start its file again.
#[tokio::test]
async fn a_store_file_that_names_no_id_is_an_error_and_is_not_replaced() {
    let store = Arc::new(InMemory::new());
    let path = Path::from("store.json");
    for bad in [&b"not json"[..], br#"{"store_id": 7}"#, br#"{"store_id": "a/b"}"#] {
        store.put(&path, PutPayload::from(bad.to_vec())).await.unwrap();
        let error = Storage::new(store.clone(), Path::from(""))
            .store_id()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("store.json"), "{error}");
        assert_eq!(store.get(&path).await.unwrap().bytes().await.unwrap().as_ref(), bad);
    }
}

#[tokio::test]
async fn runs_are_listed_by_prefix_and_a_missing_status_is_none() {
    let storage = Storage::new(Arc::new(InMemory::new()), Path::from("prefix"));
    assert!(storage.list_runs().await.unwrap().is_empty());
    for run in ["run-1", "run-10"] {
        storage
            .write_status(run, &serde_json::json!({"run_id": run}))
            .await
            .unwrap();
    }
    storage
        .write_part("run-2", 0, 1, &[make_batch(0..3, 4)], 0, 2)
        .await
        .unwrap();
    let mut runs = storage.list_runs().await.unwrap();
    runs.sort();
    assert_eq!(runs, ["run-1", "run-10", "run-2"]);
    assert_eq!(
        storage.read_status("run-10").await.unwrap().unwrap()["run_id"],
        "run-10"
    );
    assert!(storage.read_status("run-2").await.unwrap().is_none()); // parts, no status
    assert!(storage.read_status("nope").await.unwrap().is_none());
}

#[tokio::test]
async fn rank_parts_of_rank_1_do_not_include_rank_10() {
    let storage = Storage::new(Arc::new(InMemory::new()), Path::from("prefix"));
    for rank in [1, 10, 11] {
        storage
            .write_part("run-1", rank, 7, &[make_batch(0..3, 4)], 0, 2)
            .await
            .unwrap();
    }
    let parts = storage.rank_parts("run-1", 1).await.unwrap();
    assert_eq!(parts.len(), 1);
    assert!(
        parts[0].location.as_ref().contains("rank=1/attempt=7/"),
        "{:?}",
        parts[0]
    );
    assert_eq!(storage.max_step("run-1", 10, 7).await.unwrap(), Some(2));
    assert_eq!(storage.max_step("run-1", 2, 7).await.unwrap(), None);
}

#[tokio::test]
async fn a_local_store_lists_no_runs_before_the_first_one() {
    let tmp = tempfile::tempdir().unwrap();
    let storage = Storage::from_url(tmp.path().to_str().unwrap()).unwrap();
    assert!(storage.list_runs().await.unwrap().is_empty());
    storage
        .write_status("run-1", &serde_json::json!({"run_id": "run-1"}))
        .await
        .unwrap();
    assert_eq!(storage.list_runs().await.unwrap(), ["run-1"]);
    assert_eq!(storage.read_status("run-1").await.unwrap().unwrap()["run_id"], "run-1");
}

/// Writes `batch` at `path` as a Parquet file, with or without the footer's statistics.
async fn put_parquet(store: &dyn ObjectStore, path: &Path, batch: &RecordBatch, statistics: bool) {
    use parquet::file::properties::EnabledStatistics;
    let properties = WriterProperties::builder()
        .set_statistics_enabled(if statistics {
            EnabledStatistics::Chunk
        } else {
            EnabledStatistics::None
        })
        .build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(properties)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    store.put(path, PutPayload::from(Bytes::from(buf))).await.unwrap();
}

#[tokio::test]
async fn rs09_the_watermark_counts_the_parts_rank_parts_lists_and_no_other_file() {
    // Lane V7, Nov 19, 2026. A named part holds steps 0-1 and a file this server never
    // names holds 2-3. `rank_parts` lists only the part (a reader of the rank reads what it
    // lists), so the watermark is 1: with 3, ingest would drop the rows of steps 2 and 3 that
    // no reader sees.
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let storage = Storage::new(store.clone(), Path::from("root"));
    storage
        .write_part("run-1", 0, 1, &[make_batch(0..2, 4)], 0, 1)
        .await
        .unwrap();
    let foreign = storage.attempt_dir("run-1", 0, 1).join("legacy.parquet");
    put_parquet(store.as_ref(), &foreign, &make_batch(2..4, 4), true).await;
    let parts = storage.rank_parts("run-1", 0).await.unwrap();
    assert_eq!(parts.len(), 1, "{parts:?}");
    assert_eq!(storage.max_step("run-1", 0, 1).await.unwrap(), Some(1));
}

#[tokio::test]
async fn rs09_a_part_without_footer_statistics_is_read_by_its_step_column() {
    // Lane V7, Nov 19, 2026. A part named as this server names them, written without
    // statistics: the watermark is its highest step, not none.
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let storage = Storage::new(store.clone(), Path::from("root"));
    let path = storage
        .attempt_dir("run-1", 0, 1)
        .join("part-00000000-00000009.parquet");
    put_parquet(store.as_ref(), &path, &make_batch(0..10, 4), false).await;
    assert_eq!(storage.max_step("run-1", 0, 1).await.unwrap(), Some(9));
    // A part whose name gives no step range, also without statistics.
    let path = storage.attempt_dir("run-1", 0, 2).join("part-x.parquet");
    put_parquet(store.as_ref(), &path, &make_batch(5..8, 4), false).await;
    assert_eq!(storage.max_step("run-1", 0, 2).await.unwrap(), Some(7));
}

#[tokio::test]
async fn rust14_negative_steps_round_trip_through_a_parts_name() {
    // Lane V7, Nov 19, 2026. `part--0000010--0000001.parquet` is steps -10 to -1.
    for (name, range) in [
        ("part--0000010--0000001.parquet", (Some(-10), Some(-1))),
        ("part--0000010-00000005.parquet", (Some(-10), Some(5))),
        ("part-00000000-00000049.parquet", (Some(0), Some(49))),
        ("part-00000000.parquet", (None, None)),
        ("part-x-y.parquet", (None, None)),
    ] {
        let path = Path::from(format!("a/{name}"));
        assert_eq!((name_min_step(&path), name_max_step(&path)), range, "{name}");
    }
    let storage = Storage::new(Arc::new(InMemory::new()), Path::from("root"));
    storage
        .write_part("run-1", 0, 1, &[make_batch(-10..0, 4)], -10, -1)
        .await
        .unwrap();
    let parts = storage.rank_parts("run-1", 0).await.unwrap();
    assert_eq!(parts[0].first_step, Some(-10), "{parts:?}");
    assert_eq!(storage.max_step("run-1", 0, 1).await.unwrap(), Some(-1));
}

#[tokio::test]
async fn a_parts_attempt_is_the_partition_under_its_rank_not_one_in_the_store_root() {
    // RS03 (lane U6, Nov 19, 2026). A store whose root has partition-like folders of its own:
    // each part's attempt is the folder directly under its rank's, and nothing above it.
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let storage = Storage::new(store.clone(), Path::from("data/attempt=7/rank=3"));
    storage
        .write_part("prefix", 0, 1, &[make_batch(0..100, 4)], 0, 99)
        .await
        .unwrap();
    storage
        .write_part("prefix", 0, 2, &[make_batch(50..60, 4)], 50, 59)
        .await
        .unwrap();
    // A part straight in the rank's folder, not in an attempt's: attempt 0, as always.
    let loose = Path::from("data/attempt=7/rank=3/runs/prefix/rank=0/part-00000000-00000001.parquet");
    store.put(&loose, PutPayload::from_static(b"x")).await.unwrap();
    let parts = storage.rank_parts("prefix", 0).await.unwrap();
    let read: Vec<(i64, Option<i64>)> = parts.iter().map(|part| (part.attempt, part.first_step)).collect();
    assert_eq!(read, [(0, Some(0)), (1, Some(0)), (2, Some(50))], "{parts:?}");
}

// Contract 1 (RS05, decided Nov 19, 2026): the order of a rank's attempts.

#[test]
fn w2_a_claim_is_newest_and_rows_go_before_the_attempt_that_sent_them() {
    let mut order = AttemptOrder::default();
    assert!(order.place_claim(900, 1));
    // B claims after A, with a smaller number: it is the newest.
    assert!(order.place_claim(2, 2));
    assert!(!order.place_claim(900, 3), "an attempt is placed once and never moves");
    assert_eq!(order.attempts(), [900, 2]);
    assert_eq!(order.newest(), Some(2));
    // Rows of an attempt never seen, sent by B's process: a backlog, older than B.
    assert!(order.place_rows(500, Some(2), 4));
    assert_eq!(order.attempts(), [900, 500, 2]);
    // Rows with no sender named: only the number (the session's start time) is left. A lower
    // one than the newest's is a backlog, just before it; a higher one is the job started
    // again, whose first beat has not arrived, after it.
    assert!(order.place_rows(1, None, 5));
    assert_eq!(order.attempts(), [900, 500, 1, 2]);
    assert!(order.place_rows(700, None, 6));
    assert_eq!(order.attempts(), [900, 500, 1, 2, 700]);
    // A sender from before claims: its attempts are known from rows only, by number against the newest.
    let mut rows_only = AttemptOrder::default();
    for attempt in [5, 3, 9] {
        rows_only.place_rows(attempt, None, 0);
    }
    assert_eq!(rows_only.attempts(), [3, 5, 9]);
}

#[test]
fn w2_a_store_without_an_order_is_numeric_with_the_restored_owner_last() {
    let order = AttemptOrder::legacy(&[1000, 900, 3], Some(900));
    assert_eq!(order.attempts(), [3, 1000, 900]);
    assert_eq!(order.kind(), "numeric");
    let mut extended = order.clone();
    extended.place_claim(5, 0);
    extended.on_disk = true;
    assert_eq!(extended.attempts(), [3, 1000, 900, 5]);
    assert_eq!(extended.kind(), "numeric_then_first_seen");
    let mut fresh = AttemptOrder::default();
    fresh.place_claim(5, 0);
    fresh.on_disk = true;
    assert_eq!(fresh.kind(), "first_seen");
    // The file round-trips; a file that is not one is none.
    let back = AttemptOrder::from_json(&extended.to_json("r", 0)).unwrap();
    assert_eq!(back, extended);
    assert!(AttemptOrder::from_json(&serde_json::json!({"schema_version": 2, "attempts": []})).is_none());
    assert!(
        AttemptOrder::from_json(&serde_json::json!({"schema_version": 1, "attempts": [
        {"attempt": 1, "by": "claim"}, {"attempt": 1, "by": "rows"}]}))
        .is_none()
    );
}

#[tokio::test]
async fn w2_parts_are_listed_in_the_ranks_order_of_attempts_not_by_number() {
    let storage = Storage::new(Arc::new(InMemory::new()), Path::from("s"));
    storage
        .write_part("r", 0, 900, &[make_batch(0..101, 8)], 0, 100)
        .await
        .unwrap();
    storage
        .write_part("r", 0, 2, &[make_batch(30..31, 8)], 30, 30)
        .await
        .unwrap();
    storage
        .write_part("r", 0, 900, &[make_batch(101..102, 8)], 101, 101)
        .await
        .unwrap();
    let read = |parts: Vec<StoredPart>| {
        parts
            .iter()
            .map(|part| (part.attempt, part.first_step))
            .collect::<Vec<_>>()
    };
    // No order kept: by number, as a store written before contract 1.
    assert_eq!(storage.attempt_order("r", 0).await.unwrap().kind(), "numeric");
    assert_eq!(
        read(storage.rank_parts("r", 0).await.unwrap()),
        [(2, Some(30)), (900, Some(0)), (900, Some(101))]
    );
    let mut order = AttemptOrder::default();
    order.place_claim(900, 1);
    order.place_claim(2, 2);
    storage.write_attempts("r", 0, &order).await.unwrap();
    assert_eq!(
        storage.read_attempts("r", 0).await.unwrap().unwrap().attempts(),
        [900, 2]
    );
    assert_eq!(
        read(storage.rank_parts("r", 0).await.unwrap()),
        [(900, Some(0)), (900, Some(101)), (2, Some(30))]
    );
    assert_eq!(storage.attempt_order("r", 0).await.unwrap().kind(), "first_seen");
    // An attempt stored but missing from the file is placed as rows with no sender are.
    storage
        .write_part("r", 0, 1, &[make_batch(0..5, 8)], 0, 4)
        .await
        .unwrap();
    assert_eq!(storage.attempt_order("r", 0).await.unwrap().attempts(), [900, 1, 2]);
}

// Wave AL, section 4.5 (lane AL-2′): the scalar-only rows' objects.

/// Rows with a `seq` column, as scalar-only rows have one.
fn seq_batch(seqs: Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, true),
        Field::new("seq", DataType::Int64, true),
    ]));
    let seqs: Vec<i64> = seqs.collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1000; seqs.len()])),
            Arc::new(Int64Array::from(seqs)),
        ],
    )
    .unwrap()
}

#[test]
fn a_scalars_objects_name_gives_its_seq_range_and_is_never_a_part() {
    let cases = [
        ("scalars-00000000-00000004.parquet", Some((0, 4))),
        ("scalars-00000012-123456789.parquet", Some((12, 123456789))),
        ("scalars-legacy.parquet", None),
        ("scalars--0000001-00000004.parquet", None),
        ("scalars-00000000.parquet", None),
        ("scalars-00000000-00000004.json", None),
    ];
    for (name, range) in cases {
        let path = Path::from(format!("runs/r/rank=0/attempt=1/{name}"));
        assert_eq!(name_seqs(&path), range, "{name}");
        assert!(!is_part(&path), "{name}");
        assert_eq!(is_scalars(&path), name.ends_with(".parquet"), "{name}");
    }
    let part = Path::from("runs/r/rank=0/attempt=1/part-00000000-00000004.parquet");
    assert!(is_part(&part) && !is_scalars(&part));
}

#[tokio::test]
async fn the_seq_watermark_is_read_from_the_names_and_a_footer_only_for_a_name_that_does_not_parse() {
    let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let spy = Arc::new(SpyStore::new(inner, false));
    let storage = Storage::new(spy.clone(), Path::from("root"));
    assert_eq!(storage.max_seq("r", 0, 1).await.unwrap(), None);
    storage
        .write_scalars("r", 0, 1, &[seq_batch(0..3)], 0, 2)
        .await
        .unwrap();
    storage
        .write_scalars("r", 0, 1, &[seq_batch(3..5)], 3, 4)
        .await
        .unwrap();
    storage
        .write_part("r", 0, 1, &[make_batch(0..9, 4)], 0, 8)
        .await
        .unwrap();
    spy.clear_gets();
    assert_eq!(storage.max_seq("r", 0, 1).await.unwrap(), Some(4));
    assert!(spy.recorded_gets().is_empty(), "named objects are not opened");
    // Another attempt's objects are its own.
    assert_eq!(storage.max_seq("r", 0, 2).await.unwrap(), None);
    // A name that does not parse is read by its footer, with or without statistics.
    let unnamed = storage.attempt_dir("r", 0, 1).join("scalars-legacy.parquet");
    put_parquet(spy.as_ref(), &unnamed, &seq_batch(5..9), true).await;
    spy.clear_gets();
    assert_eq!(storage.max_seq("r", 0, 1).await.unwrap(), Some(8));
    assert!(!spy.recorded_gets().is_empty());
    let bare = storage.attempt_dir("r", 0, 3).join("scalars-x.parquet");
    put_parquet(spy.as_ref(), &bare, &seq_batch(2..6), false).await;
    assert_eq!(storage.max_seq("r", 0, 3).await.unwrap(), Some(5));
    // D8: none of them is a part, so the step watermark and `rank_parts`' list are the parts'.
    assert_eq!(storage.max_step("r", 0, 1).await.unwrap(), Some(8));
    let parts = storage.rank_parts("r", 0).await.unwrap();
    let names: Vec<&str> = parts.iter().map(|part| part.location.filename().unwrap()).collect();
    assert_eq!(names, ["part-00000000-00000008.parquet"]);
    assert_eq!(storage.stored_attempts("r", 0).await.unwrap(), [1]);
}

/// Lane S1 (Dec 4, 2026): a create that meets an object compares its rows, not only its `seq` range (until then
/// `a_scalars_object_is_created_once_and_a_create_that_meets_one_reads_its_seq_range`, which held the range).
#[tokio::test]
async fn a_scalars_object_is_created_once_and_a_create_that_meets_one_compares_its_rows() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let storage = Storage::new(store.clone(), Path::from("root"));
    let path = storage
        .write_scalars("r", 0, 1, &[seq_batch(0..2)], 0, 1)
        .await
        .unwrap();
    assert_eq!(path.filename(), Some("scalars-00000000-00000001.parquet"));
    let before = store.get(&path).await.unwrap().bytes().await.unwrap();
    // The same rows again: stored, and the object is never replaced.
    for _ in 0..2 {
        let created = storage
            .create_scalars("r", 0, 1, &[seq_batch(0..2)], 0, 1)
            .await
            .unwrap();
        assert_eq!(created.outcome, Outcome::Same);
    }
    assert_eq!(store.get(&path).await.unwrap().bytes().await.unwrap(), before);
    // An object under the rows' name that holds another range: refused, and left as it was.
    let mismatched = Path::from("root/runs/r/rank=0/attempt=1/scalars-00000005-00000006.parquet");
    put_parquet(store.as_ref(), &mismatched, &seq_batch(7..9), true).await;
    let refused = storage
        .write_scalars("r", 0, 1, &[seq_batch(5..7)], 5, 6)
        .await
        .unwrap_err();
    assert!(refused.to_string().contains("holds seq 7 to 8"), "{refused}");
    assert!(refused.downcast_ref::<CreateRefused>().is_some());
    assert_eq!(store.get(&path).await.unwrap().bytes().await.unwrap(), before);
    // An object with no `seq` column under such a name is not these rows either.
    let foreign = Path::from("root/runs/r/rank=0/attempt=1/scalars-00000010-00000011.parquet");
    put_parquet(store.as_ref(), &foreign, &make_batch(0..2, 4), true).await;
    let refused = storage
        .write_scalars("r", 0, 1, &[seq_batch(10..12)], 10, 11)
        .await
        .unwrap_err();
    assert!(refused.to_string().contains("holds no seq"), "{refused}");
}

/// Lane S1 (Dec 4, 2026): a backend that cannot create conditionally gets no scalars object and no part, with an
/// error that says so. Until then (`without_a_conditional_create_a_scalars_object_is_written_once_and_never_replaced`)
/// the object was looked for with `head` and then written plainly, so two writers could both write.
#[tokio::test]
async fn without_a_conditional_create_a_scalars_object_or_a_part_is_refused_and_nothing_is_written() {
    let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let store = Arc::new(SpyStore::without_conditional_create(inner.clone()));
    let storage = Storage::new(store, Path::from("root"));
    let refused = storage
        .write_scalars("r", 0, 1, &[seq_batch(0..2)], 0, 1)
        .await
        .unwrap_err();
    assert!(
        matches!(
            refused.downcast_ref::<CreateRefused>(),
            Some(CreateRefused::NotSupported { .. })
        ),
        "{refused}"
    );
    assert!(refused.to_string().contains("conditional create"), "{refused}");
    let refused = storage
        .write_part("r", 0, 1, &[make_batch(0..2, 4)], 0, 1)
        .await
        .unwrap_err();
    assert!(matches!(
        refused.downcast_ref::<CreateRefused>(),
        Some(CreateRefused::NotSupported { .. })
    ));
    let written: Vec<_> = inner.list(None).try_collect().await.unwrap();
    assert!(written.is_empty(), "{written:?}");
}
