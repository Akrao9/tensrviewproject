//! The ingest server over a real socket, with a local directory as the object store.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use crate::lane_aa3_support::{proved, v3_metadata};
use arrow::array::{Array, Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{Action, FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::local::LocalFileSystem;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use store::TestStore;
use tensorquill_server::ingest::{Ingest, IngestConfig, DEFAULT_FLUSH_STEPS, DEFAULT_QUOTA_BYTES};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;
use tonic::Code;

const RUN: &str = "run-a";

struct TestServer {
    address: String,
    ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
}

/// A server in this process, storing under `root`.
async fn start(root: &Path, config: IngestConfig, token: Option<&str>) -> TestServer {
    let store = LocalFileSystem::new_with_prefix(root).unwrap();
    start_on(Arc::new(store), config, token).await
}

/// A server in this process, storing in `store`.
async fn start_on(store: Arc<dyn ObjectStore>, config: IngestConfig, token: Option<&str>) -> TestServer {
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    ingest.spawn_flusher();
    serve_ingest(ingest, token).await
}

async fn serve_ingest(ingest: Arc<Ingest>, token: Option<&str>) -> TestServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let token = token.map(String::from);
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, token, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    TestServer {
        address,
        ingest,
        _stop: stop,
    }
}

/// Never flushes on its own: only the end of a stream or shutdown writes a part.
fn manual() -> IngestConfig {
    IngestConfig {
        flush_steps: usize::MAX,
        flush_interval: Duration::from_secs(3600),
        ..Default::default()
    }
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("step", DataType::Int64, false),
        Field::new("ts", DataType::Float64, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]))
}

/// Rows of `rank` at `steps`, each with `extra_json` as given: a test that needs wide rows gives a long text.
fn batch_with(rank: i32, steps: impl IntoIterator<Item = i64>, extra_json: &str) -> RecordBatch {
    let steps: Vec<i64> = steps.into_iter().collect();
    let n = steps.len();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![rank; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(Float64Array::from(
                steps.iter().map(|step| *step as f64 + 0.5).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec![extra_json; n])),
        ],
    )
    .unwrap()
}

fn batch(rank: i32, steps: impl IntoIterator<Item = i64>) -> RecordBatch {
    batch_with(rank, steps, "{}")
}

/// One open `DoPut` stream, as the Python sender holds it.
struct Put {
    run_id: String,
    rank: i32,
    /// Where the next batch starts in the source: the end of the one before it (0 first). A test that sends bytes
    /// again sets it.
    at: i64,
    messages: mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
}

async fn open_as(server: &TestServer, run_id: &str, rank: i32, token: Option<&str>) -> Put {
    open_at(&server.address, run_id, rank, token).await
}

async fn open_at(address: &str, run_id: &str, rank: i32, token: Option<&str>) -> Put {
    open_with(address, run_id, rank, token, schema()).await
}

/// Opens a stream whose batches have `schema` and the five proof columns of batch metadata version 3 after it
/// (`lane_aa3_support::proved`), which `Put::send_with_metadata` gives each batch.
async fn open_with(address: &str, run_id: &str, rank: i32, token: Option<&str>, schema: Arc<Schema>) -> Put {
    let schema = proved(&RecordBatch::new_empty(schema), 0, 0).schema();
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    if let Some(token) = token {
        client.add_header("authorization", &format!("Bearer {token}")).unwrap();
    }
    let (messages, outgoing) = mpsc::unbounded_channel();
    // The schema message opens the stream, as pyarrow's `do_put` sends it before any batch.
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run_id.into(), format!("rank={rank}")]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(schema)
        .build(futures::stream::empty())
        .try_collect()
        .await
        .unwrap();
    for message in opening {
        messages.send(Ok(message)).unwrap();
    }
    let acks = match client.do_put(UnboundedReceiverStream::new(outgoing)).await {
        Ok(acks) => acks,
        Err(error) => futures::stream::once(async move { Err(error) }).boxed(),
    };
    Put {
        run_id: run_id.to_string(),
        rank,
        at: 0,
        messages,
        acks,
    }
}

async fn open(server: &TestServer, rank: i32) -> Put {
    open_as(server, RUN, rank, None).await
}

impl Put {
    /// Sends one batch with the `app_metadata` the contract names.
    async fn send(&mut self, batch: RecordBatch, end_byte_offset: i64) {
        let metadata = format!(
            "{{\"run_id\":\"{RUN}\",\"rank\":{},\"min_step\":null,\"max_step\":null,\"end_byte_offset\":{end_byte_offset}}}",
            self.rank
        );
        self.send_with_metadata(batch, metadata).await;
    }

    /// Sends `batch` with `metadata` as a sender of batch metadata version 3 sends it: metadata that names an end and
    /// no version of its own is given version 3's keys (`lane_aa3_support::v3_metadata`: the batch is the bytes `[at,
    /// end)` of the run and rank's source) and the batch its rows' places and hashes (`lane_aa3_support::proved`),
    /// and `at` moves to the end; other metadata (a test of what the server refuses) is sent as written, beside the
    /// batch with its proof columns.
    async fn send_with_metadata(&mut self, batch: RecordBatch, metadata: String) {
        let parsed: Option<serde_json::Map<String, serde_json::Value>> = serde_json::from_str(&metadata).ok();
        let end = parsed
            .as_ref()
            .filter(|keys| !keys.contains_key("schema_version"))
            .and_then(|keys| keys.get("end_byte_offset")?.as_i64());
        let (batch, metadata) = match (end, parsed) {
            (Some(end), Some(mut keys)) => {
                let run_id = keys
                    .get("run_id")
                    .and_then(|run| run.as_str())
                    .unwrap_or(&self.run_id)
                    .to_string();
                let start = keys
                    .get("start_byte_offset")
                    .and_then(|start| start.as_i64())
                    .unwrap_or(self.at);
                let v3 = v3_metadata(&run_id, self.rank, start, end, batch.num_rows());
                for key in ["schema_version", "start_byte_offset", "source_id", "skipped"] {
                    keys.entry(key).or_insert_with(|| v3[key].clone());
                }
                let batch = proved(&batch, start, end);
                self.at = end;
                (batch, serde_json::Value::Object(keys).to_string())
            }
            _ => (proved(&batch, self.at, self.at), metadata),
        };
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter([Ok(batch)]))
            .try_collect()
            .await
            .unwrap();
        // Each encoder starts with a schema message; the stream already has one.
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = metadata.clone().into();
            let _ = self.messages.send(Ok(message));
        }
    }

    /// The next acknowledged `end_byte_offset`, or the status that ended the stream.
    async fn ack(&mut self) -> Result<i64, Code> {
        match tokio::time::timeout(Duration::from_secs(20), self.acks.next())
            .await
            .expect("no reply")
        {
            Some(Ok(result)) => {
                let value: serde_json::Value = serde_json::from_slice(&result.app_metadata).unwrap();
                Ok(value["end_byte_offset"].as_i64().unwrap())
            }
            Some(Err(FlightError::Tonic(status))) => Err(status.code()),
            Some(Err(other)) => panic!("{other}"),
            None => panic!("the stream ended without a reply"),
        }
    }

    async fn no_ack_within(&mut self, wait: Duration) -> bool {
        tokio::time::timeout(wait, self.acks.next()).await.is_err()
    }

    /// Ends the stream and returns every remaining acknowledgement.
    async fn finish(mut self) -> Vec<i64> {
        drop(self.messages);
        let mut offsets = Vec::new();
        while let Some(result) = self.acks.next().await {
            let value: serde_json::Value = serde_json::from_slice(&result.unwrap().app_metadata).unwrap();
            offsets.push(value["end_byte_offset"].as_i64().unwrap());
        }
        offsets
    }
}

fn part_files(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "parquet") {
                found.push(path);
            }
        }
    }
    let mut found = Vec::new();
    walk(root, &mut found);
    found.sort();
    found
}

/// Part paths relative to the store root, with `/` separators.
fn part_names(root: &Path) -> Vec<String> {
    part_files(root)
        .iter()
        .map(|path| path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/"))
        .collect()
}

/// Every stored step per rank, in file order.
fn stored_steps(root: &Path) -> BTreeMap<i32, Vec<i64>> {
    let mut steps: BTreeMap<i32, Vec<i64>> = BTreeMap::new();
    for path in part_files(root) {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&path).unwrap()).unwrap();
        for batch in reader.build().unwrap() {
            let batch = batch.unwrap();
            let rank = batch
                .column_by_name("rank")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let step = batch
                .column_by_name("step")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                steps.entry(rank.value(row)).or_default().push(step.value(row));
            }
        }
    }
    steps
}

fn attempt_schema() -> Arc<Schema> {
    let mut fields: Vec<Field> = schema().fields().iter().map(|field| field.as_ref().clone()).collect();
    fields.insert(3, Field::new("attempt", DataType::Int64, false));
    Arc::new(Schema::new(fields))
}

async fn open_attempts(server: &TestServer) -> Put {
    open_with(&server.address, RUN, 0, None, attempt_schema()).await
}

/// Rows as a sender with attempts writes them: `rows` is `(attempt, step)` in file order.
fn attempt_batch(rows: &[(i64, i64)]) -> RecordBatch {
    let n = rows.len();
    RecordBatch::try_new(
        attempt_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(rows.iter().map(|row| row.0).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(rows.iter().map(|row| row.1).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(vec![0.5; n])),
            Arc::new(StringArray::from(vec!["{}"; n])),
        ],
    )
    .unwrap()
}

fn rows(attempt: i64, steps: std::ops::Range<i64>) -> Vec<(i64, i64)> {
    steps.map(|step| (attempt, step)).collect()
}

/// The status that ended a refused stream as the client read it, with the errors under it.
async fn refusal(put: &mut Put) -> String {
    match tokio::time::timeout(SLOW_BOUND, put.acks.next())
        .await
        .expect("no reply")
    {
        Some(Err(FlightError::Tonic(status))) => {
            let mut text = format!("{:?}: {}", status.code(), status.message());
            let mut source = std::error::Error::source(&*status);
            while let Some(error) = source {
                text += &format!(" <- {error}");
                source = error.source();
            }
            text
        }
        other => format!("not a status: {other:?}"),
    }
}

/// A JSON file the server writes, or `Null` while there is none.
fn json_file(path: &Path) -> serde_json::Value {
    std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

/// The `code` of each reason in a status's `run_state`.
fn run_state_codes(status: &serde_json::Value) -> Vec<String> {
    status["run_state"]["reasons"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|reason| reason["code"].as_str().map(str::to_string))
        .collect()
}

fn watch_config(floor_ms: u64) -> IngestConfig {
    IngestConfig {
        silent_floor: Duration::from_millis(floor_ms),
        silent_factor: 5.0,
        watchdog_interval: Duration::ZERO,
        ..manual()
    }
}

async fn until(what: &str, ready: impl FnMut() -> bool) {
    until_within(what, Duration::from_secs(5), ready).await;
}

/// How long to wait for something a loaded machine is slow to do (reading 100 MiB in a debug
/// build beside other builds). Only a failing test waits this long.
const SLOW_BOUND: Duration = Duration::from_secs(120);

/// Waits until `ready`, looking every 50 ms, and fails after `bound`. A state the server reaches
/// on its own time is waited for this way, never with a fixed sleep.
async fn until_within(what: &str, bound: Duration, mut ready: impl FnMut() -> bool) {
    let started = std::time::Instant::now();
    while !ready() {
        assert!(
            started.elapsed() < bound,
            "timed out after {bound:?} waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// A batch's metadata naming the run's world (`Put::send_with_metadata` makes it version 3).
fn world_metadata(rank: i32, world_size: i32, end: i64) -> String {
    format!(
        "{{\"run_id\":\"{RUN}\",\"rank\":{rank},\"min_step\":null,\"max_step\":null,\"end_byte_offset\":{end},\"world_size\":{world_size}}}"
    )
}

async fn client(server: &TestServer) -> FlightClient {
    let channel = Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    FlightClient::new(channel)
}

// ---------------------------------------------------------------------------------------------
// Object-store behaviour that differs from local disk: a write that reports failure, latency,
// the listings a restart costs. `TestStore` is an in-memory store with knobs.

mod store {
    use std::fmt;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use futures::future::BoxFuture;
    use futures::stream::BoxStream;
    use futures::FutureExt;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{
        CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };

    #[derive(Default)]
    pub struct Knobs {
        /// Every request waits this long first, as a round trip to a remote store would.
        pub delay_ms: AtomicU64,
        /// The next this-many writes fail.
        pub fail_puts: AtomicUsize,
        /// A failing write is stored first: it landed, and the reply was lost.
        pub commit_failed_puts: AtomicBool,
        pub puts: AtomicUsize,
        pub lists: AtomicUsize,
        pub gets: AtomicUsize,
        pub range_gets: AtomicUsize,
        pub in_flight: AtomicUsize,
        pub max_in_flight: AtomicUsize,
        /// While set, every read of an object fails.
        pub fail_gets: AtomicBool,
        /// While set, a folder's listing (`list_with_delimiter`) leaves out its part and scalars objects, as a listing
        /// that passes over what it cannot stat does (lane S2, round 5, Dec 5, 2026); reads of each object still work.
        pub short_listings: AtomicBool,
        /// Object names every listing (`list` and `list_with_delimiter`) leaves out, as LocalFileSystem's walk passes
        /// over what it cannot stat (lane S2, round 6, Dec 5, 2026); a read or HEAD of each still works.
        pub hidden: std::sync::Mutex<std::collections::HashSet<String>>,
        /// HEAD requests (a get with `head` set), counted apart from reads.
        pub heads: AtomicUsize,
        /// Whole-object reads in progress, and the most at once.
        pub gets_in_flight: AtomicUsize,
        pub max_gets_in_flight: AtomicUsize,
        /// Reads and writes of a rank's `attempts.json` (contract 1), kept apart from the counts and
        /// knobs above, which are about parts, statuses and reports: the order is written once per
        /// new attempt and read once per rank a server takes up.
        pub order_gets: AtomicUsize,
        pub order_puts: AtomicUsize,
        /// Reads of a run's `watchdog.json`, also counted in `gets`: a server reads it once per run to
        /// take up the cross-rank fields it carries (lane Z3, Nov 20, 2026; with the judge's intake since Nov 30).
        pub status_gets: AtomicUsize,
        /// The next this-many writes of an `attempts.json` fail (and are not stored).
        pub fail_order_puts: AtomicUsize,
        /// Reads and writes of the store's `store.json` (L3, lane AA3, Nov 20, 2026), kept apart from
        /// the counts and knobs above as the attempt order is: a server reads it once, and writes it
        /// once when the store has none.
        pub store_id_gets: AtomicUsize,
        pub store_id_puts: AtomicUsize,
        /// Every write of a part, a scalars object, a status or a report, in the order the store saw them:
        /// `begin <path>` when it reaches the store and `end <path>` once it is stored (or failed), for the
        /// tests of the order the stop writes in.
        pub writes: std::sync::Mutex<Vec<String>>,
        /// While set, a write of a `part-*` object waits before it is stored.
        pub hold_parts: AtomicBool,
        /// How many writes of a `part-*` object have waited on `hold_parts`.
        pub held_parts: AtomicUsize,
        /// Writes given up before they ended: their future was dropped (a task aborted) while it waited.
        pub abandoned_puts: AtomicUsize,
    }

    /// Counts a write in `abandoned_puts` if it is dropped before `done` is set.
    struct Abandoned<'a> {
        knobs: &'a Knobs,
        done: bool,
    }

    impl Drop for Abandoned<'_> {
        fn drop(&mut self) {
            if !self.done {
                self.knobs.abandoned_puts.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    #[derive(Debug)]
    pub struct TestStore {
        pub inner: Arc<InMemory>,
        pub knobs: Arc<Knobs>,
    }

    impl fmt::Debug for Knobs {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Knobs")
        }
    }

    impl TestStore {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(InMemory::new()),
                knobs: Arc::new(Knobs::default()),
            })
        }

        async fn wait(&self) {
            let millis = self.knobs.delay_ms.load(Ordering::SeqCst);
            if millis > 0 {
                tokio::time::sleep(Duration::from_millis(millis)).await;
            }
        }
    }

    impl fmt::Display for TestStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "TestStore")
        }
    }

    impl ObjectStore for TestStore {
        fn put_opts<'life0, 'life1, 'async_trait>(
            &'life0 self,
            location: &'life1 Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> BoxFuture<'async_trait, object_store::Result<PutResult>>
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            async move {
                if location.as_ref() == "store.json" {
                    self.knobs.store_id_puts.fetch_add(1, Ordering::SeqCst);
                    return self.inner.put_opts(location, payload, opts).await;
                }
                if location.as_ref().ends_with("attempts.json") {
                    self.knobs.order_puts.fetch_add(1, Ordering::SeqCst);
                    self.wait().await;
                    let fail = self
                        .knobs
                        .fail_order_puts
                        .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1))
                        .is_ok();
                    return if fail {
                        Err(object_store::Error::Generic {
                            store: "TestStore",
                            source: "injected failure of the attempt order".into(),
                        })
                    } else {
                        self.inner.put_opts(location, payload, opts).await
                    };
                }
                self.knobs.puts.fetch_add(1, Ordering::SeqCst);
                let now = self.knobs.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.knobs.max_in_flight.fetch_max(now, Ordering::SeqCst);
                let mut guard = Abandoned {
                    knobs: &self.knobs,
                    done: false,
                };
                self.knobs.writes.lock().unwrap().push(format!("begin {location}"));
                self.wait().await;
                if location.as_ref().contains("/part-") && self.knobs.hold_parts.load(Ordering::SeqCst) {
                    self.knobs.held_parts.fetch_add(1, Ordering::SeqCst);
                    while self.knobs.hold_parts.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
                let fail = self
                    .knobs
                    .fail_puts
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1))
                    .is_ok();
                let result = if fail {
                    if self.knobs.commit_failed_puts.load(Ordering::SeqCst) {
                        let _ = self.inner.put_opts(location, payload, opts).await;
                    }
                    Err(object_store::Error::Generic {
                        store: "TestStore",
                        source: "injected failure".into(),
                    })
                } else {
                    self.inner.put_opts(location, payload, opts).await
                };
                self.knobs.in_flight.fetch_sub(1, Ordering::SeqCst);
                self.knobs.writes.lock().unwrap().push(format!("end {location}"));
                guard.done = true;
                result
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
                if options.head {
                    self.knobs.heads.fetch_add(1, Ordering::SeqCst);
                }
                if location.as_ref() == "store.json" {
                    self.knobs.store_id_gets.fetch_add(1, Ordering::SeqCst);
                    return self.inner.get_opts(location, options).await;
                }
                if location.as_ref().ends_with("attempts.json") {
                    self.knobs.order_gets.fetch_add(1, Ordering::SeqCst);
                    self.wait().await;
                    return self.inner.get_opts(location, options).await;
                }
                if location.as_ref().ends_with("watchdog.json") {
                    self.knobs.status_gets.fetch_add(1, Ordering::SeqCst);
                }
                let whole = !matches!(options.range, Some(GetRange::Suffix(_) | GetRange::Bounded(_)));
                if whole {
                    self.knobs.gets.fetch_add(1, Ordering::SeqCst);
                    let now = self.knobs.gets_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    self.knobs.max_gets_in_flight.fetch_max(now, Ordering::SeqCst);
                } else {
                    self.knobs.range_gets.fetch_add(1, Ordering::SeqCst);
                }
                self.wait().await;
                let result = if self.knobs.fail_gets.load(Ordering::SeqCst) {
                    Err(object_store::Error::Generic {
                        store: "TestStore",
                        source: "injected read failure".into(),
                    })
                } else {
                    self.inner.get_opts(location, options).await
                };
                if whole {
                    self.knobs.gets_in_flight.fetch_sub(1, Ordering::SeqCst);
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
            self.knobs.lists.fetch_add(1, Ordering::SeqCst);
            let hidden = self.knobs.hidden.lock().unwrap().clone();
            futures::StreamExt::boxed(futures::StreamExt::filter(self.inner.list(prefix), move |listed| {
                let keep = match listed {
                    Ok(meta) => !hidden.contains(meta.location.filename().unwrap_or_default()),
                    Err(_) => true,
                };
                futures::future::ready(keep)
            }))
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
                self.knobs.lists.fetch_add(1, Ordering::SeqCst);
                self.wait().await;
                let mut listed = self.inner.list_with_delimiter(prefix).await?;
                let hidden = self.knobs.hidden.lock().unwrap().clone();
                listed
                    .objects
                    .retain(|object| !hidden.contains(object.location.filename().unwrap_or_default()));
                if self.knobs.short_listings.load(Ordering::SeqCst) {
                    listed.objects.retain(|object| {
                        let name = object.location.filename().unwrap_or_default();
                        !(name.ends_with(".parquet") && (name.starts_with("part-") || name.starts_with("scalars-")))
                    });
                }
                Ok(listed)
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
}

/// Writes a part every 50 steps, nothing else.
fn every_50() -> IngestConfig {
    IngestConfig {
        flush_steps: 50,
        ..manual()
    }
}

/// A JSON object in `store`, or `Null` while there is none.
async fn json_in(store: &TestStore, path: &str) -> serde_json::Value {
    match store.inner.get(&object_store::path::Path::from(path)).await {
        Ok(found) => serde_json::from_slice(&found.bytes().await.unwrap()).unwrap(),
        Err(_) => serde_json::Value::Null,
    }
}

// ---------------------------------------------------------------------------------------------
// The watchdog across a restart, on local disk.

fn read_status(root: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(root.join("runs").join(RUN).join("watchdog.json")).unwrap()).unwrap()
}

mod binary;
mod counted_once;
mod keepalive;
mod keepalive_answer;
mod ledger_once;
mod limits;
mod memory_bounds;
mod reports;
mod review6_store;
mod round3_store;
mod round5_store;
mod round6_store;
mod store_writes;
mod streams;
mod watchdog;
