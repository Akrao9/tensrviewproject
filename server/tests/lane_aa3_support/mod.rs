//! What lane AA3's tests share (wave AA, Nov 20, 2026): a server in this process, a `DoPut` stream
//! as the Python sender holds one, a batch and its metadata as a sender of batch metadata version 3 sends them, and
//! the real binary. Not a test target of its own: each program that uses it (`decode`, `end_and_beat`, `ingest`,
//! `read_api`) takes it in its `main.rs` with `#[path = "../lane_aa3_support/mod.rs"] mod lane_aa3_support;`.

#![allow(dead_code)] // each test file uses part of it

use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{FixedSizeBinaryArray, Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::local::LocalFileSystem;
use serde_json::{json, Value};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::proof::{hex, sha256, PROOF_COLUMNS};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

pub struct TestServer {
    pub address: String,
    pub ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
    /// The timed flush's task, stopped when the server is dropped (lane S2, Dec 5, 2026): until then each server
    /// left it running for the rest of the test's runtime, holding its `Ingest`, so a test that started servers in a
    /// loop ran more flushers at each one (the review's 5,000 seeds in one process were still running after 29
    /// minutes). The product stops it at shutdown (`Ingest::stop`); this is the tests' support only.
    flusher: tokio::task::JoinHandle<()>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.flusher.abort();
    }
}

/// A server in this process, storing under `root`; `flush_steps` 1, so each batch is stored and
/// acknowledged as it arrives.
pub async fn start(root: &Path) -> TestServer {
    let config = IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let store = LocalFileSystem::new_with_prefix(root).unwrap();
    let ingest = Ingest::new(Storage::new(Arc::new(store), "".into()), config);
    let flusher = ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, None, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    TestServer {
        address,
        ingest,
        _stop: stop,
        flusher,
    }
}

/// A server in this process, storing under `root`, with `config` (lane S2: a test that holds rows in the buffer).
pub async fn start_with(root: &Path, config: IngestConfig) -> TestServer {
    let store = LocalFileSystem::new_with_prefix(root).unwrap();
    let ingest = Ingest::new(Storage::new(Arc::new(store), "".into()), config);
    let flusher = ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, None, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    TestServer {
        address,
        ingest,
        _stop: stop,
        flusher,
    }
}

/// `batch` as a sender of batch metadata version 3 sends it (the design of Dec 6, 2026, "The test rewrite"), with
/// the five proof columns, its rows the records of the bytes `[start, end)` of the source: lines of a plain file of
/// equal length when the bytes divide evenly among the rows (row `i` the bytes `[start + i * w, start + (i + 1) * w)`,
/// line 0 of 1), so that a row sent again from its own offset in another cut is sent at the place it was first sent;
/// otherwise the lines of one made-up gzip-style member `[start, end)`, line `i` of the batch's rows. Both are places
/// `tests/ingest/proof/support.rs`'s `Source` gives. Each row's hash is the SHA-256 of the row as one JSON line, as
/// Arrow's JSON writer writes it. `batch` has no proof column of its own.
pub fn proved(batch: &RecordBatch, start: i64, end: i64) -> RecordBatch {
    let mut writer = arrow::json::LineDelimitedWriter::new(Vec::new());
    writer.write(batch).unwrap();
    writer.finish().unwrap();
    let text = writer.into_inner();
    let hashes: Vec<[u8; 32]> = text
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(sha256)
        .collect();
    let rows = batch.num_rows();
    assert_eq!(hashes.len(), rows);
    let lines = i32::try_from(rows).unwrap();
    let width = (end - start) / rows.max(1) as i64;
    let even = rows > 0 && width > 0 && width * rows as i64 == end - start;
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.extend([
        Field::new(PROOF_COLUMNS[0], DataType::FixedSizeBinary(32), true),
        Field::new(PROOF_COLUMNS[1], DataType::Int64, true),
        Field::new(PROOF_COLUMNS[2], DataType::Int64, true),
        Field::new(PROOF_COLUMNS[3], DataType::Int32, true),
        Field::new(PROOF_COLUMNS[4], DataType::Int32, true),
    ]);
    let mut columns = batch.columns().to_vec();
    columns.extend([
        Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(hashes.iter().map(Some), 32).unwrap()) as _,
        Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|row| match even {
            true => start + row * width,
            false => start,
        }))) as _,
        Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|row| match even {
            true => start + (row + 1) * width,
            false => end,
        }))) as _,
        Arc::new(Int32Array::from_iter_values((0..lines).map(|line| {
            if even {
                0
            } else {
                line
            }
        }))) as _,
        Arc::new(Int32Array::from(vec![if even { 1 } else { lines }; rows])) as _,
    ]);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// The metadata of a version 3 batch of `rows` rows over `[start, end)` of rank `rank` of `run`: its source is the
/// run and rank's own (`source_id`, the SHA-256 of `run/rank`), and a batch of no rows over bytes names them
/// skipped.
pub fn v3_metadata(run: &str, rank: i32, start: i64, end: i64, rows: usize) -> Value {
    let skipped = if rows == 0 && start < end {
        json!([[start, end]])
    } else {
        json!([])
    };
    json!({"schema_version": 3, "run_id": run, "rank": rank, "min_step": null, "max_step": null,
           "start_byte_offset": start, "end_byte_offset": end,
           "source_id": hex(&sha256(format!("{run}/{rank}").as_bytes())), "skipped": skipped})
}

/// One open `DoPut` stream.
pub struct Put {
    run_id: String,
    rank: i32,
    /// The schema the stream's batches are read with: the one it opened with, until `send` sends another.
    schema: Arc<Schema>,
    /// Where the next batch `send` sends starts in the source: the end of the one before it (0 first). A test that
    /// sends bytes again sets it.
    pub at: i64,
    messages: mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
}

/// Opens a stream for `run_id` and `rank` whose batches have `schema`.
pub async fn open(address: &str, run_id: &str, rank: i32, schema: Arc<Schema>) -> Put {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let (messages, outgoing) = mpsc::unbounded_channel();
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run_id.into(), format!("rank={rank}")]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(schema.clone())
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
        schema,
        at: 0,
        messages,
        acks,
    }
}

impl Put {
    /// Sends `batch` (with no proof column) as the bytes `[at, end_byte_offset)` of the source, with its rows' places
    /// and hashes (`proved`) and metadata of version 3 (`v3_metadata`), and moves `at` to its end. The five proof
    /// columns make the batch's schema another than the one a stream opened with its rows' columns alone: the first
    /// such batch is sent after its own schema message, which Flight's decoder takes in the middle of a stream as at
    /// its start.
    pub async fn send(&mut self, batch: RecordBatch, end_byte_offset: i64) {
        let batch = proved(&batch, self.at, end_byte_offset);
        let metadata = v3_metadata(&self.run_id, self.rank, self.at, end_byte_offset, batch.num_rows()).to_string();
        let same = batch.schema() == self.schema;
        self.schema = batch.schema();
        self.at = end_byte_offset;
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter([Ok(batch)]))
            .try_collect()
            .await
            .unwrap();
        // Each encoder starts with a schema message; the stream has this one already unless the schema changed.
        for mut message in encoded.into_iter().skip(usize::from(same)) {
            message.app_metadata = metadata.clone().into();
            let _ = self.messages.send(Ok(message));
        }
    }

    /// Sends one batch with `metadata` as its `app_metadata`, whatever it holds (lane S2: version 3 batches).
    pub async fn send_meta(&mut self, batch: RecordBatch, metadata: &str) {
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_max_flight_data_size(usize::MAX)
            .build(futures::stream::iter([Ok(batch)]))
            .try_collect()
            .await
            .unwrap();
        for mut message in encoded.into_iter().skip(1) {
            message.app_metadata = metadata.to_string().into();
            let _ = self.messages.send(Ok(message));
        }
    }

    /// Ends the requests of the stream (the client's half-close), keeping its replies to read (lane S2).
    pub fn end_requests(&mut self) {
        let (closed, _) = mpsc::unbounded_channel();
        self.messages = closed;
    }

    /// Sends one Flight message as it is (lane S2: an empty batch, which `FlightDataEncoder` does not send).
    pub fn push(&mut self, message: FlightData) {
        let _ = self.messages.send(Ok(message));
    }

    /// The next acknowledgement as the JSON it carries, or the status that ended the stream.
    pub async fn reply(&mut self) -> Result<serde_json::Value, tonic::Status> {
        match tokio::time::timeout(Duration::from_secs(20), self.acks.next())
            .await
            .expect("no reply")
        {
            Some(Ok(result)) => Ok(serde_json::from_slice(&result.app_metadata).unwrap()),
            Some(Err(FlightError::Tonic(status))) => Err(*status),
            Some(Err(other)) => panic!("{other}"),
            None => panic!("the stream ended without a reply"),
        }
    }

    /// The next acknowledged `end_byte_offset`.
    pub async fn ack(&mut self) -> i64 {
        let reply = self.reply().await.expect("an acknowledgement");
        reply["end_byte_offset"].as_i64().unwrap()
    }

    /// Ends the stream and waits for the server to end it.
    pub async fn finish(mut self) -> Vec<serde_json::Value> {
        drop(self.messages);
        let mut replies = Vec::new();
        while let Some(result) = self.acks.next().await {
            replies.push(serde_json::from_slice(&result.unwrap().app_metadata).unwrap());
        }
        replies
    }
}

/// The real binary, killed when dropped.
pub struct Binary {
    child: Child,
    pub address: String,
    /// The server's own state folder (`XDG_STATE_HOME`), kept while it runs.
    _state_home: tempfile::TempDir,
}

impl Binary {
    /// Starts `tensorquill-server` on `listen` (`127.0.0.1:0` for any port) over the store `store`,
    /// and waits for the line that names its address.
    pub fn start(store: &Path, listen: &str) -> Binary {
        use std::io::{BufRead, BufReader};
        // A state folder of the test's own: no catalog in the user's state folder.
        let state_home = tempfile::tempdir().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state_home.path())
            // And no default store in the user's cache folder, should a start ever make one.
            .env("XDG_CACHE_HOME", state_home.path().join("cache"))
            .args(["--listen", listen, "--watchdog-seconds", "0", "--store"])
            .arg(store)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let address = line
            .trim()
            .strip_prefix("tensorquill-server listening on ")
            .unwrap_or_else(|| panic!("the binary did not start: {line:?}"))
            .to_string();
        Binary {
            child,
            address,
            _state_home: state_home,
        }
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.address)
    }

    pub fn stop(mut self) {
        self.kill();
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Binary {
    fn drop(&mut self) {
        self.kill();
    }
}

/// `path` as JSON.
pub fn json_file(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))).unwrap()
}

/// Every stored step of `run_id` and `rank`, in step order, from its Parquet parts.
pub fn stored_steps(root: &Path, run_id: &str, rank: i32) -> Vec<i64> {
    use arrow::array::Int64Array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let dir = root.join("runs").join(run_id).join(format!("rank={rank}"));
    let mut steps = Vec::new();
    let mut pending = vec![dir];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                let file = std::fs::File::open(&path).unwrap();
                for batch in ParquetRecordBatchReaderBuilder::try_new(file).unwrap().build().unwrap() {
                    let batch = batch.unwrap();
                    let column = batch.column_by_name("step").unwrap();
                    let column = column.as_any().downcast_ref::<Int64Array>().unwrap();
                    steps.extend(column.values().iter().copied());
                }
            }
        }
    }
    steps.sort_unstable();
    steps
}
