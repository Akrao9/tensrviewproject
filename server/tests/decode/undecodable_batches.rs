//! Lane AR-4 of wave AR: a record batch that Arrow's IPC reader cannot decode (AQ5-R1, AQ5-R2).
//!
//! Lane AQ-5 found that a record batch message whose header names buffers its body does not hold
//! panics inside `arrow-ipc` 60.1.0 (through `arrow-buffer`), on the live `DoPut` decode and (until
//! Nov 30, 2026, when it went with the server's detectors) in `tensorquill-server detect`. Its look at what a client then sees was one probe, run once and
//! deleted. These tests are that probe kept, on a live server and a real Flight client, and they hold
//! the rule the author set: the stream ends with an error the client sees (`INVALID_ARGUMENT`, naming
//! a malformed batch), and the stream's clean-up runs as for any stream that ends in an error. Since
//! Dec 6, 2026 `arrow-ipc` 60.2.0 returns an error for such a message, where 60.1.0 panicked, and the stream
//! ends with the same status.
//!
//! What each test looked for on the base commit (`ce9da4a`), where the decode was not guarded, is
//! written above it. Every wait is for a condition, with a deadline.

use std::io::{BufRead, Cursor, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use crate::lane_aa3_support::{proved, v3_metadata};
use crate::support::{batch, ipc, ipc_cut_short, schema, steps};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::{FlightClient, FlightData, FlightDescriptor, PutResult};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::local::LocalFileSystem;
use serde_json::{json, Value};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::Channel;

/// The longest any condition here is waited for.
const BOUND: Duration = Duration::from_secs(20);
/// How long a reply that should come at once is waited for before the test says none came.
const PROMPT: Duration = Duration::from_secs(5);

// --- protocol 5's rows -----------------------------------------------------------------------------

/// The record batch messages of `rows`, the bytes `[start, end_byte_offset)` of the source, each with the
/// `app_metadata` the SDK's sender gives it (version 3).
async fn messages(run: &str, rows: &[Value], start: i64, end_byte_offset: i64) -> Vec<FlightData> {
    let mut metadata = v3_metadata(run, 0, start, end_byte_offset, rows.len());
    metadata["sender_attempt"] = json!(1);
    let metadata = metadata.to_string();
    let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_max_flight_data_size(usize::MAX)
        .build(futures::stream::iter([Ok(proved(
            &batch(rows),
            start,
            end_byte_offset,
        ))]))
        .try_collect()
        .await
        .unwrap();
    encoded
        .into_iter()
        .skip(1)
        .map(|mut message| {
            message.app_metadata = metadata.clone().into();
            message
        })
        .collect()
}

/// AQ5-R1's case: a record batch message whose body is cut to half of what its header names.
async fn cut_short(run: &str, rows: &[Value], start: i64, end_byte_offset: i64) -> Vec<FlightData> {
    let mut out = messages(run, rows, start, end_byte_offset).await;
    let last = out.last_mut().unwrap();
    let body = last.data_body.to_vec();
    last.data_body = body[..body.len() / 2].to_vec().into();
    out
}

// --- a server in this process ----------------------------------------------------------------------

struct Server {
    address: String,
    ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
}

async fn start(root: &Path, config: IngestConfig) -> Server {
    let store = Arc::new(LocalFileSystem::new_with_prefix(root).unwrap());
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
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
    Server {
        address,
        ingest,
        _stop: stop,
    }
}

/// A part is written at every batch.
fn stored_at_once() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    }
}

/// A batch stays in the buffer, not acknowledged, until its stream ends or a test flushes.
fn held_in_the_buffer() -> IngestConfig {
    IngestConfig {
        flush_steps: 100_000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    }
}

struct Put {
    messages: mpsc::UnboundedSender<Result<FlightData, FlightError>>,
    acks: BoxStream<'static, Result<PutResult, FlightError>>,
}

/// What the client's call gave next.
#[derive(Debug)]
enum Reply {
    Ack(i64),
    Error(tonic::Status),
    /// The response ended with no message and no status.
    Ended,
    /// Nothing came within the wait.
    Nothing,
}

async fn open(address: &str, run: &str) -> Put {
    let channel = Channel::from_shared(address.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = FlightClient::new(channel);
    let (messages, outgoing) = mpsc::unbounded_channel();
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=0".into()]);
    let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
        .with_flight_descriptor(Some(descriptor))
        .with_schema(proved(&arrow::record_batch::RecordBatch::new_empty(schema()), 0, 0).schema())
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
    Put { messages, acks }
}

impl Put {
    fn send(&self, messages: Vec<FlightData>) {
        for message in messages {
            let _ = self.messages.send(Ok(message));
        }
    }

    async fn reply(&mut self, wait: Duration) -> Reply {
        match tokio::time::timeout(wait, self.acks.next()).await {
            Err(_) => Reply::Nothing,
            Ok(None) => Reply::Ended,
            Ok(Some(Ok(result))) => {
                let reply: Value = serde_json::from_slice(&result.app_metadata).unwrap();
                Reply::Ack(reply["end_byte_offset"].as_i64().unwrap())
            }
            Ok(Some(Err(FlightError::Tonic(status)))) => Reply::Error(*status),
            Ok(Some(Err(other))) => panic!("{other}"),
        }
    }

    /// Closes the stream as `close()` does; every reply until the server ends it must be an
    /// acknowledgement.
    async fn finish(self) {
        drop(self.messages);
        let mut acks = self.acks;
        tokio::time::timeout(BOUND, async {
            while let Some(reply) = acks.next().await {
                reply.expect("the stream ends cleanly");
            }
        })
        .await
        .expect("the stream never ended");
    }
}

/// The steps each stored part of rank 0 holds, as their names say (`part-<first>-<last>.parquet`).
fn parts(root: &Path, run: &str) -> Vec<(i64, i64)> {
    let mut found = Vec::new();
    let mut folders = vec![root.join("runs").join(run).join("rank=0")];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                if let Some(range) = name
                    .strip_prefix("part-")
                    .and_then(|rest| rest.strip_suffix(".parquet"))
                {
                    let (first, last) = range.split_once('-').unwrap();
                    found.push((first.parse().unwrap(), last.parse().unwrap()));
                }
            }
        }
    }
    found.sort();
    found
}

/// What rank 0's entry of the run's status says of its stream: `open`, `finished` or `dropped`.
fn stream_state(ingest: &Ingest, run: &str) -> Value {
    let statuses = ingest.watchdog_statuses();
    let status = statuses.get(run).unwrap_or_else(|| panic!("no status of {run}"));
    status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["rank"] == 0)
        .map(|entry| entry["stream"].clone())
        .unwrap_or_else(|| panic!("no rank 0 in {status}"))
}

/// The status a malformed batch must end its stream with: `INVALID_ARGUMENT`, naming a malformed
/// batch, and with nothing of a panic (no "panicked", no source path).
fn assert_refused_as_malformed(reply: &Reply, seen: &str) {
    let Reply::Error(status) = reply else {
        panic!("wanted INVALID_ARGUMENT for a malformed batch; {seen}");
    };
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{seen}");
    let message = status.message();
    assert!(message.contains("malformed"), "{seen}");
    for leak in ["panick", ".rs", "/", "\\", "Buffer::slice", "offset of the new Buffer"] {
        assert!(!message.contains(leak), "the message shows {leak:?}: {seen}");
    }
}

/// The clean-up of a stream that ended in an error: the call ended after its status, the rank's
/// stream reads `dropped`, not `open`, and the error is counted.
fn assert_cleaned_up(after: &Reply, ingest: &Ingest, run: &str, errors: u64, seen: &str) {
    assert!(matches!(after, Reply::Ended), "the call ends after its status: {seen}");
    assert_eq!(stream_state(ingest, run), "dropped", "{seen}");
    assert_eq!(ingest.stream_errors(), errors, "{seen}");
}

/// What the client got after its malformed batch, and what the server shows of the stream once its
/// end has had time to be seen: the reply, what the call gave after it, rank 0's stream state and the
/// count of stream errors. Printed by every assertion below, so a failure says all of it.
async fn after_malformed(put: &mut Put, ingest: &Ingest, run: &str) -> (Reply, Reply, String) {
    let refused = put.reply(PROMPT).await;
    let after = put.reply(PROMPT).await;
    let deadline = tokio::time::Instant::now() + PROMPT;
    while stream_state(ingest, run) == "open" && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let seen = format!(
        "the client got {refused:?}, then {after:?} (each waited for at most {PROMPT:?}); rank 0's stream reads {}; stream errors counted {}",
        stream_state(ingest, run),
        ingest.stream_errors()
    );
    (refused, after, seen)
}

/// Waits until `ready` holds, for at most `BOUND`.
async fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + BOUND;
    while !ready() {
        assert!(tokio::time::Instant::now() < deadline, "never: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// --- the live path ---------------------------------------------------------------------------------

/// A stream whose second batch is cut short. Its first batch was stored and acknowledged. On
/// `ce9da4a` the stream's task panicked: the client got no reply and no status (its response just
/// ended), the rank's stream stayed `open` in the status, and no stream error was counted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_batch_cut_short_ends_its_stream_with_invalid_argument_and_its_clean_up_runs() {
    let run = "ar4_cut_after_stored";
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), stored_at_once()).await;
    let mut put = open(&server.address, run).await;
    put.send(messages(run, &steps(run, 0..3), 0, 10).await);
    let first = put.reply(BOUND).await;
    assert!(matches!(first, Reply::Ack(10)), "{first:?}");
    put.send(cut_short(run, &steps(run, 3..6), 10, 20).await);
    let (refused, after, seen) = after_malformed(&mut put, &server.ingest, run).await;
    assert_refused_as_malformed(&refused, &seen);
    assert_cleaned_up(&after, &server.ingest, run, 1, &seen);
    let ingest = server.ingest.clone();
    // Nothing of the malformed batch is stored.
    assert_eq!(parts(dir.path(), run), vec![(0, 2)]);
    // The server goes on serving the rank, and nothing it holds was left locked.
    let mut again = open(&server.address, run).await;
    again.send(messages(run, &steps(run, 3..6), 10, 20).await);
    let taken = again.reply(BOUND).await;
    assert!(matches!(taken, Reply::Ack(20)), "{taken:?}");
    again.finish().await;
    assert_eq!(parts(dir.path(), run), vec![(0, 2), (3, 5)]);
    until("the second stream reads as finished", || {
        stream_state(&ingest, run) == "finished"
    })
    .await;
}

/// A stream whose first batch is still in the buffer, not yet acknowledged, when its second batch is
/// cut short. On `ce9da4a` the client was left waiting: the rank's buffer held the stream's
/// acknowledgement channel (the panic skipped `detach`), so the call neither ended nor got a status.
/// The rows buffered before are treated as those of any stream cut off by an error: kept, never
/// acknowledged on the stream that ended, and the batch sent again is taken without a row twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_batch_cut_short_after_one_still_buffered_does_not_leave_the_client_waiting() {
    let run = "ar4_cut_after_buffered";
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), held_in_the_buffer()).await;
    let mut put = open(&server.address, run).await;
    put.send(messages(run, &steps(run, 0..3), 0, 10).await);
    let ingest = server.ingest.clone();
    until("the first batch is buffered", || ingest.buffered_bytes() > 0).await;
    put.send(cut_short(run, &steps(run, 3..6), 10, 20).await);
    let (refused, after, seen) = after_malformed(&mut put, &server.ingest, run).await;
    assert_refused_as_malformed(&refused, &seen);
    assert_cleaned_up(&after, &server.ingest, run, 1, &seen);
    // The sender, told nothing past offset 0, sends both batches again from there.
    let again = open(&server.address, run).await;
    again.send(messages(run, &steps(run, 0..3), 0, 10).await);
    again.send(messages(run, &steps(run, 3..6), 10, 20).await);
    again.finish().await;
    assert_eq!(parts(dir.path(), run), vec![(0, 5)], "every step stored once");
}

/// A stream whose very first batch is cut short. On `ce9da4a` the client's response ended with no
/// status, as AQ-5's probe saw, and the rank's stream stayed `open`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_first_batch_cut_short_is_refused_the_same_way() {
    let run = "ar4_cut_first";
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), stored_at_once()).await;
    let mut put = open(&server.address, run).await;
    put.send(cut_short(run, &steps(run, 0..3), 0, 10).await);
    let (refused, after, seen) = after_malformed(&mut put, &server.ingest, run).await;
    assert_refused_as_malformed(&refused, &seen);
    assert_cleaned_up(&after, &server.ingest, run, 1, &seen);
    assert!(parts(dir.path(), run).is_empty());
    let mut again = open(&server.address, run).await;
    again.send(messages(run, &steps(run, 0..3), 0, 10).await);
    let taken = again.reply(BOUND).await;
    assert!(matches!(taken, Reply::Ack(10)), "{taken:?}");
    again.finish().await;
}

// --- the binary --------------------------------------------------------------------------------------

/// The server binary started on a free port over `store`; its standard error is read on a thread.
struct Binary {
    child: std::process::Child,
    address: String,
    stderr: std::thread::JoinHandle<String>,
    /// The server's own state folder (`XDG_STATE_HOME`), kept while it runs.
    _state_home: tempfile::TempDir,
}

fn spawn_binary(store: &Path) -> Binary {
    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args(["--listen", "127.0.0.1:0", "--store"])
        .arg(store)
        .args(["--flush-steps", "1", "--watchdog-seconds", "0"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    let address = line
        .trim()
        .strip_prefix("tensorquill-server listening on ")
        .unwrap_or_else(|| panic!("no listening line: {line:?}"))
        .to_string();
    let mut stderr = child.stderr.take().unwrap();
    let stderr = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    Binary {
        child,
        address: format!("http://{address}"),
        stderr,
        _state_home: state_home,
    }
}

impl Binary {
    /// Stops the server and gives what it wrote on standard error.
    fn stop(mut self) -> String {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let stderr = std::mem::replace(&mut self.stderr, std::thread::spawn(String::new));
        stderr.join().unwrap()
    }
}

impl Drop for Binary {
    /// A test that fails before `stop` leaves no server running.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The binary as shipped (the release profile unwinds; `server/Cargo.toml` sets no `panic`). On
/// `ce9da4a` its standard error held the panic hook's "thread ... panicked at" line with the path of
/// arrow-buffer's source in the cargo registry, then the stream's line "ended in an error (code
/// Internal): the stream's task panicked". Wanted: the stream's ordinary line for a refusal, with the
/// malformed batch named, and no panic at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_binary_refuses_a_batch_cut_short_without_a_panic_in_its_log() {
    let run = "ar4_binary";
    let dir = tempfile::tempdir().unwrap();
    let binary = spawn_binary(dir.path());
    let mut put = open(&binary.address, run).await;
    put.send(messages(run, &steps(run, 0..3), 0, 10).await);
    let first = put.reply(BOUND).await;
    assert!(matches!(first, Reply::Ack(10)), "{first:?}");
    put.send(cut_short(run, &steps(run, 3..6), 10, 20).await);
    let refused = put.reply(PROMPT).await;
    let after = put.reply(PROMPT).await;
    // The server goes on serving: a second stream is taken.
    let mut again = open(&binary.address, run).await;
    again.send(messages(run, &steps(run, 3..6), 10, 20).await);
    let taken = again.reply(BOUND).await;
    again.finish().await;
    drop(put);
    let log = binary.stop();
    let seen = format!("the client got {refused:?}, then {after:?}; the server's log:\n{log}");
    assert_refused_as_malformed(&refused, &seen);
    assert!(matches!(after, Reply::Ended), "{seen}");
    assert!(matches!(taken, Reply::Ack(20)), "{taken:?}\n{log}");
    assert!(!log.contains("panicked"), "the log shows a panic:\n{log}");
    assert!(
        log.contains(&format!(
            "the stream of {run} rank 0 ended in an error (code InvalidArgument)"
        )),
        "{log}"
    );
    assert!(log.contains("malformed"), "{log}");
    assert_eq!(parts(dir.path(), run), vec![(0, 2), (3, 5)]);
}

#[test]
fn the_cut_short_stream_is_an_error_of_arrow_s_own_reader() {
    // What the tests above rest on: the input is AQ5-R1 for Arrow's stream reader itself, which
    // `arrow-ipc` 60.1.0 panicked on and 60.2.0 refuses with an error, and the whole stream (before the
    // cut) is read without an error.
    let rows = steps("ar4_detect", 0..4);
    let read = |bytes: Vec<u8>| {
        arrow::ipc::reader::StreamReader::try_new(Cursor::new(bytes), None)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
    };
    assert_eq!(read(ipc(&rows)).unwrap().len(), 1);
    let text = read(ipc_cut_short(&rows)).unwrap_err().to_string();
    assert!(
        text.contains("the offset of the new Buffer cannot exceed the existing length"),
        "{text}"
    );
}

// --- a column Parquet cannot write (AUDIT.md A-8, Dec 6, 2026) ---------------------------------------------------

/// A batch with a union column, which `parquet` 60.2.0 cannot write (`unimplemented!` at
/// `arrow/schema/mod.rs:967`), plain or as a dictionary's values, is refused (since B-6 the second as a dictionary), and the timed flushes of
/// every other rank go on. Until Dec 6, 2026 the batch was kept, the first timed flush of it panicked the flusher's
/// task, and from then on no rank was stored by the timer: a held-open stream's rows waited for its end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_union_column_is_refused_and_timed_flushes_go_on() {
    use arrow::array::{Array, ArrayRef, DictionaryArray, Int32Array, Int64Array, ListArray, StringArray, UnionArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{DataType, Field, Schema, UnionFields};
    use arrow::record_batch::RecordBatch;
    use arrow_flight::encode::DictionaryHandling;
    for shape in ["plain", "dictionary", "list"] {
        let dir = tempfile::tempdir().unwrap();
        let config = IngestConfig {
            flush_steps: 100_000,
            flush_interval: Duration::from_millis(200),
            ..IngestConfig::default()
        };
        let server = start(dir.path(), config).await;
        server.ingest.spawn_flusher();
        let run = "a8_union";
        let rows = batch(&steps(run, 0..3));
        let count = rows.num_rows();
        let union = UnionArray::try_new(
            UnionFields::try_new(
                [0, 1],
                [
                    Field::new("i", DataType::Int64, false),
                    Field::new("s", DataType::Utf8, false),
                ],
            )
            .unwrap(),
            vec![0i8; count].into(),
            None,
            vec![
                Arc::new(Int64Array::from(vec![1; count])) as ArrayRef,
                Arc::new(StringArray::from(vec!["x"; count])) as ArrayRef,
            ],
        )
        .unwrap();
        let column: ArrayRef = match shape {
            "dictionary" => Arc::new(DictionaryArray::new(Int32Array::from(vec![0; count]), Arc::new(union))),
            // A union inside a list: refused naming the column, not the list's item.
            "list" => Arc::new(ListArray::new(
                Arc::new(Field::new("item", union.data_type().clone(), false)),
                OffsetBuffer::from_lengths(vec![1; count]),
                Arc::new(union),
                None,
            )),
            _ => Arc::new(union),
        };
        // The rows with their places and hashes (version 3), and the union beside them.
        let rows = proved(&rows, 0, 30);
        let mut fields = rows.schema().fields().to_vec();
        fields.push(Arc::new(Field::new("u", column.data_type().clone(), false)));
        let mut columns = rows.columns().to_vec();
        columns.push(column);
        let with_union = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let mut metadata = v3_metadata(run, 0, 0, 30, count);
        metadata["min_step"] = json!(0);
        metadata["max_step"] = json!(2);
        metadata["sender_attempt"] = json!(1);
        let metadata = metadata.to_string();
        let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=0".into()]);
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .with_dictionary_handling(DictionaryHandling::Resend)
            .build(futures::stream::iter([Ok(with_union)]))
            .try_collect()
            .await
            .unwrap();
        let channel = Channel::from_shared(server.address.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        let (sender, outgoing) = mpsc::unbounded_channel();
        for (index, mut message) in encoded.into_iter().enumerate() {
            if index > 0 {
                message.app_metadata = metadata.clone().into();
            }
            sender.send(Ok(message)).unwrap();
        }
        let acks = FlightClient::new(channel)
            .do_put(UnboundedReceiverStream::new(outgoing))
            .await
            .unwrap();
        let mut union_put = Put { messages: sender, acks };
        // Several of the flusher's rounds pass while the union batch could be held.
        tokio::time::sleep(Duration::from_secs(1)).await;
        let after = "a8_after";
        let mut put = open(&server.address, after).await;
        put.send(messages(after, &steps(after, 0..3), 0, 30).await);
        until(
            &format!("{shape}: a timed flush of a rank whose stream is still open"),
            || !parts(dir.path(), after).is_empty(),
        )
        .await;
        assert!(matches!(put.reply(BOUND).await, Reply::Ack(30)), "{shape}");
        let refused = union_put.reply(PROMPT).await;
        let Reply::Error(status) = &refused else {
            panic!("{shape}: wanted the union batch refused; got {refused:?}")
        };
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{shape}: {status:?}");
        // A dictionary batch is refused as one (B-6), before the union in it is read.
        let said = if shape == "dictionary" {
            "dictionary batch"
        } else {
            "column `u`"
        };
        assert!(status.message().contains(said), "{shape}: {status:?}");
        assert!(parts(dir.path(), run).is_empty(), "{shape}");
        put.finish().await;
    }
}

// --- protocol 4's JSON-text columns (Dec 6, 2026) --------------------------------------------------------------------

/// A batch with protocol 4's `layers_json` or `moe_stats_json` is refused with `INVALID_ARGUMENT`, naming the column
/// and protocol 5's typed column that this server stores, before any row of it is kept, as a union column is; the
/// server goes on taking the rank's rows. Until Dec 6, 2026 such a batch was stored, and the judge, which reads
/// protocol 5's layout only, judged its rows with no layers or MoE statistics and said nothing of it (the layer kinds
/// read `not_configured`, an activation spike in the JSON text was not found).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_protocol_4_json_column_is_refused_naming_it_and_nothing_of_its_batch_is_kept() {
    use arrow::array::{ArrayRef, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    for (column, typed) in [("layers_json", "layers"), ("moe_stats_json", "moe_stats")] {
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), stored_at_once()).await;
        let run = "p4_json_column";
        let rows = batch(&steps(run, 0..3));
        let mut fields = rows.schema().fields().to_vec();
        fields.push(Arc::new(Field::new(column, DataType::Utf8, true)));
        let mut columns = rows.columns().to_vec();
        columns.push(Arc::new(StringArray::from(vec!["{}"; rows.num_rows()])) as ArrayRef);
        let with_json = proved(
            &RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap(),
            0,
            30,
        );
        let mut metadata = v3_metadata(run, 0, 0, 30, with_json.num_rows());
        metadata["min_step"] = json!(0);
        metadata["max_step"] = json!(2);
        metadata["sender_attempt"] = json!(1);
        let metadata = metadata.to_string();
        let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=0".into()]);
        let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .build(futures::stream::iter([Ok(with_json)]))
            .try_collect()
            .await
            .unwrap();
        let channel = Channel::from_shared(server.address.clone())
            .unwrap()
            .connect()
            .await
            .unwrap();
        let (sender, outgoing) = mpsc::unbounded_channel();
        for (index, mut message) in encoded.into_iter().enumerate() {
            if index > 0 {
                message.app_metadata = metadata.clone().into();
            }
            sender.send(Ok(message)).unwrap();
        }
        let acks = FlightClient::new(channel)
            .do_put(UnboundedReceiverStream::new(outgoing))
            .await
            .unwrap();
        let mut refused_put = Put { messages: sender, acks };
        let refused = refused_put.reply(BOUND).await;
        let Reply::Error(status) = &refused else {
            panic!("{column}: wanted the batch refused; got {refused:?}")
        };
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{column}: {status:?}");
        assert!(
            status.message().contains(&format!("column `{column}`"))
                && status.message().contains(&format!("`{typed}`")),
            "{column}: {status:?}"
        );
        assert!(
            parts(dir.path(), run).is_empty(),
            "{column}: nothing of the refused batch is stored"
        );
        // The same steps in protocol 5's layout are taken and stored.
        let mut put = open(&server.address, run).await;
        put.send(messages(run, &steps(run, 0..3), 0, 30).await);
        assert!(matches!(put.reply(BOUND).await, Reply::Ack(30)), "{column}");
        put.finish().await;
        assert_eq!(parts(dir.path(), run), vec![(0, 2)], "{column}");
    }
}

// --- dictionary messages (AUDIT.md B-6, Dec 6, 2026) ----------------------------------------------------------------

/// A dictionary batch message ends its stream with `INVALID_ARGUMENT`. The SDK sends none, and a dictionary, a delta
/// most of all, is state Arrow's decoder keeps for the stream's life outside the ingest quota (`update_dictionaries`
/// in `arrow-ipc` 60.2.0 concatenates each delta to what it holds). Until Dec 6, 2026 every one was taken: here a
/// first dictionary and fifteen deltas of 64 KiB each, 1 MiB held by the decoder beside a quota of 256 KiB, and the
/// stream ended cleanly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dictionary_message_is_refused() {
    use arrow::array::{DictionaryArray, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::ipc::writer::{
        DictionaryHandling, DictionaryTracker, IpcDataGenerator, IpcWriteContext, IpcWriteOptions,
    };
    use arrow::record_batch::RecordBatch;
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        quota_bytes: 256 * 1024,
        ..held_in_the_buffer()
    };
    let server = start(dir.path(), config).await;
    let run = "b6_dictionary";
    let schema = Schema::new(vec![Field::new(
        "d",
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        true,
    )]);
    let options = IpcWriteOptions::default().with_dictionary_handling(DictionaryHandling::Delta);
    let (generator, mut tracker) = (IpcDataGenerator::default(), DictionaryTracker::new(false));
    let mut opening =
        FlightData::from(generator.schema_to_bytes_with_dictionary_tracker(&schema, &mut tracker, &options));
    opening.flight_descriptor = Some(FlightDescriptor::new_path(vec![
        "runs".into(),
        run.into(),
        "rank=0".into(),
    ]));
    let channel = Channel::from_shared(server.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let (sender, outgoing) = mpsc::unbounded_channel();
    sender.send(Ok(opening)).unwrap();
    let value = "v".repeat(1024);
    for round in 1..=16 {
        let values = StringArray::from((0..round * 64).map(|n| format!("{n}{value}")).collect::<Vec<_>>());
        let column = DictionaryArray::new(Int32Array::from(vec![0]), Arc::new(values));
        let batch = RecordBatch::try_new(Arc::new(schema.clone()), vec![Arc::new(column)]).unwrap();
        let (dictionaries, _batch) = generator
            .encode(&batch, &mut tracker, &options, &mut IpcWriteContext::default())
            .unwrap();
        assert_eq!(dictionaries.len(), 1);
        for dictionary in dictionaries {
            sender.send(Ok(FlightData::from(dictionary))).unwrap();
        }
    }
    let acks = FlightClient::new(channel)
        .do_put(UnboundedReceiverStream::new(outgoing))
        .await
        .unwrap();
    let mut put = Put { messages: sender, acks };
    let refused = put.reply(PROMPT).await;
    let Reply::Error(status) = &refused else {
        panic!("wanted the dictionary refused; got {refused:?}")
    };
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("dictionar"), "{status:?}");
}
