//! What the proof's tests share (lane S2, Dec 2026): version 3 batches built by hand (the SDK's sender for version 3
//! is another lane's), a records source as a plain file's lines with each record's place and hash, a client stream
//! that reads every reply whole, and readers of what the store holds (parts, the ledger's entries).

#![allow(dead_code)] // each test module uses part of it

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{ArrayRef, FixedSizeBinaryArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};
use tensorquill_server::ingest::IngestConfig;
use tensorquill_server::proof::{hex, sha256, Place};

use crate::lane_aa3_support::{self, Put, TestServer};

pub(crate) const RUN: &str = "run-proof";
pub(crate) const ATTEMPT: i64 = 1_733_000_000_000;

/// Never flushes on its own: only the end of a stream (or a batch over the default size) stores what is held.
pub(crate) fn held_config() -> IngestConfig {
    IngestConfig {
        flush_steps: usize::MAX,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    }
}

/// Protocol 5's row as `crate::support::schema` has it, without its map column, and with the five proof columns
/// when `proof`.
pub(crate) fn schema(proof: bool) -> Arc<Schema> {
    let mut fields = vec![
        Field::new("schema_version", DataType::Int32, true),
        Field::new("run_id", DataType::Utf8, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("attempt", DataType::Int64, true),
        Field::new("step", DataType::Int64, true),
        Field::new("ts", DataType::Float64, true),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("seq", DataType::Int64, true),
        Field::new("record_version", DataType::Int32, true),
        Field::new("extra_json", DataType::Utf8, true),
    ];
    if proof {
        fields.extend([
            Field::new("record_sha256", DataType::FixedSizeBinary(32), true),
            Field::new("source_start", DataType::Int64, true),
            Field::new("source_end", DataType::Int64, true),
            Field::new("source_line", DataType::Int32, true),
            Field::new("source_lines", DataType::Int32, true),
        ]);
    }
    Arc::new(Schema::new(fields))
}

/// One record of a source: a step row (`seq` none) or a scalar-only row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rec {
    pub attempt: i64,
    pub step: i64,
    pub seq: Option<i64>,
    pub loss: f64,
}

pub(crate) fn step(step: i64, loss: f64) -> Rec {
    Rec {
        attempt: ATTEMPT,
        step,
        seq: None,
        loss,
    }
}

pub(crate) fn scalar(seq: i64, step: i64, loss: f64) -> Rec {
    Rec {
        attempt: ATTEMPT,
        step,
        seq: Some(seq),
        loss,
    }
}

impl Rec {
    /// The record's line, newline included: its bytes are what the hash and the place are of.
    pub fn line(&self) -> Vec<u8> {
        let seq = self
            .seq
            .map_or(String::new(), |seq| format!(",\"seq\":{seq},\"record\":\"scalars\""));
        format!(
            "{{\"run_id\":\"{RUN}\",\"rank\":0,\"attempt\":{},\"step\":{}{seq},\"loss\":{:.4}}}\n",
            self.attempt, self.step, self.loss
        )
        .into_bytes()
    }
}

/// One row as a batch carries it: its record, and the hash and place sent with it (none: the column's null).
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub rec: Rec,
    pub hash: Option<[u8; 32]>,
    pub place: Option<Place>,
}

/// A plain records file: its records, one line each, in order.
#[derive(Clone, Debug)]
pub(crate) struct Source {
    pub recs: Vec<Rec>,
    pub lines: Vec<Vec<u8>>,
    pub starts: Vec<i64>,
}

impl Source {
    pub fn plain(recs: Vec<Rec>) -> Source {
        let lines: Vec<Vec<u8>> = recs.iter().map(Rec::line).collect();
        let mut starts = Vec::with_capacity(lines.len() + 1);
        let mut at = 0i64;
        for line in &lines {
            starts.push(at);
            at += line.len() as i64;
        }
        starts.push(at);
        Source { recs, lines, starts }
    }

    /// A source of `lines` (each with its newline) as written, with `recs` standing for them in the tests' short rows
    /// (`batch`): what the lines hold is sent by `converted` (lane S3, Dec 5, 2026).
    pub fn from_lines(recs: Vec<Rec>, lines: Vec<Vec<u8>>) -> Source {
        assert_eq!(recs.len(), lines.len());
        let mut starts = Vec::with_capacity(lines.len() + 1);
        let mut at = 0i64;
        for line in &lines {
            starts.push(at);
            at += line.len() as i64;
        }
        starts.push(at);
        Source { recs, lines, starts }
    }

    /// The bytes of the file.
    pub fn bytes(&self) -> Vec<u8> {
        self.lines.concat()
    }

    /// Line `i`'s place: its byte range, newline included, line 0 of 1.
    pub fn place(&self, i: usize) -> Place {
        Place {
            start: self.starts[i],
            end: self.starts[i + 1],
            line: 0,
            lines: 1,
        }
    }

    /// Line `i`'s hash: SHA-256 of its bytes without the newline.
    pub fn hash(&self, i: usize) -> [u8; 32] {
        let line = &self.lines[i];
        sha256(&line[..line.len() - 1])
    }

    /// The file's `source_id`: SHA-256 of its first line with its newline (`record_proof/cases.json`).
    pub fn source_id(&self) -> String {
        hex(&sha256(&self.lines[0]))
    }

    pub fn row(&self, i: usize) -> Row {
        Row {
            rec: self.recs[i].clone(),
            hash: Some(self.hash(i)),
            place: Some(self.place(i)),
        }
    }

    /// The rows of lines `lines` (in that order), with their hashes and places.
    pub fn rows(&self, lines: impl IntoIterator<Item = usize>) -> Vec<Row> {
        lines.into_iter().map(|i| self.row(i)).collect()
    }

    /// A version 3 batch's metadata for lines `from..to` of which `skipped` are not sent.
    pub fn metadata(&self, from: usize, to: usize, skipped: &[usize]) -> String {
        let skipped: Vec<Value> = skipped
            .iter()
            .map(|i| json!([self.starts[*i], self.starts[*i + 1]]))
            .collect();
        v3_metadata(self.starts[from], self.starts[to], &self.source_id(), json!(skipped))
    }

    /// Lines `from..to` sent as one version 3 batch on `put`, all of them rows.
    pub async fn send(&self, put: &mut Put, from: usize, to: usize) {
        put.send_meta(batch(&self.rows(from..to)), &self.metadata(from, to, &[]))
            .await;
    }
}

/// A version 3 batch's metadata.
pub(crate) fn v3_metadata(start: i64, end: i64, source_id: &str, skipped: Value) -> String {
    json!({
        "schema_version": 3, "run_id": RUN, "rank": 0, "min_step": null, "max_step": null,
        "start_byte_offset": start, "end_byte_offset": end, "source_id": source_id, "skipped": skipped,
    })
    .to_string()
}

/// A version 2 batch's metadata, as today's sender writes it.
pub(crate) fn v2_metadata(start: i64, end: i64) -> String {
    json!({
        "schema_version": 2, "run_id": RUN, "rank": 0, "min_step": null, "max_step": null,
        "start_byte_offset": start, "end_byte_offset": end,
    })
    .to_string()
}

/// `rows` as one batch of `schema(true)`.
pub(crate) fn batch(rows: &[Row]) -> RecordBatch {
    let base = plain_columns(rows);
    let mut columns = base;
    let hashes: Vec<Option<[u8; 32]>> = rows.iter().map(|row| row.hash).collect();
    columns.push(Arc::new(
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            hashes.iter().map(|hash| hash.as_ref().map(|h| h.to_vec())),
            32,
        )
        .unwrap(),
    ));
    columns.push(Arc::new(Int64Array::from(
        rows.iter().map(|row| row.place.map(|p| p.start)).collect::<Vec<_>>(),
    )));
    columns.push(Arc::new(Int64Array::from(
        rows.iter().map(|row| row.place.map(|p| p.end)).collect::<Vec<_>>(),
    )));
    columns.push(Arc::new(Int32Array::from(
        rows.iter().map(|row| row.place.map(|p| p.line)).collect::<Vec<_>>(),
    )));
    columns.push(Arc::new(Int32Array::from(
        rows.iter().map(|row| row.place.map(|p| p.lines)).collect::<Vec<_>>(),
    )));
    RecordBatch::try_new(schema(true), columns).unwrap()
}

/// `recs` as one batch of `schema(false)`: what a version 2 sender sends.
pub(crate) fn plain_batch(recs: &[Rec]) -> RecordBatch {
    let rows: Vec<Row> = recs
        .iter()
        .map(|rec| Row {
            rec: rec.clone(),
            hash: None,
            place: None,
        })
        .collect();
    RecordBatch::try_new(schema(false), plain_columns(&rows)).unwrap()
}

fn plain_columns(rows: &[Row]) -> Vec<ArrayRef> {
    let n = rows.len();
    vec![
        Arc::new(Int32Array::from(vec![2; n])),
        Arc::new(StringArray::from(vec![RUN; n])),
        Arc::new(Int32Array::from(vec![0; n])),
        Arc::new(Int64Array::from(
            rows.iter().map(|row| row.rec.attempt).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(
            rows.iter().map(|row| row.rec.step).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            rows.iter().map(|row| row.rec.step as f64).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            rows.iter().map(|row| row.rec.loss).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(rows.iter().map(|row| row.rec.seq).collect::<Vec<_>>())),
        Arc::new(Int32Array::from(
            rows.iter()
                .map(|row| if row.rec.seq.is_some() { 2 } else { 0 })
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(vec![None::<&str>; n])),
    ]
}

/// Opens a stream of `RUN` rank 0 whose batches carry the proof columns, or not.
pub(crate) async fn open(server: &TestServer, proof: bool) -> Put {
    lane_aa3_support::open(&server.address, RUN, 0, schema(proof)).await
}

/// The attempt's folder under `root`.
pub(crate) fn attempt_dir(root: &Path, attempt: i64) -> PathBuf {
    root.join("runs")
        .join(RUN)
        .join("rank=0")
        .join(format!("attempt={attempt}"))
}

/// The names of the parquet objects of the attempt (parts and scalars objects), sorted.
pub(crate) fn objects(root: &Path, attempt: i64) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(attempt_dir(root, attempt)) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".parquet"))
        .collect();
    names.sort();
    names
}

/// The rows of one object of the attempt, every column.
pub(crate) fn read_object(root: &Path, attempt: i64, name: &str) -> RecordBatch {
    let file = std::fs::File::open(attempt_dir(root, attempt).join(name)).unwrap();
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let schema = builder.schema().clone();
    let batches: Vec<RecordBatch> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    arrow::compute::concat_batches(&schema, &batches).unwrap()
}

/// Every ledger entry of the attempt, in order, as JSON.
pub(crate) fn ledger_entries(root: &Path, attempt: i64) -> Vec<Value> {
    let Ok(entries) = std::fs::read_dir(attempt_dir(root, attempt).join("ledger")) else {
        return Vec::new();
    };
    let mut names: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    names.sort();
    names
        .iter()
        .map(|path| serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap())
        .collect()
}

/// Every finding the attempt's ledger holds, from all its entries, each once.
pub(crate) fn findings(root: &Path, attempt: i64) -> Vec<Value> {
    let mut found: Vec<Value> = Vec::new();
    for entry in ledger_entries(root, attempt) {
        for finding in entry["findings"].as_array().cloned().unwrap_or_default() {
            if !found.contains(&finding) {
                found.push(finding);
            }
        }
    }
    found
}

/// The verdicts of an acknowledgement, as `[stored, replayed, conflict, gap, late, unproven]`; its seventh count,
/// `dropped`, is read by `dropped` (and must be there).
pub(crate) fn verdicts(reply: &Value) -> [u64; 6] {
    let verdicts = &reply["verdicts"];
    dropped(reply);
    ["stored", "replayed", "conflict", "gap", "late", "unproven"].map(|kind| {
        verdicts[kind]
            .as_u64()
            .unwrap_or_else(|| panic!("no {kind} in the verdicts of {reply}"))
    })
}

/// The seventh count of an acknowledgement's verdicts: the rows of its batches dropped (lane S2, Dec 5, 2026).
pub(crate) fn dropped(reply: &Value) -> u64 {
    reply["verdicts"]["dropped"]
        .as_u64()
        .unwrap_or_else(|| panic!("no dropped in the verdicts of {reply}"))
}

/// The replies of a stream ended by the client: every acknowledgement to the end.
pub(crate) async fn finish(put: Put) -> Vec<Value> {
    put.finish().await
}

/// The sum of the verdicts of `replies`.
pub(crate) fn summed(replies: &[Value]) -> [u64; 6] {
    let mut sum = [0u64; 6];
    for reply in replies.iter().filter(|reply| reply.get("verdicts").is_some()) {
        for (total, count) in sum.iter_mut().zip(verdicts(reply)) {
            *total += count;
        }
    }
    sum
}

/// Protocol 4's layout (`layers_json` in place of protocol 5's typed columns) for `recs`, with the five proof
/// columns when `rows` gives each its hash and place.
pub(crate) fn protocol_4_rows(recs: &[Rec], rows: Option<&[Row]>) -> RecordBatch {
    let mut fields = vec![
        Field::new("schema_version", DataType::Int32, true),
        Field::new("run_id", DataType::Utf8, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("attempt", DataType::Int64, true),
        Field::new("step", DataType::Int64, true),
        Field::new("ts", DataType::Float64, true),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("layers_json", DataType::Utf8, true),
    ];
    let n = recs.len();
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1; n])),
        Arc::new(StringArray::from(vec![RUN; n])),
        Arc::new(Int32Array::from(vec![0; n])),
        Arc::new(Int64Array::from(recs.iter().map(|rec| rec.attempt).collect::<Vec<_>>())),
        Arc::new(Int64Array::from(recs.iter().map(|rec| rec.step).collect::<Vec<_>>())),
        Arc::new(Float64Array::from(
            recs.iter().map(|rec| rec.step as f64).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(recs.iter().map(|rec| rec.loss).collect::<Vec<_>>())),
        Arc::new(StringArray::from(vec!["{}"; n])),
    ];
    if let Some(rows) = rows {
        let proved = batch(rows);
        for name in [
            "record_sha256",
            "source_start",
            "source_end",
            "source_line",
            "source_lines",
        ] {
            let at = proved.schema().index_of(name).unwrap();
            fields.push(proved.schema().field(at).clone());
            columns.push(proved.column(at).clone());
        }
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// Lines `from..to` of `source` as the sender sends them: the rows the folder route's converter makes of them
/// (`convert::convert_lines`, protocol 5's whole layout, what `flight.rows_to_send` makes), with each line's hash
/// and place in the five proof columns (lane S3, Dec 5, 2026: a replay's values are compared, so a test that sends
/// the lines a reader of the file stored must send their rows).
pub(crate) fn converted(source: &Source, from: usize, to: usize) -> RecordBatch {
    let lines = source.lines[from..to].iter().map(|line| &line[..line.len() - 1]);
    let made = tensorquill_server::convert::convert_lines(lines, RUN).unwrap().batch;
    assert_eq!(made.num_rows(), to - from);
    let proved = batch(&source.rows(from..to));
    let mut fields: Vec<Field> = made
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    let mut columns = made.columns().to_vec();
    for name in [
        "record_sha256",
        "source_start",
        "source_end",
        "source_line",
        "source_lines",
    ] {
        let at = proved.schema().index_of(name).unwrap();
        fields.push(proved.schema().field(at).clone());
        columns.push(proved.column(at).clone());
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// A version 1 batch's metadata (protocol 4's sender).
pub(crate) fn v1_metadata(end: i64) -> String {
    json!({"schema_version": 1, "run_id": RUN, "rank": 0, "end_byte_offset": end}).to_string()
}

/// An empty batch with `metadata` (`FlightDataEncoder` sends nothing for a batch of no rows), of `schema(true)`.
pub(crate) fn push_empty(put: &mut Put, metadata: &str) {
    let empty = RecordBatch::new_empty(schema(true));
    for mut message in arrow_flight::utils::batches_to_flight_data(&empty.schema(), [&empty])
        .unwrap()
        .into_iter()
        .skip(1)
    {
        message.app_metadata = metadata.to_string().into();
        put.push(message);
    }
}

/// Waits until rank 0 of `RUN` holds rows in its buffer.
pub(crate) async fn wait_held(server: &TestServer) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while server.ingest.held(RUN, 0).is_none() {
        assert!(std::time::Instant::now() < deadline, "the rows were never held");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
