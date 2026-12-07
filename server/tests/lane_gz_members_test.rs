//! Lane GZ: the gzip form of a records file (`<run_id>.rank<N>.jsonl.gz`, gzip members joined end to end, one a
//! batch the SDK's writer flushes), read by the folder reader (`folder::gz`, `folder::follow`).
//!
//! - The member reading rule, held to the shared cases the SDK's reader is held to
//!   (`sdk/tests/fixtures/gz_members/cases.json`, written by its `make_cases.py`).
//! - The folder reader follows a gzip file as a plain one: rows stored equal the plain file's, line for line; its
//!   offset is a member's start; a member being written is no new line; a cut member a new session appended after
//!   is one line skipped; a restart resumes at the saved offset (not from byte 0).
//! - A rank with both forms in the folder is read from the plain file, the other listed.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{Array, Int64Array};
use flate2::{Compress, Compression, Crc, FlushCompress};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use tensorquill_server::catalog::place::FsKind;
use tensorquill_server::convert::convert_chunk;
use tensorquill_server::folder::follow::{Follower, ReadConfig, Shared, Step};
use tensorquill_server::folder::gz::{read_members, CUT_LINE, MEMBER_MOST_BYTES};
use tensorquill_server::folder::names::{beside, records_name, END_SUFFIX};
use tensorquill_server::folder::offset::{OffsetStore, Offsets};
use tensorquill_server::folder::sink::{FolderSink, RankKey, RankRows, SinkError};
use tensorquill_server::folder::to_ingest_fr4::Fr4Rows;
use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
use tensorquill_server::folder::{list, run, FolderConfig, Progress};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::storage::Storage;

fn cases() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/gz_members/cases.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Standard base64 (RFC 4648, with padding), as Python's `base64.b64encode` writes it.
fn b64(text: &str) -> Vec<u8> {
    let value = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => u32::from(c - b'A'),
            b'a'..=b'z' => u32::from(c - b'a') + 26,
            b'0'..=b'9' => u32::from(c - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("not base64: {c}"),
        }
    };
    let mut out = Vec::new();
    for group in text.as_bytes().chunks(4) {
        let pad = group.iter().filter(|c| **c == b'=').count();
        let mut word = 0u32;
        for (i, c) in group.iter().enumerate() {
            word |= if *c == b'=' { 0 } else { value(*c) } << (18 - 6 * i);
        }
        let bytes = word.to_be_bytes();
        out.extend_from_slice(&bytes[1..4 - pad]);
    }
    out
}

/// The end marker of a session that closed the file at its size now, as the SDK writes it beside either form.
fn end_marker(path: &Path) {
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    let document = serde_json::json!({"marker": "tensorquill_run_end", "version": 1, "run_id": name.run_id,
        "rank": 0, "attempt": 1, "closed_at": 1.0, "records_bytes": std::fs::metadata(path).unwrap().len(),
        "outcome": "closed"});
    let target = path.with_file_name(beside(&name, END_SUFFIX));
    let scratch = path.with_file_name(".end.tmp");
    std::fs::write(&scratch, document.to_string()).unwrap();
    std::fs::rename(&scratch, target).unwrap();
}

/// Passes until the file is read to its end and its end marker taken: the rows are closed, so all are stored.
async fn to_the_end(f: &mut Follower<Fr4Sink, OffsetStore>, path: &Path) {
    end_marker(path);
    for _ in 0..10_000 {
        match f.pass().await.unwrap() {
            Step::Ended => return,
            Step::Read(_) => continue,
            _ => f.look_now().await,
        }
    }
    panic!("never ended");
}

/// A member as the SDK's sink writes one (`sink.gzip_member`): the fixed header with its length in the TQ field.
fn member(text: &[u8]) -> Vec<u8> {
    let mut compress = Compress::new(Compression::new(6), false);
    let mut body = Vec::with_capacity(text.len() + 64);
    compress.compress_vec(text, &mut body, FlushCompress::Finish).unwrap();
    while compress.total_in() < text.len() as u64 || body.len() == body.capacity() {
        body.reserve(64 * 1024);
        let at = compress.total_in() as usize;
        compress
            .compress_vec(&text[at..], &mut body, FlushCompress::Finish)
            .unwrap();
        if compress.total_in() as usize == text.len() && body.len() < body.capacity() {
            break;
        }
    }
    let total = (20 + body.len() + 8) as u32;
    let mut out = vec![
        0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x08, 0x00, b'T', b'Q', 0x04, 0x00,
    ];
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&body);
    let mut crc = Crc::new();
    crc.update(text);
    out.extend_from_slice(&crc.sum().to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out
}

// --- The reading rule, as the SDK reads it ----------------------------------------------------------------

#[test]
fn every_shared_case_reads_as_the_sdk_reads_it() {
    let document = cases();
    assert_eq!(document["cut_line"].as_str().unwrap().as_bytes(), CUT_LINE);
    let all = document["cases"].as_array().unwrap();
    assert!(all.len() >= 27, "{}", all.len());
    for case in all {
        let data = b64(case["bytes"].as_str().unwrap());
        let most = case["most"].as_u64().unwrap() as usize;
        for (mode, whole) in [("live", false), ("whole", true)] {
            let want = &case[mode];
            let mut file = std::io::Cursor::new(data.clone());
            let got = read_members(&mut file, 0, data.len() as u64, None, None, whole, most).unwrap();
            let name = format!("{} ({mode})", case["name"]);
            assert!(
                got.data == b64(want["text"].as_str().unwrap()),
                "{name}: the text differs"
            );
            assert_eq!(got.end, want["end"].as_u64().unwrap(), "{name}");
            assert_eq!(got.cut, want["cut"].as_u64().unwrap(), "{name}");
            assert_eq!(got.members, want["members"].as_u64().unwrap(), "{name}");
            assert_eq!(got.waiting, want["waiting"].as_bool().unwrap(), "{name}");
        }
    }
}

#[test]
fn a_member_written_here_is_read_by_the_rule_and_every_cut_of_it_waits() {
    let text = lines("gz-unit", 0..40);
    let one = member(text.as_bytes());
    for cut in 0..one.len() {
        let mut file = std::io::Cursor::new(one[..cut].to_vec());
        let got = read_members(&mut file, 0, cut as u64, None, None, false, MEMBER_MOST_BYTES).unwrap();
        assert_eq!((got.end, got.members, got.waiting), (0, 0, cut > 0), "cut at {cut}");
        // A new session's member after the cut one: one cut line, then its lines.
        let mut joined = one[..cut].to_vec();
        joined.extend_from_slice(&one);
        let mut file = std::io::Cursor::new(joined.clone());
        let got = read_members(&mut file, 0, joined.len() as u64, None, None, false, MEMBER_MOST_BYTES).unwrap();
        let mut want = if cut > 0 { CUT_LINE.to_vec() } else { Vec::new() };
        want.extend_from_slice(text.as_bytes());
        assert_eq!(got.end, joined.len() as u64, "cut at {cut}");
        assert!(
            got.data == want,
            "cut at {cut}: {} bytes read, {} wanted",
            got.data.len(),
            want.len()
        );
    }
}

// --- The folder reader on a gzip file ---------------------------------------------------------------------

fn records_line(run_id: &str, attempt: i64, step: i64) -> String {
    format!(
        "{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":0,\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"grad_norm\":{}}}\n",
        0.25 + step as f64 / 7.0
    )
}

fn lines(run_id: &str, steps: std::ops::Range<i64>) -> String {
    steps.map(|step| records_line(run_id, 1, step)).collect()
}

fn append(path: &Path, bytes: &[u8]) {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
}

fn ingest_on(store: &Path) -> Arc<Ingest> {
    std::fs::create_dir_all(store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(store).unwrap();
    Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_steps: 7,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        },
    )
}

fn read_config() -> ReadConfig {
    ReadConfig {
        batch_lines: 5,
        batch_bytes: 1024 * 1024,
        max_line_bytes: 64 * 1024 * 1024,
        poll: Duration::ZERO,
        verify_interval: Duration::from_secs(30),
        stamp: tensorquill_server::folder::file_stamp,
    }
}

fn follower(folder: &Path, file: &str, ingest: Arc<Ingest>, store: &Path) -> Follower<Fr4Sink, OffsetStore> {
    let name = records_name(file).unwrap();
    Follower::new(
        RankKey {
            run_id: name.run_id.clone(),
            rank: 0,
        },
        name,
        folder.to_path_buf(),
        Arc::new(Fr4Sink::new(ingest)),
        Arc::new(OffsetStore::local(store).unwrap()),
        Shared::new(1, u32::MAX as usize, 4),
        read_config(),
        Progress::default(),
        None,
    )
}

async fn catch_up(f: &mut Follower<Fr4Sink, OffsetStore>) -> Step {
    for _ in 0..10_000 {
        match f.pass().await.unwrap() {
            Step::Read(_) => continue,
            other => return other,
        }
    }
    panic!("never caught up");
}

/// Every stored row of the run as JSON text, sorted: each column's value, so two stores compare row for row.
fn stored_rows(store: &Path, run_id: &str) -> Vec<String> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                found.push(path);
            }
        }
    }
    let mut parts = Vec::new();
    walk(&store.join("runs").join(run_id), &mut parts);
    let mut rows = Vec::new();
    for part in parts {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&part).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let mut writer = arrow::json::ArrayWriter::new(Vec::new());
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
            let values: Vec<Value> = serde_json::from_slice(&writer.into_inner()).unwrap();
            rows.extend(values.into_iter().map(|row| row.to_string()));
        }
    }
    rows.sort();
    rows
}

fn steps_stored(store: &Path, run_id: &str) -> Vec<i64> {
    let mut steps: Vec<i64> = stored_rows(store, run_id)
        .iter()
        .map(|row| serde_json::from_str::<Value>(row).unwrap()["step"].as_i64().unwrap())
        .collect();
    steps.sort();
    steps
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gzip_file_stores_the_rows_its_plain_twin_stores_with_members_off_the_batches() {
    let dir = tempfile::tempdir().unwrap();
    let (plain_dir, gz_dir) = (dir.path().join("plain"), dir.path().join("gz"));
    std::fs::create_dir_all(&plain_dir).unwrap();
    std::fs::create_dir_all(&gz_dir).unwrap();
    let text = lines("gz-eq", 0..53);
    std::fs::write(plain_dir.join("gz-eq.rank0.jsonl"), &text).unwrap();
    // Members of 3, 1, 11, 7, ... lines: never on the reader's batches of 5.
    let all: Vec<&str> = text.split_inclusive('\n').collect();
    let (mut at, mut sizes) = (0usize, [3usize, 1, 11, 7, 2, 13].iter().cycle());
    let mut members = Vec::new();
    while at < all.len() {
        let n = (*sizes.next().unwrap()).min(all.len() - at);
        members.extend(member(all[at..at + n].concat().as_bytes()));
        at += n;
    }
    std::fs::write(gz_dir.join("gz-eq.rank0.jsonl.gz"), &members).unwrap();
    let mut stores = Vec::new();
    for (folder, file) in [(&plain_dir, "gz-eq.rank0.jsonl"), (&gz_dir, "gz-eq.rank0.jsonl.gz")] {
        let store = dir.path().join(format!("store-{file}"));
        let ingest = ingest_on(&store);
        let mut f = follower(folder, file, ingest.clone(), &store);
        assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
        assert_eq!(f.read_to(), std::fs::metadata(folder.join(file)).unwrap().len());
        to_the_end(&mut f, &folder.join(file)).await;
        stores.push(store);
    }
    let (plain, gz) = (stored_rows(&stores[0], "gz-eq"), stored_rows(&stores[1], "gz-eq"));
    assert_eq!(plain.len(), 53);
    // Since lane S2 (Dec 2026) each row also carries its place in its file, which is the form's own (a plain line's
    // byte range, a gzip member's range and the line's index in it): the rows, their hashes among them, are the
    // same but for the place.
    let without_place = |rows: Vec<String>| -> Vec<String> {
        let mut rows: Vec<String> = rows
            .iter()
            .map(|row| {
                let mut row: Value = serde_json::from_str(row).unwrap();
                for key in ["source_start", "source_end", "source_line", "source_lines"] {
                    row.as_object_mut().unwrap().remove(key);
                }
                row.to_string()
            })
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(without_place(plain), without_place(gz));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_member_being_written_waits_and_a_cut_one_is_one_line_skipped_after_a_new_session() {
    let dir = tempfile::tempdir().unwrap();
    let (folder, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("gz-cut.rank0.jsonl.gz");
    let (first, second, third) = (
        member(lines("gz-cut", 0..4).as_bytes()),
        member(lines("gz-cut", 4..9).as_bytes()),
        member(lines("gz-cut", 9..12).as_bytes()),
    );
    append(&path, &first);
    append(&path, &second[..second.len() / 2]);
    let ingest = ingest_on(&store);
    let mut f = follower(&folder, "gz-cut.rank0.jsonl.gz", ingest.clone(), &store);
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(
        f.read_to(),
        first.len() as u64,
        "the offset waits at the member not complete"
    );
    // A new session appends after the cut member: it is passed over as one line skipped.
    append(&path, &third);
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(f.read_to(), std::fs::metadata(&path).unwrap().len());
    to_the_end(&mut f, &path).await;
    assert_eq!(steps_stored(&store, "gz-cut"), [0, 1, 2, 3, 9, 10, 11]);
    let saved = OffsetStore::local(&store)
        .unwrap()
        .read("gz-cut.rank0.jsonl.gz")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(saved.offset, std::fs::metadata(&path).unwrap().len());
    assert_eq!(saved.lines_skipped, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_resumes_at_the_saved_member_start() {
    let dir = tempfile::tempdir().unwrap();
    let (folder, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("gz-re.rank0.jsonl.gz");
    for range in [0..6, 6..9, 9..20] {
        append(&path, &member(lines("gz-re", range).as_bytes()));
    }
    let saved_at = {
        let ingest = ingest_on(&store);
        let mut f = follower(&folder, "gz-re.rank0.jsonl.gz", ingest.clone(), &store);
        catch_up(&mut f).await;
        to_the_end(&mut f, &path).await;
        f.stored_offset().unwrap()
    };
    assert_eq!(saved_at, std::fs::metadata(&path).unwrap().len());
    std::fs::remove_file(path.with_file_name("gz-re.rank0.end.json")).unwrap();
    append(&path, &member(lines("gz-re", 20..25).as_bytes()));
    let ingest = ingest_on(&store);
    let mut f = follower(&folder, "gz-re.rank0.jsonl.gz", ingest.clone(), &store);
    // The first pass starts from the saved offset: the bytes before it match, so nothing is read again.
    let first = f.pass().await.unwrap();
    assert_eq!(first, Step::Read(std::fs::metadata(&path).unwrap().len() - saved_at));
    catch_up(&mut f).await;
    to_the_end(&mut f, &path).await;
    assert_eq!(steps_stored(&store, "gz-re"), (0..25).collect::<Vec<_>>());
}

#[test]
fn a_rank_in_both_forms_is_read_from_the_plain_file_and_the_other_listed() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("both.rank0.jsonl"), lines("both", 0..2)).unwrap();
    std::fs::write(
        dir.path().join("both.rank0.jsonl.gz"),
        member(lines("both", 0..2).as_bytes()),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("only.rank3.jsonl.gz"),
        member(lines("only", 0..2).as_bytes()),
    )
    .unwrap();
    let listing = list(dir.path()).unwrap();
    let files: Vec<&str> = listing.ranks.values().map(|name| name.file.as_str()).collect();
    assert_eq!(files, ["both.rank0.jsonl", "only.rank3.jsonl.gz"]);
    assert_eq!(listing.listed.len(), 1);
    assert_eq!(listing.listed[0].file, "both.rank0.jsonl.gz");
    assert!(
        listing.listed[0].reason.contains("both.rank0.jsonl is read"),
        "{}",
        listing.listed[0].reason
    );
    let gz = records_name("only.rank3.jsonl.gz").unwrap();
    assert_eq!(
        (gz.run_id.as_str(), gz.rank, gz.stem()),
        ("only", 3, "only.rank3".to_string())
    );
    assert!(gz.is_gzip());
}

#[test]
fn the_converter_takes_a_member_s_text_as_it_takes_the_plain_lines() {
    let text = lines("gz-conv", 0..30);
    let joined: Vec<u8> = [
        member(lines("gz-conv", 0..17).as_bytes()),
        member(lines("gz-conv", 17..30).as_bytes()),
    ]
    .concat();
    let mut file = std::io::Cursor::new(joined.clone());
    let read = read_members(&mut file, 0, joined.len() as u64, None, None, true, MEMBER_MOST_BYTES).unwrap();
    assert_eq!(read.data, text.as_bytes());
    let plain = convert_chunk(text.as_bytes(), "gz-conv", usize::MAX, text.len()).unwrap();
    let gz = convert_chunk(&read.data, "gz-conv", usize::MAX, read.data.len()).unwrap();
    assert_eq!(plain.converted.batch, gz.converted.batch);
    let steps = plain.converted.batch.column_by_name("step").unwrap();
    assert_eq!(steps.as_any().downcast_ref::<Int64Array>().unwrap().len(), 30);
}

// --- Bytes that send no row, through real ingest ---------------------------------------------------------------------

/// A line past the cap and a member of no text send no row: the follower passes over them on a batch of no row that
/// skips each of their units whole (metadata version 3, as the SDK's sender names a unit with no row), and real ingest
/// takes it, so the offset moves past them. In both forms, the steps around them are stored, the line is left out and
/// counted, and the offset is saved at the file's end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bytes_that_send_no_row_are_passed_over_on_a_batch_ingest_takes_in_both_forms() {
    let long = format!(
        "{{\"schema_version\":1,\"run_id\":\"pass\",\"rank\":0,\"attempt\":1,\"step\":2,\"ts\":1.5,\"pad\":\"{}\"}}\n",
        "x".repeat(4096)
    );
    for file in ["pass.rank0.jsonl", "pass.rank0.jsonl.gz"] {
        let dir = tempfile::tempdir().unwrap();
        let (records, store) = (dir.path().join("records"), dir.path().join("store"));
        std::fs::create_dir_all(&records).unwrap();
        let path = records.join(file);
        if file.ends_with(".gz") {
            append(&path, &member(lines("pass", 0..2).as_bytes()));
            append(&path, &member(long.as_bytes()));
            append(&path, &member(b""));
            append(&path, &member(lines("pass", 3..5).as_bytes()));
        } else {
            append(
                &path,
                format!("{}{long}{}", lines("pass", 0..2), lines("pass", 3..5)).as_bytes(),
            );
        }
        let ingest = ingest_on(&store);
        let mut f = Follower::new(
            RankKey {
                run_id: "pass".into(),
                rank: 0,
            },
            records_name(file).unwrap(),
            records.clone(),
            Arc::new(Fr4Sink::new(ingest.clone())),
            Arc::new(OffsetStore::local(&store).unwrap()),
            Shared::new(1, u32::MAX as usize, 4),
            ReadConfig {
                batch_lines: 1,
                batch_bytes: 1024,
                max_line_bytes: 1024,
                ..read_config()
            },
            Progress::default(),
            None,
        );
        to_the_end(&mut f, &path).await;
        let saved = OffsetStore::local(&store).unwrap().read(file).await.unwrap().unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        assert_eq!((saved.offset, saved.lines_left_out), (size, 1), "{file}");
        assert_eq!(steps_stored(&store, "pass"), [0, 1, 3, 4], "{file}");
    }
}

// --- A typed refusal inside a gzip batch ------------------------------------------------------------------

/// A sink that refuses, with a typed refusal (`SinkError::Refused`: these rows would be refused again unchanged),
/// every put that holds a refused step, and keeps every other put's steps; it acknowledges each put at once.
#[derive(Default)]
struct Refusing {
    refused: Vec<i64>,
    taken: Arc<std::sync::Mutex<Vec<i64>>>,
    counted: Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
}

struct RefusingRows {
    refused: Vec<i64>,
    taken: Arc<std::sync::Mutex<Vec<i64>>>,
    acknowledged: Option<u64>,
}

impl RankRows for RefusingRows {
    async fn put(&mut self, batch: arrow::record_batch::RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let steps = batch.column_by_name("step").unwrap();
        let steps: Vec<i64> = steps.as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec();
        if steps.iter().any(|step| self.refused.contains(step)) {
            return Err(SinkError::Refused(
                "InvalidArgument: a row this sink does not take".to_string(),
            ));
        }
        self.taken.lock().unwrap().extend(steps);
        self.acknowledged = metadata["end_byte_offset"].as_u64();
        Ok(())
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        Ok(self.acknowledged)
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        Ok(self.acknowledged)
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        Ok(self.acknowledged)
    }
}

impl FolderSink for Refusing {
    type Rows = RefusingRows;

    async fn rows(&self, _key: &RankKey) -> Result<RefusingRows, SinkError> {
        Ok(RefusingRows {
            refused: self.refused.clone(),
            taken: self.taken.clone(),
            acknowledged: None,
        })
    }

    async fn beat(&self, _key: &RankKey, _bytes: &[u8]) -> Result<bool, String> {
        Ok(true)
    }

    async fn end(&self, _key: &RankKey, end: Option<&Value>, _attempt: Option<i64>) -> Result<bool, String> {
        Ok(end.is_some())
    }

    async fn liveness(&self, _key: &RankKey, _not_checked: Option<&str>) {}

    async fn lines_counted(&self, _key: &RankKey, skipped: u64, left_out: u64) {
        self.counted.lock().unwrap().push((skipped, left_out));
    }

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}

#[derive(Default)]
struct NoOffsets;

impl Offsets for NoOffsets {
    async fn read(&self, _records_file: &str) -> Result<Option<tensorquill_server::folder::offset::Saved>, String> {
        Ok(None)
    }

    async fn write(&self, _saved: &tensorquill_server::folder::offset::Saved) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn a_line_refused_alone_inside_a_member_is_left_out_and_the_rest_taken() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gz-ref.rank0.jsonl.gz");
    append(&path, &member(lines("gz-ref", 0..6).as_bytes()));
    append(&path, &member(lines("gz-ref", 6..9).as_bytes()));
    let sink = Arc::new(Refusing {
        refused: vec![4],
        ..Refusing::default()
    });
    let name = records_name("gz-ref.rank0.jsonl.gz").unwrap();
    let mut f = Follower::new(
        RankKey {
            run_id: "gz-ref".into(),
            rank: 0,
        },
        name,
        dir.path().to_path_buf(),
        sink.clone(),
        Arc::new(NoOffsets),
        Shared::new(1, u32::MAX as usize, 4),
        read_config(),
        Progress::default(),
        None,
    );
    for _ in 0..100 {
        if f.pass().await.unwrap() == Step::CaughtUp {
            break;
        }
    }
    assert_eq!(f.read_to(), std::fs::metadata(&path).unwrap().len());
    let mut taken = sink.taken.lock().unwrap().clone();
    taken.sort();
    assert_eq!(taken, [0, 1, 2, 3, 5, 6, 7, 8]);
    assert_eq!(sink.counted.lock().unwrap().last().copied(), Some((0, 1)));
}

// --- A per-line pass given up after a timed flush ---------------------------------------------------------------

/// What [`Fencing`] holds for one rank: the rows taken and not yet stored, the rows stored, each connection's highest
/// claim and the offset acknowledged to it (the highest claim it had made when a flush stored its rows, as ingest's
/// `FolderRows` acknowledges), and the offsets the follower saved, each checked against what is stored.
#[derive(Default)]
struct FenceState {
    buffered: Vec<i64>,
    stored: std::collections::BTreeSet<i64>,
    claims: std::collections::HashMap<u64, u64>,
    acked: std::collections::HashMap<u64, u64>,
    connections: u64,
    /// A batch of more than one row holding this step is refused once, with a typed refusal: the members go line
    /// by line.
    refuse_once: Option<i64>,
    /// When the one-row batch of this step is taken: a timed flush, then the next conversion fails (the stop set with
    /// the only conversion permit held), which gives the per-line pass up through the `?` on `convert`.
    flush_at: Option<i64>,
    held: Option<tokio::sync::OwnedSemaphorePermit>,
    /// Each member's end and the steps of its lines.
    members: Vec<(u64, Vec<i64>)>,
    saved: Option<tensorquill_server::folder::offset::Saved>,
    /// Offsets saved past a row not stored.
    violations: Vec<String>,
}

impl FenceState {
    /// A flush: every row taken is stored, and each connection is acknowledged the highest claim it has made.
    fn store_all(&mut self) {
        self.stored.extend(self.buffered.drain(..));
        let claims: Vec<(u64, u64)> = self.claims.iter().map(|(id, claim)| (*id, *claim)).collect();
        self.acked.extend(claims);
    }
}

/// A sink that holds rows until a flush stores them, as ingest does, and acknowledges each connection (each
/// `rows()`) on its own; see [`FenceState`].
struct Fencing {
    state: Arc<std::sync::Mutex<FenceState>>,
    stop: Arc<tokio::sync::watch::Sender<bool>>,
    conversion: Arc<tokio::sync::Semaphore>,
}

struct FencingRows {
    id: u64,
    state: Arc<std::sync::Mutex<FenceState>>,
    stop: Arc<tokio::sync::watch::Sender<bool>>,
    conversion: Arc<tokio::sync::Semaphore>,
}

impl RankRows for FencingRows {
    async fn put(&mut self, batch: arrow::record_batch::RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let steps: Vec<i64> = batch
            .column_by_name("step")
            .and_then(|steps| steps.as_any().downcast_ref::<Int64Array>())
            .map(|steps| steps.values().to_vec())
            .unwrap_or_default();
        let mut state = self.state.lock().unwrap();
        if steps.len() > 1 && state.refuse_once.is_some_and(|step| steps.contains(&step)) {
            state.refuse_once = None;
            return Err(SinkError::Refused(
                "InvalidArgument: a row this sink does not take".to_string(),
            ));
        }
        state.buffered.extend(&steps);
        let end = metadata["end_byte_offset"].as_u64().unwrap();
        let claim = state.claims.entry(self.id).or_default();
        *claim = (*claim).max(end);
        if steps.len() == 1 && state.flush_at == Some(steps[0]) {
            state.flush_at = None;
            state.store_all();
            state.held = Some(self.conversion.clone().try_acquire_owned().unwrap());
            self.stop.send_replace(true);
        }
        Ok(())
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        Ok(self.state.lock().unwrap().acked.get(&self.id).copied())
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        let mut state = self.state.lock().unwrap();
        state.store_all();
        Ok(state.acked.get(&self.id).copied())
    }

    async fn close(mut self) -> Result<Option<u64>, SinkError> {
        self.flush().await
    }
}

impl FolderSink for Fencing {
    type Rows = FencingRows;

    async fn rows(&self, _key: &RankKey) -> Result<FencingRows, SinkError> {
        let mut state = self.state.lock().unwrap();
        state.connections += 1;
        Ok(FencingRows {
            id: state.connections,
            state: self.state.clone(),
            stop: self.stop.clone(),
            conversion: self.conversion.clone(),
        })
    }

    async fn beat(&self, _key: &RankKey, _bytes: &[u8]) -> Result<bool, String> {
        Ok(true)
    }

    async fn end(&self, _key: &RankKey, end: Option<&Value>, _attempt: Option<i64>) -> Result<bool, String> {
        Ok(end.is_some())
    }

    async fn liveness(&self, _key: &RankKey, _not_checked: Option<&str>) {}

    async fn lines_counted(&self, _key: &RankKey, _skipped: u64, _left_out: u64) {}

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}

/// The follower's offsets, each one written checked: every row of the members before it must be stored.
struct CheckedOffsets(Arc<std::sync::Mutex<FenceState>>);

impl Offsets for CheckedOffsets {
    async fn read(&self, _records_file: &str) -> Result<Option<tensorquill_server::folder::offset::Saved>, String> {
        Ok(self.0.lock().unwrap().saved.clone())
    }

    async fn write(&self, saved: &tensorquill_server::folder::offset::Saved) -> Result<(), String> {
        let mut state = self.0.lock().unwrap();
        let missing: Vec<i64> = state
            .members
            .iter()
            .filter(|(end, _)| *end <= saved.offset)
            .flat_map(|(_, steps)| steps.iter().copied())
            .filter(|step| !state.stored.contains(step))
            .collect();
        if !missing.is_empty() {
            let line = format!("offset {} saved with steps {missing:?} not stored", saved.offset);
            state.violations.push(line);
        }
        state.saved = Some(saved.clone());
        Ok(())
    }
}

/// The saved offset after a per-line pass given up (the case of the design of Dec 6, 2026, "Checked against other
/// systems", found by reading): the members' batch is refused, so their lines go one at a time; a timed flush
/// acknowledges the last line taken, in the last member; the pass is given up through the `?` on `convert` (here the
/// stop, set while the only conversion permit is held, so the conversion cannot win the race); the next pass reads the
/// members again on the same connection and its batch is taken, only held. No offset may be saved past a row that is
/// not stored: the acknowledgement of the pass given up covers none of the rows sent after it.
#[tokio::test]
async fn a_per_line_pass_given_up_after_a_timed_flush_saves_no_offset_past_rows_not_stored() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gz-fence.rank0.jsonl.gz");
    let first = member(lines("gz-fence", 0..5).as_bytes());
    let second = member(lines("gz-fence", 5..10).as_bytes());
    append(&path, &first);
    append(&path, &second);
    let size = (first.len() + second.len()) as u64;
    let state = Arc::new(std::sync::Mutex::new(FenceState {
        refuse_once: Some(2),
        flush_at: Some(7),
        members: vec![(first.len() as u64, (0..5).collect()), (size, (5..10).collect())],
        ..FenceState::default()
    }));
    let (stop, stopped) = tokio::sync::watch::channel(false);
    let stop = Arc::new(stop);
    let shared = Shared::new(1, u32::MAX as usize, 4);
    let progress = Progress::default();
    let sink = Arc::new(Fencing {
        state: state.clone(),
        stop: stop.clone(),
        conversion: shared.conversion.clone(),
    });
    let mut f = Follower::new(
        RankKey {
            run_id: "gz-fence".into(),
            rank: 0,
        },
        records_name("gz-fence.rank0.jsonl.gz").unwrap(),
        dir.path().to_path_buf(),
        sink,
        Arc::new(CheckedOffsets(state.clone())),
        shared,
        ReadConfig {
            batch_lines: 500,
            ..read_config()
        },
        progress.clone(),
        None,
    )
    .with_stop(stopped);
    let mut gave_up = 0;
    for _ in 0..400 {
        match f.pass().await {
            Err(_) => {
                gave_up += 1;
                // A stop gives the rows up and says so, and waits for nothing (Dec 6, 2026: until then it read
                // "waits: ingest refuses rows").
                let problem = progress.snapshot().ranks[0].problem.clone().unwrap_or_default();
                assert!(problem.starts_with("the reader is stopping"), "{problem}");
                assert!(!f.has_stream());
                state.lock().unwrap().held = None;
                stop.send_replace(false);
            }
            Ok(Step::CaughtUp) if f.read_to() == size => break,
            Ok(Step::Read(_)) => {}
            Ok(_) => tokio::time::sleep(Duration::from_millis(25)).await,
        }
    }
    assert_eq!(gave_up, 1, "the per-line pass was given up once");
    assert_eq!(f.read_to(), size);
    // Everything held is stored now: the offset moves to the end.
    state.lock().unwrap().store_all();
    f.take_acks().await;
    let state = state.lock().unwrap();
    assert_eq!(state.violations, Vec::<String>::new());
    assert_eq!(state.stored, (0..10).collect());
    assert_eq!(state.saved.as_ref().map(|saved| saved.offset), Some(size));
}

// --- Round 2: a rank whose file gains a twin while it is followed ---------------------------------------------

fn ingest_timed(store: &Path) -> Arc<Ingest> {
    std::fs::create_dir_all(store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(store).unwrap();
    Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_steps: 10_000,
            flush_interval: Duration::from_millis(200),
            ..IngestConfig::default()
        },
    )
}

async fn wait_for(what: impl Fn() -> bool, within: Duration) -> bool {
    let deadline = std::time::Instant::now() + within;
    while std::time::Instant::now() < deadline {
        if what() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    what()
}

/// The folder reader run in this process on `records`, polling every 50 ms, into real ingest on `store`; stopped
/// by the sender returned.
fn reader(
    records: &Path,
    ingest: &Arc<Ingest>,
    store: &Path,
    progress: &Progress,
) -> (
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<Result<tensorquill_server::folder::Stopped<Fr4Sink>, String>>,
) {
    let mut config = FolderConfig::new(records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(2);
    config.filesystem = Some(FsKind::Local);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        config,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    (stop, task)
}

fn listed_reason(progress: &Progress, file: &str) -> Option<String> {
    progress
        .snapshot()
        .listed
        .iter()
        .find(|listed| listed.file == file)
        .map(|listed| listed.reason.clone())
}

/// The review's sequence (round 2): a rank's file is followed; its twin in the other form appears; the followed file
/// grows. The followed file stays the one read until the server stops, its new rows stored at the usual interval, and
/// the twin is listed as not read, with the file read, and with "until the server is restarted" where a restart would
/// read the other file (the gzip file followed, the plain twin beside it) and without it where it would not (the
/// plain file followed); after a restart the plain file is read, as at any start, with no word of a restart however
/// many listings pass, and no step is stored twice. Both orders.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_twin_that_appears_beside_a_followed_file_waits_for_a_restart_and_the_followed_file_is_still_stored() {
    for gzip_first in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let (records, store) = (dir.path().join("records"), dir.path().join("store"));
        std::fs::create_dir_all(&records).unwrap();
        let (gz, plain) = (records.join("tw.rank0.jsonl.gz"), records.join("tw.rank0.jsonl"));
        let (first, twin) = if gzip_first { (&gz, &plain) } else { (&plain, &gz) };
        let grow = |path: &Path, steps: std::ops::Range<i64>| {
            if path == gz.as_path() {
                append(path, &member(lines("tw", steps).as_bytes()));
            } else {
                append(path, lines("tw", steps).as_bytes());
            }
        };
        grow(first, 0..10);
        let ingest = ingest_timed(&store);
        let flusher = ingest.spawn_flusher();
        let progress = Progress::default();
        let (stop, task) = reader(&records, &ingest, &store, &progress);
        assert!(wait_for(|| steps_stored(&store, "tw").len() == 10, Duration::from_secs(30)).await);
        // The twin appears (`gunzip -k`, or a resumed job of another SDK), then the followed file grows.
        grow(twin, 0..10);
        tokio::time::sleep(Duration::from_millis(300)).await;
        grow(first, 10..15);
        let started = std::time::Instant::now();
        let all = || steps_stored(&store, "tw") == (0..15).collect::<Vec<_>>();
        assert!(wait_for(all, Duration::from_secs(10)).await, "gzip first: {gzip_first}");
        eprintln!(
            "gzip first {gzip_first}: the followed file's new rows stored {:.2} s after its growth",
            started.elapsed().as_secs_f64()
        );
        let (first_name, twin_name) = (
            first.file_name().unwrap().to_str().unwrap(),
            twin.file_name().unwrap().to_str().unwrap(),
        );
        let reason = listed_reason(&progress, twin_name).expect("the twin is listed");
        assert!(
            reason.contains(&format!("{first_name} is read"))
                && reason.contains("until the server is restarted") == gzip_first,
            "{reason}"
        );
        assert!(listed_reason(&progress, first_name).is_none());
        stop.send(()).unwrap();
        drop(task.await.unwrap().unwrap());
        ingest.stop([flusher]).await.unwrap();
        // A restart: the plain file is read, whichever came first, and nothing is stored twice.
        let ingest = ingest_timed(&store);
        let flusher = ingest.spawn_flusher();
        let progress = Progress::default();
        let (stop, task) = reader(&records, &ingest, &store, &progress);
        let plain_read = || {
            progress
                .snapshot()
                .ranks
                .iter()
                .any(|rank| rank.file == "tw.rank0.jsonl" && rank.caught_up)
        };
        assert!(
            wait_for(plain_read, Duration::from_secs(30)).await,
            "gzip first: {gzip_first}"
        );
        // Several listings later (one every 50 ms here), with the plain file now the one followed.
        tokio::time::sleep(Duration::from_millis(400)).await;
        let reason = listed_reason(&progress, "tw.rank0.jsonl.gz").expect("the gzip twin is listed");
        assert!(
            reason.contains("tw.rank0.jsonl is read") && !reason.contains("restarted"),
            "{reason}"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
        stop.send(()).unwrap();
        drop(task.await.unwrap().unwrap());
        ingest.stop([flusher]).await.unwrap();
        assert_eq!(steps_stored(&store, "tw"), (0..15).collect::<Vec<_>>());
    }
}

// --- Round 2: a typed refusal from real ingest, counted against the plain form --------------------------------

/// Fr4Sink whose rows send a batch that holds one of the given steps with its `step` column as text: real ingest then
/// refuses the batch with its typed refusal (`tensorquill-refused: rows`, column `step`) and counts it under
/// `refused_batches`, as it does a stream's batch of that column's wrong type. (A negative step is refused typed too,
/// but names no column, so ingest counts no refused batch for it.)
struct Negating {
    inner: Fr4Sink,
    steps: Vec<i64>,
}

struct NegatingRows {
    inner: Fr4Rows,
    steps: Vec<i64>,
}

impl RankRows for NegatingRows {
    async fn put(&mut self, batch: arrow::record_batch::RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let at = batch.schema().index_of("step").unwrap();
        let steps = batch.column(at).as_any().downcast_ref::<Int64Array>().unwrap();
        if !steps.iter().flatten().any(|step| self.steps.contains(&step)) {
            return self.inner.put(batch, metadata).await;
        }
        let text: arrow::array::StringArray = steps.iter().map(|step| step.map(|step| step.to_string())).collect();
        let mut fields: Vec<arrow::datatypes::Field> = batch
            .schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        fields[at] = arrow::datatypes::Field::new("step", arrow::datatypes::DataType::Utf8, true);
        let mut columns = batch.columns().to_vec();
        columns[at] = Arc::new(text);
        let schema = Arc::new(arrow::datatypes::Schema::new(fields));
        let batch = arrow::record_batch::RecordBatch::try_new(schema, columns).unwrap();
        self.inner.put(batch, metadata).await
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.acknowledged()
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.flush().await
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.inner.close().await
    }
}

impl FolderSink for Negating {
    type Rows = NegatingRows;

    async fn rows(&self, key: &RankKey) -> Result<NegatingRows, SinkError> {
        Ok(NegatingRows {
            inner: self.inner.rows(key).await?,
            steps: self.steps.clone(),
        })
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.inner.beat(key, bytes).await
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// The members of a refused span none of whose lines is taken at the end are claimed on a batch of no row that skips
/// each whole, through real ingest: a member of no text, a member of one line past the cap, and the last member,
/// whose last line is refused (its rows are then new ones, which must hold a claim of the members' end). Without that
/// claim the offset stays short of the members' end, since the new rows hold no claim an acknowledgement could cover.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn members_with_no_line_taken_last_are_claimed_and_the_offset_reaches_the_members_end() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("last.rank0.jsonl.gz");
    let long = format!(
        "{{\"schema_version\":1,\"run_id\":\"last\",\"rank\":0,\"attempt\":1,\"step\":50,\"ts\":1.5,\"pad\":\"{}\"}}\n",
        "x".repeat(4096)
    );
    append(&path, &member(lines("last", 0..10).as_bytes()));
    append(&path, &member(b""));
    append(&path, &member(long.as_bytes()));
    append(&path, &member(lines("last", 10..14).as_bytes()));
    let ingest = ingest_on(&store);
    let mut f = Follower::new(
        RankKey {
            run_id: "last".into(),
            rank: 0,
        },
        records_name("last.rank0.jsonl.gz").unwrap(),
        records.clone(),
        Arc::new(Negating {
            inner: Fr4Sink::new(ingest.clone()),
            steps: vec![13],
        }),
        Arc::new(OffsetStore::local(&store).unwrap()),
        Shared::new(1, u32::MAX as usize, 4),
        ReadConfig {
            batch_lines: 500,
            max_line_bytes: 1024,
            ..read_config()
        },
        Progress::default(),
        None,
    );
    for _ in 0..100 {
        if f.pass().await.unwrap() == Step::CaughtUp {
            break;
        }
    }
    let size = std::fs::metadata(&path).unwrap().len();
    assert_eq!(f.read_to(), size);
    let saved = OffsetStore::local(&store)
        .unwrap()
        .read("last.rank0.jsonl.gz")
        .await
        .unwrap()
        .unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size, 2));
    assert_eq!(steps_stored(&store, "last"), (0..13).collect::<Vec<i64>>());
}

/// The entries of a ledger folder, in their order.
fn ledger_entries(folder: &Path) -> Vec<Value> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    names.sort();
    names
        .iter()
        .map(|name| serde_json::from_slice(&std::fs::read(name).unwrap()).unwrap())
        .collect()
}

/// Two lines refused for one column inside one gzip member, through real ingest: the rank's `refused_batches` and
/// the follower's lines left out, against the plain form of the same lines. The lines left out and the rows stored
/// are the plain form's. `refused_batches` cannot be: it counts each batch refused, and the plain form's halving
/// sends batches the gzip form does not (7 here, on Nov 29, 2026), where the gzip form counts the members' batch and
/// each refused line once (3; before round 2 the second refused line was not counted, 2).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_refused_lines_in_one_member_are_each_counted_and_left_out_as_in_the_plain_form() {
    let mut found = Vec::new();
    for file in ["neg.rank0.jsonl", "neg.rank0.jsonl.gz"] {
        let dir = tempfile::tempdir().unwrap();
        let (records, store) = (dir.path().join("records"), dir.path().join("store"));
        std::fs::create_dir_all(&records).unwrap();
        let path = records.join(file);
        let (first, second) = (
            member(lines("neg", 0..10).as_bytes()),
            member(lines("neg", 10..14).as_bytes()),
        );
        if file.ends_with(".gz") {
            append(&path, &first);
            append(&path, &second);
        } else {
            append(&path, lines("neg", 0..14).as_bytes());
        }
        let ingest = ingest_on(&store);
        let sink = Arc::new(Negating {
            inner: Fr4Sink::new(ingest.clone()),
            steps: vec![3, 6],
        });
        let name = records_name(file).unwrap();
        let mut f = Follower::new(
            RankKey {
                run_id: "neg".into(),
                rank: 0,
            },
            name,
            records.clone(),
            sink,
            Arc::new(OffsetStore::local(&store).unwrap()),
            Shared::new(1, u32::MAX as usize, 4),
            ReadConfig {
                batch_lines: 500,
                ..read_config()
            },
            Progress::default(),
            None,
        );
        end_marker(&path);
        for _ in 0..10_000 {
            match f.pass().await.unwrap() {
                Step::Ended => break,
                Step::Read(_) => continue,
                _ => f.look_now().await,
            }
        }
        if file.ends_with(".gz") {
            // Each line put alone is placed (version 3): its receipt is in the attempt's ledger. The
            // second member, every line taken, is received whole; the first is named with its 10 lines and every one
            // of them received but the two refused, whose places are so the ledger's: line 3 and line 6 of it.
            let (m1, m2) = (first.len() as i64, (first.len() + second.len()) as i64);
            let entries = ledger_entries(&store.join("runs/neg/rank=0/attempt=1/ledger"));
            let all = |key: &str| -> Vec<Value> {
                entries
                    .iter()
                    .flat_map(|entry| match &entry[key] {
                        Value::Object(by_source) => by_source
                            .values()
                            .flat_map(|v| v.as_array().cloned().unwrap_or_default())
                            .collect(),
                        Value::Array(items) => items.clone(),
                        _ => Vec::new(),
                    })
                    .collect()
            };
            assert_eq!(all("receipts"), vec![serde_json::json!([m1, m2])]);
            assert_eq!(all("member_lines"), vec![serde_json::json!([0, m1, 10])]);
            let mut received: Vec<i64> = all("receipt_lines")
                .iter()
                .map(|line| {
                    assert_eq!((&line[0], &line[1]), (&serde_json::json!(0), &serde_json::json!(m1)));
                    line[2].as_i64().unwrap()
                })
                .collect();
            received.sort();
            assert_eq!(received, [0, 1, 2, 4, 5, 7, 8, 9]);
        }
        let status = ingest.watchdog_statuses();
        let rank = status["neg"]["ranks"][0].clone();
        found.push((
            file,
            rank["refused_batches"].as_u64().unwrap_or(0),
            rank["lines_left_out"].as_u64().unwrap_or(0),
            steps_stored(&store, "neg"),
        ));
    }
    eprintln!("refused_batches and lines_left_out, plain then gzip: {found:?}");
    let want: Vec<i64> = (0..14).filter(|step| *step != 3 && *step != 6).collect();
    for (file, _, left_out, stored) in &found {
        assert_eq!(*left_out, 2, "{file}");
        assert_eq!(stored, &want, "{file}");
    }
    assert_eq!(found[1].1, 3, "refused_batches of the gzip form: {found:?}");
    assert!(found[0].1 >= 2, "refused_batches of the plain form: {found:?}");
}

// --- Dec 6, 2026 (lane L2): version 3 only, a refused line's place in the refusal count and in the ledger ---------

/// A put as `Logging` keeps it: its rows, start, end and `skipped`, and whether it was taken.
type Put = (usize, u64, u64, Value, bool);
type Puts = Arc<std::sync::Mutex<Vec<Put>>>;

/// A sink over real ingest (`Negating`, which sends the given steps' `step` column as text, refused typed for its rows
/// by ingest) that keeps every put's `(rows, start, end, skipped)` and whether it was taken.
struct Logging {
    inner: Fr4Sink,
    steps: Vec<i64>,
    puts: Puts,
    /// The one-row put of this step fails once with an error that is no refusal (a transport that broke), which
    /// gives the rows up (`rows_failed`).
    fail_once: Arc<std::sync::Mutex<Option<i64>>>,
}

struct LoggingRows {
    inner: NegatingRows,
    puts: Puts,
    fail_once: Arc<std::sync::Mutex<Option<i64>>>,
}

impl RankRows for LoggingRows {
    async fn put(&mut self, batch: arrow::record_batch::RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let steps: Vec<i64> = batch
            .column_by_name("step")
            .and_then(|steps| steps.as_any().downcast_ref::<Int64Array>())
            .map(|steps| steps.values().to_vec())
            .unwrap_or_default();
        {
            let mut fail = self.fail_once.lock().unwrap();
            if steps.len() == 1 && *fail == Some(steps[0]) {
                *fail = None;
                return Err(SinkError::Failed("Unavailable: the transport broke".to_string()));
            }
        }
        let rows = batch.num_rows();
        let (start, end) = (
            metadata["start_byte_offset"].as_u64().unwrap(),
            metadata["end_byte_offset"].as_u64().unwrap(),
        );
        let skipped = metadata["skipped"].clone();
        let result = self.inner.put(batch, metadata).await;
        self.puts
            .lock()
            .unwrap()
            .push((rows, start, end, skipped, result.is_ok()));
        result
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.acknowledged()
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.flush().await
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.inner.close().await
    }
}

impl FolderSink for Logging {
    type Rows = LoggingRows;

    async fn rows(&self, key: &RankKey) -> Result<LoggingRows, SinkError> {
        Ok(LoggingRows {
            inner: NegatingRows {
                inner: self.inner.rows(key).await?,
                steps: self.steps.clone(),
            },
            puts: self.puts.clone(),
            fail_once: self.fail_once.clone(),
        })
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.inner.beat(key, bytes).await
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// What a file of refused lines read to its end through real ingest left.
struct Refusals {
    size: u64,
    /// The saved offset and lines left out.
    saved: (u64, u64),
    steps: Vec<i64>,
    refused_batches: u64,
    puts: Vec<Put>,
    /// The attempt's ledger: its findings, `receipt_lines` and `member_lines`, every entry's.
    findings: Vec<Value>,
    receipt_lines: Vec<Value>,
    member_lines: Vec<Value>,
}

/// `units` written to `<run>.rank0.jsonl.gz` as gzip members (`gzip`) or to `<run>.rank0.jsonl` as plain text, read
/// to its end marker by a follower of `batch_lines` over real ingest that refuses the lines of `refuse`, and the
/// one-row put of `fail_once` failing once with no refusal.
async fn refusals(
    run: &str,
    gzip: bool,
    units: &[String],
    refuse: &[i64],
    fail_once: Option<i64>,
    batch_lines: usize,
) -> Refusals {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let file = format!("{run}.rank0.jsonl{}", if gzip { ".gz" } else { "" });
    let path = records.join(&file);
    for unit in units {
        if gzip {
            append(&path, &member(unit.as_bytes()));
        } else {
            append(&path, unit.as_bytes());
        }
    }
    let ingest = ingest_on(&store);
    let puts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut f = Follower::new(
        RankKey {
            run_id: run.into(),
            rank: 0,
        },
        records_name(&file).unwrap(),
        records.clone(),
        Arc::new(Logging {
            inner: Fr4Sink::new(ingest.clone()),
            steps: refuse.to_vec(),
            puts: puts.clone(),
            fail_once: Arc::new(std::sync::Mutex::new(fail_once)),
        }),
        Arc::new(OffsetStore::local(&store).unwrap()),
        Shared::new(1, u32::MAX as usize, 4),
        ReadConfig {
            batch_lines,
            ..read_config()
        },
        Progress::default(),
        None,
    );
    end_marker(&path);
    let mut ended = false;
    for _ in 0..2_000 {
        match f.pass().await.unwrap() {
            Step::Ended => {
                ended = true;
                break;
            }
            Step::Read(_) => continue,
            Step::IngestWaits => tokio::time::sleep(Duration::from_millis(20)).await,
            _ => f.look_now().await,
        }
    }
    assert!(ended, "{run}: the rank never ended");
    let saved = OffsetStore::local(&store).unwrap().read(&file).await.unwrap().unwrap();
    let status = ingest.watchdog_statuses();
    let refused_batches = status[run]["ranks"][0]["refused_batches"].as_u64().unwrap_or(0);
    let entries = ledger_entries(&store.join(format!("runs/{run}/rank=0/attempt=1/ledger")));
    let all = |key: &str| -> Vec<Value> {
        entries
            .iter()
            .flat_map(|entry| match &entry[key] {
                Value::Object(by_source) => by_source
                    .values()
                    .flat_map(|v| v.as_array().cloned().unwrap_or_default())
                    .collect(),
                Value::Array(items) => items.clone(),
                _ => Vec::new(),
            })
            .collect()
    };
    let puts = puts.lock().unwrap().clone();
    Refusals {
        size: std::fs::metadata(&path).unwrap().len(),
        saved: (saved.offset, saved.lines_left_out),
        steps: steps_stored(&store, run),
        refused_batches,
        puts,
        findings: all("findings"),
        receipt_lines: all("receipt_lines"),
        member_lines: all("member_lines"),
    }
}

/// The places `[start, end, line]` of the findings `refused`, sorted, each checked to name the column refused and
/// to carry the line's hash and no value of it.
fn refused_places(out: &Refusals) -> Vec<[i64; 3]> {
    let mut places: Vec<[i64; 3]> = out
        .findings
        .iter()
        .filter(|finding| finding["kind"] == "refused")
        .map(|finding| {
            assert!(finding["reason"].as_str().unwrap().contains("`step`"), "{finding}");
            assert_eq!(finding["sent_sha256"].as_str().map(str::len), Some(64), "{finding}");
            assert_eq!(finding["attempt"], 1, "{finding}");
            serde_json::from_value(finding["place"].clone()).unwrap()
        })
        .collect();
    places.sort();
    places
}

/// The members' bounds `[start, end)` of a gzip file written as `units`, in order.
fn bounds(units: &[String]) -> Vec<(i64, i64)> {
    let mut at = 0i64;
    units
        .iter()
        .map(|unit| {
            let len = member(unit.as_bytes()).len() as i64;
            at += len;
            (at - len, at)
        })
        .collect()
}

/// Adjacent refused lines inside gzip members, through real ingest: every line of a member, the first, the last, the
/// last two, and a member of one line. Each refused line is counted once in `refused_batches` (by where its batch
/// begins: the members' batch, refused first, and each line put alone after it but one put again from the members'
/// first line), left out, and named in the attempt's ledger as a finding `refused` with its place; the rest is
/// stored; no put claims a position past the file's end. Before this lane each line put alone claimed a position
/// above every one before (about the members' end more each time), and three adjacent refused lines read 2 when the
/// position moved only on a put taken (the review of L1); and a refused line left no trace in the ledger.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adjacent_refused_lines_are_each_counted_once_and_named_in_the_ledger() {
    // (name, members as step ranges after a first member of steps 0 and 1, refused steps, refused_batches, the
    // refused lines as (member, line)).
    type Case = (&'static str, Vec<(i64, i64)>, Vec<i64>, u64, Vec<(usize, i64)>);
    let cases: Vec<Case> = vec![
        (
            "all",
            vec![(2, 5), (5, 7)],
            vec![2, 3, 4],
            4,
            vec![(1, 0), (1, 1), (1, 2)],
        ),
        ("first", vec![(2, 6)], vec![2], 2, vec![(1, 0)]),
        ("last", vec![(2, 6), (6, 8)], vec![5], 2, vec![(1, 3)]),
        ("lasttwo", vec![(2, 6), (6, 8)], vec![4, 5], 3, vec![(1, 2), (1, 3)]),
        ("single", vec![(2, 3), (3, 5)], vec![2], 2, vec![(1, 0)]),
    ];
    for (name, members, refuse, counted, lines_refused) in cases {
        let run = format!("adj-{name}");
        let mut units = vec![lines(&run, 0..2)];
        units.extend(members.iter().map(|(from, to)| lines(&run, *from..*to)));
        let out = refusals(&run, true, &units, &refuse, None, 500).await;
        let all: Vec<i64> = (0..members.last().unwrap().1).collect();
        let want: Vec<i64> = all.iter().copied().filter(|step| !refuse.contains(step)).collect();
        assert_eq!(out.steps, want, "{name}");
        assert_eq!(out.saved, (out.size, refuse.len() as u64), "{name}");
        assert_eq!(out.refused_batches, counted, "{name}");
        let at = bounds(&units);
        let mut want_places: Vec<[i64; 3]> = lines_refused
            .iter()
            .map(|(unit, line)| [at[*unit].0, at[*unit].1, *line])
            .collect();
        want_places.sort();
        assert_eq!(refused_places(&out), want_places, "{name}");
        assert!(
            out.puts.iter().all(|(_, _, end, _, _)| *end <= out.size),
            "{name}: {:?}",
            out.puts
        );
    }
}

/// A member whose last line put alone was refused is claimed whole by a batch of no row after its other lines were
/// stored (an overlapping claim, decided Dec 6, 2026: a unit skipped whole is no receipt and takes none back): ingest
/// takes it, the lines stored keep their receipts, the member keeps its line count, and the refused line is named.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_member_claimed_whole_after_some_of_its_lines_were_stored_keeps_their_receipts() {
    let run = "overlap";
    let units = vec![lines(run, 0..2), lines(run, 2..6)];
    let out = refusals(run, true, &units, &[5], None, 500).await;
    let at = bounds(&units);
    let (from, to) = at[1];
    // The member's whole claim, taken: a batch of no row that skips it whole.
    assert!(
        out.puts.iter().any(|(rows, start, end, skipped, taken)| *rows == 0
            && (*start, *end) == (from as u64, to as u64)
            && *skipped == serde_json::json!([[from, to]])
            && *taken),
        "{:?}",
        out.puts
    );
    let mut received: Vec<Value> = out.receipt_lines.clone();
    received.sort_by_key(|line| line[2].as_i64());
    assert_eq!(
        received,
        (0..3)
            .map(|line| serde_json::json!([from, to, line]))
            .collect::<Vec<_>>()
    );
    assert_eq!(out.member_lines, vec![serde_json::json!([from, to, 4])]);
    assert_eq!(refused_places(&out), vec![[from, to, 3]]);
    assert_eq!(out.steps, (0..5).collect::<Vec<_>>());
}

/// A batch of one line refused counts once in both forms (the review of L1: a one-line span counted 2 in the gzip
/// form, its members' batch and its line put alone each claiming their own end, and 1 in the plain form), and leaves
/// a finding `refused` at the line's place in both: the plain form's line is claimed by a batch of no row that skips
/// it whole, as the gzip form claims its member (until Dec 6, 2026 the plain line was in no batch).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_line_alone_counts_once_and_is_named_alike_in_both_forms() {
    for gzip in [false, true] {
        let run = if gzip { "one-gz" } else { "one-plain" };
        let units: Vec<String> = (0..3).map(|step| lines(run, step..step + 1)).collect();
        let out = refusals(run, gzip, &units, &[1], None, 1).await;
        assert_eq!(out.steps, [0, 2], "{run}");
        assert_eq!(out.saved, (out.size, 1), "{run}");
        assert_eq!(out.refused_batches, 1, "{run}");
        let (from, to) = if gzip {
            bounds(&units)[1]
        } else {
            let first = units[0].len() as i64;
            (first, first + units[1].len() as i64)
        };
        assert_eq!(refused_places(&out), vec![[from, to, 0]], "{run}");
        assert!(
            out.puts.iter().any(|(rows, start, end, skipped, taken)| *rows == 0
                && (*start, *end) == (from as u64, to as u64)
                && *skipped == serde_json::json!([[from, to]])
                && *taken),
            "{run}: {:?}",
            out.puts
        );
    }
}

/// A per-line pass given up after a refused line (a put that fails with no refusal: the transport broke) reads the
/// members again from the offset stored on new rows; the refused line, refused again, is not counted again, nor is the
/// members' batch (the review of L1 found 4 for these 2, each put again claiming a new end), and no position passes the
/// file's end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_line_read_again_after_its_rows_were_given_up_is_counted_once() {
    let run = "again";
    let units = vec![lines(run, 0..5), lines(run, 5..8)];
    let out = refusals(run, true, &units, &[2], Some(6), 500).await;
    assert_eq!(out.steps, [0, 1, 3, 4, 5, 6, 7]);
    assert_eq!(out.saved, (out.size, 1));
    assert_eq!(out.refused_batches, 2, "{:?}", out.puts);
    let (from, to) = bounds(&units)[0];
    assert_eq!(refused_places(&out), vec![[from, to, 2]]);
    assert!(
        out.puts.iter().all(|(_, _, end, _, _)| *end <= out.size),
        "{:?}",
        out.puts
    );
}

/// A sink that refuses, typed, every put that holds a step above 1, and keeps every put's end.
#[derive(Default)]
struct Ends {
    ends: Arc<std::sync::Mutex<Vec<u64>>>,
}

struct EndsRows {
    ends: Arc<std::sync::Mutex<Vec<u64>>>,
    acknowledged: Option<u64>,
}

impl RankRows for EndsRows {
    async fn put(&mut self, batch: arrow::record_batch::RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let end = metadata["end_byte_offset"].as_u64().unwrap();
        self.ends.lock().unwrap().push(end);
        let steps = batch.column_by_name("step").unwrap();
        let steps = steps.as_any().downcast_ref::<Int64Array>().unwrap();
        if steps.values().iter().any(|step| *step > 1) {
            return Err(SinkError::Refused(
                "InvalidArgument: a row this sink does not take".to_string(),
            ));
        }
        self.acknowledged = Some(end);
        Ok(())
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        Ok(self.acknowledged)
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        Ok(self.acknowledged)
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        Ok(self.acknowledged)
    }
}

impl FolderSink for Ends {
    type Rows = EndsRows;

    async fn rows(&self, _key: &RankKey) -> Result<EndsRows, SinkError> {
        Ok(EndsRows {
            ends: self.ends.clone(),
            acknowledged: None,
        })
    }

    async fn beat(&self, _key: &RankKey, _bytes: &[u8]) -> Result<bool, String> {
        Ok(true)
    }

    async fn end(&self, _key: &RankKey, end: Option<&Value>, _attempt: Option<i64>) -> Result<bool, String> {
        Ok(end.is_some())
    }

    async fn liveness(&self, _key: &RankKey, _not_checked: Option<&str>) {}

    async fn lines_counted(&self, _key: &RankKey, _skipped: u64, _left_out: u64) {}

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}

/// A member of 1,000 lines each refused alone: 1,000 puts of a line, none of whose positions passes the file's end
/// (the review of L1: each put alone raised every later position by about the members' end, so the last of them
/// claimed about 1,000 times the file's size).
#[tokio::test]
async fn a_thousand_lines_refused_alone_claim_no_position_past_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("many.rank0.jsonl.gz");
    append(&path, &member(lines("many", 0..2).as_bytes()));
    append(&path, &member(lines("many", 2..1_002).as_bytes()));
    let size = std::fs::metadata(&path).unwrap().len();
    let sink = Arc::new(Ends::default());
    let mut f = Follower::new(
        RankKey {
            run_id: "many".into(),
            rank: 0,
        },
        records_name("many.rank0.jsonl.gz").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        Arc::new(NoOffsets),
        Shared::new(1, u32::MAX as usize, 4),
        ReadConfig {
            batch_lines: 5_000,
            ..read_config()
        },
        Progress::default(),
        None,
    );
    for _ in 0..10 {
        if f.pass().await.unwrap() == Step::CaughtUp {
            break;
        }
    }
    assert_eq!(f.read_to(), size);
    let ends = sink.ends.lock().unwrap().clone();
    assert!(ends.len() > 1_000, "{}", ends.len());
    assert_eq!(ends.iter().max(), Some(&size));
}

/// A sink whose rows cannot be opened (`FolderSink::rows` refused: the run or the rank, never a line), counting the
/// tries.
#[derive(Default)]
struct Unopened {
    tries: Arc<std::sync::atomic::AtomicU64>,
}

impl FolderSink for Unopened {
    type Rows = EndsRows;

    async fn rows(&self, _key: &RankKey) -> Result<EndsRows, SinkError> {
        self.tries.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(SinkError::Busy("Unavailable: the rank is not taken now".to_string()))
    }

    async fn beat(&self, _key: &RankKey, _bytes: &[u8]) -> Result<bool, String> {
        Ok(true)
    }

    async fn end(&self, _key: &RankKey, end: Option<&Value>, _attempt: Option<i64>) -> Result<bool, String> {
        Ok(end.is_some())
    }

    async fn liveness(&self, _key: &RankKey, _not_checked: Option<&str>) {}

    async fn lines_counted(&self, _key: &RankKey, _skipped: u64, _left_out: u64) {}

    fn writers(&self, _key: &RankKey, _files: &[String]) {}
}

/// Rows that cannot be opened give the rows up (`rows_failed`) in every put, in both forms: the rank waits (its first
/// wait is at least half a second), so passes at once after it try nothing and say why, and nothing is left out (L1
/// left this unchecked: a revert of it failed no test).
#[tokio::test]
async fn rows_that_cannot_be_opened_make_the_rank_wait_in_both_forms() {
    for file in ["closed.rank0.jsonl", "closed.rank0.jsonl.gz"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(file);
        if file.ends_with(".gz") {
            append(&path, &member(lines("closed", 0..3).as_bytes()));
        } else {
            append(&path, lines("closed", 0..3).as_bytes());
        }
        let sink = Arc::new(Unopened::default());
        let progress = Progress::default();
        let mut f = Follower::new(
            RankKey {
                run_id: "closed".into(),
                rank: 0,
            },
            records_name(file).unwrap(),
            dir.path().to_path_buf(),
            sink.clone(),
            Arc::new(NoOffsets),
            Shared::new(1, u32::MAX as usize, 4),
            read_config(),
            progress.clone(),
            None,
        );
        let mut steps = Vec::new();
        for _ in 0..5 {
            steps.push(f.pass().await.unwrap());
        }
        assert_eq!(
            sink.tries.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "{file}: {steps:?}"
        );
        assert!(steps.iter().all(|step| *step == Step::IngestWaits), "{file}: {steps:?}");
        assert_eq!(f.read_to(), 0, "{file}");
        let problem = progress.snapshot().ranks[0].problem.clone().unwrap_or_default();
        assert!(problem.starts_with("waits: ingest refuses rows"), "{file}: {problem}");
    }
}
