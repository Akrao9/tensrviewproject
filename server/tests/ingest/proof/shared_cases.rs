//! Lane S2: the shared cases of the record proof (`sdk/tests/fixtures/record_proof/cases.json`, written by its
//! `make_cases.py` from the files' bytes, independently of any sender): records files, plain and gzip, with each
//! line's place and hash and the file's `source_id`. Fed over Flight with the stated places, hashes and skipped
//! lines, every case's records are stored and, sent again, replayed; read from a records folder by the server's own
//! folder route, the places, hashes and `source_id` it stores are the case's.

use std::path::Path;
use std::time::Duration;

use arrow::array::{Array, FixedSizeBinaryArray, Int32Array, Int64Array};
use serde_json::{json, Value};
use tensorquill_server::folder::gz::{read_members, MEMBER_MOST_BYTES};
use tensorquill_server::proof::{hex, sha256, Place};

use super::support::*;
use crate::lane_aa3_support;

fn cases() -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/record_proof/cases.json");
    let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    document["cases"].as_array().unwrap().clone()
}

fn bytes(case: &Value) -> Vec<u8> {
    from_base64(case["bytes"].as_str().unwrap())
}

/// Standard base64 (RFC 4648 section 4, with padding), decoded; no crate of the server reads it.
fn from_base64(text: &str) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let (mut bits, mut held) = (0u32, 0u32);
    for byte in text.bytes().filter(|byte| *byte != b'=') {
        let value = ALPHABET.iter().position(|letter| *letter == byte).expect("base64") as u32;
        bits = (bits << 6) | value;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
            bits &= (1 << held) - 1;
        }
    }
    out
}

fn place(item: &Value) -> Place {
    Place {
        start: item["start"].as_i64().unwrap(),
        end: item["end"].as_i64().unwrap(),
        line: item["line"].as_i64().unwrap() as i32,
        lines: item["lines"].as_i64().unwrap() as i32,
    }
}

/// The text of line `line` of the unit at `place` of the file `data`, without its newline.
fn line_text(case: &Value, data: &[u8], place: Place) -> Vec<u8> {
    let unit = if case["gzip"] == json!(true) {
        let mut file = std::io::Cursor::new(data.to_vec());
        let read = read_members(
            &mut file,
            place.start as u64,
            data.len() as u64,
            None,
            Some(1),
            false,
            MEMBER_MOST_BYTES,
        )
        .unwrap();
        assert_eq!(read.end, place.end as u64, "one member");
        read.data
    } else {
        data[place.start as usize..place.end as usize].to_vec()
    };
    let line = unit
        .split_inclusive(|byte| *byte == b'\n')
        .nth(place.line as usize)
        .unwrap();
    line.strip_suffix(b"\n").unwrap_or(line).to_vec()
}

/// The case's records as rows (with the case's places and hashes) and its skipped units as the metadata says them.
fn rows_and_skipped(case: &Value) -> (Vec<Row>, Value) {
    let data = bytes(case);
    let mut rows = Vec::new();
    let mut skipped = Vec::new();
    for item in case["places"].as_array().unwrap() {
        let place = place(item);
        let text = line_text(case, &data, place);
        // The case's hash is of the line's bytes: read here, it is the same.
        assert_eq!(hex(&sha256(&text)), item["sha256"].as_str().unwrap(), "{item}");
        if item["kind"] == json!("record") {
            let record: Value = serde_json::from_slice(&text).unwrap();
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&hex_bytes(item["sha256"].as_str().unwrap()));
            rows.push(Row {
                rec: Rec {
                    attempt: record["attempt"].as_i64().unwrap(),
                    step: record["step"].as_i64().unwrap(),
                    seq: None,
                    loss: record["loss"].as_f64().unwrap(),
                },
                hash: Some(hash),
                place: Some(place),
            });
        } else if case["gzip"] == json!(true) {
            skipped.push(json!([place.start, place.end, place.line]));
        } else {
            skipped.push(json!([place.start, place.end]));
        }
    }
    (rows, json!(skipped))
}

fn hex_bytes(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

fn case_metadata(case: &Value, skipped: Value) -> String {
    let end = bytes(case).len() as i64;
    v3_metadata(0, end, case["source_id"].as_str().unwrap(), skipped)
}

#[tokio::test]
async fn every_case_fed_with_its_places_is_stored_and_sent_again_is_replayed() {
    for case in cases() {
        let dir = tempfile::tempdir().unwrap();
        let server = lane_aa3_support::start(dir.path()).await;
        let (rows, skipped) = rows_and_skipped(&case);
        let mut put = open(&server, true).await;
        put.send_meta(batch(&rows), &case_metadata(&case, skipped.clone()))
            .await;
        let reply = put
            .reply()
            .await
            .unwrap_or_else(|status| panic!("{}: {status:?}", case["name"]));
        assert_eq!(
            verdicts(&reply),
            [rows.len() as u64, 0, 0, 0, 0, 0],
            "{}: {reply}",
            case["name"]
        );
        put.send_meta(batch(&rows), &case_metadata(&case, skipped)).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(
            verdicts(&reply),
            [0, rows.len() as u64, 0, 0, 0, 0],
            "{}: {reply}",
            case["name"]
        );
        assert!(findings(dir.path(), 1).is_empty(), "{}", case["name"]);
    }
}

/// `plain_changed_value` is `plain_five` with another value at step 2: its line is a byte longer, so step 2 has
/// another hash and steps 3 and 4 other places. Sent after `plain_five` (the same `source_id`): two replayed,
/// three conflicts.
#[tokio::test]
async fn the_changed_case_after_the_plain_one_is_three_conflicts() {
    let all = cases();
    let named = |name: &str| all.iter().find(|case| case["name"] == json!(name)).unwrap().clone();
    let (five, changed) = (named("plain_five"), named("plain_changed_value"));
    assert_eq!(five["source_id"], changed["source_id"]);
    let dir = tempfile::tempdir().unwrap();
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    for (case, expected) in [(&five, [5, 0, 0, 0, 0, 0]), (&changed, [0, 2, 3, 0, 0, 0])] {
        let (rows, skipped) = rows_and_skipped(case);
        put.send_meta(batch(&rows), &case_metadata(case, skipped)).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), expected, "{}: {reply}", case["name"]);
    }
    let found = findings(dir.path(), 1);
    let steps: Vec<Value> = found.iter().map(|finding| finding["step"].clone()).collect();
    assert_eq!(steps, vec![json!(2), json!(3), json!(4)], "{found:?}");
}

/// The places, hashes and receipt the folder route stored for `case`, read back from the store under `root`.
fn stored_proof(root: &Path, run: &str) -> Vec<(i64, Place, String)> {
    let dir = root.join("runs").join(run).join("rank=0").join("attempt=1");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if !path.file_name().unwrap().to_string_lossy().starts_with("part-") {
            continue;
        }
        let file = std::fs::File::open(&path).unwrap();
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let get64 = |name: &str| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone()
            };
            let get32 = |name: &str| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .clone()
            };
            let hashes = batch
                .column_by_name("record_sha256")
                .unwrap_or_else(|| panic!("{} has no record_sha256", path.display()))
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap()
                .clone();
            let (steps, starts, ends, lines, counts) = (
                get64("step"),
                get64("source_start"),
                get64("source_end"),
                get32("source_line"),
                get32("source_lines"),
            );
            for row in 0..batch.num_rows() {
                let mut hash = [0u8; 32];
                hash.copy_from_slice(hashes.value(row));
                found.push((
                    steps.value(row),
                    Place {
                        start: starts.value(row),
                        end: ends.value(row),
                        line: lines.value(row),
                        lines: counts.value(row),
                    },
                    hex(&hash),
                ));
            }
        }
    }
    found.sort_by_key(|row| row.0);
    found
}

#[tokio::test]
async fn the_folder_route_stores_each_case_with_its_places_hashes_and_source() {
    use std::sync::Arc;
    use tensorquill_server::folder::offset::OffsetStore;
    use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
    use tensorquill_server::folder::{run, FolderConfig, Progress};
    use tensorquill_server::ingest::{Ingest, IngestConfig};
    for case in cases() {
        let records = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let name = if case["gzip"] == json!(true) {
            "r.rank0.jsonl.gz"
        } else {
            "r.rank0.jsonl"
        };
        std::fs::write(records.path().join(name), bytes(&case)).unwrap();
        let config = IngestConfig {
            flush_steps: 1,
            flush_interval: Duration::from_millis(50),
            ..IngestConfig::default()
        };
        let ingest = Ingest::new(crate::support::storage(store.path()), config);
        let flusher = ingest.spawn_flusher();
        let mut folder = FolderConfig::new(records.path());
        folder.list_interval = Duration::from_millis(50);
        folder.poll_interval = Duration::from_millis(50);
        folder.cores = Some(2);
        folder.filesystem = Some(tensorquill_server::catalog::place::FsKind::Local);
        let progress = Progress::default();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(run(
            folder,
            Arc::new(Fr4Sink::new(ingest.clone())),
            Arc::new(OffsetStore::local(store.path()).unwrap()),
            progress.clone(),
            async {
                let _ = stopped.await;
            },
        ));
        let size = bytes(&case).len() as u64;
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let snapshot = progress.snapshot();
            if snapshot.ranks.first().is_some_and(|rank| rank.bytes_stored == size) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{}: not stored: {snapshot:?}",
                case["name"]
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = stop.send(());
        let _ = task.await;
        flusher.abort();
        let expected: Vec<(i64, Place, String)> = {
            let (rows, _) = rows_and_skipped(&case);
            rows.iter()
                .map(|row| (row.rec.step, row.place.unwrap(), hex(&row.hash.unwrap())))
                .collect()
        };
        assert_eq!(stored_proof(store.path(), "r"), expected, "{}", case["name"]);
        let entries = {
            let dir = store.path().join("runs/r/rank=0/attempt=1/ledger");
            let mut paths: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect();
            paths.sort();
            paths
                .iter()
                .map(|path| serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap())
                .collect::<Vec<_>>()
        };
        let source = case["source_id"].as_str().unwrap();
        assert!(
            entries.iter().any(|entry| entry["receipts"].get(source).is_some()),
            "{}: no receipt of the case's source_id {source}: {entries:?}",
            case["name"]
        );
    }
}
