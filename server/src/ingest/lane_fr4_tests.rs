//! Lane FR-4 (`WAVE_AN_CONTRACT.md` section 4, the read API's `held`): what a rank holds and has not
//! stored is read without the rank buffer lock, and a panic's reset of the buffer (lane AR-4) leaves it
//! saying nothing is held. The rest of the lane's tests are in `server/tests/lane_fr4_end_and_beat_test.rs`.

use std::io::Cursor;
use std::sync::Arc;
use std::time::Duration;

use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use serde_json::json;

use super::injected::{self, Point};
use super::{Held, Ingest, IngestConfig};
use crate::storage::Storage;

fn schema() -> Arc<Schema> {
    let scalars = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Float64, true),
            ])),
            false,
        )),
        false,
    );
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, true),
        Field::new("run_id", DataType::Utf8, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("attempt", DataType::Int64, true),
        Field::new("step", DataType::Int64, true),
        Field::new("ts", DataType::Float64, true),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("scalars", scalars, true),
        Field::new("seq", DataType::Int64, true),
        Field::new("record_version", DataType::Int32, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]))
}

fn batch(run: &str, steps: std::ops::Range<i64>) -> RecordBatch {
    let text: String = steps
        .clone()
        .map(|step| {
            let row = json!({"schema_version": 2, "run_id": run, "rank": 0, "attempt": 1, "step": step,
                             "ts": step as f64, "grad_norm": 1.0, "record_version": 1});
            format!("{row}\n")
        })
        .collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size((steps.end - steps.start) as usize)
        .build(Cursor::new(text))
        .unwrap();
    reader.next().unwrap().unwrap()
}

fn metadata(run: &str, steps: &std::ops::Range<i64>, end: i64) -> Vec<u8> {
    json!({"schema_version": 2, "run_id": run, "rank": 0, "min_step": steps.start, "max_step": steps.end - 1,
           "end_byte_offset": end})
    .to_string()
    .into_bytes()
}

fn holding(root: &std::path::Path) -> Arc<Ingest> {
    let store = Arc::new(LocalFileSystem::new_with_prefix(root).unwrap());
    let config = IngestConfig {
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    Ingest::new(Storage::new(store, "".into()), config)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_is_held_is_read_while_the_rank_buffer_lock_is_held() {
    let dir = tempfile::tempdir().unwrap();
    let ingest = holding(dir.path());
    let run = "fr4-held-lock";
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..3), &metadata(run, &(0..3), 30)).await.unwrap();
    let want = Some(Held {
        rows: 3,
        first_step: 0,
        last_step: 2,
    });
    // The rank buffer locked, as a flush or a rebuild of the rank's detectors holds it.
    let buffer = ingest.buffer(&(run.to_string(), 0));
    let guard = buffer.lock().await;
    let read = {
        let ingest = ingest.clone();
        tokio::time::timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || ingest.held(run, 0)),
        )
        .await
        .expect("held() waited for the rank buffer lock")
        .unwrap()
    };
    assert_eq!(read, want);
    drop(guard);
    assert_eq!(rows.flush().await.unwrap(), Some(30));
    assert_eq!(ingest.held(run, 0), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_panic_s_reset_of_the_buffer_leaves_nothing_held() {
    let dir = tempfile::tempdir().unwrap();
    let ingest = holding(dir.path());
    let run = "fr4-held-panic";
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..3), &metadata(run, &(0..3), 30)).await.unwrap();
    assert_eq!(ingest.held(run, 0).map(|held| held.rows), Some(3));
    injected::arm(run, Point::Accept);
    let put = {
        let ingest = ingest.clone();
        tokio::spawn(async move {
            let mut rows = ingest.folder_rows(run, 0).unwrap();
            rows.put(batch(run, 3..5), &metadata(run, &(3..5), 50)).await
        })
    };
    assert!(put.await.unwrap_err().is_panic());
    // What the server held of the rank was dropped, as a restart drops it: nothing is held.
    assert_eq!(ingest.held(run, 0), None);
    // And the buffer's copy is the one the server reads: rows taken after the reset are seen.
    let mut again = ingest.folder_rows(run, 0).unwrap();
    again.put(batch(run, 0..4), &metadata(run, &(0..4), 40)).await.unwrap();
    assert_eq!(
        ingest.held(run, 0),
        Some(Held {
            rows: 4,
            first_step: 0,
            last_step: 3
        })
    );
}

// --- round 7 of the lane's review ------------------------------------------------------------------------

/// Round 7, item 4: a rank taken while the last write before a stop is made (a heartbeat, a stream's opening, a
/// folder's look of a new run) never panics it, and every run of its look is written stopped. Until round 7 the
/// write took its stopped statuses and its live ones from two looks, indexed the live ones by the stopped ones'
/// keys, and a run whose first rank came between them panicked it: "no entry found for key", the server exiting
/// 101 at its stop (once in five runs of lane FR-2's restart test; 5 of 5 with heartbeats of new runs every
/// 200 µs, by the second review). The hook takes the run between the two looks then, after the one look now.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_taken_between_the_two_looks_of_the_last_write_is_written_stopped() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let config = IngestConfig {
        detect: false,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    ingest
        .watchdog
        .stream_opened(&("fr4-before".to_string(), 0), std::time::Instant::now());
    injected::arm_run_between_views(Arc::as_ptr(&ingest) as usize, "fr4-between");
    ingest.write_watchdog_stopped().await;
    let status = ingest.storage.read_status("fr4-before").await.unwrap().unwrap();
    assert_eq!(status["server_running"], false, "{status}");
}

/// Round 7, item 3: making room in what is remembered of the runs let go of costs the same whatever the number of
/// runs pinned meanwhile: 2,000 runs inserted, pinned and unpinned past a cap of 64 take under 4 times as long
/// (and 200 ms) with 6,400 runs pinned as with 200 (until round 7 each insert and unpin walked every pinned run: a mass
/// comeback of 10,000 runs took 113 s where the base took 58 s). The pinned runs all stay.
#[test]
fn making_room_in_the_memory_costs_the_same_whatever_the_runs_pinned() {
    fn cpu() -> Duration {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a valid timespec for the calling thread's CPU clock.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut now) };
        Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
    }
    let measure = |pinned: usize| {
        let mut runs = super::LetGoRuns::new(64, usize::MAX);
        for i in 0..pinned {
            let run = format!("pinned-{i}");
            runs.pin(&run);
            runs.insert(run, None);
        }
        let started = cpu();
        for i in 0..2000 {
            let run = format!("new-{i}");
            runs.pin(&run);
            runs.insert(run.clone(), None);
            runs.unpin(&run);
        }
        let took = cpu() - started;
        assert!(
            (0..pinned).all(|i| runs.contains(&format!("pinned-{i}"))),
            "a pinned run was forgotten"
        );
        assert_eq!(runs.len(), pinned.max(64));
        took
    };
    let (few, many) = (measure(200), measure(6_400));
    assert!(
        many < few * 4 + Duration::from_millis(200),
        "200 pinned: {few:?}; 6,400 pinned: {many:?}"
    );
}
