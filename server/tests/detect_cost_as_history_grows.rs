//! Lane DC (Nov 29, 2026): what judging one flush costs a rank's detectors as the rank's history
//! grows, measured in-process on a release build. Ignored: run it with
//!
//! ```text
//! DC_ROWS=<rows.arrows> DC_STEPS=1000,10000,100000 \
//!     cargo test --release --test detect_cost_as_history_grows -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `DC_ROWS` is an Arrow IPC stream of one rank's real protocol 5 rows, as
//! `server_detect.records_stream` writes it from the SDK's records. The history is those rows
//! repeated in their order with `step` rewritten to 0, 1, 2, ... (and `ts` to one second a step), in
//! parts of 500 rows (the server's default `--flush-steps`). Each part is judged as `Ingest::detect`
//! judges a stored part: appended (`RankDetectors::append`), then the report made
//! (`detect::report`) and written out as JSON text, as `Storage::write_incidents` writes it. At each
//! size in `DC_STEPS` it judges `DC_FLUSHES` more parts (default 8) and prints one JSON line: the
//! median time of those flushes, split into the append and the report, and the heap the detectors
//! hold (a counting allocator, this test binary's own). It asserts nothing about the numbers. The
//! count-of-work tests that do assert are in `server/src/detect/trend_cost_tests.rs`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{ArrayRef, Float64Array, Int64Array};
use arrow::record_batch::RecordBatch;
use tensorquill_server::detect::{judge, replay, report, RankDetectors, Thresholds};
use tensorquill_server::storage::Storage;

struct Counting;
static NOW: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        NOW.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        NOW.fetch_add(new_size as isize - layout.size() as isize, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

const PART: usize = 500;

fn source(path: &str) -> RecordBatch {
    let file = std::fs::File::open(path).expect("DC_ROWS opens");
    let reader = arrow::ipc::reader::StreamReader::try_new(file, None).expect("an Arrow IPC stream");
    let schema = reader.schema();
    let batches: Vec<RecordBatch> = reader.map(|batch| batch.expect("a batch")).collect();
    arrow::compute::concat_batches(&schema, &batches).expect("one batch")
}

/// Rows `from..from + PART` of the history: the source's rows taken in turn, `step` and `ts`
/// rewritten. With `DC_DISTINCT` set, `grad_norm` and `clip_grad_norm` are also made distinct
/// from step to step (each times `1 + step * 1e-9`), as a real run's are: repeated rows hold a few
/// hundred values, which a multiset of values keeps in a few hundred entries.
fn part(rows: &RecordBatch, from: usize) -> RecordBatch {
    let distinct = std::env::var_os("DC_DISTINCT").is_some();
    let n = rows.num_rows();
    let index: Vec<u32> = (from..from + PART).map(|at| (at % n) as u32).collect();
    let taken = arrow::compute::take_record_batch(rows, &arrow::array::UInt32Array::from(index)).unwrap();
    let schema = taken.schema();
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .zip(taken.columns())
        .map(|(field, column)| match field.name().as_str() {
            "step" => Arc::new(Int64Array::from_iter_values((from..from + PART).map(|s| s as i64))) as ArrayRef,
            "ts" => Arc::new(Float64Array::from_iter_values(
                (from..from + PART).map(|s| 1.7e9 + s as f64),
            )) as ArrayRef,
            "grad_norm" | "clip_grad_norm" if distinct => {
                let values = column.as_any().downcast_ref::<Float64Array>().unwrap();
                Arc::new(
                    values
                        .iter()
                        .zip(from..from + PART)
                        .map(|(value, s)| value.map(|value| value * (1.0 + s as f64 * 1e-9)))
                        .collect::<Float64Array>(),
                ) as ArrayRef
            }
            _ => Arc::clone(column),
        })
        .collect();
    RecordBatch::try_new(schema, columns).unwrap()
}

/// FNV-1a over `bytes`, carried on from `hash`: a fingerprint of every report a run made, to set
/// the reports of two builds beside each other without keeping them.
fn fingerprint(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

const FNV_START: u64 = 0xCBF2_9CE4_8422_2325;

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

#[test]
#[ignore = "a measurement: run on a release build with --ignored"]
fn the_cost_of_one_flush_against_the_history_already_judged() {
    let Ok(path) = std::env::var("DC_ROWS") else {
        eprintln!("DC_ROWS is not set: nothing measured");
        return;
    };
    let sizes: Vec<usize> = std::env::var("DC_STEPS")
        .unwrap_or_else(|_| "1000,10000,100000".into())
        .split(',')
        .map(|size| size.trim().parse().expect("a number of steps"))
        .collect();
    let flushes: usize = std::env::var("DC_FLUSHES").ok().map_or(8, |n| n.parse().unwrap());
    // Several ranks, each with its own history, take their flushes in turn, as a server's ranks do:
    // a profiler sampling from outside then sees flushes whose history stays near the size.
    let ranks: usize = std::env::var("DC_RANKS").ok().map_or(1, |n| n.parse().unwrap());
    let rows = source(&path);
    let thresholds = Arc::new(Thresholds::default());
    let base = NOW.load(Ordering::Relaxed);
    let mut detectors: Vec<RankDetectors> = (0..ranks).map(|_| RankDetectors::new(&thresholds)).collect();
    let mut at = vec![0usize; ranks];
    let started = Instant::now();
    // Every report of every flush, rank 0's, as one fingerprint: the same rows give the same
    // fingerprint on two builds only if each flush's report is the same bytes.
    let reports = std::cell::Cell::new(FNV_START);
    let judge = |detectors: &mut RankDetectors, at: usize, rank: usize| -> (f64, f64, usize) {
        let batch = part(&rows, at);
        let t0 = Instant::now();
        detectors.append(1, &batch);
        let t1 = Instant::now();
        let document = report("dccost", 0, detectors, 1);
        let text = serde_json::to_vec_pretty(&document).unwrap();
        let t2 = Instant::now();
        if rank == 0 {
            reports.set(fingerprint(reports.get(), &text));
        }
        ((t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), text.len())
    };
    for size in sizes {
        for (rank, detectors) in detectors.iter_mut().enumerate() {
            while at[rank] < size {
                judge(detectors, at[rank], rank);
                at[rank] += PART;
            }
        }
        let held = NOW.load(Ordering::Relaxed) - base;
        // For a profiler started from outside: the measured flushes begin now.
        if let Ok(mark) = std::env::var("DC_MARK") {
            std::fs::write(mark, size.to_string()).unwrap();
        }
        let (mut append, mut made, mut whole, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for _ in 0..flushes {
            for (rank, detectors) in detectors.iter_mut().enumerate() {
                let (a, r, b) = judge(detectors, at[rank], rank);
                at[rank] += PART;
                append.push(a * 1e3);
                made.push(r * 1e3);
                whole.push((a + r) * 1e3);
                bytes = b;
            }
        }
        println!(
            "{}",
            serde_json::json!({
                "history_steps": size,
                "ranks": ranks,
                "flush_ms": median(whole),
                "append_ms": median(append),
                "report_ms": median(made),
                "held_mb_per_rank": held as f64 / 1e6 / ranks as f64,
                "held_bytes_per_step": held as f64 / (size * ranks) as f64,
                "report_bytes": bytes,
                "trend_computations": detectors[0].trend_computations(),
                "reports_fingerprint": format!("{:016x}", reports.get()),
                "elapsed_s": started.elapsed().as_secs_f64(),
            })
        );
    }
}

/// The rebuild at a restart: `detect::replay` of `DC_REBUILD_RANKS` ranks (default 8) of
/// `DC_REBUILD_STEPS` steps each (default 100,000), all at once, as `Ingest::detect` rebuilds every
/// rank at its first part after a restart (at most 16 at once, `REPLAY_CONCURRENCY`), each followed
/// by its report. The store is `DC_STORE`, a local folder: its parts (of 500 rows, the rows of
/// `DC_ROWS` repeated as above) are written once and reused. `DC_RUNS` rebuilds (default 3) are
/// timed one after another; each prints one JSON line.
#[test]
#[ignore = "a measurement: run on a release build with --ignored"]
fn the_rebuild_of_every_rank_at_a_restart() {
    let (Ok(path), Ok(store)) = (std::env::var("DC_ROWS"), std::env::var("DC_STORE")) else {
        eprintln!("DC_ROWS or DC_STORE is not set: nothing measured");
        return;
    };
    let number = |name: &str, usual: usize| std::env::var(name).ok().map_or(usual, |n| n.parse().unwrap());
    let (ranks, steps, runs) = (
        number("DC_REBUILD_RANKS", 8) as i32,
        number("DC_REBUILD_STEPS", 100_000),
        number("DC_RUNS", 3),
    );
    let rows = source(&path);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let storage = Arc::new(Storage::from_url(&store).unwrap());
    let written = std::path::Path::new(&store).join(format!("written-{ranks}-{steps}"));
    if !written.exists() {
        runtime.block_on(async {
            for rank in 0..ranks {
                let mut at = 0;
                while at < steps {
                    let batch = part(&rows, at);
                    storage
                        .write_part("dccost", rank, 1, &[batch], at as i64, (at + PART - 1) as i64)
                        .await
                        .unwrap();
                    at += PART;
                }
            }
        });
        std::fs::write(&written, "").unwrap();
    }
    let thresholds = Arc::new(Thresholds::default());
    for run in 0..runs {
        let started = Instant::now();
        let held_before = NOW.load(Ordering::Relaxed);
        let (each, held): (Vec<f64>, isize) = runtime.block_on(async {
            let tasks: Vec<_> = (0..ranks)
                .map(|rank| {
                    let (storage, thresholds) = (Arc::clone(&storage), Arc::clone(&thresholds));
                    tokio::spawn(async move {
                        let began = Instant::now();
                        let detectors = replay(&storage, "dccost", rank, &thresholds).await.unwrap();
                        let text = serde_json::to_vec_pretty(&report("dccost", rank, &detectors, 1)).unwrap();
                        assert!(!text.is_empty());
                        (began.elapsed().as_secs_f64(), detectors)
                    })
                })
                .collect();
            let mut each = Vec::new();
            let mut kept = Vec::new();
            for task in tasks {
                let (seconds, detectors) = task.await.unwrap();
                each.push(seconds);
                kept.push(detectors);
            }
            let held = NOW.load(Ordering::Relaxed) - held_before;
            drop(kept);
            (each, held)
        });
        println!(
            "{}",
            serde_json::json!({
                "run": run,
                "ranks": ranks,
                "steps_per_rank": steps,
                "rebuild_s": started.elapsed().as_secs_f64(),
                "slowest_rank_s": each.iter().copied().fold(0.0, f64::max),
                "held_mb_per_rank": held as f64 / 1e6 / ranks as f64,
            })
        );
    }
}

/// The offline path, `tensorquill-server detect`: one rank's `DC_JUDGE_STEPS` steps (default
/// 1,000,000) judged at once (`detect::judge`) and its one report made, `DC_RUNS` times (default 3).
#[test]
#[ignore = "a measurement: run on a release build with --ignored"]
fn the_offline_judgement_of_one_whole_rank() {
    let Ok(path) = std::env::var("DC_ROWS") else {
        eprintln!("DC_ROWS is not set: nothing measured");
        return;
    };
    let number = |name: &str, usual: usize| std::env::var(name).ok().map_or(usual, |n| n.parse().unwrap());
    let (steps, runs) = (number("DC_JUDGE_STEPS", 1_000_000), number("DC_RUNS", 3));
    let rows = source(&path);
    let batches: Vec<RecordBatch> = (0..steps / PART).map(|index| part(&rows, index * PART)).collect();
    let thresholds = Arc::new(Thresholds::default());
    for run in 0..runs {
        let started = Instant::now();
        let detectors = judge(0, &batches, &thresholds).unwrap();
        let judged = started.elapsed().as_secs_f64();
        let text = serde_json::to_vec_pretty(&report("dccost", 0, &detectors, 0)).unwrap();
        let reported = started.elapsed().as_secs_f64() - judged;
        // Then judged on as the live path judges after a rebuild: the next two parts, each appended
        // and reported. The first of those reports is the first to build the trends' middles.
        let mut detectors = detectors;
        let mut after = Vec::new();
        let mut reports = fingerprint(FNV_START, &text);
        for index in 0..2 {
            let batch = part(&rows, steps + index * PART);
            let began = Instant::now();
            detectors.append(1, &batch);
            let next = serde_json::to_vec_pretty(&report("dccost", 0, &detectors, 1)).unwrap();
            after.push(began.elapsed().as_secs_f64() * 1e3);
            reports = fingerprint(reports, &next);
        }
        println!(
            "{}",
            serde_json::json!({
                "run": run,
                "steps": steps,
                "judge_s": judged,
                "report_s": reported,
                "report_bytes": text.len(),
                "next_two_flushes_ms": after,
                "reports_fingerprint": format!("{reports:016x}"),
            })
        );
    }
}
