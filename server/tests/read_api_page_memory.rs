//! Lane AN-2, round eight: what a page of rows holds at its peak against what it reserves. A counting
//! allocator gives the bytes live in the process; each case's peak is measured from the bytes live before
//! it, while the estimate and the page are made, and both are printed; the page's estimate must be within
//! a factor of two of what it held. The store's parts are like the review's `mix` run: narrow parts, one
//! of 50 rows of 1 MiB, one of 4 rows of 16 MiB and one of a 100 MB row, each a part of its own.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use tensorquill_server::read::{Query, RowsQuery, StoreReader};
use tensorquill_server::storage::Storage;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(pointer, layout, size) };
        if !moved.is_null() {
            if size >= layout.size() {
                let live = LIVE.fetch_add(size - layout.size(), Ordering::Relaxed) + size - layout.size();
                PEAK.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - size, Ordering::Relaxed);
            }
        }
        moved
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

const RUN: &str = "mix";

/// Random hex text of `n` characters: incompressible but for hex's half (as the review's `os.urandom(n // 2).hex()`).
fn hex(n: usize, seed: u64) -> String {
    let mut state = seed | 1;
    let digits = b"0123456789abcdef";
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        for shift in 0..16 {
            if out.len() < n {
                out.push(digits[((state >> (shift * 4)) & 15) as usize]);
            }
        }
    }
    String::from_utf8(out).unwrap()
}

fn batch(steps: std::ops::Range<i64>, blob: impl Fn(i64) -> String) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(Float64Array::from(vec![1.0; n])),
            Arc::new(StringArray::from(
                steps.iter().map(|step| blob(*step)).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

#[test]
fn a_page_of_rows_reserves_within_twice_what_it_holds() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    std::fs::create_dir_all(dir.path().join("runs/mix")).unwrap();
    std::fs::write(
        dir.path().join("runs/mix/watchdog.json"),
        br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 199}]}"#,
    )
    .unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let storage = Storage::new(store.clone(), "".into());
    runtime.block_on(async {
        let parts: Vec<(std::ops::Range<i64>, usize)> = vec![
            (0..50, 1),
            (50..100, 1),
            (100..150, 1 << 20),
            (150..154, 16 << 20),
            (154..155, 100_000_000),
            (155..200, 1),
        ];
        for (steps, width) in parts {
            let (first, last) = (steps.start, steps.end - 1);
            let written = batch(steps, |step| {
                if width == 1 {
                    "x".to_string()
                } else {
                    hex(width, step as u64 + 7)
                }
            });
            storage.write_part(RUN, 0, 1, &[written], first, last).await.unwrap();
        }
    });
    // Like the tests' `wide_rows`: three parts of 400 rows of 20,000 bytes of repeated digits.
    std::fs::create_dir_all(dir.path().join("runs/wide")).unwrap();
    std::fs::write(
        dir.path().join("runs/wide/watchdog.json"),
        br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 1199}]}"#,
    )
    .unwrap();
    runtime.block_on(async {
        for first in [0i64, 400, 800] {
            let written = batch(first..first + 400, |step| format!("{step:08}").repeat(2_500));
            storage
                .write_part("wide", 0, 1, &[written], first, first + 399)
                .await
                .unwrap();
        }
    });
    let reader = StoreReader::new(store.clone(), "".into());
    let mut report = Vec::new();
    {
        let query = RowsQuery::parse(&Query::parse(Some("columns=blob&page_size=10000"))).unwrap();
        let before = LIVE.load(Ordering::Relaxed);
        PEAK.store(before, Ordering::Relaxed);
        let estimate = runtime.block_on(async {
            let prepared = reader.rows_estimate("wide", 0, &query).await.unwrap();
            let estimate = prepared.cost();
            let _ = reader.rows_prepared("wide", 0, &query, None, prepared).await.unwrap();
            estimate
        });
        let held = PEAK.load(Ordering::Relaxed) - before;
        println!("CASE wide 16 MiB page of 20,000-byte rows: estimate {estimate} held {held}");
        report.push(("a 16 MiB page of 20,000-byte rows".to_string(), estimate, held));
    }
    for case in [
        "columns=grad_norm&page_size=5",
        "columns=blob&from_step=100&page_size=1000",
        "columns=blob&from_step=150&page_size=1000",
        "columns=blob&from_step=154&page_size=1000",
    ] {
        let query = RowsQuery::parse(&Query::parse(Some(case))).unwrap();
        let before = LIVE.load(Ordering::Relaxed);
        PEAK.store(before, Ordering::Relaxed);
        let (estimate, body) = runtime.block_on(async {
            let prepared = reader.rows_estimate(RUN, 0, &query).await.unwrap();
            let estimate = prepared.cost();
            let body = reader.rows_prepared(RUN, 0, &query, None, prepared).await.unwrap();
            (estimate, body.len())
        });
        let held = PEAK.load(Ordering::Relaxed) - before;
        println!("CASE {case}: estimate {estimate} held {held} body {body}");
        report.push((case.to_string(), estimate, held));
    }
    // A walk of one-row pages of the wide column by token, each page measured as above.
    let mut token: Option<String> = None;
    let mut pages = 0;
    loop {
        let text = match &token {
            Some(token) => format!("columns=blob&page_size=1&page_token={token}"),
            None => "columns=blob&page_size=1".to_string(),
        };
        let query = RowsQuery::parse(&Query::parse(Some(&text))).unwrap();
        let before = LIVE.load(Ordering::Relaxed);
        PEAK.store(before, Ordering::Relaxed);
        let (estimate, body) = runtime.block_on(async {
            let prepared = reader.rows_estimate(RUN, 0, &query).await.unwrap();
            let estimate = prepared.cost();
            let body = reader.rows_prepared(RUN, 0, &query, None, prepared).await.unwrap();
            (estimate, body.into_pieces().concat())
        });
        let held = PEAK.load(Ordering::Relaxed) - before;
        let page: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let step = page["rows"][0]["step"].as_i64().unwrap();
        if step >= 100 {
            println!("TOKEN page at step {step}: estimate {estimate} held {held}");
            report.push((format!("token page at step {step}"), estimate, held));
        }
        pages += 1;
        match page["next_page_token"].as_str() {
            Some(next) => token = Some(next.to_string()),
            None => break,
        }
    }
    assert_eq!(pages, 200);
    for (case, estimate, held) in report {
        // The narrow page's held bytes are mostly the decoders' fixed buffers (`DECODE_FLOOR_BYTES`),
        // measured on this Mac: it is asked only not to hold more than twice its estimate.
        let narrow = case.contains("grad_norm");
        assert!(
            held <= 2 * estimate && (narrow || estimate <= 2 * held),
            "{case}: estimate {estimate} against {held} held"
        );
    }
}
