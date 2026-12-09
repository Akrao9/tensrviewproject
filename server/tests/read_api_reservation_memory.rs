//! Lane AN-2, round ten: a page's reservation against what it holds wherever its wide part sits among the
//! parts it reads. Round nine sized the parts past the sixteenth as the largest of the first sixteen, so a
//! page whose wide part came seventeenth or later reserved about a megabyte and held hundreds (the review
//! of round nine: 1.19 MB reserved and 450 MB held for a 100 MB row after 20 narrow parts). The ranks here
//! are the review's; a counting allocator gives the bytes live in the process, as in the round-eight file.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::read::{Query, RowsQuery, StoreReader};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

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

/// The counter is the whole process's, and cargo runs a file's tests side by side: each test holds this while
/// it measures, so one test's peak never holds another's rows (a CI runner showed four p500 pages "holding"
/// 403 MB while the 100 MB row's test ran beside them).
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The factors the read API's comment states: a page holds at most `FACTOR` times what it reserves, and
/// reserves at most `OVER` times what it holds.
const FACTOR: f64 = 1.4;
const OVER: f64 = 1.5;

/// Random hex text of `n` characters (as the review's `os.urandom(n // 2).hex()`).
fn hex(n: usize, seed: u64) -> String {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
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

/// Rows of `run` at `steps`, each with a blob of `width` characters (`x` for a narrow one).
fn rows(run: &str, steps: std::ops::Range<i64>, width: usize) -> RecordBatch {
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
    let blobs: Vec<String> = steps
        .iter()
        .map(|step| {
            if width <= 1 {
                "x".to_string()
            } else {
                hex(width, *step as u64 + 1)
            }
        })
        .collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![run; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps)),
            Arc::new(Float64Array::from(vec![1.0; n])),
            Arc::new(StringArray::from(blobs)),
        ],
    )
    .unwrap()
}

/// A rank of `narrow` parts of `per` narrow rows each, then one part of `wide` rows of `width` characters,
/// then a part of 5 narrow rows; its run's `watchdog.json`.
async fn rank(dir: &std::path::Path, storage: &Storage, run: &str, narrow: i64, per: i64, wide: i64, width: usize) {
    std::fs::create_dir_all(dir.join(format!("runs/{run}"))).unwrap();
    std::fs::write(
        dir.join(format!("runs/{run}/watchdog.json")),
        br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 1}]}"#,
    )
    .unwrap();
    let mut step = 0i64;
    for _ in 0..narrow {
        storage
            .write_part(run, 0, 1, &[rows(run, step..step + per, 1)], step, step + per - 1)
            .await
            .unwrap();
        step += per;
    }
    storage
        .write_part(run, 0, 1, &[rows(run, step..step + wide, width)], step, step + wide - 1)
        .await
        .unwrap();
    step += wide;
    storage
        .write_part(run, 0, 1, &[rows(run, step..step + 5, 1)], step, step + 4)
        .await
        .unwrap();
}

fn store() -> (tempfile::TempDir, Arc<dyn ObjectStore>) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    (dir, store)
}

/// What a page reserves and the bytes the process held at most while it was estimated and made.
fn reserved_and_held(
    runtime: &tokio::runtime::Runtime,
    reader: &StoreReader,
    run: &str,
    query: &str,
) -> (usize, usize) {
    let query = RowsQuery::parse(&Query::parse(Some(query))).unwrap();
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let estimate = runtime.block_on(async {
        let prepared = reader.rows_estimate(run, 0, &query).await.unwrap();
        let estimate = prepared.cost();
        let _ = reader.rows_prepared(run, 0, &query, None, prepared).await.unwrap();
        estimate
    });
    (estimate, PEAK.load(Ordering::Relaxed) - before)
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
}

/// The review's table, and the boundary pair: wherever the wide part sits among the parts a page reads,
/// the page holds at most `FACTOR` times what it reserves, and reserves at most `OVER` times what it holds.
#[test]
fn a_page_reserves_its_wide_part_wherever_it_sits() {
    let _alone = alone();
    let runtime = runtime();
    let (dir, store) = store();
    let storage = Storage::new(store.clone(), "".into());
    let cases: [(&str, i64, i64, i64, usize, &str); 7] = [
        ("f20x100", 20, 1, 1, 100_000_000, "columns=blob"),
        ("f20x16", 20, 1, 4, 16 << 20, "columns=blob"),
        ("f40x1m", 40, 1, 60, 1 << 20, "columns=blob"),
        ("p500", 20, 500, 500, 100_000, "columns=blob&page_size=10000"),
        ("f14x100", 14, 1, 1, 100_000_000, "columns=blob"),
        ("b15", 15, 500, 500, 100_000, "columns=blob&page_size=10000"),
        ("b16", 16, 500, 500, 100_000, "columns=blob&page_size=10000"),
    ];
    runtime.block_on(async {
        for (run, narrow, per, wide, width, _) in cases {
            rank(dir.path(), &storage, run, narrow, per, wide, width).await;
        }
    });
    let reader = StoreReader::new(store, "".into());
    let mut seen = Vec::new();
    for (run, _, _, _, _, query) in cases {
        let (reserved, held) = reserved_and_held(&runtime, &reader, run, query);
        println!("CASE {run} {query}: reserved {reserved} held {held}");
        seen.push((run, reserved, held));
    }
    for (run, reserved, held) in seen {
        assert!(
            held as f64 <= FACTOR * reserved as f64 && reserved as f64 <= OVER * held as f64,
            "{run}: reserved {reserved} against {held} held"
        );
    }
}

/// What round eight was for stays: a page of a few narrow rows, or of the one narrow column, from a rank of
/// many large parts reserves by the columns it reads, not by the parts' sizes.
#[test]
fn a_narrow_page_of_large_parts_reserves_little() {
    let _alone = alone();
    let runtime = runtime();
    let (dir, store) = store();
    let storage = Storage::new(store.clone(), "".into());
    runtime.block_on(async {
        std::fs::create_dir_all(dir.path().join("runs/large")).unwrap();
        std::fs::write(
            dir.path().join("runs/large/watchdog.json"),
            br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 1}]}"#,
        )
        .unwrap();
        // 20 parts of 50 rows of 400 KB: 20 MB each as stored.
        for k in 0..20i64 {
            let steps = k * 50..(k + 1) * 50;
            storage
                .write_part("large", 0, 1, &[rows("large", steps, 400_000)], k * 50, k * 50 + 49)
                .await
                .unwrap();
        }
    });
    let reader = StoreReader::new(store, "".into());
    for query in ["columns=grad_norm&page_size=5", "columns=grad_norm&page_size=1000"] {
        let (reserved, held) = reserved_and_held(&runtime, &reader, "large", query);
        println!("NARROW {query}: reserved {reserved} held {held}");
        assert!(reserved < 4 * 1024 * 1024, "{query}: reserved {reserved}, held {held}");
        assert!(
            held as f64 <= FACTOR * reserved as f64,
            "{query}: reserved {reserved} against {held} held"
        );
    }
}

/// Four `p500` pages asked at once through the read API keep the process within the bound its module
/// states (`http::memory_bound`), the overdraft lane counted at its most (one read's excess, the whole
/// budget past half), the bytes the clients' reads hold included.
#[test]
fn four_p500_pages_at_once_stay_within_the_memory_bound() {
    let _alone = alone();
    let runtime = runtime();
    let (dir, store) = store();
    let storage = Storage::new(store.clone(), "".into());
    runtime.block_on(rank(dir.path(), &storage, "p500", 20, 500, 500, 100_000));
    let config = HttpConfig {
        store_id: Some("0123".into()),
        // A loaded runner can take longer than the default 2 s (8 s at most) to stream one wide page.
        // The waiters are then `503 busy` even though they fit the memory bound and would run once the
        // overdraft lane is free. This test is about that bound, so the wait is long enough to serialize.
        busy_after: std::time::Duration::from_secs(30),
        ..HttpConfig::default()
    };
    let reader = StoreReader::new(store.clone(), "".into());
    let (reserved, _) = reserved_and_held(&runtime, &reader, "p500", "columns=blob&page_size=10000");
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Arc::new(Api::new(config.clone(), store, "".into()));
    let server = http::start(listener, Arc::clone(&api)).unwrap();
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let statuses: Vec<String> = runtime.block_on(async {
        let asks: Vec<_> = (0..4)
            .map(|_| {
                tokio::spawn(async move {
                    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
                    stream
                        .write_all(
                            b"GET /v1/runs/p500/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                        )
                        .await
                        .unwrap();
                    let mut buf = vec![0u8; 64 * 1024];
                    let mut head = Vec::new();
                    while let Ok(read) = stream.read(&mut buf).await {
                        if read == 0 {
                            break;
                        }
                        if head.len() < 12 {
                            head.extend_from_slice(&buf[..read.min(12)]);
                        }
                    }
                    String::from_utf8_lossy(&head[..head.len().min(12)]).to_string()
                })
            })
            .collect();
        let mut statuses = Vec::new();
        for ask in asks {
            statuses.push(ask.await.unwrap());
        }
        statuses
    });
    let peak = PEAK.load(Ordering::Relaxed) - before;
    let bound = http::memory_bound(&config, reserved.saturating_sub(config.body_budget / 2));
    println!("FOUR p500: reserved {reserved} each, peak {peak}, bound {bound}, {statuses:?}");
    drop(server);
    assert!(
        statuses.iter().all(|status| status.starts_with("HTTP/1.1 200")),
        "{statuses:?}"
    );
    assert!(peak <= bound, "four p500 pages held {peak} against the bound {bound}");
}

/// A page of 1,000 narrow rows over a rank of 1,000 one-row parts reads every part's footer before it is
/// admitted (the most a page can read is `page_size` and one parts); what that costs on local disk is
/// printed, and the page reserves by what it reads.
#[test]
fn a_page_over_a_thousand_parts_reads_their_footers() {
    let _alone = alone();
    let runtime = runtime();
    let (dir, store) = store();
    let storage = Storage::new(store.clone(), "".into());
    runtime.block_on(rank(dir.path(), &storage, "many", 1_000, 1, 1, 1));
    let reader = StoreReader::new(store, "".into());
    let query = RowsQuery::parse(&Query::parse(Some("columns=blob&page_size=1000"))).unwrap();
    let mut took = Vec::new();
    for _ in 0..3 {
        let began = std::time::Instant::now();
        let reserved = runtime.block_on(async { reader.rows_estimate("many", 0, &query).await.unwrap().cost() });
        took.push((began.elapsed(), reserved));
    }
    println!("THOUSAND estimate of a page over 1,000 parts: {took:?}");
    assert!(took.iter().all(|(_, reserved)| *reserved < 4 * 1024 * 1024), "{took:?}");
}
