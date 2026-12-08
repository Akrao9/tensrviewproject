//! Writes to the store: the quota, a put that fails or lands and loses its reply, ranks written at once, the
//! reads a restart costs, and the run manifest.

use super::*;

#[tokio::test]
async fn exceeding_the_128_mib_quota_returns_resource_exhausted() {
    assert_eq!(DEFAULT_QUOTA_BYTES, 128 * 1024 * 1024);
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        quota_bytes: DEFAULT_QUOTA_BYTES,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    let wide = "x".repeat(50 * 1024 * 1024); // one 50 MiB row

    let mut first = open(&server, 0).await;
    first.send(batch_with(0, [0], &wide), 1).await;
    let mut second = open(&server, 1).await;
    second.send(batch_with(1, [0], &wide), 1).await;
    // Both rows are buffered, however long reading 100 MiB takes on a loaded machine (a fixed
    // wait here failed under load).
    until_within("both 50 MiB rows buffered", SLOW_BOUND, || {
        server.ingest.buffered_bytes() >= 100 * 1024 * 1024
    })
    .await;

    // A third rank's 50 MiB would pass 128 MiB: refused, and nothing of it is kept.
    let mut third = open(&server, 2).await;
    third.send(batch_with(2, [0], &wide), 1).await;
    assert_eq!(third.ack().await, Err(Code::ResourceExhausted));
    assert!(server.ingest.buffered_bytes() <= DEFAULT_QUOTA_BYTES);
    // While the third was refused, neither of the first two was written or acknowledged.
    assert!(first.no_ack_within(Duration::from_millis(100)).await);
    assert!(second.no_ack_within(Duration::from_millis(100)).await);

    // Once a buffer is written there is room, and the retry is accepted.
    assert_eq!(first.finish().await, vec![1]);
    let mut third = open(&server, 2).await;
    third.send(batch_with(2, [0], &wide), 1).await;
    assert_eq!(third.finish().await, vec![1]);
    assert_eq!(second.finish().await, vec![1]);
    assert_eq!(server.ingest.buffered_bytes(), 0);
    assert_eq!(stored_steps(dir.path()).len(), 3);
}

/// A refused stream's sender is told why, read through a real client, while it still has
/// batches queued behind the refused one: its DATA is in flight when the server stops reading
/// and drops the request stream, before the error is sent. The review of Nov 18, 2026 (RUST-01)
/// held that this order would show as `Unknown: h2 protocol error: error reading a body from
/// connection`. It does not: dropping the request body alone resets nothing while the response
/// is open (h2 0.4.20, `RecvStream::drop`), the status goes out as trailers, and the reset that
/// follows is `NO_ERROR`, which hyper reads as the end of the body. Many streams at once, on a
/// runtime with several threads as the binary has.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_stream_is_told_its_status_while_more_batches_are_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    let wide = "x".repeat(1024 * 1024); // one 1 MiB row
    let config = IngestConfig {
        quota_bytes: 3 * 1024 * 1024 / 2,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    // One rank holds 1 MiB, so every other rank's 1 MiB row is over the quota.
    let mut holder = open(&server, 1000).await;
    holder.send(batch_with(1000, [0], &wide), 1).await;
    until_within("the holder's row buffered", SLOW_BOUND, || {
        server.ingest.buffered_bytes() >= 1024 * 1024
    })
    .await;

    let (rounds, at_once, queued): (i32, i32, i64) = (25, 8, 8);
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for round in 0..rounds {
        let mut streams = Vec::new();
        for slot in 0..at_once {
            let rank = round * at_once + slot;
            let address = server.address.clone();
            let wide = wide.clone();
            streams.push(tokio::spawn(async move {
                let mut put = open_at(&address, RUN, rank, None).await;
                if slot % 2 == 0 {
                    // Refused for its quota.
                    put.send(batch_with(rank, [0], &wide), 1).await;
                } else {
                    // Refused as a bad batch: rows of another rank.
                    put.send(batch_with(rank + 1, [0], &wide), 1).await;
                }
                for step in 1..=queued {
                    put.send(batch_with(rank, [step], &wide), step + 1).await;
                }
                refusal(&mut put).await
            }));
        }
        for stream in streams {
            *seen.entry(stream.await.unwrap()).or_default() += 1;
        }
    }
    let half = (rounds * at_once / 2) as usize;
    let expected = BTreeMap::from([
        (
            "InvalidArgument: a row belongs to another run or rank than the descriptor".to_string(),
            half,
        ),
        ("ResourceExhausted: ingest buffer full".to_string(), half),
    ]);
    assert_eq!(seen, expected);
    assert_eq!(holder.finish().await, vec![1]);
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

#[tokio::test]
async fn a_full_quota_writes_the_ranks_own_buffer_before_refusing() {
    let dir = tempfile::tempdir().unwrap();
    let arrow_bytes: usize = proved(&batch(0, 0..50), 0, 1)
        .columns()
        .iter()
        .map(|c| c.to_data().get_slice_memory_size().unwrap())
        .sum();
    let unack_bytes = 50 * (std::mem::size_of::<((std::sync::Arc<str>, [i64; 3]), ([u8; 32], bool, u64))>() + 1);
    let one = arrow_bytes + unack_bytes;
    let config = IngestConfig {
        quota_bytes: one * 5 / 2,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 1).await;
    put.send(batch(0, 50..100), 2).await;
    assert!(put.no_ack_within(Duration::from_millis(300)).await);
    put.send(batch(0, 100..150), 3).await; // does not fit beside the first two
    assert_eq!(
        put.ack().await,
        Ok(2),
        "the first two batches were written to make room"
    );
    assert_eq!(put.finish().await, vec![3]);
    assert_eq!(stored_steps(dir.path())[&0], (0..150).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------------------------
// Object-store behaviour that differs from local disk: a write that reports failure, latency,
// the listings a restart costs. `TestStore` is an in-memory store with knobs.

/// The part names stored in `store`, in order.
async fn names_in(store: &TestStore) -> Vec<String> {
    let mut names: Vec<String> = store
        .inner
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .filter(|object| object.location.extension() == Some("parquet"))
        .map(|object| object.location.to_string())
        .collect();
    names.sort();
    names
}

/// Every stored step of every part in `store`, in part order.
async fn steps_in(store: &TestStore) -> Vec<i64> {
    let mut steps = Vec::new();
    for name in names_in(store).await {
        let bytes = store
            .inner
            .get(&object_store::path::Path::from(name))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        for batch in ParquetRecordBatchReaderBuilder::try_new(bytes)
            .unwrap()
            .build()
            .unwrap()
        {
            let batch = batch.unwrap();
            let column = batch
                .column_by_name("step")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            steps.extend(column.values().iter().copied());
        }
    }
    steps
}

#[tokio::test]
async fn a_put_that_failed_after_landing_cannot_leave_an_overlapping_part() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(store.clone(), every_50(), None).await;
    for rank in [0, 1] {
        // The write of steps 0-49 lands, then the store reports failure: no acknowledgement, and the
        // rows stay buffered, so the buffer takes nothing else until a write of it succeeds.
        store.knobs.fail_puts.store(1, Ordering::SeqCst);
        store.knobs.commit_failed_puts.store(true, Ordering::SeqCst);
        let mut put = open(&server, rank).await;
        put.send(batch(rank, 0..50), 500).await;
        assert_eq!(put.ack().await, Err(Code::Unavailable));
        let mut put = open(&server, rank).await;
        if rank == 0 {
            // The sender comes back with the next rows: the earlier part is written again, with
            // the same name, before they are taken.
            put.send(batch(rank, 50..100), 1000).await;
            assert_eq!(put.ack().await, Ok(1000));
        } else {
            // It resends from its last acknowledged offset: the same rows, which are acknowledged
            // once the retried part is stored, then the next ones.
            put.send(batch(rank, 0..50), 500).await;
            assert_eq!(put.ack().await, Ok(500));
            put.send(batch(rank, 50..100), 1000).await;
            assert_eq!(put.ack().await, Ok(1000));
        }
    }
    let names = names_in(&store).await;
    assert_eq!(
        names,
        [
            "runs/run-a/rank=0/attempt=0/part-00000000-00000049.parquet",
            "runs/run-a/rank=0/attempt=0/part-00000050-00000099.parquet",
            "runs/run-a/rank=1/attempt=0/part-00000000-00000049.parquet",
            "runs/run-a/rank=1/attempt=0/part-00000050-00000099.parquet",
        ]
    );
    // Every step once: no duplicate rows beside the rewritten part.
    let mut steps = steps_in(&store).await;
    steps.sort();
    assert_eq!(steps.len(), 200);
    assert_eq!(
        steps[..100].iter().sum::<i64>() + steps[100..].iter().sum::<i64>(),
        2 * (0..100).sum::<i64>()
    );
    steps.dedup();
    assert_eq!(steps.len(), 100);
}

#[tokio::test]
async fn nothing_is_acknowledged_before_the_put_succeeds_and_the_quota_stays_held() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    store.knobs.fail_puts.store(2, Ordering::SeqCst);
    let server = start_on(store.clone(), every_50(), None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    assert!(names_in(&store).await.is_empty());
    let held = server.ingest.buffered_bytes();
    assert!(
        held > 0,
        "the rows are still buffered and still count against the quota"
    );
    // A second failure changes nothing; the third write goes through.
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    // Since lane S2 (Dec 5, 2026) the rows sent again are held against the buffered ones until those are stored, and
    // charged to the quota: more is held, never less, and all of it is given back once the part is stored.
    assert!(server.ingest.buffered_bytes() >= held);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Ok(500));
    assert_eq!(server.ingest.buffered_bytes(), 0);
    assert_eq!(steps_in(&store).await, (0..50).collect::<Vec<_>>());
}

/// 32 ranks with one 10-step batch each, buffered and not yet written.
async fn buffered_ranks(server: &TestServer, ranks: i32) -> Vec<Put> {
    let mut puts = Vec::new();
    for rank in 0..ranks {
        let mut put = open(server, rank).await;
        put.send(batch(rank, 0..10), 100).await;
        puts.push(put);
    }
    // Every rank's batch is taken (the watchdog hears of a batch once its rows are buffered),
    // however slow the machine; then every buffer is older than a 50 ms flush interval.
    until_within("every batch is buffered", SLOW_BOUND, || {
        server.ingest.watchdog_statuses().get(RUN).is_some_and(|status| {
            let seen = status["ranks"].as_array().unwrap();
            seen.len() == ranks as usize && seen.iter().all(|rank| rank["last_step"] == 9)
        })
    })
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    puts
}

#[tokio::test]
async fn ranks_are_written_concurrently_so_a_slow_store_does_not_serialise_them() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    store.knobs.delay_ms.store(100, Ordering::SeqCst);
    // No background flusher: the timed flush is driven by hand.
    let config = IngestConfig {
        flush_interval: Duration::from_millis(50),
        ..manual()
    };
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), config.clone());
    let server = serve_ingest(ingest, None).await;
    let puts = buffered_ranks(&server, 32).await;
    let started = std::time::Instant::now();
    server.ingest.flush_due().await;
    let timed = started.elapsed();
    assert_eq!(names_in(&store).await.len(), 32);
    // 32 writes of 100 ms one after another would take 3.2 s.
    assert!(timed < Duration::from_millis(1500), "{timed:?}");
    assert!(store.knobs.max_in_flight.load(Ordering::SeqCst) >= 8);
    drop(puts);

    // The same at shutdown, and with a store that fails every write: the time is one retry
    // period for all ranks together, not one per rank, and the rows stay buffered.
    let store = TestStore::new();
    store.knobs.delay_ms.store(100, Ordering::SeqCst);
    store.knobs.fail_puts.store(10_000, Ordering::SeqCst);
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), IngestConfig { ..manual() });
    let server = serve_ingest(ingest, None).await;
    let puts = buffered_ranks(&server, 32).await;
    let started = std::time::Instant::now();
    assert!(server.ingest.shutdown().await.is_err());
    let stopped = started.elapsed();
    assert!(stopped < Duration::from_millis(1500), "{stopped:?}");
    assert!(server.ingest.buffered_bytes() > 0);
    assert!(names_in(&store).await.is_empty());
    drop(puts);
}

#[tokio::test]
async fn a_restart_costs_one_listing_and_one_footer_read_per_rank() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let config = IngestConfig { ..every_50() };
    {
        let server = start_on(store.clone(), config.clone(), None).await;
        for rank in 0..64 {
            let mut put = open(&server, rank).await;
            for first in [0, 50, 100] {
                put.send(batch(rank, first..first + 50), first + 50).await;
                put.ack().await.unwrap();
            }
        }
    }
    assert_eq!(names_in(&store).await.len(), 64 * 3);
    // A new server knows nothing: each rank's first batch reads its watermark.
    let (lists, range_gets, gets) = (&store.knobs.lists, &store.knobs.range_gets, &store.knobs.gets);
    lists.store(0, Ordering::SeqCst);
    range_gets.store(0, Ordering::SeqCst);
    gets.store(0, Ordering::SeqCst);
    store.knobs.order_gets.store(0, Ordering::SeqCst);
    store.knobs.store_id_gets.store(0, Ordering::SeqCst);
    let server = start_on(store.clone(), config, None).await;
    for rank in 0..64 {
        let mut put = open(&server, rank).await;
        put.send(batch(rank, 150..200), 2000).await;
        assert_eq!(put.ack().await, Ok(2000));
    }
    // Since lane S2 (Dec 2026) a rank's first batch also opens its attempt's ledger: one listing of the ledger's
    // folder and the reads of its entries (here three: the newest delta, its checkpoint and the delta between),
    // and one listing of the attempt's objects for the ledger's orphans (`Ledger::orphans`).
    assert_eq!(
        lists.load(Ordering::SeqCst),
        3 * 64,
        "per rank one listing of the attempt, one of its ledger and one of its objects"
    );
    assert_eq!(
        range_gets.load(Ordering::SeqCst),
        64,
        "one suffix read of the newest part per rank"
    );
    assert_eq!(
        gets.load(Ordering::SeqCst),
        3 * 64,
        "the ledger's three entries per rank; no part is read whole"
    );
    // And one small read of each rank's `attempts.json`, which the first server wrote (contract 1):
    // the rank's order is known, so nothing is listed for it.
    assert_eq!(store.knobs.order_gets.load(Ordering::SeqCst), 64);
    // And one read of the store's ID, which the first server wrote and this one does not (L3).
    assert_eq!(store.knobs.store_id_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.knobs.store_id_puts.load(Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------------------------------------
// The watchdog across a restart, on local disk.

/// Statuses for `runs` unfinished runs of 8 ranks each, written to `store` as a server would.
async fn write_unfinished_runs(store: &Arc<TestStore>, runs: usize) {
    use tensorquill_server::watchdog::{Watchdog, WatchdogConfig};
    let storage = Storage::new(store.clone(), "".into());
    let dog = Watchdog::new(WatchdogConfig::default());
    let t0 = std::time::Instant::now();
    for run in 0..runs {
        for rank in 0..8 {
            let key = (format!("run-{run}"), rank);
            dog.stream_opened(&key, t0);
            dog.batch(&key, 1, Some(49), Some(8), t0);
        }
    }
    for (run, status) in dog.statuses(t0, true) {
        storage.write_status(&run, &status).await.unwrap();
    }
}

#[tokio::test]
async fn restoring_many_runs_is_one_listing_and_concurrent_small_reads() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    write_unfinished_runs(&store, 160).await;
    store.knobs.delay_ms.store(25, Ordering::SeqCst);
    store.knobs.lists.store(0, Ordering::SeqCst);
    let ingest = Ingest::new(Storage::new(store.clone(), "".into()), IngestConfig::default());
    let started = std::time::Instant::now();
    assert_eq!(ingest.restore_watchdog().await.unwrap(), 160);
    let took = started.elapsed();
    assert_eq!(
        store.knobs.lists.load(Ordering::SeqCst),
        1,
        "one delimiter listing of runs/"
    );
    assert_eq!(
        store.knobs.gets.load(Ordering::SeqCst),
        160,
        "one read of one status per run, no part"
    );
    // And one small read per rank taken up, of its `attempts.json` (contract 1): none of these
    // ranks has one, so none is listed now; that waits for the rank's first beat or batch.
    assert_eq!(store.knobs.order_gets.load(Ordering::SeqCst), 160 * 8);
    // 160 + 1,280 reads of 25 ms one after another would take 36 s; 32 at a time, about 1.1 s.
    assert!(took < Duration::from_millis(3000), "{took:?}");
    assert_eq!(ingest.watchdog_statuses().len(), 160);
}

/// Prints what a remote store's latency costs (simulated with sleeps, not measured against S3).
/// `cargo test --release --test ingest simulated_latency -- --ignored --nocapture`
#[tokio::test]
#[ignore = "a measurement, not a check"]
async fn simulated_latency_report() {
    use std::sync::atomic::Ordering;
    for latency in [20u64, 50, 100] {
        // Restore of 1,000 runs.
        let store = TestStore::new();
        write_unfinished_runs(&store, 1000).await;
        store.knobs.delay_ms.store(latency, Ordering::SeqCst);
        let ingest = Ingest::new(Storage::new(store.clone(), "".into()), IngestConfig::default());
        let started = std::time::Instant::now();
        let restored = ingest.restore_watchdog().await.unwrap();
        println!(
            "{latency} ms per request: restore of {restored} runs {:?}",
            started.elapsed()
        );

        // 64 ranks, 20 parts of 500 steps each (10,000 steps), a restart: the first batch of each rank
        // reads its watermark (1 listing + 1 suffix read). (Until Nov 30, 2026 a second pass with the server's
        // detectors on also replayed each rank: 1 listing + 20 whole-part reads, one after another per rank.)
        let config = IngestConfig {
            flush_steps: 500,
            ..manual()
        };
        {
            let label = "watermark only";
            let store = TestStore::new();
            {
                let server = start_on(store.clone(), config.clone(), None).await;
                for rank in 0..64 {
                    let mut put = open(&server, rank).await;
                    for first in (0..10_000).step_by(500) {
                        put.send(batch(rank, first..first + 500), 1).await;
                        put.ack().await.unwrap();
                    }
                }
            }
            store.knobs.delay_ms.store(latency, Ordering::SeqCst);
            let server = start_on(store.clone(), config.clone(), None).await;
            let started = std::time::Instant::now();
            let mut puts = Vec::new();
            for rank in 0..64 {
                let mut put = open(&server, rank).await;
                put.send(batch(rank, 10_000..10_500), 2).await;
                puts.push(put);
            }
            for put in &mut puts {
                put.ack().await.unwrap();
            }
            let first = started.elapsed();
            for (rank, put) in puts.iter_mut().enumerate() {
                put.send(batch(rank as i32, 10_500..11_000), 3).await;
            }
            for put in &mut puts {
                put.ack().await.unwrap();
            }
            let second = started.elapsed() - first;
            println!(
                "{latency} ms per request: 64 ranks after a restart ({label}): first part acknowledged after {first:?}, the next one {second:?} later"
            );
        }
    }
}

// --- The run manifest -------------------------------------------------------------------

fn manifest_metadata(end: i64, manifest: &serde_json::Value) -> String {
    serde_json::json!({
        "run_id": RUN, "rank": 0, "min_step": null, "max_step": null,
        "end_byte_offset": end, "run_manifest": manifest,
    })
    .to_string()
}

fn stored_manifest(root: &Path) -> Option<serde_json::Value> {
    let bytes = std::fs::read(root.join("runs").join(RUN).join("run.json")).ok()?;
    Some(serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn a_manifest_on_a_batch_is_written_as_run_json_and_replaced_when_it_changes() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let first = serde_json::json!({
        "schema_version": 1, "project": "granite", "name": "baseline", "run_id": RUN,
        "config": {"lr": 0.001}, "a_field_this_server_does_not_know": [1, 2],
    });

    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..5), manifest_metadata(5, &first))
        .await;
    // Written while the stream is still open, before any part is: a listing can name a run
    // from its first batch.
    until("run.json", || stored_manifest(dir.path()).is_some()).await;
    assert_eq!(
        stored_manifest(dir.path()).unwrap(),
        first,
        "stored as the sender gave it"
    );
    assert_eq!(put.finish().await, vec![5]);
    let path = dir.path().join("runs").join(RUN).join("run.json");
    let written = std::fs::metadata(&path).unwrap().modified().unwrap();

    // The same manifest on a later stream is not written again.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 5..10), manifest_metadata(10, &first))
        .await;
    assert_eq!(put.finish().await, vec![10]);
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), written);

    // The run starts again under its run ID with another name: the file follows.
    let mut second = first.clone();
    second["name"] = "after-the-fix".into();
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 10..15), manifest_metadata(15, &second))
        .await;
    assert_eq!(put.finish().await, vec![15]);
    assert_eq!(stored_manifest(dir.path()).unwrap()["name"], "after-the-fix");
    assert_eq!(stored_steps(dir.path())[&0], (0..15).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_sender_older_than_the_manifest_and_one_newer_than_this_server_both_store_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;

    // Older: the five keys and no manifest.
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    assert_eq!(
        stored_manifest(dir.path()),
        None,
        "no manifest was sent, so none is written"
    );

    // Newer: a key this server has never heard of. An older server meets `run_manifest` this way.
    let mut put = open(&server, 0).await;
    let newer =
        format!("{{\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":10,\"a_key_from_a_later_sender\":{{\"x\":1}}}}");
    put.send_with_metadata(batch(0, 5..10), newer).await;
    assert_eq!(put.finish().await, vec![10]);
    assert_eq!(stored_steps(dir.path())[&0], (0..10).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_manifest_that_cannot_be_stored_never_refuses_the_batch() {
    use std::sync::atomic::Ordering;
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let mut end = 0;
    let too_large = serde_json::json!({"run_id": RUN, "config": {"blob": "x".repeat(70_000)}});
    for bad in [
        serde_json::json!("not an object"),
        serde_json::json!({"run_id": "another-run", "project": "p"}),
        serde_json::json!({"run_id": "../../escape", "project": "p"}),
        too_large,
    ] {
        let mut put = open(&server, 0).await;
        put.send_with_metadata(batch(0, end..end + 5), manifest_metadata(end + 5, &bad))
            .await;
        end += 5;
        assert_eq!(put.finish().await, vec![end], "{bad:.80}");
    }
    assert_eq!(stored_manifest(dir.path()), None);
    assert_eq!(stored_steps(dir.path())[&0], (0..end).collect::<Vec<_>>());
    let mut listed: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    listed.sort();
    // `store.json` names the store (L3), written once at its root before the first batch is taken.
    assert_eq!(
        listed,
        ["runs", "store.json"],
        "nothing is written outside the run's folder"
    );

    // The store refuses the manifest's write: the rows are stored and acknowledged all the same,
    // and the next stream's manifest is written.
    let store = TestStore::new();
    let server = start_on(store.clone(), manual(), None).await;
    let good = serde_json::json!({"run_id": RUN, "project": "p", "name": "n"});
    let manifest_path = object_store::path::Path::from(format!("runs/{RUN}/run.json"));
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    // Steps already stored: nothing to write but the manifest, whose write fails.
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..5), manifest_metadata(5, &good))
        .await;
    assert_eq!(put.finish().await.last(), Some(&5));
    assert_eq!(
        store.knobs.fail_puts.load(Ordering::SeqCst),
        0,
        "the manifest's write was tried and failed"
    );
    assert!(store.inner.get(&manifest_path).await.is_err());
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 5..10), manifest_metadata(10, &good))
        .await;
    assert_eq!(put.finish().await, vec![10]);
    let stored = store.inner.get(&manifest_path).await.unwrap().bytes().await.unwrap();
    assert_eq!(serde_json::from_slice::<serde_json::Value>(&stored).unwrap(), good);
    assert_eq!(steps_in(&store).await, (0..10).collect::<Vec<_>>());
}

/// Rows not newer are counted once until they are acknowledged: a batch whose flush failed is sent again, and its rows,
/// kept the first time and not newer now, are not counted again, while rows received before and acknowledged are; a
/// replay of a batch that was acknowledged (an acknowledgement lost on the way) still is. Until Dec 2, 2026 the batch
/// sent again after the failed flush counted its 50 rows as not newer.
#[tokio::test]
async fn rows_not_newer_are_counted_once_per_end_offset() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(store.clone(), every_50(), None).await;
    let not_newer = || server.ingest.watchdog_statuses()[RUN]["ranks"][0]["rows_not_newer"].clone();
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Ok(500));
    assert_eq!(not_newer(), serde_json::Value::Null);
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 500).await;
    assert_eq!(put.ack().await, Ok(500));
    assert_eq!(not_newer(), 50);
    // Sent again wider, from further back and to the same end, after another failed flush: only the rows the
    // first sending did not keep count.
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    put.at = 500;
    put.send(batch(0, 50..100), 1000).await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    put.at = 400;
    put.send(batch(0, 40..100), 1000).await;
    assert_eq!(put.ack().await, Ok(1000));
    assert_eq!(not_newer(), 60);
}

/// At the default of 500 steps a part, ten batches of 50 rows are acknowledged together, and when the flush of the
/// tenth fails all ten are sent again: none of their 500 rows counts as not newer, as each was received and not
/// acknowledged (the first batch sent again stores all 500, and is acknowledged only its own offset). When only the last
/// batch's end offset was remembered, this read 500.
#[tokio::test]
async fn ten_batches_sent_again_after_a_failed_flush_are_not_counted_as_not_newer() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    let server = start_on(
        store.clone(),
        IngestConfig {
            flush_steps: 500,
            ..manual()
        },
        None,
    )
    .await;
    let not_newer = || server.ingest.watchdog_statuses()[RUN]["ranks"][0]["rows_not_newer"].clone();
    store.knobs.fail_puts.store(1, Ordering::SeqCst);
    let mut put = open(&server, 0).await;
    for n in 0..10 {
        put.send(batch(0, 50 * n..50 * (n + 1)), 100 * (n + 1)).await;
    }
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    let mut put = open(&server, 0).await;
    for n in 0..10 {
        put.send(batch(0, 50 * n..50 * (n + 1)), 100 * (n + 1)).await;
    }
    // The rows held since the failure are stored at the first batch, and each batch after is its own part.
    while put.ack().await.unwrap() < 1000 {}
    assert_eq!(not_newer(), serde_json::Value::Null);
}
