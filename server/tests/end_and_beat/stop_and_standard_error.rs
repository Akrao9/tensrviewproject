//! The last write before a stop, and a server whose standard error is closed.

use super::*;

// --- round 7 of the lane's review --------------------------------------------------------------------------

/// Round 7, item 4, as the second review made it happen (5 of 5 on b06adaf): 3,000 runs held by their heartbeats,
/// and a thread taking a new run's heartbeat every 200 µs while the last write before a stop is made. The write
/// never panics, and every one of the 3,000 statuses says the server stopped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_last_write_before_a_stop_holds_while_new_runs_beat() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        IngestConfig {
            detect: false,
            ..config()
        },
    )
    .await;
    let runs = 3000;
    for i in 0..runs {
        server
            .ingest
            .heartbeat(&format!("fr4-stopping-{i}"), 0, "train", 1.0, Some(1), None);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let beating = {
        let (ingest, stop) = (server.ingest.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut new = 0;
            while !stop.load(Ordering::SeqCst) {
                ingest.heartbeat(&format!("fr4-new-{new}"), 0, "train", 1.0, Some(1), None);
                new += 1;
                std::thread::sleep(Duration::from_micros(200));
            }
            new
        })
    };
    let ingest = server.ingest.clone();
    let wrote = tokio::spawn(async move { ingest.write_watchdog_stopped().await }).await;
    stop.store(true, Ordering::SeqCst);
    let new = beating.join().unwrap();
    assert!(wrote.is_ok(), "the last write panicked ({new} new runs beat meanwhile)");
    let stopped = (0..runs)
        .filter(|i| {
            let text = status_text(dir.path(), &format!("fr4-stopping-{i}"));
            serde_json::from_str::<Value>(&text).unwrap()["server_running"] == false
        })
        .count();
    assert_eq!(stopped, runs, "{new} new runs beat meanwhile");
}

/// The server binary over a store of its own with its standard error a pipe whose reading end is closed from
/// the start, so every line written there fails (EPIPE), as a server started with its standard error closed
/// finds it: the child, its Flight address, its store, and the folder all three are under.
fn server_with_standard_error_closed() -> (std::process::Child, String, PathBuf, tempfile::TempDir) {
    use std::io::BufRead;
    let dir = tempfile::Builder::new()
        .prefix("fr4-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let store = dir.path().join("store");
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--listen", "127.0.0.1:0", "--store"])
        .arg(&store)
        .args([
            "--watchdog-seconds",
            "0.5",
            "--flush-seconds",
            "0.3",
            "--catalog",
            "off",
        ])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    let address = loop {
        let line = lines.next().expect("the server ended before it listened").unwrap();
        if let Some(address) = line.strip_prefix("tensorquill-server listening on ") {
            break format!("http://{address}");
        }
    };
    std::thread::spawn(move || for _ in lines {});
    (child, address, store, dir)
}

fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

fn status_in(store: &Path, run: &str) -> Option<Value> {
    let text = std::fs::read_to_string(store.join("runs").join(run).join("watchdog.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// A stream of \`run\`'s rank 0, rows \`steps\` of [\`ATTEMPT\`], whose end offset is ten times the last step's
/// next.
fn rows_of(run: &str, steps: std::ops::Range<i64>, first: bool) -> Vec<FlightData> {
    let end = 10 * steps.end;
    msgs_of(
        run,
        0,
        batch_of(run, 0, ATTEMPT, steps.clone()),
        &meta_of(run, 0, &steps, end, ATTEMPT, None),
        first,
    )
}

/// SIGTERM, then the exit's code.
fn stop_server(mut child: std::process::Child) -> Option<i32> {
    // SAFETY: a signal sent to the child this test started.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    child.wait().unwrap().code()
}

/// Round 7, item 6, the first of four with standard error closed (\`server_with_standard_error_closed\`): a
/// stream's rows are acknowledged and stored, its rank finishes, and a refused stream's call ends with its
/// refusal. Until round 7 the line written as a stream ended panicked on the stream's task (\`eprintln!\`), before
/// the refusal it was to send after it: the call ended with no error.
#[test]
fn with_standard_error_closed_a_refused_stream_s_call_ends_with_its_refusal() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-stderr";
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let end = json!({"state": "closed", "outcome": "closed"});
        let mut all = rows_of(run, 0..5, true);
        all.extend(msgs_of(
            run,
            0,
            batch(run, 0..0),
            &meta_of(run, 0, &(0..0), 50, ATTEMPT, Some(&end)),
            false,
        ));
        let (acks, status) = put(&address, all).await;
        assert_eq!((acks.last().copied(), status.map(|s| s.code())), (Some(50), None));
        let refused = msgs_of(
            run,
            2,
            batch_without_steps(run, 2),
            &meta_of(run, 2, &(5..8), 80, ATTEMPT, None),
            true,
        );
        let (_, status) = put(&address, refused).await;
        assert_eq!(
            status.map(|s| s.code()),
            Some(tonic::Code::InvalidArgument),
            "the refusal"
        );
        until("the rank finished", || {
            status_in(&store, run).is_some_and(|status| status["ranks"][0]["state"] == "finished")
        })
        .await;
    });
    assert_eq!(stored_steps(&store, run), [0, 1, 2, 3, 4]);
    assert_eq!(stop_server(child), Some(0));
}

/// Round 7, item 6, the second: a timed flush that fails (the rank's attempt folder read-only for 2 s) is tried
/// again, and once it can be the rows are stored and acknowledged on the stream still open. Until round 7 the
/// line saying the flush failed panicked the timed flusher's task, for good: the rows waited for the stream's end.
#[test]
fn with_standard_error_closed_a_timed_flush_that_failed_is_made_again() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-flush";
    let attempt_dir = store
        .join("runs")
        .join(run)
        .join("rank=0")
        .join(format!("attempt={ATTEMPT}"));
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let mut open = open_stream(&address, rows_of(run, 0..5, true), 1).await;
        set_mode(&attempt_dir, 0o555);
        for message in rows_of(run, 5..10, false) {
            open.sender.send(Ok(message)).unwrap();
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
        set_mode(&attempt_dir, 0o755);
        let reply = tokio::time::timeout(BOUND, open.acks.next())
            .await
            .expect("the rows were never stored");
        let reply: Value = serde_json::from_slice(&reply.unwrap().unwrap().app_metadata).unwrap();
        assert_eq!(reply["end_byte_offset"], 100);
    });
    assert_eq!(stored_steps(&store, run), (0..10).collect::<Vec<_>>());
    assert_eq!(stop_server(child), Some(0));
}

/// Round 7, item 6, the third: a status write that fails (the run's folder read-only for 2 s) is made again
/// once it can be, with what came since. Until round 7 the line saying the write failed panicked the
/// watchdog's task, for good: no watchdog.json was written again.
#[test]
fn with_standard_error_closed_a_status_write_that_failed_is_made_again() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-status";
    let run_dir = store.join("runs").join(run);
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let (acks, _) = put(&address, rows_of(run, 0..5, true)).await;
        assert_eq!(acks.last().copied(), Some(50));
        until("the first status", || {
            status_in(&store, run).is_some_and(|status| status["ranks"][0]["last_step"] == 4)
        })
        .await;
        set_mode(&run_dir, 0o555);
        let (acks, _) = put(&address, rows_of(run, 5..10, true)).await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        set_mode(&run_dir, 0o755);
        assert_eq!(acks.last().copied(), Some(100));
        until("the status written again", || {
            status_in(&store, run).is_some_and(|status| status["ranks"][0]["last_step"] == 9)
        })
        .await;
    });
    assert_eq!(stop_server(child), Some(0));
}

/// Round 7, item 6, the fourth: the stop exits 0 when its last status cannot be written (the run's folder
/// read-only at the stop). Until round 7 the line saying so panicked the main task: exit 101.
#[test]
fn with_standard_error_closed_the_stop_exits_0_when_its_last_status_cannot_be_written() {
    let (child, address, store, _dir) = server_with_standard_error_closed();
    let run = "fr4-r7-stop";
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let (acks, _) = put(&address, rows_of(run, 0..5, true)).await;
        assert_eq!(acks.last().copied(), Some(50));
        until("the first status", || status_in(&store, run).is_some()).await;
    });
    let run_dir = store.join("runs").join(run);
    set_mode(&run_dir, 0o555);
    let code = stop_server(child);
    set_mode(&run_dir, 0o755);
    assert_eq!(code, Some(0));
}
