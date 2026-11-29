//! The server's start and stop around the read API: the grace at a stop, SIGTERM's last flush, and
//! `--catalog` refused at start.

use super::*;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

/// Item 10: at its stop the read API takes no connection, waits its grace for what is open, and then the
/// connections left are closed, the runtime with them.
#[tokio::test(flavor = "multi_thread")]
async fn the_read_api_stops_within_its_grace_and_closes_what_is_left() {
    let store = bare_store();
    let mut config = HttpConfig {
        store_id: Some("0123".into()),
        ..HttpConfig::default()
    };
    config.shutdown_grace = Duration::from_secs(1);
    config.header_read_timeout = Duration::from_secs(60);
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let server = http::start(listener, Arc::new(Api::new(config, store.store.clone(), "".into()))).unwrap();
    // A request whose head never ends: it holds its connection past the grace.
    let mut slow = tokio::net::TcpStream::connect(address).await.unwrap();
    slow.write_all(b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        .await
        .unwrap();
    assert_eq!(get_closed(address, "/healthz").await.0, 200);
    let began = Instant::now();
    let ended = server.stop().await;
    assert!(began.elapsed() < Duration::from_secs(3), "{:?}", began.elapsed());
    assert!(!ended, "the slow connection outlived the grace");
    let mut byte = [0u8; 1];
    let read = tokio::time::timeout(Duration::from_secs(2), slow.read(&mut byte)).await;
    assert!(
        matches!(read, Ok(Ok(0)) | Ok(Err(_))),
        "the slow connection is still open: {read:?}"
    );
    assert!(tokio::net::TcpStream::connect(address).await.is_err() || get_closed(address, "/healthz").await.0 == 0);
}

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Item 8: at SIGTERM the ingest's last flush is not held back by the read API's grace: with a reader that
/// never takes its page, the buffered rows are stored at once, and the process ends at the grace.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn sigterm_flushes_the_ingest_beside_the_reads_grace() {
    use std::io::BufRead;
    let store = store();
    wide_rows(&store).await;
    let state_home = tempfile::tempdir().unwrap();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args([
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            "127.0.0.1:0",
            "--catalog",
            "off",
            "--watchdog-seconds",
            "0",
        ])
        .args(["--flush-steps", "1000", "--flush-seconds", "3600", "--store"])
        .arg(store.dir.path())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    let (mut flight, mut reads) = (None, None);
    while flight.is_none() || reads.is_none() {
        let line = lines.next().unwrap().unwrap();
        if let Some(address) = line.strip_prefix("tensorquill-server listening on ") {
            flight = Some(format!("http://{address}"));
        }
        if let Some(address) = line.strip_prefix("tensorquill-server http on ") {
            reads = Some(address.parse::<SocketAddr>().unwrap());
        }
    }
    // The rest of the server's standard output is read to its end: the server stops when a line it writes there
    // finds the pipe closed, and its URL line comes after the address line.
    std::thread::spawn(move || lines.for_each(drop));
    let schema = Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1; 3])),
            Arc::new(StringArray::from(vec!["held-run"; 3])),
            Arc::new(Int32Array::from(vec![0; 3])),
            Arc::new(Int64Array::from(vec![1; 3])),
            Arc::new(Int64Array::from(vec![0, 1, 2])),
        ],
    )
    .unwrap();
    let mut put = lane_aa3_support::open(flight.as_ref().unwrap(), "held-run", 0, schema).await;
    put.send(batch, 100).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut stalled = TcpStream::connect(reads.unwrap()).await.unwrap();
    stalled
        .write_all(b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;
    let began = Instant::now();
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let part_dir = store.dir.path().join("runs/held-run/rank=0/attempt=1");
    let stored = loop {
        let found = std::fs::read_dir(&part_dir)
            .map(|dir| {
                dir.flatten()
                    .any(|entry| entry.file_name().to_string_lossy().starts_with("part-"))
            })
            .unwrap_or(false);
        if found {
            break began.elapsed();
        }
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "the buffered rows were never stored"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let _ = child.wait();
    let ended = began.elapsed();
    eprintln!("sigterm: stored after {stored:?}, ended after {ended:?}");
    // The grace is 5 s: the flush is held to a quarter of it, the end to at least four fifths.
    assert!(stored < Duration::from_millis(1250), "the last flush waited {stored:?}");
    assert!(
        ended >= Duration::from_secs(4),
        "the reads' grace was cut short: {ended:?}"
    );
    drop(stalled);
}

// --- Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four join
// (`b7947bb`) before its fix, but where the report says otherwise.

/// Item 6: `--catalog PATH` whose folder does not exist is refused, and no folder is made.
#[test]
fn a_catalog_path_whose_folder_is_missing_is_refused_and_nothing_is_made() {
    let dir = tempfile::tempdir().unwrap();
    let named = dir.path().join("missing/a/b/cat.sqlite");
    let state = tempfile::tempdir().unwrap();
    let mut output = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state.path())
        .env("XDG_CACHE_HOME", state.path())
        .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0", "--store"])
        .arg(dir.path().join("store"))
        .arg("--catalog")
        .arg(&named)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // A server that starts is stopped after ten seconds: it was not refused.
    let began = Instant::now();
    while output.try_wait().unwrap().is_none() && began.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = output.kill();
    let output = output.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("missing"), "{stderr}");
    assert!(!dir.path().join("missing").exists(), "the folder chain was made");
    assert!(!dir.path().join("store").exists(), "the store was written");
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

/// Item 9: `--catalog` naming a folder (a trailing slash) or nothing is refused at start, nothing made.
#[test]
fn a_catalog_flag_with_a_trailing_slash_or_empty_is_refused() {
    for named in ["nodir2/", ""] {
        let dir = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let flag = if named.is_empty() {
            String::new()
        } else {
            format!("{}/{named}", dir.path().display())
        };
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .current_dir(dir.path())
            .env("XDG_STATE_HOME", state.path())
            .env("XDG_CACHE_HOME", state.path())
            .env("TMPDIR", state.path())
            .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0", "--store"])
            .arg(dir.path().join("store"))
            .arg("--catalog")
            .arg(&flag)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let began = Instant::now();
        while child.try_wait().unwrap().is_none() && began.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let output = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "--catalog {flag:?}: {stderr}");
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert!(left.is_empty(), "--catalog {flag:?} left {left:?}");
    }
}
