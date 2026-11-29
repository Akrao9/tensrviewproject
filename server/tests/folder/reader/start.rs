//! The binary's start: refusals at start, ports in use, signals during the start, the start lines, `--help`,
//! and standard output or standard error closed.

use super::*;

// --- The --records seam, through the binary ------------------------------------------------------------------

/// The seam's refusals at start: --records with --listen, a --store inside the records folder, a records folder
/// that is not there. Each stops with a line that says why, before anything is written.
#[test]
fn seam_refusals_at_start() {
    let dir = tempfile::tempdir().unwrap();
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let r = records.to_str().unwrap();
    let inside = records.join("store");
    let none = dir.path().join("none");
    for (args, says) in [
        (vec!["--records", r, "--listen", "127.0.0.1:0"], "--listen"),
        (vec!["--records", r, "--store", inside.to_str().unwrap()], "inside"),
        (vec!["--records", none.to_str().unwrap()], "--records"),
    ] {
        let mut process = server_process(&args, dir.path());
        let status = process.child.wait().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(status.code(), Some(1), "{args:?}: {}", process.said());
        assert!(process.said().contains(says), "{args:?}: {}", process.said());
    }
    assert!(!inside.exists(), "a refused start wrote its store");
    assert_eq!(
        std::fs::read_dir(&records).unwrap().count(),
        0,
        "the records folder was written into"
    );
}

// --- Round 3: what the review of the binary found -------------------------------------------------------------

/// Review findings 4 and 7: refusals at start leave no file or folder behind, and a port in use is named.
#[test]
fn r3_refusals_at_start_leave_nothing_behind() {
    let dir = homes();
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    std::fs::create_dir_all(dir.path().join("state")).unwrap();
    std::fs::create_dir_all(dir.path().join("cache")).unwrap();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    let (r, store) = (records.to_str().unwrap().to_string(), dir.path().join("store"));
    let s = store.to_str().unwrap().to_string();
    let catalog = records.join("cat.sqlite3");
    let c = catalog.to_str().unwrap().to_string();
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["--store", &s, "--listen", &port], port.as_str()),
        (
            vec!["--store", &s, "--listen", "127.0.0.1:0", "--http-listen", &port],
            port.as_str(),
        ),
        (vec!["--records", &r, "--http-listen", &port], port.as_str()),
        (vec!["--records", &r, "--store", &s, "--catalog", &c], "--catalog"),
    ];
    for (args, says) in cases {
        let before = tree_of(dir.path());
        let mut process = server_process(&args, dir.path());
        let code = process.exits_within(Duration::from_secs(20));
        assert_eq!(code, Some(1), "{args:?}: {}", process.said());
        assert!(process.said().contains(says), "{args:?}: {}", process.said());
        assert_eq!(
            tree_of(dir.path()),
            before,
            "{args:?} left files behind: {}",
            process.said()
        );
    }
    // The catalog's default place inside the records folder: refused too.
    let inside = records.join("state");
    let before = tree_of(dir.path());
    let mut process = server_process_with(
        &["--records", &r, "--store", &s],
        dir.path(),
        &[("XDG_STATE_HOME", inside.to_str().unwrap())],
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(20)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(process.said().contains("records folder"), "{}", process.said());
    assert_eq!(tree_of(dir.path()), before);
}

/// Review finding 8: SIGTERM at any moment of the start is a clean stop: exit 0, never killed by the signal.
/// A signal that comes before the process has run the first instruction of `main` meets the default action, and
/// nothing in the program can be earlier. Measured on this Mac (M1 Pro, debug build, Nov 28, 2026): from a Python
/// Popen, which returns once the exec is done, a SIGTERM 0 and 2 ms later killed the process and one 5 ms or more
/// later was a clean stop; from Rust's Command::spawn, which returns before the 100 MB debug binary is loaded, the
/// window reaches about 20 ms, and under load much more: with four runs of this file at once on a machine at a load
/// average of 35 to 48, half the signals 100 ms after the spawn still came before `main` (Nov 29, 2026). So the
/// delays are printed, and a signal during the start's wait for a held lock, which is past `main` whatever the load,
/// is always a clean stop.
#[test]
fn r3_a_sigterm_during_start_is_a_clean_stop() {
    let dir = homes();
    let mut seen = Vec::new();
    for delay in [0u64, 5, 20, 50, 100] {
        let mut clean = 0;
        for round in 0..4 {
            let store = dir.path().join(format!("store-{delay}-{round}"));
            let process = server_process(
                &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
                dir.path(),
            );
            std::thread::sleep(Duration::from_millis(delay));
            let (code, signal, said) = process.signal_exit();
            seen.push((delay, code, signal));
            if (code, signal) == (Some(0), None) {
                clean += 1;
            } else if delay >= 50 {
                eprintln!("{delay} ms, round {round}: killed before main ({code:?}, {signal:?}): {said}");
            }
            if let Ok(text) = std::fs::read_to_string(store.join("store.json")) {
                assert!(
                    serde_json::from_str::<Value>(&text).is_ok(),
                    "half a store.json: {text:?}"
                );
            }
        }
        // Printed only: under a load average of 35 to 48 (Nov 29, 2026) half the signals 100 ms after the spawn still
        // came before main. The start's own window is held by the signal in the lock's wait below.
        println!("{delay} ms: {clean} of 4 clean");
    }
    println!("SIGTERM after spawn (delay ms, exit code, signal): {seen:?}");
    // In the start's wait for a lock another server holds: always past main.
    let store = dir.path().join("store-held");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    for _ in 0..4 {
        let waiting = server_process(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
        );
        waiting.wait_said("waiting up to");
        let (code, signal, said) = waiting.signal_exit();
        assert_eq!((code, signal), (Some(0), None), "a SIGTERM in the lock's wait: {said}");
    }
    holder.stop();
}

/// Review finding 10: no line said at start, read-only or not enforced holds a run of spaces.
#[test]
fn r3_no_start_line_holds_two_spaces() {
    for (chosen, got) in [
        (Chosen::Default, LockGot::Held),
        (Chosen::Flag, LockGot::Held),
        (Chosen::Default, LockGot::NoLocks("x".into())),
        (Chosen::Flag, LockGot::NoLocks("x".into())),
        (Chosen::Flag, LockGot::ObjectStore),
        (Chosen::Flag, LockGot::TakenNetwork("network".into())),
    ] {
        let line = store_lock::start(chosen, &got, "/s", None).line.unwrap_or_default();
        assert!(!line.contains("  "), "{line:?}");
    }
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let reader = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    reader.wait_said("a viewer of the store");
    std::thread::sleep(Duration::from_millis(300));
    let (_, said) = reader.stop();
    let (_, held) = holder.stop();
    for line in said.lines().chain(held.lines()) {
        assert!(!line.contains("  "), "{line:?}");
    }
}

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

/// Review finding 9 (b): a port in use is said as the read API page's D20 line, the Flight port alike.
#[test]
fn r4_a_port_in_use_is_said_as_the_page_says() {
    let dir = homes();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    let store = dir.path().join("store");
    for (args, line) in [
        (
            vec![
                "--store",
                store.to_str().unwrap(),
                "--listen",
                "127.0.0.1:0",
                "--http-listen",
                &port,
            ],
            format!("tensorquill-server: {port} is in use; to take a free port, give --http-listen 127.0.0.1:0"),
        ),
        (
            vec!["--store", store.to_str().unwrap(), "--listen", &port],
            format!("tensorquill-server: {port} is in use; to take a free port, give --listen 127.0.0.1:0"),
        ),
    ] {
        let mut process = server_process(&args, dir.path());
        assert_eq!(
            process.exits_within(Duration::from_secs(20)),
            Some(1),
            "{}",
            process.said()
        );
        assert!(
            process.said().lines().any(|said| said == line),
            "{} wanted {line}",
            process.said()
        );
    }
}

/// Review finding 9 (c): a closed standard output is no panic: protocol and --help exit 0 quietly.
#[test]
fn r4_a_closed_stdout_is_no_panic() {
    for args in [vec!["protocol"], vec!["--help"], vec!["--version"]] {
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(&args)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }
}

// --- Round 7: the owner's decisions of Nov 29 on the start ---------------------------------------------------------

/// --help says what --listen and --http-listen make of a server.
#[test]
fn r7_help_says_who_ingests() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("--help")
        .output()
        .unwrap();
    let help = String::from_utf8_lossy(&out.stdout).replace('\n', " ");
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        help.contains("the server ingests, and takes the store's ingest lock"),
        "{help}"
    );
    assert!(
        help.contains("Without --listen and without --records the server is a viewer"),
        "{help}"
    );
}

/// A port in use is one line, exit 1, at once, on an existing store (one a server has used, its ingest.lock left)
/// and on a new one: nothing of the store touched, no lock file made.
#[test]
fn r7_a_busy_port_is_one_line_at_once() {
    let dir = homes();
    let used = dir.path().join("used");
    let first = server_process(
        &["--store", used.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    first.wait_said("listening on");
    assert_eq!(first.stop().0, Some(0));
    let bare = dir.path().join("bare");
    std::fs::create_dir_all(&bare).unwrap();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    for store in [used.clone(), bare.clone(), dir.path().join("new")] {
        let s = store.to_str().unwrap().to_string();
        for (args, flag) in [
            (vec!["--store", &s, "--listen", &port], "--listen"),
            (
                vec!["--store", &s, "--listen", "127.0.0.1:0", "--http-listen", &port],
                "--http-listen",
            ),
            (vec!["--store", &s, "--http-listen", &port], "--http-listen"),
        ] {
            let before = tree_of(dir.path());
            let modified = std::fs::metadata(&store).ok().and_then(|found| found.modified().ok());
            let started = std::time::Instant::now();
            let mut process = server_process(&args, dir.path());
            assert_eq!(
                process.exits_within(Duration::from_secs(10)),
                Some(1),
                "{args:?}: {}",
                process.said()
            );
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "{args:?}: {:?}",
                started.elapsed()
            );
            let line = format!("tensorquill-server: {port} is in use; to take a free port, give {flag} 127.0.0.1:0");
            assert_eq!(process.said(), line, "{args:?}");
            assert_eq!(tree_of(dir.path()), before, "{args:?}");
            assert_eq!(
                std::fs::metadata(&store).ok().and_then(|found| found.modified().ok()),
                modified,
                "{args:?}"
            );
        }
    }
    assert!(!bare.join(store_lock::LOCK_FILE).exists());
}

fn spawn_piped(args: &[&str], homes: &Path) -> std::process::Child {
    std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(args)
        .env("XDG_STATE_HOME", homes.join("state"))
        .env("XDG_CACHE_HOME", homes.join("cache"))
        .env("TMPDIR", homes.join("tmp"))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap()
}

fn stop_child(child: std::process::Child) -> (Option<i32>, String) {
    // SAFETY: a signal sent to the child this test started.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let out = child.wait_with_output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// `tensorquill-server ... | head -1`: the address line read, the pipe closed, the server goes on serving: Flight and
/// /healthz answer 5 s later; the dropped lines are said once on standard error.
#[test]
fn r7_head_one_keeps_the_server_serving() {
    use std::io::BufRead;
    let dir = homes();
    let store = dir.path().join("store");
    let http = format!("127.0.0.1:{}", free_port());
    let mut child = spawn_piped(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    let mut first = String::new();
    std::io::BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut first)
        .unwrap();
    let flight = address_after(&first, "tensorquill-server listening on ");
    std::thread::sleep(Duration::from_secs(5));
    assert!(child.try_wait().unwrap().is_none(), "the server stopped");
    assert!(http_get(&http, "/healthz").starts_with("HTTP/1.1 200"));
    assert!(flight_answers(&flight));
    let (code, stderr) = stop_child(child);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        stderr.matches("standard output cannot be written").count() <= 1,
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
}

/// The pipe closed before the first line: the server serves all the same, and says it once.
#[test]
fn r7_a_pipe_closed_before_the_first_line_keeps_the_server_serving() {
    let dir = homes();
    let store = dir.path().join("store");
    let http = format!("127.0.0.1:{}", free_port());
    let mut child = spawn_piped(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    drop(child.stdout.take());
    std::thread::sleep(Duration::from_secs(5));
    assert!(child.try_wait().unwrap().is_none(), "the server stopped");
    assert!(http_get(&http, "/healthz").starts_with("HTTP/1.1 200"));
    let (code, stderr) = stop_child(child);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(
        stderr.matches("standard output cannot be written").count(),
        1,
        "{stderr}"
    );
}

/// `detect ... | true` and `detect ... | head -c 1`: a quiet exit 0, nothing on standard error.
#[test]
fn r7_detect_into_a_closed_pipe_is_a_quiet_exit() {
    use std::io::{Read, Write};
    let lines: String = (0..200).map(|step| line_of("fr-detect", 0, 1, step)).collect();
    let chunk = tensorquill_server::convert::convert_chunk(lines.as_bytes(), "fr-detect", 1000, 1 << 24).unwrap();
    let batch = chunk.converted.batch;
    let mut stream = Vec::new();
    {
        let mut writer = arrow::ipc::writer::StreamWriter::try_new(&mut stream, &batch.schema()).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }
    for (args, read_one) in [
        (vec!["detect"], false),
        (vec!["detect"], true),
        (vec!["detect", "--run"], false),
        (vec!["detect", "--run"], true),
    ] {
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(&args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        if !read_one {
            drop(stdout);
            child.stdin.take().unwrap().write_all(&stream).unwrap();
        } else {
            child.stdin.take().unwrap().write_all(&stream).unwrap();
            let mut one = [0u8; 1];
            stdout.read_exact(&mut one).unwrap();
            drop(stdout);
        }
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            (out.status.code(), stderr.as_ref()),
            (Some(0), ""),
            "{args:?}, one byte read {read_one}"
        );
    }
}

// --- Round 8: the review of round 7 -----------------------------------------------------------------------------------

/// Review of round 7, finding 4: every start error names its path, and a server that fails to start writes nothing
/// on standard output: a store path that is a file (for a viewer and for an ingest server), TLS files not there.
#[test]
fn r8_start_errors_name_their_path_and_print_nothing_on_standard_output() {
    let dir = homes();
    let file = dir.path().join("a-file");
    std::fs::write(&file, "x").unwrap();
    let f = file.to_str().unwrap();
    let missing = dir.path().join("no-cert.pem");
    let m = missing.to_str().unwrap();
    let store = dir.path().join("store");
    let s = store.to_str().unwrap();
    for (args, path) in [
        (vec!["--store", f, "--http-listen", "127.0.0.1:0"], f),
        (vec!["--store", f, "--listen", "127.0.0.1:0"], f),
        (
            vec!["--store", s, "--listen", "127.0.0.1:0", "--tls-cert", m, "--tls-key", m],
            m,
        ),
    ] {
        let child = spawn_piped(&args, dir.path());
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(path), "{args:?}: {stderr}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "", "{args:?}");
    }
}

/// Review of round 7, finding 6: standard error closed from the start, alone and with standard output: the server
/// serves, a sender's rows are stored, and SIGTERM is a clean stop.
#[test]
fn r8_a_closed_standard_error_does_not_stop_the_server() {
    for both in [false, true] {
        let dir = homes();
        let store = dir.path().join("store");
        let port: u16 = free_port();
        let listen = format!("127.0.0.1:{port}");
        let mut child = spawn_piped(
            &[
                "--store",
                store.to_str().unwrap(),
                "--listen",
                &listen,
                "--flush-seconds",
                "0.2",
            ],
            dir.path(),
        );
        drop(child.stderr.take());
        if both {
            drop(child.stdout.take());
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !accepts(&listen) {
            assert!(
                std::time::Instant::now() < deadline,
                "never listened (both closed: {both})"
            );
            assert_eq!(
                child.try_wait().unwrap(),
                None,
                "the server stopped (both closed: {both})"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        let sender = flight_sender(port, "fr-stderr");
        std::thread::sleep(Duration::from_millis(1_000));
        let last = sender.finish(Duration::from_secs(30));
        assert_eq!(
            stored_steps(&store, "fr-stderr"),
            (0..=last).collect::<Vec<_>>(),
            "both closed: {both}"
        );
        assert_eq!(
            child.try_wait().unwrap(),
            None,
            "the server stopped (both closed: {both})"
        );
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(0), "both closed: {both}");
    }
}

// --- Round 10: the review of round 8 ----------------------------------------------------------------------------------

/// Review of round 8, finding 2: TLS files that are there and are not PEM are refused before any port, any line on
/// standard output and anything of the store, naming both flags and paths.
#[test]
fn r10_tls_files_that_are_not_pem_are_refused_before_anything() {
    let dir = homes();
    let (cert, key) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
    std::fs::write(&cert, "not a certificate").unwrap();
    std::fs::write(&key, "not a key").unwrap();
    let store = dir.path().join("store");
    let before = tree_of(dir.path());
    let child = spawn_piped(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--tls-cert",
            cert.to_str().unwrap(),
            "--tls-key",
            key.to_str().unwrap(),
        ],
        dir.path(),
    );
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "", "{stderr}");
    assert!(
        stderr.contains("--tls-cert") && stderr.contains(cert.to_str().unwrap()),
        "{stderr}"
    );
    assert!(
        stderr.contains("--tls-key") && stderr.contains(key.to_str().unwrap()),
        "{stderr}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    assert_eq!(tree_of(dir.path()), before, "the start made something: {stderr}");
}

// --- Round 12: the review of rounds 9 to 11 ---------------------------------------------------------------------------

/// Review of rounds 9 to 11, item 3: one port given to --listen and --http-listen is refused by the flags' names at
/// once, before the store is looked at.
#[test]
fn r12_one_port_for_flight_and_the_read_api_is_refused_at_once() {
    let dir = homes();
    let store = dir.path().join("store");
    let port = format!("127.0.0.1:{}", free_port());
    let before = tree_of(dir.path());
    let started = std::time::Instant::now();
    let mut process = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &port,
            "--http-listen",
            &port,
        ],
        dir.path(),
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(10)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(started.elapsed() < Duration::from_secs(3));
    let said = process.said();
    assert_eq!(said.lines().count(), 1, "{said}");
    assert!(
        said.contains("--listen") && said.contains("--http-listen") && said.contains("name one port"),
        "{said}"
    );
    assert_eq!(tree_of(dir.path()), before);
}
