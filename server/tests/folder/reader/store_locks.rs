//! One ingest server a store (section 4): the store's lock, a second server read-only, the lock watch,
//! restarts with the same flags or ports, and stores without locks.

use super::*;

// --- Section 4: one ingest server a store -------------------------------------------------------------------

#[test]
fn each_store_lock_case() {
    let cases = of_kind("store_lock");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let chosen = if case["chosen"] == "default" {
            Chosen::Default
        } else {
            Chosen::Flag
        };
        let got = match case["lock"].as_str().unwrap() {
            "taken" => LockGot::Taken,
            "held" => LockGot::Held,
            "no_locks" => LockGot::NoLocks("no locks".into()),
            _ => LockGot::ObjectStore,
        };
        let (mode, says) = decide(chosen, &got);
        let mode = match mode {
            Mode::Ingest => "ingest",
            Mode::ReadOnly => "read_only",
            Mode::Stopped => "stopped",
        };
        assert_eq!(mode, case["expect"]["mode"], "{}", case["name"]);
        assert_eq!(
            says.map(|s| s.as_str()).map_or(Value::Null, Value::from),
            case["expect"]["says"],
            "{}",
            case["name"]
        );
    }
}

#[test]
fn the_lock_is_taken_once_and_a_second_server_is_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let location = store.to_str().unwrap();
    let first = store_lock::take(location, Chosen::Default).unwrap();
    assert_eq!(
        (first.mode, first.says, first.line.is_none()),
        (Mode::Ingest, None, true)
    );
    assert!(store.join(store_lock::LOCK_FILE).is_file());
    for chosen in [Chosen::Default, Chosen::Flag] {
        let second = store_lock::take(&format!("file://{location}"), chosen).unwrap();
        assert_eq!(second.mode, Mode::ReadOnly);
        assert!(second.lock.is_none());
        assert!(second.line.unwrap().contains("read-only"));
    }
    drop(first);
    // The lock goes with its holder: the next server takes it. A child that another test of this process forks in
    // the same moment holds a copy of the handle until its exec closes it (O_CLOEXEC), and the lock with it: seen
    // once in 20 runs of this file four at a time, so the take is tried again for a second.
    let mut third = store_lock::take(location, Chosen::Flag).unwrap();
    for _ in 0..50 {
        if third.mode == Mode::Ingest {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
        third = store_lock::take(location, Chosen::Flag).unwrap();
    }
    assert_eq!(third.mode, Mode::Ingest);
    // An object store has no file to lock: it runs and says so.
    let cloud = store_lock::take("s3://bucket/prefix", Chosen::Flag).unwrap();
    assert_eq!(cloud.mode, Mode::Ingest);
    assert!(cloud.line.unwrap().contains("not enforced"));
    // A lock file that cannot be opened is no answer about locks: the start stops.
    std::fs::write(dir.path().join("file"), b"").unwrap();
    assert!(store_lock::take(dir.path().join("file").to_str().unwrap(), Chosen::Flag).is_err());
}

#[test]
fn the_errors_read_as_no_locks() {
    for code in [
        libc::ENOLCK,
        libc::ENOTSUP,
        libc::EOPNOTSUPP,
        libc::ENOSYS,
        libc::EINVAL,
    ] {
        assert!(no_locks(&std::io::Error::from_raw_os_error(code)), "{code}");
    }
    assert!(no_locks(&std::io::Error::from(std::io::ErrorKind::Unsupported)));
    for code in [libc::EACCES, libc::EROFS, libc::EIO, libc::EWOULDBLOCK] {
        assert!(!no_locks(&std::io::Error::from_raw_os_error(code)), "{code}");
    }
    let said = store_lock::start(Chosen::Default, &LockGot::NoLocks("x".into()), "/s", None);
    assert_eq!(said.mode, Mode::Stopped);
    assert!(said.line.unwrap().contains("--store"));
    let said = store_lock::start(Chosen::Flag, &LockGot::NoLocks("x".into()), "/s", None);
    assert_eq!(said.mode, Mode::Ingest);
    assert!(said.line.unwrap().contains("not enforced"));
}

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

/// Review finding 8: a lock file removed while its server holds it is seen, at once and by the watch; a store on a
/// network filesystem given with --store reads not enforced whatever flock answers.
#[tokio::test]
async fn r2_a_lock_file_removed_under_its_server_is_seen() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let first = store_lock::take(store.to_str().unwrap(), Chosen::Flag).unwrap();
    let lock = Arc::new(first.lock.unwrap());
    assert!(lock.check().is_ok());
    let watching = tokio::spawn(store_lock::watch(lock.clone(), Duration::from_millis(20)));
    std::fs::remove_file(store.join(store_lock::LOCK_FILE)).unwrap();
    let line = tokio::time::timeout(Duration::from_secs(5), watching)
        .await
        .unwrap()
        .unwrap();
    assert!(line.contains("removed or replaced"), "{line}");
    assert!(lock.check().is_err());
    // The next server takes the new file: the first is the one that stops.
    assert_eq!(
        store_lock::take(store.to_str().unwrap(), Chosen::Flag).unwrap().mode,
        Mode::Ingest
    );
    let network = LockGot::TakenNetwork("network".into());
    assert_eq!(
        decide(Chosen::Flag, &network),
        (Mode::Ingest, Some(store_lock::Says::NotEnforced))
    );
    assert_eq!(decide(Chosen::Default, &network), (Mode::Ingest, None));
    let said = store_lock::start(Chosen::Flag, &network, "/s", None);
    assert!(said.line.unwrap().contains("not enforced across machines"));
}

// --- Round 3: what the review of the binary found -------------------------------------------------------------

/// Review finding 1: a restart whose new process starts before the old one has exited becomes the ingest server
/// once the old one lets go of the lock, within its wait at start.
#[test]
fn r3_an_overlapping_restart_becomes_the_ingest_server() {
    let dir = homes();
    let store = dir.path().join("store");
    let args = ["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"];
    let old = server_process(&args, dir.path());
    old.wait_said("listening on");
    let new = server_process(&args, dir.path());
    std::thread::sleep(Duration::from_secs(1));
    assert!(!new.said().contains("listening on"), "{}", new.said());
    let (code, said) = old.stop();
    assert_eq!(code, Some(0), "{said}");
    let started = std::time::Instant::now();
    let said = new.wait_said("listening on");
    assert!(started.elapsed() < Duration::from_secs(12), "{said}");
    let (code, said) = new.stop();
    assert_eq!(code, Some(0), "{said}");
}

/// Review finding 1 (a): a server that finds the lock held and has nothing to serve read-only (no --http-listen)
/// refuses to start, saying why, rather than serve nothing.
#[test]
fn r3_a_read_only_start_with_nothing_to_serve_is_refused() {
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    // Asked to ingest (--listen given), it waits for the lock first, then refuses: it has no read API to serve.
    let mut viewer = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    let code = viewer.exits_within(Duration::from_secs(30));
    let said = viewer.said();
    holder.stop();
    assert_eq!(code, Some(1), "{said}");
    assert!(
        said.contains("holds the store's lock") && said.contains("--http-listen"),
        "{said}"
    );
}

/// Review finding 6: the lock watch stops a server only on positive evidence seen three looks in a row; an error is
/// said once and changes nothing; and no watch runs where the lock is not enforced.
#[test]
fn r3_the_lock_watch_stops_only_on_evidence_seen_three_times() {
    use store_lock::{Evidence, Watch};
    let path = Path::new("/s/ingest.lock");
    let mut watch = Watch::default();
    let error = || Evidence::Error("Stale NFS file handle (os error 70)".into());
    assert!(matches!(watch.take(path, error()), Ok(Some(line)) if line.contains("cannot be looked at")));
    assert_eq!(watch.take(path, error()), Ok(None), "an error is said once");
    assert_eq!(watch.take(path, Evidence::Gone), Ok(None));
    assert_eq!(watch.take(path, Evidence::Other), Ok(None));
    assert_eq!(watch.take(path, Evidence::Same), Ok(None), "the count starts again");
    assert_eq!(watch.take(path, Evidence::Gone), Ok(None));
    assert_eq!(watch.take(path, error()), Ok(None));
    assert_eq!(watch.take(path, Evidence::Gone), Ok(None));
    assert!(
        watch.take(path, Evidence::Gone).is_err(),
        "three looks that found it gone, in a row"
    );
    let dir = homes();
    let taken = store_lock::take(dir.path().join("store").to_str().unwrap(), Chosen::Flag).unwrap();
    assert!(taken.watched);
    let network = store_lock::start(Chosen::Flag, &LockGot::TakenNetwork("network".into()), "/s", None);
    assert!(!network.watched, "no watch where the lock is not enforced");
}

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

/// The restarts of review finding 1: `restarts` times, a server with the same flags as the running one is started
/// while it runs, and the running one is SIGTERMed 0 to 8 s later; the new one must become the ingest server.
fn same_flags_restarts(restarts: usize, records: bool) {
    let dir = homes();
    let store = dir.path().join("store");
    let records_folder = dir.path().join("records");
    std::fs::create_dir_all(&records_folder).unwrap();
    let path = records_folder.join("fr-restarts.rank0.jsonl");
    std::fs::write(&path, "").unwrap();
    let http = format!("127.0.0.1:{}", free_port());
    let flight = format!("127.0.0.1:{}", free_port());
    let (s, r) = (
        store.to_str().unwrap().to_string(),
        records_folder.to_str().unwrap().to_string(),
    );
    let args: Vec<&str> = if records {
        vec![
            "--records",
            &r,
            "--store",
            &s,
            "--http-listen",
            &http,
            "--flush-seconds",
            "0.2",
        ]
    } else {
        vec![
            "--store",
            &s,
            "--listen",
            &flight,
            "--http-listen",
            &http,
            "--flush-seconds",
            "0.2",
        ]
    };
    let ready = if records { "http on" } else { "listening on" };
    let mut current = server_process(&args, dir.path());
    current.wait_said(ready);
    let sender = (!records).then(|| flight_sender(flight.rsplit(':').next().unwrap().parse().unwrap(), "fr-restarts"));
    let writing = Arc::new(AtomicBool::new(true));
    let written = Arc::new(AtomicI64::new(0));
    let writer = records.then(|| {
        let (writing, written, path) = (writing.clone(), written.clone(), path.clone());
        std::thread::spawn(move || {
            let mut step = 0;
            while writing.load(Ordering::SeqCst) {
                append(&path, &line_of("fr-restarts", 0, 1, step));
                step += 1;
                written.store(step, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    });
    for restart in 0..restarts {
        let next = server_process(&args, dir.path());
        std::thread::sleep(Duration::from_millis(((restart as u64) * 2_731) % 8_000));
        let (code, said) = current.stop();
        assert_eq!(code, Some(0), "restart {restart}, the old server: {said}");
        let started = std::time::Instant::now();
        next.wait_said(ready);
        assert!(
            started.elapsed() < Duration::from_secs(12),
            "restart {restart}: {}",
            next.said()
        );
        assert!(!next.said().contains("read-only"), "restart {restart}: {}", next.said());
        current = next;
    }
    let (steps, last) = if records {
        writing.store(false, Ordering::SeqCst);
        writer.unwrap().join().unwrap();
        let last = written.load(Ordering::SeqCst) - 1;
        end_marker(&path, "closed", size(&path));
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while stored(&store, "fr-restarts").len() < (last + 1) as usize && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(200));
        }
        (
            stored(&store, "fr-restarts")
                .into_iter()
                .map(|(_, step)| step)
                .collect::<Vec<_>>(),
            last,
        )
    } else {
        let last = sender.unwrap().finish(Duration::from_secs(60));
        (stored_steps(&store, "fr-restarts"), last)
    };
    let (code, said) = current.stop();
    assert_eq!(code, Some(0), "{said}");
    assert_eq!(
        steps,
        (0..=last).collect::<Vec<_>>(),
        "every step once, after {restarts} restarts"
    );
}

/// Review finding 1: restarts with identical flags (fixed Flight and read API ports), a sender attached.
#[test]
fn r4_restarts_with_the_same_ports_become_the_ingest_server() {
    same_flags_restarts(3, false);
}

/// Review finding 1: restarts of a --records server with a fixed --http-listen.
#[test]
fn r4_records_restarts_with_the_same_port_become_the_ingest_server() {
    same_flags_restarts(3, true);
}

/// Review finding 1, thirty times each (run by hand: `--ignored`).
#[test]
#[ignore]
fn r4_thirty_restarts_with_the_same_flags() {
    same_flags_restarts(30, false);
    same_flags_restarts(30, true);
}

/// Review finding 3: a store whose filesystem reads as network or unknown keeps its lock for the server's life;
/// a second server is read-only. The kind is forced through the debug build's seam.
#[test]
fn r4_the_lock_is_held_on_a_network_or_unknown_filesystem() {
    for kind in ["network", "unknown"] {
        let dir = homes();
        let store = dir.path().join("store");
        let env = [("TENSORQUILL_TEST_STORE_FS_KIND", kind)];
        let first = server_process_with(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
            &env,
        );
        let said = first.wait_said("listening on");
        assert!(said.contains("not enforced across machines"), "{said}");
        std::thread::sleep(Duration::from_millis(300));
        let second = server_process_with(
            &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
            dir.path(),
            &env,
        );
        second.wait_said("a viewer of the store");
        second.stop();
        // The first holds the lock file still.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(store.join(store_lock::LOCK_FILE))
            .unwrap();
        assert!(
            matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)),
            "{kind}: the lock is not held"
        );
        drop(file);
        let (code, said) = first.stop();
        assert_eq!(code, Some(0), "{said}");
    }
}

/// Review finding 6: after a look finds the lock's file gone, the next looks come 1 s apart: the stop comes about
/// 2 s after the first evidence, not two more ordinary intervals.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r4_the_lock_watch_looks_again_soon_after_evidence() {
    let dir = homes();
    let store = dir.path().join("store");
    let taken = store_lock::take(store.to_str().unwrap(), Chosen::Flag).unwrap();
    let lock = Arc::new(taken.lock.unwrap());
    std::fs::remove_file(store.join(store_lock::LOCK_FILE)).unwrap();
    let started = std::time::Instant::now();
    let line = store_lock::watch(lock, Duration::from_secs(3)).await;
    let took = started.elapsed();
    assert!(line.contains("removed or replaced"));
    // First look at 3 s finds it gone; the two more 1 s apart.
    assert!(
        took >= Duration::from_secs(5) && took < Duration::from_millis(6_500),
        "{took:?}"
    );
}

// --- Round 7: the owner's decisions of Nov 29 on the start ---------------------------------------------------------

/// The owner's decision of Nov 29: ingest.lock on a filesystem without locks (forced by the debug build's seam) is
/// kept only if it is removed on exit: on a clean stop (SIGINT) and on SIGTERM it is gone; a SIGKILL leaves it, and
/// the next start, which finds no lock in it either way, runs and removes it at its own exit.
#[test]
fn r7_a_lock_file_without_locks_is_removed_on_exit() {
    let dir = homes();
    let store = dir.path().join("store");
    let file = store.join(store_lock::LOCK_FILE);
    let env = [("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")];
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGKILL] {
        let mut process = server_process_with(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
            &env,
        );
        let said = process.wait_said("listening on");
        assert!(said.contains("without file locks"), "{said}");
        assert!(file.is_file());
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(process.child.id() as i32, signal) };
        let status = process.child.wait().unwrap();
        if signal == libc::SIGKILL {
            assert!(file.is_file(), "a SIGKILL leaves the lock file");
        } else {
            assert_eq!(status.code(), Some(0), "{}", process.said());
            assert!(!file.exists(), "signal {signal}: the lock file is left");
        }
    }
    // The next start after the SIGKILL: runs, and removes the file at its exit.
    let next = server_process_with(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
        &env,
    );
    next.wait_said("listening on");
    assert_eq!(next.stop().0, Some(0));
    assert!(!file.exists());
}

// --- Round 8: the review of round 7 -----------------------------------------------------------------------------------

/// Review of round 7, finding 1: a restart with the same flags on a store without locks (forced) becomes the ingest
/// server: the lock file there may be held, so the port is tried again for the wait's 10 s.
#[test]
fn r8_a_same_flags_restart_without_locks_becomes_the_ingest_server() {
    let dir = homes();
    let store = dir.path().join("store");
    let port = format!("127.0.0.1:{}", free_port());
    let args = [
        "--store",
        store.to_str().unwrap(),
        "--listen",
        &port,
        "--catalog",
        "off",
    ];
    let env = [("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")];
    let first = server_process_with(&args, dir.path(), &env);
    first.wait_said("listening on");
    let mut second = server_process_with(&args, dir.path(), &env);
    std::thread::sleep(Duration::from_millis(1000));
    assert_eq!(
        second.child.try_wait().unwrap(),
        None,
        "the restart stopped: {}",
        second.said()
    );
    assert_eq!(first.stop().0, Some(0));
    let said = second.wait_said("listening on");
    assert!(!said.contains("is in use; to take a free port"), "{said}");
    assert_eq!(second.stop().0, Some(0));
}

/// Review of round 7, finding 2: a server asked to ingest on a store another server holds binds no port while it waits
/// for the lock (a sender is refused its connection, never left hanging), and after the wait serves reads read-only.
#[test]
fn r8_no_port_is_held_unserved_while_the_lock_is_waited_for() {
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let (flight, http) = (
        format!("127.0.0.1:{}", free_port()),
        format!("127.0.0.1:{}", free_port()),
    );
    let waiting = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    waiting.wait_said("waiting up to");
    let started = std::time::Instant::now();
    let mut accepted = Vec::new();
    while started.elapsed() < Duration::from_millis(9_000) {
        for address in [&flight, &http] {
            if accepts(address) {
                accepted.push(address.clone());
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        accepted.is_empty(),
        "connections accepted during the wait: {accepted:?}"
    );
    let said = waiting.wait_said("http on");
    assert!(said.contains("read-only"), "{said}");
    assert!(http_get(&http, "/v1/runs").starts_with("HTTP/1.1 200"), "{said}");
    assert!(!accepts(&flight), "a read-only server binds no Flight port");
    assert_eq!(waiting.stop().0, Some(0));
    assert_eq!(holder.stop().0, Some(0));
}

/// Review of round 7, finding 3: the bare server (--store alone) on a store another server holds binds nothing while
/// it waits, then stops with one line that names the store and says another server holds it.
#[test]
fn r8_the_bare_server_on_a_held_store_holds_no_port_and_stops_with_one_line() {
    let _port = default_port();
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let mut bare = server_process(&["--store", store.to_str().unwrap()], dir.path());
    bare.wait_said("waiting up to");
    std::thread::sleep(Duration::from_millis(2_000));
    assert!(
        !accepts("127.0.0.1:50051"),
        "the bare server holds the default port while it waits"
    );
    assert_eq!(bare.exits_within(Duration::from_secs(20)), Some(1), "{}", bare.said());
    let said = bare.said();
    let lines: Vec<&str> = said.lines().filter(|line| !line.contains("waiting up to")).collect();
    assert_eq!(lines.len(), 1, "{said}");
    assert!(
        lines[0].contains("another ingest server holds the store's lock") && lines[0].contains(store.to_str().unwrap()),
        "{said}"
    );
    assert_eq!(holder.stop().0, Some(0));
}

/// Review of round 7, finding 3: twenty bare restarts in a row, each beside the bare server it replaces, become the
/// ingest server.
#[test]
fn r8_twenty_bare_restarts_become_the_ingest_server() {
    let _port = default_port();
    let dir = homes();
    let store = dir.path().join("store");
    let args = ["--store", store.to_str().unwrap()];
    let mut current = server_process(&args, dir.path());
    current.wait_said("listening on 127.0.0.1:50051");
    for round in 0..20 {
        let next = server_process(&args, dir.path());
        std::thread::sleep(Duration::from_millis(300 + (round % 5) * 400));
        assert_eq!(current.stop().0, Some(0), "round {round}");
        let said = next.wait_said("listening on 127.0.0.1:50051");
        assert!(!said.contains("read-only"), "round {round}: {said}");
        current = next;
    }
    assert_eq!(current.stop().0, Some(0));
}

/// Review of round 7, check 10 (by reading, confirmed here): with working locks, a start that fails on a store.json
/// it cannot read leaves ingest.lock in the store, by design (the file is the lock's, not a state), and the next start
/// on a good store.json takes it.
#[test]
fn r8_a_start_that_fails_on_a_bad_store_json_leaves_the_lock_file() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join("store.json"), "{not json").unwrap();
    let mut process = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(20)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(store.join(store_lock::LOCK_FILE).is_file());
    std::fs::remove_file(store.join("store.json")).unwrap();
    let next = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = next.wait_said("listening on");
    assert!(!said.contains("read-only"), "{said}");
    assert_eq!(next.stop().0, Some(0));
}

// --- Round 10: the review of round 8 ----------------------------------------------------------------------------------

/// Connections accepted at `address` while `process` runs, tried every 20 ms until it exits or `within` passes.
fn accepted_while_running(process: &mut ServerProcess, address: &str, within: Duration) -> usize {
    let deadline = std::time::Instant::now() + within;
    let mut accepted = 0;
    while std::time::Instant::now() < deadline && process.child.try_wait().unwrap().is_none() {
        if std::net::TcpStream::connect_timeout(&address.parse().unwrap(), Duration::from_millis(50)).is_ok() {
            accepted += 1;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    accepted
}

/// Review of round 8, finding 1: while either of its ports is still tried again, the server holds neither: on a store
/// without locks (forced) whose lock file is there, with a stranger on --http-listen, and with real locks, the holder
/// stopping at 1 s and a viewer on --http-listen. No connection is accepted on Flight, and the end is the page's line.
#[test]
fn r10_no_port_is_held_while_the_ports_are_tried_again() {
    // Without locks.
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join(store_lock::LOCK_FILE), "").unwrap();
    let stranger = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let http = stranger.local_addr().unwrap().to_string();
    let flight = format!("127.0.0.1:{}", free_port());
    let mut process = server_process_with(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
            "--catalog",
            "off",
        ],
        dir.path(),
        &[("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")],
    );
    let accepted = accepted_while_running(&mut process, &flight, Duration::from_secs(20));
    assert_eq!(
        process.exits_within(Duration::from_secs(5)),
        Some(1),
        "{}",
        process.said()
    );
    assert_eq!(
        accepted, 0,
        "Flight accepted {accepted} connections while --http-listen was tried again"
    );
    let line = format!("tensorquill-server: {http} is in use; to take a free port, give --http-listen 127.0.0.1:0");
    assert!(process.said().lines().any(|said| said == line), "{}", process.said());
    // With locks: the holder stops at 1 s, a viewer holds the read API's port.
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let http = format!("127.0.0.1:{}", free_port());
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", &http],
        dir.path(),
    );
    viewer.wait_said("a viewer of the store");
    let flight = format!("127.0.0.1:{}", free_port());
    let mut process = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    process.wait_said("waiting up to");
    std::thread::sleep(Duration::from_millis(1_000));
    assert_eq!(holder.stop().0, Some(0));
    let accepted = accepted_while_running(&mut process, &flight, Duration::from_secs(20));
    assert_eq!(
        process.exits_within(Duration::from_secs(5)),
        Some(1),
        "{}",
        process.said()
    );
    assert_eq!(
        accepted, 0,
        "Flight accepted {accepted} connections while --http-listen was tried again"
    );
    assert_eq!(viewer.stop().0, Some(0));
}

/// Review of round 8, finding 3: on a store without locks (forced), a start that gave up (its port in use by the live
/// server for the whole wait) leaves the lock file the live server relies on, so that server's same-flags restart
/// still becomes the ingest server.
#[test]
fn r10_a_start_that_gave_up_leaves_the_live_servers_lock_file() {
    let dir = homes();
    let store = dir.path().join("store");
    let port = format!("127.0.0.1:{}", free_port());
    let args = [
        "--store",
        store.to_str().unwrap(),
        "--listen",
        &port,
        "--catalog",
        "off",
    ];
    let env = [("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")];
    let live = server_process_with(&args, dir.path(), &env);
    live.wait_said("listening on");
    let mut gave_up = server_process_with(&args, dir.path(), &env);
    assert_eq!(
        gave_up.exits_within(Duration::from_secs(30)),
        Some(1),
        "{}",
        gave_up.said()
    );
    assert!(
        store.join(store_lock::LOCK_FILE).is_file(),
        "the start that gave up removed the live server's lock file"
    );
    let restart = server_process_with(&args, dir.path(), &env);
    std::thread::sleep(Duration::from_millis(1_000));
    assert_eq!(live.stop().0, Some(0));
    let said = restart.wait_said("listening on");
    assert!(!said.contains("to take a free port"), "{said}");
    assert_eq!(restart.stop().0, Some(0));
    assert!(
        !store.join(store_lock::LOCK_FILE).exists(),
        "the ingest server's exit removes it"
    );
}

/// Round 11: the ports tried again on IPv6 ([::1]): no connection taken on Flight while the read API's port is held by
/// a stranger, then, once it is let go, both bound and served.
#[test]
fn r11_ports_tried_again_on_ipv6_are_held_by_none_then_served() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join(store_lock::LOCK_FILE), "").unwrap();
    let stranger = std::net::TcpListener::bind("[::1]:0").unwrap();
    let http = stranger.local_addr().unwrap().to_string();
    let flight = std::net::TcpListener::bind("[::1]:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .to_string();
    let mut process = server_process_with(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
            "--catalog",
            "off",
        ],
        dir.path(),
        &[("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")],
    );
    let accepted = accepted_while_running(&mut process, &flight, Duration::from_secs(3));
    assert_eq!(
        accepted, 0,
        "Flight accepted {accepted} connections on [::1] while --http-listen was tried again"
    );
    drop(stranger);
    let said = process.wait_said("http on");
    assert!(said.contains(&format!("listening on {flight}")), "{said}");
    assert!(http_get(&http, "/healthz").starts_with("HTTP/1.1 200"), "{said}");
    assert!(flight_answers(&flight));
    assert_eq!(process.stop().0, Some(0));
}

// --- Dec 4, 2026: staging files a killed write left ---------------------------------------------------------------

/// A store on local disk as a server killed in the middle of writes leaves it: a part stored, and staging files
/// (`<object>#<n>`, what a write goes into before it is renamed) beside a part, a status and `store.json`. The
/// ingest server that takes the lock removes the staging files at start and says so in one line with their count;
/// the part, a file whose name only holds a `#`, and a folder of a staging file's name are left. A read-only server
/// (another holds the lock) and a viewer (`--http-listen` alone) leave a staging file planted after that start.
#[test]
fn the_ingest_server_removes_staging_files_at_start_and_read_only_ones_leave_them() {
    let dir = homes();
    let store = dir.path().join("store");
    let attempt = store.join("runs/r/rank=0/attempt=1");
    std::fs::create_dir_all(&attempt).unwrap();
    let part = attempt.join("part-00000000-00000004.parquet");
    std::fs::write(&part, b"a part as stored").unwrap();
    let staging = [
        attempt.join("part-00000005-00000009.parquet#1"),
        store.join("runs/r/watchdog.json#2"),
        store.join("store.json#1"),
    ];
    for path in &staging {
        std::fs::write(path, b"half written").unwrap();
    }
    std::fs::write(store.join("runs/r/notes#abc"), b"kept").unwrap();
    std::fs::create_dir_all(store.join("runs/r/folder#3")).unwrap();
    let args = [
        "--store",
        store.to_str().unwrap(),
        "--listen",
        "127.0.0.1:0",
        "--catalog",
        "off",
    ];
    let holder = server_process(&args, dir.path());
    let said = holder.wait_said("listening on");
    let lines: Vec<&str> = said.lines().filter(|line| line.contains("staging")).collect();
    assert_eq!(lines.len(), 1, "{said}");
    assert!(
        lines[0].starts_with("tensorquill-server: removed 3 staging files") && lines[0].contains("watchdog.json#2"),
        "{said}"
    );
    for path in &staging {
        assert!(!path.exists(), "{} left: {said}", path.display());
    }
    assert_eq!(std::fs::read(&part).unwrap(), b"a part as stored");
    assert!(store.join("runs/r/notes#abc").is_file());
    assert!(store.join("runs/r/folder#3").is_dir());
    // Planted while the holder runs: a server that is not the ingest server leaves it.
    let late = attempt.join("part-00000010-00000014.parquet#1");
    std::fs::write(&late, b"half written").unwrap();
    let mut read_only_args = args.to_vec();
    read_only_args.extend(["--http-listen", "127.0.0.1:0"]);
    let read_only = server_process(&read_only_args, dir.path());
    let said = read_only.wait_said("http on");
    assert!(said.contains("read-only") && !said.contains("staging"), "{said}");
    let viewer = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--http-listen",
            "127.0.0.1:0",
            "--catalog",
            "off",
        ],
        dir.path(),
    );
    let said = viewer.wait_said("http on");
    assert!(!said.contains("staging"), "{said}");
    assert!(late.is_file());
    for server in [viewer, read_only, holder] {
        let (code, said) = server.stop();
        assert_eq!(code, Some(0), "{said}");
    }
    assert!(late.is_file());
    // The next ingest server removes it, and a start with none to remove says nothing of them.
    let next = server_process(&args, dir.path());
    let said = next.wait_said("listening on");
    assert!(said.contains("removed 1 staging file that") && !late.exists(), "{said}");
    let (code, _) = next.stop();
    assert_eq!(code, Some(0));
    let again = server_process(&args, dir.path());
    let said = again.wait_said("listening on");
    assert!(!said.contains("staging"), "{said}");
    again.stop();
}

/// The sweep runs only where the lock is enforced: on a store whose filesystem reads as network (forced through the
/// debug build's seam), where a server on another machine may be in the middle of a write, the ingest server leaves a
/// staging file and says nothing of it; the next one on a local filesystem removes it. A check of Dec 4, 2026 found
/// the call site sweeping whatever the lock kind with every other test still passing.
#[test]
fn a_store_whose_lock_is_not_enforced_keeps_its_staging_files() {
    let dir = homes();
    let store = dir.path().join("store");
    let staging = store.join("runs/r/watchdog.json#1");
    std::fs::create_dir_all(staging.parent().unwrap()).unwrap();
    std::fs::write(&staging, b"half written").unwrap();
    let args = [
        "--store",
        store.to_str().unwrap(),
        "--listen",
        "127.0.0.1:0",
        "--catalog",
        "off",
    ];
    let network = server_process_with(&args, dir.path(), &[("TENSORQUILL_TEST_STORE_FS_KIND", "network")]);
    let said = network.wait_said("listening on");
    assert!(
        said.contains("not enforced across machines") && !said.contains("staging"),
        "{said}"
    );
    assert!(staging.is_file());
    let (code, said) = network.stop();
    assert_eq!(code, Some(0), "{said}");
    let local = server_process(&args, dir.path());
    let said = local.wait_said("listening on");
    assert!(
        said.contains("removed 1 staging file that") && !staging.exists(),
        "{said}"
    );
    local.stop();
}
