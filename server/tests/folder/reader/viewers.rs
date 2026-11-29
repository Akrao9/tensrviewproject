//! Viewers: a server with `--http-listen` and no `--listen`, on a store another server holds or no server
//! has made yet.

use super::*;

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

/// Review finding 2: a second server on a held store with --http-listen and no --listen serves reads read-only;
/// it never binds the default Flight port, here held by the test (or by something else).
#[test]
fn r4_a_viewer_of_a_held_store_never_binds_flight() {
    let _port = default_port();
    let _held = std::net::TcpListener::bind("127.0.0.1:50051");
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = viewer.wait_said("a viewer of the store");
    std::thread::sleep(Duration::from_millis(300));
    let (code, said_all) = viewer.stop();
    holder.stop();
    assert_eq!(code, Some(0), "{said_all}");
    assert!(
        said_all.contains("http on") && !said_all.contains("listening on"),
        "{said} {said_all}"
    );
}

// --- Round 7: the owner's decisions of Nov 29 on the start ---------------------------------------------------------

/// A viewer started first, then an ingest server: the ingest server takes the store at once, twelve times.
#[test]
fn r7_a_viewer_then_an_ingest_server_takes_the_store() {
    let dir = homes();
    let store = dir.path().join("store");
    for round in 0..12 {
        let viewer = server_process(
            &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
            dir.path(),
        );
        let said = viewer.wait_said("a viewer of the store");
        let started = std::time::Instant::now();
        let ingest = server_process(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
        );
        let ingest_said = ingest.wait_said("listening on");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "round {round}: {:?}",
            started.elapsed()
        );
        assert!(
            !ingest_said.contains("read-only") && !ingest_said.contains("waiting up to"),
            "{ingest_said}"
        );
        let (code, ingest_said) = ingest.stop();
        assert_eq!(code, Some(0), "{ingest_said}");
        let (code, viewer_said) = viewer.stop();
        assert_eq!(code, Some(0), "{viewer_said}");
        assert!(
            !viewer_said.contains("listening on") && !said.contains("read-only:"),
            "{viewer_said}"
        );
    }
}

/// An ingest server started first, then a viewer: the viewer serves reads at once, takes no lock and waits for none.
#[test]
fn r7_an_ingest_server_then_a_viewer_serves_at_once() {
    let dir = homes();
    let store = dir.path().join("store");
    let ingest = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    ingest.wait_said("listening on");
    let started = std::time::Instant::now();
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = viewer.wait_said("http://");
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    assert!(
        !said.contains("waiting up to") && said.contains("a viewer of the store"),
        "{said}"
    );
    let address = address_after(&said, "tensorquill-server http on ");
    assert!(http_get(&address, "/healthz").starts_with("HTTP/1.1 200"), "{said}");
    assert_eq!(viewer.stop().0, Some(0));
    assert_eq!(ingest.stop().0, Some(0));
}

/// Two viewers of one store: both serve, and neither writes anything to it.
#[test]
fn r7_two_viewers_serve_and_write_nothing() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    let before = tree_of(&store);
    let one = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let two = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    for viewer in [&one, &two] {
        let said = viewer.wait_said("http://");
        let address = address_after(&said, "tensorquill-server http on ");
        // A store no server has written answers no health yet (the read API's section 6.3), and its runs are none.
        assert!(http_get(&address, "/v1/runs").starts_with("HTTP/1.1 200"), "{said}");
    }
    assert_eq!(one.stop().0, Some(0));
    assert_eq!(two.stop().0, Some(0));
    assert_eq!(tree_of(&store), before, "a viewer wrote into the store");
}

/// A viewer of a store not made yet: it serves, never makes the folder, and an ingest server started beside it makes
/// the store and takes it.
#[test]
fn r7_a_viewer_of_a_store_not_made_yet() {
    let dir = homes();
    let store = dir.path().join("store");
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = viewer.wait_said("http://");
    let address = address_after(&said, "tensorquill-server http on ");
    let health = http_get(&address, "/healthz");
    let runs = http_get(&address, "/v1/runs");
    eprintln!("a viewer of a store not made yet: /healthz {health:?}\n/v1/runs {runs:?}");
    // The read API's rule (its page, section 6.3): 503 while the store has not answered; its runs, none.
    assert!(health.starts_with("HTTP/1.1 503"), "{health}");
    assert!(runs.starts_with("HTTP/1.1 200"), "{runs}");
    assert!(!store.exists(), "the viewer made the store's folder");
    let ingest = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    let ingest_said = ingest.wait_said("listening on");
    assert!(!ingest_said.contains("read-only"), "{ingest_said}");
    assert!(store.join(store_lock::LOCK_FILE).is_file());
    let health = http_get(&address, "/healthz");
    eprintln!("once the store is made: /healthz {:?}", health.lines().next());
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");
    assert_eq!(ingest.stop().0, Some(0));
    assert_eq!(viewer.stop().0, Some(0));
}

/// A viewer's start lines: the read API's two on standard output, and one on standard error that says it is a viewer.
#[test]
fn r7_the_viewer_start_lines() {
    let dir = homes();
    let store = dir.path().join("store");
    let viewer = server_process_with(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
        &[("SSH_CONNECTION", ""), ("SSH_TTY", "")],
    );
    viewer.wait_said("a viewer of the store");
    viewer.wait_said("http://");
    std::thread::sleep(Duration::from_millis(300));
    let (code, said) = viewer.stop();
    assert_eq!(code, Some(0), "{said}");
    let lines: Vec<&str> = said.lines().collect();
    assert_eq!(lines.len(), 3, "{said}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("tensorquill-server http on 127.0.0.1:")),
        "{said}"
    );
    assert!(lines.iter().any(|line| line.starts_with("http://127.0.0.1:")), "{said}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("tensorquill-server: a viewer of the store ")
                && line.contains("takes no ingest role")),
        "{said}"
    );
}

// --- Round 8: the review of round 7 -----------------------------------------------------------------------------------

/// Review of round 7, finding 4: a viewer given a flag only an ingest server uses is refused at start, before any
/// port or line on standard output, naming the flag; --catalog off is a viewer's own.
#[test]
fn r8_a_viewer_refuses_the_flags_of_an_ingest_server() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    let s = store.to_str().unwrap();
    let cert = dir.path().join("cert.pem");
    std::fs::write(&cert, "x").unwrap();
    let c = cert.to_str().unwrap();
    for (extra, named) in [
        (vec!["--catalog", "/tmp/fr2-catalog.sqlite3"], "--catalog PATH"),
        (vec!["--silent-seconds", "5"], "--silent-seconds"),
        (vec!["--no-detect"], "--no-detect"),
        (vec!["--quota-mib", "8"], "--quota-mib"),
        (vec!["--flush-seconds", "1"], "--flush-seconds"),
        (vec!["--token", "t"], "--token"),
        (vec!["--allow-unauthenticated"], "--allow-unauthenticated"),
        (vec!["--tls-cert", c, "--tls-key", c], "--tls-cert, --tls-key"),
        (
            vec!["--watchdog-seconds", "1", "--no-detect"],
            "--watchdog-seconds, --no-detect",
        ),
    ] {
        let http = format!("127.0.0.1:{}", free_port());
        let mut args = vec!["--store", s, "--http-listen", &http];
        args.extend(extra.iter().copied());
        let mut process = server_process(&args, dir.path());
        assert_eq!(
            process.exits_within(Duration::from_secs(10)),
            Some(1),
            "{args:?}: {}",
            process.said()
        );
        let said = process.said();
        assert_eq!(said.lines().count(), 1, "{args:?}: {said}");
        assert!(
            said.contains(named) && said.contains("give --listen to ingest"),
            "{args:?}: {said}"
        );
        assert!(
            std::net::TcpListener::bind(&http).is_ok(),
            "{args:?}: its port was bound"
        );
    }
    let viewer = server_process(
        &["--store", s, "--http-listen", "127.0.0.1:0", "--catalog", "off"],
        dir.path(),
    );
    viewer.wait_said("a viewer of the store");
    assert_eq!(viewer.stop().0, Some(0));
}
