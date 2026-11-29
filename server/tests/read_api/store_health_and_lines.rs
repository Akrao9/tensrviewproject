//! Lane AN-2, round eight: what `/healthz` says of a store not made yet, said once a change of state, and
//! the read API's lines written through `say_err!`, so that a closed standard error stops nothing.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn get(address: &str, path: &str) -> String {
    let mut stream = TcpStream::connect(address).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut answer = String::new();
    let _ = stream.read_to_string(&mut answer);
    answer
}

/// Round eight, item 5: a viewer of a store not made yet answers `/healthz` 503 saying so and that an
/// ingest server makes it; once made, 200; once its `store.json` is gone again, 503 "moved, deleted or
/// wiped". The log says each of the three once, however many polls.
#[test]
fn health_of_a_store_not_made_yet_says_so_once_a_change() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", dir.path())
        .env("XDG_CACHE_HOME", dir.path())
        .args(["--http-listen", "127.0.0.1:0", "--store"])
        .arg(&store)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The readers of the binary's output are kept alive for the whole test.
    let said = Arc::new(Mutex::new(String::new()));
    let read = |output: Box<dyn Read + Send>| {
        let said = Arc::clone(&said);
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                said.lock().unwrap().push_str(&(line + "\n"));
            }
        })
    };
    let readers = [
        read(Box::new(child.stdout.take().unwrap())),
        read(Box::new(child.stderr.take().unwrap())),
    ];
    let began = Instant::now();
    let address = loop {
        let text = said.lock().unwrap().clone();
        if let Some(address) = text
            .lines()
            .find_map(|line| line.strip_prefix("tensorquill-server http on "))
        {
            break address.trim().to_string();
        }
        assert!(began.elapsed() < Duration::from_secs(30), "no address: {text}");
        std::thread::sleep(Duration::from_millis(50));
    };
    for _ in 0..4 {
        let answer = get(&address, "/healthz");
        assert!(answer.starts_with("HTTP/1.1 503"), "{answer}");
        assert!(
            answer.contains("has not been made yet") && answer.contains("ingest server"),
            "{answer}"
        );
    }
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    for _ in 0..3 {
        assert!(get(&address, "/healthz").starts_with("HTTP/1.1 200"));
    }
    std::fs::remove_file(store.join("store.json")).unwrap();
    for _ in 0..3 {
        let answer = get(&address, "/healthz");
        assert!(answer.starts_with("HTTP/1.1 503"), "{answer}");
        assert!(answer.contains("moved, deleted or wiped"), "{answer}");
    }
    let _ = child.kill();
    let _ = child.wait();
    for reader in readers {
        let _ = reader.join();
    }
    let text = said.lock().unwrap().clone();
    let lines: Vec<&str> = text.lines().filter(|line| line.contains("/healthz:")).collect();
    assert_eq!(lines.len(), 3, "{text}");
    assert!(lines[0].contains("not been made yet"), "{text}");
    assert!(lines[1].contains("the store answers"), "{text}");
    assert!(lines[2].contains("moved, deleted or wiped"), "{text}");
}

/// Round eight, item 6: with its standard error closed from the start, or a pipe nobody reads, the server
/// answers on: a `/healthz` that is 503 and a listing that fails (each of which says a line) panic nothing.
#[cfg(unix)]
#[test]
fn a_closed_standard_error_stops_no_read() {
    for broken_pipe in [false, true] {
        closed_standard_error(broken_pipe);
    }
}

#[cfg(unix)]
fn closed_standard_error(broken_pipe: bool) {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let address = format!("127.0.0.1:{port}");
    let mut command = if broken_pipe {
        Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
    } else {
        let mut shell = Command::new("/bin/sh");
        shell
            .args(["-c", "exec \"$0\" \"$@\" 2>&-"])
            .arg(env!("CARGO_BIN_EXE_tensorquill-server"));
        shell
    };
    command
        .args(["--http-listen", &address, "--store"])
        .arg(&store)
        .env("XDG_STATE_HOME", dir.path())
        .env("XDG_CACHE_HOME", dir.path())
        .stdout(Stdio::null());
    if broken_pipe {
        command.stderr(Stdio::piped());
    }
    let mut child = command.spawn().unwrap();
    // A pipe whose reading end is closed: every line written to it fails.
    drop(child.stderr.take());
    let began = Instant::now();
    while TcpStream::connect(&address).is_err() {
        assert!(child.try_wait().unwrap().is_none(), "the server ended");
        assert!(began.elapsed() < Duration::from_secs(30), "the server never listened");
        std::thread::sleep(Duration::from_millis(50));
    }
    for _ in 0..3 {
        assert!(get(&address, "/healthz").starts_with("HTTP/1.1 503"));
        let listing = get(&address, "/v1/runs");
        assert!(listing.starts_with("HTTP/1.1 "), "{listing}");
    }
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    assert!(get(&address, "/healthz").starts_with("HTTP/1.1 200"));
    assert!(child.try_wait().unwrap().is_none(), "the server ended");
    let _ = child.kill();
    let _ = child.wait();
}

/// Round eight, item 5: a store whose `store.json` was there when the server started and is gone before any
/// `/healthz` reads "moved, deleted or wiped", not "not made yet".
#[test]
fn health_of_a_store_gone_after_the_start_says_it_was_moved() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let address = format!("127.0.0.1:{port}");
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", dir.path())
        .env("XDG_CACHE_HOME", dir.path())
        .args(["--http-listen", &address, "--store"])
        .arg(&store)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let began = Instant::now();
    while TcpStream::connect(&address).is_err() {
        assert!(began.elapsed() < Duration::from_secs(30), "the server never listened");
        std::thread::sleep(Duration::from_millis(50));
    }
    std::fs::remove_file(store.join("store.json")).unwrap();
    let answer = get(&address, "/healthz");
    let _ = child.kill();
    let _ = child.wait();
    assert!(answer.starts_with("HTTP/1.1 503"), "{answer}");
    assert!(answer.contains("moved, deleted or wiped"), "{answer}");
}
