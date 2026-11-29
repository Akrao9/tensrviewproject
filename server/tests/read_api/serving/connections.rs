//! Connections to the read API: the idle and header timeouts, the connection cap, pipelined and half-closed
//! requests, and `/healthz` past the cap.

use super::*;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

/// Item 1: a connection that sends nothing is closed after the idle timeout, and the connections past
/// the cap are answered 503 busy at once, so the HTTP side cannot hold the process's descriptors.
#[tokio::test(flavor = "multi_thread")]
async fn idle_connections_are_closed_and_the_connections_past_the_cap_are_refused() {
    let store = bare_store();
    let address = listen(&store).await;
    let cap = HttpConfig::default().max_connections;
    let mut held = Vec::new();
    for _ in 0..cap {
        held.push(tokio::net::TcpStream::connect(address).await.unwrap());
    }
    // Round six: past the cap a request is told `503 busy`, and `/healthz` is answered as health is.
    let (status, body) = get_closed(address, "/v1/status").await;
    assert_eq!((status, code(&body)), (503, json!("busy")), "past the cap: {body}");
    let (status, body) = get_closed(address, "/healthz").await;
    assert_eq!((status, body.as_str()), (200, "ok"), "health past the cap");
    let idle = HttpConfig::default().idle_timeout;
    tokio::time::sleep(idle + Duration::from_secs(1)).await;
    for stream in &mut held {
        let mut byte = [0u8; 1];
        let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut byte)).await;
        assert!(
            matches!(read, Ok(Ok(0)) | Ok(Err(_))),
            "an idle connection was not closed: {read:?}"
        );
    }
    let (status, _) = get_closed(address, "/healthz").await;
    assert_eq!(status, 200);
}

/// Item 9: an absolute-form target is judged by its own authority (RFC 9112, section 3.2.2).
#[tokio::test(flavor = "multi_thread")]
async fn an_absolute_form_target_is_judged_by_its_authority() {
    let store = bare_store();
    let address = listen(&store).await;
    let (status, body) = raw(
        address,
        "GET http://evil.example/v1/status HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!((status, code(&body)), (403, json!("host_not_allowed")), "{body}");
    let (status, _) = raw(
        address,
        "GET http://localhost:9/v1/status HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 200);
    // One rule for Host and Origin: no normal form of the url crate in either (127.1 is not 127.0.0.1).
    let (status, body) = raw(
        address,
        "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!((status, code(&body)), (403, json!("origin_not_allowed")), "{body}");
}

/// Item 1, as the review ran it: the server binary under `ulimit -n 256` with 300 connections to its read
/// API that send nothing. Flight still answers a call at once, and `/healthz` answers once the idle
/// connections are closed.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn half_open_connections_do_not_starve_flight_or_health() {
    let store = bare_store();
    let command = format!(
        "ulimit -n 256 && exec '{}' --listen 127.0.0.1:0 --http-listen 127.0.0.1:0 --store '{}' --catalog off --watchdog-seconds 0",
        env!("CARGO_BIN_EXE_tensorquill-server"),
        store.dir.path().display()
    );
    let state_home = tempfile::tempdir().unwrap();
    let mut child = std::process::Command::new("sh")
        .env("XDG_STATE_HOME", state_home.path())
        .arg("-c")
        .arg(command)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let out = child.stdout.take().unwrap();
    let (flight, http) = tokio::task::spawn_blocking(move || {
        use std::io::BufRead;
        let (mut flight, mut http) = (None, None);
        let mut lines = std::io::BufReader::new(out).lines();
        while flight.is_none() || http.is_none() {
            let line = lines.next().expect("the server ended").unwrap();
            if let Some(address) = line.trim().strip_prefix("tensorquill-server listening on ") {
                flight = Some(address.to_string());
            }
            if let Some(address) = line.trim().strip_prefix("tensorquill-server http on ") {
                http = Some(address.parse::<SocketAddr>().unwrap());
            }
        }
        // The rest of the server's standard output is read to its end: the server stops when a line it writes
        // there finds the pipe closed, and its URL line comes after the address line.
        std::thread::spawn(move || lines.for_each(drop));
        (flight, http)
    })
    .await
    .unwrap();
    let http = http.unwrap();
    let mut held = Vec::new();
    for _ in 0..300 {
        if let Ok(stream) = tokio::net::TcpStream::connect(http).await {
            held.push(stream);
        }
    }
    let began = Instant::now();
    // A refused connect is tried again for up to 10 s: under a build beside the test, the kernel's listen
    // queue was seen full once in 60 runs (ECONNREFUSED on macOS), a client's matter, not the server's.
    let endpoint = tonic::transport::Channel::from_shared(format!("http://{}", flight.unwrap()))
        .unwrap()
        .connect_timeout(Duration::from_secs(5));
    let channel = loop {
        match endpoint.connect().await {
            Ok(channel) => break channel,
            Err(error) if began.elapsed() < Duration::from_secs(10) => {
                eprintln!("Flight connect refused, tried again: {error}");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(error) => panic!("Flight takes a connection: {error}"),
        }
    };
    let mut client = arrow_flight::FlightClient::new(channel);
    let answered = tokio::time::timeout(Duration::from_secs(5), client.do_get(arrow_flight::Ticket::new("x"))).await;
    assert!(answered.is_ok(), "Flight did not answer within 5 s");
    assert!(
        began.elapsed() < Duration::from_secs(2),
        "Flight took {:?}",
        began.elapsed()
    );
    let deadline = Instant::now() + HttpConfig::default().idle_timeout + Duration::from_secs(10);
    loop {
        let (status, _) = get_closed(http, "/healthz").await;
        if status == 200 {
            break;
        }
        assert!(Instant::now() < deadline, "/healthz never answered 200 (last {status})");
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    drop(held);
    let _ = child.kill();
    let _ = child.wait();
}

/// Item 1: a request head that trickles in is closed at the header-read timeout, before the idle timeout.
#[tokio::test(flavor = "multi_thread")]
async fn a_head_that_trickles_in_is_closed_at_the_header_timeout() {
    let store = bare_store();
    let config = HttpConfig {
        store_id: Some("0123".into()),
        header_read_timeout: Duration::from_secs(1),
        idle_timeout: Duration::from_millis(600),
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store.store.clone(), "".into()))).unwrap());
    let mut slow = tokio::net::TcpStream::connect(address).await.unwrap();
    let began = Instant::now();
    let head = b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let mut closed = None;
    for byte in head.iter() {
        if slow.write_all(&[*byte]).await.is_err() {
            closed = Some(began.elapsed());
            break;
        }
        let mut answer = [0u8; 64];
        if let Ok(read) = tokio::time::timeout(Duration::from_millis(100), slow.read(&mut answer)).await {
            if matches!(read, Ok(0) | Err(_)) {
                closed = Some(began.elapsed());
                break;
            }
        }
    }
    let closed = closed.expect("the trickling head was never closed");
    assert!(
        closed >= Duration::from_millis(900) && closed < Duration::from_millis(2_500),
        "closed after {closed:?}"
    );
}

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Whether the server closes the connection within `within` (a read gives the end, or an error).
async fn closed_within(stream: &mut TcpStream, within: Duration) -> bool {
    let mut buf = [0u8; 4096];
    let end = tokio::time::Instant::now() + within;
    loop {
        match tokio::time::timeout_at(end, stream.read(&mut buf)).await {
            Err(_) => return false,
            Ok(Ok(0)) | Ok(Err(_)) => return true,
            Ok(Ok(_)) => continue,
        }
    }
}

const STATUS: &[u8] = b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";

const SLOW: &[u8] = b"GET /v1/runs/an-run/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";

/// Item 1: a connection kept alive after an ordinary request is closed at the idle timeout, so connections
/// with one request each do not hold the cap.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_kept_alive_after_a_request_is_closed_at_the_idle_timeout() {
    let store = store();
    let config = HttpConfig {
        max_connections: 3,
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let mut held = Vec::new();
    for _ in 0..3 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(STATUS).await.unwrap();
        assert_eq!(
            answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
            Some(200)
        );
        held.push(stream);
    }
    let began = Instant::now();
    for stream in &mut held {
        assert!(
            closed_within(stream, Duration::from_secs(4)).await,
            "kept open {:?} after its answer",
            began.elapsed()
        );
    }
    let mut fresh = TcpStream::connect(address).await.unwrap();
    fresh
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    assert_eq!(answer(&mut fresh, Duration::from_secs(5)).await.map(|a| a.0), Some(200));
}

/// Item 2: a connection whose first bytes are a blank line (which a parser skips) is closed at the header
/// timeout.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_that_sends_only_blank_lines_is_closed_at_the_header_timeout() {
    let store = store();
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(30),
            ..quick()
        },
        store.store.clone(),
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(b"\r\n\r\n").await.unwrap();
    assert!(closed_within(&mut stream, Duration::from_secs(4)).await);
}

/// Item 3 and two pipelined slow requests: requests sent in one write are each answered, however long
/// each takes against the timers.
#[tokio::test(flavor = "multi_thread")]
async fn pipelined_requests_are_each_answered_slow_ones_included() {
    let store = store();
    let address = listen_on(quick(), slow(&store, Duration::from_millis(2500)));
    for requests in [[STATUS, SLOW].concat(), [SLOW, SLOW].concat()] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(&requests).await.unwrap();
        for _ in 0..2 {
            assert_eq!(
                answer(&mut stream, Duration::from_secs(10)).await.map(|a| a.0),
                Some(200)
            );
        }
    }
}

/// A slow legitimate request, longer than every timer, is answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_slower_than_every_timer_is_answered() {
    let store = store();
    let address = listen_on(quick(), slow(&store, Duration::from_millis(2500)));
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(SLOW).await.unwrap();
    assert_eq!(
        answer(&mut stream, Duration::from_secs(10)).await.map(|a| a.0),
        Some(200)
    );
}

/// Item 4: heads that end in a bare LF are answered on a connection kept alive past the header timeout,
/// and a slow one too.
#[tokio::test(flavor = "multi_thread")]
async fn heads_ending_in_a_bare_lf_are_answered_on_a_kept_connection() {
    let store = store();
    let address = listen_on(quick(), slow(&store, Duration::from_millis(1500)));
    let mut stream = TcpStream::connect(address).await.unwrap();
    for _ in 0..5 {
        stream
            .write_all(b"GET /v1/status HTTP/1.1\nHost: 127.0.0.1\n\n")
            .await
            .unwrap();
        assert_eq!(
            answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
            Some(200)
        );
        tokio::time::sleep(Duration::from_millis(600)).await;
    }
    stream
        .write_all(b"GET /v1/runs/an-run/status HTTP/1.1\nHost: 127.0.0.1\n\n")
        .await
        .unwrap();
    assert_eq!(
        answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
        Some(200)
    );
}

/// HEAD is answered with no body, and the connection then idles out.
#[tokio::test(flavor = "multi_thread")]
async fn head_is_answered_without_a_body() {
    let store = store();
    let address = listen_on(quick(), store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"HEAD /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let mut seen = Vec::new();
    let mut buf = [0u8; 4096];
    let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
        .await
        .unwrap()
        .unwrap();
    seen.extend_from_slice(&buf[..read]);
    let text = String::from_utf8_lossy(&seen).to_string();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.ends_with("\r\n\r\n"), "a body came with HEAD: {text}");
    assert!(closed_within(&mut stream, Duration::from_secs(4)).await);
}

/// A client that sends its request and closes its side is answered, then the connection ends.
#[tokio::test(flavor = "multi_thread")]
async fn a_half_closed_connection_is_answered() {
    let store = store();
    let address = listen_on(quick(), store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(STATUS).await.unwrap();
    stream.shutdown().await.unwrap();
    assert_eq!(
        answer(&mut stream, Duration::from_secs(5)).await.map(|a| a.0),
        Some(200)
    );
    assert!(closed_within(&mut stream, Duration::from_secs(4)).await);
}

/// Item 9: a connection past the cap is told `503 busy` (round six: `/healthz` past the cap is
/// answered as health is, in `health_is_answered_over_the_connection_cap`).
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_past_the_cap_is_answered_busy() {
    let store = store();
    let config = HttpConfig {
        max_connections: 2,
        idle_timeout: Duration::from_secs(30),
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let _held = [
        TcpStream::connect(address).await.unwrap(),
        TcpStream::connect(address).await.unwrap(),
    ];
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut got = 0;
    for _ in 0..5 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        let _ = stream
            .write_all(b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await;
        if let Some((status, body)) = answer(&mut stream, Duration::from_secs(3)).await {
            assert_eq!(status, 503, "{body}");
            assert!(body.contains("\"busy\""), "{body}");
            got += 1;
        }
    }
    assert_eq!(got, 5, "a connection past the cap saw a reset, not the 503");
}

// --- Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four join
// (`b7947bb`) before its fix, but where the report says otherwise.

/// Item 2: requests sent in one write and then a half-close are each answered before the end.
#[tokio::test(flavor = "multi_thread")]
async fn pipelined_requests_then_a_half_close_are_each_answered() {
    let store = store();
    wide_rows(&store).await;
    let address = listen_on(quick(), store.store.clone());
    let read_all = |mut stream: TcpStream| async move {
        let mut seen = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(60), stream.read_to_end(&mut seen)).await;
        seen
    };
    for n in [2usize, 5, 10, 50, 500] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(&STATUS.repeat(n)).await.unwrap();
        stream.shutdown().await.unwrap();
        let seen = read_all(stream).await;
        let answers = String::from_utf8_lossy(&seen).matches("HTTP/1.1 200").count();
        assert_eq!(answers, n, "{n} pipelined");
    }
    let page = b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=40 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(&page.repeat(20)).await.unwrap();
    stream.shutdown().await.unwrap();
    let seen = read_all(stream).await;
    assert_eq!(
        String::from_utf8_lossy(&seen).matches("HTTP/1.1 200").count(),
        20,
        "20 pipelined wide pages"
    );
    // One request and a half-close: its whole page.
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    stream.shutdown().await.unwrap();
    let seen = read_all(stream).await;
    let text = String::from_utf8_lossy(&seen).to_string();
    let body = text.split_once("\r\n\r\n").unwrap().1;
    let page: Value = serde_json::from_str(body).unwrap_or_else(|_| panic!("a cut page of {} bytes", body.len()));
    assert!(page["rows"].as_array().unwrap().len() > 100);
}

/// Item 2: a request with a body (never one of this API's) and then a half-close is answered, and the
/// connection is closed by the header timeout: the body's bytes read as a head begun.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_with_a_body_then_a_half_close_is_answered_and_closed_at_the_header_timeout() {
    let store = store();
    let address = listen_on(quick(), store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"POST /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\n\r\nhello")
        .await
        .unwrap();
    stream.shutdown().await.unwrap();
    let began = Instant::now();
    let mut seen = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut seen)).await;
    let text = String::from_utf8_lossy(&seen).to_string();
    assert!(text.starts_with("HTTP/1.1 405"), "{text}");
    assert!(
        began.elapsed() < Duration::from_secs(4),
        "closed after {:?}",
        began.elapsed()
    );
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

/// Item 6: with every connection held on a partial head, a new `/healthz` is answered 200 (over the cap,
/// its head is read and it is answered as health always is).
#[tokio::test(flavor = "multi_thread")]
async fn health_is_answered_over_the_connection_cap() {
    let store = store();
    let address = listen_on(
        HttpConfig {
            max_connections: 16,
            header_read_timeout: Duration::from_secs(30),
            idle_timeout: Duration::from_secs(30),
            ..quick()
        },
        store.store.clone(),
    );
    let mut held = Vec::new();
    for _ in 0..16 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(b"GET /v1/sta").await.unwrap();
        held.push(stream);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut statuses = Vec::new();
    for _ in 0..10 {
        statuses.push(get(address, "/healthz", Duration::from_secs(3)).await.map(|(s, _)| s));
    }
    assert!(statuses.iter().all(|s| *s == Some(200)), "{statuses:?}");
    // And with a flood of silent connections past the cap beside them.
    let mut flood = Vec::new();
    for _ in 0..100 {
        if let Ok(stream) = TcpStream::connect(address).await {
            flood.push(stream);
        }
    }
    let mut statuses = Vec::new();
    for _ in 0..10 {
        statuses.push(get(address, "/healthz", Duration::from_secs(3)).await.map(|(s, _)| s));
    }
    assert!(statuses.iter().all(|s| *s == Some(200)), "with a flood: {statuses:?}");
    drop((held, flood));
}

// --- Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six join
// (`05d8470`) before its fix, but where the report says otherwise.

/// Item 5: `/healthz` past the cap is answered while the refusal places fill again and again with heads
/// that begin as health's and never end (`GET /heal`, a fresh batch every 250 ms): such a head gives way
/// to a new connection, oldest first; a whole `/healthz` head keeps its place. A poll whose head the server
/// has not read yet when the next batch lands is one more unfinished head to it and can be cut, so the test
/// asks for 18 of the 20 polls: on a 4-core CI runner beside six other tests one poll of 20 went unanswered
/// (Nov 29, 2026), and once here at load 210; alone on an idle machine all 20 are answered.
#[tokio::test(flavor = "multi_thread")]
async fn health_past_the_cap_is_answered_beside_unfinished_health_heads() {
    let store = store();
    let address = listen_on(
        HttpConfig {
            max_connections: 4,
            header_read_timeout: Duration::from_secs(60),
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let mut held = Vec::new();
    for _ in 0..4 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream.write_all(b"GET /v1/sta").await.unwrap();
        held.push(stream);
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let flood = tokio::spawn(async move {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(6) {
            let mut batch = Vec::new();
            for _ in 0..100 {
                if let Ok(mut stream) = TcpStream::connect(address).await {
                    let _ = stream.write_all(b"GET /heal").await;
                    batch.push(stream);
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
            drop(batch);
        }
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut statuses = Vec::new();
    for _ in 0..20 {
        statuses.push(get(address, "/healthz", Duration::from_secs(3)).await.map(|(s, _)| s));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    flood.abort();
    let answered = statuses.iter().filter(|s| **s == Some(200)).count();
    assert!(answered >= 18, "{statuses:?}");
    assert!(statuses.iter().all(|s| s.is_none() || *s == Some(200)), "{statuses:?}");
    drop(held);
}
