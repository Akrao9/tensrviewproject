//! Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use serde_json::{json, Value};
use tensorquill_server::http::{self, Api, HttpConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const RUN: &str = "an-run";

struct Store {
    dir: tempfile::TempDir,
    store: Arc<dyn ObjectStore>,
}

fn store() -> Store {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    Store { dir, store }
}

fn put(dir: &std::path::Path, relative: &str, bytes: &[u8]) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

async fn listen(store: &Store) -> SocketAddr {
    let config = HttpConfig {
        store_id: Some("0123".into()),
        protocol: 5,
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store.store.clone(), "".into()))).unwrap());
    address
}

async fn raw(address: SocketAddr, request: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(20), stream.read_to_end(&mut answer)).await;
    let answer = String::from_utf8_lossy(&answer).to_string();
    let Some((head, body)) = answer.split_once("\r\n\r\n") else {
        return (0, answer);
    };
    let status = head.split(' ').nth(1).and_then(|code| code.parse().ok()).unwrap_or(0);
    (status, body.to_string())
}

async fn get(address: SocketAddr, path: &str) -> (u16, String) {
    raw(
        address,
        &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
    )
    .await
}

fn code(body: &str) -> Value {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|body| body.get("error").map(|e| e["code"].clone()))
        .unwrap_or(Value::Null)
}

fn token(document: &Value) -> String {
    document.to_string().bytes().map(|byte| format!("{byte:02x}")).collect()
}

/// Item 1: a connection that sends nothing is closed after the idle timeout, and the connections past
/// the cap are answered 503 busy at once, so the HTTP side cannot hold the process's descriptors.
#[tokio::test(flavor = "multi_thread")]
async fn idle_connections_are_closed_and_the_connections_past_the_cap_are_refused() {
    let store = store();
    let address = listen(&store).await;
    let cap = HttpConfig::default().max_connections;
    let mut held = Vec::new();
    for _ in 0..cap {
        held.push(tokio::net::TcpStream::connect(address).await.unwrap());
    }
    // Round six: past the cap a request is told `503 busy`, and `/healthz` is answered as health is.
    let (status, body) = get(address, "/v1/status").await;
    assert_eq!((status, code(&body)), (503, json!("busy")), "past the cap: {body}");
    let (status, body) = get(address, "/healthz").await;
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
    let (status, _) = get(address, "/healthz").await;
    assert_eq!(status, 200);
}

/// Item 4: a token's or a status's `written_at_ms` of i64::MIN is ordered, not negated.
#[tokio::test(flavor = "multi_thread")]
async fn a_written_time_of_the_lowest_i64_is_ordered_without_overflow() {
    let store = store();
    put(
        store.dir.path(),
        "runs/a/watchdog.json",
        br#"{"written_at_ms": -9223372036854775808, "summary": "active", "ranks": []}"#,
    );
    put(
        store.dir.path(),
        "runs/b/watchdog.json",
        br#"{"written_at_ms": 5, "summary": "active", "ranks": []}"#,
    );
    let address = listen(&store).await;
    let (status, body) = get(address, "/v1/runs").await;
    assert_eq!(status, 200, "{body}");
    let ids: Vec<Value> = serde_json::from_str::<Value>(&body).unwrap()["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].clone())
        .collect();
    assert_eq!(ids, [json!("b"), json!("a")]);
    let after = token(&json!({"v": 1, "q": "None|None", "w": i64::MIN, "r": "a"}));
    let (status, body) = get(address, &format!("/v1/runs?page_token={after}")).await;
    assert_eq!(status, 200, "{body}");
}

/// Item 5: a file named like a part that is not one is passed over; a part that cannot be read is an
/// error only for the reads of its rows, and the run's pages still answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_foreign_part_name_is_passed_over_and_an_unreadable_part_fails_only_its_rows() {
    let store = store();
    put(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 3}]}"#,
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-copy.parquet",
        b"junk",
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=0/incidents.json",
        br#"{"attempt": 1, "last_step": 3, "incidents": []}"#,
    );
    let address = listen(&store).await;
    for path in [
        "/v1/runs",
        "/v1/runs/an-run",
        "/v1/runs/an-run/ranks",
        "/v1/runs/an-run/ranks/0/report",
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
    ] {
        let (status, body) = get(address, path).await;
        assert_eq!(status, 200, "{path}: {body}");
    }
    put(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-00000000-00000003.parquet",
        b"",
    );
    let (status, body) = get(address, "/v1/runs/an-run").await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = get(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm").await;
    // Round six: what the store holds that cannot be read is `503 store_unavailable`, not `500`.
    assert_eq!((status, code(&body)), (503, json!("store_unavailable")), "{body}");
    // Item 6: the body names no local path; the log has the cause.
    assert!(!body.contains(&*store.dir.path().to_string_lossy()), "{body}");
    assert!(
        !body.contains("/private/") && !body.contains("/tmp/") && !body.contains("/var/"),
        "{body}"
    );
}

/// Item 6: an ID no run can have is run_not_found before the store is asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_id_no_run_can_have_is_not_found() {
    let store = store();
    let address = listen(&store).await;
    for id in [
        "a".repeat(300),
        "a%2Fb".to_string(),
        "..".to_string(),
        "a%20b".to_string(),
    ] {
        let (status, body) = get(address, &format!("/v1/runs/{id}")).await;
        assert_eq!((status, code(&body)), (404, json!("run_not_found")), "{id}: {body}");
    }
}

/// Item 7: a store whose root is gone is not healthy.
#[tokio::test(flavor = "multi_thread")]
async fn health_tells_a_missing_store_root_from_an_empty_store() {
    let store = store();
    let address = listen(&store).await;
    assert_eq!(get(address, "/healthz").await.0, 200);
    std::fs::remove_dir_all(store.dir.path()).unwrap();
    let (status, body) = get(address, "/healthz").await;
    assert_eq!((status, code(&body)), (503, json!("store_unavailable")), "{body}");
    assert!(!body.contains("no answer within"), "{body}");
}

/// Item 9: an absolute-form target is judged by its own authority (RFC 9112, section 3.2.2).
#[tokio::test(flavor = "multi_thread")]
async fn an_absolute_form_target_is_judged_by_its_authority() {
    let store = store();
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

/// The rest: a rank has one spelling, and a rows token belongs to its run and rank.
#[tokio::test(flavor = "multi_thread")]
async fn a_rank_has_one_spelling_and_a_token_belongs_to_its_rank() {
    let store = store();
    put(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        br#"{"written_at_ms": 5, "ranks": [{"rank": 0}, {"rank": 1}]}"#,
    );
    let address = listen(&store).await;
    for rank in ["00", "+0", "01"] {
        let (status, body) = get(address, &format!("/v1/runs/an-run/ranks/{rank}/report")).await;
        assert_eq!((status, code(&body)), (400, json!("bad_parameter")), "{rank}: {body}");
    }
    // A token as the server gives one for rank 0's rows: taken there, refused on rank 1.
    let taken = token(&json!({"v": 1, "q": "an-run|0||None|None|resolved", "a": 1, "s": 0, "view": []}));
    let (status, body) = get(address, &format!("/v1/runs/an-run/ranks/0/rows?page_token={taken}")).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = get(address, &format!("/v1/runs/an-run/ranks/1/rows?page_token={taken}")).await;
    assert_eq!((status, code(&body)), (400, json!("bad_parameter")), "{body}");
}

/// Item 8: a logged scalar is what Python's `evidence.scalar_series` gives on the same rows. The rows are
/// those `flight.record_to_row` made on Nov 28, 2026 of four records whose `scalars` were `{"loss": 2.0}`,
/// `{"loss": 1.5, "big": 2**53 + 1}`, `{"loss": 1.0, "flag": True}` and `{"flag": True}`: the column holds
/// `big` rounded, and `extra_json` holds it exactly and `flag`. `scalar_series` of that store gave
/// `{"loss": [[0, 2.0], [1, 1.5], [2, 1.0]], "big": [[1, 9007199254740993]], "flag": [[2, true], [3, true]]}`.
#[tokio::test(flavor = "multi_thread")]
async fn a_scalar_in_extra_json_is_read_as_python_reads_it() {
    use arrow::datatypes::{DataType, Field, Schema};
    let store = store();
    let map = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Utf8, false),
                    Field::new("value", DataType::Float64, true),
                ]
                .into(),
            ),
            false,
        )),
        false,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", map, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]));
    let rows = concat!(
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 0, "scalars": {"loss": 2.0}, "extra_json": null}"#,
        "\n",
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 1, "scalars": {"loss": 1.5, "big": 9007199254740992.0}, "extra_json": "{\"scalars\":{\"big\":9007199254740993}}"}"#,
        "\n",
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 2, "scalars": {"loss": 1.0}, "extra_json": "{\"scalars\":{\"flag\":true}}"}"#,
        "\n",
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 3, "scalars": {}, "extra_json": "{\"scalars\":{\"flag\":true}}"}"#,
        "\n",
    );
    let batch = arrow::json::ReaderBuilder::new(schema)
        .build(std::io::Cursor::new(rows))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let storage = tensorquill_server::storage::Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[batch], 0, 3).await.unwrap();
    let address = listen(&store).await;
    for (name, wanted) in [
        ("loss", "[[0,2.0],[1,1.5],[2,1.0]]"),
        ("big", "[[1,9007199254740993]]"),
        ("flag", "[[2,true],[3,true]]"),
    ] {
        let (status, body) = get(
            address,
            &format!("/v1/runs/an-run/ranks/0/series?kind=scalar&name={name}"),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let points = body
            .split_once("\"points\":")
            .unwrap()
            .1
            .split_once(",\"downsampled\"")
            .unwrap()
            .0;
        assert_eq!(points, wanted, "{name}");
    }
}

/// Item 10: at its stop the read API takes no connection, waits its grace for what is open, and then the
/// connections left are closed, the runtime with them.
#[tokio::test(flavor = "multi_thread")]
async fn the_read_api_stops_within_its_grace_and_closes_what_is_left() {
    let store = store();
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
    assert_eq!(get(address, "/healthz").await.0, 200);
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
    assert!(tokio::net::TcpStream::connect(address).await.is_err() || get(address, "/healthz").await.0 == 0);
}

/// Item 1, as the review ran it: the server binary under `ulimit -n 256` with 300 connections to its read
/// API that send nothing. Flight still answers a call at once, and `/healthz` answers once the idle
/// connections are closed.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn half_open_connections_do_not_starve_flight_or_health() {
    let store = store();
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
        let (status, _) = get(http, "/healthz").await;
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

/// A rank of 1,200 rows in three parts of 400, each row with a string of 20,000 bytes: about 24 MB of
/// JSON for a scan of every row.
async fn wide_rows(store: &Store) {
    use arrow::array::{Int32Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    let storage = tensorquill_server::storage::Storage::new(store.store.clone(), "".into());
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("blob", DataType::Utf8, true),
    ]));
    for first in [0i64, 400, 800] {
        let steps: Vec<i64> = (first..first + 400).collect();
        let blobs: Vec<String> = steps.iter().map(|step| format!("{step:08}").repeat(2_500)).collect();
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![RUN; 400])),
                Arc::new(Int32Array::from(vec![0; 400])),
                Arc::new(Int64Array::from(vec![1; 400])),
                Arc::new(Int64Array::from(steps)),
                Arc::new(StringArray::from(blobs)),
            ],
        )
        .unwrap();
        storage
            .write_part(RUN, 0, 1, &[batch], first, first + 399)
            .await
            .unwrap();
    }
}

/// Item 2: a page is cut at 16 MiB while it is built, and the pages together give every step once.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_of_wide_rows_is_cut_at_its_bytes_and_the_pages_give_every_row_once() {
    let store = store();
    wide_rows(&store).await;
    let address = listen(&store).await;
    let mut steps: Vec<i64> = Vec::new();
    let mut token: Option<String> = None;
    let mut pages = 0;
    loop {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000{}",
            token
                .as_ref()
                .map_or(String::new(), |token| format!("&page_token={token}"))
        );
        let (status, body) = get(address, &path).await;
        assert_eq!(status, 200, "{}", &body[..body.len().min(300)]);
        assert!(
            body.len() <= tensorquill_server::read::PAGE_BYTES + 64 * 1024,
            "a page of {} bytes",
            body.len()
        );
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        pages += 1;
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if pages == 1 {
            assert!(token.is_some(), "the first page holds every row");
        }
        if token.is_none() {
            break;
        }
    }
    assert!(pages >= 2);
    assert_eq!(steps, (0..1200).collect::<Vec<i64>>());
}

/// Items 1 and 2 (round four: the permit split): a large body holds its share of the bodies' budget until
/// it has been handed to the connection or the connection is gone. With a budget of one wide page, a client
/// that asks for a wide page and never reads it keeps the next wide page busy until its connection is
/// closed, by the write timeout (2 s here), not the idle timeout (1 s here); a small answer is never kept
/// waiting by it.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_stops_reading_holds_its_read_until_the_write_timeout() {
    let store = store();
    wide_rows(&store).await;
    let config = HttpConfig {
        store_id: Some("0123".into()),
        max_reads: 1,
        body_budget: 17 * 1024 * 1024,
        busy_after: Duration::from_millis(200),
        idle_timeout: Duration::from_secs(1),
        write_timeout: Duration::from_secs(2),
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store.store.clone(), "".into()))).unwrap());
    const WIDE: &str = "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000";
    let mut stalled = tokio::net::TcpStream::connect(address).await.unwrap();
    stalled
        .write_all(format!("GET {WIDE} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let began = Instant::now();
    // The stalled page is built (its first bytes are on the socket) before the others ask: under load a
    // debug build takes longer than `busy_after` to build it, and the one read permit is held meanwhile.
    let mut first = [0u8; 1];
    tokio::time::timeout(Duration::from_secs(20), stalled.peek(&mut first))
        .await
        .expect("the stalled page was never built")
        .unwrap();
    let (status, body) = get(address, WIDE).await;
    assert_eq!(
        (status, code(&body)),
        (503, json!("busy")),
        "{}",
        &body[..body.len().min(200)]
    );
    assert_eq!(
        get(address, "/v1/runs/an-run").await.0,
        200,
        "a small answer waited for the budget"
    );
    let freed = loop {
        let (status, _) = get(address, WIDE).await;
        if status == 200 {
            break began.elapsed();
        }
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "the stalled read was never let go"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        freed >= Duration::from_millis(1_800),
        "let go after {freed:?}: before the write timeout"
    );
    // Round six: the write timeout counts from the client's last acknowledged bytes, looked at each
    // second; under a build beside the test the release came at 6.3 s once in 20 runs.
    assert!(freed < Duration::from_secs(12), "let go after {freed:?}");
    drop(stalled);
}

/// Item 1: a request head that trickles in is closed at the header-read timeout, before the idle timeout.
#[tokio::test(flavor = "multi_thread")]
async fn a_head_that_trickles_in_is_closed_at_the_header_timeout() {
    let store = store();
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
