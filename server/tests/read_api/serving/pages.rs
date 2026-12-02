//! Pages of rows and of runs: page tokens, wide rows, parts out of order or not the server's, attempts, and
//! rows held by the ingest.

use super::*;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

fn put_bytes(dir: &std::path::Path, relative: &str, bytes: &[u8]) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn token(document: &Value) -> String {
    document.to_string().bytes().map(|byte| format!("{byte:02x}")).collect()
}

/// Item 4: a token's or a status's `written_at_ms` of i64::MIN is ordered, not negated.
#[tokio::test(flavor = "multi_thread")]
async fn a_written_time_of_the_lowest_i64_is_ordered_without_overflow() {
    let store = bare_store();
    put_bytes(
        store.dir.path(),
        "runs/a/watchdog.json",
        br#"{"written_at_ms": -9223372036854775808, "summary": "active", "ranks": []}"#,
    );
    put_bytes(
        store.dir.path(),
        "runs/b/watchdog.json",
        br#"{"written_at_ms": 5, "summary": "active", "ranks": []}"#,
    );
    let address = listen(&store).await;
    let (status, body) = get_closed(address, "/v1/runs").await;
    assert_eq!(status, 200, "{body}");
    let ids: Vec<Value> = serde_json::from_str::<Value>(&body).unwrap()["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].clone())
        .collect();
    assert_eq!(ids, [json!("b"), json!("a")]);
    let after = token(&json!({"v": 1, "q": "None|None", "w": i64::MIN, "r": "a"}));
    let (status, body) = get_closed(address, &format!("/v1/runs?page_token={after}")).await;
    assert_eq!(status, 200, "{body}");
}

/// Item 5: a file named like a part that is not one is passed over; a part that cannot be read is an
/// error only for the reads of its rows, and the run's pages still answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_foreign_part_name_is_passed_over_and_an_unreadable_part_fails_only_its_rows() {
    let store = bare_store();
    put_bytes(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 3}]}"#,
    );
    put_bytes(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-copy.parquet",
        b"junk",
    );
    put_bytes(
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
        let (status, body) = get_closed(address, path).await;
        assert_eq!(status, 200, "{path}: {body}");
    }
    put_bytes(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-00000000-00000003.parquet",
        b"",
    );
    let (status, body) = get_closed(address, "/v1/runs/an-run").await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = get_closed(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm").await;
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
    let store = bare_store();
    let address = listen(&store).await;
    for id in [
        "a".repeat(300),
        "a%2Fb".to_string(),
        "..".to_string(),
        "a%20b".to_string(),
    ] {
        let (status, body) = get_closed(address, &format!("/v1/runs/{id}")).await;
        assert_eq!((status, code(&body)), (404, json!("run_not_found")), "{id}: {body}");
    }
}

/// The rest: a rank has one spelling, and a rows token belongs to its run and rank.
#[tokio::test(flavor = "multi_thread")]
async fn a_rank_has_one_spelling_and_a_token_belongs_to_its_rank() {
    let store = bare_store();
    put_bytes(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        br#"{"written_at_ms": 5, "ranks": [{"rank": 0}, {"rank": 1}]}"#,
    );
    let address = listen(&store).await;
    for rank in ["00", "+0", "01"] {
        let (status, body) = get_closed(address, &format!("/v1/runs/an-run/ranks/{rank}/report")).await;
        assert_eq!((status, code(&body)), (400, json!("bad_parameter")), "{rank}: {body}");
    }
    // A token as the server gives one for rank 0's rows: taken there, refused on rank 1.
    let taken = token(&json!({"v": 1, "q": "an-run|0||None|None|resolved", "a": 1, "s": 0, "view": []}));
    let (status, body) = get_closed(address, &format!("/v1/runs/an-run/ranks/0/rows?page_token={taken}")).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = get_closed(address, &format!("/v1/runs/an-run/ranks/1/rows?page_token={taken}")).await;
    assert_eq!((status, code(&body)), (400, json!("bad_parameter")), "{body}");
}

/// Item 2: a page is cut at 16 MiB while it is built, and the pages together give every step once.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_of_wide_rows_is_cut_at_its_bytes_and_the_pages_give_every_row_once() {
    let store = bare_store();
    wide_blob_rows(&store).await;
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
        let (status, body) = get_closed(address, &path).await;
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

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Item 10: a part whose rows are not in step order (one another tool wrote) gives every row once, in
/// order, across pages.
#[tokio::test(flavor = "multi_thread")]
async fn a_part_out_of_order_gives_every_row_once_across_pages() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[5, 6, 7, 8, 9, 0, 1, 2, 3, 4])], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let mut steps = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..10 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=3{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(5)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(steps, (0..10).collect::<Vec<i64>>());
}

/// Page boundaries with `attempts=all`: every row of every attempt once, in the attempts' order.
#[tokio::test(flavor = "multi_thread")]
async fn pages_of_every_attempt_cross_the_attempts_boundary_once() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4])], 0, 4)
        .await
        .unwrap();
    let mut second = wide_batch(&[2, 3, 4, 5]);
    second = RecordBatch::try_new(second.schema(), {
        let mut columns = second.columns().to_vec();
        columns[2] = Arc::new(Int64Array::from(vec![2; 4]));
        columns
    })
    .unwrap();
    storage.write_part(RUN, 0, 2, &[second], 2, 5).await.unwrap();
    let address = listen_on(quick(), store.store.clone());
    let mut keys = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..10 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?attempts=all&page_size=4{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(5)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        keys.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| (row["attempt"].as_i64().unwrap(), row["step"].as_i64().unwrap())),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(
        keys,
        [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (2, 5)]
    );
}

/// The held seam: rows a rank's stream holds and has not stored are named in a read, from the ingest's own
/// counters (lane FR-4's `Ingest::held`).
#[tokio::test(flavor = "multi_thread")]
async fn rows_held_by_the_ingest_are_named_in_a_read() {
    use tensorquill_server::ingest::{Ingest, IngestConfig};
    let store = store();
    let config = IngestConfig {
        flush_steps: 1000,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(Storage::new(store.store.clone(), "".into()), config);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let flight = format!("http://{}", listener.local_addr().unwrap());
    let served = ingest.clone();
    tokio::spawn(async move {
        let _ = tensorquill_server::server::serve(listener, served, None, None, std::future::pending()).await;
    });
    let schema = Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("ts", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1; 5])),
            Arc::new(StringArray::from(vec![RUN; 5])),
            Arc::new(Int32Array::from(vec![0; 5])),
            Arc::new(Int64Array::from(vec![1; 5])),
            Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])),
            Arc::new(Float64Array::from(vec![0.5; 5])),
        ],
    )
    .unwrap();
    let mut put = lane_aa3_support::open(&flight, RUN, 0, schema).await;
    put.send(batch, 100).await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while ingest.held(RUN, 0).is_none() {
        assert!(Instant::now() < deadline, "the ingest never held the rows");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let held: Arc<dyn tensorquill_server::read::HeldRows> = ingest.clone();
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(
        http::start(
            listener,
            Arc::new(Api::new(quick(), store.store.clone(), "".into()).with_held(held)),
        )
        .unwrap(),
    );
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/series?kind=grad_norm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let (status, body) = answer(&mut stream, Duration::from_secs(10)).await.unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        series["held"],
        serde_json::json!({"rows": 5, "first_step": 0, "last_step": 4}),
        "{body}"
    );
    assert_eq!(series["stored_through"], Value::Null);
}

// --- Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six join
// (`05d8470`) before its fix, but where the report says otherwise.

/// Item 3: a full scan by page token returns every row, a row whose JSON is past 16 MiB among them: the
/// page that holds it alone still carries the token for the rest.
#[tokio::test(flavor = "multi_thread")]
async fn a_scan_returns_every_row_past_a_row_wider_than_a_page() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4])], 0, 4)
        .await
        .unwrap();
    a_row_of_at(&store, 17 * 1024 * 1024, 5).await;
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[6, 7, 8, 9])], 6, 9)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let mut steps = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..20 {
        let path = format!(
            "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=1000{}",
            token.as_ref().map_or(String::new(), |t| format!("&page_token={t}"))
        );
        let (status, body) = get(address, &path, Duration::from_secs(60)).await.unwrap();
        assert_eq!(status, 200);
        let page: Value = serde_json::from_str(&body).unwrap();
        steps.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["step"].as_i64().unwrap()),
        );
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(steps, (0..10).collect::<Vec<i64>>());
}

/// A part from step 0 to i64::MAX, and a `to_step` of i64::MIN: the rows a page can hold are counted without
/// overflow. Until Dec 2, 2026 a debug build panicked on each (the read's connection dropped with no answer) and a
/// release build counted the part as holding no row, so the page's memory was reserved too small.
#[tokio::test(flavor = "multi_thread")]
async fn steps_at_the_ends_of_i64_are_counted_without_overflow() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, i64::MAX])], 0, i64::MAX)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let steps = |body: &str| -> Vec<i64> {
        let page: Value = serde_json::from_str(body).unwrap();
        page["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["step"].as_i64().unwrap())
            .collect()
    };
    for (query, expected) in [
        ("page_size=10".to_string(), vec![0, i64::MAX]),
        ("page_size=10&from_step=1".to_string(), vec![i64::MAX]),
        (format!("page_size=10&to_step={}", i64::MIN), vec![]),
        (format!("page_size=10&from_step={}&to_step=1", i64::MIN), vec![0]),
    ] {
        let path = format!("/v1/runs/an-run/ranks/0/rows?columns=step&{query}");
        let (status, body) = get(address, &path, Duration::from_secs(60)).await.expect(&query);
        assert_eq!(status, 200, "{query}: {body}");
        assert_eq!(steps(&body), expected, "{query}");
    }
}

/// One part whose single row, at `step`, holds a string of `bytes` bytes.
async fn a_row_of_at(store: &Store, bytes: usize, step: i64) {
    let storage = Storage::new(store.store.clone(), "".into());
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let blob: String = (0..bytes).map(|at| (b'a' + (at % 23) as u8) as char).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![step])),
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(StringArray::from(vec![blob])),
        ],
    )
    .unwrap();
    storage.write_part(RUN, 0, 1, &[batch], step, step).await.unwrap();
}
