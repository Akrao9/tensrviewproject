//! Reports and statuses larger than the budget, the summary of a large report, `behind`, `/healthz` of a
//! missing store root, and store content that cannot be read.

use super::*;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

/// Item 7: a store whose root is gone is not healthy.
#[tokio::test(flavor = "multi_thread")]
async fn health_tells_a_missing_store_root_from_an_empty_store() {
    let store = bare_store();
    let address = listen(&store).await;
    assert_eq!(get_closed(address, "/healthz").await.0, 200);
    std::fs::remove_dir_all(store.dir.path()).unwrap();
    let (status, body) = get_closed(address, "/healthz").await;
    assert_eq!((status, code(&body)), (503, json!("store_unavailable")), "{body}");
    assert!(!body.contains("no answer within"), "{body}");
}

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Item 12: `behind` is written when the report is behind, and a report that is not is the document as
/// stored.
#[tokio::test(flavor = "multi_thread")]
async fn behind_is_written_only_when_the_report_is_behind() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let report = |text: &str| put(store.dir.path(), "runs/an-run/rank=0/incidents.json", text);
    let get = |path: &'static str| async move {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        answer(&mut stream, Duration::from_secs(5)).await.unwrap()
    };
    report(r#"{"attempt": 1, "last_step": 9, "incidents": []}"#);
    assert_eq!(
        get("/v1/runs/an-run/ranks/0/report").await.1,
        r#"{"attempt":1,"last_step":9,"incidents":[]}"#
    );
    report(r#"{"attempt": 1, "last_step": 4, "incidents": []}"#);
    assert_eq!(
        get("/v1/runs/an-run/ranks/0/report").await.1,
        r#"{"attempt":1,"last_step":4,"incidents":[],"behind":true}"#
    );
    report(r#"{"attempt": 1, "behind": "kept", "last_step": 9}"#);
    assert_eq!(
        get("/v1/runs/an-run/ranks/0/report").await.1,
        r#"{"attempt":1,"behind":"kept","last_step":9}"#
    );
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

/// A rank's incidents.json of about `bytes` bytes: `n` incidents of one kind, each with a long detail.
fn big_report(store: &Store, bytes: usize) {
    let entry = format!(
        r#"{{"kind": "loss_spike", "class": "training", "step": 1, "detail": "{}"}}"#,
        "x".repeat(900)
    );
    let n = bytes / (entry.len() + 1);
    let mut text = String::from(r#"{"attempt": 1, "last_step": 0, "incidents": ["#);
    text.push_str(&vec![entry; n].join(","));
    text.push_str("]}");
    put(store.dir.path(), "runs/an-run/rank=0/incidents.json", &text);
}

/// Item 4: a run's summary that reads a 30 MB incidents.json (its answer is a few hundred bytes) leaves
/// `/healthz` answering within 100 ms and the process within the formula, with two clients on it.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_summary_of_a_large_report_stays_small_and_leaves_health_answering() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 30_000_000);
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary_with_tmpdir(store.dir.path(), state.path());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline = resident(child.id());
    let loops: Vec<_> = (0..2)
        .map(|_| {
            tokio::spawn(async move {
                let began = Instant::now();
                while began.elapsed() < Duration::from_secs(11) {
                    let got = get(address, "/v1/runs/an-run", Duration::from_secs(60)).await;
                    assert_eq!(got.as_ref().map(|(s, _)| *s), Some(200), "{got:?}");
                }
            })
        })
        .collect();
    let sampler = tokio::spawn({
        let pid = child.id();
        async move {
            let mut peak = 0;
            let began = Instant::now();
            while began.elapsed() < Duration::from_secs(10) {
                peak = peak.max(resident(pid));
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            peak
        }
    });
    let (worst, polls) = health_while(address, Duration::from_secs(10)).await;
    let peak = sampler.await.unwrap();
    for client in loops {
        client.await.unwrap();
    }
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("HEALTH worst {worst:?} of {polls}");
    assert!(worst < HEALTH_BOUND, "the worst /healthz of {polls} took {worst:?}");
    // Two summaries at once, each holding a stream's buffer and its first incidents of each kind: far
    // below one copy of the document each.
    assert!(
        peak < baseline + 30_000_000,
        "peak {} MB over a baseline of {} MB",
        peak >> 20,
        baseline >> 20
    );
}

async fn store_parts(store: &Store) {
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[0, 1, 2])], 0, 2)
        .await
        .unwrap();
}

/// Item 4, as round seven has it: a report larger than the whole budget is served, written as it is read
/// (round six refused it with its size; round seven's item 4 reverses that: the store did not fail).
#[tokio::test(flavor = "multi_thread")]
async fn a_report_larger_than_the_budget_is_served_as_it_is_read() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 6_000_000);
    let address = listen_on(
        HttpConfig {
            body_budget: 4 * 1024 * 1024,
            ..quick()
        },
        store.store.clone(),
    );
    let (status, body) = get(address, "/v1/runs/an-run/ranks/0/report", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(status, 200, "{}", &body[..body.len().min(300)]);
    let report: Value = serde_json::from_str(&body).unwrap();
    assert!(report["incidents"].as_array().unwrap().len() > 1000);
}

/// Item 4: reports read one after another do not leave the process holding a copy of each: after eight
/// reads of a 20 MB report its resident memory is within three copies of the baseline (the allocator's
/// cache of large blocks is given back).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn reports_read_one_after_another_leave_no_memory_behind() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 20_000_000);
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary_with_tmpdir(store.dir.path(), state.path());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline = resident(child.id());
    for _ in 0..8 {
        let got = get(address, "/v1/runs/an-run/ranks/0/report", Duration::from_secs(60)).await;
        assert_eq!(got.as_ref().map(|(s, b)| (*s, b.len() > 19_000_000)), Some((200, true)));
    }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let after = resident(child.id());
    let _ = child.kill();
    let _ = child.wait();
    assert!(
        after < baseline + 60_000_000,
        "{} MB after, from {} MB",
        after >> 20,
        baseline >> 20
    );
}

/// Item 10: what a store holds that cannot be read as what the route needs is `503 store_unavailable`
/// naming it, on every route that answers with it: a truncated watchdog.json for /status, a broken
/// incidents.json for /report, a part that is not Parquet for series and rows; never 500.
#[tokio::test(flavor = "multi_thread")]
async fn unreadable_store_content_is_store_unavailable_on_every_route() {
    let store = store();
    store_parts(&store).await;
    put(
        store.dir.path(),
        "runs/an-run/watchdog.json",
        r#"{"written_at_ms": 5, "summary": "act"#,
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=0/incidents.json",
        r#"{"attempt": 1, "last_step": 9, "incidents": ["#,
    );
    put(
        store.dir.path(),
        "runs/an-run/rank=0/attempt=1/part-00000005-00000006.parquet",
        "not parquet",
    );
    let address = listen_on(quick(), store.store.clone());
    for path in [
        "/v1/runs/an-run/status",
        "/v1/runs/an-run/ranks/0/report",
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
        "/v1/runs/an-run/ranks/0/rows?columns=grad_norm",
    ] {
        let (status, body) = get(address, path, Duration::from_secs(10)).await.unwrap();
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, body["error"]["code"].as_str()),
            (503, Some("store_unavailable")),
            "{path}: {body}"
        );
    }
    // A summary needs no one document: it reads a broken one as absent, as the catalog does.
    for path in ["/v1/runs", "/v1/runs/an-run", "/v1/runs/an-run/incidents"] {
        assert_eq!(
            get(address, path, Duration::from_secs(10)).await.map(|(s, _)| s),
            Some(200),
            "{path}"
        );
    }
}

// --- Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six join
// (`05d8470`) before its fix, but where the report says otherwise.

/// GET `path` with `Connection: close`, read to its end: its status and its body, a chunked one decoded.
async fn get_to_end(address: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut seen = Vec::new();
    stream.read_to_end(&mut seen).await.unwrap();
    let at = seen.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let mut rest = &seen[at + 4..];
    if !head.contains("transfer-encoding: chunked") {
        return (status, String::from_utf8_lossy(rest).to_string());
    }
    let mut body = Vec::new();
    loop {
        let line = rest.windows(2).position(|w| w == b"\r\n").unwrap();
        let size = usize::from_str_radix(std::str::from_utf8(&rest[..line]).unwrap().trim(), 16).unwrap();
        rest = &rest[line + 2..];
        if size == 0 {
            break;
        }
        body.extend_from_slice(&rest[..size]);
        rest = &rest[size + 2..];
    }
    (status, String::from_utf8(body).unwrap())
}

/// Item 4: a report and a status larger than the whole budget are served, as stored (written compact):
/// they are streamed, a piece at a time.
#[tokio::test(flavor = "multi_thread")]
async fn a_report_and_a_status_larger_than_the_budget_are_served_as_stored() {
    let store = store();
    store_parts(&store).await;
    big_report(&store, 12_000_000);
    let status = format!(
        r#"{{"written_at_ms": 5, "summary": "active", "ranks": [{{"rank": 0, "last_step": 9}}], "pad": "{}"}}"#,
        "y".repeat(9_000_000)
    );
    put(store.dir.path(), "runs/an-run/watchdog.json", &status);
    let address = listen_on(
        HttpConfig {
            body_budget: 4 * 1024 * 1024,
            ..quick()
        },
        store.store.clone(),
    );
    let stored = std::fs::read_to_string(store.dir.path().join("runs/an-run/rank=0/incidents.json")).unwrap();
    let (status_code, body) = get_to_end(address, "/v1/runs/an-run/ranks/0/report").await;
    assert_eq!(status_code, 200, "{}", &body[..body.len().min(300)]);
    // Its `last_step` (0) is below the stored parts' (2): `behind` is written last.
    let compact = stored.replace(", ", ",").replace(": ", ":");
    assert_eq!(body, format!("{},\"behind\":true}}", &compact[..compact.len() - 1]));
    let (status_code, body) = get_to_end(address, "/v1/runs/an-run/status").await;
    assert_eq!(status_code, 200, "{}", &body[..body.len().min(300)]);
    assert_eq!(body, status.replace(", ", ",").replace(": ", ":"));
}
