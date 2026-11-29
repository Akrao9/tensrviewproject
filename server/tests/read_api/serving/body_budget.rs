//! The bodies' budget: wide pages that are not taken, slow and steady readers, waiters and holders, and the
//! write timeout.

use super::*;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

/// Items 1 and 2 (round four: the permit split): a large body holds its share of the bodies' budget until
/// it has been handed to the connection or the connection is gone. With a budget of one wide page, a client
/// that asks for a wide page and never reads it keeps the next wide page busy until its connection is
/// closed, by the write timeout (2 s here), not the idle timeout (1 s here); a small answer is never kept
/// waiting by it.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_stops_reading_holds_its_read_until_the_write_timeout() {
    let store = bare_store();
    wide_blob_rows(&store).await;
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
    let (status, body) = get_closed(address, WIDE).await;
    assert_eq!(
        (status, code(&body)),
        (503, json!("busy")),
        "{}",
        &body[..body.len().min(200)]
    );
    assert_eq!(
        get_closed(address, "/v1/runs/an-run").await.0,
        200,
        "a small answer waited for the budget"
    );
    let freed = loop {
        let (status, _) = get_closed(address, WIDE).await;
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

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Item 7: clients that ask for wide pages and do not take them leave the reads of the store free: a
/// listing and a status are answered meanwhile.
#[tokio::test(flavor = "multi_thread")]
async fn clients_that_do_not_take_wide_pages_leave_small_answers_free() {
    let store = store();
    wide_rows(&store).await;
    let config = HttpConfig {
        max_reads: 1,
        busy_after: Duration::from_millis(300),
        write_timeout: Duration::from_secs(30),
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let mut stalled = Vec::new();
    for _ in 0..4 {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(
                b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
            .await
            .unwrap();
        stalled.push(stream);
    }
    // Round six: each stalled page is built, or refused, before the small answers are asked for (its
    // first bytes are on its socket): under a build beside the test a debug build of a page outlasted
    // the 2 s this waited, and held the one read permit.
    for stream in &mut stalled {
        let mut first = [0u8; 1];
        let _ = tokio::time::timeout(Duration::from_secs(30), stream.peek(&mut first)).await;
    }
    for path in ["/v1/runs", "/v1/runs/an-run", "/v1/runs/an-run/status"] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let got = answer(&mut stream, Duration::from_secs(5)).await;
        assert_eq!(got.as_ref().map(|a| a.0), Some(200), "{path}: {got:?}");
    }
    drop(stalled);
}

/// Item 7: a slow honest client, taking 1 MiB at a time with pauses a quarter of the write timeout, is
/// given its whole page (round five: the pause was three quarters of it). (Taking 128 KiB at a time it is not, here: the client's kernel reopens its
/// window only once a good part of its buffer has been read, so the server sees no progress for longer
/// than the write timeout. The report gives the threshold measured.)
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_client_that_keeps_taking_gets_its_whole_page() {
    let store = store();
    wide_rows(&store).await;
    let config = HttpConfig {
        write_timeout: Duration::from_secs(6),
        idle_timeout: Duration::from_secs(1),
        ..quick()
    };
    let address = listen_on(config, store.store.clone());
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=120 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut seen = Vec::new();
    loop {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let mut buf = vec![0u8; 1024 * 1024];
        let mut taken = 0;
        let mut ended = false;
        while taken < buf.len() {
            match tokio::time::timeout(Duration::from_millis(50), stream.read(&mut buf[taken..])).await {
                Ok(Ok(0)) => {
                    ended = true;
                    break;
                }
                Ok(Ok(read)) => taken += read,
                Ok(Err(_)) => {
                    ended = true;
                    break;
                }
                Err(_) => break,
            }
        }
        seen.extend_from_slice(&buf[..taken]);
        if ended {
            break;
        }
    }
    let text = String::from_utf8_lossy(&seen).to_string();
    let body = text.split_once("\r\n\r\n").map(|(_, body)| body).unwrap_or("");
    let page: Value = serde_json::from_str(body).unwrap_or_else(|_| panic!("a cut page of {} bytes", body.len()));
    assert_eq!(page["rows"].as_array().unwrap().len(), 120);
}

// --- Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four join
// (`b7947bb`) before its fix, but where the report says otherwise.

/// A server on a port of its own, with its `Api` kept to look at what the budget holds.
fn listen_api(config: HttpConfig, store: Arc<dyn ObjectStore>) -> (SocketAddr, Arc<Api>) {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Arc::new(Api::new(config, store, "".into()));
    std::mem::forget(http::start(listener, Arc::clone(&api)).unwrap());
    (address, api)
}

/// When what the budget holds first meets `ready`, looked at every 20 ms until `until`; none by then.
async fn budget_when(api: &Api, until: Instant, ready: impl Fn(&BudgetSeen) -> bool) -> Option<Instant> {
    while Instant::now() < until {
        if ready(&api.budget_seen()) {
            return Some(Instant::now());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    None
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

/// The write timeout closes a connection `write_timeout` after its client's kernel last took bytes, which
/// it does at once on loopback (the receive buffer fills as the answer begins), looked at once a second
/// while a write waits; and its share comes back as hyper drops the answer. `CLOSE_SLACK` is what a
/// runner slower than this Mac (a 4-core Linux runner, two to three times slower) may add to that
/// second's look and the drop by its scheduling.
const CLOSE_SLACK: Duration = Duration::from_secs(10);

// --- Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four join
// (`b7947bb`) before its fix, but where the report says otherwise.

/// Whether the server closes the connection within `within` (a read gives the end, or an error).
/// Whether the server has closed `stream`: what it holds is read until its end or a reset, which must come
/// before the whole answer (its head and `Content-Length`) is read and within 20 s. The client's kernel
/// may have taken megabytes of the answer before the close (1.2 to 2.6 MB on loopback with default
/// buffers, Nov 29, 2026); a client that reads the whole answer was not closed.
async fn closed_once_drained(stream: &mut TcpStream) -> bool {
    let mut buf = vec![0u8; 64 * 1024];
    let mut seen: Vec<u8> = Vec::new();
    let mut taken = 0usize;
    let mut whole: Option<usize> = None;
    let end = Instant::now() + Duration::from_secs(20);
    while Instant::now() < end {
        match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(0)) | Ok(Err(_)) => return whole.is_none_or(|whole| taken < whole),
            Ok(Ok(read)) => {
                taken += read;
                if whole.is_none() {
                    seen.extend_from_slice(&buf[..read]);
                    if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
                        let length: usize = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
                            .unwrap_or(0);
                        whole = Some(at + 4 + length);
                    }
                }
                if whole.is_some_and(|whole| taken >= whole) {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    false
}

/// The server binary on `store` with the read API on a free port, its catalog off; its process, and the
/// read API's address.
// The caller kills and waits for the process it is given.
#[allow(clippy::zombie_processes)]
fn spawn_binary(store: &FsPath, state: &FsPath) -> (std::process::Child, SocketAddr) {
    use std::io::BufRead;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state)
        .env("XDG_CACHE_HOME", state)
        .args([
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            "127.0.0.1:0",
            "--catalog",
            "off",
            "--watchdog-seconds",
            "0",
            "--store",
        ])
        .arg(store)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    loop {
        let line = lines.next().unwrap().unwrap();
        if let Some(address) = line.strip_prefix("tensorquill-server http on ") {
            let address = address.parse().unwrap();
            // The rest of the server's standard output is read to its end: the server stops when a line it writes there
            // finds the pipe closed, and its URL line comes after the address line (seen on CI's Linux runner).
            std::thread::spawn(move || lines.for_each(drop));
            return (child, address);
        }
    }
}

/// The sizes of every file under `dir`.
fn walk(dir: &FsPath) -> Vec<u64> {
    let mut sizes = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let meta = entry.metadata().unwrap();
        if meta.is_dir() {
            sizes.extend(walk(&entry.path()));
        } else {
            sizes.push(meta.len());
        }
    }
    sizes
}

/// Item 1: 120 connections that ask for a 16 MiB page each and never read it keep the server under the
/// bound the module states (`http::memory_bound`), measured on the process.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn wide_pages_nobody_reads_stay_within_the_stated_memory_bound() {
    let store = store();
    wide_rows(&store).await;
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary(store.dir.path(), state.path());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let baseline = resident(child.id());
    let mut stalled = Vec::new();
    for _ in 0..120 {
        // A refused connect is tried again for up to 10 s: under a build beside the test the listen queue
        // was seen full once in 20 runs (ECONNREFUSED on macOS), for about 2 s on a loaded debug build.
        let mut tries = 0;
        let mut stream = loop {
            match TcpStream::connect(address).await {
                Ok(stream) => break stream,
                Err(error) if tries < 200 => {
                    tries += 1;
                    eprintln!("connect refused, tried again: {error}");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Err(error) => panic!("the read API takes no connection: {error}"),
            }
        };
        stream
            .write_all(
                b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
            .await
            .unwrap();
        stalled.push(stream);
    }
    let mut peak = 0;
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(8) {
        peak = peak.max(resident(child.id()));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let _ = child.kill();
    let _ = child.wait();

    let largest = walk(store.dir.path()).into_iter().max().unwrap_or(0);
    let bound = http::memory_bound(&HttpConfig::default(), 4 * (largest as usize + 256 * 20_100)) as u64;
    eprintln!(
        "baseline {} MB, peak {} MB, bound {} MB",
        baseline >> 20,
        peak >> 20,
        bound >> 20
    );
    assert!(
        peak <= baseline + bound,
        "peak {} MB over a baseline of {} MB, against a bound of {} MB",
        peak >> 20,
        baseline >> 20,
        bound >> 20
    );
    drop(stalled);
}

/// Item 5, as round eight's one rule has it: a client that takes nothing keeps its share of the bodies'
/// budget until the write timeout closes it; a wide page that waits meanwhile is `503 busy`, and served
/// once the share is back. (Before round eight the holder was cut after `reclaim_after`, 1 s, for the
/// waiting page.)
///
/// Round nine: the holder has default buffers, so its kernel takes 1.2 to 2.6 MB of the answer at once
/// (loopback, this Mac, 40 runs) and the write timeout counts from then: the close came 4.002 to 4.006 s
/// after the answer's head. The waiter is refused only while the share is held through its ask (checked:
/// `Api::budget_seen`, one holder before and after and nothing given back between: the holder holds 7.8
/// MB of the overdraft lane, and a 16 MiB page needs 25.8 MB of it, more than the 17.8 MB lane holds); the
/// close is waited for as the share comes back, within the rule's time and `CLOSE_SLACK`; and the holder
/// is then seen closed by reading until its end, which must come before the whole answer. Where the share
/// was not held through the ask (a runner slower than the timeout), the scene is set again with twice it.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_takes_nothing_keeps_its_budget_until_the_write_timeout() {
    let store = store();
    wide_rows(&store).await;
    let mut write_timeout = Duration::from_secs(4);
    for _ in 0..4 {
        let (address, api) = listen_api(
            HttpConfig {
                body_budget: 17 * 1024 * 1024,
                busy_after: Duration::from_secs(1),
                write_timeout,
                idle_timeout: Duration::from_secs(60),
                ..quick()
            },
            store.store.clone(),
        );
        const WIDE: &[u8] =
            b"GET /v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        let ask = || async {
            let mut waiting = TcpStream::connect(address).await.unwrap();
            waiting.write_all(WIDE).await.unwrap();
            let mut head = vec![0u8; 12];
            let _ = tokio::time::timeout(Duration::from_secs(20), waiting.read_exact(&mut head)).await;
            String::from_utf8_lossy(&head).to_string()
        };
        let mut idle = TcpStream::connect(address).await.unwrap();
        idle.write_all(WIDE).await.unwrap();
        let mut first = [0u8; 12];
        let _ = tokio::time::timeout(Duration::from_secs(30), async {
            while idle.peek(&mut first).await.unwrap_or(12) < 12 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        let head = Instant::now();
        assert!(
            first.starts_with(b"HTTP/1.1 200"),
            "{:?}",
            String::from_utf8_lossy(&first)
        );
        let held = api.budget_seen();
        let refused = ask().await;
        let after = api.budget_seen();
        if held.holders != 1 || after.holders != 1 || after.given_back != held.given_back {
            // The share came back before or during the ask: this runner took longer than the write timeout to
            // ask; the scene is set again with twice the timeout.
            write_timeout *= 2;
            continue;
        }
        assert!(
            refused.starts_with("HTTP/1.1 503"),
            "while the share was held: {refused:?} {held:?}"
        );
        let closed = budget_when(
            &api,
            head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
            |seen| seen.holders == 0 && seen.used == 0 && seen.over == 0,
        )
        .await;
        assert!(
            closed.is_some(),
            "the client that took nothing kept its share: {:?}",
            api.budget_seen()
        );
        assert!(
            closed_once_drained(&mut idle).await,
            "the client that took nothing was never closed"
        );
        let served = ask().await;
        assert!(
            served.starts_with("HTTP/1.1 200"),
            "once the share was back: {served:?}"
        );
        return;
    }
    panic!("no try held the share through the waiter's ask, up to a write timeout of {write_timeout:?}");
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

/// A connection with a small receive buffer, its request sent.
async fn small_window(address: SocketAddr, buffer: u32, request: &[u8]) -> TcpStream {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.set_recv_buffer_size(buffer).unwrap();
    let mut stream = socket.connect(address).await.unwrap();
    stream.write_all(request).await.unwrap();
    stream
}

/// The status of the answer that begins on `stream`, seen without taking any of its bytes (a peek), when
/// its head's first 12 bytes have come within `within`.
async fn head_status(stream: &mut TcpStream, within: Duration) -> Option<u16> {
    let end = Instant::now() + within;
    let mut head = [0u8; 12];
    while Instant::now() < end {
        match tokio::time::timeout(Duration::from_secs(1), stream.peek(&mut head)).await {
            Ok(Ok(12)) => return String::from_utf8_lossy(&head[9..12]).parse().ok(),
            Ok(Ok(0)) | Ok(Err(_)) => return None,
            _ => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    }
    None
}

/// A connection asking `path` through a receive buffer of `buffer` bytes whose answer began `200`, asked
/// again while it is refused (a holder can be `503 busy` while another's page is built), for at most 60 s;
/// and when its answer's head came.
async fn holder(address: SocketAddr, buffer: u32, path: &str) -> (TcpStream, Instant) {
    let began = Instant::now();
    loop {
        let mut stream = small_window(address, buffer, &get_request(path)).await;
        if head_status(&mut stream, Duration::from_secs(30)).await == Some(200) {
            return (stream, Instant::now());
        }
        assert!(began.elapsed() < Duration::from_secs(60), "no answer began 200 in 60 s");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Reads a connection at `rate` bytes a second, `chunk` at a time, for `during`; gives the bytes taken and
/// how it ended (`None` while still open).
async fn trickle(
    mut stream: TcpStream,
    rate: usize,
    chunk: usize,
    during: Duration,
) -> (usize, Option<std::io::ErrorKind>) {
    let began = Instant::now();
    let mut taken = 0;
    let mut buf = vec![0u8; chunk];
    while began.elapsed() < during {
        match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(0)) => return (taken, Some(std::io::ErrorKind::UnexpectedEof)),
            Ok(Ok(read)) => {
                taken += read;
                tokio::time::sleep(Duration::from_secs_f64(read as f64 / rate as f64)).await;
            }
            Ok(Err(error)) => return (taken, Some(error.kind())),
            Err(_) => {}
        }
    }
    (taken, None)
}

const WIDE: &str = "/v1/runs/an-run/ranks/0/rows?columns=blob&page_size=10000";

const ONE_ROW: &str = "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=1";

/// Item 1: a page of one row is answered while three 16 MiB pages are read at 100 KiB/s and another wide
/// page waits for the budget: no refusal over 20 s.
#[tokio::test(flavor = "multi_thread")]
async fn a_one_row_page_is_answered_while_three_wide_pages_are_read_slowly() {
    let store = store();
    wide_rows(&store).await;
    let (address, api) = listen_api(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    // The three readers hold their shares before the one-row pages are asked, each asked until its answer
    // begins: while two 16 MiB pages are built at once they hold the whole shared lane (each half of it,
    // what such a page holds: 36.4 MB measured), and a one-row page is then rightly refused (round nine,
    // under four copies of this file at once).
    let mut readers = Vec::new();
    for _ in 0..3 {
        let (stream, _) = holder(address, 65536, WIDE).await;
        readers.push(tokio::spawn(trickle(
            stream,
            100 * 1024,
            16 * 1024,
            // Past the test's end: the readers are stopped there.
            Duration::from_secs(120),
        )));
    }
    let held = api.budget_seen();
    assert_eq!(held.holders, 3, "{held:?}");
    let waiting = tokio::spawn(async move {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(20) {
            let _ = get(address, WIDE, Duration::from_secs(30)).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    let began = Instant::now();
    let mut refused = Vec::new();
    let mut asked = 0;
    while began.elapsed() < Duration::from_secs(20) {
        asked += 1;
        let got = get(address, ONE_ROW, Duration::from_secs(10))
            .await
            .map(|(status, _)| status);
        if got != Some(200) {
            refused.push((began.elapsed().as_secs_f64(), got));
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    waiting.abort();
    assert_eq!(
        api.budget_seen().holders,
        3,
        "a reader's share came back during the test"
    );
    for reader in readers {
        reader.abort();
    }
    assert!(
        refused.is_empty(),
        "{} of {asked} one-row pages refused: {refused:?}",
        refused.len()
    );
}

/// One part whose single row holds a string of `bytes` bytes.
async fn a_row_of(store: &Store, bytes: usize) {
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
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(StringArray::from(vec![blob])),
        ],
    )
    .unwrap();
    storage.write_part(RUN, 0, 1, &[batch], 0, 0).await.unwrap();
}

/// Item 2: clients that each ask for a page whose one row is larger than the whole budget are each
/// answered, in turn: none holds a share or a permit while it waits for more.
#[tokio::test(flavor = "multi_thread")]
async fn pages_of_a_row_wider_than_the_budget_are_each_answered() {
    let store = store();
    a_row_of(&store, 30 * 1024 * 1024).await;
    let address = listen_on(
        HttpConfig {
            body_budget: 36 * 1024 * 1024,
            // Each read of the row runs alone and takes seconds in a debug build under a build beside it:
            // the waits here are long so that what is shown is that none deadlocks (on a54b24b two such
            // requests each held a share and waited for the other's).
            busy_after: Duration::from_secs(10),
            write_timeout: Duration::from_secs(30),
            ..quick()
        },
        store.store.clone(),
    );
    let clients: Vec<_> = (0..3)
        .map(|_| {
            tokio::spawn(async move {
                let mut statuses = Vec::new();
                for _ in 0..3 {
                    statuses.push(
                        get(
                            address,
                            "/v1/runs/an-run/ranks/0/rows?columns=blob",
                            Duration::from_secs(60),
                        )
                        .await
                        .map(|(s, _)| s),
                    );
                }
                statuses
            })
        })
        .collect();
    let mut all = Vec::new();
    for client in clients {
        all.extend(client.await.unwrap());
    }
    assert!(all.iter().all(|status| *status == Some(200)), "{all:?}");
}

/// Item 5 (a), as round eight's one rule has it: with three holders that take nothing and one page that
/// waits, no holder is cut for the waiter, which is `503 busy`; the three are closed by the write timeout,
/// and the page is then served. (Before round eight one holder, the stalest, was cut for the waiter.)
///
/// The waiter must be refused only while the three shares are held through its whole ask (three answers
/// of 16.77 MB hold 50.3 MB of the shared lane, and a 16 MiB page takes half of 64 MiB from it: 83.9 MB
/// do not fit in 67.1 MB). The test checks that they were (`Api::budget_seen`: three holders before
/// and after, nothing given back between); where they were not, the runner took longer than the write
/// timeout to open the three, and the scene is set again with twice the timeout. Round nine: on CI a
/// runner that slow served the waiter beside holders already closed.
#[tokio::test(flavor = "multi_thread")]
async fn a_waiter_cuts_no_holder() {
    let store = store();
    wide_rows(&store).await;
    let mut write_timeout = Duration::from_secs(5);
    for _ in 0..4 {
        let (address, api) = listen_api(
            HttpConfig {
                write_timeout,
                idle_timeout: Duration::from_secs(60),
                busy_after: Duration::from_secs(1),
                ..quick()
            },
            store.store.clone(),
        );
        let mut holders = Vec::new();
        let mut last_head = Instant::now();
        for _ in 0..3 {
            let (stream, head) = holder(address, 4096, WIDE).await;
            holders.push(stream);
            last_head = head;
        }
        let held = api.budget_seen();
        let refused = get(address, WIDE, Duration::from_secs(30)).await.map(|(s, _)| s);
        let after = api.budget_seen();
        if held.holders < 3 || after.holders < 3 || after.given_back != held.given_back {
            eprintln!(
                "set again: {held:?} then {after:?}, {:?} from the last head to the answer",
                last_head.elapsed()
            );
            write_timeout *= 2;
            continue;
        }
        assert_eq!(refused, Some(503), "a holder was cut for the waiter: {held:?}");
        let closed = budget_when(
            &api,
            last_head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
            |seen| seen.holders == 0 && seen.used == 0,
        )
        .await;
        assert!(
            closed.is_some(),
            "a holder outlived the write timeout: {:?}",
            api.budget_seen()
        );
        for holder in &mut holders {
            assert!(closed_once_drained(holder).await, "a holder was not closed");
        }
        assert_eq!(
            get(address, WIDE, Duration::from_secs(30)).await.map(|(s, _)| s),
            Some(200)
        );
        return;
    }
    panic!("no try held three shares through the waiter's ask, up to a write timeout of {write_timeout:?}");
}

/// Item 5 (b): three clients that read their pages steadily through a small receive buffer (8 KiB, 16
/// KiB/s, as the review ran them) keep their shares while other pages wait: none is cut. (Unchanged in
/// round eight but for the setting of `reclaim_after`, which is gone.)
#[tokio::test(flavor = "multi_thread")]
async fn steady_readers_with_a_small_window_keep_their_shares() {
    let store = store();
    wide_rows(&store).await;
    let address = listen_on(
        HttpConfig {
            write_timeout: Duration::from_secs(60),
            idle_timeout: Duration::from_secs(60),
            busy_after: Duration::from_secs(1),
            ..quick()
        },
        store.store.clone(),
    );
    let mut readers = Vec::new();
    for _ in 0..3 {
        let reader = small_window(address, 8192, &get_request(WIDE)).await;
        readers.push(tokio::spawn(trickle(reader, 16 * 1024, 4096, Duration::from_secs(14))));
    }
    tokio::time::sleep(Duration::from_secs(1)).await;
    let waiting = tokio::spawn(async move {
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(12) {
            let _ = get(address, WIDE, Duration::from_secs(5)).await;
            let _ = get(address, ONE_ROW, Duration::from_secs(5)).await;
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });
    let mut ends = Vec::new();
    for reader in readers {
        ends.push(reader.await.unwrap());
    }
    waiting.abort();
    assert!(ends.iter().all(|(_, ended)| ended.is_none()), "readers cut: {ends:?}");
}

/// Item 5 (c), as round eight's one rule has it: a holder closed by the write timeout sees a reset, not a
/// clean end it could only tell by counting. (Before round eight: a holder cut for a waiter.) Round nine:
/// the close is waited for as the server gives the share back (`Api::budget_seen`), within the rule's
/// time and `CLOSE_SLACK`, before the holder reads anything.
#[tokio::test(flavor = "multi_thread")]
async fn a_holder_closed_by_the_write_timeout_sees_a_reset() {
    let store = store();
    wide_rows(&store).await;
    let write_timeout = Duration::from_secs(2);
    let (address, api) = listen_api(
        HttpConfig {
            body_budget: 17 * 1024 * 1024,
            write_timeout,
            idle_timeout: Duration::from_secs(60),
            busy_after: Duration::from_secs(5),
            ..quick()
        },
        store.store.clone(),
    );
    let (mut holder, head) = holder(address, 4096, WIDE).await;
    let closed = budget_when(
        &api,
        head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
        |seen| seen.holders == 0 && seen.used == 0,
    )
    .await;
    assert!(
        closed.is_some(),
        "the holder outlived the write timeout: {:?}",
        api.budget_seen()
    );
    let mut buf = vec![0u8; 1 << 20];
    let ended = loop {
        match tokio::time::timeout(Duration::from_secs(5), holder.read(&mut buf)).await {
            Ok(Ok(0)) => break Some(std::io::ErrorKind::UnexpectedEof),
            Ok(Ok(_)) => continue,
            Ok(Err(error)) => break Some(error.kind()),
            Err(_) => break None,
        }
    };
    assert_eq!(ended, Some(std::io::ErrorKind::ConnectionReset));
    assert_eq!(
        get(address, WIDE, Duration::from_secs(30)).await.map(|(s, _)| s),
        Some(200)
    );
}

/// Item 5 (b), as round eight's one rule has it: a holder whose client takes nothing is closed at the
/// write timeout (6 s here), not before, though its kernel still takes a few bytes at a time (zero-window
/// probes, about 80 bytes in 5 s): those are not progress (`PROGRESS_BYTES`). (Before round eight: cut
/// for a waiter after `reclaim_after`, 6 s.) Round nine: the close is when the server gives the share
/// back (`Api::budget_seen`), looked at every 20 ms: not before the write timeout from the answer's
/// head (less 0.5 s, the head being seen after the server's first write), nor after it by more than the
/// rule's look and `CLOSE_SLACK`.
#[tokio::test(flavor = "multi_thread")]
async fn a_holder_whose_kernel_only_probes_is_closed_at_the_write_timeout() {
    let store = store();
    wide_rows(&store).await;
    let write_timeout = Duration::from_secs(6);
    let (address, api) = listen_api(
        HttpConfig {
            body_budget: 17 * 1024 * 1024,
            write_timeout,
            idle_timeout: Duration::from_secs(60),
            busy_after: Duration::from_secs(1),
            ..quick()
        },
        store.store.clone(),
    );
    let (mut holder, head) = holder(address, 4096, WIDE).await;
    let closed = budget_when(
        &api,
        head + write_timeout + Duration::from_secs(2) + CLOSE_SLACK,
        |seen| seen.holders == 0 && seen.used == 0,
    )
    .await
    .expect("the holder outlived the write timeout");
    let after = closed.duration_since(head);
    assert!(
        after + Duration::from_millis(500) >= write_timeout,
        "closed {after:?} after its head: before the write timeout"
    );
    assert!(closed_once_drained(&mut holder).await, "the holder was not closed");
}

// --- Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six join
// (`05d8470`) before its fix, but where the report says otherwise.

/// Item 1: a page served after its request waited longer than the write timeout for its share is not
/// closed for that wait: its clock starts when a write of its answer waits. Three requests wait behind a
/// page read steadily; each, once served, pauses half a second through a small window, then reads its
/// whole page. (Round eight: the wait was longer than `reclaim_after`, now gone; it is now longer than
/// `write_timeout`.)
#[tokio::test(flavor = "multi_thread")]
async fn a_page_served_after_a_long_wait_is_not_cut_for_the_wait() {
    let store = store();
    wide_rows(&store).await;
    let address = listen_on(
        HttpConfig {
            body_budget: 17 * 1024 * 1024,
            busy_after: Duration::from_secs(15),
            write_timeout: Duration::from_secs(3),
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let first = small_window(address, 1 << 20, &get_request(WIDE)).await;
    let steady = tokio::spawn(trickle(first, 6 << 20, 256 * 1024, Duration::from_secs(6)));
    tokio::time::sleep(Duration::from_millis(300)).await;
    let waiters: Vec<_> = (0..3)
        .map(|_| {
            tokio::spawn(async move {
                let mut stream = small_window(address, 2048, &get_request(WIDE)).await;
                let mut seen = Vec::new();
                let mut buf = vec![0u8; 1 << 20];
                let mut paused = false;
                let mut want: Option<usize> = None;
                loop {
                    match tokio::time::timeout(Duration::from_secs(60), stream.read(&mut buf)).await {
                        Ok(Ok(0)) => return Err(format!("end after {} bytes", seen.len())),
                        Ok(Ok(read)) => seen.extend_from_slice(&buf[..read]),
                        Ok(Err(error)) => return Err(format!("{error} after {} bytes", seen.len())),
                        Err(_) => return Err("no byte for 60 s".to_string()),
                    }
                    if want.is_none() {
                        if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
                            let length: usize = head
                                .lines()
                                .find_map(|line| {
                                    line.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())
                                })
                                .unwrap_or(0);
                            want = Some(at + 4 + length);
                        }
                    }
                    if want.is_some() && !paused {
                        paused = true;
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                    if want.is_some_and(|want| seen.len() >= want) {
                        return Ok(seen.len());
                    }
                }
            })
        })
        .collect();
    let mut ends = Vec::new();
    for waiter in waiters {
        ends.push(waiter.await.unwrap());
    }
    steady.abort();
    assert!(ends.iter().all(Result::is_ok), "{ends:?}");
}

/// Item 2: one client reading, steadily and slowly, a page whose row is wider than the whole budget
/// keeps no other read out: a page of one row is answered every time meanwhile.
#[tokio::test(flavor = "multi_thread")]
async fn a_slow_reader_of_a_row_wider_than_the_budget_keeps_no_read_out() {
    let store = store();
    a_row_of(&store, 12 * 1024 * 1024).await;
    let storage = Storage::new(store.store.clone(), "".into());
    storage
        .write_part(RUN, 0, 1, &[wide_batch(&[1, 2, 3])], 1, 3)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            body_budget: 8 * 1024 * 1024,
            write_timeout: Duration::from_secs(60),
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let reader = small_window(
        address,
        1 << 20,
        &get_request("/v1/runs/an-run/ranks/0/rows?columns=blob&to_step=1"),
    )
    .await;
    let reading = tokio::spawn(trickle(reader, 1 << 20, 64 * 1024, Duration::from_secs(9)));
    tokio::time::sleep(Duration::from_secs(2)).await;
    let began = Instant::now();
    let mut refused = Vec::new();
    let mut asked = 0;
    while began.elapsed() < Duration::from_secs(6) {
        asked += 1;
        let got = get(address, ONE_ROW, Duration::from_secs(10))
            .await
            .map(|(status, _)| status);
        if got != Some(200) {
            refused.push(got);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let (taken, ended) = reading.await.unwrap();
    assert!(
        refused.is_empty(),
        "{} of {asked} one-row pages refused: {refused:?}",
        refused.len()
    );
    assert_eq!(ended, None, "the slow reader was cut after {taken} bytes");
}
