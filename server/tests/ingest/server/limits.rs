//! What Flight connections may hold (`server::limits`, Dec 2, 2026): messages being received are read under one
//! budget, past which a new message waits and is never refused; a connection that does not start HTTP/2 in time is
//! closed; connections past the cap are closed at once; the server raises its own limit on open descriptors. Before,
//! 16 streams each sending 60 MiB of a 63 MiB message held 967 MB, and 400 silent connections took every descriptor
//! of a server whose soft limit was 256, so a sender's put failed.

use std::io::{BufRead, BufReader};
use std::net::SocketAddr;

use bytes::Bytes;
use tensorquill_server::server::{serve_limited, Keepalive, Limits, ReceiveBudget};
use tonic::codegen::http;

use super::*;

/// The binary, killed when dropped, and the folder that holds its state and what it said on standard error.
struct Child(std::process::Child, tempfile::TempDir);

impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Child {
    /// What the server has said on standard error so far.
    fn said(&self) -> String {
        std::fs::read_to_string(self.1.path().join("stderr")).unwrap_or_default()
    }

    /// Resident memory in MB, as `ps` gives it.
    fn resident_mb(&self) -> f64 {
        let out = Command::new("ps")
            .args(["-o", "rss=", "-p", &self.0.id().to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().unwrap() / 1024.0
    }
}

/// The binary on `store` with `args`, its soft limit on open descriptors set to `files` first when given, and the
/// address it listens on.
fn spawn(store: &Path, args: &[&str], token: Option<&str>, files: Option<u64>) -> (Child, SocketAddr) {
    spawn_under(
        store,
        args,
        token,
        &files.map_or(String::new(), |files| format!("ulimit -Sn {files}; ")),
    )
}

/// [`spawn`] after the shell commands `limit` (a `ulimit`), its standard error kept in a file ([`Child::said`]).
fn spawn_under(store: &Path, args: &[&str], token: Option<&str>, limit: &str) -> (Child, SocketAddr) {
    let state = tempfile::tempdir().unwrap();
    let stderr = std::fs::File::create(state.path().join("stderr")).unwrap();
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(format!("{limit}exec \"$0\" \"$@\""))
        .arg(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--listen", "127.0.0.1:0", "--catalog", "off", "--store"])
        .arg(store)
        .args(args)
        .env("XDG_STATE_HOME", state.path())
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(Stdio::piped())
        .stderr(stderr);
    if let Some(token) = token {
        command.env("TENSORQUILL_TOKEN", token);
    }
    // Held at once, so that a start that fails below kills it when the test ends (lane S2, Dec 5, 2026).
    let mut child = Child(command.spawn().unwrap(), state);
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let address = line.trim().rsplit(' ').next().unwrap().parse().unwrap();
    (child, address)
}

/// Raises this test process's own soft limit on open descriptors to at least `files`, for its many connections.
fn allow_files(files: u64) {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: the struct lives for both calls, which only read or write it.
    unsafe {
        assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit), 0);
        if limit.rlim_cur < files as libc::rlim_t {
            limit.rlim_cur = (files as libc::rlim_t).min(limit.rlim_max);
            assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &limit), 0);
        }
    }
}

/// What a client holds of its streams: dropped, they end.
type Streams = Vec<(h2::client::SendRequest<Bytes>, Vec<h2::SendStream<Bytes>>)>;

/// `connections` HTTP/2 connections of `streams` DoPut streams each, every stream declaring a message of
/// `declared` bytes and sending `sent` of it, then nothing; the client answers the server's pings all along.
async fn sent_in_part(
    address: SocketAddr,
    connections: usize,
    streams: usize,
    declared: u32,
    sent: &Bytes,
    token: Option<&str>,
) -> Streams {
    let mut held = Vec::new();
    for _ in 0..connections {
        let tcp = tokio::net::TcpStream::connect(address).await.unwrap();
        let (client, connection) = h2::client::handshake(tcp).await.unwrap();
        tokio::spawn(connection);
        let mut client = client.ready().await.unwrap();
        let mut sending = Vec::new();
        for _ in 0..streams {
            let mut request =
                http::Request::post(format!("http://{address}/arrow.flight.protocol.FlightService/DoPut"))
                    .header("content-type", "application/grpc")
                    .header("te", "trailers");
            if let Some(token) = token {
                request = request.header("authorization", format!("Bearer {token}"));
            }
            let (_response, mut stream) = client.send_request(request.body(()).unwrap(), false).unwrap();
            let mut header = vec![0u8];
            header.extend(declared.to_be_bytes());
            // Without the token the server refuses the stream and may reset it before these bytes leave (seen on a
            // GitHub-hosted runner on Dec 3, 2026 as InactiveStreamId): a refused stream holds nothing, which is
            // what the caller checks. With the token a send that fails is a failure.
            let frames = [Bytes::from(header), sent.clone()];
            for frame in frames {
                let outcome = stream.send_data(frame, false);
                if token.is_some() {
                    outcome.unwrap();
                } else if outcome.is_err() {
                    break;
                }
            }
            sending.push(stream);
            client = client.ready().await.unwrap();
        }
        held.push((client, sending));
    }
    held
}

/// The resident memory of `child` in MB, looked at every 250 ms until `ready` holds of it; fails after `within`.
/// What a load moves is how long the server takes to get there, so this waits on what is to be reached, not a time.
async fn resident_when(child: &Child, what: &str, within: Duration, ready: impl Fn(f64) -> bool) -> f64 {
    let started = std::time::Instant::now();
    loop {
        let now = child.resident_mb();
        if ready(now) {
            return now;
        }
        assert!(started.elapsed() < within, "{what}: {now:.0} MB after {within:?}");
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// The largest resident memory of `child` in MB once it has grown by less than 2 MB over 2 s (looked at every
/// 500 ms), or after 120 s.
async fn settled_mb(child: &Child) -> f64 {
    let started = std::time::Instant::now();
    let mut seen: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    loop {
        seen.push_back(child.resident_mb());
        if seen.len() > 5 {
            seen.pop_front();
        }
        let (low, high) = seen
            .iter()
            .fold((f64::MAX, f64::MIN), |(low, high), mb| (low.min(*mb), high.max(*mb)));
        if (seen.len() == 5 && high - low < 2.0) || started.elapsed() > Duration::from_secs(120) {
            return high;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// 16 streams each sending 60 MiB of a 63 MiB message and stopping there hold about the budget, not the messages:
/// the budget of 128 MiB takes two such messages, which are read, and the others wait unread. Measured on an Apple
/// M1 Pro with the debug binary (Dec 2, 2026): about 143 MB resident above the start, where 4 connections of 4 such
/// streams held 967 MB before. A client without the token, against a server that has one, is refused before any
/// message of it is read and makes the server hold about nothing. Under a heavy load (a load average above 100) the
/// server read the two messages more slowly than a fixed look at its memory allowed for: the test waits for them to be
/// read (up to 180 s), and then for the memory to stop growing, before it bounds it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn messages_sent_in_part_hold_the_budget_at_most_and_nothing_without_the_token() {
    let dir = tempfile::tempdir().unwrap();
    let (child, address) = spawn(dir.path(), &[], Some("s3cret"), None);
    let sent = Bytes::from(vec![7u8; 60 * 1024 * 1024]);
    let before = settled_mb(&child).await;
    let refused = sent_in_part(address, 16, 1, 63 * 1024 * 1024, &sent, None).await;
    let without_token = settled_mb(&child).await;
    drop(refused);
    let held = sent_in_part(address, 16, 1, 63 * 1024 * 1024, &sent, Some("s3cret")).await;
    // Two messages of the budget read (2 x 60 MiB), however long the server takes to read them; and no more.
    resident_when(&child, "two messages read", Duration::from_secs(180), |mb| {
        mb > before + 100.0
    })
    .await;
    let with_token = settled_mb(&child).await;
    drop(held);
    eprintln!("resident: {before:.0} MB at start, {without_token:.0} MB without the token, {with_token:.0} MB with it");
    assert!(without_token < before + 40.0, "{before} {without_token}");
    assert!(with_token < before + 128.0 + 100.0, "{before} {with_token}");
}

/// 64 ranks sending at once, each message of about 300 KB, under a budget of 2 MiB: messages wait for the budget and
/// every batch is acknowledged; none is refused, and the whole budget is free again after.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_burst_of_64_ranks_waits_for_the_budget_and_is_never_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalFileSystem::new_with_prefix(dir.path()).unwrap();
    let ingest = Ingest::new(
        Storage::new(Arc::new(store), "".into()),
        IngestConfig {
            flush_steps: 1,
            ..manual()
        },
    );
    ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let limits = Limits {
        receive_bytes: 2 * 1024 * 1024,
        ..Limits::default()
    };
    let budget = ReceiveBudget::new(&limits);
    let watched = budget.clone();
    let (_stop, stopped) = oneshot::channel::<()>();
    tokio::spawn(serve_limited(
        listener,
        ingest,
        None,
        None,
        Keepalive::default(),
        limits,
        budget,
        async {
            let _ = stopped.await;
        },
    ));
    let wide = "x".repeat(30_000);
    let mut ranks = Vec::new();
    for rank in 0..64 {
        let (address, wide) = (address.clone(), wide.clone());
        ranks.push(tokio::spawn(async move {
            let mut put = open_at(&address, RUN, rank, None).await;
            let mut acks = Vec::new();
            for (n, steps) in [0..10, 10..20, 20..30].into_iter().enumerate() {
                put.send(batch_with(rank, steps, &wide), 100 * (n as i64 + 1)).await;
                acks.push(put.ack().await);
            }
            assert_eq!(put.finish().await, Vec::<i64>::new());
            acks
        }));
    }
    for rank in ranks {
        assert_eq!(rank.await.unwrap(), [Ok(100), Ok(200), Ok(300)]);
    }
    assert_eq!(watched.free(), 2 * 1024 * 1024);
}

/// 400 connections that send nothing, to a server started with a soft limit of 256 descriptors: it raises its limit,
/// and a sender's put goes through while they are held.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn four_hundred_silent_connections_do_not_stop_a_put() {
    allow_files(2048);
    let dir = tempfile::tempdir().unwrap();
    let (_child, address) = spawn(dir.path(), &["--handshake-seconds", "60"], None, Some(256));
    let mut silent = Vec::new();
    for _ in 0..400 {
        silent.push(tokio::net::TcpStream::connect(address).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut put = open_at(&format!("http://{address}"), RUN, 0, None).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    drop(silent);
}

/// Past `--max-connections` a connection is closed at once; one that does not start HTTP/2 within
/// `--handshake-seconds` is closed then, and its place is free again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn connections_past_the_cap_are_closed_and_silent_ones_go_after_the_handshake_time() {
    use tokio::io::AsyncReadExt;
    let dir = tempfile::tempdir().unwrap();
    let (child, address) = spawn(
        dir.path(),
        &["--max-connections", "8", "--handshake-seconds", "1"],
        None,
        None,
    );
    let mut silent = Vec::new();
    for _ in 0..8 {
        silent.push(tokio::net::TcpStream::connect(address).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    // The ninth is closed as it is accepted.
    let mut ninth = tokio::net::TcpStream::connect(address).await.unwrap();
    let read = tokio::time::timeout(Duration::from_millis(500), ninth.read(&mut [0u8; 8])).await;
    assert!(matches!(read, Ok(Ok(0)) | Ok(Err(_))), "{read:?}");
    // Said at once, with the count: nothing else shows a connection closed at the cap.
    until("the line of the first closed", || {
        child.said().contains("closed at once: 8 are open") && child.said().contains("1 closed so far")
    })
    .await;
    let _ = tokio::net::TcpStream::connect(address)
        .await
        .unwrap()
        .read(&mut [0u8; 8])
        .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(child.said().matches("closed at once").count(), 1, "{}", child.said());
    // The silent ones are closed once the handshake time has passed (the server's own HTTP/2 settings are read
    // first: it sends them at once).
    for stream in &mut silent {
        let closed = tokio::time::timeout(Duration::from_secs(5), async {
            let mut buffer = [0u8; 256];
            while let Ok(read) = stream.read(&mut buffer).await {
                if read == 0 {
                    break;
                }
            }
        })
        .await;
        assert!(closed.is_ok(), "a silent connection was still open after 5 s");
    }
    let mut put = open_at(&format!("http://{address}"), RUN, 0, None).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
}

/// Three streams on one connection, under a budget that holds one of their messages at a time: a stream that waits
/// holds the connection's window, so the one holding the budget may not finish until the one waiting is refused
/// (after `wait`, here 1 s). Each stream ends acknowledged or refused with `RESOURCE_EXHAUSTED`, none waits for
/// good, and the whole budget is free again after.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streams_of_one_connection_under_a_full_budget_end_acknowledged_or_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalFileSystem::new_with_prefix(dir.path()).unwrap();
    let ingest = Ingest::new(
        Storage::new(Arc::new(store), "".into()),
        IngestConfig {
            flush_steps: 1,
            ..manual()
        },
    );
    ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let limits = Limits {
        receive_bytes: 3 * 1024 * 1024,
        wait: Duration::from_secs(1),
        ..Limits::default()
    };
    let budget = ReceiveBudget::new(&limits);
    let watched = budget.clone();
    let (_stop, stopped) = oneshot::channel::<()>();
    tokio::spawn(serve_limited(
        listener,
        ingest,
        None,
        None,
        Keepalive::default(),
        limits,
        budget,
        async {
            let _ = stopped.await;
        },
    ));
    let channel = Channel::from_shared(address).unwrap().connect().await.unwrap();
    let wide = "y".repeat(70_000);
    let mut sending = Vec::new();
    for rank in 0..3 {
        let (channel, wide) = (channel.clone(), wide.clone());
        sending.push(tokio::spawn(async move {
            let mut client = FlightClient::new(channel);
            let descriptor = FlightDescriptor::new_path(vec!["runs".into(), RUN.into(), format!("rank={rank}")]);
            let metadata = format!(
                "{{\"schema_version\":1,\"run_id\":\"{RUN}\",\"rank\":{rank},\"min_step\":null,\"max_step\":null,\"end_byte_offset\":30}}"
            );
            let mut messages: Vec<FlightData> = FlightDataEncoderBuilder::new()
                .with_flight_descriptor(Some(descriptor))
                .with_max_flight_data_size(usize::MAX)
                .build(futures::stream::iter([Ok(batch_with(rank, 0..30, &wide))]))
                .try_collect()
                .await
                .unwrap();
            for message in messages.iter_mut().skip(1) {
                message.app_metadata = metadata.clone().into();
            }
            let ended: Result<Vec<PutResult>, FlightError> = match client
                .do_put(futures::stream::iter(messages.into_iter().map(Ok)))
                .await
            {
                Ok(acks) => acks.try_collect().await,
                Err(error) => Err(error),
            };
            match ended {
                Ok(acks) => Ok(acks.len()),
                Err(FlightError::Tonic(status)) => Err(status.code()),
                Err(other) => panic!("{other}"),
            }
        }));
    }
    let mut acknowledged = 0;
    for stream in sending {
        let ended = tokio::time::timeout(Duration::from_secs(30), stream)
            .await
            .expect("the streams waited on each other")
            .unwrap();
        match ended {
            Ok(acks) => {
                assert_eq!(acks, 1);
                acknowledged += 1;
            }
            Err(code) => assert_eq!(code, Code::ResourceExhausted),
        }
    }
    assert!(acknowledged >= 1);
    until("the budget given back", || watched.free() == 3 * 1024 * 1024).await;
}

/// A message that waits for the budget longer than `wait` is refused, and its sender reads `RESOURCE_EXHAUSTED`
/// (which the SDK's sender retries from its offset), not another code: here a client on a connection of its own holds
/// the whole budget with a message it stops sending.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_message_that_waits_too_long_for_the_budget_is_refused_as_resource_exhausted() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalFileSystem::new_with_prefix(dir.path()).unwrap();
    let ingest = Ingest::new(Storage::new(Arc::new(store), "".into()), manual());
    ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let limits = Limits {
        receive_bytes: 4 * 1024 * 1024,
        wait: Duration::from_secs(1),
        ..Limits::default()
    };
    let budget = ReceiveBudget::new(&limits);
    let watched = budget.clone();
    let (_stop, stopped) = oneshot::channel::<()>();
    tokio::spawn(serve_limited(
        listener,
        ingest,
        None,
        None,
        Keepalive::default(),
        limits,
        budget,
        async {
            let _ = stopped.await;
        },
    ));
    let part = Bytes::from(vec![7u8; 512 * 1024]);
    let held = sent_in_part(address, 1, 1, 4 * 1024 * 1024 - 5, &part, None).await;
    until("the budget taken", || watched.free() == 0).await;
    let mut put = open_at(&format!("http://{address}"), RUN, 0, None).await;
    put.send(batch_with(0, 0..30, &"z".repeat(70_000)), 30).await;
    let started = std::time::Instant::now();
    assert_eq!(put.ack().await, Err(Code::ResourceExhausted));
    assert!(
        started.elapsed() >= Duration::from_millis(900),
        "{:?}",
        started.elapsed()
    );
    drop(held);
}

/// By default the cap follows the descriptor limit the server ends up with: under a limit of 2,000 (soft and hard) it
/// is 2,000 less the 256 kept back, 1,744, and the server says so at start. Until Dec 2, 2026 (from earlier that day) it was
/// 1,024 whatever the limit, so the 513th rank of the SDK (two connections a rank) found its connections closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_default_cap_follows_the_descriptor_limit() {
    let dir = tempfile::tempdir().unwrap();
    let (child, _address) = spawn_under(dir.path(), &[], None, "ulimit -n 2000; ");
    until("the line of the cap", || child.said().contains("Flight connections")).await;
    let said = child.said();
    assert!(
        said.contains("at most 1744 Flight connections") && said.contains("2000 descriptors, 256 of them kept back"),
        "{said}"
    );
}

/// 600 ranks' worth of connections (two a rank, 1,200) under a limit of 4,096 are all taken: none is closed at the
/// cap (which would be said at once), and a put goes through beside them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn twelve_hundred_connections_are_taken_under_a_limit_of_4096() {
    allow_files(4096);
    let dir = tempfile::tempdir().unwrap();
    let (child, address) = spawn_under(dir.path(), &["--handshake-seconds", "120"], None, "ulimit -n 4096; ");
    until("the line of the cap", || {
        child.said().contains("at most 3840 Flight connections")
    })
    .await;
    let mut held = Vec::new();
    for _ in 0..1_200 {
        held.push(tokio::net::TcpStream::connect(address).await.unwrap());
    }
    let mut put = open_at(&format!("http://{address}"), RUN, 0, None).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    assert!(!child.said().contains("closed at once"), "{}", child.said());
    drop(held);
}

/// A message larger than the whole budget (`--receive-mib`) is read whole once the whole budget is free, as before,
/// and the server says so on standard error once a stream, naming the message's size and the budget. Until Dec 4,
/// 2026 it was taken with no word, holding the whole budget and the bytes beyond it. Here two batches of about 1.4 MB
/// under a budget of 1 MiB: both acknowledged, and one line; a second stream says it once more. A message declared
/// larger than the server decodes at all (64 MiB) is no message it reads, and says nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_message_larger_than_the_budget_is_read_and_said_once_a_stream() {
    let dir = tempfile::tempdir().unwrap();
    let (child, address) = spawn(dir.path(), &["--receive-mib", "1", "--flush-steps", "1"], None, None);
    let address = format!("http://{address}");
    let wide = "w".repeat(70_000);
    let mut put = open_at(&address, RUN, 0, None).await;
    put.send(batch_with(0, 0..20, &wide), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    put.send(batch_with(0, 20..40, &wide), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    assert_eq!(put.finish().await, Vec::<i64>::new());
    let lines = |said: &str| {
        said.lines()
            .filter(|line| line.contains("larger than --receive-mib"))
            .count()
    };
    until("the line of the message", || lines(&child.said()) == 1).await;
    let said = child.said();
    let line = said
        .lines()
        .find(|line| line.contains("larger than --receive-mib"))
        .unwrap()
        .to_string();
    assert!(
        line.starts_with("tensorquill-server: ") && line.contains("--receive-mib 1 (1048576 bytes)"),
        "{line}"
    );
    let size: u64 = line
        .split("a message of ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|bytes| bytes.parse().ok())
        .unwrap_or_else(|| panic!("no size in {line}"));
    // The size said, header and all, is more than the budget, as the line says.
    assert!((1_048_577..2_000_000).contains(&size), "{line}");
    // Another stream, of another rank: said again, once.
    let mut put = open_at(&address, RUN, 1, None).await;
    put.send(batch_with(1, 0..20, &wide), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    assert_eq!(put.finish().await, Vec::<i64>::new());
    until("the line of the second stream", || lines(&child.said()) == 2).await;
    // A message declared larger than the server ever decodes (64 MiB) is refused by the decoder, not read: no line.
    let declared = sent_in_part(
        address.trim_start_matches("http://").parse().unwrap(),
        1,
        1,
        100 * 1024 * 1024,
        &Bytes::from(vec![7u8; 64 * 1024]),
        None,
    )
    .await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(lines(&child.said()), 2, "{}", child.said());
    drop(declared);
    // A message under the budget says nothing.
    let mut put = open_at(&address, RUN, 2, None).await;
    put.send(batch_with(2, 0..5, &wide), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    assert_eq!(put.finish().await, Vec::<i64>::new());
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(lines(&child.said()), 2, "{}", child.said());
}
