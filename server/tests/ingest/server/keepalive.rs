//! A sender that goes away without closing its connection (a host cut off from the network or powered off, a process
//! stopped whole) is found by the server's keepalive: its connection is closed once a PING goes unanswered, and its
//! stream ends as a stream whose connection closed does, `reconnecting` and then `lost`, with no end. A sender
//! that is there and sends nothing for a while is not dropped.
//!
//! The sender that goes away is a real client behind a proxy in this process that stops passing bytes either way
//! and closes nothing, as a cut network does. Its kernel still acknowledges what the server sends, so only the
//! HTTP/2 PING can find it here; TCP keepalive is not held by these tests. Before Dec 1, 2026 the server set no
//! keepalive and the stream stayed `open` for as long as one waited (300 s seen across Docker hosts), the rank
//! `unresponsive`.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};

use tensorquill_server::server::{serve_with, Keepalive};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::TcpStream;

use super::*;

/// Short, so that a test takes seconds: a PING after 0.5 s of nothing read, and 0.5 s for its answer.
const KEEPALIVE: Keepalive = Keepalive {
    interval: Some(Duration::from_millis(500)),
    timeout: Duration::from_millis(500),
};

async fn start_with(root: &Path, config: IngestConfig, keepalive: Keepalive) -> TestServer {
    let store = LocalFileSystem::new_with_prefix(root).unwrap();
    let ingest = Ingest::new(Storage::new(Arc::new(store), "".into()), config);
    ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve_with(listener, served, None, None, keepalive, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    TestServer {
        address,
        ingest,
        _stop: stop,
    }
}

/// A TCP proxy to the server that, once frozen, passes nothing either way, reads nothing more and closes
/// nothing.
struct Proxy {
    address: String,
    frozen: Arc<AtomicBool>,
}

async fn proxy(server: &TestServer) -> Proxy {
    let target: SocketAddr = server.address.trim_start_matches("http://").parse().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let frozen = Arc::new(AtomicBool::new(false));
    let shared = frozen.clone();
    tokio::spawn(async move {
        while let Ok((inbound, _)) = listener.accept().await {
            let outbound = TcpStream::connect(target).await.unwrap();
            let (inbound_read, inbound_write) = inbound.into_split();
            let (outbound_read, outbound_write) = outbound.into_split();
            tokio::spawn(pass(inbound_read, outbound_write, shared.clone()));
            tokio::spawn(pass(outbound_read, inbound_write, shared.clone()));
        }
    });
    Proxy { address, frozen }
}

async fn pass(mut from: OwnedReadHalf, mut to: OwnedWriteHalf, frozen: Arc<AtomicBool>) {
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        if frozen.load(Ordering::SeqCst) {
            // Both halves are held, as a peer that vanished holds its end: no FIN, no RST.
            std::future::pending::<()>().await;
        }
        let read = match tokio::time::timeout(Duration::from_millis(20), from.read(&mut buffer)).await {
            Err(_) => continue,
            Ok(Ok(0)) | Ok(Err(_)) => return,
            Ok(Ok(read)) => read,
        };
        if frozen.load(Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
        if to.write_all(&buffer[..read]).await.is_err() {
            return;
        }
    }
}

/// Each batch stored, and so acknowledged, as it comes; a silence floor of `floor_ms`.
fn acked_at_once(floor_ms: u64) -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        ..watch_config(floor_ms)
    }
}

fn entry(server: &TestServer, rank: i64) -> serde_json::Value {
    server.ingest.watchdog_statuses()[RUN]["ranks"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|entry| entry["rank"] == rank)
        .cloned()
        .unwrap_or_default()
}

/// Rank 0 sends as the SDK's sender does (`end_version` on every batch); rank 1 as a sender older than the end
/// message. A stream whose connection the keepalive closed is no half-close for either: rank 1 must not read
/// `finished` (hyper ends the request body of such a stream as if its sender had half-closed), nor rank 0
/// `ended` `without_notice`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sender_that_stops_answering_is_dropped_within_the_keepalive_and_then_lost() {
    let dir = tempfile::tempdir().unwrap();
    let server = start_with(dir.path(), acked_at_once(1500), KEEPALIVE).await;
    let proxy = proxy(&server).await;
    let mut puts = Vec::new();
    for rank in [0, 1] {
        let mut put = open_at(&proxy.address, RUN, rank, None).await;
        let declares = if rank == 0 { ",\"end_version\":1" } else { "" };
        let metadata = world_metadata(rank, 2, 100).replace("}", &format!("{declares}}}"));
        put.send_with_metadata(batch(rank, 0..50), metadata).await;
        assert_eq!(put.ack().await, Ok(100));
        puts.push(put);
    }
    for rank in [0, 1] {
        assert_eq!(
            (
                entry(&server, rank)["state"].as_str(),
                entry(&server, rank)["stream"].as_str()
            ),
            (Some("active"), Some("open"))
        );
    }
    proxy.frozen.store(true, Ordering::SeqCst);
    let frozen = std::time::Instant::now();
    until_within("both streams dropped", Duration::from_secs(10), || {
        [0, 1].iter().all(|rank| entry(&server, *rank)["stream"] == "dropped")
    })
    .await;
    let found = frozen.elapsed();
    // A PING goes out once 0.5 s have passed with nothing read, and the connection is closed 0.5 s after.
    assert!(found >= Duration::from_millis(500), "{found:?}");
    for rank in [0, 1] {
        let entry = entry(&server, rank);
        assert_eq!(entry["state"], "reconnecting", "{entry}");
        assert!(entry["ended"].is_null(), "{entry}");
    }
    until_within("both ranks lost", Duration::from_secs(10), || {
        [0, 1].iter().all(|rank| entry(&server, *rank)["state"] == "lost")
    })
    .await;
    let status = &server.ingest.watchdog_statuses()[RUN];
    assert_eq!(
        (&status["incidents"][0]["kind"], &status["incidents"][0]["assessment"]),
        (&serde_json::json!("job_stalled"), &serde_json::json!("lost_connection")),
        "{status}"
    );
    for rank in [0, 1] {
        assert!(entry(&server, rank)["ended"].is_null());
    }
    // What was acknowledged before the cut is stored, once.
    let steps = stored_steps(dir.path());
    assert_eq!(steps.get(&0), Some(&(0..50).collect::<Vec<_>>()));
    assert_eq!(steps.get(&1), Some(&(0..50).collect::<Vec<_>>()));
    drop(puts);
}

/// A sender that is there answers the PINGs from its client's connection task, whether or not it sends: one
/// quiet for eight times the keepalive's interval and timeout keeps its stream, and sends on it after.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_quiet_sender_that_answers_keeps_its_stream() {
    let dir = tempfile::tempdir().unwrap();
    let server = start_with(dir.path(), acked_at_once(60_000), KEEPALIVE).await;
    let proxy = proxy(&server).await;
    let mut put = open_at(&proxy.address, RUN, 0, None).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 10)).await;
    assert_eq!(put.ack().await, Ok(10));
    tokio::time::sleep(Duration::from_secs(8)).await;
    assert_eq!(entry(&server, 0)["stream"], "open");
    put.send_with_metadata(batch(0, 10..20), world_metadata(0, 1, 20)).await;
    assert_eq!(put.ack().await, Ok(20));
    assert_eq!(put.finish().await, Vec::<i64>::new());
    until("rank 0 finished", || entry(&server, 0)["state"] == "finished").await;
}

/// Without keepalive (`--keepalive-seconds 0`) a sender that stopped answering keeps its stream open: the
/// behaviour before Dec 1, 2026, and what the first test would read without it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_keepalive_a_sender_that_stops_answering_keeps_its_stream_open() {
    let dir = tempfile::tempdir().unwrap();
    let off = Keepalive {
        interval: None,
        ..KEEPALIVE
    };
    let server = start_with(dir.path(), acked_at_once(60_000), off).await;
    let proxy = proxy(&server).await;
    let mut put = open_at(&proxy.address, RUN, 0, None).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 10)).await;
    assert_eq!(put.ack().await, Ok(10));
    proxy.frozen.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(entry(&server, 0)["stream"], "open");
    drop(put);
}

/// A stream that carried the rank's end ends the rank there even when its response is dropped before its end: the
/// end is sent only by the sender, at its own close, and counts once its rows are stored, whatever then becomes of
/// the connection. Here the sender's connection stops passing anything after the end was taken and before the
/// half-close, so the server's keepalive closes it: the rank reads `finished` with its end, not `reconnecting`.
/// The end rides on a batch with a row here (the SDK's is empty), so that its acknowledgement says it was taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_that_carried_the_rank_s_end_ends_the_rank_though_its_response_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let server = start_with(dir.path(), acked_at_once(60_000), KEEPALIVE).await;
    let proxy = proxy(&server).await;
    let mut put = open_at(&proxy.address, RUN, 0, None).await;
    let declares = |end: i64| world_metadata(0, 1, end).replace('}', ",\"end_version\":1}");
    put.send_with_metadata(batch(0, 0..10), declares(100)).await;
    assert_eq!(put.ack().await, Ok(100));
    let closed = serde_json::json!({"state": "closed", "outcome": "closed"});
    put.send_with_metadata(
        batch(0, 10..11),
        declares(110).replace('}', &format!(",\"rank_end\":{closed}}}")),
    )
    .await;
    assert_eq!(put.ack().await, Ok(110));
    proxy.frozen.store(true, Ordering::SeqCst);
    until_within("the stream ended", Duration::from_secs(10), || {
        entry(&server, 0)["stream"] != "open"
    })
    .await;
    let entry = entry(&server, 0);
    assert_eq!(
        (&entry["state"], &entry["stream"], &entry["ended"]),
        (&serde_json::json!("finished"), &serde_json::json!("finished"), &closed),
        "{entry}"
    );
    let steps = stored_steps(dir.path());
    assert_eq!(steps.get(&0), Some(&(0..11).collect::<Vec<_>>()));
    drop(put);
}
