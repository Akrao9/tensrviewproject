//! An independent review of 014f58ec (lane S2's round 6, Dec 5, 2026), against a store double of the review's own
//! over memory: listings that leave out named paths, objects truly deleted, writes that fail, and a count of HEADs.
//! Each case says what it holds; run on an Apple M1 Pro, Dec 5, 2026. Tests only.

#![allow(dead_code)]

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use serde_json::{json, Value};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use super::review5::client;
use super::support::*;

#[derive(Debug, Default)]
struct Hide {
    inner: InMemory,
    /// Whole paths every listing leaves out; a read or HEAD of each still works.
    hidden: Mutex<HashSet<String>>,
    heads: AtomicUsize,
    /// The next this-many writes of a part or scalars object fail.
    fail_puts: Mutex<usize>,
    /// A failing write lands first, and its reply is lost.
    commit_failed: AtomicBool,
}

impl std::fmt::Display for Hide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Hide")
    }
}

fn stored_name(location: &StorePath) -> bool {
    let name = location.filename().unwrap_or_default();
    name.ends_with(".parquet") && (name.starts_with("part-") || name.starts_with("scalars-"))
}

impl ObjectStore for Hide {
    fn put_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b StorePath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'c, object_store::Result<PutResult>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        async move {
            let fail = stored_name(location) && {
                let mut left = self.fail_puts.lock().unwrap();
                let fail = *left > 0;
                *left = left.saturating_sub(1);
                fail
            };
            if fail {
                if self.commit_failed.load(Ordering::SeqCst) {
                    let _ = self.inner.put_opts(location, payload, opts).await;
                }
                return Err(object_store::Error::Generic {
                    store: "Hide",
                    source: "a write that fails (the review's double)".into(),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }
        .boxed()
    }

    fn put_multipart_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b StorePath,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'c, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b StorePath,
        options: GetOptions,
    ) -> BoxFuture<'c, object_store::Result<GetResult>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        if options.head {
            self.heads.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<StorePath>>,
    ) -> BoxStream<'static, object_store::Result<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let hidden = self.hidden.lock().unwrap().clone();
        self.inner
            .list(prefix)
            .filter(move |listed| {
                futures::future::ready(match listed {
                    Ok(meta) => !hidden.contains(meta.location.as_ref()),
                    Err(_) => true,
                })
            })
            .boxed()
    }

    fn list_with_delimiter<'a, 'b, 'c>(
        &'a self,
        prefix: Option<&'b StorePath>,
    ) -> BoxFuture<'c, object_store::Result<ListResult>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        async move {
            let mut listed = self.inner.list_with_delimiter(prefix).await?;
            let hidden = self.hidden.lock().unwrap().clone();
            listed
                .objects
                .retain(|object| !hidden.contains(object.location.as_ref()));
            Ok(listed)
        }
        .boxed()
    }

    fn copy_opts<'a, 'b, 'c, 'd>(
        &'a self,
        from: &'b StorePath,
        to: &'c StorePath,
        options: CopyOptions,
    ) -> BoxFuture<'d, object_store::Result<()>>
    where
        'a: 'd,
        'b: 'd,
        'c: 'd,
        Self: 'd,
    {
        self.inner.copy_opts(from, to, options)
    }
}

struct Srv {
    address: String,
    ingest: Arc<Ingest>,
    _stop: oneshot::Sender<()>,
    flusher: tokio::task::JoinHandle<()>,
}

impl Drop for Srv {
    fn drop(&mut self) {
        self.flusher.abort();
    }
}

async fn start(store: Arc<Hide>) -> Srv {
    let config = IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    };
    let ingest = Ingest::new(Storage::new(store, "".into()), config);
    let flusher = ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = ingest.clone();
    tokio::spawn(async move {
        serve(listener, served, None, None, async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    Srv {
        address,
        ingest,
        _stop: stop,
        flusher,
    }
}

fn path(attempt: i64, name: &str) -> String {
    format!("runs/{RUN}/rank=0/attempt={attempt}/{name}")
}

/// The part and scalars objects truly stored for the attempt (no listing left short).
async fn names(store: &Hide, attempt: i64) -> Vec<String> {
    let prefix = StorePath::from(format!("runs/{RUN}/rank=0/attempt={attempt}"));
    let all: Vec<ObjectMeta> = store.inner.list(Some(&prefix)).try_collect().await.unwrap();
    let mut names: Vec<String> = all
        .into_iter()
        .filter(|meta| stored_name(&meta.location) && meta.location.parts().count() == 5)
        .filter_map(|meta| meta.location.filename().map(String::from))
        .collect();
    names.sort();
    names
}

/// Lines from..to of src on a stream of their own: the first reply (an acknowledgement or the error).
async fn send(srv: &Srv, src: &Source, from: usize, to: usize) -> Result<Value, tonic::Status> {
    let mut c = client(&srv.address).await;
    c.send(src, from, to).await;
    let reply = c.next(Duration::from_secs(30)).await.expect("a reply");
    let _ = c.finish().await;
    reply
}

fn told(reply: &Result<Value, tonic::Status>, verdict: &str) -> Value {
    match reply {
        Ok(reply) => reply["verdicts"][verdict].clone(),
        Err(status) => panic!("{status:?}"),
    }
}

/// Lines stored one batch each, with one server, then stopped.
async fn store_batches(store: &Arc<Hide>, src: &Source, batches: &[(usize, usize)]) {
    let srv = start(store.clone()).await;
    for (from, to) in batches {
        let reply = send(&srv, src, *from, *to).await;
        assert_eq!(told(&reply, "stored"), json!((to - from) as u64), "{reply:?}");
    }
    srv.ingest.shutdown().await.unwrap();
}

/// B2b: the seq watermark's floor. Scalar rows seq 0 to 4 and 5 to 9 (step 1000 each) stored as two objects; a server
/// takes the rank up while every listing leaves the newest scalars object out, which the ledger names. A replay of
/// seq 5 to 7 is replayed and stores nothing; seq 10 to 12 are new and stored (the floor is the ledger's last seq, 9,
/// not a step). With the seq floor taken out, the replay is stored a second time.
#[tokio::test]
async fn r7_a_listing_that_leaves_out_the_newest_scalars_object_does_not_lower_the_seq_watermark() {
    let store = Arc::new(Hide::default());
    let src = Source::plain((0..13).map(|n| scalar(n, 1000, 0.5)).collect());
    store_batches(&store, &src, &[(0, 5), (5, 10)]).await;
    let before = names(&store, ATTEMPT).await;
    assert_eq!(
        before,
        ["scalars-00000000-00000004.parquet", "scalars-00000005-00000009.parquet"]
    );
    store
        .hidden
        .lock()
        .unwrap()
        .insert(path(ATTEMPT, "scalars-00000005-00000009.parquet"));
    let srv = start(store.clone()).await;
    let reply = send(&srv, &src, 5, 8).await;
    eprintln!("REVIEW7 scalars replay 5..8 with the newest object hidden: {reply:?}");
    assert_eq!(told(&reply, "stored"), json!(0), "{reply:?}");
    assert_eq!(told(&reply, "replayed"), json!(3), "{reply:?}");
    assert_eq!(names(&store, ATTEMPT).await, before, "scalar rows stored a second time");
    let reply = send(&srv, &src, 10, 13).await;
    assert_eq!(told(&reply, "stored"), json!(3), "{reply:?}");
    srv.ingest.shutdown().await.unwrap();
}

/// B5: a file the ledger names that a HEAD finds absent is asked for once for the attempt. One part a step, 0 to 19;
/// parts 5 to 9 truly deleted. A replay of steps 5 to 9 asks for each by name once; a second replay asks for none.
#[tokio::test]
async fn r7_a_named_file_found_absent_is_asked_for_once() {
    let store = Arc::new(Hide::default());
    let src = Source::plain((0..20).map(|n| step(n, 0.5)).collect());
    let batches: Vec<(usize, usize)> = (0..20).map(|n| (n, n + 1)).collect();
    store_batches(&store, &src, &batches).await;
    for n in 5..10 {
        let name = format!("part-{n:08}-{n:08}.parquet");
        store
            .inner
            .delete(&StorePath::from(path(ATTEMPT, &name)))
            .await
            .unwrap();
    }
    let srv = start(store.clone()).await;
    let mut asked = Vec::new();
    for round in 0..2 {
        let heads = store.heads.load(Ordering::SeqCst);
        let reply = send(&srv, &src, 5, 10).await;
        asked.push(store.heads.load(Ordering::SeqCst) - heads);
        eprintln!(
            "REVIEW7 round {round}: replay of deleted 5..9 told {reply:?}, {} HEADs",
            asked[round]
        );
    }
    srv.ingest.shutdown().await.unwrap();
    assert!(asked[0] <= 5, "{asked:?}");
    assert_eq!(asked[1], 0, "the absent files asked for again: {asked:?}");
}

/// The newest part the ledger names truly deleted: a file gone, not a listing short. Its replay is told gap and is
/// not stored again, a limit the server's README states since this review (Dec 5, 2026).
/// Steps 0 to 4 and 5 to 9 stored as two parts, part 5 to 9 deleted, a server takes the rank up. Printed: what the
/// replay of steps 5 to 9 is told, and what a new step 10 is told; asserted only that step 10 is stored.
#[tokio::test]
async fn r7_the_newest_named_part_truly_deleted() {
    let store = Arc::new(Hide::default());
    let src = Source::plain((0..12).map(|n| step(n, 0.5)).collect());
    store_batches(&store, &src, &[(0, 5), (5, 10)]).await;
    store
        .inner
        .delete(&StorePath::from(path(ATTEMPT, "part-00000005-00000009.parquet")))
        .await
        .unwrap();
    for server in 0..2 {
        let srv = start(store.clone()).await;
        let reply = send(&srv, &src, 5, 10).await;
        eprintln!("REVIEW7 deleted newest part, server {server}: replay of 5..9 told {reply:?}");
        srv.ingest.shutdown().await.unwrap();
    }
    eprintln!(
        "REVIEW7 deleted newest part: objects {:?}",
        names(&store, ATTEMPT).await
    );
    let srv = start(store.clone()).await;
    let reply = send(&srv, &src, 10, 12).await;
    eprintln!("REVIEW7 deleted newest part: new steps 10, 11 told {reply:?}");
    assert_eq!(told(&reply, "stored"), json!(2), "{reply:?}");
    srv.ingest.shutdown().await.unwrap();
}

/// Steps and scalar seqs kept apart by the floors, both ways: steps 0 to 99 and seq 0 to 4, then new steps and seqs;
/// and seq 0 to 99 with steps 0 to 4, then new of each. Every new row stored.
#[tokio::test]
async fn r7_the_floors_keep_steps_and_seqs_apart() {
    for high_steps in [true, false] {
        let store = Arc::new(Hide::default());
        let (many, few) = (100i64, 5i64);
        let mut recs = Vec::new();
        let (steps, seqs) = if high_steps { (many, few) } else { (few, many) };
        recs.extend((0..steps).map(|n| step(n, 0.5)));
        recs.extend((0..seqs).map(|n| scalar(n, 0, 0.5)));
        let head = recs.len();
        recs.extend((steps..steps + 3).map(|n| step(n, 0.5)));
        recs.extend((seqs..seqs + 3).map(|n| scalar(n, 0, 0.5)));
        let src = Source::plain(recs);
        store_batches(&store, &src, &[(0, head)]).await;
        let srv = start(store.clone()).await;
        let reply = send(&srv, &src, head, head + 6).await;
        eprintln!("REVIEW7 high_steps={high_steps}: new rows told {reply:?}");
        assert_eq!(told(&reply, "stored"), json!(6), "high_steps={high_steps}: {reply:?}");
        srv.ingest.shutdown().await.unwrap();
    }
}

/// A second attempt whose steps restart at 0, taken up while the first attempt's newest part is left out of listings:
/// the second attempt's new rows are stored, the first's replay replayed and its new step stored.
#[tokio::test]
async fn r7_a_second_attempt_with_lower_steps() {
    let store = Arc::new(Hide::default());
    let other = ATTEMPT + 1;
    let mut recs: Vec<Rec> = (0..10).map(|n| step(n, 0.5)).collect();
    recs.extend((0..6).map(|n| Rec {
        attempt: other,
        step: n,
        seq: None,
        loss: 0.25,
    }));
    recs.push(step(10, 0.5));
    let src = Source::plain(recs);
    store_batches(&store, &src, &[(0, 5), (5, 10), (10, 13)]).await;
    store
        .hidden
        .lock()
        .unwrap()
        .insert(path(ATTEMPT, "part-00000005-00000009.parquet"));
    let srv = start(store.clone()).await;
    let reply = send(&srv, &src, 13, 16).await;
    assert_eq!(told(&reply, "stored"), json!(3), "second attempt's new rows: {reply:?}");
    let reply = send(&srv, &src, 5, 8).await;
    assert_eq!(told(&reply, "replayed"), json!(3), "first attempt's replay: {reply:?}");
    let reply = send(&srv, &src, 16, 17).await;
    assert_eq!(told(&reply, "stored"), json!(1), "first attempt's new step: {reply:?}");
    srv.ingest.shutdown().await.unwrap();
    assert_eq!(
        names(&store, other).await,
        ["part-00000000-00000002.parquet", "part-00000003-00000005.parquet"]
    );
}

/// A write of a part that fails (and, the second time, lands with its reply lost), the rows sent again on the same
/// server and after a restart: each step stored once and none told late or gap.
#[tokio::test]
async fn r7_a_failed_write_then_the_rows_again() {
    for landed in [false, true] {
        let store = Arc::new(Hide::default());
        let src = Source::plain((0..8).map(|n| step(n, 0.5)).collect());
        store_batches(&store, &src, &[(0, 3)]).await;
        store.commit_failed.store(landed, Ordering::SeqCst);
        *store.fail_puts.lock().unwrap() = 1;
        let srv = start(store.clone()).await;
        let first = send(&srv, &src, 3, 6).await;
        eprintln!("REVIEW7 landed={landed}: the failed write told {first:?}");
        let again = send(&srv, &src, 3, 6).await;
        eprintln!("REVIEW7 landed={landed}: sent again told {again:?}");
        srv.ingest.shutdown().await.unwrap();
        let srv = start(store.clone()).await;
        let after = send(&srv, &src, 3, 8).await;
        eprintln!("REVIEW7 landed={landed}: after a restart 3..8 told {after:?}");
        srv.ingest.shutdown().await.unwrap();
        for verdict in ["gap", "late", "conflict", "unproven"] {
            assert_eq!(told(&again, verdict), json!(0), "landed={landed}: {again:?}");
            assert_eq!(told(&after, verdict), json!(0), "landed={landed}: {after:?}");
        }
        let objects = names(&store, ATTEMPT).await;
        eprintln!("REVIEW7 landed={landed}: objects {objects:?}");
        let mut covered = Vec::new();
        for name in &objects {
            let first: i64 = name[5..13].parse().unwrap();
            let last: i64 = name[14..22].parse().unwrap();
            covered.extend(first..=last);
        }
        covered.sort();
        assert_eq!(covered, (0..8).collect::<Vec<i64>>(), "landed={landed}: {objects:?}");
    }
}

/// A hidden part whose name covers a key it does not hold (steps 0, 2 and 4 in part 0 to 4): step 3 then step 1 are
/// late, and the part is asked for by name once.
#[tokio::test]
async fn r7_a_hidden_part_that_does_not_hold_the_key() {
    let store = Arc::new(Hide::default());
    let src = Source::plain([0, 2, 4, 3, 1].into_iter().map(|n| step(n, 0.5)).collect());
    store_batches(&store, &src, &[(0, 3)]).await;
    assert_eq!(names(&store, ATTEMPT).await, ["part-00000000-00000004.parquet"]);
    store
        .hidden
        .lock()
        .unwrap()
        .insert(path(ATTEMPT, "part-00000000-00000004.parquet"));
    let srv = start(store.clone()).await;
    let heads = store.heads.load(Ordering::SeqCst);
    let three = send(&srv, &src, 3, 4).await;
    let one = send(&srv, &src, 4, 5).await;
    let asked = store.heads.load(Ordering::SeqCst) - heads;
    let replay = send(&srv, &src, 1, 2).await;
    srv.ingest.shutdown().await.unwrap();
    eprintln!("REVIEW7 sparse hidden part: step 3 {three:?}; step 1 {one:?}; {asked} HEADs; replay of 2 {replay:?}");
    assert_eq!(told(&three, "late"), json!(1), "{three:?}");
    assert_eq!(told(&one, "late"), json!(1), "{one:?}");
    assert_eq!(told(&replay, "replayed"), json!(1), "{replay:?}");
    assert!(asked <= 1, "{asked} HEADs");
}

/// One file name in two attempts: attempt 1's part deleted, attempt 2's left out of listings. Attempt 1's replay is
/// late (its file is gone); attempt 2's replay, asked after, is replayed: one attempt's answer does not serve another.
#[tokio::test]
async fn r7_an_answer_of_one_attempt_does_not_serve_another() {
    let store = Arc::new(Hide::default());
    let other = ATTEMPT + 1;
    let mut recs: Vec<Rec> = (0..5).map(|n| step(n, 0.5)).collect();
    recs.extend((0..5).map(|n| Rec {
        attempt: other,
        step: n,
        seq: None,
        loss: 0.25,
    }));
    recs.push(step(5, 0.5));
    let src = Source::plain(recs);
    store_batches(&store, &src, &[(0, 5), (5, 10), (10, 11)]).await;
    store
        .inner
        .delete(&StorePath::from(path(ATTEMPT, "part-00000000-00000004.parquet")))
        .await
        .unwrap();
    store
        .hidden
        .lock()
        .unwrap()
        .insert(path(other, "part-00000000-00000004.parquet"));
    let srv = start(store.clone()).await;
    let first = send(&srv, &src, 0, 5).await;
    let second = send(&srv, &src, 5, 10).await;
    srv.ingest.shutdown().await.unwrap();
    eprintln!("REVIEW7 two attempts: attempt 1 {first:?}; attempt 2 {second:?}");
    assert_eq!(told(&second, "replayed"), json!(5), "{second:?}");
}
