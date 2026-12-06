//! Lane S3, step 5 (Dec 5, 2026): the fault model of the read a replay now makes of its stored object, whose hashes
//! and places match, to compare the values, against a store double over memory that fails the whole get of one object
//! on demand (the proofs are read by ranges and are not failed). Decided: an object gone since its proofs were read
//! leaves its rows unproven and is named once, and the next replay finds it gone (a gap, as after a restart); one that
//! does not decode, or whose get is refused for permission (`ledger::is_unreadable`), leaves its rows unproven, is named once
//! and is not fetched again; any other failure is UNAVAILABLE, nothing acknowledged and nothing recorded, and the same
//! batch sent again once the store answers is replayed. Each object is read once a batch, one at a time. Run on an
//! Apple M1 Pro, Dec 5, 2026. Tests only.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, TryStreamExt};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use serde_json::Value;
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use super::support::*;
use crate::lane_aa3_support;

#[derive(Clone, Copy, Debug)]
enum Fault {
    NotFound,
    PermissionDenied,
    Store,
}

#[derive(Debug, Default)]
struct Faults {
    inner: InMemory,
    /// The whole gets of each path (a read of an object's rows; its proofs are read by ranges).
    whole_gets: Mutex<HashMap<String, usize>>,
    /// A fault the whole gets of a path meet once this many of them have been answered.
    failing_after: Mutex<HashMap<String, (usize, Fault)>>,
    /// The fault every whole get of a path meets while it is set.
    failing: Mutex<HashMap<String, Fault>>,
}

impl std::fmt::Display for Faults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Faults")
    }
}

impl ObjectStore for Faults {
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
        self.inner.put_opts(location, payload, opts)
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
        async move {
            if !options.head && options.range.is_none() {
                *self.whole_gets.lock().unwrap().entry(location.to_string()).or_default() += 1;
                let count = self.whole_gets.lock().unwrap()[&location.to_string()];
                let after = self
                    .failing_after
                    .lock()
                    .unwrap()
                    .get(location.as_ref())
                    .filter(|(after, _)| count > *after)
                    .map(|(_, fault)| *fault);
                let fault = self.failing.lock().unwrap().get(location.as_ref()).copied().or(after);
                let path = location.to_string();
                match fault {
                    Some(Fault::NotFound) => {
                        return Err(object_store::Error::NotFound {
                            path,
                            source: "gone (the double)".into(),
                        })
                    }
                    Some(Fault::PermissionDenied) => {
                        return Err(object_store::Error::PermissionDenied {
                            path,
                            source: "refused (the double)".into(),
                        })
                    }
                    Some(Fault::Store) => {
                        return Err(object_store::Error::Generic {
                            store: "Faults",
                            source: "the store does not answer (the double)".into(),
                        })
                    }
                    None => {}
                }
            }
            self.inner.get_opts(location, options).await
        }
        .boxed()
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<StorePath>>,
    ) -> BoxStream<'static, object_store::Result<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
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
        self.inner.list_with_delimiter(prefix)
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

/// A server on `store` with `config`.
async fn start_with(store: Arc<Faults>, config: IngestConfig) -> Srv {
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

/// A server on `store`, storing each batch as it comes.
async fn start(store: Arc<Faults>) -> Srv {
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

fn path(name: &str) -> String {
    format!("runs/{RUN}/rank=0/attempt={ATTEMPT}/{name}")
}

const PART: &str = "part-00000000-00000004.parquet";

/// Lines `from..to` of `source` on a stream of their own: the first reply.
async fn sent(srv: &Srv, source: &Source, from: usize, to: usize) -> Result<Value, tonic::Status> {
    let mut put = lane_aa3_support::open(&srv.address, RUN, 0, schema(true)).await;
    source.send(&mut put, from, to).await;
    put.reply().await
}

fn told(reply: &Result<Value, tonic::Status>) -> [u64; 6] {
    match reply {
        Ok(reply) => verdicts(reply),
        Err(status) => panic!("{status:?}"),
    }
}

/// Every ledger entry of the attempt, in order.
async fn entries(store: &Faults) -> Vec<Value> {
    let prefix = StorePath::from(path("ledger"));
    let mut listed: Vec<ObjectMeta> = store.inner.list(Some(&prefix)).try_collect().await.unwrap();
    listed.sort_by(|one, other| one.location.cmp(&other.location));
    let mut entries = Vec::new();
    for meta in listed {
        let bytes = store.inner.get(&meta.location).await.unwrap().bytes().await.unwrap();
        entries.push(serde_json::from_slice(&bytes).unwrap());
    }
    entries
}

/// The findings of the attempt's ledger, each once.
async fn found(store: &Faults) -> Vec<Value> {
    let mut found: Vec<Value> = Vec::new();
    for entry in entries(store).await {
        for finding in entry["findings"].as_array().cloned().unwrap_or_default() {
            if !found.contains(&finding) {
                found.push(finding);
            }
        }
    }
    found
}

/// The findings that name `PART` with no key: the object named.
async fn named(store: &Faults) -> usize {
    found(store)
        .await
        .iter()
        .filter(|finding| finding.get("step").is_none() && finding["file"] == PART)
        .count()
}

fn whole_gets(store: &Faults, name: &str) -> usize {
    store.whole_gets.lock().unwrap().get(&path(name)).copied().unwrap_or(0)
}

/// Five lines stored as one part, then sent again once so that the server holds the part's proofs.
async fn stored(store: &Arc<Faults>) -> (Srv, Source) {
    let srv = start(store.clone()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    assert_eq!(told(&sent(&srv, &source, 0, 5).await), [5, 0, 0, 0, 0, 0]);
    assert_eq!(told(&sent(&srv, &source, 0, 5).await), [0, 5, 0, 0, 0, 0]);
    assert_eq!(whole_gets(store, PART), 1, "the part read once for the batch");
    (srv, source)
}

#[tokio::test]
async fn an_object_gone_since_its_proofs_were_read_leaves_its_rows_unproven_once_then_a_gap() {
    let store = Arc::new(Faults::default());
    let (srv, source) = stored(&store).await;
    store.failing.lock().unwrap().insert(path(PART), Fault::NotFound);
    let reply = sent(&srv, &source, 0, 5).await;
    assert_eq!(told(&reply), [0, 0, 0, 0, 0, 5], "{reply:?}");
    assert_eq!(named(&store).await, 1);
    // Truly gone now: the next replay asks the store again and finds it gone, inside its receipt.
    store.inner.delete(&StorePath::from(path(PART))).await.unwrap();
    let reply = sent(&srv, &source, 0, 5).await;
    assert_eq!(told(&reply), [0, 0, 0, 5, 0, 0], "{reply:?}");
    assert_eq!(named(&store).await, 1);
}

#[tokio::test]
async fn an_object_whose_get_is_refused_for_permission_leaves_its_rows_unproven_and_is_not_fetched_again() {
    let store = Arc::new(Faults::default());
    let (srv, source) = stored(&store).await;
    store
        .failing
        .lock()
        .unwrap()
        .insert(path(PART), Fault::PermissionDenied);
    for round in 0..2 {
        let reply = sent(&srv, &source, 0, 5).await;
        assert_eq!(told(&reply), [0, 0, 0, 0, 0, 5], "round {round}: {reply:?}");
    }
    assert_eq!(whole_gets(&store, PART), 2, "fetched once more, then never");
    assert_eq!(named(&store).await, 1);
    let rows = found(&store).await;
    assert_eq!(rows.len(), 6, "five rows unproven and the object named: {rows:?}");
}

#[tokio::test]
async fn an_object_that_no_longer_decodes_leaves_its_rows_unproven_and_is_named_once() {
    let store = Arc::new(Faults::default());
    let (srv, source) = stored(&store).await;
    store
        .inner
        .put(&StorePath::from(path(PART)), PutPayload::from_static(b"not parquet"))
        .await
        .unwrap();
    for round in 0..2 {
        let reply = sent(&srv, &source, 0, 5).await;
        assert_eq!(told(&reply), [0, 0, 0, 0, 0, 5], "round {round}: {reply:?}");
    }
    assert_eq!(whole_gets(&store, PART), 2, "fetched once more, then never");
    assert_eq!(named(&store).await, 1);
}

#[tokio::test]
async fn a_store_that_fails_the_read_is_unavailable_with_nothing_recorded_and_the_batch_sent_again_is_replayed() {
    let store = Arc::new(Faults::default());
    let (srv, source) = stored(&store).await;
    let before = entries(&store).await;
    store.failing.lock().unwrap().insert(path(PART), Fault::Store);
    let refused = sent(&srv, &source, 0, 5).await.expect_err("nothing acknowledged");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(entries(&store).await, before, "nothing recorded");
    store.failing.lock().unwrap().clear();
    let reply = sent(&srv, &source, 0, 5).await;
    assert_eq!(told(&reply), [0, 5, 0, 0, 0, 0], "{reply:?}");
    assert!(found(&store).await.is_empty());
}

/// A batch over three parts reads each once, one at a time; the next batch reads each once more (an object's rows are
/// not kept from one batch to the next).
#[tokio::test]
async fn each_object_is_read_once_a_batch() {
    let store = Arc::new(Faults::default());
    let srv = start(store.clone()).await;
    let source = Source::plain((0..15).map(|n| step(n, 0.5)).collect());
    for (from, to) in [(0, 5), (5, 10), (10, 15)] {
        assert_eq!(told(&sent(&srv, &source, from, to).await), [5, 0, 0, 0, 0, 0]);
    }
    let parts = [PART, "part-00000005-00000009.parquet", "part-00000010-00000014.parquet"];
    for round in 1..=2 {
        assert_eq!(told(&sent(&srv, &source, 0, 15).await), [0, 15, 0, 0, 0, 0]);
        for part in parts {
            assert_eq!(whole_gets(&store, part), round, "{part} in round {round}");
        }
    }
    let _ = srv.ingest.clone();
}

/// A create that meets another object under its part's name (`Differs`) reads that object once, keys and rows, before
/// anything is recorded: a store that fails the read of its rows is UNAVAILABLE, nothing is recorded and the rows stay
/// in the buffer; once the store answers, the flush settles them against the object (here the object holds the rows'
/// hashes and places with one value changed: one conflict). Until lane S3 any failure there left every row unproven
/// for good.
#[tokio::test]
async fn a_store_that_fails_the_read_at_a_differs_keeps_the_rows_and_records_nothing_until_it_answers() {
    let store = Arc::new(Faults::default());
    let srv = start_with(store.clone(), held_config()).await;
    let source = Source::plain((0..5).map(|n| step(n, 0.5)).collect());
    let mut put = lane_aa3_support::open(&srv.address, RUN, 0, schema(true)).await;
    source.send(&mut put, 0, 5).await;
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while srv.ingest.held(RUN, 0).is_none() {
        assert!(std::time::Instant::now() < deadline, "the rows were never held");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let mut rows = source.rows(0..5);
    rows[2].rec.loss = 0.9;
    let mut bytes = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut bytes, schema(true), None).unwrap();
    writer.write(&batch(&rows)).unwrap();
    writer.close().unwrap();
    store
        .inner
        .put(&StorePath::from(path(PART)), PutPayload::from(bytes))
        .await
        .unwrap();
    // The create's own read of the object found there is answered; the next, of its rows to compare, is not.
    store
        .failing_after
        .lock()
        .unwrap()
        .insert(path(PART), (1, Fault::Store));
    put.end_requests();
    let refused = put.reply().await.expect_err("nothing acknowledged");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert!(found(&store).await.is_empty(), "nothing recorded while the store fails");
    assert!(srv.ingest.held(RUN, 0).is_some(), "the rows stay in the buffer");
    store.failing_after.lock().unwrap().clear();
    srv.ingest.shutdown().await.unwrap();
    let found = found(&store).await;
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0]["kind"].clone(), found[0]["step"].clone()),
        (serde_json::json!("conflict"), serde_json::json!(2))
    );
}
