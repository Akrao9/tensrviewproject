//! An independent review of lane S3 (values compared on every replay), Dec 5, 2026: the conditional get, the rows kept
//! between batches and their cap, against a store double over memory. Run on an Apple M1 Pro, Dec 5, 2026. This file
//! holds the review's first test; its three tests of the rows kept between batches come with that mechanism.

#![allow(dead_code)] // the double's knobs and helpers serve the review's later tests too

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, TryStreamExt};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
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
    Store,
}

#[derive(Debug, Default)]
struct Double {
    inner: InMemory,
    served: Mutex<HashMap<String, usize>>,
    whole_gets: Mutex<HashMap<String, usize>>,
    /// Faults met by the next whole gets of a path, one each, in order.
    next_faults: Mutex<HashMap<String, Vec<Fault>>>,
    ignore_if_none_match: AtomicBool,
    no_etag: AtomicBool,
    slow_ms: AtomicUsize,
}

impl std::fmt::Display for Double {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Double")
    }
}

impl ObjectStore for Double {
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
        mut options: GetOptions,
    ) -> BoxFuture<'c, object_store::Result<GetResult>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        async move {
            let whole = !options.head && options.range.is_none();
            let path = location.to_string();
            if whole && path.ends_with(".parquet") {
                *self.whole_gets.lock().unwrap().entry(path.clone()).or_default() += 1;
                let slow = self.slow_ms.load(Ordering::SeqCst);
                if slow > 0 {
                    tokio::time::sleep(Duration::from_millis(slow as u64)).await;
                }
                let fault = {
                    let mut faults = self.next_faults.lock().unwrap();
                    faults
                        .get_mut(&path)
                        .and_then(|list| (!list.is_empty()).then(|| list.remove(0)))
                };
                match fault {
                    Some(Fault::NotFound) => {
                        return Err(object_store::Error::NotFound {
                            path,
                            source: "gone (the double)".into(),
                        })
                    }
                    Some(Fault::Store) => {
                        return Err(object_store::Error::Generic {
                            store: "Double",
                            source: "the store does not answer (the double)".into(),
                        })
                    }
                    None => {}
                }
                if self.ignore_if_none_match.load(Ordering::SeqCst) {
                    options.if_none_match = None;
                }
            }
            let mut got = self.inner.get_opts(location, options).await;
            if let Ok(got) = got.as_mut() {
                if self.no_etag.load(Ordering::SeqCst) {
                    got.meta.e_tag = None;
                }
                if whole && path.ends_with(".parquet") {
                    *self.served.lock().unwrap().entry(path).or_default() += 1;
                }
            }
            got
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

async fn start_with(store: Arc<Double>, config: IngestConfig) -> Srv {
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

fn each_batch() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        flush_interval: Duration::from_secs(3600),
        ..IngestConfig::default()
    }
}

fn path_of(run: &str, name: &str) -> String {
    format!("runs/{run}/rank=0/attempt={ATTEMPT}/{name}")
}

/// Lines from..to of source as a batch of run run (the run_id column and the metadata changed).
async fn send_run(put: &mut lane_aa3_support::Put, run: &str, source: &Source, from: usize, to: usize) {
    let rows = batch(&source.rows(from..to));
    let mut columns = rows.columns().to_vec();
    columns[1] = Arc::new(arrow::array::StringArray::from(vec![run; to - from]));
    let rows = arrow::array::RecordBatch::try_new(rows.schema(), columns).unwrap();
    let metadata = source
        .metadata(from, to, &[])
        .replace(&format!("\"{RUN}\""), &format!("\"{run}\""));
    put.send_meta(rows, &metadata).await;
}

async fn stream(srv: &Srv, run: &str) -> lane_aa3_support::Put {
    lane_aa3_support::open(&srv.address, run, 0, schema(true)).await
}

async fn found(store: &Double, run: &str) -> Vec<Value> {
    let prefix = StorePath::from(path_of(run, "ledger"));
    let mut listed: Vec<ObjectMeta> = store.inner.list(Some(&prefix)).try_collect().await.unwrap();
    listed.sort_by(|one, other| one.location.cmp(&other.location));
    let mut found = Vec::new();
    for meta in listed {
        let bytes = object_store::ObjectStoreExt::get(&store.inner, &meta.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let entry: Value = serde_json::from_slice(&bytes).unwrap();
        for finding in entry["findings"].as_array().cloned().unwrap_or_default() {
            if !found.contains(&finding) {
                found.push(finding);
            }
        }
    }
    found
}

fn served(store: &Double, run: &str, name: &str) -> usize {
    store
        .served
        .lock()
        .unwrap()
        .get(&path_of(run, name))
        .copied()
        .unwrap_or(0)
}

const A: &str = "part-00000000-00000004.parquet";
const B: &str = "part-00000005-00000009.parquet";

/// Two parts stored, then the ten lines sent again once so that their proofs are held.
async fn two_parts(srv: &Srv, run: &str, source: &Source) {
    for (from, to) in [(0, 5), (5, 10)] {
        let mut put = stream(srv, run).await;
        send_run(&mut put, run, source, from, to).await;
        assert_eq!(verdicts(&put.reply().await.unwrap()), [5, 0, 0, 0, 0, 0]);
    }
    let mut put = stream(srv, run).await;
    send_run(&mut put, run, source, 0, 10).await;
    assert_eq!(verdicts(&put.reply().await.unwrap()), [0, 10, 0, 0, 0, 0]);
}

/// A batch over two parts whose first part's get meets "not found" once and whose second part's get meets a store
/// failure once: the batch is UNAVAILABLE, and must record nothing. Sent again once the store answers, every row
/// must read replayed with no finding.
#[tokio::test]
async fn unavailable_at_a_second_object_records_nothing_of_the_first() {
    let store = Arc::new(Double::default());
    let srv = start_with(store.clone(), each_batch()).await;
    let run = "partial";
    let source = Source::plain((0..10).map(|n| step(n, 0.5)).collect());
    two_parts(&srv, run, &source).await;
    store
        .next_faults
        .lock()
        .unwrap()
        .insert(path_of(run, A), vec![Fault::NotFound]);
    store
        .next_faults
        .lock()
        .unwrap()
        .insert(path_of(run, B), vec![Fault::Store]);
    let mut put = stream(&srv, run).await;
    send_run(&mut put, run, &source, 0, 10).await;
    let refused = put.reply().await.expect_err("UNAVAILABLE");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    let mut put = stream(&srv, run).await;
    send_run(&mut put, run, &source, 0, 10).await;
    let reply = put.reply().await.unwrap();
    drop(put);
    srv.ingest.shutdown().await.unwrap();
    let found = found(&store, run).await;
    assert_eq!(
        (verdicts(&reply), found.clone()),
        ([0, 10, 0, 0, 0, 0], vec![]),
        "the batch sent again after an UNAVAILABLE: {reply}; findings {found:?}"
    );
}
