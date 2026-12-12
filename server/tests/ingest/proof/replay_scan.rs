//! What judging rows at or below the watermark costs against an attempt of many stored objects: rows of a stored
//! part sent again in order, stored rows sent again out of order from another file, and rows of steps no object holds,
//! a batch of each against 100 and 1,000 objects (10,000 in the ignored test), with the time each batch took, the
//! store's requests, the verdicts and the findings. Each test prints its counts (run with `--nocapture`).

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use serde_json::Value;
use tensorquill_server::ingest::Ingest;
use tensorquill_server::server::serve;
use tensorquill_server::storage::Storage;
use tokio::net::TcpListener;

use super::support::*;
use crate::lane_aa3_support;

#[derive(Debug, Default)]
struct Counts {
    gets: AtomicUsize,
    heads: AtomicUsize,
    lists: AtomicUsize,
}

impl Counts {
    fn taken(&self) -> [usize; 3] {
        [&self.gets, &self.heads, &self.lists].map(|count| count.swap(0, Ordering::SeqCst))
    }
}

#[derive(Debug)]
struct Counting {
    inner: Arc<dyn ObjectStore>,
    counts: Arc<Counts>,
}

impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Counting({})", self.inner)
    }
}

impl ObjectStore for Counting {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<PutResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        options: GetOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<GetResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let count = if options.head {
            &self.counts.heads
        } else {
            &self.counts.gets
        };
        count.fetch_add(1, Ordering::SeqCst);
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.counts.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 Path>,
    ) -> BoxFuture<'async_trait, object_store::Result<ListResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.counts.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 Path,
        to: &'life2 Path,
        options: CopyOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        self.inner.copy_opts(from, to, options)
    }
}

/// What one batch did, on a stream of its own: the time from opening the stream to its end, the store's requests
/// (gets, heads, lists), the verdicts of its acknowledgements and the offsets they acknowledged.
#[derive(Debug)]
struct Judged {
    took: Duration,
    requests: [usize; 3],
    verdicts: [u64; 6],
    offsets: Vec<Value>,
}

/// An attempt of `objects` parts written behind the server's back, part `at` holding steps `10 at` to `10 at + 8` of
/// one file (step `10 at + 9` is in no object); then three batches of `rows` rows at or below the watermark, each
/// on a stream of its own: the file's first rows in order, stored rows in a random order as lines of another file,
/// and rows of steps no object holds. Gives each batch's `Judged` and the attempt's findings after the three.
async fn judged(objects: i64, rows: usize) -> (Vec<Judged>, Vec<Value>) {
    let dir = tempfile::tempdir().unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let source = Source::plain((0..objects * 10).map(|at| step(at, 0.5)).collect());
    let writing = Storage::new(local.clone(), "".into());
    for at in 0..objects {
        let first = (at * 10) as usize;
        writing
            .write_part(
                RUN,
                0,
                ATTEMPT,
                &[converted(&source, first, first + 9)],
                at * 10,
                at * 10 + 8,
            )
            .await
            .unwrap();
    }
    let counts = Arc::new(Counts::default());
    let counting: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: local,
        counts: counts.clone(),
    });
    let ingest = Ingest::new(Storage::new(counting, "".into()), held_config());
    let flusher = ingest.spawn_flusher();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(serve(listener, ingest.clone(), None, None, async {
        let _ = stopped.await;
    }));
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut pick = |below: i64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % below as u64) as i64
    };
    let spread: Vec<i64> = (0..rows).map(|_| pick(objects)).collect();
    let shuffled = Source::plain(spread.iter().map(|at| step(at * 10 + pick(9), 0.5)).collect());
    let holes = Source::plain(spread.iter().map(|at| step(at * 10 + 9, 0.5)).collect());
    let mut judged = Vec::new();
    for (of, until) in [
        (&source, rows.min(source.recs.len())),
        (&shuffled, rows),
        (&holes, rows),
    ] {
        let sent = converted(of, 0, until);
        counts.taken();
        let began = Instant::now();
        let mut put = lane_aa3_support::open(&address, RUN, 0, sent.schema()).await;
        put.send_meta(sent, &of.metadata(0, until, &[])).await;
        let replies = put.finish().await;
        let took = began.elapsed();
        judged.push(Judged {
            took,
            requests: counts.taken(),
            verdicts: summed(&replies),
            offsets: replies.iter().map(|reply| reply["end_byte_offset"].clone()).collect(),
        });
    }
    let _ = stop.send(());
    flusher.abort();
    (judged, findings(dir.path(), ATTEMPT))
}

/// The findings by kind and count, with the files they name.
fn kinds(findings: &[Value]) -> std::collections::BTreeMap<String, usize> {
    let mut kinds = std::collections::BTreeMap::new();
    for finding in findings {
        *kinds
            .entry(finding["kind"].as_str().unwrap_or("?").to_string())
            .or_default() += 1;
    }
    kinds
}

async fn measured(objects: i64) {
    let rows = 1000;
    let (judged, findings) = judged(objects, rows).await;
    for (name, batch) in ["in order", "out of order", "in no object"].iter().zip(&judged) {
        eprintln!(
            "{objects} objects, {rows} rows {name}: {:?}, requests (gets, heads, lists) {:?}, verdicts {:?}, offsets {:?}",
            batch.took, batch.requests, batch.verdicts, batch.offsets
        );
    }
    eprintln!("{objects} objects: findings {:?}", kinds(&findings));
    for batch in &judged {
        assert_eq!(batch.verdicts.iter().sum::<u64>(), rows as u64, "{batch:?}");
    }
    assert_eq!(
        judged[0].verdicts[1],
        rows as u64 / 10 * 9,
        "the stored rows in order are replays: {:?}",
        judged[0]
    );
    assert_eq!(
        judged[1].verdicts[2], rows as u64,
        "stored rows of another file conflict: {:?}",
        judged[1]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn rows_at_or_below_the_watermark_against_100_and_1000_objects() {
    measured(100).await;
    measured(1000).await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "a measurement: writes 10,000 parts"]
async fn rows_at_or_below_the_watermark_against_10000_objects() {
    measured(10_000).await;
}
