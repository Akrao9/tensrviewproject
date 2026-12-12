//! What judging rows at or below the watermark costs against an attempt of many stored objects: rows of a stored
//! part sent again in order, stored rows sent again in a random order, the same steps as lines of another file, and
//! rows of steps no object holds, a batch of each against 100 and 1,000 objects (10,000 in the ignored test); and
//! the same against objects every listing leaves out and the attempt's ledger names. With the time each batch took
//! (a debug build), the store's requests, the verdicts and the findings. Each test prints its counts (run with
//! `--nocapture`).

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt};
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use serde_json::Value;
use tensorquill_server::ingest::Ingest;
use tensorquill_server::ledger::{Additions, FileEntry, FileKind, Ledger, Writer};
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
    /// Every listing leaves out the parts while set.
    hide: AtomicBool,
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
        let hide = self.counts.hide.load(Ordering::SeqCst);
        self.inner
            .list(prefix)
            .filter(move |listed| {
                futures::future::ready(!(hide && listed.as_ref().is_ok_and(|meta| is_part_name(&meta.location))))
            })
            .boxed()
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
        let hide = self.counts.hide.load(Ordering::SeqCst);
        let listed = self.inner.list_with_delimiter(prefix);
        async move {
            let mut listed = listed.await?;
            if hide {
                listed.objects.retain(|meta| !is_part_name(&meta.location));
            }
            Ok(listed)
        }
        .boxed()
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

fn is_part_name(location: &Path) -> bool {
    location
        .filename()
        .is_some_and(|name| name.starts_with("part-") && name.ends_with(".parquet"))
}

/// What one batch did, on a stream of its own: the time from opening the stream to its end, the store's requests
/// (gets, heads, lists), the verdicts of its acknowledgements and the offsets they acknowledged.
#[derive(Debug)]
struct Judged {
    sent: usize,
    took: Duration,
    requests: [usize; 3],
    verdicts: [u64; 6],
    offsets: Vec<Value>,
}

/// An attempt of `objects` parts written behind the server's back, part `at` holding steps `10 at` to `10 at + 8` of
/// one file (step `10 at + 9` is in no object); then batches of `rows` rows at or below the watermark, each on a
/// stream of its own: the file's first rows in order, the file's stored rows in a random order, the same steps as
/// lines of another file, and rows of steps no object holds. With `hidden`, the attempt's ledger names every part,
/// every listing leaves them out, and only the second and the last batch are sent. Gives each batch's `Judged` and
/// the attempt's findings after them.
async fn judged(objects: i64, rows: usize, hidden: bool) -> (Vec<Judged>, Vec<Value>) {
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
    if hidden {
        let mut ledger = Ledger::open(&writing, RUN, 0, ATTEMPT, Writer::new("measure", "store"))
            .await
            .unwrap();
        let mut additions = Additions::default();
        for at in 0..objects {
            additions.files.push(FileEntry {
                key: format!("part-{:08}-{:08}.parquet", at * 10, at * 10 + 8),
                kind: FileKind::Part,
                first: at * 10,
                last: at * 10 + 8,
                rows: 9,
                bytes: 0,
                hashed: true,
                adopted: false,
            });
        }
        ledger.append(additions).await.unwrap();
    }
    let counts = Arc::new(Counts::default());
    counts.hide.store(hidden, Ordering::SeqCst);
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
    let steps: Vec<i64> = spread.iter().map(|at| at * 10 + pick(9)).collect();
    let span = source.recs.len().min(rows * 3);
    let mut places: Vec<usize> = (0..span).filter(|place| place % 10 != 9).collect();
    for at in (1..places.len()).rev() {
        places.swap(at, pick(at as i64 + 1) as usize);
    }
    places.truncate(rows);
    let skipped: Vec<usize> = (0..span).filter(|place| !places.contains(place)).collect();
    let shuffled = Source::plain(steps.iter().map(|at| step(*at, 0.5)).collect());
    let holes = Source::plain(spread.iter().map(|at| step(at * 10 + 9, 0.5)).collect());
    let whole = converted(&source, 0, source.recs.len());
    let own = whole.slice(0, 0);
    let own = arrow::compute::concat_batches(
        &own.schema(),
        places
            .iter()
            .map(|place| whole.slice(*place, 1))
            .collect::<Vec<_>>()
            .iter(),
    )
    .unwrap();
    let in_order = converted(&source, 0, rows.min(source.recs.len()));
    let mut sending = vec![
        (in_order, source.metadata(0, rows.min(source.recs.len()), &[])),
        (own, source.metadata(0, span, &skipped)),
        (converted(&shuffled, 0, rows), shuffled.metadata(0, rows, &[])),
        (converted(&holes, 0, rows), holes.metadata(0, rows, &[])),
    ];
    if hidden {
        sending = vec![sending.remove(1), sending.remove(2)];
    }
    let mut judged = Vec::new();
    for (sent, meta) in sending {
        let rows_sent = sent.num_rows();
        counts.taken();
        let began = Instant::now();
        let mut put = lane_aa3_support::open(&address, RUN, 0, sent.schema()).await;
        put.send_meta(sent, &meta).await;
        let replies = put.finish().await;
        let took = began.elapsed();
        judged.push(Judged {
            sent: rows_sent,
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
    let (judged, findings) = judged(objects, rows, false).await;
    for (name, batch) in ["in order", "in a random order", "of another file", "in no object"]
        .iter()
        .zip(&judged)
    {
        eprintln!(
            "{objects} objects, {} rows {name}: {:?}, requests (gets, heads, lists) {:?}, verdicts {:?}, offsets {:?}",
            batch.sent, batch.took, batch.requests, batch.verdicts, batch.offsets
        );
    }
    eprintln!("{objects} objects: findings {:?}", kinds(&findings));
    for batch in &judged {
        assert_eq!(batch.verdicts.iter().sum::<u64>(), batch.sent as u64, "{batch:?}");
    }
    assert_eq!(
        judged[0].verdicts[1],
        rows as u64 / 10 * 9,
        "the stored rows in order are replays: {:?}",
        judged[0]
    );
    assert_eq!(
        judged[1].verdicts[1], judged[1].sent as u64,
        "stored rows in a random order are replays: {:?}",
        judged[1]
    );
    assert_eq!(
        judged[2].verdicts[2], rows as u64,
        "stored rows of another file conflict: {:?}",
        judged[2]
    );
    let (hidden, findings) = judged_hidden(objects, rows).await;
    for (name, batch) in ["in a random order", "in no object"].iter().zip(&hidden) {
        eprintln!(
            "{objects} objects the listing leaves out, {} rows {name}: {:?}, requests (gets, heads, lists) {:?}, verdicts {:?}, offsets {:?}",
            batch.sent, batch.took, batch.requests, batch.verdicts, batch.offsets
        );
    }
    eprintln!(
        "{objects} objects the listing leaves out: findings {:?}",
        kinds(&findings)
    );
    assert_eq!(
        hidden[0].verdicts[1], hidden[0].sent as u64,
        "stored rows the ledger names are replays: {:?}",
        hidden[0]
    );
}

async fn judged_hidden(objects: i64, rows: usize) -> (Vec<Judged>, Vec<Value>) {
    judged(objects, rows, true).await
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
