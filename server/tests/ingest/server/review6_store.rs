//! An independent review of 2e75fe27 (lane S2's round 5, Dec 5, 2026), against a store double of the review's own:
//! listings that leave out named objects, and counts of listings, HEADs and reads. Each test fails at 2e75fe27; run on
//! an Apple M1 Pro, Dec 5, 2026. Tests only.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use futures::future::BoxFuture;
use futures::FutureExt;
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, PutMultipartOptions, PutOptions,
    PutPayload, PutResult,
};
use serde_json::json;

use super::*;

#[derive(Debug, Default)]
struct HideStore {
    inner: InMemory,
    /// File names a folder's listing (with a delimiter) leaves out.
    hide: Mutex<HashSet<String>>,
    /// While set, a folder's listing leaves out every part and scalars object.
    hide_all: AtomicBool,
    lists: AtomicUsize,
    heads: AtomicUsize,
    gets: AtomicUsize,
}

impl std::fmt::Display for HideStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HideStore")
    }
}

impl HideStore {
    fn counts(&self) -> (usize, usize, usize) {
        (
            self.lists.load(Ordering::SeqCst),
            self.heads.load(Ordering::SeqCst),
            self.gets.load(Ordering::SeqCst),
        )
    }
}

impl ObjectStore for HideStore {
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
        if options.head {
            self.heads.fetch_add(1, Ordering::SeqCst);
        } else {
            self.gets.fetch_add(1, Ordering::SeqCst);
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
        self.lists.fetch_add(1, Ordering::SeqCst);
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
        async move {
            self.lists.fetch_add(1, Ordering::SeqCst);
            let mut listed = self.inner.list_with_delimiter(prefix).await?;
            let hide = self.hide.lock().unwrap().clone();
            let all = self.hide_all.load(Ordering::SeqCst);
            listed.objects.retain(|object| {
                let name = object.location.filename().unwrap_or_default();
                let stored = name.ends_with(".parquet") && (name.starts_with("part-") || name.starts_with("scalars-"));
                !(hide.contains(name) || (all && stored))
            });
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

async fn verdicts(put: &mut Put) -> serde_json::Value {
    match tokio::time::timeout(Duration::from_secs(600), put.acks.next())
        .await
        .expect("a reply")
    {
        Some(Ok(result)) => serde_json::from_slice::<serde_json::Value>(&result.app_metadata).unwrap(),
        other => panic!("{other:?}"),
    }
}

fn one_by_one() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        ..manual()
    }
}

/// A store holding parts of one row each, steps 0..n, of run-a rank 0 (one attempt), written by a server.
async fn stored_one_by_one(n: i64) -> Arc<HideStore> {
    let store = Arc::new(HideStore::default());
    let server = start_on(store.clone(), one_by_one(), None).await;
    let mut put = open(&server, 0).await;
    for step in 0..n {
        put.send(batch(0, step..step + 1), step + 1).await;
        assert_eq!(put.ack().await, Ok(step + 1));
    }
    drop(put);
    server.ingest.shutdown().await.unwrap();
    store
}

async fn part_paths(store: &HideStore) -> Vec<StorePath> {
    let all: Vec<ObjectMeta> = store.inner.list(None).try_collect().await.unwrap();
    let mut parts: Vec<StorePath> = all
        .into_iter()
        .map(|meta| meta.location)
        .filter(|location| location.filename().is_some_and(|name| name.starts_with("part-")))
        .collect();
    parts.sort();
    parts
}

/// What one replay batch of steps costs a server that takes the rank up: lists, HEADs, reads, time, and its verdicts.
async fn replay_cost(store: &Arc<HideStore>, batches: &[std::ops::Range<i64>]) -> Vec<String> {
    let server = start_on(store.clone(), one_by_one(), None).await;
    let mut said = Vec::new();
    for steps in batches {
        let mut put = open(&server, 0).await;
        let before = store.counts();
        let began = Instant::now();
        // From the first step's offset (each step is one byte), so each row is at the place it was stored.
        put.at = steps.start;
        put.send(batch(0, steps.clone()), steps.end).await;
        let told = verdicts(&mut put).await;
        let after = store.counts();
        said.push(format!(
            "steps {steps:?}: {:.3} s, lists {}, heads {}, gets {}; verdicts {}",
            began.elapsed().as_secs_f64(),
            after.0 - before.0,
            after.1 - before.1,
            after.2 - before.2,
            told["verdicts"]
        ));
    }
    said
}

/// The cost of a listing found wrong (new in round 5): 300 parts of one row; listings leave every part out. A replay
/// batch of 50 rows, each in its own part, lists the folder and asks for every part the ledger names by name once
/// per row, not once per batch: 50 listings and 15,050 HEADs here, and at 2,000 parts 100,050 HEADs for one batch
/// of 50 rows (0.93 s in memory; at a remote store's tens of milliseconds a HEAD, about half an hour), every batch.
/// With the parts truly deleted instead (0, 1 or 50 of 2,000), the listing is kept and the HEADs are asked once.
#[tokio::test]
async fn r6_a_listing_found_wrong_is_not_asked_again_for_every_row() {
    let store = stored_one_by_one(300).await;
    store.hide_all.store(true, Ordering::SeqCst);
    let before = store.counts();
    let said = replay_cost(&store, std::slice::from_ref(&(100..150))).await;
    let heads = store.counts().1 - before.1;
    eprintln!("REVIEW6 cost, listings leave every part out: {}", said.join("; "));
    assert!(
        heads <= 300 + 2 * 50,
        "{heads} HEADs for one batch of 50 replayed rows over 300 parts: {said:?}"
    );
}

/// A listing that leaves out a part only an older checkpoint names, and shows an object the ledger does not name (an
/// orphan written after the server took the rank up): the count matches the ledger's, so the checkpoints are not
/// walked and the part is not asked for by name. A replay of its row, which is stored, is to be replayed.
#[tokio::test]
async fn r6_an_orphan_and_a_part_missing_from_the_listing_together() {
    for orphan in [false, true] {
        let store = stored_one_by_one(300).await;
        let first = part_paths(&store).await.into_iter().next().unwrap();
        assert!(first.filename().unwrap().starts_with("part-00000000-"), "{first}");
        let server = start_on(store.clone(), one_by_one(), None).await;
        let mut put = open(&server, 0).await;
        put.send(batch(0, 300..301), 301).await;
        let told = verdicts(&mut put).await;
        assert_eq!(told["verdicts"]["stored"], json!(1), "{told}");
        store.hide.lock().unwrap().insert(first.filename().unwrap().to_string());
        if orphan {
            let folder = first.parts().take(first.parts().count() - 1).collect::<StorePath>();
            let bytes = store.inner.get(&first).await.unwrap().bytes().await.unwrap();
            store
                .inner
                .put(&folder.clone().join("scalars-00000000-00000000.parquet"), bytes.into())
                .await
                .unwrap();
        }
        let mut put = open(&server, 0).await;
        put.send(batch(0, 0..1), 1).await;
        let told = verdicts(&mut put).await;
        eprintln!("REVIEW6 orphan={orphan}: replay of step 0 told {told}");
        assert_eq!(told["verdicts"]["replayed"], json!(1), "orphan={orphan}: {told}");
    }
}

/// An attempt whose part was stored and whose first ledger entry was not (a crash between the two: no ledger
/// entry at all), taken up while listings with a delimiter leave every part out. A replay of the stored rows is to
/// be replayed, never stored a second time and never told late or gap.
#[tokio::test]
#[ignore = "a recorded limit, outside the fault model: an attempt with no ledger entry under a listing that leaves its parts out cannot be proven, and the replay is told late (proving.rs, the module's doc)"]
async fn r6_a_part_with_no_ledger_entry_under_a_short_listing() {
    let store = Arc::new(HideStore::default());
    {
        let server = start_on(store.clone(), one_by_one(), None).await;
        let mut put = open(&server, 0).await;
        put.send(batch(0, 0..10), 10).await;
        assert_eq!(put.ack().await, Ok(10));
        drop(put);
        server.ingest.shutdown().await.unwrap();
    }
    let all: Vec<ObjectMeta> = store.inner.list(None).try_collect().await.unwrap();
    for meta in all.iter().filter(|meta| meta.location.as_ref().contains("/ledger/")) {
        store.inner.delete(&meta.location).await.unwrap();
    }
    store.hide_all.store(true, Ordering::SeqCst);
    let server = start_on(store.clone(), one_by_one(), None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..5), 5).await;
    let told = verdicts(&mut put).await;
    let parts = part_paths(&store).await;
    eprintln!("REVIEW6 no entry, short listing: replay told {told}; parts {parts:?}");
    assert_eq!(parts.len(), 1, "{parts:?}");
    assert_eq!(told["verdicts"]["replayed"], json!(5), "{told}");
}
