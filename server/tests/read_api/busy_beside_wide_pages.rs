//! Lane AN-2, round ten: when a one-row page is `503 busy` beside wide pages. Two pages that each take half
//! of the budget's shared part (a 16 MiB page does) fill it while they are built; a smaller read then waits
//! for a share, and is refused only when none comes back within its wait (`busy_after`, 2 s). On local disk a
//! 16 MiB page is built in a tenth of a second and the wait ends served (the review of round nine: 50 of 50,
//! the worst wait 42 ms). From a store slow enough that the two builds outlast the wait, it is refused.

use std::fmt;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// A store whose reads of the wide run's parts each take `delay` (a slow store: a page of that run is built
/// slowly), every other read at once.
#[derive(Debug)]
struct Slow {
    inner: Arc<dyn ObjectStore>,
    delay: Duration,
}

impl fmt::Display for Slow {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Slow({})", self.inner)
    }
}

impl ObjectStore for Slow {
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
        let delay = if location.as_ref().contains("runs/wide/") && location.as_ref().contains("part-") {
            self.delay
        } else {
            Duration::ZERO
        };
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            self.inner.get_opts(location, options).await
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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

fn batch(run: &str, steps: std::ops::Range<i64>, width: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![run; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(Float64Array::from(vec![1.0; n])),
            Arc::new(StringArray::from(
                steps
                    .iter()
                    .map(|step| format!("{step:08}").repeat(width / 8))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

/// Status and how long the answer took, for `path` on a connection of its own.
async fn get(address: SocketAddr, path: &str) -> (Option<u16>, Duration) {
    let began = Instant::now();
    let Ok(mut stream) = TcpStream::connect(address).await else {
        return (None, began.elapsed());
    };
    let request = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).await.is_err() {
        return (None, began.elapsed());
    }
    let mut seen = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(60), stream.read_to_end(&mut seen)).await;
    let status = String::from_utf8_lossy(&seen[..seen.len().min(12)])
        .get(9..12)
        .and_then(|s| s.parse().ok());
    (status, began.elapsed())
}

const WIDE: &str = "/v1/runs/wide/ranks/0/rows?columns=blob&page_size=10000";
const ONE_ROW: &str = "/v1/runs/narrow/ranks/0/rows?columns=grad_norm&page_size=1";

/// Two 16 MiB pages built from a store whose every read of their parts takes 2 s hold the whole shared part
/// for longer than a one-row page waits, and it is `503 busy`; once they are built it is answered. The
/// refusal is asserted only while the server shows the shared part full through the one-row page's ask
/// (`Api::budget_seen`: nothing given back between).
#[tokio::test(flavor = "multi_thread")]
async fn a_one_row_page_is_busy_while_two_wide_pages_are_built_from_a_slow_store() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    for run in ["wide", "narrow"] {
        std::fs::create_dir_all(dir.path().join(format!("runs/{run}"))).unwrap();
        std::fs::write(
            dir.path().join(format!("runs/{run}/watchdog.json")),
            br#"{"written_at_ms": 5, "summary": "active", "ranks": [{"rank": 0, "last_step": 9}]}"#,
        )
        .unwrap();
    }
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    for first in [0i64, 400, 800] {
        storage
            .write_part(
                "wide",
                0,
                1,
                &[batch("wide", first..first + 400, 20_000)],
                first,
                first + 399,
            )
            .await
            .unwrap();
    }
    storage
        .write_part("narrow", 0, 1, &[batch("narrow", 0..10, 8)], 0, 9)
        .await
        .unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(Slow {
        inner: local,
        delay: Duration::from_secs(2),
    });
    let config = HttpConfig {
        store_id: Some("0123".into()),
        ..HttpConfig::default()
    };
    let cap = config.body_budget;
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Arc::new(Api::new(config, store, "".into()));
    std::mem::forget(http::start(listener, Arc::clone(&api)).unwrap());
    let wide: Vec<_> = (0..2).map(|_| tokio::spawn(get(address, WIDE))).collect();
    // Both builds hold half of the shared part each (the whole of it) before the one-row page is asked.
    let began = Instant::now();
    while api.budget_seen().used < cap - 1024 {
        assert!(
            began.elapsed() < Duration::from_secs(60),
            "the two builds never held the shared part: {:?}",
            api.budget_seen()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let held = api.budget_seen();
    let (refused, took) = get(address, ONE_ROW).await;
    let after = api.budget_seen();
    assert_eq!(
        after.given_back, held.given_back,
        "a share came back during the ask: {held:?} {after:?}"
    );
    assert_eq!(
        refused,
        Some(503),
        "beside two builds holding the shared part, after {took:?}"
    );
    for page in wide {
        assert_eq!(page.await.unwrap().0, Some(200));
    }
    assert_eq!(get(address, ONE_ROW).await.0, Some(200));
}
