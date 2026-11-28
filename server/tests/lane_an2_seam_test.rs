//! Lane AN-2 round two, the seam with the catalog (lane AN-1): the read API answered by the catalog once
//! it is level, and from the store while it is off, with the same bodies; a run stored while the server
//! runs comes into the listing; a first page of runs from a level catalog makes no store request;
//! `--catalog PATH` naming a folder or another program's file stops the server and leaves it as it was.

use std::fmt;
use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::datatypes::{DataType, Field, Schema};
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use serde_json::{json, Value};
use tensorquill_server::catalog::{self, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::read::CatalogIndex;
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Debug, Default)]
struct Counts {
    gets: AtomicUsize,
    lists: AtomicUsize,
    puts: AtomicUsize,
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
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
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
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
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
        self.counts.gets.fetch_add(1, Ordering::SeqCst);
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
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
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.copy_opts(from, to, options)
    }
}

fn put(dir: &FsPath, relative: &str, document: &Value) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_vec_pretty(document).unwrap()).unwrap();
}

/// A store of two runs as a server leaves one: `run.json`, `watchdog.json`, each rank's `incidents.json`
/// (two entries of one kind, so a kind counts once) and a part.
async fn two_runs(dir: &FsPath, storage: &Storage) {
    std::fs::write(dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    for (run, written, project) in [("run-a", 2000, "p"), ("run-b", 1000, "q")] {
        put(
            dir,
            &format!("runs/{run}/run.json"),
            &json!({"run_id": run, "project": project, "name": "the name", "run_id_source": "given"}),
        );
        put(
            dir,
            &format!("runs/{run}/watchdog.json"),
            &json!({
            "schema_version": 1, "run_id": run, "written_at_ms": written, "summary": "active", "world_size": 2,
            "ranks": [{"rank": 0, "state": "active", "severity": null, "attempt": 1, "last_step": 9, "host": "node-1"},
                      {"rank": 1, "state": "silent", "severity": "warning", "attempt": 1, "last_step": 7, "end_state": {"code": "x"}}]}),
        );
        for rank in 0..2 {
            put(
                dir,
                &format!("runs/{run}/rank={rank}/incidents.json"),
                &json!({
                "schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "last_step": 5 + rank, "steps": 6, "rebuilds": 0,
                "incidents": [{"kind": "non_finite", "class": "invariant", "step": 3 + rank}, {"kind": "non_finite", "class": "invariant", "step": 8},
                              {"kind": "loss_spike", "step": 4}],
                "kind_checks": {"non_finite": {"value": "checked", "records": 6}, "update_spike": {"value": "unavailable"}}}),
            );
            let schema = Arc::new(Schema::new(vec![
                Field::new("run_id", DataType::Utf8, false),
                Field::new("rank", DataType::Int32, false),
                Field::new("attempt", DataType::Int64, false),
                Field::new("step", DataType::Int64, false),
            ]));
            let rows: String = (0..10)
                .map(|step| format!("{{\"run_id\": \"{run}\", \"rank\": {rank}, \"attempt\": 1, \"step\": {step}}}\n"))
                .collect();
            let batch = arrow::json::ReaderBuilder::new(schema)
                .build(std::io::Cursor::new(rows))
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
            storage.write_part(run, rank, 1, &[batch], 0, 9).await.unwrap();
        }
    }
}

async fn level(catalog: &Catalog) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while catalog.status().state != CatalogState::Ready {
        assert!(
            Instant::now() < deadline,
            "the catalog was not level within 30 s: {:?}",
            catalog.status()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn config() -> HttpConfig {
    HttpConfig {
        store_id: Some("0123abcd".into()),
        protocol: 5,
        ..HttpConfig::default()
    }
}

async fn listen(api: Api) -> SocketAddr {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(api)).unwrap());
    address
}

async fn get(address: SocketAddr, path: &str) -> (u16, Value) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let answer = String::from_utf8(answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (
        status,
        serde_json::from_str(body).unwrap_or(Value::String(body.to_string())),
    )
}

const PATHS: [&str; 8] = [
    "/v1/runs",
    "/v1/runs?limit=1",
    "/v1/runs?project=q",
    "/v1/runs/run-a",
    "/v1/runs/run-a/ranks",
    "/v1/runs/run-a/ranks?limit=1",
    "/v1/runs/run-b/ranks/1/report",
    "/v1/runs/run-a/incidents",
];

/// The same store read with the catalog level, and with no catalog: the same bodies, compared as JSON
/// values (a document the catalog holds comes back with its keys sorted; the store's keeps its order).
/// Then, with the catalog stopped (its state `off`), the catalog's own read API answers from the store,
/// the same again.
#[tokio::test(flavor = "multi_thread")]
async fn the_catalog_and_the_store_give_the_same_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(store.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    for path in PATHS {
        let (from_catalog, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(from_catalog.0, 200, "{path}: {}", from_catalog.1);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, status) = get(indexed, "/v1/status").await;
    assert_eq!(status["catalog"]["state"], "ready");
    let reader = catalog.reader();
    catalog.stop().await;
    let stopped =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(reader)))).await;
    for path in PATHS {
        assert_eq!(
            get(stopped, path).await,
            get(plain, path).await,
            "{path}, the catalog off"
        );
    }
    assert_eq!(get(stopped, "/v1/status").await.1["catalog"]["state"], "off");
}

/// A first page of runs from a level catalog makes no request of the store at all; with no catalog it
/// lists the store. A run stored while the server runs comes into the catalog's listing.
#[tokio::test(flavor = "multi_thread")]
async fn a_first_page_from_a_level_catalog_asks_nothing_of_the_store_and_a_new_run_comes_in() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let counts = Arc::new(Counts::default());
    let store: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: local.clone(),
        counts: counts.clone(),
    });
    two_runs(&store_dir, &Storage::new(local.clone(), "".into())).await;
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (events, inbox) = catalog::channel(settings.queue);
    let writing = Storage::new(local.clone(), "".into()).with_events(events);
    let CatalogStart::On(catalog) = Catalog::start(
        &settings,
        inbox,
        Storage::new(local.clone(), "".into()),
        "0123abcd",
        Some(&store_dir),
    )
    .await
    .unwrap() else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    let before = (counts.lists.load(Ordering::SeqCst), counts.gets.load(Ordering::SeqCst));
    let (status, page) = get(indexed, "/v1/runs").await;
    assert_eq!(status, 200);
    assert_eq!(page["runs"].as_array().unwrap().len(), 2);
    assert_eq!(
        (counts.lists.load(Ordering::SeqCst), counts.gets.load(Ordering::SeqCst)),
        before,
        "the catalog's page asked the store"
    );
    get(plain, "/v1/runs").await;
    assert!(
        counts.lists.load(Ordering::SeqCst) > before.0,
        "the store path lists the store"
    );
    // A run stored now, through a storage that offers its events, as the server's ingest stores one.
    writing
        .write_manifest("run-c", &serde_json::json!({"run_id": "run-c", "project": "p"}))
        .await
        .unwrap();
    writing
        .write_status(
            "run-c",
            &serde_json::json!({"run_id": "run-c", "written_at_ms": 3000, "summary": "active", "ranks": []}),
        )
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, page) = get(indexed, "/v1/runs").await;
        let ids: Vec<Value> = page["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["run_id"].clone())
            .collect();
        if ids.first() == Some(&json!("run-c")) {
            assert_eq!(ids, [json!("run-c"), json!("run-a"), json!("run-b")]);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "run-c never came into the catalog's listing: {ids:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(counts.puts.load(Ordering::SeqCst), 0, "a read put an object");
    catalog.stop().await;
}

/// `--catalog PATH` naming a folder, or a file that is not one of TensorQuill's catalogs, stops the server
/// with a line that names it, and the folder or file is left as it was (a `.lock` beside it is made and
/// left: see the comment below).
#[test]
fn a_catalog_flag_naming_a_folder_or_a_foreign_file_stops_the_server_and_leaves_it() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("a-folder");
    std::fs::create_dir_all(folder.join("inside")).unwrap();
    std::fs::write(folder.join("inside/kept.txt"), b"kept").unwrap();
    let foreign = dir.path().join("notes.txt");
    std::fs::write(&foreign, b"another program's file\n").unwrap();
    for named in [&folder, &foreign] {
        let before_entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(["--listen", "127.0.0.1:0", "--store"])
            .arg(dir.path().join("store"))
            .arg("--catalog")
            .arg(named)
            .args(["--watchdog-seconds", "0"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(&*named.to_string_lossy()), "{stderr}");
        assert!(
            !String::from_utf8_lossy(&output.stdout).contains("listening on"),
            "the server started"
        );
        let mut after_entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        // Catalog::start makes `<PATH>.lock` beside the path before it reads the path, and leaves it on
        // this refusal (reported to the catalog's owner; catalog.rs is not this lane's file): it is not
        // counted here. The folder or file named is.
        after_entries.retain(|name| name != "store" && !name.to_string_lossy().ends_with(".lock"));
        let mut before_entries = before_entries;
        before_entries.retain(|name| name != "store" && !name.to_string_lossy().ends_with(".lock"));
        before_entries.sort();
        after_entries.sort();
        assert_eq!(
            before_entries,
            after_entries,
            "a file was made beside {}",
            named.display()
        );
    }
    assert_eq!(std::fs::read(&foreign).unwrap(), b"another program's file\n");
    assert_eq!(std::fs::read(folder.join("inside/kept.txt")).unwrap(), b"kept");
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
}

/// A store whose reads wait for a gate to open: a catalog built over it stays `building` until then.
#[derive(Debug)]
struct Gated {
    inner: Arc<dyn ObjectStore>,
    open: tokio::sync::watch::Receiver<bool>,
}

impl fmt::Display for Gated {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Gated({})", self.inner)
    }
}

impl ObjectStore for Gated {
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
        let mut open = self.open.clone();
        Box::pin(async move {
            let _ = open.wait_for(|open| *open).await;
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

/// While the catalog builds (its reads of the store held at a gate), the read API with the catalog answers
/// from the store, with the bodies the store path gives, and says `building`; once the gate opens and the
/// catalog is level, the catalog answers, with the same bodies.
#[tokio::test(flavor = "multi_thread")]
async fn while_the_catalog_builds_the_store_answers_with_the_same_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    two_runs(&store_dir, &Storage::new(local.clone(), "".into())).await;
    let (gate, open) = tokio::sync::watch::channel(false);
    let gated: Arc<dyn ObjectStore> = Arc::new(Gated {
        inner: local.clone(),
        open,
    });
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(
        &settings,
        inbox,
        Storage::new(gated, "".into()),
        "0123abcd",
        Some(&store_dir),
    )
    .await
    .unwrap() else {
        panic!("the catalog is off")
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while catalog.status().state != CatalogState::Building {
        assert!(
            Instant::now() < deadline,
            "the catalog never said building: {:?}",
            catalog.status()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    assert_eq!(get(indexed, "/v1/status").await.1["catalog"]["state"], "building");
    for path in PATHS {
        let (building, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(building.0, 200, "{path}: {}", building.1);
        assert_eq!(building, from_store, "{path}, while the catalog builds");
    }
    assert_eq!(
        catalog.status().state,
        CatalogState::Building,
        "the gate held the build"
    );
    gate.send(true).unwrap();
    level(&catalog).await;
    for path in PATHS {
        assert_eq!(
            get(indexed, path).await,
            get(plain, path).await,
            "{path}, the catalog level"
        );
    }
    catalog.stop().await;
}
