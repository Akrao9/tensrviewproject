//! Lane AN-2 round two, the seam with the catalog (lane AN-1): the read API answered by the catalog once
//! it is level, and from the store while it is off, with the same bodies; a run stored while the server
//! runs comes into the listing; a first page of runs from a level catalog makes no store request;
//! `--catalog PATH` naming a folder or another program's file stops the server and leaves it as it was.

use std::fmt;
use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::support::{Counting, Counts};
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
/// with a line that names it; the folder or file is left as it was, nothing new is made beside it (no
/// `.lock`), and the store is not written, not even its folder made (round 3, items 2 and 4).
#[test]
fn a_catalog_flag_naming_a_folder_or_a_foreign_file_stops_the_server_and_leaves_it() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("a-folder");
    std::fs::create_dir_all(folder.join("inside")).unwrap();
    std::fs::write(folder.join("inside/kept.txt"), b"kept").unwrap();
    let foreign = dir.path().join("notes.txt");
    std::fs::write(&foreign, b"another program's file\n").unwrap();
    let entries = || {
        let mut names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let before = entries();
    for named in [&folder, &foreign] {
        let state_home = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state_home.path())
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
        assert_eq!(entries(), before, "something was made beside {}", named.display());
        assert!(
            !dir.path().join("store").exists(),
            "the store was written before the refusal"
        );
        assert!(
            !stderr.contains("store ID"),
            "the store was read before the refusal: {stderr}"
        );
    }
    assert_eq!(std::fs::read(&foreign).unwrap(), b"another program's file\n");
    assert_eq!(std::fs::read(folder.join("inside/kept.txt")).unwrap(), b"kept");
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
}

/// Round 3, item 3: the catalog keeps each document's text in its own order, so the bodies it gives are
/// the bytes the store path gives, keys in their stored order, not sorted. The documents here are written
/// as text with their keys out of alphabetical order.
#[tokio::test(flavor = "multi_thread")]
async fn the_catalog_gives_the_store_paths_bytes_with_the_documents_keys_in_their_stored_order() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let write = |relative: &str, text: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "runs/r/run.json",
        r#"{"run_id": "r", "zeta": 1, "project": "p", "alpha": {"z": 1, "a": 2}}"#,
    );
    write(
        "runs/r/watchdog.json",
        r#"{"written_at_ms": 5, "summary": "active", "run_id": "r", "ranks": [{"state": "active", "rank": 0, "last_step": 3}]}"#,
    );
    write(
        "runs/r/rank=0/incidents.json",
        r#"{"zeta": true, "attempt": 1, "last_step": 3, "incidents": [{"step": 2, "kind": "non_finite", "class": "invariant"}], "kind_checks": {"z": {"value": "checked"}, "a": {"value": "unavailable"}}}"#,
    );
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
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
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for path in [
        "/v1/runs/r/ranks/0/report",
        "/v1/runs/r/status",
        "/v1/runs/r",
        "/v1/runs/r/incidents",
        "/v1/runs",
    ] {
        let (from_catalog, from_store) = (text_of(indexed, path).await, text_of(plain, path).await);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let report = text_of(indexed, "/v1/runs/r/ranks/0/report").await;
    assert!(report.starts_with(r#"{"zeta":true,"attempt":1"#), "{report}");
    assert!(
        report.contains(r#"{"step":2,"kind":"non_finite","class":"invariant"}"#),
        "{report}"
    );
    let status = text_of(indexed, "/v1/runs/r/status").await;
    assert!(
        status.starts_with(r#"{"written_at_ms":5,"summary":"active""#),
        "{status}"
    );
    let run = text_of(indexed, "/v1/runs/r").await;
    assert!(
        run.contains(r#""manifest":{"run_id":"r","zeta":1,"project":"p","alpha":{"z":1,"a":2}}"#),
        "{run}"
    );
    catalog.stop().await;
}

/// A body as text.
async fn text_of(address: SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let answer = String::from_utf8(answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{path}: {head}\n{body}");
    body.to_string()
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

/// A JSON parser that refuses an object naming a key twice.
struct Strict;

impl<'de> serde::Deserialize<'de> for Strict {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visit;
        impl<'de> serde::de::Visitor<'de> for Visit {
            type Value = Strict;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON")
            }
            fn visit_bool<E>(self, _: bool) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_str<E>(self, _: &str) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_unit<E>(self) -> Result<Strict, E> {
                Ok(Strict)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Strict, A::Error> {
                while seq.next_element::<Strict>()?.is_some() {}
                Ok(Strict)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Strict, A::Error> {
                let mut seen = std::collections::HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!("the key {key:?} is written twice")));
                    }
                    map.next_value::<Strict>()?;
                }
                Ok(Strict)
            }
        }
        deserializer.deserialize_any(Visit)
    }
}

/// Item 5: no body of any route names a key twice, from the catalog or from the store.
#[tokio::test(flavor = "multi_thread")]
async fn no_body_of_any_route_names_a_key_twice() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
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
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let routes = [
        "/v1/status",
        "/v1/runs",
        "/v1/runs?limit=1",
        "/v1/runs/run-a",
        "/v1/runs/run-a/ranks",
        "/v1/runs/run-a/ranks?limit=1",
        "/v1/runs/run-a/status",
        "/v1/runs/run-a/incidents",
        "/v1/runs/run-a/ranks/0/report",
        "/v1/runs/run-a/ranks/0/series?kind=grad_norm",
        "/v1/runs/run-a/ranks/0/rows?page_size=3",
        "/v1/runs/nope",
        "/v1/nothing",
        "/v1/runs?limit=0",
    ];
    for address in [indexed, plain] {
        for route in routes {
            let body = raw_body(address, route).await;
            if let Err(error) = serde_json::from_str::<Strict>(&body) {
                panic!("{route}: {error}: {body}");
            }
        }
    }
    catalog.stop().await;
}

/// A body as text, whatever its status.
async fn raw_body(address: SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    String::from_utf8(answer)
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap()
        .1
        .to_string()
}

/// Item 6: a run holding only a rank's `incidents.json` is listed the same by both paths, and a rank whose
/// folder holds only `attempts.json` is counted the same (not a rank of the run, by the catalog's tables).
#[tokio::test(flavor = "multi_thread")]
async fn a_run_of_one_report_and_a_rank_of_only_attempts_read_the_same_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    put(
        &store_dir,
        "runs/only-report/rank=0/incidents.json",
        &json!({"attempt": 1, "last_step": 3, "incidents": []}),
    );
    put(
        &store_dir,
        "runs/only-report/rank=1/attempts.json",
        &json!({"schema_version": 1, "run_id": "only-report", "rank": 1, "attempts": [{"attempt": 1, "by": "claim", "first_seen_ms": 0}]}),
    );
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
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
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for path in ["/v1/runs", "/v1/runs/only-report", "/v1/runs/only-report/ranks"] {
        let (from_catalog, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(from_catalog.0, 200, "{path}: {}", from_catalog.1);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, page) = get(indexed, "/v1/runs").await;
    assert_eq!(page["runs"][0]["run_id"], "only-report");
    assert_eq!(page["runs"][0]["ranks"], 1, "{page}");
    catalog.stop().await;
}

/// Round five, item 3: on an odd store the catalog and the store path still give the same bytes: a run
/// folder whose name ingest refuses is not a run; a document naming a key twice is read with the last one
/// standing (as Python's `json` reads it); a file directly under `runs/` is not a run (404, not 503).
#[tokio::test(flavor = "multi_thread")]
async fn odd_stores_give_the_same_bytes_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let write = |relative: &str, text: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write(
        "runs/has space/watchdog.json",
        r#"{"written_at_ms": 9000, "summary": "active", "ranks": []}"#,
    );
    write(
        "runs/twice/watchdog.json",
        r#"{"written_at_ms": 8000, "summary": "active", "summary": "finished", "ranks": []}"#,
    );
    write("runs/stray", "a file, not a run");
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
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    for path in [
        "/v1/runs",
        "/v1/runs?state=finished",
        "/v1/runs?state=active",
        "/v1/runs/twice",
        "/v1/runs/has%20space",
        "/v1/runs/stray",
        "/v1/runs/stray/ranks",
        "/v1/runs/stray/incidents",
        "/v1/runs/stray/status",
    ] {
        let (from_catalog, from_store) = (raw_status_body(indexed, path).await, raw_status_body(plain, path).await);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, page) = get(plain, "/v1/runs").await;
    let ids: Vec<Value> = page["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|run| run["run_id"].clone())
        .collect();
    assert_eq!(ids, [json!("twice"), json!("run-a"), json!("run-b")], "{page}");
    assert_eq!(
        page["runs"][0]["state"], "finished",
        "the last of a key named twice stands"
    );
    for path in [
        "/v1/runs/stray",
        "/v1/runs/stray/ranks",
        "/v1/runs/stray/incidents",
        "/v1/runs/has%20space",
    ] {
        let (status, body) = get(plain, path).await;
        assert_eq!(
            (status, body["error"]["code"].clone()),
            (404, json!("run_not_found")),
            "{path}: {body}"
        );
    }
    catalog.stop().await;
}

/// Round six, item 10: what a store holds that cannot be read as what a route needs gives the same bytes
/// on both paths, and never a 500: a truncated watchdog.json, a broken incidents.json, a part that is not
/// Parquet, a part and a run folder that are symbolic links.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn unreadable_store_content_gives_the_same_bytes_on_both_paths_and_no_500() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let write = |relative: &str, text: &str| {
        let path = store_dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("runs/broken/watchdog.json", r#"{"written_at_ms": 5, "summary": "act"#);
    write(
        "runs/broken/rank=0/incidents.json",
        r#"{"attempt": 1, "last_step": 9, "incidents": ["#,
    );
    write(
        "runs/broken/rank=0/attempt=1/part-00000000-00000001.parquet",
        "not parquet",
    );
    // Bad only under a key a summary passes over, and a report of the wrong shape.
    std::fs::create_dir_all(store_dir.join("runs/skipped/rank=0")).unwrap();
    std::fs::write(
        store_dir.join("runs/skipped/watchdog.json"),
        b"{\"written_at_ms\": 7, \"summary\": \"active\", \"other\": \"\xff\", \"ranks\": []}".as_slice(),
    )
    .unwrap();
    write(
        "runs/skipped/rank=0/incidents.json",
        r#"{"attempt": 1, "last_step": 1, "far": 1e999, "incidents": []}"#,
    );
    write(
        "runs/shape/watchdog.json",
        r#"{"written_at_ms": 8, "summary": "active", "ranks": [{"rank": 0}]}"#,
    );
    // Round seven, finding 8: integers written as floats read as none on both paths, and a run whose status the
    // store refuses is left out of the listing on both.
    write(
        "runs/floaty/watchdog.json",
        r#"{"written_at_ms": 1E5, "summary": "active", "ranks": [{"rank": 0, "last_step": 9.0}]}"#,
    );
    write(
        "runs/denied/watchdog.json",
        r#"{"written_at_ms": 9, "summary": "active", "ranks": []}"#,
    );
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            store_dir.join("runs/denied/watchdog.json"),
            std::fs::Permissions::from_mode(0o000),
        )
        .unwrap();
    }
    write("runs/shape/rank=0/incidents.json", "[]");
    // A part and a run folder that are links to run-a's.
    let source = std::fs::read_dir(store_dir.join("runs/run-a/rank=0/attempt=1"))
        .unwrap()
        .flatten()
        .find(|entry| entry.file_name().to_string_lossy().starts_with("part-"))
        .unwrap()
        .path();
    let linked_part = store_dir.join("runs/linkpart/rank=0/attempt=1");
    std::fs::create_dir_all(&linked_part).unwrap();
    std::os::unix::fs::symlink(&source, linked_part.join(source.file_name().unwrap())).unwrap();
    write(
        "runs/linkpart/watchdog.json",
        r#"{"written_at_ms": 6, "summary": "active", "ranks": [{"rank": 0}]}"#,
    );
    std::os::unix::fs::symlink(store_dir.join("runs/run-a"), store_dir.join("runs/linked")).unwrap();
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
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let mut paths = vec!["/v1/runs".to_string()];
    for run in ["broken", "linkpart", "linked", "skipped", "shape", "floaty"] {
        for rest in [
            "",
            "/status",
            "/ranks",
            "/incidents",
            "/ranks/0/report",
            "/ranks/0/series?kind=grad_norm",
            "/ranks/0/rows?columns=grad_norm",
        ] {
            paths.push(format!("/v1/runs/{run}{rest}"));
        }
    }
    for path in &paths {
        let (from_catalog, from_store) = (raw_status_body(indexed, path).await, raw_status_body(plain, path).await);
        assert_eq!(from_catalog, from_store, "{path}");
        assert!(from_store.0 < 500 || from_store.0 == 503, "{path}: {from_store:?}");
        if from_store.0 == 503 {
            assert!(from_store.1.contains("store_unavailable"), "{path}: {from_store:?}");
        }
    }
    for path in [
        "/v1/runs/broken/status",
        "/v1/runs/broken/ranks/0/report",
        "/v1/runs/broken/ranks/0/series?kind=grad_norm",
    ] {
        assert_eq!(raw_status_body(plain, path).await.0, 503, "{path}");
    }
    catalog.stop().await;
}

/// Round eight, finding 6 (round seven's finding 8 undone for this one case): a store that holds runs and
/// refuses every one's status answers the listing `503 store_unavailable` from the store, which cannot
/// be told from a store with none otherwise. The catalog lists what it indexed: the runs it read before
/// they were refused (their own routes then refused), none when it was built after.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_store_that_refuses_every_runs_status_is_unavailable_from_the_store() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    two_runs(&store_dir, &storage).await;
    let start = |name: &'static str| {
        let settings = CatalogConfig {
            setting: CatalogSetting::Path(dir.path().join(name)),
            ..CatalogConfig::default()
        };
        let (storage, store_dir) = (storage.clone(), store_dir.clone());
        async move {
            let (events, inbox) = catalog::channel(settings.queue);
            let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage, "0123abcd", Some(&store_dir))
                .await
                .unwrap()
            else {
                panic!("the catalog is off")
            };
            level(&catalog).await;
            (catalog, events)
        }
    };
    let (before, _before_events) = start("before.sqlite3").await;
    for run in ["run-a", "run-b"] {
        std::fs::set_permissions(
            store_dir.join(format!("runs/{run}/watchdog.json")),
            std::fs::Permissions::from_mode(0o000),
        )
        .unwrap();
    }
    let (after, _after_events) = start("after.sqlite3").await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let (status, body) = raw_status_body(plain, "/v1/runs").await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("store_unavailable"), "{body}");
    let indexed_before =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(before.reader()))))
            .await;
    let (status, body) = raw_status_body(indexed_before, "/v1/runs").await;
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("run-a") && body.contains("run-b"), "{body}");
    assert_eq!(raw_status_body(indexed_before, "/v1/runs/run-a/status").await.0, 503);
    let indexed_after =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(after.reader()))))
            .await;
    assert_eq!(
        raw_status_body(indexed_after, "/v1/runs").await,
        (200, r#"{"runs":[]}"#.to_string())
    );
    before.stop().await;
    after.stop().await;
}

/// The catalog counts what the store counts: an incident with no class and one whose class is the empty string are
/// both `unknown`, and so are kind checks with no value and an empty one (until Dec 3, 2026 the catalog kept one of
/// the two counts and dropped the other); and a rank a later status no longer lists is gone from the catalog as from
/// the store (it was kept from the earlier status).
#[tokio::test(flavor = "multi_thread")]
async fn missing_and_empty_classes_count_together_and_a_rank_a_later_status_drops_is_gone_on_both_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(store_dir.join("store.json"), br#"{"store_id": "0123abcd"}"#).unwrap();
    let status = |written: i64, ranks: &[i64]| {
        json!({
            "schema_version": 1, "run_id": "mixed", "written_at_ms": written, "summary": "active", "world_size": ranks.len(),
            "ranks": ranks.iter().map(|rank| json!({"rank": rank, "state": "active", "severity": null, "attempt": 1, "last_step": 2}))
                .collect::<Vec<_>>()})
    };
    put(&store_dir, "runs/mixed/watchdog.json", &status(2000, &[0, 1]));
    put(
        &store_dir,
        "runs/mixed/rank=0/incidents.json",
        &json!({
        "schema_version": 1, "run_id": "mixed", "rank": 0, "attempt": 1, "last_step": 2, "steps": 3, "rebuilds": 0,
        "incidents": [{"kind": "k1", "class": null, "step": 1}, {"kind": "k2", "class": "", "step": 2},
                      {"kind": "k3", "class": "invariant", "step": 2}],
        "kind_checks": {"c1": {"value": null}, "c2": {"value": ""}, "c3": {"value": "checked"}}}),
    );
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(local.clone(), "".into());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (events, inbox) = catalog::channel(settings.queue);
    let fed = storage.clone().with_events(events);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), local.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    let plain = listen(Api::new(config(), local.clone(), "".into())).await;
    let paths = ["/v1/runs", "/v1/runs/mixed", "/v1/runs/mixed/ranks"];
    for path in paths {
        let (from_catalog, from_store) = (get(indexed, path).await, get(plain, path).await);
        assert_eq!(from_catalog.0, 200, "{path}: {}", from_catalog.1);
        assert_eq!(from_catalog, from_store, "{path}");
    }
    let (_, page) = get(plain, "/v1/runs").await;
    assert_eq!(
        page["runs"][0]["incidents"],
        json!({"invariant": 1, "unknown": 2}),
        "{page}"
    );
    assert_eq!(
        page["runs"][0]["kind_checks"],
        json!({"checked": 1, "unknown": 2}),
        "{page}"
    );
    // A later status lists rank 0 only, written through the server's storage so the catalog takes its event.
    fed.write_status("mixed", &status(3000, &[0])).await.unwrap();
    let (_, from_store) = get(plain, "/v1/runs/mixed/ranks").await;
    assert_eq!(from_store["ranks"].as_array().map(Vec::len), Some(1), "{from_store}");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (_, run) = get(indexed, "/v1/runs/mixed").await;
        if run.to_string().contains("3000") || Instant::now() > deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    for path in paths {
        assert_eq!(
            get(indexed, path).await,
            get(plain, path).await,
            "{path}, after the later status"
        );
    }
    catalog.stop().await;
}

/// A status and a body as text, whatever the status.
async fn raw_status_body(address: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let text = String::from_utf8(answer).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_string())
}
