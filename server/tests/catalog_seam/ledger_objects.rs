//! A ledger entry beside a rank's parts (wave 1's contract, item 5: `runs/<run>/rank=<r>/attempt=<a>/ledger/<n:020>.json`,
//! which the store lane adds) is not a part, a scalars object, a report or a rank: the catalog's build, its resync
//! after a crash, its events and the read API's listings of a rank's objects pass over it, with no error, no row for
//! it and no part count changed. Written on Dec 4, 2026 as lane C's first check, before any ledger object is written
//! by the server.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use serde_json::{json, Value};
use tensorquill_server::catalog::{channel, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::read::{CatalogIndex, NoIndex};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const ATTEMPT: i64 = 1;

fn steps(range: std::ops::Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("step", DataType::Int64, false),
        Field::new("record_version", DataType::Int32, true),
    ]));
    let count = range.end - range.start;
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(range)),
            Arc::new(Int32Array::from_iter_values((0..count).map(|_| 2))),
        ],
    )
    .unwrap()
}

/// A ledger entry as the contract names it, with a small JSON body.
fn put_ledger(root: &Path, rank: i32, number: u64) -> PathBuf {
    let path = root
        .join("runs/r")
        .join(format!("rank={rank}"))
        .join(format!("attempt={ATTEMPT}"))
        .join("ledger")
        .join(format!("{number:020}.json"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, br#"{"entry": 1, "kind": "checkpoint", "files": []}"#).unwrap();
    path
}

async fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ready() {
        assert!(Instant::now() < deadline, "not within 20 s: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn config(file: &Path) -> CatalogConfig {
    CatalogConfig {
        setting: CatalogSetting::Path(file.to_path_buf()),
        tick: Duration::from_millis(100),
        ..CatalogConfig::default()
    }
}

async fn start(file: &Path, storage: &Storage, store_id: &str, root: &Path) -> (Catalog, Storage) {
    let config = config(file);
    let (events, inbox) = channel(config.queue);
    let fed = storage.clone().with_events(events);
    match Catalog::start(&config, inbox, storage.clone(), store_id, Some(root))
        .await
        .unwrap()
    {
        CatalogStart::On(catalog) => {
            until("the catalog is ready", || {
                let status = catalog.status();
                status.state == CatalogState::Ready && status.stale == 0
            })
            .await;
            (catalog, fed)
        }
        CatalogStart::Off { line, .. } => panic!("{line}"),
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

fn http_config() -> HttpConfig {
    HttpConfig {
        store_id: Some("0123abcd".into()),
        protocol: 5,
        ..HttpConfig::default()
    }
}

/// The rows a page of `/rows` gives, by their steps.
fn row_steps(body: &Value) -> Vec<i64> {
    body["rows"]
        .as_array()
        .unwrap_or_else(|| panic!("no rows in {body}"))
        .iter()
        .map(|row| row["step"].as_i64().unwrap_or_else(|| panic!("no step in {row}")))
        .collect()
}

/// A store with two parts of rank 0, a status and a report, then a ledger entry beside rank 0's parts and one in a
/// folder of rank 1 that holds nothing else: the build, a part stored through the events after it, a resync after a
/// crash, and the read API from the catalog and from the store, each as if the ledger were not there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_ledger_entry_beside_the_parts_is_passed_over_by_the_catalog_and_the_read_api() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    std::fs::create_dir_all(&root).unwrap();
    let storage = Storage::from_url(root.to_str().unwrap()).unwrap();
    let store_id = storage.store_id().await.unwrap();
    storage
        .write_status(
            "r",
            &json!({"schema_version": 1, "run_id": "r", "written_at_ms": 5, "summary": "active", "world_size": 1,
                    "ranks": [{"rank": 0, "state": "active", "severity": null, "attempt": ATTEMPT, "last_step": 7}]}),
        )
        .await
        .unwrap();
    storage
        .write_manifest("r", &json!({"run_id": "r", "project": "p", "name": "n"}))
        .await
        .unwrap();
    storage
        .write_incidents(
            "r",
            0,
            &json!({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": ATTEMPT, "last_step": 7, "steps": 8,
                    "rebuilds": 0, "incidents": [{"kind": "loss_spike", "class": "incident", "step": 2}],
                    "kind_checks": {"loss_spike": {"value": "checked", "records": 8, "records_needed": 2}}}),
        )
        .await
        .unwrap();
    let first = storage.write_part("r", 0, ATTEMPT, &[steps(0..4)], 0, 3).await.unwrap();
    let second = storage.write_part("r", 0, ATTEMPT, &[steps(4..8)], 4, 7).await.unwrap();
    put_ledger(&root, 0, 1);
    put_ledger(&root, 1, 1);
    let parts = vec![first.to_string(), second.to_string()];

    // The build.
    let file = dir.path().join("catalog").join("c.sqlite3");
    let (catalog, fed) = start(&file, &storage, &store_id, &root).await;
    let reader = catalog.reader();
    assert_eq!(
        reader.file_keys("r", 0).unwrap(),
        parts,
        "the build keeps the parts and no ledger entry"
    );
    assert_eq!(
        reader.file_keys("r", 1).unwrap(),
        Vec::<String>::new(),
        "a folder of only a ledger has no file"
    );
    let detail = reader.run("r").unwrap().unwrap();
    assert_eq!(
        detail.summary.ranks, 1,
        "a folder of only a ledger is no rank of the run"
    );
    assert_eq!(detail.ranks.iter().map(|rank| rank.rank).collect::<Vec<_>>(), [0]);
    let report = reader.report("r", 0).unwrap().unwrap();
    assert_eq!(report.stored_last_step, Some(7));

    // An event after the ledger: a third part, stored through the storage that offers events, and a second entry.
    let third = fed.write_part("r", 0, ATTEMPT, &[steps(8..12)], 8, 11).await.unwrap();
    put_ledger(&root, 0, 2);
    let mut with_third = parts.clone();
    with_third.push(third.to_string());
    until("the third part is applied", || {
        reader.file_keys("r", 0).unwrap() == with_third
    })
    .await;
    assert_eq!(catalog.status().stale, 0);

    // A crash, and the resync at the next start reads the rank folders again, ledger and all.
    catalog.halt().await;
    let (catalog, _fed) = start(&file, &storage, &store_id, &root).await;
    let reader = catalog.reader();
    assert_eq!(
        reader.file_keys("r", 0).unwrap(),
        with_third,
        "the resync keeps the parts and no ledger entry"
    );
    assert_eq!(reader.file_keys("r", 1).unwrap(), Vec::<String>::new());
    assert_eq!(reader.run("r").unwrap().unwrap().summary.ranks, 1);
    assert_eq!(reader.report("r", 0).unwrap().unwrap().stored_last_step, Some(11));

    // The read API, from the catalog and from the store alone: the same bodies, and every row of the three parts.
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&root).unwrap());
    let with_catalog = listen(
        Api::new(http_config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))),
    )
    .await;
    let store_only = listen(Api::new(http_config(), store.clone(), "".into()).with_index(Arc::new(NoIndex))).await;
    for path in [
        "/v1/runs",
        "/v1/runs/r",
        "/v1/runs/r/ranks",
        "/v1/runs/r/incidents",
        "/v1/runs/r/ranks/0/report",
    ] {
        let (catalog_status, catalog_body) = get(with_catalog, path).await;
        let (store_status, store_body) = get(store_only, path).await;
        assert_eq!(catalog_status, 200, "{path}: {catalog_body}");
        assert_eq!((catalog_status, &catalog_body), (store_status, &store_body), "{path}");
    }
    let (_, ranks) = get(store_only, "/v1/runs/r/ranks").await;
    let listed: Vec<i64> = ranks["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|rank| rank["rank"].as_i64().unwrap())
        .collect();
    assert_eq!(listed, [0], "{ranks}");
    for address in [with_catalog, store_only] {
        let (status, body) = get(address, "/v1/runs/r/ranks/0/rows?page_size=1000").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(row_steps(&body), (0..12).collect::<Vec<i64>>(), "{body}");
    }
    catalog.stop().await;
}
