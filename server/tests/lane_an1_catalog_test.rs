//! Lane AN-1, the catalog (`WAVE_AN_CONTRACT.md` section 1), at the library level: a `Storage` over a
//! folder offering its events to a catalog, the catalog fed, read, stopped, opened again, rebuilt, and
//! resynced after a crash; the lock beside the file; a damaged file; the runs pages. The shared cases
//! `catalog_never_ahead_of_store` and `api_runs_page` are read from `sdk/tests/fixtures/wave_an`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use serde_json::{json, Value};
use tensorquill_server::catalog::read::{RunsCursor, RunsQuery};
use tensorquill_server::catalog::schema::BuildWhy;
use tensorquill_server::catalog::{
    channel, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState, OffReason, Place, PlaceFrom,
    StartAction,
};
use tensorquill_server::storage::{AttemptOrder, Storage};

const ATTEMPT: i64 = 1_732_400_000_000;

fn case(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_an/cases.json");
    let document: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap()
        .clone()
}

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

/// A store in `dir/store` and a catalog file in `dir/catalog`, named by `--catalog`.
struct Setup {
    _dir: tempfile::TempDir,
    root: PathBuf,
    file: PathBuf,
    storage: Storage,
    store_id: String,
}

async fn setup() -> Setup {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    let storage = Storage::from_url(root.to_str().unwrap()).unwrap();
    let store_id = storage.store_id().await.unwrap();
    let file = dir.path().join("catalog").join("c.sqlite3");
    Setup {
        _dir: dir,
        root,
        file,
        storage,
        store_id,
    }
}

fn config(file: &Path) -> CatalogConfig {
    CatalogConfig {
        setting: CatalogSetting::Path(file.to_path_buf()),
        tick: Duration::from_millis(100),
        ..CatalogConfig::default()
    }
}

impl Setup {
    /// The catalog on, and a storage that offers it events.
    async fn start(&self) -> (Catalog, Storage) {
        self.start_as(&self.store_id).await
    }

    async fn start_as(&self, store_id: &str) -> (Catalog, Storage) {
        match self.try_start(store_id).await {
            (CatalogStart::On(catalog), fed) => (catalog, fed),
            (CatalogStart::Off { line, .. }, _) => panic!("{line}"),
        }
    }

    async fn try_start(&self, store_id: &str) -> (CatalogStart, Storage) {
        let config = config(&self.file);
        let (events, inbox) = channel(config.queue);
        let fed = self.storage.clone().with_events(events);
        let start = Catalog::start(&config, inbox, self.storage.clone(), store_id, Some(&self.root))
            .await
            .unwrap();
        (start, fed)
    }
}

/// Waits up to 20 s for `ready`.
async fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ready() {
        assert!(Instant::now() < deadline, "not within 20 s: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn built(catalog: &Catalog) {
    until("the catalog is ready", || catalog.status().state == CatalogState::Ready).await;
}

fn status(run: &str, written_at_ms: i64, summary: &str) -> Value {
    json!({
        "schema_version": 1, "run_id": run, "written_at_ms": written_at_ms, "summary": summary,
        "world_size": 2, "missing_ranks": [],
        "ranks": [
            {"rank": 0, "state": "active", "severity": null, "attempt": ATTEMPT, "last_step": 3},
            {"rank": 1, "state": "silent", "severity": "warning", "attempt": ATTEMPT, "last_step": 2},
        ],
    })
}

fn report() -> Value {
    json!({
        "schema_version": 1, "run_id": "r-1", "rank": 0, "attempt": ATTEMPT, "last_step": 3, "steps": 4,
        "rebuilds": 0,
        "incidents": [{"kind": "loss_spike", "class": "incident", "step": 2}],
        "kind_checks": {
            "loss_spike": {"value": "checked", "records": 4, "records_needed": 2, "enough_history": true},
            "moe_imbalance": {"value": "not_configured", "records": 0, "records_needed": 50, "enough_history": false},
        },
    })
}

async fn fill(fed: &Storage) {
    fed.write_manifest(
        "r-1",
        &json!({"project": "p", "name": "n", "run_id": "r-1", "run_id_source": "explicit", "world_size": 2}),
    )
    .await
    .unwrap();
    fed.write_status("r-1", &status("r-1", 2_000, "active")).await.unwrap();
    fed.write_attempts("r-1", 0, &AttemptOrder::legacy(&[ATTEMPT], None))
        .await
        .unwrap();
    fed.write_part("r-1", 0, ATTEMPT, &[steps(0..4)], 0, 3).await.unwrap();
    fed.write_incidents("r-1", 0, &report()).await.unwrap();
}

/// What a reader says of run `r-1`, as one value.
fn answers(catalog: &Catalog) -> Value {
    let reader = catalog.reader();
    let page = reader.runs_page(&RunsQuery::default()).unwrap();
    let run = reader.run("r-1").unwrap().unwrap();
    let report = reader.report("r-1", 0).unwrap().unwrap();
    json!({
        "page": page.runs.iter().map(|run| format!("{run:?}")).collect::<Vec<_>>(),
        // A report's `written_ms` is when its event was offered, or when a build read it: not compared.
        "ranks": run.ranks.iter().map(|rank| json!([
            rank.rank, rank.state, rank.severity, rank.owner_attempt, rank.last_step, rank.end_state, rank.host,
            rank.report.as_ref().map(|report| json!([report.attempt, report.last_step, report.steps, report.rebuilds, report.incidents])),
        ])).collect::<Vec<_>>(),
        "omitted": run.ranks_omitted,
        "manifest": run.manifest_json,
        "report": [report.attempt, report.last_step, report.stored_last_step],
        "document": serde_json::from_str::<Value>(&report.document_json).unwrap(),
        "incidents": reader.incidents("r-1").unwrap().unwrap().len(),
        "files": reader.file_keys("r-1", 0).unwrap(),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_catalog_fed_by_events_answers_and_reopens_rebuilds_and_meets_a_new_store() {
    let setup = setup().await;
    let (catalog, fed) = setup.start().await;
    assert_eq!(catalog.action(), StartAction::Build(BuildWhy::Missing));
    built(&catalog).await;
    fill(&fed).await;
    let reader = catalog.reader();
    until("the report reaches the catalog", || {
        reader.report("r-1", 0).unwrap().is_some()
            && reader
                .run("r-1")
                .unwrap()
                .is_some_and(|run| run.summary.state.is_some())
    })
    .await;
    let summary = reader.run("r-1").unwrap().unwrap().summary;
    assert_eq!(summary.project.as_deref(), Some("p"));
    assert_eq!(summary.name.as_deref(), Some("n"));
    assert_eq!(summary.state.as_deref(), Some("active"));
    assert_eq!(summary.last_step, Some(3));
    assert_eq!(summary.ranks, 2);
    assert_eq!(summary.status_written_ms, Some(2_000));
    assert_eq!(summary.incidents_by_class.get("incident"), Some(&1));
    assert_eq!(summary.kind_checks.get("checked"), Some(&1));
    assert_eq!(summary.kind_checks.get("not_configured"), Some(&1));
    assert_eq!(summary.first_incident.as_ref().map(|first| first.rank), Some(0));
    let run = reader.run("r-1").unwrap().unwrap();
    assert_eq!(run.ranks.len(), 2);
    assert_eq!(run.ranks[1].state.as_deref(), Some("silent"));
    assert_eq!(run.ranks[1].severity.as_deref(), Some("warning"));
    assert!(run.ranks[0].report.is_some() && run.ranks[1].report.is_none());
    assert_eq!(run.ranks_omitted, None);
    assert_eq!(run.world_size, Some(2));
    let report = reader.report("r-1", 0).unwrap().unwrap();
    assert_eq!((report.last_step, report.stored_last_step), (Some(3), Some(3)));
    assert!(reader.run("nope").unwrap().is_none());
    assert!(!reader.is_building("r-1").unwrap());
    let fed_answers = answers(&catalog);
    catalog.stop().await;

    // Stopped cleanly: the next server opens the file as it is.
    let (catalog, _fed) = setup.start().await;
    assert_eq!(catalog.action(), StartAction::Open);
    assert_eq!(catalog.status().state, CatalogState::Ready);
    assert_eq!(answers(&catalog), fed_answers);
    catalog.stop().await;

    // The file deleted: built again from the store, with the same answers.
    for suffix in ["", "-wal", "-shm"] {
        let mut path = setup.file.as_os_str().to_os_string();
        path.push(suffix);
        let _ = std::fs::remove_file(path);
    }
    let (catalog, _fed) = setup.start().await;
    assert_eq!(catalog.action(), StartAction::Build(BuildWhy::Missing));
    built(&catalog).await;
    assert_eq!(answers(&catalog), fed_answers);
    catalog.stop().await;

    // The same file met by another store's ID: built again.
    let (catalog, _fed) = setup.start_as("another-store").await;
    assert_eq!(catalog.action(), StartAction::Build(BuildWhy::StoreReplaced));
    built(&catalog).await;
    catalog.stop().await;
}

/// Events that found no room before the catalog started are counted and their runs listed; the build
/// that follows reads them from the store and the count goes back to 0.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn events_that_found_no_room_are_read_again_from_the_store() {
    let setup = setup().await;
    let config = CatalogConfig {
        queue: 1,
        ..config(&setup.file)
    };
    let (events, inbox) = channel(config.queue);
    let fed = setup.storage.clone().with_events(events.clone());
    for run in ["a", "b", "c"] {
        fed.write_status(run, &status(run, 1_000, "active")).await.unwrap();
    }
    assert_eq!(events.stale(), 2);
    let CatalogStart::On(catalog) = Catalog::start(
        &config,
        inbox,
        setup.storage.clone(),
        &setup.store_id,
        Some(&setup.root),
    )
    .await
    .unwrap() else {
        panic!("off")
    };
    built(&catalog).await;
    until("the stale count is 0", || catalog.status().stale == 0).await;
    let page = catalog.reader().runs_page(&RunsQuery::default()).unwrap();
    assert_eq!(
        page.runs.iter().map(|run| run.run_id.as_str()).collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
    catalog.stop().await;
}

/// Section 1.7 (Q29's answer): a second server on the same file runs with the catalog off and says
/// so; once the first stops, the file can be taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_server_on_the_same_file_runs_with_the_catalog_off() {
    let setup = setup().await;
    let (first, _fed) = setup.start().await;
    match setup.try_start(&setup.store_id).await.0 {
        CatalogStart::Off { reason, line } => {
            assert_eq!(reason, OffReason::Locked);
            assert!(line.contains("c.sqlite3.lock"), "{line}");
        }
        CatalogStart::On(_) => panic!("two catalogs on one file"),
    }
    // Built before it stops: a stop while a build reads writes no clean stop.
    built(&first).await;
    first.stop().await;
    let (second, _fed) = setup.start().await;
    assert_eq!(second.action(), StartAction::Open);
    second.stop().await;
}

/// A catalog of ours that SQLite finds corrupt is moved aside, with its journal, and built again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_damaged_catalog_of_ours_is_moved_aside_and_built_again() {
    let setup = setup().await;
    let (catalog, _fed) = setup.start().await;
    built(&catalog).await;
    catalog.stop().await;
    // The header kept (so the file is still ours), the rest of the first page overwritten.
    let mut bytes = std::fs::read(&setup.file).unwrap();
    for byte in &mut bytes[100..4096] {
        *byte = 0xFF;
    }
    std::fs::write(&setup.file, &bytes).unwrap();
    let (catalog, _fed) = setup.start().await;
    assert_eq!(catalog.action(), StartAction::Build(BuildWhy::Damaged));
    assert!(catalog.start_line().contains(".damaged-"), "{}", catalog.start_line());
    let aside: Vec<String> = std::fs::read_dir(setup.file.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.contains(".damaged-"))
        .collect();
    assert_eq!(aside.len(), 1, "{aside:?}");
    built(&catalog).await;
    catalog.stop().await;
}

/// What is not provably a catalog of ours is never moved aside or written: a folder, a file that is
/// not SQLite, another program's SQLite file. Named by `--catalog`, the server does not start; at a
/// default place, the catalog is off and said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_is_not_a_catalog_of_ours_is_left_as_it_is_and_refused() {
    let setup = setup().await;
    let parent = setup.file.parent().unwrap().to_path_buf();
    std::fs::create_dir_all(&parent).unwrap();
    let folder = parent.join("a-folder");
    std::fs::create_dir_all(folder.join("inside")).unwrap();
    let text = parent.join("notes.txt");
    std::fs::write(&text, vec![7u8; 8192]).unwrap();
    let other = parent.join("other.sqlite3");
    {
        let connection = rusqlite::Connection::open(&other).unwrap();
        connection
            .execute_batch("CREATE TABLE t (x); INSERT INTO t VALUES (1);")
            .unwrap();
    }
    let before = |path: &Path| -> Vec<u8> { std::fs::read(path).unwrap_or_default() };
    let (text_bytes, other_bytes) = (before(&text), before(&other));
    for path in [&folder, &text, &other] {
        let config = CatalogConfig {
            setting: CatalogSetting::Path(path.clone()),
            ..CatalogConfig::default()
        };
        let (_events, inbox) = channel(4);
        match Catalog::start(
            &config,
            inbox,
            setup.storage.clone(),
            &setup.store_id,
            Some(&setup.root),
        )
        .await
        {
            Err(line) => assert!(line.contains("not a TensorQuill catalog"), "{line}"),
            Ok(_) => panic!("{} was taken", path.display()),
        }
        // At a default place: off, and said.
        let (_events, inbox) = channel(4);
        let place = Place::File {
            path: path.clone(),
            from: PlaceFrom::State,
        };
        match Catalog::start_at(
            &CatalogConfig::default(),
            inbox,
            setup.storage.clone(),
            &setup.store_id,
            place,
        )
        .await
        .unwrap()
        {
            CatalogStart::Off { reason, .. } => assert_eq!(reason, OffReason::NotOurs),
            CatalogStart::On(_) => panic!("{} was taken", path.display()),
        }
    }
    assert!(folder.join("inside").is_dir());
    assert_eq!(before(&text), text_bytes);
    assert_eq!(before(&other), other_bytes);
    let aside = std::fs::read_dir(&parent)
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".damaged-")
        })
        .count();
    assert_eq!(aside, 0);
}

/// A catalog of ours that cannot be read this time is not moved aside: off for this start, and said;
/// readable again, it is opened as it was.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_catalog_that_cannot_be_read_this_time_is_left_as_it_is() {
    use std::os::unix::fs::PermissionsExt;
    let setup = setup().await;
    let (catalog, _fed) = setup.start().await;
    built(&catalog).await;
    catalog.stop().await;
    let bytes = std::fs::read(&setup.file).unwrap();
    std::fs::set_permissions(&setup.file, std::fs::Permissions::from_mode(0o000)).unwrap();
    let (start, _fed) = setup.try_start(&setup.store_id).await;
    std::fs::set_permissions(&setup.file, std::fs::Permissions::from_mode(0o600)).unwrap();
    match start {
        CatalogStart::Off { reason, line } => {
            assert_eq!(reason, OffReason::Unusable);
            assert!(line.contains("for this start"), "{line}");
        }
        CatalogStart::On(_) => panic!("opened"),
    }
    assert_eq!(std::fs::read(&setup.file).unwrap(), bytes);
    let (catalog, _fed) = setup.start().await;
    assert_eq!(catalog.action(), StartAction::Open);
    catalog.stop().await;
}

/// After a stop that was not clean, a finished run is read again too: a report written to the store
/// for it while its event was lost reaches the catalog.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_an_unclean_stop_a_finished_run_is_read_again() {
    let setup = setup().await;
    let (catalog, fed) = setup.start().await;
    built(&catalog).await;
    fed.write_status("f", &status("f", 5_000, "finished")).await.unwrap();
    let reader = catalog.reader();
    until("the finished status", || {
        reader
            .run("f")
            .unwrap()
            .is_some_and(|run| run.summary.state.as_deref() == Some("finished"))
    })
    .await;
    catalog.halt().await;
    // Its event lost with the crash.
    setup.storage.write_incidents("f", 0, &report()).await.unwrap();
    let (catalog, _fed) = setup.start().await;
    assert_eq!(catalog.action(), StartAction::Resync);
    built(&catalog).await;
    assert!(catalog.reader().report("f", 0).unwrap().is_some());
    catalog.stop().await;
}

/// A rank no `i32` holds, in a status, is left out of the catalog, and the pages still answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rank_out_of_range_in_a_status_does_not_fail_a_page() {
    let setup = setup().await;
    let (catalog, fed) = setup.start().await;
    built(&catalog).await;
    let mut document = status("big", 1_000, "active");
    document["ranks"]
        .as_array_mut()
        .unwrap()
        .push(json!({"rank": 1_i64 << 40, "state": "active"}));
    fed.write_status("big", &document).await.unwrap();
    let reader = catalog.reader();
    until("the status", || {
        reader
            .run("big")
            .unwrap()
            .is_some_and(|run| run.summary.state.is_some())
    })
    .await;
    assert_eq!(reader.runs_page(&RunsQuery::default()).unwrap().runs.len(), 1);
    let ranks = reader.ranks_page("big", 0, None).unwrap().unwrap();
    assert_eq!(ranks.ranks.iter().map(|rank| rank.rank).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(reader.run("big").unwrap().unwrap().summary.ranks, 2);
    catalog.stop().await;
}

/// Runs with no status come after every run with one, by run ID, and a page boundary among them holds.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runs_with_no_status_are_paged_last_by_run_id() {
    let setup = setup().await;
    let (catalog, fed) = setup.start().await;
    built(&catalog).await;
    for run in ["n-2", "n-1", "n-3"] {
        fed.write_manifest(run, &json!({"project": "p", "run_id": run}))
            .await
            .unwrap();
    }
    fed.write_status("s-1", &status("s-1", 10, "active")).await.unwrap();
    fed.write_status("s-2", &status("s-2", 20, "active")).await.unwrap();
    let reader = catalog.reader();
    until("every run", || {
        reader
            .runs_page(&RunsQuery {
                limit: 1_000,
                ..RunsQuery::default()
            })
            .unwrap()
            .runs
            .len()
            == 5
    })
    .await;
    let mut pages: Vec<Vec<String>> = Vec::new();
    let mut after: Option<RunsCursor> = None;
    loop {
        let page = reader
            .runs_page(&RunsQuery {
                limit: 2,
                after: after.clone(),
                ..RunsQuery::default()
            })
            .unwrap();
        pages.push(page.runs.iter().map(|run| run.run_id.clone()).collect());
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    assert_eq!(pages, [vec!["s-2", "s-1"], vec!["n-1", "n-2"], vec!["n-3"]]);
    catalog.stop().await;
}

/// The shared case `api_runs_page` through the catalog's runs pages, and a status put later winning
/// whatever its wall time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn runs_are_paged_newest_status_first_and_a_status_put_later_wins() {
    let case = case("api_runs_page");
    let setup = setup().await;
    let (catalog, fed) = setup.start().await;
    built(&catalog).await;
    let runs = case["input"]["runs"].as_array().unwrap();
    for run in runs {
        let run_id = run["run_id"].as_str().unwrap();
        fed.write_manifest(run_id, &json!({"project": run["project"], "run_id": run_id}))
            .await
            .unwrap();
        fed.write_status(
            run_id,
            &status(run_id, run["status_written_ms"].as_i64().unwrap(), "active"),
        )
        .await
        .unwrap();
    }
    let reader = catalog.reader();
    until("every run is held", || {
        reader
            .runs_page(&RunsQuery {
                limit: 1_000,
                ..RunsQuery::default()
            })
            .unwrap()
            .runs
            .iter()
            .filter(|run| run.status_written_ms.is_some() && run.project.is_some())
            .count()
            == runs.len()
    })
    .await;
    let limit = case["input"]["limit"].as_u64().unwrap() as usize;
    let mut pages: Vec<Vec<String>> = Vec::new();
    let mut after: Option<RunsCursor> = None;
    loop {
        let page = reader
            .runs_page(&RunsQuery {
                limit,
                after: after.clone(),
                ..RunsQuery::default()
            })
            .unwrap();
        pages.push(page.runs.iter().map(|run| run.run_id.clone()).collect());
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    assert_eq!(json!(pages), case["expect"]);
    let q = reader
        .runs_page(&RunsQuery {
            project: Some("q".to_string()),
            ..RunsQuery::default()
        })
        .unwrap();
    assert_eq!(
        q.runs.iter().map(|run| run.run_id.as_str()).collect::<Vec<_>>(),
        ["r-c", "r-e"]
    );
    assert!(reader
        .runs_page(&RunsQuery {
            limit: 1_001,
            ..RunsQuery::default()
        })
        .is_err());

    // A status put later wins though its written_at_ms is lower (a clock stepped back): the catalog
    // holds what the store holds, in the order the puts returned.
    fed.write_status("r-a", &status("r-a", 900, "finished")).await.unwrap();
    fed.write_status("r-z", &status("r-z", 1, "active")).await.unwrap();
    until("the next status is applied", || reader.run("r-z").unwrap().is_some()).await;
    let held = reader.run("r-a").unwrap().unwrap().summary;
    assert_eq!(
        (held.state.as_deref(), held.status_written_ms),
        (Some("finished"), Some(900))
    );
    catalog.stop().await;
}

/// `--catalog` under the store root is refused, and `--catalog off` is off and said.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_catalog_under_the_store_root_is_refused_and_off_is_said() {
    let setup = setup().await;
    let under = CatalogConfig {
        setting: CatalogSetting::Path(setup.root.join("c.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = channel(4);
    let refused = Catalog::start(&under, inbox, setup.storage.clone(), &setup.store_id, Some(&setup.root)).await;
    match refused {
        Err(line) => assert!(line.contains("under the store root"), "{line}"),
        Ok(_) => panic!("not refused"),
    }
    let off = CatalogConfig {
        setting: CatalogSetting::Off,
        ..CatalogConfig::default()
    };
    let (events, inbox) = channel(4);
    match Catalog::start(&off, inbox, setup.storage.clone(), &setup.store_id, Some(&setup.root))
        .await
        .unwrap()
    {
        CatalogStart::Off { reason, .. } => assert_eq!(reason, OffReason::FlagOff),
        CatalogStart::On(_) => panic!("on"),
    }
    let fed = setup.storage.clone().with_events(events.clone());
    fed.write_status("r", &status("r", 1, "active")).await.unwrap();
    assert_eq!(events.stale(), 0, "with the catalog off, nothing is offered or counted");
}
