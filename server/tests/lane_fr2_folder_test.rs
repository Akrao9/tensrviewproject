//! Lane FR-2, the folder reader (WAVE_AS_CONTRACT.md sections 1, 3, 4, 6, 7, 8 and 10's F4), held to the shared
//! cases of sdk/tests/fixtures/folder_route/cases.json where they are this lane's, and to the page's rules
//! where the cases leave a behaviour to the reader: files that change under it, the end and the beat read and
//! handed on, a second writer listed, the folder never written into.
//!
//! The reader is tested against a stand-in of its sink and, where today's ingest suffices, against the real one
//! in this process (folder::to_ingest_fr4::Fr4Sink). A server killed during a run is a Tokio runtime shut down
//! with its tasks never polled again, so nothing buffered is stored at the kill.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::array::{Array, Int64Array};
use arrow::record_batch::RecordBatch;
use futures::FutureExt;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};
use tensorquill_server::catalog::place::FsKind;
use tensorquill_server::folder::beside::{read_beat, read_end, BeatLooks, BeatRead};
use tensorquill_server::folder::follow::{Follower, ReadConfig, Shared, Step};
use tensorquill_server::folder::names::{beside, records_name, BEAT_SUFFIX, END_SUFFIX, STOP_SUFFIX};
use tensorquill_server::folder::offset::{read_fingerprint, OffsetStore, Offsets, Saved, OFFSET_VERSION};
use tensorquill_server::folder::sink::{FolderSink, RankKey, RankRows, SinkError};
use tensorquill_server::folder::store::{
    default_store_with, kept_name, key_holds_host, store_folder_name, store_key, CacheFolders,
};
use tensorquill_server::folder::to_ingest_fr4::Fr4Sink;
use tensorquill_server::folder::{folder_not_checked, list, run, workers, FolderConfig, Progress};
use tensorquill_server::ingest::{Ingest, IngestConfig};
use tensorquill_server::storage::Storage;
use tensorquill_server::store_lock::{self, decide, no_locks, Chosen, LockGot, Mode};

fn cases() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/folder_route/cases.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn of_kind(kind: &str) -> Vec<Value> {
    cases()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["kind"] == kind)
        .cloned()
        .collect()
}

fn named(name: &str) -> Value {
    cases()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap()
        .clone()
}

fn fs_kind(word: &str) -> FsKind {
    match word {
        "local" => FsKind::Local,
        "network" => FsKind::Network,
        _ => FsKind::Unknown,
    }
}

// --- Names (sections 1.1, 5.2 and 7) ------------------------------------------------------------------------

#[test]
fn names_records_and_second_writer() {
    let case = named("names_records_and_second_writer");
    for (file, want) in case["files"].as_object().unwrap() {
        let got = records_name(file).map(|name| json!([name.run_id, name.rank as u64, name.pid.map(|pid| pid as u64)]));
        assert_eq!(got.unwrap_or(Value::Null), *want, "{file}");
    }
    // The longest run ID that leaves a rank after it, as Python's greedy pattern takes it.
    let name = records_name("a.rank1.rank2.jsonl").unwrap();
    assert_eq!((name.run_id.as_str(), name.rank, name.pid), ("a.rank1", 2, None));
    for no in [
        ".rank3.jsonl",
        "x.rank.jsonl",
        "x.rank3.jsonl\n",
        "x.rank3.4.5.jsonl",
        "x.rank٣.jsonl",
        "x.rank3.json",
    ] {
        assert_eq!(records_name(no), None, "{no:?}");
    }
}

#[test]
fn names_beat_file_and_stop_notice_are_no_records_file() {
    let case = named("names_beat_file_and_stop_notice_are_no_records_file");
    for proposed in case["proposed"].as_array().unwrap() {
        assert_eq!(records_name(proposed.as_str().unwrap()), None, "{proposed}");
    }
    let first = records_name("run-slurm1234.0.rank3.jsonl").unwrap();
    let second = records_name("run-slurm1234.0.rank3.4242.jsonl").unwrap();
    let made = [
        beside(&first, BEAT_SUFFIX),
        beside(&first, STOP_SUFFIX),
        beside(&second, BEAT_SUFFIX),
        beside(&second, STOP_SUFFIX),
    ];
    let proposed: Vec<&str> = case["proposed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    assert_eq!(made.iter().map(String::as_str).collect::<Vec<_>>(), proposed);
    assert_eq!(beside(&first, END_SUFFIX), case["taken"][1].as_str().unwrap());
}

// --- Section 3: the default store ---------------------------------------------------------------------------

fn key_of(spec: &Value) -> String {
    let kind = fs_kind(spec["fs"].as_str().unwrap());
    let host = key_holds_host(kind).then(|| spec["host"].as_str().unwrap());
    store_key(Path::new(spec["real"].as_str().unwrap()), host)
}

#[test]
fn each_store_key_case() {
    let cases = of_kind("store_key");
    assert_eq!(cases.len(), 5);
    for case in cases {
        let same = key_of(&case["first"]) == key_of(&case["second"]);
        assert_eq!(same, case["same"].as_bool().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn the_store_folder_is_the_records_folder_s_name_then_the_key() {
    let (case,) = <[Value; 1]>::try_from(of_kind("store_folder")).map(|[c]| (c,)).unwrap();
    for spec in case["opens"].as_array().unwrap() {
        let folder = store_folder_name(Path::new(spec["real"].as_str().unwrap()), &key_of(spec));
        assert_eq!(folder, spec["folder"].as_str().unwrap(), "{}", spec["real"]);
    }
    assert_eq!(kept_name("exp1"), "exp1");
    assert_eq!(kept_name("my runs/é"), "my_runs__");
    assert_eq!(kept_name("..hidden"), "hidden");
    assert_eq!(kept_name("..."), "records");
    assert_eq!(kept_name(&"a".repeat(100)).len(), 64);
}

fn cache_folders(home: &Path, tmp: Vec<PathBuf>) -> CacheFolders {
    CacheFolders {
        home: Some(home.to_path_buf()),
        xdg_cache: None,
        macos: false,
        tmp,
    }
}

#[test]
fn a_folder_by_two_paths_is_one_default_store_and_two_folders_are_two() {
    let dir = tempfile::tempdir().unwrap();
    let (home, runs) = (dir.path().join("home"), dir.path().join("runs"));
    for folder in ["exp1", "exp2"] {
        std::fs::create_dir_all(runs.join(folder)).unwrap();
    }
    std::os::unix::fs::symlink(runs.join("exp1"), dir.path().join("alias")).unwrap();
    let folders = cache_folders(&home, vec![]);
    let host = || Ok("gpu-a".to_string());
    let one = default_store_with(&runs.join("exp1"), &folders, |_| FsKind::Local, host).unwrap();
    assert!(!one.folder.exists(), "nothing is made until make()");
    tensorquill_server::folder::store::make(&one).unwrap();
    let alias = default_store_with(&dir.path().join("alias"), &folders, |_| FsKind::Local, host).unwrap();
    let two = default_store_with(&runs.join("exp2"), &folders, |_| FsKind::Local, host).unwrap();
    assert_eq!(one, alias);
    assert_ne!(one.folder, two.folder);
    assert_eq!(one.host, None);
    let real = runs.join("exp1").canonicalize().unwrap();
    assert_eq!(
        one.folder.parent().unwrap(),
        home.join(".cache/tensorquill/stores").canonicalize().unwrap()
    );
    assert_eq!(
        one.folder.file_name().unwrap().to_str().unwrap(),
        format!("exp1-{}", store_key(&real, None))
    );
    assert!(one.folder.is_dir());
    assert_eq!(
        one.start_line(),
        format!(
            "tensorquill-server: records {}, store {}",
            real.display(),
            one.folder.display()
        )
    );
    // A network cache folder, or one whose type cannot be read: the machine's name is in the key.
    for kind in [FsKind::Network, FsKind::Unknown] {
        let a = default_store_with(&runs.join("exp1"), &folders, |_| kind, || Ok("a".into())).unwrap();
        let b = default_store_with(&runs.join("exp1"), &folders, |_| kind, || Ok("b".into())).unwrap();
        assert_ne!(a.folder, b.folder);
        assert_eq!(a.key, store_key(&real, Some("a")));
    }
    // macOS's cache folder, and XDG_CACHE_HOME elsewhere.
    let mac = CacheFolders {
        macos: true,
        ..folders.clone()
    };
    assert_eq!(
        mac.stores_folder().unwrap(),
        home.join("Library/Caches/tensorquill/stores")
    );
    let xdg = CacheFolders {
        xdg_cache: Some(dir.path().join("xdg")),
        ..folders.clone()
    };
    assert_eq!(xdg.stores_folder().unwrap(), dir.path().join("xdg/tensorquill/stores"));
    // An XDG_CACHE_HOME given is taken on macOS too.
    let mac_xdg = CacheFolders {
        macos: true,
        ..xdg.clone()
    };
    assert_eq!(
        mac_xdg.stores_folder().unwrap(),
        dir.path().join("xdg/tensorquill/stores")
    );
}

#[test]
fn a_start_with_no_cache_folder_stops_naming_the_store_flag() {
    let dir = tempfile::tempdir().unwrap();
    let records = dir.path().join("runs");
    std::fs::create_dir_all(&records).unwrap();
    let host = || Ok("h".to_string());
    let no_home = CacheFolders {
        home: None,
        xdg_cache: None,
        macos: false,
        tmp: vec![],
    };
    let error = default_store_with(&records, &no_home, |_| FsKind::Local, host).unwrap_err();
    assert!(error.contains("--store"), "{error}");
    // A cache folder under the temporary folder: never used.
    let under_tmp = cache_folders(&dir.path().join("home"), vec![dir.path().to_path_buf()]);
    let error = default_store_with(&records, &under_tmp, |_| FsKind::Local, host).unwrap_err();
    assert!(error.contains("--store") && error.contains("temporary"), "{error}");
    // A records folder that is not there.
    let error = default_store_with(
        &dir.path().join("none"),
        &cache_folders(&dir.path().join("home"), vec![]),
        |_| FsKind::Local,
        host,
    )
    .unwrap_err();
    assert!(error.contains("--records"), "{error}");
    // A machine's name that cannot be read where the key needs it.
    let error = default_store_with(
        &records,
        &cache_folders(&dir.path().join("home"), vec![]),
        |_| FsKind::Network,
        || Err("refused".to_string()),
    )
    .unwrap_err();
    assert!(error.contains("--store") && error.contains("machine's name"), "{error}");
}

// --- Section 4: one ingest server a store -------------------------------------------------------------------

#[test]
fn each_store_lock_case() {
    let cases = of_kind("store_lock");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let chosen = if case["chosen"] == "default" {
            Chosen::Default
        } else {
            Chosen::Flag
        };
        let got = match case["lock"].as_str().unwrap() {
            "taken" => LockGot::Taken,
            "held" => LockGot::Held,
            "no_locks" => LockGot::NoLocks("no locks".into()),
            _ => LockGot::ObjectStore,
        };
        let (mode, says) = decide(chosen, &got);
        let mode = match mode {
            Mode::Ingest => "ingest",
            Mode::ReadOnly => "read_only",
            Mode::Stopped => "stopped",
        };
        assert_eq!(mode, case["expect"]["mode"], "{}", case["name"]);
        assert_eq!(
            says.map(|s| s.as_str()).map_or(Value::Null, Value::from),
            case["expect"]["says"],
            "{}",
            case["name"]
        );
    }
}

#[test]
fn the_lock_is_taken_once_and_a_second_server_is_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let location = store.to_str().unwrap();
    let first = store_lock::take(location, Chosen::Default).unwrap();
    assert_eq!(
        (first.mode, first.says, first.line.is_none()),
        (Mode::Ingest, None, true)
    );
    assert!(store.join(store_lock::LOCK_FILE).is_file());
    for chosen in [Chosen::Default, Chosen::Flag] {
        let second = store_lock::take(&format!("file://{location}"), chosen).unwrap();
        assert_eq!(second.mode, Mode::ReadOnly);
        assert!(second.lock.is_none());
        assert!(second.line.unwrap().contains("read-only"));
    }
    drop(first);
    // The lock goes with its holder: the next server takes it. A child that another test of this process forks in
    // the same moment holds a copy of the handle until its exec closes it (O_CLOEXEC), and the lock with it: seen
    // once in 20 runs of this file four at a time, so the take is tried again for a second.
    let mut third = store_lock::take(location, Chosen::Flag).unwrap();
    for _ in 0..50 {
        if third.mode == Mode::Ingest {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
        third = store_lock::take(location, Chosen::Flag).unwrap();
    }
    assert_eq!(third.mode, Mode::Ingest);
    // An object store has no file to lock: it runs and says so.
    let cloud = store_lock::take("s3://bucket/prefix", Chosen::Flag).unwrap();
    assert_eq!(cloud.mode, Mode::Ingest);
    assert!(cloud.line.unwrap().contains("not enforced"));
    // A lock file that cannot be opened is no answer about locks: the start stops.
    std::fs::write(dir.path().join("file"), b"").unwrap();
    assert!(store_lock::take(dir.path().join("file").to_str().unwrap(), Chosen::Flag).is_err());
}

#[test]
fn the_errors_read_as_no_locks() {
    for code in [
        libc::ENOLCK,
        libc::ENOTSUP,
        libc::EOPNOTSUPP,
        libc::ENOSYS,
        libc::EINVAL,
    ] {
        assert!(no_locks(&std::io::Error::from_raw_os_error(code)), "{code}");
    }
    assert!(no_locks(&std::io::Error::from(std::io::ErrorKind::Unsupported)));
    for code in [libc::EACCES, libc::EROFS, libc::EIO, libc::EWOULDBLOCK] {
        assert!(!no_locks(&std::io::Error::from_raw_os_error(code)), "{code}");
    }
    let said = store_lock::start(Chosen::Default, &LockGot::NoLocks("x".into()), "/s", None);
    assert_eq!(said.mode, Mode::Stopped);
    assert!(said.line.unwrap().contains("--store"));
    let said = store_lock::start(Chosen::Flag, &LockGot::NoLocks("x".into()), "/s", None);
    assert_eq!(said.mode, Mode::Ingest);
    assert!(said.line.unwrap().contains("not enforced"));
}

// --- Section 8 and F6: the cores and the intervals -----------------------------------------------------------

#[test]
fn first_open_cores_are_at_most_half() {
    let case = named("first_open_cores_are_at_most_half");
    for row in case["rows"].as_array().unwrap() {
        let (cores, ranks) = (
            row["cores"].as_u64().unwrap() as usize,
            row["ranks"].as_u64().unwrap() as usize,
        );
        assert_eq!(workers(cores, ranks) as u64, row["workers"].as_u64().unwrap(), "{row}");
    }
}

#[test]
fn live_lag_figure() {
    let case = named("live_lag_figure");
    let config = FolderConfig::new("/x");
    assert_eq!(
        config.poll_interval.as_secs_f64(),
        case["poll_seconds"].as_f64().unwrap()
    );
    assert_eq!(
        config.list_interval.as_secs_f64(),
        case["poll_seconds"].as_f64().unwrap()
    );
    assert_eq!(
        IngestConfig::default().flush_interval.as_secs_f64(),
        case["flush_seconds"].as_f64().unwrap()
    );
    assert!(config.batch_bytes <= 256 * 1024 * 1024);
}

// --- Sections 5 and 6: the end, the stop notice and the beat file, read -------------------------------------

fn records_line(run_id: &str, attempt: i64, step: i64) -> String {
    format!("{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":0,\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"grad_norm\":0.25}}\n")
}

fn write_records(path: &Path, run_id: &str, steps: impl IntoIterator<Item = i64>) {
    let text: String = steps.into_iter().map(|step| records_line(run_id, 1, step)).collect();
    std::fs::write(path, text).unwrap();
}

fn append(path: &Path, text: &str) {
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
}

fn size(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().len()
}

fn end_marker(path: &Path, outcome: &str, bytes: u64) {
    let mut document = json!({"marker": "tensorquill_run_end", "version": 1, "run_id": "fr-end", "rank": 0,
        "attempt": 1, "closed_at": 1.0, "records_bytes": bytes, "outcome": outcome});
    if outcome == "raised" {
        document["exception"] = json!("RuntimeError");
    }
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    write_beside(&path.with_file_name(beside(&name, END_SUFFIX)), &document.to_string());
}

fn stop_notice(path: &Path, bytes: u64) {
    let document = json!({"marker": "tensorquill_capture_stopped", "version": 1, "run_id": "fr-end", "rank": 0,
        "attempt": 1, "reason": "sink_error", "step": 7, "records_bytes": bytes});
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    write_beside(&path.with_file_name(beside(&name, STOP_SUFFIX)), &document.to_string());
}

/// Writes a file beside a records file as the SDK writes it: a scratch file, then a rename.
fn write_beside(path: &Path, text: &str) {
    let scratch = path.with_file_name(format!(".{}.tmp", path.file_name().unwrap().to_string_lossy()));
    std::fs::write(&scratch, text).unwrap();
    std::fs::rename(&scratch, path).unwrap();
}

/// A beat file of the run and rank the records file's name gives (FR-4's reading refuses another).
fn beat_file(path: &Path, attempt: i64, beat: i64, extra: Value) {
    let name = records_name(path.file_name().unwrap().to_str().unwrap()).unwrap();
    let mut document = json!({"marker": "tensorquill_beat", "version": 1, "run_id": name.run_id,
        "rank": name.rank as u64, "attempt": attempt, "phase": "train", "work": 3, "beat": beat,
        "interval_seconds": 15.0});
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    write_beside(&path.with_file_name(beside(&name, BEAT_SUFFIX)), &document.to_string());
}

/// Each end-state case: what the folder holds, as the reader reads it. The rank's state word is the
/// watchdog's (lane FR-4); the reader's part is the end it hands on, and whether liveness is judged at all.
#[test]
fn each_end_state_case_is_read_as_the_case_has_it() {
    let cases = of_kind("end_state");
    assert_eq!(cases.len(), 15);
    for case in cases {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-end.rank0.jsonl");
        write_records(&path, "fr-end", 0..8);
        let folder = &case["folder"];
        let bytes = size(&path);
        match folder["marker"].as_str() {
            Some("written_after_close") => {
                end_marker(&path, "closed", bytes);
                append(&path, &records_line("fr-end", 1, 8));
            }
            Some(outcome) => end_marker(&path, outcome, bytes),
            None => {}
        }
        match folder["stop"].as_str() {
            Some("present") => stop_notice(&path, size(&path)),
            Some("stale") => {
                stop_notice(&path, size(&path));
                append(&path, &records_line("fr-end", 1, 9));
            }
            _ => {}
        }
        if folder.get("beat").is_some_and(|beat| beat != "none") {
            beat_file(&path, 1, 1, json!({}));
        }
        let name = records_name("fr-end.rank0.jsonl").unwrap();
        let end = read_end(dir.path(), &name, size(&path)).map(|found| found.end);
        assert_eq!(end.as_ref(), case["expect"].get("ended"), "{}", case["name"]);
        let kind = fs_kind(folder["fs"].as_str().unwrap_or("local"));
        let not_checked = folder_not_checked(kind).is_some() || read_beat(dir.path(), &name) == BeatRead::None;
        if case["expect"]["liveness"] == "not_checked" {
            assert!(not_checked && end.is_none(), "{}", case["name"]);
        }
        if ["silent", "reconnecting", "lost"].contains(&case["expect"]["state"].as_str().unwrap()) {
            assert!(!not_checked && end.is_none(), "{}: judged by its beats", case["name"]);
        }
    }
}

/// Each beat case: the looks at which the reader hands a beat on, judged by the window the watchdog gives a
/// heartbeat (the larger of three intervals and 30 s, the cases' rules), give the case's freshness.
#[test]
fn each_beat_case_hands_on_the_beats_the_case_reads() {
    let rules = cases()["rules"].clone();
    let cases = of_kind("beat");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-end.rank0.jsonl");
        write_records(&path, "fr-end", 0..1);
        let name = records_name("fr-end.rank0.jsonl").unwrap();
        let interval = case["interval_seconds"].as_f64().unwrap();
        let window = (rules["beat_stale_intervals"].as_f64().unwrap() * interval)
            .max(rules["beat_stale_min_seconds"].as_f64().unwrap());
        let mut looks = BeatLooks::default();
        let mut seen_at = None;
        let mut got = Vec::new();
        for look in case["looks"].as_array().unwrap() {
            // A wall time in the file is written and never read.
            let extra = look.get("written_at").map_or(json!({}), |at| json!({"written_at": at}));
            beat_file(&path, 1, look["beat"].as_i64().unwrap(), extra);
            let at = look["at"].as_f64().unwrap();
            if looks.look(read_beat(dir.path(), &name).found()) {
                seen_at = Some(at);
            }
            got.push(if at - seen_at.unwrap() < window {
                "fresh"
            } else {
                "stale"
            });
        }
        let want: Vec<&str> = case["expect"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(got, want, "{}", case["name"]);
    }
    // A new session's counter starts at 1 again: a change, though the number was seen before.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..1);
    let name = records_name("fr-end.rank0.jsonl").unwrap();
    let mut looks = BeatLooks::default();
    beat_file(&path, 1, 1, json!({}));
    assert!(looks.look(read_beat(dir.path(), &name).found()));
    beat_file(&path, 2, 1, json!({}));
    assert!(looks.look(read_beat(dir.path(), &name).found()));
    assert!(!looks.look(read_beat(dir.path(), &name).found()));
    // What it is handed on as: the heartbeat's own fields.
    beat_file(
        &path,
        2,
        4,
        json!({"capture_stopped": "sink_error", "capture_stopped_step": 7}),
    );
    let body = read_beat(dir.path(), &name).found().unwrap().heartbeat("fr-end", 0);
    assert_eq!(
        body,
        json!({"run_id": "fr-end", "rank": 0, "phase": "train", "interval_seconds": 15.0, "work": 3,
        "attempt": 2, "capture_stopped": "sink_error", "capture_stopped_step": 7})
    );
}

// --- A stand-in sink ----------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Event {
    Open(RankKey),
    Batch {
        key: RankKey,
        steps: Vec<i64>,
        metadata: Value,
    },
    Close(RankKey),
    Beat(RankKey, Value),
    End(RankKey, Option<Value>, Option<i64>),
    Liveness(RankKey, Option<String>),
    Counted(RankKey, u64, u64),
    Writers(RankKey, Vec<String>),
}

/// Stores every batch at once: each is acknowledged as soon as it is sent, unless `hold` is set.
/// The stand-in's ways of not taking rows that are not about a line (round 5): every row refused for 0.5 s in
/// each 2 s from `start` (shifted by `phase`) until `until`; rows newer than the rank's newest taken refused while
/// the ones it holds are taken; and when each put came.
#[derive(Default)]
struct Modes {
    flap: Mutex<Option<(std::time::Instant, Duration, std::time::Instant)>>,
    refuse_new: AtomicBool,
    high: Mutex<BTreeMap<i32, i64>>,
    put_times: Mutex<Vec<std::time::Instant>>,
}

#[derive(Default)]
struct StandIn {
    modes: Arc<Modes>,
    events: Arc<Mutex<Vec<Event>>>,
    hold: Arc<std::sync::atomic::AtomicBool>,
    /// The open rows fail at their next acknowledgement, as ingest ends a stream it refuses.
    fail: Arc<std::sync::atomic::AtomicBool>,
    /// The next put panics.
    panic_once: Arc<std::sync::atomic::AtomicBool>,
    /// A batch holding this step is refused, as ingest refuses a row it cannot take.
    refuse_steps: Arc<Mutex<BTreeSet<i64>>>,
    /// Every batch with a row is refused: a refusal that is not about a line.
    refuse_all: Arc<std::sync::atomic::AtomicBool>,
    /// The puts and the flushes asked for.
    puts: Arc<AtomicUsize>,
    flushes: Arc<AtomicUsize>,
}

struct StandInRows {
    modes: Arc<Modes>,
    key: RankKey,
    events: Arc<Mutex<Vec<Event>>>,
    hold: Arc<std::sync::atomic::AtomicBool>,
    fail: Arc<std::sync::atomic::AtomicBool>,
    panic_once: Arc<std::sync::atomic::AtomicBool>,
    refuse_steps: Arc<Mutex<BTreeSet<i64>>>,
    refuse_all: Arc<std::sync::atomic::AtomicBool>,
    puts: Arc<AtomicUsize>,
    flushes: Arc<AtomicUsize>,
    acknowledged: Option<u64>,
}

fn steps_of(batch: &RecordBatch) -> Vec<i64> {
    let steps = batch
        .column_by_name("step")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    (0..steps.len()).map(|row| steps.value(row)).collect()
}

impl RankRows for StandInRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        if self.panic_once.swap(false, Ordering::SeqCst) {
            panic!("a put that panics, from a lane FR-2 test");
        }
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.modes.put_times.lock().unwrap().push(std::time::Instant::now());
        let steps = steps_of(&batch);
        // Not taking rows now (not about a line): untyped.
        if self.refuse_all.load(Ordering::SeqCst) && !steps.is_empty() {
            return Err(SinkError::Failed(
                "InvalidArgument: this sink takes no row now".to_string(),
            ));
        }
        if let Some((start, phase, until)) = *self.modes.flap.lock().unwrap() {
            let now = std::time::Instant::now();
            if now < until && ((now - start + phase).as_millis() % 2000) < 500 && !steps.is_empty() {
                return Err(SinkError::Busy(
                    "Unavailable: this sink refuses rows for a while".to_string(),
                ));
            }
        }
        let high = self
            .modes
            .high
            .lock()
            .unwrap()
            .get(&self.key.rank)
            .copied()
            .unwrap_or(-1);
        if self.modes.refuse_new.load(Ordering::SeqCst) && steps.iter().any(|step| *step > high) {
            return Err(SinkError::Failed("InvalidArgument: no new row is taken".to_string()));
        }
        // A typed refusal: these rows, refused again unchanged.
        let refused = self
            .refuse_steps
            .lock()
            .unwrap()
            .iter()
            .any(|step| steps.contains(step));
        if refused {
            return Err(SinkError::Refused(
                "InvalidArgument: a row this sink does not take".to_string(),
            ));
        }
        if let Some(top) = steps.iter().max() {
            let mut high = self.modes.high.lock().unwrap();
            let entry = high.entry(self.key.rank).or_insert(-1);
            *entry = (*entry).max(*top);
        }
        let position = metadata["end_byte_offset"].as_u64().unwrap();
        self.events.lock().unwrap().push(Event::Batch {
            key: self.key.clone(),
            steps: steps_of(&batch),
            metadata,
        });
        if !self.hold.load(Ordering::SeqCst) {
            self.acknowledged = Some(position);
        }
        Ok(())
    }

    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        if self.fail.swap(false, Ordering::SeqCst) {
            return Err(SinkError::Busy("ResourceExhausted: the buffers are full".to_string()));
        }
        Ok(self.acknowledged)
    }

    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.flushes.fetch_add(1, Ordering::SeqCst);
        self.acknowledged()
    }

    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.events.lock().unwrap().push(Event::Close(self.key.clone()));
        Ok(self.acknowledged)
    }
}

impl FolderSink for StandIn {
    type Rows = StandInRows;

    async fn rows(&self, key: &RankKey) -> Result<StandInRows, SinkError> {
        self.events.lock().unwrap().push(Event::Open(key.clone()));
        Ok(StandInRows {
            modes: self.modes.clone(),
            key: key.clone(),
            events: self.events.clone(),
            hold: self.hold.clone(),
            fail: self.fail.clone(),
            panic_once: self.panic_once.clone(),
            refuse_steps: self.refuse_steps.clone(),
            refuse_all: self.refuse_all.clone(),
            puts: self.puts.clone(),
            flushes: self.flushes.clone(),
            acknowledged: None,
        })
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        let body: Value = serde_json::from_slice(bytes).unwrap_or(Value::Null);
        self.events.lock().unwrap().push(Event::Beat(key.clone(), body));
        Ok(true)
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.events
            .lock()
            .unwrap()
            .push(Event::End(key.clone(), end.cloned(), attempt));
        Ok(end.is_some())
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.events
            .lock()
            .unwrap()
            .push(Event::Liveness(key.clone(), not_checked.map(String::from)));
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.events
            .lock()
            .unwrap()
            .push(Event::Counted(key.clone(), skipped, left_out));
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.events
            .lock()
            .unwrap()
            .push(Event::Writers(key.clone(), files.to_vec()));
    }
}

impl StandIn {
    fn events(&self) -> Vec<Event> {
        self.events.lock().unwrap().clone()
    }

    fn steps(&self) -> Vec<i64> {
        self.events()
            .into_iter()
            .flat_map(|event| match event {
                Event::Batch { steps, .. } => steps,
                _ => vec![],
            })
            .collect()
    }

    fn batches(&self) -> Vec<Value> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Event::Batch { metadata, .. } => Some(metadata),
                _ => None,
            })
            .collect()
    }

    fn beats(&self) -> Vec<Value> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                Event::Beat(_, body) => Some(body),
                _ => None,
            })
            .collect()
    }
}

/// Offsets kept in memory, counting the writes asked for, and keeping only the first `allow` of them (a server
/// killed before it wrote the rest).
#[derive(Default)]
struct Memory {
    saved: Mutex<BTreeMap<String, Saved>>,
    writes: AtomicUsize,
    allow: Option<usize>,
}

impl Offsets for Memory {
    async fn read(&self, records_file: &str) -> Result<Option<Saved>, String> {
        Ok(self.saved.lock().unwrap().get(records_file).cloned())
    }

    async fn write(&self, saved: &Saved) -> Result<(), String> {
        let done = self.writes.fetch_add(1, Ordering::SeqCst);
        if self.allow.is_none_or(|allow| done < allow) {
            self.saved
                .lock()
                .unwrap()
                .insert(saved.records_file.clone(), saved.clone());
        }
        Ok(())
    }
}

/// Offsets written through an `OffsetStore` as a server writes them until it is killed: the writes after the first
/// `alive` are dropped (the process died right after the last one it made). Every write is checked against F4 when
/// it is made, wherever the code makes it: the lines before its offset are never more than the rows stored then.
struct Checked {
    inner: OffsetStore,
    store: PathBuf,
    run_id: String,
    text: String,
    writes: AtomicUsize,
    alive: usize,
    past: AtomicUsize,
}

impl Offsets for Checked {
    async fn read(&self, records_file: &str) -> Result<Option<Saved>, String> {
        self.inner.read(records_file).await
    }

    async fn write(&self, saved: &Saved) -> Result<(), String> {
        let lines = self.text.as_bytes()[..saved.offset as usize]
            .iter()
            .filter(|b| **b == b'\n')
            .count();
        if lines > stored(&self.store, &self.run_id).len() {
            self.past.fetch_add(1, Ordering::SeqCst);
        }
        if self.writes.fetch_add(1, Ordering::SeqCst) < self.alive {
            self.inner.write(saved).await?;
        }
        Ok(())
    }
}

fn read_config(batch_lines: usize) -> ReadConfig {
    ReadConfig {
        batch_lines,
        batch_bytes: 1024 * 1024,
        max_line_bytes: 64 * 1024 * 1024,
        poll: Duration::ZERO,
        verify_interval: Duration::from_secs(30),
        stamp: tensorquill_server::folder::file_stamp,
    }
}

/// One follower's share: one conversion, a budget nothing in these tests reaches, 4 I/O threads.
fn shared() -> Shared {
    Shared::new(1, u32::MAX as usize, 4)
}

fn follower<S: FolderSink, O: Offsets>(
    folder: &Path,
    run_id: &str,
    sink: Arc<S>,
    offsets: Arc<O>,
    batch_lines: usize,
    not_checked: Option<String>,
) -> Follower<S, O> {
    let file = format!("{run_id}.rank0.jsonl");
    Follower::new(
        RankKey {
            run_id: run_id.into(),
            rank: 0,
        },
        records_name(&file).unwrap(),
        folder.to_path_buf(),
        sink,
        offsets,
        shared(),
        read_config(batch_lines),
        Progress::default(),
        not_checked,
    )
}

/// Passes until the file is read to its end, then reads the files beside it now and passes again until the
/// file is read to its end (or ended): the look beside the records file runs apart from the rows, and is waited
/// for here so a test sees what the folder holds now.
async fn catch_up<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>) -> Step {
    let mut looked = false;
    for _ in 0..10_000 {
        match f.pass().await.unwrap() {
            Step::Read(_) => continue,
            other if looked => return other,
            _ => {
                f.look_now().await;
                looked = true;
            }
        }
    }
    panic!("never caught up");
}

// --- Files that change under the reader ---------------------------------------------------------------------

#[tokio::test]
async fn a_torn_last_line_waits_for_its_newline() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-torn.rank0.jsonl");
    let line = records_line("fr-torn", 1, 0);
    std::fs::write(&path, &line[..20]).unwrap();
    let sink = Arc::new(StandIn::default());
    let mut f = follower(
        dir.path(),
        "fr-torn",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(f.read_to(), 0);
    append(&path, &line[20..]);
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0]);
    assert_eq!(f.read_to(), size(&path));
}

#[tokio::test]
async fn killed_job_torn_tail_then_a_new_session() {
    // Through the real ingest, in this process.
    let case = named("killed_job_torn_tail_then_a_new_session");
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-torn.rank0.jsonl");
    std::fs::write(&path, case["file"].as_str().unwrap()).unwrap();
    let ingest = ingest_on(&store, 500);
    let sink = Arc::new(Fr4Sink::new(ingest.clone()));
    let mut f = follower(
        &records,
        "fr-torn",
        sink,
        Arc::new(OffsetStore::local(&store).unwrap()),
        500,
        None,
    );
    catch_up(&mut f).await;
    // The next session's sink gives the fragment its newline before it writes.
    append(&path, &format!("\n{}\n", case["appended"]));
    catch_up(&mut f).await;
    // The session closes: the stream ends cleanly after its end, and what it holds is stored.
    end_marker(&path, "closed", size(&path));
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let steps: Vec<i64> = stored(&store, "fr-torn").into_iter().map(|(_, step)| step).collect();
    let want: Vec<i64> = case["expect"]["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_i64().unwrap())
        .collect();
    assert_eq!(steps, want);
    let saved = OffsetStore::local(&store)
        .unwrap()
        .read("fr-torn.rank0.jsonl")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(saved.lines_skipped, case["expect"]["skipped"].as_u64().unwrap());
    assert_eq!(saved.offset, size(&path));
}

#[tokio::test]
async fn a_truncated_or_replaced_file_is_read_again_from_its_start_on_the_same_stream() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-cut.rank0.jsonl");
    write_records(&path, "fr-cut", 0..5);
    let sink = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-cut", sink.clone(), offsets.clone(), 2, None);
    catch_up(&mut f).await;
    // Truncated, then written again by a new session.
    write_records(&path, "fr-cut", 0..2);
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0, 1, 2, 3, 4, 0, 1]);
    // Replaced under its name by a file of other bytes, longer than what was read.
    let replaced = dir.path().join("new.tmp");
    let text: String = (10..20).map(|step| records_line("fr-cut", 2, step)).collect();
    std::fs::write(&replaced, text).unwrap();
    std::fs::rename(&replaced, &path).unwrap();
    catch_up(&mut f).await;
    assert_eq!(&sink.steps()[7..], &(10..20).collect::<Vec<_>>()[..]);
    // New rows for each read from the start (the truncated file's, the replaced file's), positions only growing.
    let opens = sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count();
    assert_eq!(opens, 3);
    let positions: Vec<u64> = sink
        .batches()
        .iter()
        .map(|m| m["end_byte_offset"].as_u64().unwrap())
        .collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]), "{positions:?}");
    // The offset saved is of the file as it is now.
    let saved = offsets.read("fr-cut.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.offset, size(&path));
    assert_eq!(
        saved.identity(),
        read_fingerprint(&path, saved.offset).unwrap().unwrap().identity()
    );
    // A copy of the same bytes under the name goes on where it was.
    let copy = dir.path().join("copy.tmp");
    std::fs::copy(&path, &copy).unwrap();
    std::fs::rename(&copy, &path).unwrap();
    let before = sink.steps().len();
    catch_up(&mut f).await;
    assert_eq!(sink.steps().len(), before);
}

#[tokio::test]
async fn a_file_that_vanishes_keeps_its_stream_and_is_taken_up_when_it_comes_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-gone.rank0.jsonl");
    write_records(&path, "fr-gone", 0..3);
    let sink = Arc::new(StandIn::default());
    sink.hold.store(true, Ordering::SeqCst);
    let mut f = follower(
        dir.path(),
        "fr-gone",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    catch_up(&mut f).await;
    let opens = |sink: &StandIn| sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count();
    // Gone: its rows stay open (nothing they hold is dropped), nothing is closed, and nothing is said as an end.
    let away = dir.path().join("away.tmp");
    std::fs::rename(&path, &away).unwrap();
    assert_eq!(f.pass().await.unwrap(), Step::Vanished);
    assert_eq!(f.pass().await.unwrap(), Step::Vanished);
    assert!(f.has_stream(), "a vanished file keeps its rows");
    assert!(!sink
        .events()
        .iter()
        .any(|e| matches!(e, Event::Close(_) | Event::End(..))));
    // Back with the same bytes and more: taken up where it was, on the same rows.
    std::fs::rename(&away, &path).unwrap();
    append(&path, &records_line("fr-gone", 1, 3));
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0, 1, 2, 3]);
    assert_eq!(opens(&sink), 1);
    // Gone, then back with other bytes: read again from its start, on new rows.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(f.pass().await.unwrap(), Step::Vanished);
    write_records(&path, "fr-gone", 10..15);
    catch_up(&mut f).await;
    assert_eq!(&sink.steps()[4..], &[10, 11, 12, 13, 14]);
    assert_eq!(opens(&sink), 2);
}

#[tokio::test]
async fn a_saved_offset_resumes_only_on_the_same_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-resume.rank0.jsonl");
    write_records(&path, "fr-resume", 0..4);
    let offsets = Arc::new(Memory::default());
    let sink = Arc::new(StandIn::default());
    let mut f = follower(dir.path(), "fr-resume", sink.clone(), offsets.clone(), 500, None);
    catch_up(&mut f).await;
    append(&path, &records_line("fr-resume", 1, 4));
    // A restart resumes at the saved offset.
    let again = Arc::new(StandIn::default());
    let mut g = follower(dir.path(), "fr-resume", again.clone(), offsets.clone(), 500, None);
    catch_up(&mut g).await;
    assert_eq!(again.steps(), vec![4]);
    // A file rewritten in place (same size, other bytes) is read again from its start.
    let text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("\"ts\":1.5", "\"ts\":2.5");
    std::fs::write(&path, text).unwrap();
    let third = Arc::new(StandIn::default());
    let mut h = follower(dir.path(), "fr-resume", third.clone(), offsets, 500, None);
    catch_up(&mut h).await;
    assert_eq!(third.steps(), vec![0, 1, 2, 3, 4]);
}

#[tokio::test]
async fn the_offset_waits_for_the_acknowledgement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-wait.rank0.jsonl");
    write_records(&path, "fr-wait", 0..6);
    let sink = Arc::new(StandIn::default());
    sink.hold.store(true, Ordering::SeqCst);
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-wait", sink.clone(), offsets.clone(), 2, None);
    catch_up(&mut f).await;
    assert_eq!(sink.steps().len(), 6);
    assert_eq!(
        offsets.writes.load(Ordering::SeqCst),
        0,
        "no offset before its rows are stored"
    );
    // The budget of bytes read and not acknowledged spent: the reader waits.
    let mut tight = Follower::new(
        f.key.clone(),
        records_name("fr-wait.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        Arc::new(Memory::default()),
        Shared::new(1, 1, 4),
        read_config(1),
        Progress::default(),
        None,
    );
    assert!(matches!(tight.pass().await.unwrap(), Step::Read(_)));
    assert!(tokio::time::timeout(Duration::from_millis(300), tight.pass())
        .await
        .is_err());
}

#[tokio::test]
async fn a_stream_that_fails_is_sent_again_from_the_offset_stored() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-fail.rank0.jsonl");
    write_records(&path, "fr-fail", 0..6);
    let sink = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-fail", sink.clone(), offsets.clone(), 2, None);
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    // The next batches are taken and never stored, then the stream is refused.
    sink.hold.store(true, Ordering::SeqCst);
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(f.stored_offset(), Some(size(&path) / 3));
    sink.fail.store(true, Ordering::SeqCst);
    // Round 5: rows that fail are ingest not taking rows now: the rank waits (1 s at most), then sends again.
    assert_eq!(f.pass().await, Ok(Step::IngestWaits));
    assert!(!f.has_stream());
    sink.hold.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(10), size(&path)).await;
    // Sent again from the offset stored, on a new stream: nothing skipped, the stored rows not sent again.
    assert_eq!(sink.steps(), vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5]);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count(), 2);
    let saved = offsets.read("fr-fail.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.offset, size(&path));
}

#[tokio::test]
async fn the_counts_kept_across_a_restart_are_said_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-count.rank0.jsonl");
    std::fs::write(&path, format!("not json\n{}[1]\n", records_line("fr-count", 1, 0))).unwrap();
    let offsets = Arc::new(Memory::default());
    let first = Arc::new(StandIn::default());
    let mut f = follower(dir.path(), "fr-count", first.clone(), offsets.clone(), 500, None);
    catch_up(&mut f).await;
    let key = f.key.clone();
    assert!(first.events().contains(&Event::Counted(key.clone(), 2, 0)));
    let again = Arc::new(StandIn::default());
    let mut g = follower(dir.path(), "fr-count", again.clone(), offsets, 500, None);
    g.pass().await.unwrap();
    assert_eq!(again.events().first(), Some(&Event::Counted(key, 2, 0)));
}

/// A sink that hands everything to the real ingest and keeps what each beat's call returned.
struct Recording {
    inner: Fr4Sink,
    beats: Mutex<Vec<Result<bool, String>>>,
}

impl FolderSink for Recording {
    type Rows = tensorquill_server::folder::to_ingest_fr4::Fr4Rows;

    async fn rows(&self, key: &RankKey) -> Result<Self::Rows, SinkError> {
        self.inner.rows(key).await
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        let result = self.inner.beat(key, bytes).await;
        self.beats.lock().unwrap().push(result.clone());
        result
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// A resumed job's file (attempt 1's rows, then attempt 2's) with a beat file naming attempt 2 from the start:
/// the beat goes through ingest's heartbeat action once the rows are read, and the attempts keep the file's order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_beat_through_ingest_keeps_the_file_s_attempt_order() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-beat.rank0.jsonl");
    let text: String = (0..3)
        .map(|step| records_line("fr-beat", 1, step))
        .chain((0..3).map(|step| records_line("fr-beat", 2, step)))
        .collect();
    std::fs::write(&path, text).unwrap();
    beat_file(&path, 2, 1, json!({}));
    let ingest = ingest_on(&store, 500);
    let sink = Arc::new(Recording {
        inner: Fr4Sink::new(ingest.clone()),
        beats: Mutex::new(Vec::new()),
    });
    let mut f = follower(
        &records,
        "fr-beat",
        sink.clone(),
        Arc::new(OffsetStore::local(&store).unwrap()),
        2,
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    f.pass().await.unwrap();
    // The first look is a heartbeat through ingest; a look at the same beat is none.
    let beats = sink.beats.lock().unwrap().clone();
    assert_eq!(beats[0], Ok(true));
    assert!(beats.len() == 1, "a look at the same beat is not handed on: {beats:?}");
    end_marker(&path, "closed", size(&path));
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
    let storage = Storage::new(Arc::new(objects), "".into());
    let order = storage.read_attempts("fr-beat", 0).await.unwrap().unwrap();
    assert_eq!(order.attempts(), vec![1, 2]);
    assert_eq!(stored(&store, "fr-beat").len(), 6);
}

// --- The end, the beats and the liveness handed on ----------------------------------------------------------

#[tokio::test]
async fn the_end_is_said_once_and_the_rows_close_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..3);
    let sink = Arc::new(StandIn::default());
    let mut f = follower(
        dir.path(),
        "fr-end",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    let key = f.key.clone();
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert!(
        !sink.events().iter().any(|e| matches!(e, Event::Close(_))),
        "no close before the folder says the end"
    );
    assert!(
        !sink.events().iter().any(|e| matches!(e, Event::End(..))),
        "no end said while there is none to say"
    );
    stop_notice(&path, size(&path));
    end_marker(&path, "closed", size(&path));
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let stopped = json!({"state": "capture_stopped", "reason": "sink_error", "step": 7});
    let events = sink.events();
    let said = events
        .iter()
        .position(|e| *e == Event::End(key.clone(), Some(stopped.clone()), Some(1)))
        .unwrap();
    let closed = events.iter().position(|e| *e == Event::Close(key.clone())).unwrap();
    assert!(said < closed, "the end is said before the rows close");
    assert!(sink.batches().iter().all(|m| m["end_version"] == 1));
    assert!(!f.has_stream());
    // A later look with nothing new says nothing: the end once, the rows closed once.
    let before = sink.events().len();
    assert_eq!(f.pass().await.unwrap(), Step::Ended);
    assert_eq!(sink.events().len(), before);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::End(..))).count(), 1);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Close(_))).count(), 1);
    // A new session appends: no end, followed again on new rows.
    append(&path, &records_line("fr-end", 2, 0));
    catch_up(&mut f).await;
    assert!(f.has_stream());
    assert!(sink.events().contains(&Event::End(key.clone(), None, None)));
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count(), 2);
    assert_eq!(*sink.steps().last().unwrap(), 0);
    // An end marker of an exception, then removed by a new session that has written nothing yet: none again.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..1);
    end_marker(&path, "raised", size(&path));
    let sink = Arc::new(StandIn::default());
    let mut f = follower(
        dir.path(),
        "fr-end",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    let raised = json!({"state": "closed", "outcome": "raised", "exception": "RuntimeError"});
    assert!(sink.events().contains(&Event::End(key.clone(), Some(raised), Some(1))));
    std::fs::remove_file(dir.path().join("fr-end.rank0.end.json")).unwrap();
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(
        sink.events().iter().rev().find(|e| matches!(e, Event::End(..))),
        Some(&Event::End(key, None, None))
    );
}

#[tokio::test]
async fn beats_are_looked_at_once_the_backlog_is_read_and_liveness_said_when_it_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    write_records(&path, "fr-end", 0..4);
    beat_file(&path, 1, 1, json!({}));
    let sink = Arc::new(StandIn::default());
    let mut f = follower(dir.path(), "fr-end", sink.clone(), Arc::new(Memory::default()), 1, None);
    let key = f.key.clone();
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    assert!(
        sink.beats().is_empty(),
        "no look at the beat before the backlog is read"
    );
    f.look_now().await;
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    assert!(
        sink.beats().is_empty(),
        "no look at the beat before the backlog is read"
    );
    assert!(
        sink.events().contains(&Event::Liveness(key.clone(), None)),
        "liveness is said from the first look"
    );
    catch_up(&mut f).await;
    let events = sink.events();
    let last_batch = events.iter().rposition(|e| matches!(e, Event::Batch { .. })).unwrap();
    let first_beat = events.iter().position(|e| matches!(e, Event::Beat(..))).unwrap();
    assert!(first_beat > last_batch);
    assert_eq!(sink.beats()[0]["beat"], 1);
    assert!(events.contains(&Event::Liveness(key.clone(), None)));
    // A look at every pass (the sink tells a beat from a look that saw none).
    let looks = sink.beats().len();
    beat_file(&path, 1, 2, json!({}));
    catch_up(&mut f).await;
    assert_eq!(sink.beats().len(), looks + 1);
    assert_eq!(sink.beats().last().unwrap()["beat"], 2);
    // The beat file goes: liveness not checked, said once.
    std::fs::remove_file(dir.path().join("fr-end.rank0.beat.json")).unwrap();
    catch_up(&mut f).await;
    catch_up(&mut f).await;
    let said: Vec<_> = sink
        .events()
        .into_iter()
        .filter(|e| matches!(e, Event::Liveness(..)))
        .collect();
    assert_eq!(said.len(), 2, "{said:?}");
    assert!(matches!(&said[1], Event::Liveness(_, Some(why)) if why.contains("no beat file")));
    assert_eq!(sink.beats().len(), looks + 1, "no beat file, no look handed on");
    // On a network filesystem no beat is handed on.
    let sink = Arc::new(StandIn::default());
    beat_file(&path, 1, 3, json!({}));
    let network = folder_not_checked(FsKind::Network);
    let mut g = follower(
        dir.path(),
        "fr-end",
        sink.clone(),
        Arc::new(Memory::default()),
        500,
        network,
    );
    catch_up(&mut g).await;
    assert!(sink.beats().is_empty());
    assert!(sink
        .events()
        .iter()
        .any(|e| matches!(e, Event::Liveness(_, Some(why)) if why.contains("network"))));
}

// --- The listing and the reader as a whole -------------------------------------------------------------------

#[test]
fn the_listing_reads_ranks_and_lists_what_it_does_not_read() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "r.rank0.jsonl",
        "r.rank1.jsonl",
        "r.rank1.4242.jsonl",
        "r.rank100000.jsonl",
        "r.rank99999.jsonl",
        "r r.rank0.jsonl",
        "r.rank0.end.json",
        "r.rank0.beat.json",
        "r.run.json",
        "notes.txt",
    ] {
        std::fs::write(dir.path().join(name), b"").unwrap();
    }
    std::fs::create_dir_all(dir.path().join("below")).unwrap();
    std::fs::write(dir.path().join("below/r.rank5.jsonl"), b"").unwrap();
    std::fs::create_dir_all(dir.path().join("d.rank7.jsonl")).unwrap();
    let listing = list(dir.path()).unwrap();
    let ranks: Vec<(String, i32)> = listing.ranks.keys().map(|k| (k.run_id.clone(), k.rank)).collect();
    assert_eq!(ranks, vec![("r".into(), 0), ("r".into(), 1), ("r".into(), 99999)]);
    assert_eq!(
        listing.writers.values().collect::<Vec<_>>(),
        vec![&vec!["r.rank1.4242.jsonl".to_string()]]
    );
    let listed: BTreeSet<&str> = listing.listed.iter().map(|l| l.file.as_str()).collect();
    assert_eq!(
        listed,
        BTreeSet::from([
            "d.rank7.jsonl",
            "r r.rank0.jsonl",
            "r.rank1.4242.jsonl",
            "r.rank100000.jsonl"
        ])
    );
}

/// The folder's own modification time (a file made and removed in it changes it) and each entry's name, size and
/// time.
fn listing_of(folder: &Path) -> (std::time::SystemTime, Vec<(String, u64, std::time::SystemTime)>) {
    (
        std::fs::metadata(folder).unwrap().modified().unwrap(),
        entries_of(folder),
    )
}

fn entries_of(folder: &Path) -> Vec<(String, u64, std::time::SystemTime)> {
    let mut found: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            let m = e.metadata().unwrap();
            (
                e.file_name().to_string_lossy().into_owned(),
                m.len(),
                m.modified().unwrap(),
            )
        })
        .collect();
    found.sort();
    found
}

/// The reader over the real ingest: every rank stored, a second writer never, and the folder of records the
/// same, name by name, size and time, before and after (section 1.1).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_folder_of_records_is_never_written_into() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    for rank in 0..3 {
        let text: String = (0..20)
            .map(|step| records_line("fr-untouched", 1, step).replace("\"rank\":0", &format!("\"rank\":{rank}")))
            .collect();
        std::fs::write(records.join(format!("fr-untouched.rank{rank}.jsonl")), text).unwrap();
    }
    write_records(&records.join("fr-untouched.rank1.4242.jsonl"), "fr-untouched", 100..110);
    let first = records.join("fr-untouched.rank0.jsonl");
    end_marker(&first, "closed", size(&first));
    beat_file(&records.join("fr-untouched.rank1.jsonl"), 1, 1, json!({}));
    std::fs::write(
        records.join("fr-untouched.run.json"),
        json!({"run_id": "fr-untouched", "project": "p"}).to_string(),
    )
    .unwrap();
    let before = listing_of(&records);
    let ingest = ingest_on(&store, 10);
    let flusher = ingest.spawn_flusher();
    let progress = Progress::default();
    let mut config = FolderConfig::new(&records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(4);
    config.filesystem = Some(FsKind::Local);
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let reader = tokio::spawn(run(
        config,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(&store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    let all_stored = |progress: &Progress| {
        let snapshot = progress.snapshot();
        snapshot.ranks.len() == 3
            && snapshot
                .ranks
                .iter()
                .all(|r| r.bytes_stored == r.bytes_present && r.caught_up)
    };
    while !(stored(&store, "fr-untouched").len() == 60 && all_stored(&progress)) && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    stop.send(()).unwrap();
    let left = reader.await.unwrap().unwrap();
    ingest.stop([flusher]).await.unwrap();
    drop(left);
    let rows = stored(&store, "fr-untouched");
    assert_eq!(
        rows.len(),
        60,
        "every step of the three ranks, none of the second writer's"
    );
    assert!(rows.iter().all(|(_, step)| *step < 20));
    assert_eq!(listing_of(&records), before);
    let snapshot = progress.snapshot();
    assert!(snapshot.listings >= 1);
    assert_eq!(snapshot.ranks.len(), 3);
    assert!(snapshot
        .ranks
        .iter()
        .all(|r| r.bytes_stored == r.bytes_present && r.caught_up));
    assert!(snapshot.ranks[0].ended.is_some());
    assert_eq!(snapshot.listed.len(), 1);
    assert!(
        store.join("runs/fr-untouched/run.json").is_file(),
        "rank 0's stream carried the manifest"
    );
    for rank in 0..3 {
        assert!(store
            .join(format!("folder/fr-untouched.rank{rank}.jsonl.json"))
            .is_file());
    }
}

// --- Section 10: a server stopped and started again during a run (F4) ----------------------------------------

fn ingest_on(store: &Path, flush_steps: usize) -> Arc<Ingest> {
    std::fs::create_dir_all(store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(store).unwrap();
    Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_steps,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        },
    )
}

/// Every stored (attempt, step) of the run, step parts and scalars objects.
fn stored(store: &Path, run_id: &str) -> Vec<(i64, i64)> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                found.push(path);
            }
        }
    }
    let mut parts = Vec::new();
    walk(&store.join("runs").join(run_id), &mut parts);
    let mut rows = Vec::new();
    for part in parts {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&part).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let column = |name: &str| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone()
            };
            let (attempts, steps) = (column("attempt"), column("step"));
            rows.extend((0..batch.num_rows()).map(|row| (attempts.value(row), steps.value(row))));
        }
    }
    rows.sort();
    rows
}

fn restart_lines(case: &Value) -> Vec<(i64, i64)> {
    match case.get("attempts") {
        Some(attempts) => attempts
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|a| {
                let a: Vec<i64> = a.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                (a[1]..a[2]).map(move |step| (a[0], step))
            })
            .collect(),
        None => (0..case["lines"].as_i64().unwrap()).map(|step| (1, step)).collect(),
    }
}

fn text_of(run_id: &str, lines: &[(i64, i64)]) -> String {
    lines
        .iter()
        .map(|(attempt, step)| records_line(run_id, *attempt, *step))
        .collect()
}

/// The first server reads `after_lines` lines one batch each, stores `parts` parts of `flush` lines, writes the
/// offset of `offset_parts` of them, and is killed; lines may be written while it is down; a second server reads
/// from the saved offset to the end. With `offset_first`, the first server's offset is written as if it moved
/// when the lines were sent (the wrong order). Returns what is stored and what was lost.
/// Stored rows as (attempt, step).
type Rows = Vec<(i64, i64)>;

fn restart(case: &Value, offset_first: bool) -> (Rows, Rows) {
    let run_id = "fr-restart";
    let lines = restart_lines(case);
    let flush = case["flush"].as_u64().unwrap() as usize;
    let kill = &case["kill"];
    let (after, parts, offset_parts) = (
        kill["after_lines"].as_u64().unwrap() as usize,
        kill["parts"].as_u64().unwrap() as usize,
        kill["offset_parts"].as_u64().unwrap() as usize,
    );
    let down = case
        .get("written_while_down")
        .map_or(0, |n| n.as_u64().unwrap() as usize);
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join(format!("{run_id}.rank0.jsonl"));
    std::fs::write(&path, text_of(run_id, &lines[..lines.len() - down])).unwrap();

    let first = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let held = first.block_on(async {
        let ingest = ingest_on(&store, flush);
        let offsets = Arc::new(Checked {
            inner: OffsetStore::local(&store).unwrap(),
            store: store.clone(),
            run_id: run_id.to_string(),
            text: text_of(run_id, &lines),
            writes: AtomicUsize::new(0),
            alive: offset_parts,
            past: AtomicUsize::new(0),
        });
        let mut f = follower(
            &records,
            run_id,
            Arc::new(Fr4Sink::new(ingest.clone())),
            offsets.clone(),
            1,
            None,
        );
        for _ in 0..after {
            assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
        }
        // Every part stored is acknowledged, however slow the machine: the stored rows stop changing and the
        // offset acknowledged is theirs.
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut seen = (usize::MAX, None);
        loop {
            f.settle(Duration::from_millis(100)).await;
            assert_eq!(
                offsets.past.load(Ordering::SeqCst),
                0,
                "an offset was written past what was stored"
            );
            let rows = stored(&store, run_id).len();
            let acknowledged = f.stored_offset().unwrap_or(0);
            let now = (rows, Some(acknowledged));
            let enough = rows
                >= if case.get("attempts").is_none() {
                    parts * flush
                } else {
                    1
                };
            if enough && now == seen && acknowledged == text_of(run_id, &lines[..rows]).len() as u64 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the parts were not stored and acknowledged within 30 s: {rows} rows, offset {acknowledged}"
            );
            seen = now;
        }
        assert_eq!(
            offsets.past.load(Ordering::SeqCst),
            0,
            "an offset was written past what was stored"
        );
        if offset_first {
            let offset = f.read_to();
            let print = read_fingerprint(&path, offset).unwrap().unwrap().identity();
            offsets
                .inner
                .write(&Saved {
                    version: OFFSET_VERSION,
                    records_file: f.file_name().to_string(),
                    offset,
                    head: print.head,
                    tail: print.tail,
                    lines_skipped: 0,
                    lines_left_out: 0,
                })
                .await
                .unwrap();
        }
        (f, ingest)
    });
    // The kill: no task of the first server runs again, so nothing it held unstored is stored.
    first.shutdown_background();
    // Never dropped: dropping its stream would end the stream's input, which a killed process never does.
    std::mem::forget(held);
    let stored_at_kill = stored(&store, run_id);
    let one_attempt = case.get("attempts").is_none();
    if one_attempt {
        assert_eq!(stored_at_kill.len(), parts * flush);
    }
    // What is stored is the file's first lines, in order.
    assert_eq!(stored_at_kill, {
        let mut first = lines[..stored_at_kill.len()].to_vec();
        first.sort();
        first
    });
    if !offset_first {
        // F4: the saved offset is never past what is stored.
        let saved = futures::executor::block_on(
            OffsetStore::local(&store)
                .unwrap()
                .read(&format!("{run_id}.rank0.jsonl")),
        )
        .unwrap();
        let saved_lines = saved.map_or(0, |s| {
            text_of(run_id, &lines).as_bytes()[..s.offset as usize]
                .iter()
                .filter(|b| **b == b'\n')
                .count()
        });
        assert!(saved_lines <= offset_parts * flush);
        assert!(saved_lines <= stored_at_kill.len());
    }
    append(&path, &text_of(run_id, &lines[lines.len() - down..]));

    let second = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    second.block_on(async {
        let ingest = ingest_on(&store, flush);
        let mut f = follower(
            &records,
            run_id,
            Arc::new(Fr4Sink::new(ingest.clone())),
            Arc::new(OffsetStore::local(&store).unwrap()),
            500,
            None,
        );
        catch_up(&mut f).await;
        // The job closes: the stream's end stores what the server holds.
        end_marker(&path, "closed", size(&path));
        assert_eq!(catch_up(&mut f).await, Step::Ended);
    });
    let rows = stored(&store, run_id);
    let set: BTreeSet<(i64, i64)> = rows.iter().copied().collect();
    let lost = lines.iter().copied().filter(|line| !set.contains(line)).collect();
    (rows, lost)
}

#[test]
fn each_restart_case_stores_each_step_once_and_loses_none() {
    let cases = of_kind("restart");
    assert_eq!(cases.len(), 5);
    // Every case is run, and every one that fails is named.
    let mut failed = Vec::new();
    for case in cases {
        let ran = std::panic::catch_unwind(|| {
            let (rows, lost) = restart(&case, false);
            let unique: BTreeSet<_> = rows.iter().collect();
            assert_eq!(unique.len(), rows.len(), "a step stored twice");
            assert!(lost.is_empty(), "lost {lost:?}");
            assert_eq!(rows.len(), restart_lines(&case).len());
        });
        if ran.is_err() {
            failed.push(case["name"].as_str().unwrap().to_string());
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

#[test]
fn an_offset_written_before_its_part_would_lose_steps() {
    let case = named("restart_after_a_part_before_its_offset");
    let (_, lost) = restart(&case, true);
    assert_eq!(lost, (10..15).map(|step| (1, step)).collect::<Vec<_>>());
}

// --- Section 8: the first open, measured (run by hand, in release) ------------------------------------------

/// The first open of a folder at the library level (F1, section 8), measured by hand: the reader over the real
/// ingest with its defaults (the 10 s timed flush, the detectors on). The lines are a recorded capture's
/// (`FR2_CAPTURE`, a records file), each given the folder's run ID, its rank and a step of its own, repeated until
/// each rank's file holds `FR2_MB` megabytes; `FR2_RANKS` ranks. Prints the time to the first listing (what the
/// read API can show first), to the first offset stored, to every line read and to every rank stored, and the MB of
/// lines a second read, over all and a worker. Fails past `FR2_DEADLINE` seconds (600). Run with
/// `cargo test --release --test lane_fr2_folder_test first_open_measured -- --ignored --nocapture`.
#[test]
#[ignore]
fn first_open_measured() {
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (ranks, megabytes, deadline) = (
        number("FR2_RANKS", 8),
        number("FR2_MB", 64),
        number("FR2_DEADLINE", 600),
    );
    let capture = std::env::var("FR2_CAPTURE").expect("FR2_CAPTURE names a recorded capture's records file");
    let source: Vec<serde_json::Map<String, Value>> = std::fs::read_to_string(&capture)
        .unwrap()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter_map(|value| match value {
            Value::Object(object) if object.get("step").is_some() && object.get("record").is_none() => Some(object),
            _ => None,
        })
        .collect();
    assert!(!source.is_empty(), "no step record in {capture}");
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::create_dir_all(&store).unwrap();
    let mut total = 0u64;
    let mut steps_each = 0usize;
    for rank in 0..ranks {
        let path = records.join(format!("fr-open.rank{rank}.jsonl"));
        let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let (mut written, mut step) = (0usize, 0i64);
        while written < megabytes * 1024 * 1024 {
            let mut record = source[step as usize % source.len()].clone();
            record.insert("run_id".into(), json!("fr-open"));
            record.insert("rank".into(), json!(rank));
            record.insert("step".into(), json!(step));
            let line = serde_json::to_string(&record).unwrap() + "\n";
            file.write_all(line.as_bytes()).unwrap();
            written += line.len();
            step += 1;
        }
        total += written as u64;
        steps_each = step as usize;
    }
    let line_bytes = total as f64 / (steps_each * ranks) as f64;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let cores = tensorquill_server::folder::cores_available();
    let workers_used = workers(cores, ranks);
    let (listed, first, read, all) = runtime.block_on(async {
        let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
        let ingest = Ingest::new(Storage::new(Arc::new(objects), "".into()), IngestConfig::default());
        let flusher = ingest.spawn_flusher();
        let config = FolderConfig {
            filesystem: Some(FsKind::Local),
            ..FolderConfig::new(&records)
        };
        let progress = Progress::default();
        let started = std::time::Instant::now();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let reader = tokio::spawn(run(
            config,
            Arc::new(Fr4Sink::new(ingest.clone())),
            Arc::new(OffsetStore::local(&store).unwrap()),
            progress.clone(),
            async {
                let _ = stopped.await;
            },
        ));
        let (mut listed, mut first, mut read) = (None, None, None);
        loop {
            let snapshot = progress.snapshot();
            if listed.is_none() && snapshot.listings > 0 {
                listed = Some(started.elapsed());
            }
            if first.is_none() && snapshot.ranks.iter().any(|r| r.bytes_stored > 0) {
                first = Some(started.elapsed());
            }
            let full = snapshot.ranks.len() == ranks && snapshot.ranks.iter().all(|r| r.bytes_present > 0);
            if read.is_none() && full && snapshot.ranks.iter().all(|r| r.bytes_read == r.bytes_present) {
                read = Some(started.elapsed());
            }
            if full && snapshot.ranks.iter().all(|r| r.bytes_stored == r.bytes_present) {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(deadline as u64),
                "not stored within {deadline} s"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let all = started.elapsed();
        stop.send(()).unwrap();
        drop(reader.await.unwrap().unwrap());
        ingest.stop([flusher]).await.unwrap();
        (listed.unwrap(), first.unwrap(), read.unwrap(), all)
    });
    let mb = total as f64 / 1e6;
    println!(
        "first open: {ranks} ranks of {megabytes} MiB of {capture}'s lines ({steps_each} lines a rank of {line_bytes:.0} \
         bytes on average, {mb:.0} MB in all), {cores} cores, {workers_used} workers, detectors on, 10 s timed flush: \
         listed in {listed:?}, first offset stored in {first:?}, every line read in {:.2} s ({:.0} MB/s, {:.0} MB/s a \
         worker), every rank stored in {:.2} s",
        read.as_secs_f64(),
        mb / read.as_secs_f64(),
        mb / read.as_secs_f64() / workers_used as f64,
        all.as_secs_f64()
    );
}

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

/// An ingest that stores a part every 100 ms (the timed flush), so the reader's offsets move promptly.
fn ingest_live(store: &Path) -> Arc<Ingest> {
    std::fs::create_dir_all(store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(store).unwrap();
    Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_interval: Duration::from_millis(100),
            ..IngestConfig::default()
        },
    )
}

/// The reader over a sink, running until stopped.
struct Reader {
    progress: Progress,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<Result<tensorquill_server::folder::Stopped<Fr4Sink>, String>>,
}

fn quick_config(records: &Path) -> FolderConfig {
    let mut config = FolderConfig::new(records);
    config.list_interval = Duration::from_millis(50);
    config.poll_interval = Duration::from_millis(50);
    config.cores = Some(4);
    config.filesystem = Some(FsKind::Local);
    config
}

fn start_reader(config: FolderConfig, ingest: &Arc<Ingest>, store: &Path) -> Reader {
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        config,
        Arc::new(Fr4Sink::new(ingest.clone())),
        Arc::new(OffsetStore::local(store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    Reader {
        progress,
        stop: Some(stop),
        task,
    }
}

impl Reader {
    /// Stops the reader; how long it took to return (none past `within`).
    async fn stop(mut self, within: Duration) -> Option<Duration> {
        let started = std::time::Instant::now();
        let _ = self.stop.take().unwrap().send(());
        match tokio::time::timeout(within, &mut self.task).await {
            Ok(done) => {
                drop(done.unwrap().unwrap());
                Some(started.elapsed())
            }
            Err(_) => {
                self.task.abort();
                None
            }
        }
    }

    fn caught_up(&self, ranks: usize) -> bool {
        let snapshot = self.progress.snapshot();
        snapshot.ranks.len() == ranks
            && snapshot
                .ranks
                .iter()
                .all(|r| r.present && r.caught_up && r.bytes_stored == r.bytes_present)
    }
}

async fn wait_for(what: &str, within: Duration, mut condition: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + within;
    while !condition() {
        assert!(std::time::Instant::now() < deadline, "not within {within:?}: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn line_of(run_id: &str, rank: i32, attempt: i64, step: i64) -> String {
    format!(
        "{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":{rank},\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"grad_norm\":0.25}}\n"
    )
}

/// Review finding 1 (F4): the file moved away, rewritten in place with a new session's steps (the same inode,
/// larger), and moved back between two looks. Every step of the new attempt is stored once, also after a
/// restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_file_swapped_under_its_name_loses_no_step() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-swap.rank0.jsonl");
    std::fs::write(&path, (0..10).map(|s| line_of("fr-swap", 0, 1, s)).collect::<String>()).unwrap();
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    wait_for("the first session stored", Duration::from_secs(20), || {
        reader.caught_up(1)
    })
    .await;
    let moved = records.join("away.tmp");
    std::fs::rename(&path, &moved).unwrap();
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&moved)
            .unwrap();
        let text: String = (100..130).map(|s| line_of("fr-swap", 0, 2, s)).collect();
        file.write_all(text.as_bytes()).unwrap();
    }
    std::fs::rename(&moved, &path).unwrap();
    wait_for("the second session read", Duration::from_secs(20), || {
        reader.caught_up(1) && reader.progress.snapshot().ranks[0].bytes_present == size(&path)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    reader.stop(Duration::from_secs(5)).await.unwrap();
    ingest.stop([flusher]).await.unwrap();
    // A restart reads what the offset object says, and stores nothing twice.
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    wait_for("the restart caught up", Duration::from_secs(20), || reader.caught_up(1)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    reader.stop(Duration::from_secs(5)).await.unwrap();
    ingest.stop([flusher]).await.unwrap();
    let rows = stored(&store, "fr-swap");
    let second: Vec<i64> = rows.iter().filter(|(a, _)| *a == 2).map(|(_, s)| *s).collect();
    assert_eq!(second, (100..130).collect::<Vec<_>>(), "every step of attempt 2, once");
    let first: Vec<i64> = rows.iter().filter(|(a, _)| *a == 1).map(|(_, s)| *s).collect();
    assert_eq!(first, (0..10).collect::<Vec<_>>());
}

/// Review finding 2: one line naming another rank, among good lines. It is left out and counted, and every
/// good line is stored.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_line_of_another_rank_is_left_out_and_counted() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-other.rank0.jsonl");
    let mut text: String = (0..10).map(|s| line_of("fr-other", 0, 1, s)).collect();
    text.push_str(&line_of("fr-other", 3, 1, 10));
    text.extend((11..1200).map(|s| line_of("fr-other", 0, 1, s)));
    std::fs::write(&path, text).unwrap();
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    let wait = wait_for("every good line stored", Duration::from_secs(20), || {
        stored(&store, "fr-other").len() == 1199 && reader.caught_up(1)
    });
    let waited = std::panic::AssertUnwindSafe(wait).catch_unwind().await;
    let snapshot = reader.progress.snapshot();
    reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    assert!(waited.is_ok(), "stored {} of 1199", stored(&store, "fr-other").len());
    assert_eq!(snapshot.ranks[0].lines_left_out, 1);
    let saved = OffsetStore::local(&store)
        .unwrap()
        .read("fr-other.rank0.jsonl")
        .await
        .unwrap()
        .unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
}

/// Review finding 3: a FIFO where the beat file goes never holds the rank's rows, and the reader stops within
/// 2 s whatever is hung.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_hung_beat_file_holds_neither_the_rows_nor_the_stop() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::write(
        records.join("fr-fifo.rank0.jsonl"),
        (0..5).map(|s| line_of("fr-fifo", 0, 1, s)).collect::<String>(),
    )
    .unwrap();
    let fifo = std::ffi::CString::new(records.join("fr-fifo.rank0.beat.json").to_str().unwrap()).unwrap();
    // SAFETY: a NUL-terminated path that outlives the call.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    let stored_in_time = std::panic::AssertUnwindSafe(wait_for("the rows stored", Duration::from_secs(10), || {
        stored(&store, "fr-fifo").len() == 5
    }))
    .catch_unwind()
    .await
    .is_ok();
    let took = reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    // A writer opened and closed lets a read blocked on the FIFO end, so the runtime can shut down.
    let path = records.join("fr-fifo.rank0.beat.json");
    // A detached thread: if no read is blocked on the FIFO, its own open waits, and the process's exit ends it.
    std::thread::spawn(move || drop(std::fs::OpenOptions::new().write(true).open(&path)));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(stored_in_time, "the rows waited for the beat file");
    assert!(
        took.is_some_and(|took| took < Duration::from_secs(2)),
        "stop took {took:?}"
    );
}

/// Review finding 5: the read-ahead is one budget over every rank. With ingest storing nothing, what is read and
/// not acknowledged over 8 ranks stays within it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_the_read_ahead_is_one_budget_over_every_rank() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let pad = "x".repeat(1000);
    for rank in 0..8 {
        let text: String = (0..4000)
            .map(|s| line_of("fr-budget", rank, 1, s).replace("\"ts\"", &format!("\"note\":\"{pad}\",\"ts\"")))
            .collect();
        std::fs::write(records.join(format!("fr-budget.rank{rank}.jsonl")), text).unwrap();
    }
    std::fs::create_dir_all(&store).unwrap();
    let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
    let ingest = Ingest::new(
        Storage::new(Arc::new(objects), "".into()),
        IngestConfig {
            flush_steps: usize::MAX,
            flush_interval: Duration::from_secs(3600),
            ..IngestConfig::default()
        },
    );
    let mut config = quick_config(&records);
    config.batch_bytes = 256 * 1024;
    config.max_unacked_bytes = 1024 * 1024;
    let reader = start_reader(config, &ingest, &store);
    tokio::time::sleep(Duration::from_secs(2)).await;
    let snapshot = reader.progress.snapshot();
    reader.stop(Duration::from_secs(5)).await;
    let held: u64 = snapshot.ranks.iter().map(|r| r.bytes_read - r.bytes_stored).sum();
    assert!(
        snapshot.ranks.iter().filter(|r| r.bytes_read > 0).count() >= 2,
        "{snapshot:?}"
    );
    assert!(
        held <= 1024 * 1024 + 256 * 1024,
        "{held} bytes read and not stored over every rank"
    );
}

/// Review finding 6: a beat file this server cannot read (another version) is no beat file for liveness: the
/// rank reads not checked, so the stall kinds say why, until one is read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_beat_file_that_gives_no_beat_is_not_checked() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-badbeat.rank0.jsonl");
    std::fs::write(
        &path,
        (0..5).map(|s| line_of("fr-badbeat", 0, 1, s)).collect::<String>(),
    )
    .unwrap();
    beat_file(&path, 1, 1, json!({"version": 2}));
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    wait_for("caught up", Duration::from_secs(20), || reader.caught_up(1)).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let liveness = |ingest: &Arc<Ingest>| ingest.watchdog_statuses()["fr-badbeat"]["ranks"][0]["liveness"].clone();
    let refused = liveness(&ingest);
    beat_file(&path, 1, 2, json!({}));
    tokio::time::sleep(Duration::from_millis(400)).await;
    let read = liveness(&ingest);
    reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    assert_eq!(refused, json!("not_checked"));
    assert_eq!(read, Value::Null, "judged once a beat is read");
}

/// Review finding 9: a rank written with leading zeros is read under its own file name, as Python's int() reads
/// it (rank 7); a symbolic link that loops is listed with a reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_rank_with_leading_zeros_is_read_and_a_loop_is_listed() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    std::fs::write(
        records.join("fr-zero.rank007.jsonl"),
        (0..5).map(|s| line_of("fr-zero", 7, 1, s)).collect::<String>(),
    )
    .unwrap();
    std::os::unix::fs::symlink(records.join("fr-loop.rank0.jsonl"), records.join("fr-loop.rank0.jsonl")).unwrap();
    let listing = list(&records).unwrap();
    assert!(
        listing.listed.iter().any(|l| l.file == "fr-loop.rank0.jsonl"),
        "{:?}",
        listing.listed
    );
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let reader = start_reader(quick_config(&records), &ingest, &store);
    let read = std::panic::AssertUnwindSafe(wait_for("rank 7 stored", Duration::from_secs(10), || {
        stored(&store, "fr-zero").len() == 5
    }))
    .catch_unwind()
    .await
    .is_ok();
    reader.stop(Duration::from_secs(5)).await;
    ingest.stop([flusher]).await.unwrap();
    assert!(read);
}

/// A sink over FR-4's that counts the calls the reader makes.
struct Counting {
    inner: Fr4Sink,
    calls: Mutex<BTreeMap<&'static str, usize>>,
}

impl Counting {
    fn count(&self, what: &'static str) {
        *self.calls.lock().unwrap().entry(what).or_default() += 1;
    }
}

impl FolderSink for Counting {
    type Rows = tensorquill_server::folder::to_ingest_fr4::Fr4Rows;

    async fn rows(&self, key: &RankKey) -> Result<Self::Rows, SinkError> {
        self.count("rows");
        self.inner.rows(key).await
    }

    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.count("beat");
        self.inner.beat(key, bytes).await
    }

    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.count("end");
        self.inner.end(key, end, attempt).await
    }

    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.count("liveness");
        self.inner.liveness(key, not_checked).await
    }

    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.count("lines");
        self.inner.lines_counted(key, skipped, left_out).await
    }

    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// Review finding 7: a rank whose files do not change is quiet: no beat, end, lines or liveness call while
/// nothing changed since the last.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_rank_whose_files_do_not_change_is_quiet() {
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-quiet.rank0.jsonl");
    std::fs::write(&path, (0..5).map(|s| line_of("fr-quiet", 0, 1, s)).collect::<String>()).unwrap();
    beat_file(&path, 1, 1, json!({}));
    end_marker(&path, "closed", size(&path));
    let ingest = ingest_live(&store);
    let flusher = ingest.spawn_flusher();
    let sink = Arc::new(Counting {
        inner: Fr4Sink::new(ingest.clone()),
        calls: Mutex::new(BTreeMap::new()),
    });
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(run(
        quick_config(&records),
        sink.clone(),
        Arc::new(OffsetStore::local(&store).unwrap()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    wait_for("ended", Duration::from_secs(20), || {
        progress.snapshot().ranks.first().is_some_and(|r| r.ended.is_some())
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let before = sink.calls.lock().unwrap().clone();
    tokio::time::sleep(Duration::from_secs(1)).await;
    let after = sink.calls.lock().unwrap().clone();
    stop.send(()).unwrap();
    drop(task.await.unwrap().unwrap());
    ingest.stop([flusher]).await.unwrap();
    assert_eq!(before, after, "calls made while nothing changed");
}

/// Review finding 7: a panic inside the sink's put does not end the rank's follower: it is said, and the rank is
/// followed again after a pause.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r2_a_panic_in_a_put_does_not_end_the_rank() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("fr-panic.rank0.jsonl"),
        (0..5).map(|s| line_of("fr-panic", 0, 1, s)).collect::<String>(),
    )
    .unwrap();
    let sink = Arc::new(StandIn::default());
    sink.panic_once.store(true, Ordering::SeqCst);
    let progress = Progress::default();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let mut config = quick_config(dir.path());
    config.poll_interval = Duration::from_millis(20);
    let task = tokio::spawn(run(
        config,
        sink.clone(),
        Arc::new(Memory::default()),
        progress.clone(),
        async {
            let _ = stopped.await;
        },
    ));
    let followed = std::panic::AssertUnwindSafe(wait_for("followed again", Duration::from_secs(10), || {
        sink.steps().len() >= 5
    }))
    .catch_unwind()
    .await
    .is_ok();
    stop.send(()).unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
    assert!(followed, "steps sent: {:?}", sink.steps());
}

/// The never-written check sees a file made and removed in the records folder, by the folder's own time.
#[test]
fn the_folder_listing_sees_a_file_made_and_removed() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("r.rank0.jsonl"), b"").unwrap();
    let before = listing_of(dir.path());
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(dir.path().join("scratch"), b"x").unwrap();
    std::fs::remove_file(dir.path().join("scratch")).unwrap();
    assert_ne!(listing_of(dir.path()), before);
}

/// Review finding 4: a last line with no newline is searched once, and a look with nothing new reads nothing; a
/// line longer than the cap is left out and counted once its newline comes, and never held.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r2_a_torn_tail_is_searched_once_and_a_line_past_the_cap_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-tail.rank0.jsonl");
    write_records(&path, "fr-tail", 0..3);
    {
        let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
        let block = vec![b'x'; 1024 * 1024];
        for _ in 0..128 {
            file.write_all(&block).unwrap();
        }
    }
    let sink = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let mut config = read_config(500);
    config.max_line_bytes = 8 * 1024 * 1024;
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-tail".into(),
            rank: 0,
        },
        records_name("fr-tail.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        config,
        progress.clone(),
        None,
    );
    assert_eq!(catch_up(&mut f).await, Step::CaughtUp);
    assert_eq!(sink.steps(), vec![0, 1, 2]);
    assert!(progress.snapshot().ranks[0]
        .problem
        .as_deref()
        .is_some_and(|p| p.contains("being written")));
    // Nothing new: nothing read. One byte more: only it is searched.
    let started = std::time::Instant::now();
    assert_eq!(f.pass().await.unwrap(), Step::CaughtUp);
    let unchanged = started.elapsed();
    append(&path, "x");
    let started = std::time::Instant::now();
    assert_eq!(f.pass().await.unwrap(), Step::CaughtUp);
    let one_more = started.elapsed();
    assert!(
        unchanged < Duration::from_millis(50) && one_more < Duration::from_millis(50),
        "{unchanged:?} {one_more:?}"
    );
    // Its newline comes: the line is left out and counted, and the next is read.
    append(&path, &format!("\n{}", records_line("fr-tail", 1, 3)));
    catch_up(&mut f).await;
    assert_eq!(sink.steps(), vec![0, 1, 2, 3]);
    let saved = offsets.read("fr-tail.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
}

/// Review finding 8: a lock file removed while its server holds it is seen, at once and by the watch; a store on a
/// network filesystem given with --store reads not enforced whatever flock answers.
#[tokio::test]
async fn r2_a_lock_file_removed_under_its_server_is_seen() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let first = store_lock::take(store.to_str().unwrap(), Chosen::Flag).unwrap();
    let lock = Arc::new(first.lock.unwrap());
    assert!(lock.check().is_ok());
    let watching = tokio::spawn(store_lock::watch(lock.clone(), Duration::from_millis(20)));
    std::fs::remove_file(store.join(store_lock::LOCK_FILE)).unwrap();
    let line = tokio::time::timeout(Duration::from_secs(5), watching)
        .await
        .unwrap()
        .unwrap();
    assert!(line.contains("removed or replaced"), "{line}");
    assert!(lock.check().is_err());
    // The next server takes the new file: the first is the one that stops.
    assert_eq!(
        store_lock::take(store.to_str().unwrap(), Chosen::Flag).unwrap().mode,
        Mode::Ingest
    );
    let network = LockGot::TakenNetwork("network".into());
    assert_eq!(
        decide(Chosen::Flag, &network),
        (Mode::Ingest, Some(store_lock::Says::NotEnforced))
    );
    assert_eq!(decide(Chosen::Default, &network), (Mode::Ingest, None));
    let said = store_lock::start(Chosen::Flag, &network, "/s", None);
    assert!(said.line.unwrap().contains("not enforced across machines"));
}

/// For the seam: --store at or inside --records is refused, through links too.
#[test]
fn a_store_inside_the_records_folder_is_refused() {
    use tensorquill_server::folder::store::store_inside_records;
    let dir = tempfile::tempdir().unwrap();
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    std::os::unix::fs::symlink(&records, dir.path().join("alias")).unwrap();
    assert!(store_inside_records(&records, &records).is_err());
    assert!(store_inside_records(&records.join("store"), &records).is_err());
    assert!(store_inside_records(&dir.path().join("alias/store"), &records).is_err());
    assert!(store_inside_records(&dir.path().join("store"), &records).is_ok());
    assert!(store_inside_records(&dir.path().join("records-store"), &records).is_ok());
}

/// The hand check of round 2 (F7): a real session of this tree's SDK writes a folder for a few hundred steps and
/// closes; another is killed with SIGKILL. Read by the reader through FR-4's entries, the first reads finished
/// with its end closed, and the second lost within the floor plus the beat file's stale window after its last beat,
/// never finished. Needs Python with PyTorch: `FR2_PYTHON` names it. The floor is set to 5 s here (the default is
/// 300 s) and the session's beat interval to 1 s, so the watchdog's stale window is the larger of three intervals
/// and the smaller of 30 s and half the floor: 3 s.
#[test]
#[ignore]
fn hand_check_real_sessions_finished_and_killed() {
    let python = std::env::var("FR2_PYTHON").expect("FR2_PYTHON names a Python with PyTorch");
    let sdk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/src");
    let dir = tempfile::tempdir().unwrap();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    let script = |run_id: &str, steps: usize, then: &str| {
        let path = records.join(format!("{run_id}.rank0.jsonl"));
        [
            "import time, torch, tensorquill".to_string(),
            "model = torch.nn.Linear(4, 4)".to_string(),
            "opt = torch.optim.SGD(model.parameters(), lr=0.1)".to_string(),
            format!(
                "session = tensorquill.init(model, run_id={run_id:?}, every=1, heartbeat_seconds=1.0, sink=tensorquill.JsonlSink({:?}))",
                path.to_str().unwrap()
            ),
            format!("for _ in range({steps}):"),
            "    opt.zero_grad(); model(torch.ones(2, 4)).sum().backward(); opt.step()".to_string(),
            then.to_string(),
        ]
        .join("\n")
    };
    let spawn = |code: String| {
        std::process::Command::new(&python)
            .arg("-c")
            .arg(code)
            .env("PYTHONPATH", &sdk)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .unwrap()
    };
    let closed = spawn(script("fr-hand-closed", 300, "session.close()")).wait().unwrap();
    assert!(closed.success());
    let mut killed = spawn(script(
        "fr-hand-killed",
        300,
        "print('ready', flush=True)\nwhile True: time.sleep(0.2)",
    ));
    // Its 300 steps and some beats written, then the kill.
    let path = records.join("fr-hand-killed.rank0.jsonl");
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    while !(path.exists() && std::fs::read_to_string(&path).unwrap().lines().count() >= 290) {
        assert!(
            std::time::Instant::now() < deadline,
            "the session did not write its steps"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_secs(3));
    killed.kill().unwrap();
    killed.wait().unwrap();
    let killed_at = std::time::Instant::now();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        std::fs::create_dir_all(&store).unwrap();
        let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
        let ingest = Ingest::new(
            Storage::new(Arc::new(objects), "".into()),
            IngestConfig {
                silent_floor: Duration::from_secs(5),
                watchdog_interval: Duration::from_secs(1),
                ..IngestConfig::default()
            },
        );
        let (flusher, watchdog) = (ingest.spawn_flusher(), ingest.spawn_watchdog());
        let reader = start_reader(quick_config(&records), &ingest, &store);
        let entry = |run: &str| {
            ingest
                .watchdog_statuses()
                .get(run)
                .map(|status| status["ranks"][0].clone())
        };
        let mut killed_states = Vec::new();
        let (mut finished, mut lost_after) = (None, None);
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        while (finished.is_none() || lost_after.is_none()) && std::time::Instant::now() < deadline {
            if let Some(closed) = entry("fr-hand-closed") {
                if closed["state"] == "finished" {
                    finished = Some(closed);
                }
            }
            if let Some(killed) = entry("fr-hand-killed") {
                let state = killed["state"].as_str().unwrap_or("").to_string();
                if killed_states.last() != Some(&state) {
                    killed_states.push(state.clone());
                }
                if state == "lost" {
                    lost_after = Some(killed_at.elapsed());
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        reader.stop(Duration::from_secs(5)).await.unwrap();
        ingest.stop([flusher, watchdog]).await.unwrap();
        println!("closed session's entry: {finished:?}");
        println!("killed session's states in order: {killed_states:?}; lost {lost_after:?} after the kill");
        let finished = finished.expect("the closed session read finished");
        assert_eq!(finished["ended"], json!({"state": "closed", "outcome": "closed"}));
        assert!(stored(&store, "fr-hand-closed").len() >= 290);
        let lost_after = lost_after.expect("the killed session read lost");
        assert!(
            !killed_states.iter().any(|state| state == "finished"),
            "{killed_states:?}"
        );
        assert!(lost_after < Duration::from_secs(5 + 30 + 5), "{lost_after:?}");
    });
}

// --- The --records seam, through the binary ------------------------------------------------------------------

/// The server binary in a child, with a state and a cache folder of its own (so no default store or catalog lands
/// in the user's folders), its standard error kept.
struct ServerProcess {
    child: std::process::Child,
    said: Arc<Mutex<Vec<String>>>,
}

/// A server a test did not stop (it failed first) is killed with it, never left running.
impl Drop for ServerProcess {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn server_process(args: &[&str], homes: &Path) -> ServerProcess {
    server_process_with(args, homes, &[])
}

/// A folder for a test that starts the binary, under cargo's own folder for integration tests
/// (`CARGO_TARGET_TMPDIR`), never under the system's temporary folder: a default store is never made under a
/// temporary folder (section 3.2), and the system's is `/tmp` on a Linux runner and `/private/var/folders` or
/// `/private/tmp` on a Mac.
fn homes() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("fr2-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap()
}

/// [`server_process`] with more of the environment set (or a variable removed, given as `""`).
fn server_process_with(args: &[&str], homes: &Path, env: &[(&str, &str)]) -> ServerProcess {
    use std::io::BufRead;
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"));
    command
        .args(args)
        .env("XDG_STATE_HOME", homes.join("state"))
        .env("XDG_CACHE_HOME", homes.join("cache"))
        // A temporary folder of the child's own, not one the test's folders are under.
        .env("TMPDIR", homes.join("tmp"))
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (name, value) in env {
        match *value {
            "" => command.env_remove(name),
            value => command.env(name, value),
        };
    }
    let mut child = command.spawn().unwrap();
    let said = Arc::new(Mutex::new(Vec::new()));
    for out in [
        Box::new(child.stdout.take().unwrap()) as Box<dyn std::io::Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ] {
        let lines = said.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                lines.lock().unwrap().push(line);
            }
        });
    }
    ServerProcess { child, said }
}

impl ServerProcess {
    /// The exit's code once the child exits on its own, within `within`; none if it is still running then (it
    /// is then killed).
    fn exits_within(&mut self, within: Duration) -> Option<i32> {
        let deadline = std::time::Instant::now() + within;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                std::thread::sleep(Duration::from_millis(100));
                return Some(status.code().unwrap_or(-1));
            }
            if std::time::Instant::now() > deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn signal_exit(mut self) -> (Option<i32>, Option<i32>, String) {
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        let status = self.child.wait().unwrap();
        use std::os::unix::process::ExitStatusExt;
        std::thread::sleep(Duration::from_millis(100));
        (status.code(), status.signal(), self.said())
    }

    fn said(&self) -> String {
        self.said.lock().unwrap().join("\n")
    }

    fn wait_said(&self, what: &str) -> String {
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !self.said().contains(what) {
            assert!(
                std::time::Instant::now() < deadline,
                "never said {what:?}: {}",
                self.said()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        self.said()
    }

    /// SIGTERM, and the exit's code.
    fn stop(mut self) -> (Option<i32>, String) {
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        let status = self.child.wait().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        (status.code(), self.said())
    }
}

fn user_caches() -> Vec<String> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    [home.join("Library/Caches/tensorquill"), home.join(".cache/tensorquill")]
        .iter()
        .map(|folder| format!("{:?}", std::fs::read_dir(folder).map(|entries| entries.count()).ok()))
        .collect()
}

/// --records with no --store: the default store in the cache folder the server is given, its start line, its
/// source.json, the folder's steps stored; a second server of the same folder is read-only; the user's own cache
/// folders are the same before and after.
#[test]
fn seam_records_with_the_default_store_and_a_second_server_read_only() {
    let before = user_caches();
    let dir = homes();
    let records = dir.path().join("exp1");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-seam.rank0.jsonl");
    write_records(&path, "fr-seam", 0..20);
    end_marker(&path, "closed", size(&path));
    let args = [
        "--records",
        records.to_str().unwrap(),
        "--flush-seconds",
        "0.2",
        "--watchdog-seconds",
        "0.5",
    ];
    let first = server_process(&args, dir.path());
    let said = first.wait_said("tensorquill-server: records ");
    let stores = dir.path().join("cache/tensorquill/stores");
    let folder = std::fs::read_dir(&stores)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path()
        .canonicalize()
        .unwrap();
    let real = records.canonicalize().unwrap();
    assert!(
        said.contains(&format!("records {}, store {}", real.display(), folder.display())),
        "{said}"
    );
    assert!(folder.file_name().unwrap().to_str().unwrap().starts_with("exp1-"));
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while stored(&folder, "fr-seam").len() < 20 {
        assert!(std::time::Instant::now() < deadline, "not stored: {}", first.said());
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(folder.join("source.json").is_file());
    // The offset is written once the rows' acknowledgement is taken, after the part that stores them.
    while !folder.join("folder/fr-seam.rank0.jsonl.json").is_file() {
        assert!(std::time::Instant::now() < deadline, "no offset file: {}", first.said());
        std::thread::sleep(Duration::from_millis(50));
    }
    // A viewer of the same store: read-only at once (it is not asked to ingest), serving the read API.
    let viewer_args = ["--store", folder.to_str().unwrap(), "--http-listen", "127.0.0.1:0"];
    let second = server_process(&viewer_args, dir.path());
    second.wait_said("a viewer of the store");
    let (code, said) = second.stop();
    assert_eq!(code, Some(0), "{said}");
    let (code, said) = first.stop();
    assert_eq!(code, Some(0), "{said}");
    assert_eq!(stored(&folder, "fr-seam").len(), 20);
    assert_eq!(user_caches(), before, "the user's cache folders changed");
}

/// The seam's refusals at start: --records with --listen, a --store inside the records folder, a records folder
/// that is not there. Each stops with a line that says why, before anything is written.
#[test]
fn seam_refusals_at_start() {
    let dir = tempfile::tempdir().unwrap();
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let r = records.to_str().unwrap();
    let inside = records.join("store");
    let none = dir.path().join("none");
    for (args, says) in [
        (vec!["--records", r, "--listen", "127.0.0.1:0"], "--listen"),
        (vec!["--records", r, "--store", inside.to_str().unwrap()], "inside"),
        (vec!["--records", none.to_str().unwrap()], "--records"),
    ] {
        let mut process = server_process(&args, dir.path());
        let status = process.child.wait().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(status.code(), Some(1), "{args:?}: {}", process.said());
        assert!(process.said().contains(says), "{args:?}: {}", process.said());
    }
    assert!(!inside.exists(), "a refused start wrote its store");
    assert_eq!(
        std::fs::read_dir(&records).unwrap().count(),
        0,
        "the records folder was written into"
    );
}

// --- Round 3: what the review of the binary found -------------------------------------------------------------

/// Passes, an error taken as a pass that sent nothing, until the follower is caught up `settled` times in a row or
/// `within` passes have run.
async fn drive<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>, within: usize) -> Vec<String> {
    let mut errors = Vec::new();
    let mut quiet = 0;
    for _ in 0..within {
        match f.pass().await {
            Ok(Step::Read(_)) => quiet = 0,
            Ok(_) => {
                quiet += 1;
                if quiet == 3 {
                    break;
                }
            }
            Err(error) => {
                quiet = 0;
                errors.push(error);
            }
        }
    }
    errors
}

/// Review finding 3: one refused line in a backlog is found by halving, costs no part of its own, is left out and
/// counted once a line after it is taken, and every other line is sent and stored.
#[tokio::test]
async fn r3_one_refused_line_is_found_by_halving_and_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    write_records(&path, "fr-refuse", 0..500);
    let sink = Arc::new(StandIn::default());
    sink.refuse_steps.lock().unwrap().insert(250);
    let offsets = Arc::new(Memory::default());
    let mut f = follower(dir.path(), "fr-refuse", sink.clone(), offsets.clone(), 500, None);
    drive(&mut f, 200).await;
    let mut sent = sink.steps();
    sent.sort();
    sent.dedup();
    assert_eq!(sent, (0..500).filter(|s| *s != 250).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
    let (puts, flushes) = (sink.puts.load(Ordering::SeqCst), sink.flushes.load(Ordering::SeqCst));
    assert!(
        puts <= 40 && flushes <= 4,
        "{puts} puts and {flushes} flushes for one refused line"
    );
}

/// Review finding 3: a sink that refuses every batch with a row (a refusal not about a line) leaves no line out:
/// the rank waits on its first line, says so, and tries it again later, its offset where it was (round 4's rule).
#[tokio::test]
async fn r3_a_refusal_of_everything_leaves_nothing_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    write_records(&path, "fr-refuse", 0..500);
    let sink = Arc::new(StandIn::default());
    sink.refuse_all.store(true, Ordering::SeqCst);
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(500),
        progress.clone(),
        None,
    );
    drive(&mut f, 200).await;
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap();
    assert!(
        saved.as_ref().is_none_or(|s| s.lines_left_out == 0 && s.offset == 0),
        "{saved:?}"
    );
    let problem = progress.snapshot().ranks[0].problem.clone().unwrap_or_default();
    assert!(problem.contains("nothing is left out"), "{problem}");
    // Taken again once ingest takes it: every line stored, none left out.
    sink.refuse_all.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 0));
}

/// Review finding 1: a restart whose new process starts before the old one has exited becomes the ingest server
/// once the old one lets go of the lock, within its wait at start.
#[test]
fn r3_an_overlapping_restart_becomes_the_ingest_server() {
    let dir = homes();
    let store = dir.path().join("store");
    let args = ["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"];
    let old = server_process(&args, dir.path());
    old.wait_said("listening on");
    let new = server_process(&args, dir.path());
    std::thread::sleep(Duration::from_secs(1));
    assert!(!new.said().contains("listening on"), "{}", new.said());
    let (code, said) = old.stop();
    assert_eq!(code, Some(0), "{said}");
    let started = std::time::Instant::now();
    let said = new.wait_said("listening on");
    assert!(started.elapsed() < Duration::from_secs(12), "{said}");
    let (code, said) = new.stop();
    assert_eq!(code, Some(0), "{said}");
}

/// Review finding 1 (a): a server that finds the lock held and has nothing to serve read-only (no --http-listen)
/// refuses to start, saying why, rather than serve nothing.
#[test]
fn r3_a_read_only_start_with_nothing_to_serve_is_refused() {
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    // Asked to ingest (--listen given), it waits for the lock first, then refuses: it has no read API to serve.
    let mut viewer = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    let code = viewer.exits_within(Duration::from_secs(30));
    let said = viewer.said();
    holder.stop();
    assert_eq!(code, Some(1), "{said}");
    assert!(
        said.contains("holds the store's lock") && said.contains("--http-listen"),
        "{said}"
    );
}

fn tree_of(folder: &Path) -> Vec<String> {
    fn walk(folder: &Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            found.push(path.to_string_lossy().into_owned());
            if path.is_dir() {
                walk(&path, found);
            }
        }
    }
    let mut found = Vec::new();
    walk(folder, &mut found);
    found.sort();
    found
}

/// Review findings 4 and 7: refusals at start leave no file or folder behind, and a port in use is named.
#[test]
fn r3_refusals_at_start_leave_nothing_behind() {
    let dir = homes();
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    std::fs::create_dir_all(dir.path().join("state")).unwrap();
    std::fs::create_dir_all(dir.path().join("cache")).unwrap();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    let (r, store) = (records.to_str().unwrap().to_string(), dir.path().join("store"));
    let s = store.to_str().unwrap().to_string();
    let catalog = records.join("cat.sqlite3");
    let c = catalog.to_str().unwrap().to_string();
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["--store", &s, "--listen", &port], port.as_str()),
        (
            vec!["--store", &s, "--listen", "127.0.0.1:0", "--http-listen", &port],
            port.as_str(),
        ),
        (vec!["--records", &r, "--http-listen", &port], port.as_str()),
        (vec!["--records", &r, "--store", &s, "--catalog", &c], "--catalog"),
    ];
    for (args, says) in cases {
        let before = tree_of(dir.path());
        let mut process = server_process(&args, dir.path());
        let code = process.exits_within(Duration::from_secs(20));
        assert_eq!(code, Some(1), "{args:?}: {}", process.said());
        assert!(process.said().contains(says), "{args:?}: {}", process.said());
        assert_eq!(
            tree_of(dir.path()),
            before,
            "{args:?} left files behind: {}",
            process.said()
        );
    }
    // The catalog's default place inside the records folder: refused too.
    let inside = records.join("state");
    let before = tree_of(dir.path());
    let mut process = server_process_with(
        &["--records", &r, "--store", &s],
        dir.path(),
        &[("XDG_STATE_HOME", inside.to_str().unwrap())],
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(20)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(process.said().contains("records folder"), "{}", process.said());
    assert_eq!(tree_of(dir.path()), before);
}

/// Review finding 8: SIGTERM at any moment of the start is a clean stop: exit 0, never killed by the signal.
/// A signal that comes before the process has run the first instruction of `main` meets the default action, and
/// nothing in the program can be earlier. Measured on this Mac (M1 Pro, debug build, Nov 28, 2026): from a Python
/// Popen, which returns once the exec is done, a SIGTERM 0 and 2 ms later killed the process and one 5 ms or more
/// later was a clean stop; from Rust's Command::spawn, which returns before the 100 MB debug binary is loaded, the
/// window reaches about 20 ms, and under load much more: with four runs of this file at once on a machine at a load
/// average of 35 to 48, half the signals 100 ms after the spawn still came before `main` (Nov 29, 2026). So the
/// delays are printed, and a signal during the start's wait for a held lock, which is past `main` whatever the load,
/// is always a clean stop.
#[test]
fn r3_a_sigterm_during_start_is_a_clean_stop() {
    let dir = homes();
    let mut seen = Vec::new();
    for delay in [0u64, 5, 20, 50, 100] {
        let mut clean = 0;
        for round in 0..4 {
            let store = dir.path().join(format!("store-{delay}-{round}"));
            let process = server_process(
                &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
                dir.path(),
            );
            std::thread::sleep(Duration::from_millis(delay));
            let (code, signal, said) = process.signal_exit();
            seen.push((delay, code, signal));
            if (code, signal) == (Some(0), None) {
                clean += 1;
            } else if delay >= 50 {
                eprintln!("{delay} ms, round {round}: killed before main ({code:?}, {signal:?}): {said}");
            }
            if let Ok(text) = std::fs::read_to_string(store.join("store.json")) {
                assert!(
                    serde_json::from_str::<Value>(&text).is_ok(),
                    "half a store.json: {text:?}"
                );
            }
        }
        // Printed only: under a load average of 35 to 48 (Nov 29, 2026) half the signals 100 ms after the spawn still
        // came before main. The start's own window is held by the signal in the lock's wait below.
        println!("{delay} ms: {clean} of 4 clean");
    }
    println!("SIGTERM after spawn (delay ms, exit code, signal): {seen:?}");
    // In the start's wait for a lock another server holds: always past main.
    let store = dir.path().join("store-held");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    for _ in 0..4 {
        let waiting = server_process(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
        );
        waiting.wait_said("waiting up to");
        let (code, signal, said) = waiting.signal_exit();
        assert_eq!((code, signal), (Some(0), None), "a SIGTERM in the lock's wait: {said}");
    }
    holder.stop();
}

/// Review finding 10: no line said at start, read-only or not enforced holds a run of spaces.
#[test]
fn r3_no_start_line_holds_two_spaces() {
    for (chosen, got) in [
        (Chosen::Default, LockGot::Held),
        (Chosen::Flag, LockGot::Held),
        (Chosen::Default, LockGot::NoLocks("x".into())),
        (Chosen::Flag, LockGot::NoLocks("x".into())),
        (Chosen::Flag, LockGot::ObjectStore),
        (Chosen::Flag, LockGot::TakenNetwork("network".into())),
    ] {
        let line = store_lock::start(chosen, &got, "/s", None).line.unwrap_or_default();
        assert!(!line.contains("  "), "{line:?}");
    }
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let reader = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    reader.wait_said("a viewer of the store");
    std::thread::sleep(Duration::from_millis(300));
    let (_, said) = reader.stop();
    let (_, held) = holder.stop();
    for line in said.lines().chain(held.lines()) {
        assert!(!line.contains("  "), "{line:?}");
    }
}

/// Review finding 6: the lock watch stops a server only on positive evidence seen three looks in a row; an error is
/// said once and changes nothing; and no watch runs where the lock is not enforced.
#[test]
fn r3_the_lock_watch_stops_only_on_evidence_seen_three_times() {
    use store_lock::{Evidence, Watch};
    let path = Path::new("/s/ingest.lock");
    let mut watch = Watch::default();
    let error = || Evidence::Error("Stale NFS file handle (os error 70)".into());
    assert!(matches!(watch.take(path, error()), Ok(Some(line)) if line.contains("cannot be looked at")));
    assert_eq!(watch.take(path, error()), Ok(None), "an error is said once");
    assert_eq!(watch.take(path, Evidence::Gone), Ok(None));
    assert_eq!(watch.take(path, Evidence::Other), Ok(None));
    assert_eq!(watch.take(path, Evidence::Same), Ok(None), "the count starts again");
    assert_eq!(watch.take(path, Evidence::Gone), Ok(None));
    assert_eq!(watch.take(path, error()), Ok(None));
    assert_eq!(watch.take(path, Evidence::Gone), Ok(None));
    assert!(
        watch.take(path, Evidence::Gone).is_err(),
        "three looks that found it gone, in a row"
    );
    let dir = homes();
    let taken = store_lock::take(dir.path().join("store").to_str().unwrap(), Chosen::Flag).unwrap();
    assert!(taken.watched);
    let network = store_lock::start(Chosen::Flag, &LockGot::TakenNetwork("network".into()), "/s", None);
    assert!(!network.watched, "no watch where the lock is not enforced");
}

/// Review finding 5, measured by hand (release): a folder of `FR2_RANKS` ranks (2,000) whose files do not change,
/// finished (end marker) or killed (a stale beat and no end, `FR2_KILLED=1`), read for a minute, then the process's
/// CPU time and threads over `FR2_SECONDS` (30) more. Prints the figures.
#[test]
#[ignore]
fn idle_folder_measured() {
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (ranks, seconds) = (number("FR2_RANKS", 2000), number("FR2_SECONDS", 30) as u64);
    let killed = std::env::var("FR2_KILLED").is_ok_and(|v| v == "1");
    let dir = homes();
    let (records, store) = (dir.path().join("records"), dir.path().join("store"));
    std::fs::create_dir_all(&records).unwrap();
    for rank in 0..ranks {
        let path = records.join(format!("fr-idle.rank{rank}.jsonl"));
        let text: String = (0..20).map(|step| line_of("fr-idle", rank as i32, 1, step)).collect();
        std::fs::write(&path, text).unwrap();
        beat_file(&path, 1, 5, json!({}));
        if !killed {
            end_marker(&path, "closed", size(&path));
        }
    }
    let cpu = || {
        // SAFETY: getrusage writes into the struct it is given.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        seconds(usage.ru_utime) + seconds(usage.ru_stime)
    };
    let threads = || {
        let out = std::process::Command::new("ps")
            .args(["-M", "-p", &std::process::id().to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).lines().count().saturating_sub(1)
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // The server's defaults: the timed flush every 10 s (ingest's flusher looks at every rank's buffer then).
        std::fs::create_dir_all(&store).unwrap();
        let objects = object_store::local::LocalFileSystem::new_with_prefix(&store).unwrap();
        let ingest = Ingest::new(Storage::new(Arc::new(objects), "".into()), IngestConfig::default());
        let flusher = ingest.spawn_flusher();
        let mut config = FolderConfig::new(&records);
        config.filesystem = Some(FsKind::Local);
        let reader = start_reader(config, &ingest, &store);
        tokio::time::sleep(Duration::from_secs(60)).await;
        let (cpu_before, started) = (cpu(), std::time::Instant::now());
        tokio::time::sleep(Duration::from_secs(seconds)).await;
        let (used, wall, now_threads) = (cpu() - cpu_before, started.elapsed().as_secs_f64(), threads());
        let caught = reader.progress.snapshot().ranks.iter().filter(|r| r.caught_up).count();
        reader.stop(Duration::from_secs(10)).await;
        ingest.stop([flusher]).await.unwrap();
        println!(
            "idle folder: {ranks} {} ranks ({caught} caught up) after a minute: {used:.2} s of CPU over {wall:.1} s \
             ({:.1}% of a core), {now_threads} threads",
            if killed { "killed" } else { "finished" },
            100.0 * used / wall
        );
    });
}

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

/// A port free now (bound and let go): the test then names it on two servers' command lines.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A sender over Flight to a port, as the SDK's sender works: one row a step, the stream's acknowledgements read,
/// and after a stream ends a new one, sending again from the step after the last acknowledged (the watermark
/// drops what the store holds).
struct FlightSender {
    acked: Arc<AtomicI64>,
    sent: Arc<AtomicI64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn flight_sender(port: u16, run_id: &'static str) -> FlightSender {
    use arrow::array::{Float64Array, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow_flight::encode::FlightDataEncoderBuilder;
    use arrow_flight::{FlightClient, FlightData, FlightDescriptor};
    use futures::{StreamExt, TryStreamExt};
    let (acked, sent, stop) = (
        Arc::new(AtomicI64::new(-1)),
        Arc::new(AtomicI64::new(-1)),
        Arc::new(AtomicBool::new(false)),
    );
    let (a, s, st) = (acked.clone(), sent.clone(), stop.clone());
    let thread = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let schema = Arc::new(Schema::new(vec![
                Field::new("schema_version", DataType::Int32, false),
                Field::new("run_id", DataType::Utf8, false),
                Field::new("rank", DataType::Int32, false),
                Field::new("step", DataType::Int64, false),
                Field::new("ts", DataType::Float64, true),
            ]));
            loop {
                if st.load(Ordering::SeqCst) && a.load(Ordering::SeqCst) >= s.load(Ordering::SeqCst) {
                    return;
                }
                let Ok(channel) = tonic::transport::Channel::from_shared(format!("http://127.0.0.1:{port}"))
                    .unwrap()
                    .connect()
                    .await
                else {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                };
                let mut client = FlightClient::new(channel);
                let (messages, outgoing) = tokio::sync::mpsc::unbounded_channel();
                let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run_id.into(), "rank=0".into()]);
                let opening: Vec<FlightData> = FlightDataEncoderBuilder::new()
                    .with_flight_descriptor(Some(descriptor))
                    .with_schema(schema.clone())
                    .build(futures::stream::empty())
                    .try_collect()
                    .await
                    .unwrap();
                for message in opening {
                    let _ = messages.send(Ok(message));
                }
                let Ok(mut acks) = client.do_put(tokio_stream::wrappers::UnboundedReceiverStream::new(outgoing)).await else {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                };
                // Sent again from the step after the last acknowledged.
                let mut next = a.load(Ordering::SeqCst) + 1;
                let mut tick = tokio::time::interval(Duration::from_millis(20));
                loop {
                    tokio::select! {
                        ack = acks.next() => match ack {
                            Some(Ok(result)) => {
                                let value: Value = serde_json::from_slice(&result.app_metadata).unwrap();
                                let offset = value["end_byte_offset"].as_i64().unwrap();
                                a.fetch_max(offset - 1, Ordering::SeqCst);
                            }
                            _ => break,
                        },
                        _ = tick.tick() => {
                            // Once stopped, only the steps sent and not acknowledged are sent again (a stream
                            // that ended before their acknowledgement came), as the sender sends from its offset.
                            if st.load(Ordering::SeqCst) {
                                if a.load(Ordering::SeqCst) >= s.load(Ordering::SeqCst) {
                                    return;
                                }
                                if next > s.load(Ordering::SeqCst) {
                                    continue;
                                }
                            }
                            let batch = RecordBatch::try_new(schema.clone(), vec![
                                Arc::new(Int32Array::from(vec![1])),
                                Arc::new(StringArray::from(vec![run_id])),
                                Arc::new(Int32Array::from(vec![0])),
                                Arc::new(Int64Array::from(vec![next])),
                                Arc::new(Float64Array::from(vec![next as f64])),
                            ]).unwrap();
                            let metadata = format!("{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":0,\"min_step\":{next},\"max_step\":{next},\"end_byte_offset\":{}}}", next + 1);
                            let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
                                .with_max_flight_data_size(usize::MAX)
                                .build(futures::stream::iter([Ok(batch)]))
                                .try_collect()
                                .await
                                .unwrap();
                            let mut gone = false;
                            for mut message in encoded.into_iter().skip(1) {
                                message.app_metadata = metadata.clone().into();
                                gone |= messages.send(Ok(message)).is_err();
                            }
                            if gone {
                                break;
                            }
                            s.fetch_max(next, Ordering::SeqCst);
                            next += 1;
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        });
    });
    FlightSender {
        acked,
        sent,
        stop,
        thread: Some(thread),
    }
}

impl FlightSender {
    /// Stops sending and waits until every step sent is acknowledged; the last step sent.
    fn finish(mut self, within: Duration) -> i64 {
        self.stop.store(true, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + within;
        while self.acked.load(Ordering::SeqCst) < self.sent.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the sender's last steps were not acknowledged"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        self.thread.take().unwrap().join().unwrap();
        self.sent.load(Ordering::SeqCst)
    }
}

/// Every stored step of a run, of every part (the sender's rows have no attempt column).
fn stored_steps(store: &Path, run_id: &str) -> Vec<i64> {
    fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, found);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                found.push(path);
            }
        }
    }
    let mut parts = Vec::new();
    walk(&store.join("runs").join(run_id), &mut parts);
    let mut steps = Vec::new();
    for part in parts {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&part).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let column = batch
                .column_by_name("step")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .clone();
            steps.extend((0..batch.num_rows()).map(|row| column.value(row)));
        }
    }
    steps.sort();
    steps
}

/// The restarts of review finding 1: `restarts` times, a server with the same flags as the running one is started
/// while it runs, and the running one is SIGTERMed 0 to 8 s later; the new one must become the ingest server.
fn same_flags_restarts(restarts: usize, records: bool) {
    let dir = homes();
    let store = dir.path().join("store");
    let records_folder = dir.path().join("records");
    std::fs::create_dir_all(&records_folder).unwrap();
    let path = records_folder.join("fr-restarts.rank0.jsonl");
    std::fs::write(&path, "").unwrap();
    let http = format!("127.0.0.1:{}", free_port());
    let flight = format!("127.0.0.1:{}", free_port());
    let (s, r) = (
        store.to_str().unwrap().to_string(),
        records_folder.to_str().unwrap().to_string(),
    );
    let args: Vec<&str> = if records {
        vec![
            "--records",
            &r,
            "--store",
            &s,
            "--http-listen",
            &http,
            "--flush-seconds",
            "0.2",
        ]
    } else {
        vec![
            "--store",
            &s,
            "--listen",
            &flight,
            "--http-listen",
            &http,
            "--flush-seconds",
            "0.2",
        ]
    };
    let ready = if records { "http on" } else { "listening on" };
    let mut current = server_process(&args, dir.path());
    current.wait_said(ready);
    let sender = (!records).then(|| flight_sender(flight.rsplit(':').next().unwrap().parse().unwrap(), "fr-restarts"));
    let writing = Arc::new(AtomicBool::new(true));
    let written = Arc::new(AtomicI64::new(0));
    let writer = records.then(|| {
        let (writing, written, path) = (writing.clone(), written.clone(), path.clone());
        std::thread::spawn(move || {
            let mut step = 0;
            while writing.load(Ordering::SeqCst) {
                append(&path, &line_of("fr-restarts", 0, 1, step));
                step += 1;
                written.store(step, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    });
    for restart in 0..restarts {
        let next = server_process(&args, dir.path());
        std::thread::sleep(Duration::from_millis(((restart as u64) * 2_731) % 8_000));
        let (code, said) = current.stop();
        assert_eq!(code, Some(0), "restart {restart}, the old server: {said}");
        let started = std::time::Instant::now();
        next.wait_said(ready);
        assert!(
            started.elapsed() < Duration::from_secs(12),
            "restart {restart}: {}",
            next.said()
        );
        assert!(!next.said().contains("read-only"), "restart {restart}: {}", next.said());
        current = next;
    }
    let (steps, last) = if records {
        writing.store(false, Ordering::SeqCst);
        writer.unwrap().join().unwrap();
        let last = written.load(Ordering::SeqCst) - 1;
        end_marker(&path, "closed", size(&path));
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while stored(&store, "fr-restarts").len() < (last + 1) as usize && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(200));
        }
        (
            stored(&store, "fr-restarts")
                .into_iter()
                .map(|(_, step)| step)
                .collect::<Vec<_>>(),
            last,
        )
    } else {
        let last = sender.unwrap().finish(Duration::from_secs(60));
        (stored_steps(&store, "fr-restarts"), last)
    };
    let (code, said) = current.stop();
    assert_eq!(code, Some(0), "{said}");
    assert_eq!(
        steps,
        (0..=last).collect::<Vec<_>>(),
        "every step once, after {restarts} restarts"
    );
}

/// Review finding 1: restarts with identical flags (fixed Flight and read API ports), a sender attached.
#[test]
fn r4_restarts_with_the_same_ports_become_the_ingest_server() {
    same_flags_restarts(3, false);
}

/// Review finding 1: restarts of a --records server with a fixed --http-listen.
#[test]
fn r4_records_restarts_with_the_same_port_become_the_ingest_server() {
    same_flags_restarts(3, true);
}

/// Review finding 1, thirty times each (run by hand: `--ignored`).
#[test]
#[ignore]
fn r4_thirty_restarts_with_the_same_flags() {
    same_flags_restarts(30, false);
    same_flags_restarts(30, true);
}

/// Review finding 2: a second server on a held store with --http-listen and no --listen serves reads read-only;
/// it never binds the default Flight port, here held by the test (or by something else).
#[test]
fn r4_a_viewer_of_a_held_store_never_binds_flight() {
    let _port = default_port();
    let _held = std::net::TcpListener::bind("127.0.0.1:50051");
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = viewer.wait_said("a viewer of the store");
    std::thread::sleep(Duration::from_millis(300));
    let (code, said_all) = viewer.stop();
    holder.stop();
    assert_eq!(code, Some(0), "{said_all}");
    assert!(
        said_all.contains("http on") && !said_all.contains("listening on"),
        "{said} {said_all}"
    );
}

/// Review finding 3: a store whose filesystem reads as network or unknown keeps its lock for the server's life;
/// a second server is read-only. The kind is forced through the debug build's seam.
#[test]
fn r4_the_lock_is_held_on_a_network_or_unknown_filesystem() {
    for kind in ["network", "unknown"] {
        let dir = homes();
        let store = dir.path().join("store");
        let env = [("TENSORQUILL_TEST_STORE_FS_KIND", kind)];
        let first = server_process_with(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
            &env,
        );
        let said = first.wait_said("listening on");
        assert!(said.contains("not enforced across machines"), "{said}");
        std::thread::sleep(Duration::from_millis(300));
        let second = server_process_with(
            &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
            dir.path(),
            &env,
        );
        second.wait_said("a viewer of the store");
        second.stop();
        // The first holds the lock file still.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(store.join(store_lock::LOCK_FILE))
            .unwrap();
        assert!(
            matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)),
            "{kind}: the lock is not held"
        );
        drop(file);
        let (code, said) = first.stop();
        assert_eq!(code, Some(0), "{said}");
    }
}

/// Review finding 6: after a look finds the lock's file gone, the next looks come 1 s apart: the stop comes about
/// 2 s after the first evidence, not two more ordinary intervals.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r4_the_lock_watch_looks_again_soon_after_evidence() {
    let dir = homes();
    let store = dir.path().join("store");
    let taken = store_lock::take(store.to_str().unwrap(), Chosen::Flag).unwrap();
    let lock = Arc::new(taken.lock.unwrap());
    std::fs::remove_file(store.join(store_lock::LOCK_FILE)).unwrap();
    let started = std::time::Instant::now();
    let line = store_lock::watch(lock, Duration::from_secs(3)).await;
    let took = started.elapsed();
    assert!(line.contains("removed or replaced"));
    // First look at 3 s finds it gone; the two more 1 s apart.
    assert!(
        took >= Duration::from_secs(5) && took < Duration::from_millis(6_500),
        "{took:?}"
    );
}

/// Review finding 8: a records folder inside the store is refused at start, nothing written.
#[test]
fn r4_a_records_folder_inside_the_store_is_refused() {
    let dir = homes();
    let store = dir.path().join("store");
    let records = store.join("runs");
    std::fs::create_dir_all(&records).unwrap();
    let before = tree_of(dir.path());
    let mut process = server_process(
        &[
            "--records",
            records.to_str().unwrap(),
            "--store",
            store.to_str().unwrap(),
        ],
        dir.path(),
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(20)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(process.said().contains("inside"), "{}", process.said());
    assert_eq!(tree_of(dir.path()), before);
}

/// Review finding 9 (b): a port in use is said as the read API page's D20 line, the Flight port alike.
#[test]
fn r4_a_port_in_use_is_said_as_the_page_says() {
    let dir = homes();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    let store = dir.path().join("store");
    for (args, line) in [
        (
            vec![
                "--store",
                store.to_str().unwrap(),
                "--listen",
                "127.0.0.1:0",
                "--http-listen",
                &port,
            ],
            format!("tensorquill-server: {port} is in use; to take a free port, give --http-listen 127.0.0.1:0"),
        ),
        (
            vec!["--store", store.to_str().unwrap(), "--listen", &port],
            format!("tensorquill-server: {port} is in use; to take a free port, give --listen 127.0.0.1:0"),
        ),
    ] {
        let mut process = server_process(&args, dir.path());
        assert_eq!(
            process.exits_within(Duration::from_secs(20)),
            Some(1),
            "{}",
            process.said()
        );
        assert!(
            process.said().lines().any(|said| said == line),
            "{} wanted {line}",
            process.said()
        );
    }
}

/// Review finding 9 (c): a closed standard output is no panic: protocol and --help exit 0 quietly.
#[test]
fn r4_a_closed_stdout_is_no_panic() {
    for args in [vec!["protocol"], vec!["--help"], vec!["--version"]] {
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(&args)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }
}

/// Review finding 10: the default-store route through the binary, its cache folder outside any temporary folder:
/// a restart finds the same store, two records folders of one name get two stores, a refusal leaves nothing.
#[test]
fn r4_the_default_store_route_through_the_binary() {
    let dir = homes();
    let (one, two) = (dir.path().join("a/exp"), dir.path().join("b/exp"));
    for folder in [&one, &two] {
        std::fs::create_dir_all(folder).unwrap();
        let path = folder.join("fr-default.rank0.jsonl");
        write_records(&path, "fr-default", 0..5);
        end_marker(&path, "closed", size(&path));
    }
    let store_of = |said: &str| {
        said.lines()
            .find_map(|line| line.split(", store ").nth(1))
            .map(String::from)
    };
    let start = |folder: &Path| {
        let process = server_process(
            &["--records", folder.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
            dir.path(),
        );
        let said = process.wait_said("http on");
        let (code, said_all) = process.stop();
        assert_eq!(code, Some(0), "{said_all}");
        store_of(&said).unwrap()
    };
    let first = start(&one);
    let again = start(&one);
    let other = start(&two);
    assert_eq!(first, again, "a restart finds the same store");
    assert_ne!(first, other, "two records folders of one name get two stores");
    assert!(first.contains("/exp-") && other.contains("/exp-"));
    // A refusal (the read API's port in use) leaves nothing in the cache folder.
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    let fresh = dir.path().join("c/exp");
    std::fs::create_dir_all(&fresh).unwrap();
    let before = tree_of(dir.path());
    let mut process = server_process(
        &["--records", fresh.to_str().unwrap(), "--http-listen", &port],
        dir.path(),
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(20)),
        Some(1),
        "{}",
        process.said()
    );
    assert_eq!(tree_of(dir.path()), before, "{}", process.said());
}

// The refused-line rules of review findings 4 and 5, with the reviewer's mutations as a sink stand-in.

/// A follower over a stand-in that refuses the given steps, on `lines` lines; returns it with its sink and offsets.
fn refusing(
    lines: i64,
    refused: impl IntoIterator<Item = i64>,
    end: bool,
) -> (
    tempfile::TempDir,
    Arc<StandIn>,
    Arc<Memory>,
    Progress,
    Follower<StandIn, Memory>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    write_records(&path, "fr-refuse", 0..lines);
    if end {
        end_marker(&path, "closed", size(&path));
    }
    let sink = Arc::new(StandIn::default());
    sink.refuse_steps.lock().unwrap().extend(refused);
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(500),
        progress.clone(),
        None,
    );
    (dir, sink, offsets, progress, f)
}

/// The steps the stand-in stored, by the step watermark as ingest keeps it (a step not above the highest stored
/// is dropped).
fn watermarked(sink: &StandIn) -> Vec<i64> {
    let mut stored = Vec::new();
    let mut high = -1;
    for step in sink.steps() {
        if step > high {
            stored.push(step);
            high = step;
        }
    }
    stored
}

/// Passes until the rank has read its end, or its offset is stored at `size` (a file with no end marker), three
/// passes in a row, or `within` has passed.
async fn drive_until<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>, within: Duration, size: u64) {
    let deadline = std::time::Instant::now() + within;
    let mut quiet = 0;
    while std::time::Instant::now() < deadline && quiet < 3 {
        match f.pass().await {
            Ok(Step::Read(_)) => quiet = 0,
            Ok(Step::Ended) => quiet += 1,
            Ok(Step::CaughtUp) if f.stored_offset() == Some(size) => quiet += 1,
            _ => {
                quiet = 0;
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }
}

#[tokio::test]
async fn r4_adjacent_refused_lines_mid_file_are_left_out_and_the_rest_stored() {
    for (first, run) in [(1234i64, 4i64), (2000, 5), (3000, 50)] {
        let refused: Vec<i64> = (first..first + run).collect();
        let (_dir, sink, offsets, _, mut f) = refusing(5000, refused.clone(), false);
        drive_until(
            &mut f,
            Duration::from_secs(30),
            size(&_dir.path().join("fr-refuse.rank0.jsonl")),
        )
        .await;
        let want: Vec<i64> = (0..5000).filter(|s| !refused.contains(s)).collect();
        assert_eq!(watermarked(&sink), want, "{run} refused from {first}");
        let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
        assert_eq!(saved.lines_left_out, run as u64, "{run} refused from {first}");
        // Each bad line: the batch from it halved (at most 9 puts for 500 lines), the line put alone, and a batch of
        // no row that stores it at once.
        let puts = sink.puts.load(Ordering::SeqCst);
        eprintln!("{run} adjacent refused lines from {first}: {puts} puts");
        assert!(puts <= 20 + 12 * run as usize, "{puts} puts for {run} refused lines");
    }
}

#[tokio::test]
async fn r4_a_refused_last_line_is_left_out_and_counted_at_the_end() {
    for refused in [vec![99i64], vec![96, 97, 98, 99]] {
        let (_dir, sink, offsets, progress, mut f) = refusing(100, refused.clone(), true);
        drive_until(
            &mut f,
            Duration::from_secs(20),
            size(&_dir.path().join("fr-refuse.rank0.jsonl")),
        )
        .await;
        assert_eq!(
            watermarked(&sink),
            (0..100).filter(|s| !refused.contains(s)).collect::<Vec<_>>()
        );
        let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
        assert_eq!(saved.lines_left_out, refused.len() as u64, "{refused:?}");
        assert_eq!(
            saved.offset,
            std::fs::metadata(_dir.path().join("fr-refuse.rank0.jsonl"))
                .unwrap()
                .len()
        );
        assert!(
            progress.snapshot().ranks[0].ended.is_some(),
            "the rank reads its end: {refused:?}"
        );
    }
}

#[tokio::test]
async fn r4_a_refusal_of_everything_for_a_while_leaves_nothing_out() {
    let (_dir, sink, offsets, _, mut f) = refusing(500, [], false);
    sink.refuse_all.store(true, Ordering::SeqCst);
    let file = _dir.path().join("fr-refuse.rank0.jsonl");
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    sink.refuse_all.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(60), size(&file)).await;
    assert_eq!(watermarked(&sink), (0..500).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 0);
}

/// Every put refused for good, not typed (round 5): nothing is left out, ever, the rank never reads its end, and it
/// waits and says so; one put of one line a try, 1 s doubling to 30 s on the clock, each between half and all of it:
/// at most 6 puts in the 40 s the review asked for (`FR2_REFUSE_SECONDS`).
#[tokio::test]
async fn r4_a_refusal_of_everything_for_good_waits_and_leaves_nothing_out() {
    let seconds: u64 = std::env::var("FR2_REFUSE_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let (_dir, sink, offsets, progress, mut f) = refusing(500, [], true);
    sink.refuse_all.store(true, Ordering::SeqCst);
    let waits = |progress: &Progress| {
        progress
            .snapshot()
            .ranks
            .first()
            .and_then(|rank| rank.problem.clone())
            .is_some_and(|problem| {
                problem.contains("waits: ingest refuses rows") && problem.contains("nothing is left out")
            })
    };
    let until = std::time::Instant::now() + Duration::from_secs(seconds);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let puts = sink.puts.load(Ordering::SeqCst);
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap();
    assert!(
        saved.as_ref().is_none_or(|s| s.lines_left_out == 0 && s.offset == 0),
        "{saved:?}"
    );
    let rank = progress.snapshot().ranks[0].clone();
    assert!(
        rank.ended.is_none(),
        "a rank whose rows are all refused never reads its end"
    );
    assert_eq!(rank.lines_left_out, 0);
    assert!(waits(&progress), "{:?}", rank.problem);
    assert!(puts <= 7, "{puts} puts in {seconds} s");
    assert!(watermarked(&sink).is_empty());
}

/// A kill between any two probes: a follower dropped after a varying number of passes and made again on the same
/// offsets, 100 times; the refused lines alone are missing, none twice, the counts right.
#[tokio::test]
async fn r4_kills_between_probes_keep_exactly_the_refused_lines_missing() {
    let refused: Vec<i64> = vec![17, 40, 41, 42, 43, 44, 300, 499];
    let (dir, sink, offsets, _, _) = refusing(500, refused.clone(), true);
    for kill in 0..100 {
        let mut f = Follower::new(
            RankKey {
                run_id: "fr-refuse".into(),
                rank: 0,
            },
            records_name("fr-refuse.rank0.jsonl").unwrap(),
            dir.path().to_path_buf(),
            sink.clone(),
            offsets.clone(),
            shared(),
            read_config(100),
            Progress::default(),
            None,
        );
        for _ in 0..(kill % 7) + 1 {
            let _ = f.pass().await;
        }
        drop(f);
    }
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(100),
        Progress::default(),
        None,
    );
    drive_until(
        &mut f,
        Duration::from_secs(60),
        size(&dir.path().join("fr-refuse.rank0.jsonl")),
    )
    .await;
    assert_eq!(
        watermarked(&sink),
        (0..500).filter(|s| !refused.contains(s)).collect::<Vec<_>>()
    );
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, refused.len() as u64);
}

/// Review finding 7: on a filesystem that keeps whole seconds (the stamp seam), a records file rewritten in place
/// with the same size within the same second is seen, by its stamp being too young to trust, and read again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r4_a_file_rewritten_within_its_stamp_second_is_seen() {
    fn whole_seconds(found: &std::fs::Metadata) -> tensorquill_server::folder::FileStamp {
        let second = |time: Option<std::time::SystemTime>| {
            time.and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|since| std::time::UNIX_EPOCH + Duration::from_secs(since.as_secs()))
        };
        let full = tensorquill_server::folder::file_stamp(found);
        tensorquill_server::folder::FileStamp {
            modified: second(full.modified),
            changed: second(full.changed),
            ..full
        }
    }
    for attempt in 0..5 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-racy.rank0.jsonl");
        // Just after a second begins, so that the rewrite below is within the same second.
        let since = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        tokio::time::sleep(Duration::from_nanos(
            1_000_000_000 - since.subsec_nanos() as u64 + 20_000_000,
        ))
        .await;
        let started = std::time::Instant::now();
        write_records(&path, "fr-racy", 100..200);
        let sink = Arc::new(StandIn::default());
        let offsets = Arc::new(Memory::default());
        let progress = Progress::default();
        let mut config = FolderConfig::new(dir.path());
        config.list_interval = Duration::from_millis(100);
        config.poll_interval = Duration::from_millis(100);
        config.stamp = whole_seconds;
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(run(config, sink.clone(), offsets.clone(), progress.clone(), async {
            let _ = stopped.await;
        }));
        while !sink.steps().contains(&199) && started.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
        if started.elapsed() >= Duration::from_millis(800) {
            // Not within the second: tried again.
            let _ = stop.send(());
            let _ = task.await;
            assert!(attempt < 4, "never caught up within a second");
            continue;
        }
        // The same size, other bytes, written in place.
        let old = std::fs::read(&path).unwrap();
        let mut lines = Vec::new();
        for step in 200..300 {
            lines.extend_from_slice(line_of("fr-racy", 0, 1, step).as_bytes());
        }
        assert_eq!(lines.len(), old.len());
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all(&lines).unwrap();
        drop(file);
        let seen = std::time::Instant::now();
        while !sink.steps().contains(&299) {
            assert!(
                seen.elapsed() < Duration::from_secs(10),
                "the rewrite was not seen: {:?}",
                progress.snapshot()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = stop.send(());
        let _ = task.await;
        return;
    }
}

/// Lines with an attempt below zero, through real ingest: the converter leaves them out and counts them before
/// anything is sent (no put of them is refused), the lines after them stored, the count right.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r4_lines_the_converter_leaves_out_through_real_ingest() {
    let line = line_of("fr-real", 0, 1, 7)
        .replace("\"attempt\":1", "\"attempt\":-1")
        .replace("\"attempt\": 1", "\"attempt\": -1");
    let chunk = tensorquill_server::convert::convert_chunk(line.as_bytes(), "fr-real", 10, 1 << 20).unwrap();
    assert_eq!(
        (chunk.converted.batch.num_rows(), chunk.converted.lines_left_out),
        (0, 1)
    );
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-real.rank0.jsonl");
    let mut text = String::new();
    for step in 0..300 {
        let line = line_of("fr-real", 0, 1, step);
        if (100..104).contains(&step) {
            text.push_str(
                &line
                    .replace("\"attempt\":1", "\"attempt\":-1")
                    .replace("\"attempt\": 1", "\"attempt\": -1"),
            );
        } else {
            text.push_str(&line);
        }
    }
    assert!(text.contains("-1"), "{}", &text[..300]);
    std::fs::write(&path, &text).unwrap();
    end_marker(&path, "closed", size(&path));
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let sink = Arc::new(Fr4Sink::new(ingest.clone()));
    let offsets = Arc::new(Memory::default());
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-real".into(),
            rank: 0,
        },
        records_name("fr-real.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        offsets.clone(),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(60), size(&path)).await;
    let saved = offsets.read("fr-real.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 4);
    assert_eq!(saved.offset, size(&path));
    let steps: Vec<i64> = stored(&store, "fr-real").into_iter().map(|(_, step)| step).collect();
    assert_eq!(steps, (0..300).filter(|s| !(100..104).contains(s)).collect::<Vec<_>>());
}

/// Round 4, the witnesses: two adjacent lines refused at the very start of a file (no row held to put again) are
/// left out once the try reaches the line after them, and the rank reads its end.
#[tokio::test]
async fn r4_two_refused_lines_at_the_start_of_a_file_are_left_out() {
    let (dir, sink, offsets, progress, mut f) = refusing(50, [0, 1], true);
    drive_until(
        &mut f,
        Duration::from_secs(30),
        size(&dir.path().join("fr-refuse.rank0.jsonl")),
    )
    .await;
    assert_eq!(watermarked(&sink), (2..50).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 2);
    assert!(progress.snapshot().ranks[0].ended.is_some());
}

/// Round 4, the witnesses after a restart: a refused last line is stored left out; after a restart two more refused
/// lines and a good one are written, and the restarted reader, holding no row of its own, puts one of the lines
/// before them again (passing over the one that was left out), leaves both out and stores the good one.
#[tokio::test]
async fn r4_refused_lines_after_a_restart_behind_a_line_left_out() {
    let (dir, sink, offsets, _, mut f) = refusing(100, [99, 100, 101], false);
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 1));
    drop(f);
    for step in 100..103 {
        append(&path, &line_of("fr-refuse", 0, 1, step));
    }
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-refuse".into(),
            rank: 0,
        },
        records_name("fr-refuse.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        sink.clone(),
        offsets.clone(),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    assert_eq!(watermarked(&sink), (0..99).chain([102]).collect::<Vec<_>>());
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!((saved.offset, saved.lines_left_out), (size(&path), 3));
}

/// Round 5: rows of another rank taken prove nothing about this one: a rank whose one line is refused untyped
/// waits and leaves nothing out while another rank's rows are taken beside it.
#[tokio::test]
async fn r5_rows_of_another_rank_taken_leave_nothing_out() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-ranks.rank0.jsonl");
    write_records(&path, "fr-ranks", 0..1);
    end_marker(&path, "closed", size(&path));
    let other = dir.path().join("fr-ranks.rank1.jsonl");
    std::fs::write(&other, "").unwrap();
    for step in 0..3 {
        append(&other, &line_of("fr-ranks", 1, 1, step));
    }
    let both = shared();
    let refusing = Arc::new(StandIn::default());
    refusing.refuse_all.store(true, Ordering::SeqCst);
    let taking = Arc::new(StandIn::default());
    let offsets = Arc::new(Memory::default());
    let progress = Progress::default();
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-ranks".into(),
            rank: 0,
        },
        records_name("fr-ranks.rank0.jsonl").unwrap(),
        dir.path().to_path_buf(),
        refusing.clone(),
        offsets.clone(),
        both.clone(),
        read_config(500),
        progress.clone(),
        None,
    );
    let mut g = Follower::new(
        RankKey {
            run_id: "fr-ranks".into(),
            rank: 1,
        },
        records_name("fr-ranks.rank1.jsonl").unwrap(),
        dir.path().to_path_buf(),
        taking.clone(),
        offsets.clone(),
        both,
        read_config(500),
        Progress::default(),
        None,
    );
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        let _ = g.pass().await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(watermarked(&taking), vec![0, 1, 2]);
    let saved = offsets.read("fr-ranks.rank0.jsonl").await.unwrap();
    assert!(saved.is_none_or(|s| s.lines_left_out == 0 && s.offset == 0));
    let rank = progress.snapshot().ranks[0].clone();
    assert!(rank.ended.is_none() && rank.problem.unwrap_or_default().contains("waits: ingest refuses rows"));
}

// --- Round 5: a line is left out only on a typed refusal ---------------------------------------------------------

/// Real ingest's refusals through FolderSink, with batches built by hand (no line the converter makes reaches a
/// refusal of content today): a key column of another type and a negative step are typed (ingest marks them
/// `tensorquill-refused: rows`), a batch metadata version ingest does not read is not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_real_ingest_types_a_refusal_of_rows_and_only_that() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    let dir = tempfile::tempdir().unwrap();
    let ingest = ingest_live(&dir.path().join("store"));
    let sink = Fr4Sink::new(ingest.clone());
    let key = RankKey {
        run_id: "fr-typed".into(),
        rank: 0,
    };
    let batch = |step: Arc<dyn Array>| {
        let schema = Arc::new(Schema::new(vec![
            Field::new("schema_version", DataType::Int32, false),
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("step", step.data_type().clone(), true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["fr-typed"])),
                Arc::new(Int32Array::from(vec![0])),
                step,
            ],
        )
        .unwrap()
    };
    let metadata = |version: i64, end: u64| {
        json!({"schema_version": version, "run_id": "fr-typed", "rank": 0, "min_step": 0, "max_step": 0,
               "end_byte_offset": end, "start_byte_offset": end - 10})
    };
    let mut rows = sink.rows(&key).await.unwrap();
    let wrong_type = rows
        .put(batch(Arc::new(StringArray::from(vec!["7"]))), metadata(2, 10))
        .await;
    assert!(
        matches!(&wrong_type, Err(SinkError::Refused(why)) if why.contains("step")),
        "{wrong_type:?}"
    );
    let mut rows = sink.rows(&key).await.unwrap();
    let negative = rows
        .put(batch(Arc::new(Int64Array::from(vec![-3]))), metadata(2, 20))
        .await;
    assert!(matches!(&negative, Err(SinkError::Refused(_))), "{negative:?}");
    let mut rows = sink.rows(&key).await.unwrap();
    let version = rows
        .put(batch(Arc::new(Int64Array::from(vec![3]))), metadata(99, 30))
        .await;
    assert!(
        matches!(&version, Err(error) if !matches!(error, SinkError::Refused(_))),
        "{version:?}"
    );
    let mut rows = sink.rows(&key).await.unwrap();
    assert!(rows
        .put(batch(Arc::new(Int64Array::from(vec![3]))), metadata(2, 40))
        .await
        .is_ok());
}

/// A sink over real ingest that turns the steps it is given negative before they reach it: the converter and
/// ingest made to disagree, so that real ingest's typed refusal reaches the reader through its own lines.
struct Mangle {
    inner: Fr4Sink,
    bad: Arc<BTreeSet<i64>>,
}

struct MangleRows {
    inner: <Fr4Sink as FolderSink>::Rows,
    bad: Arc<BTreeSet<i64>>,
}

impl RankRows for MangleRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        let batch = match batch.schema().index_of("step") {
            Ok(at) if steps_of(&batch).iter().any(|step| self.bad.contains(step)) => {
                let steps = batch.column(at).as_any().downcast_ref::<Int64Array>().unwrap();
                let turned: Int64Array = steps
                    .iter()
                    .map(|step| step.map(|step| if self.bad.contains(&step) { -1 - step } else { step }))
                    .collect();
                let mut columns = batch.columns().to_vec();
                columns[at] = Arc::new(turned);
                RecordBatch::try_new(batch.schema(), columns).unwrap()
            }
            _ => batch,
        };
        self.inner.put(batch, metadata).await
    }
    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.acknowledged()
    }
    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.flush().await
    }
    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.inner.close().await
    }
}

impl FolderSink for Mangle {
    type Rows = MangleRows;
    async fn rows(&self, key: &RankKey) -> Result<MangleRows, SinkError> {
        Ok(MangleRows {
            inner: self.inner.rows(key).await?,
            bad: self.bad.clone(),
        })
    }
    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.inner.beat(key, bytes).await
    }
    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }
    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }
    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }
    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// One folder of 300 lines read into a store of its own through real ingest, the given steps turned negative on
/// their way (a typed refusal); its offset and its run's status (watchdog.json) once written.
async fn through_real_ingest(bad: &[i64]) -> (Saved, Value, Vec<i64>) {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-wd.rank0.jsonl");
    write_records(&path, "fr-wd", 0..300);
    end_marker(&path, "closed", size(&path));
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let sink = Arc::new(Mangle {
        inner: Fr4Sink::new(ingest.clone()),
        bad: Arc::new(bad.iter().copied().collect()),
    });
    let offsets = Arc::new(Memory::default());
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-wd".into(),
            rank: 0,
        },
        records_name("fr-wd.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        offsets.clone(),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(60), size(&path)).await;
    ingest.write_watchdog().await;
    let status: Value =
        serde_json::from_slice(&std::fs::read(store.join("runs/fr-wd/watchdog.json")).unwrap()).unwrap();
    let steps = stored(&store, "fr-wd").into_iter().map(|(_, step)| step).collect();
    (offsets.read("fr-wd.rank0.jsonl").await.unwrap().unwrap(), status, steps)
}

/// The paths where two JSON values differ.
fn differ(a: &Value, b: &Value, at: String, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for key in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                differ(
                    x.get(key).unwrap_or(&Value::Null),
                    y.get(key).unwrap_or(&Value::Null),
                    format!("{at}/{key}"),
                    out,
                );
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                differ(x, y, format!("{at}/{i}"), out);
            }
        }
        _ if a != b => out.push(at),
        _ => {}
    }
}

/// Round 5 through real ingest: four lines whose rows ingest refuses (typed) are found, left out and counted, the
/// rest stored; the run's status against the same folder read whole differs in nothing but the lines left out and
/// what the steps change, and its rows not newer stay 0.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_typed_refusals_through_real_ingest_leave_the_status_clean() {
    let bad = [100, 101, 102, 103];
    let (saved, status, steps) = through_real_ingest(&bad).await;
    let (whole, clean, all) = through_real_ingest(&[]).await;
    assert_eq!((saved.lines_left_out, whole.lines_left_out), (4, 0));
    assert_eq!(steps, (0..300).filter(|s| !bad.contains(s)).collect::<Vec<_>>());
    assert_eq!(all, (0..300).collect::<Vec<_>>());
    let mut paths = Vec::new();
    differ(&status, &clean, String::new(), &mut paths);
    eprintln!("status paths that differ: {paths:?}");
    // Every rows_not_newer of the status is there and 0 (round 4's held row put again made it 1 a line).
    fn not_newer(value: &Value, found: &mut Vec<Value>) {
        match value {
            Value::Object(map) => {
                for (key, value) in map {
                    if key == "rows_not_newer" {
                        found.push(value.clone());
                    }
                    not_newer(value, found);
                }
            }
            Value::Array(items) => items.iter().for_each(|item| not_newer(item, found)),
            _ => {}
        }
    }
    let mut found = Vec::new();
    not_newer(&status, &mut found);
    // The status writes it only when it is not 0: none written, or every one 0.
    assert!(found.iter().all(|value| value == &json!(0)), "{found:?} in {status}");
    for path in &paths {
        assert!(
            [
                "lines_left_out",
                "_at",
                "time",
                "seconds",
                "updated",
                "written",
                "store_id",
                "steps",
                "step"
            ]
            .iter()
            .any(|allowed| path.contains(allowed)),
            "{path} differs: {paths:?}"
        );
    }
}

/// Round 5: once ingest does not take rows, the tries come on the clock, 1 s doubling to 30 s, each drawn between
/// half and all of it, one put a try (here five tries in 32 s).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_the_waits_are_on_the_clock_doubling_with_jitter() {
    let (_dir, sink, _, progress, f) = refusing(500, [], false);
    sink.refuse_all.store(true, Ordering::SeqCst);
    let (stop, stopped) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(f.with_stop(stopped).run());
    tokio::time::sleep(Duration::from_secs(32)).await;
    stop.send(true).unwrap();
    let _ = task.await;
    let times = sink.modes.put_times.lock().unwrap().clone();
    let gaps: Vec<f64> = times.windows(2).map(|pair| (pair[1] - pair[0]).as_secs_f64()).collect();
    eprintln!("gaps between tries: {gaps:?}");
    assert!(gaps.len() >= 4 && gaps.len() <= 5, "{gaps:?}");
    let mut off = 0;
    for (i, gap) in gaps.iter().enumerate() {
        let wait = (1u64 << i).min(30) as f64;
        assert!(
            *gap >= wait * 0.5 - 0.05 && *gap <= wait + 0.3,
            "try {i}: {gap} s for a wait of {wait} s: {gaps:?}"
        );
        if (gap - wait).abs() > 0.05 {
            off += 1;
        }
    }
    assert!(off > 0, "no wait drawn below its whole: {gaps:?}");
    let problem = progress.snapshot().ranks[0].problem.clone().unwrap_or_default();
    assert!(
        problem.contains("waits: ingest refuses rows (since ") && problem.contains(" tries)"),
        "{problem}"
    );
}

/// Round 5, the review's third finding: a sink that refuses new rows but takes the ones it holds leaves nothing out:
/// the rank waits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r5_a_sink_that_takes_only_rows_it_holds_leaves_nothing_out() {
    let (dir, sink, offsets, progress, mut f) = refusing(1000, [], false);
    let path = dir.path().join("fr-refuse.rank0.jsonl");
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    sink.modes.refuse_new.store(true, Ordering::SeqCst);
    for step in 1000..2000 {
        append(&path, &line_of("fr-refuse", 0, 1, step));
    }
    let until = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let saved = offsets.read("fr-refuse.rank0.jsonl").await.unwrap().unwrap();
    assert_eq!(saved.lines_left_out, 0);
    assert_eq!(progress.snapshot().ranks[0].lines_left_out, 0);
    assert_eq!(watermarked(&sink), (0..1000).collect::<Vec<_>>());
    assert!(progress.snapshot().ranks[0]
        .problem
        .clone()
        .unwrap_or_default()
        .contains("waits: ingest refuses rows"));
    sink.modes.refuse_new.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(40), size(&path)).await;
    assert_eq!(watermarked(&sink), (0..2000).collect::<Vec<_>>());
}

/// The steps a stand-in took of one rank, by the step watermark as ingest keeps it.
fn watermarked_rank(sink: &StandIn, rank: i32) -> usize {
    let mut high = -1;
    let mut stored = 0;
    for event in sink.events() {
        if let Event::Batch { key, steps, .. } = event {
            if key.rank == rank {
                for step in steps {
                    if step > high {
                        stored += 1;
                        high = step;
                    }
                }
            }
        }
    }
    stored
}

/// The review's flapping sink: every row refused (untyped) for 0.5 s in each 2 s, at phase 0 or a random phase,
/// while `ranks` ranks of a folder get 5,000 lines each over 10 s; the refusals stop with the writing. For each of
/// `runs` runs side by side: no line left out, and every rank caught up within 35 s of the sink's last refusal
/// window. The worst catch-up, in seconds.
async fn flapping(runs: usize, ranks: i32, random_phase: bool) -> f64 {
    use std::hash::{BuildHasher, Hasher};
    let mut tasks = Vec::new();
    for run_index in 0..runs {
        tasks.push(tokio::spawn(async move {
            let dir = tempfile::tempdir().unwrap();
            let run_id = format!("fr-flap{run_index}");
            for rank in 0..ranks {
                std::fs::write(dir.path().join(format!("{run_id}.rank{rank}.jsonl")), "").unwrap();
            }
            let phase = if random_phase {
                let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
                hasher.write_usize(run_index);
                Duration::from_millis(hasher.finish() % 2000)
            } else {
                Duration::ZERO
            };
            let sink = Arc::new(StandIn::default());
            let start = std::time::Instant::now();
            let until = start + Duration::from_secs(10);
            *sink.modes.flap.lock().unwrap() = Some((start, phase, until));
            let offsets = Arc::new(Memory::default());
            let progress = Progress::default();
            let mut config = FolderConfig::new(dir.path());
            config.cores = Some(2);
            config.filesystem = Some(FsKind::Local);
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let reader = tokio::spawn(run(config, sink.clone(), offsets.clone(), progress.clone(), async {
                let _ = stopped.await;
            }));
            let folder = dir.path().to_path_buf();
            let (writer_run, writer_ranks) = (run_id.clone(), ranks);
            let writer = tokio::task::spawn_blocking(move || {
                for tick in 0..500 {
                    for rank in 0..writer_ranks {
                        let mut text = String::new();
                        for step in tick * 10..tick * 10 + 10 {
                            text.push_str(&line_of(&writer_run, rank, 1, step));
                        }
                        append(&folder.join(format!("{writer_run}.rank{rank}.jsonl")), &text);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
            writer.await.unwrap();
            let last_window = until;
            let deadline = last_window + Duration::from_secs(35);
            let caught_up = loop {
                if (0..ranks).all(|rank| watermarked_rank(&sink, rank) == 5000) {
                    break std::time::Instant::now();
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "run {run_index}: not caught up 35 s after the last refusal window: {:?}",
                    progress
                        .snapshot()
                        .ranks
                        .iter()
                        .map(|rank| (rank.rank, rank.bytes_stored, rank.problem.clone()))
                        .collect::<Vec<_>>()
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
            };
            let _ = stop.send(());
            let _ = reader.await;
            for rank in progress.snapshot().ranks {
                assert_eq!(rank.lines_left_out, 0, "run {run_index}, rank {}", rank.rank);
            }
            for rank in 0..ranks {
                if let Some(saved) = offsets.read(&format!("{run_id}.rank{rank}.jsonl")).await.unwrap() {
                    assert_eq!(saved.lines_left_out, 0, "run {run_index}, rank {rank}");
                }
            }
            caught_up.saturating_duration_since(last_window).as_secs_f64()
        }));
    }
    let mut worst: f64 = 0.0;
    for task in tasks {
        worst = worst.max(task.await.unwrap());
    }
    worst
}

/// Round 5, the review's first and second findings, five runs of each sink (the hundred are run by hand:
/// `r5_flapping_sinks_a_hundred_runs`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn r5_a_flapping_sink_leaves_nothing_out_and_every_rank_catches_up() {
    let (a, b, c, d) = tokio::join!(
        flapping(5, 1, false),
        flapping(5, 1, true),
        flapping(5, 8, false),
        flapping(5, 8, true)
    );
    eprintln!("worst catch-up after the last refusal window: {a:.1} {b:.1} {c:.1} {d:.1} s");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn r5_flapping_sinks_a_hundred_runs() {
    for (ranks, random) in [(1, false), (1, true), (8, false), (8, true)] {
        let worst = flapping(100, ranks, random).await;
        eprintln!("{ranks} rank(s), random phase {random}: 100 runs, worst catch-up {worst:.1} s");
    }
}

/// Round 5: a wait whose time is over with nothing to put (the file gone) parks the follower a poll at a time: the
/// thread that runs it uses next to no time (one that looped would use all of it).
#[test]
fn r5_a_wait_with_nothing_to_put_after_it_does_not_spin() {
    fn thread_cpu() -> Duration {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a valid, writable timespec for the call to fill.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut now) };
        Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
    }
    let used = std::thread::spawn(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("fr-spin.rank0.jsonl");
            write_records(&path, "fr-spin", 0..100);
            let sink = Arc::new(StandIn::default());
            sink.refuse_all.store(true, Ordering::SeqCst);
            let mut config = read_config(500);
            config.poll = Duration::from_millis(100);
            let f = Follower::new(
                RankKey {
                    run_id: "fr-spin".into(),
                    rank: 0,
                },
                records_name("fr-spin.rank0.jsonl").unwrap(),
                dir.path().to_path_buf(),
                sink.clone(),
                Arc::new(Memory::default()),
                shared(),
                config,
                Progress::default(),
                None,
            );
            let (stop, stopped) = tokio::sync::watch::channel(false);
            let task = tokio::spawn(f.with_stop(stopped).run());
            tokio::time::sleep(Duration::from_millis(200)).await;
            std::fs::remove_file(&path).unwrap();
            sink.refuse_all.store(false, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(1300)).await;
            let before = thread_cpu();
            tokio::time::sleep(Duration::from_secs(3)).await;
            let used = thread_cpu() - before;
            stop.send(true).unwrap();
            let _ = task.await;
            used
        })
    })
    .join()
    .unwrap();
    assert!(used < Duration::from_millis(300), "{used:?} of a thread's time in 3 s");
}

// --- Round 6: a rank that waits before any row of it is taken -----------------------------------------------------

/// A sink over real ingest that refuses every put of rows (untyped: ingest not taking rows now) while `refuse` is
/// set; beats, ends and liveness go through.
struct RefuseRows {
    inner: Fr4Sink,
    refuse: Arc<AtomicBool>,
}

struct RefuseRowsRows {
    inner: <Fr4Sink as FolderSink>::Rows,
    refuse: Arc<AtomicBool>,
}

impl RankRows for RefuseRowsRows {
    async fn put(&mut self, batch: RecordBatch, metadata: Value) -> Result<(), SinkError> {
        if self.refuse.load(Ordering::SeqCst) && batch.num_rows() > 0 {
            return Err(SinkError::Failed("Unavailable: no row is taken now".to_string()));
        }
        self.inner.put(batch, metadata).await
    }
    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.acknowledged()
    }
    async fn flush(&mut self) -> Result<Option<u64>, SinkError> {
        self.inner.flush().await
    }
    async fn close(self) -> Result<Option<u64>, SinkError> {
        self.inner.close().await
    }
}

impl FolderSink for RefuseRows {
    type Rows = RefuseRowsRows;
    async fn rows(&self, key: &RankKey) -> Result<RefuseRowsRows, SinkError> {
        Ok(RefuseRowsRows {
            inner: self.inner.rows(key).await?,
            refuse: self.refuse.clone(),
        })
    }
    async fn beat(&self, key: &RankKey, bytes: &[u8]) -> Result<bool, String> {
        self.inner.beat(key, bytes).await
    }
    async fn end(&self, key: &RankKey, end: Option<&Value>, attempt: Option<i64>) -> Result<bool, String> {
        self.inner.end(key, end, attempt).await
    }
    async fn liveness(&self, key: &RankKey, not_checked: Option<&str>) {
        self.inner.liveness(key, not_checked).await
    }
    async fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) {
        self.inner.lines_counted(key, skipped, left_out).await
    }
    fn writers(&self, key: &RankKey, files: &[String]) {
        self.inner.writers(key, files)
    }
}

/// A folder of one rank (`attempts`: the attempt of each line, in file order), its beat file of `beat_attempt`
/// and its end marker, read through real ingest that takes no row for 4 s: the run's status (watchdog.json) then,
/// and once rows are taken and the folder read whole, with the steps stored.
async fn waiting_from_the_first_put(attempts: &[i64], beat_attempt: i64) -> (Value, Value, Vec<(i64, i64)>) {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-end.rank0.jsonl");
    let text: String = attempts
        .iter()
        .enumerate()
        .map(|(step, attempt)| line_of("fr-end", 0, *attempt, step as i64))
        .collect();
    std::fs::write(&path, text).unwrap();
    beat_file(&path, beat_attempt, 1, json!({}));
    end_marker(&path, "closed", size(&path));
    // The end marker names the session that wrote it last, as the beat does.
    let end_path = records.join("fr-end.rank0.end.json");
    let mut end: Value = serde_json::from_slice(&std::fs::read(&end_path).unwrap()).unwrap();
    end["attempt"] = json!(beat_attempt);
    write_beside(&end_path, &end.to_string());
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let refuse = Arc::new(AtomicBool::new(true));
    let sink = Arc::new(RefuseRows {
        inner: Fr4Sink::new(ingest.clone()),
        refuse: refuse.clone(),
    });
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-end".into(),
            rank: 0,
        },
        records_name("fr-end.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        Arc::new(Memory::default()),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    let until = std::time::Instant::now() + Duration::from_secs(4);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    ingest.write_watchdog().await;
    let status = |store: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(store.join("runs/fr-end/watchdog.json")).unwrap()).unwrap()
    };
    let waiting = status(&store);
    refuse.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(40), size(&path)).await;
    ingest.write_watchdog().await;
    (waiting, status(&store), stored(&store, "fr-end"))
}

/// The review of round 5: a rank whose rows ingest refuses from the first put hands on its beat and its end while
/// it waits, when the file's first line names the attempt they name (so placing it first cannot put it ahead of an
/// older attempt's rows). The status then reads the rank as ended with its beat, and once rows are taken it holds
/// them all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r6_a_rank_waiting_before_any_row_hands_on_its_beat_and_end() {
    let (waiting, done, steps) = waiting_from_the_first_put(&[1; 50], 1).await;
    let rank = &waiting["ranks"][0];
    eprintln!("while waiting: {rank}");
    eprintln!("once read: {}", done["ranks"][0]);
    assert_eq!(rank["attempt"], json!(1), "{waiting}");
    assert!(
        !rank["ended"].is_null(),
        "the end is handed on while the rank waits: {waiting}"
    );
    assert!(
        !rank["heartbeat_age_seconds"].is_null(),
        "the beat is handed on while the rank waits: {waiting}"
    );
    assert_eq!(steps, (0..50).map(|step| (1, step)).collect::<Vec<_>>());
    assert_eq!(done["ranks"][0]["last_step"], json!(49), "{done}");
    assert!(!done["ranks"][0]["ended"].is_null(), "{done}");
}

/// The same with two attempts in the file and the beat of the second: nothing names an attempt for the rank while
/// no row is taken (the second placed first would be ahead of the first's rows), so the status still reads it
/// starting; once read, both attempts are stored in their order and the second is the rank's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r6_a_waiting_rank_with_two_attempts_names_none_before_its_rows() {
    let attempts: Vec<i64> = (0..50).map(|step| if step < 25 { 1 } else { 2 }).collect();
    let (waiting, done, steps) = waiting_from_the_first_put(&attempts, 2).await;
    eprintln!("while waiting: {}", waiting["ranks"][0]);
    eprintln!("once read: {}", done["ranks"][0]);
    assert!(waiting["ranks"][0]["ended"].is_null(), "{waiting}");
    assert!(waiting["ranks"][0]["heartbeat_age_seconds"].is_null(), "{waiting}");
    assert_eq!(
        steps,
        (0..50)
            .map(|step| (if step < 25 { 1 } else { 2 }, step))
            .collect::<Vec<_>>()
    );
    assert_eq!(done["ranks"][0]["attempt"], json!(2), "{done}");
}

// --- Round 7: the owner's decisions of Nov 29 on the start ---------------------------------------------------------

fn http_get(address: &str, path: &str) -> String {
    use std::io::{Read, Write};
    // A connect can find this machine's ephemeral ports spent for a moment (EADDRNOTAVAIL, seen once beside the
    // other tests of the file): tried again.
    let mut stream = (0..20)
        .find_map(|_| match std::net::TcpStream::connect(address) {
            Ok(stream) => Some(stream),
            Err(error) if error.kind() == std::io::ErrorKind::AddrNotAvailable => {
                std::thread::sleep(Duration::from_millis(250));
                None
            }
            Err(error) => panic!("{address}: {error}"),
        })
        .unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut answer = String::new();
    let _ = stream.read_to_string(&mut answer);
    answer
}

/// Whether Flight answers at `address`: a DoGet, which the server refuses as UNIMPLEMENTED (it takes DoPut only).
fn flight_answers(address: &str) -> bool {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let Ok(channel) = tonic::transport::Channel::from_shared(format!("http://{address}"))
            .unwrap()
            .connect()
            .await
        else {
            return false;
        };
        let mut client = arrow_flight::FlightClient::new(channel);
        match client.do_get(arrow_flight::Ticket::new("x")).await {
            Err(arrow_flight::error::FlightError::Tonic(status)) => status.code() == tonic::Code::Unimplemented,
            _ => false,
        }
    })
}

/// The address a line of a server's names after `prefix`.
fn address_after(said: &str, prefix: &str) -> String {
    said.lines()
        .find_map(|line| line.strip_prefix(prefix))
        .unwrap()
        .trim()
        .to_string()
}

/// A viewer started first, then an ingest server: the ingest server takes the store at once, twelve times.
#[test]
fn r7_a_viewer_then_an_ingest_server_takes_the_store() {
    let dir = homes();
    let store = dir.path().join("store");
    for round in 0..12 {
        let viewer = server_process(
            &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
            dir.path(),
        );
        let said = viewer.wait_said("a viewer of the store");
        let started = std::time::Instant::now();
        let ingest = server_process(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
        );
        let ingest_said = ingest.wait_said("listening on");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "round {round}: {:?}",
            started.elapsed()
        );
        assert!(
            !ingest_said.contains("read-only") && !ingest_said.contains("waiting up to"),
            "{ingest_said}"
        );
        let (code, ingest_said) = ingest.stop();
        assert_eq!(code, Some(0), "{ingest_said}");
        let (code, viewer_said) = viewer.stop();
        assert_eq!(code, Some(0), "{viewer_said}");
        assert!(
            !viewer_said.contains("listening on") && !said.contains("read-only:"),
            "{viewer_said}"
        );
    }
}

/// An ingest server started first, then a viewer: the viewer serves reads at once, takes no lock and waits for none.
#[test]
fn r7_an_ingest_server_then_a_viewer_serves_at_once() {
    let dir = homes();
    let store = dir.path().join("store");
    let ingest = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    ingest.wait_said("listening on");
    let started = std::time::Instant::now();
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = viewer.wait_said("http://");
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    assert!(
        !said.contains("waiting up to") && said.contains("a viewer of the store"),
        "{said}"
    );
    let address = address_after(&said, "tensorquill-server http on ");
    assert!(http_get(&address, "/healthz").starts_with("HTTP/1.1 200"), "{said}");
    assert_eq!(viewer.stop().0, Some(0));
    assert_eq!(ingest.stop().0, Some(0));
}

/// Two viewers of one store: both serve, and neither writes anything to it.
#[test]
fn r7_two_viewers_serve_and_write_nothing() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    let before = tree_of(&store);
    let one = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let two = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    for viewer in [&one, &two] {
        let said = viewer.wait_said("http://");
        let address = address_after(&said, "tensorquill-server http on ");
        // A store no server has written answers no health yet (the read API's section 6.3), and its runs are none.
        assert!(http_get(&address, "/v1/runs").starts_with("HTTP/1.1 200"), "{said}");
    }
    assert_eq!(one.stop().0, Some(0));
    assert_eq!(two.stop().0, Some(0));
    assert_eq!(tree_of(&store), before, "a viewer wrote into the store");
}

/// A viewer of a store not made yet: it serves, never makes the folder, and an ingest server started beside it makes
/// the store and takes it.
#[test]
fn r7_a_viewer_of_a_store_not_made_yet() {
    let dir = homes();
    let store = dir.path().join("store");
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = viewer.wait_said("http://");
    let address = address_after(&said, "tensorquill-server http on ");
    let health = http_get(&address, "/healthz");
    let runs = http_get(&address, "/v1/runs");
    eprintln!("a viewer of a store not made yet: /healthz {health:?}\n/v1/runs {runs:?}");
    // The read API's rule (its page, section 6.3): 503 while the store has not answered; its runs, none.
    assert!(health.starts_with("HTTP/1.1 503"), "{health}");
    assert!(runs.starts_with("HTTP/1.1 200"), "{runs}");
    assert!(!store.exists(), "the viewer made the store's folder");
    let ingest = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    let ingest_said = ingest.wait_said("listening on");
    assert!(!ingest_said.contains("read-only"), "{ingest_said}");
    assert!(store.join(store_lock::LOCK_FILE).is_file());
    let health = http_get(&address, "/healthz");
    eprintln!("once the store is made: /healthz {:?}", health.lines().next());
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");
    assert_eq!(ingest.stop().0, Some(0));
    assert_eq!(viewer.stop().0, Some(0));
}

/// A viewer's start lines: the read API's two on standard output, and one on standard error that says it is a viewer.
#[test]
fn r7_the_viewer_start_lines() {
    let dir = homes();
    let store = dir.path().join("store");
    let viewer = server_process_with(
        &["--store", store.to_str().unwrap(), "--http-listen", "127.0.0.1:0"],
        dir.path(),
        &[("SSH_CONNECTION", ""), ("SSH_TTY", "")],
    );
    viewer.wait_said("a viewer of the store");
    viewer.wait_said("http://");
    std::thread::sleep(Duration::from_millis(300));
    let (code, said) = viewer.stop();
    assert_eq!(code, Some(0), "{said}");
    let lines: Vec<&str> = said.lines().collect();
    assert_eq!(lines.len(), 3, "{said}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("tensorquill-server http on 127.0.0.1:")),
        "{said}"
    );
    assert!(lines.iter().any(|line| line.starts_with("http://127.0.0.1:")), "{said}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("tensorquill-server: a viewer of the store ")
                && line.contains("takes no ingest role")),
        "{said}"
    );
}

/// --help says what --listen and --http-listen make of a server.
#[test]
fn r7_help_says_who_ingests() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("--help")
        .output()
        .unwrap();
    let help = String::from_utf8_lossy(&out.stdout).replace('\n', " ");
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        help.contains("the server ingests, and takes the store's ingest lock"),
        "{help}"
    );
    assert!(
        help.contains("Without --listen and without --records the server is a viewer"),
        "{help}"
    );
}

/// A port in use is one line, exit 1, at once, on an existing store (one a server has used, its ingest.lock left)
/// and on a new one: nothing of the store touched, no lock file made.
#[test]
fn r7_a_busy_port_is_one_line_at_once() {
    let dir = homes();
    let used = dir.path().join("used");
    let first = server_process(
        &["--store", used.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    first.wait_said("listening on");
    assert_eq!(first.stop().0, Some(0));
    let bare = dir.path().join("bare");
    std::fs::create_dir_all(&bare).unwrap();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().to_string();
    for store in [used.clone(), bare.clone(), dir.path().join("new")] {
        let s = store.to_str().unwrap().to_string();
        for (args, flag) in [
            (vec!["--store", &s, "--listen", &port], "--listen"),
            (
                vec!["--store", &s, "--listen", "127.0.0.1:0", "--http-listen", &port],
                "--http-listen",
            ),
            (vec!["--store", &s, "--http-listen", &port], "--http-listen"),
        ] {
            let before = tree_of(dir.path());
            let modified = std::fs::metadata(&store).ok().and_then(|found| found.modified().ok());
            let started = std::time::Instant::now();
            let mut process = server_process(&args, dir.path());
            assert_eq!(
                process.exits_within(Duration::from_secs(10)),
                Some(1),
                "{args:?}: {}",
                process.said()
            );
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "{args:?}: {:?}",
                started.elapsed()
            );
            let line = format!("tensorquill-server: {port} is in use; to take a free port, give {flag} 127.0.0.1:0");
            assert_eq!(process.said(), line, "{args:?}");
            assert_eq!(tree_of(dir.path()), before, "{args:?}");
            assert_eq!(
                std::fs::metadata(&store).ok().and_then(|found| found.modified().ok()),
                modified,
                "{args:?}"
            );
        }
    }
    assert!(!bare.join(store_lock::LOCK_FILE).exists());
}

fn spawn_piped(args: &[&str], homes: &Path) -> std::process::Child {
    std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(args)
        .env("XDG_STATE_HOME", homes.join("state"))
        .env("XDG_CACHE_HOME", homes.join("cache"))
        .env("TMPDIR", homes.join("tmp"))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap()
}

fn stop_child(child: std::process::Child) -> (Option<i32>, String) {
    // SAFETY: a signal sent to the child this test started.
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let out = child.wait_with_output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// `tensorquill-server ... | head -1`: the address line read, the pipe closed, the server goes on serving: Flight and
/// /healthz answer 5 s later; the dropped lines are said once on standard error.
#[test]
fn r7_head_one_keeps_the_server_serving() {
    use std::io::BufRead;
    let dir = homes();
    let store = dir.path().join("store");
    let http = format!("127.0.0.1:{}", free_port());
    let mut child = spawn_piped(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    let mut first = String::new();
    std::io::BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut first)
        .unwrap();
    let flight = address_after(&first, "tensorquill-server listening on ");
    std::thread::sleep(Duration::from_secs(5));
    assert!(child.try_wait().unwrap().is_none(), "the server stopped");
    assert!(http_get(&http, "/healthz").starts_with("HTTP/1.1 200"));
    assert!(flight_answers(&flight));
    let (code, stderr) = stop_child(child);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        stderr.matches("standard output cannot be written").count() <= 1,
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
}

/// The pipe closed before the first line: the server serves all the same, and says it once.
#[test]
fn r7_a_pipe_closed_before_the_first_line_keeps_the_server_serving() {
    let dir = homes();
    let store = dir.path().join("store");
    let http = format!("127.0.0.1:{}", free_port());
    let mut child = spawn_piped(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    drop(child.stdout.take());
    std::thread::sleep(Duration::from_secs(5));
    assert!(child.try_wait().unwrap().is_none(), "the server stopped");
    assert!(http_get(&http, "/healthz").starts_with("HTTP/1.1 200"));
    let (code, stderr) = stop_child(child);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(
        stderr.matches("standard output cannot be written").count(),
        1,
        "{stderr}"
    );
}

/// `detect ... | true` and `detect ... | head -c 1`: a quiet exit 0, nothing on standard error.
#[test]
fn r7_detect_into_a_closed_pipe_is_a_quiet_exit() {
    use std::io::{Read, Write};
    let lines: String = (0..200).map(|step| line_of("fr-detect", 0, 1, step)).collect();
    let chunk = tensorquill_server::convert::convert_chunk(lines.as_bytes(), "fr-detect", 1000, 1 << 24).unwrap();
    let batch = chunk.converted.batch;
    let mut stream = Vec::new();
    {
        let mut writer = arrow::ipc::writer::StreamWriter::try_new(&mut stream, &batch.schema()).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }
    for (args, read_one) in [
        (vec!["detect"], false),
        (vec!["detect"], true),
        (vec!["detect", "--run"], false),
        (vec!["detect", "--run"], true),
    ] {
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(&args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        if !read_one {
            drop(stdout);
            child.stdin.take().unwrap().write_all(&stream).unwrap();
        } else {
            child.stdin.take().unwrap().write_all(&stream).unwrap();
            let mut one = [0u8; 1];
            stdout.read_exact(&mut one).unwrap();
            drop(stdout);
        }
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            (out.status.code(), stderr.as_ref()),
            (Some(0), ""),
            "{args:?}, one byte read {read_one}"
        );
    }
}

/// The owner's decision of Nov 29: ingest.lock on a filesystem without locks (forced by the debug build's seam) is
/// kept only if it is removed on exit: on a clean stop (SIGINT) and on SIGTERM it is gone; a SIGKILL leaves it, and
/// the next start, which finds no lock in it either way, runs and removes it at its own exit.
#[test]
fn r7_a_lock_file_without_locks_is_removed_on_exit() {
    let dir = homes();
    let store = dir.path().join("store");
    let file = store.join(store_lock::LOCK_FILE);
    let env = [("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")];
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGKILL] {
        let mut process = server_process_with(
            &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
            dir.path(),
            &env,
        );
        let said = process.wait_said("listening on");
        assert!(said.contains("without file locks"), "{said}");
        assert!(file.is_file());
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(process.child.id() as i32, signal) };
        let status = process.child.wait().unwrap();
        if signal == libc::SIGKILL {
            assert!(file.is_file(), "a SIGKILL leaves the lock file");
        } else {
            assert_eq!(status.code(), Some(0), "{}", process.said());
            assert!(!file.exists(), "signal {signal}: the lock file is left");
        }
    }
    // The next start after the SIGKILL: runs, and removes the file at its exit.
    let next = server_process_with(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
        &env,
    );
    next.wait_said("listening on");
    assert_eq!(next.stop().0, Some(0));
    assert!(!file.exists());
}

// --- Round 8: the review of round 7 -----------------------------------------------------------------------------------

/// The tests that start a server on the default Flight port, 127.0.0.1:50051, or hold it, one at a time: within
/// this file and across copies of it run at once (a lock on a file of the target's temporary folder, held while the
/// returned file is open).
fn default_port() -> std::fs::File {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(Path::new(env!("CARGO_TARGET_TMPDIR")).join("fr2-default-port.lock"))
        .unwrap();
    file.lock().unwrap();
    file
}

/// Whether a connection to `address` is accepted now.
fn accepts(address: &str) -> bool {
    std::net::TcpStream::connect_timeout(&address.parse().unwrap(), Duration::from_millis(200)).is_ok()
}

/// Review of round 7, finding 1: a restart with the same flags on a store without locks (forced) becomes the ingest
/// server: the lock file there may be held, so the port is tried again for the wait's 10 s.
#[test]
fn r8_a_same_flags_restart_without_locks_becomes_the_ingest_server() {
    let dir = homes();
    let store = dir.path().join("store");
    let port = format!("127.0.0.1:{}", free_port());
    let args = [
        "--store",
        store.to_str().unwrap(),
        "--listen",
        &port,
        "--catalog",
        "off",
    ];
    let env = [("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")];
    let first = server_process_with(&args, dir.path(), &env);
    first.wait_said("listening on");
    let mut second = server_process_with(&args, dir.path(), &env);
    std::thread::sleep(Duration::from_millis(1000));
    assert_eq!(
        second.child.try_wait().unwrap(),
        None,
        "the restart stopped: {}",
        second.said()
    );
    assert_eq!(first.stop().0, Some(0));
    let said = second.wait_said("listening on");
    assert!(!said.contains("is in use; to take a free port"), "{said}");
    assert_eq!(second.stop().0, Some(0));
}

/// Review of round 7, finding 2: a server asked to ingest on a store another server holds binds no port while it waits
/// for the lock (a sender is refused its connection, never left hanging), and after the wait serves reads read-only.
#[test]
fn r8_no_port_is_held_unserved_while_the_lock_is_waited_for() {
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let (flight, http) = (
        format!("127.0.0.1:{}", free_port()),
        format!("127.0.0.1:{}", free_port()),
    );
    let waiting = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    waiting.wait_said("waiting up to");
    let started = std::time::Instant::now();
    let mut accepted = Vec::new();
    while started.elapsed() < Duration::from_millis(9_000) {
        for address in [&flight, &http] {
            if accepts(address) {
                accepted.push(address.clone());
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        accepted.is_empty(),
        "connections accepted during the wait: {accepted:?}"
    );
    let said = waiting.wait_said("http on");
    assert!(said.contains("read-only"), "{said}");
    assert!(http_get(&http, "/v1/runs").starts_with("HTTP/1.1 200"), "{said}");
    assert!(!accepts(&flight), "a read-only server binds no Flight port");
    assert_eq!(waiting.stop().0, Some(0));
    assert_eq!(holder.stop().0, Some(0));
}

/// Review of round 7, finding 3: the bare server (--store alone) on a store another server holds binds nothing while
/// it waits, then stops with one line that names the store and says another server holds it.
#[test]
fn r8_the_bare_server_on_a_held_store_holds_no_port_and_stops_with_one_line() {
    let _port = default_port();
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let mut bare = server_process(&["--store", store.to_str().unwrap()], dir.path());
    bare.wait_said("waiting up to");
    std::thread::sleep(Duration::from_millis(2_000));
    assert!(
        !accepts("127.0.0.1:50051"),
        "the bare server holds the default port while it waits"
    );
    assert_eq!(bare.exits_within(Duration::from_secs(20)), Some(1), "{}", bare.said());
    let said = bare.said();
    let lines: Vec<&str> = said.lines().filter(|line| !line.contains("waiting up to")).collect();
    assert_eq!(lines.len(), 1, "{said}");
    assert!(
        lines[0].contains("another ingest server holds the store's lock") && lines[0].contains(store.to_str().unwrap()),
        "{said}"
    );
    assert_eq!(holder.stop().0, Some(0));
}

/// Review of round 7, finding 3: twenty bare restarts in a row, each beside the bare server it replaces, become the
/// ingest server.
#[test]
fn r8_twenty_bare_restarts_become_the_ingest_server() {
    let _port = default_port();
    let dir = homes();
    let store = dir.path().join("store");
    let args = ["--store", store.to_str().unwrap()];
    let mut current = server_process(&args, dir.path());
    current.wait_said("listening on 127.0.0.1:50051");
    for round in 0..20 {
        let next = server_process(&args, dir.path());
        std::thread::sleep(Duration::from_millis(300 + (round % 5) * 400));
        assert_eq!(current.stop().0, Some(0), "round {round}");
        let said = next.wait_said("listening on 127.0.0.1:50051");
        assert!(!said.contains("read-only"), "round {round}: {said}");
        current = next;
    }
    assert_eq!(current.stop().0, Some(0));
}

/// Review of round 7, finding 4: a viewer given a flag only an ingest server uses is refused at start, before any
/// port or line on standard output, naming the flag; --catalog off is a viewer's own.
#[test]
fn r8_a_viewer_refuses_the_flags_of_an_ingest_server() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    let s = store.to_str().unwrap();
    let cert = dir.path().join("cert.pem");
    std::fs::write(&cert, "x").unwrap();
    let c = cert.to_str().unwrap();
    for (extra, named) in [
        (vec!["--catalog", "/tmp/fr2-catalog.sqlite3"], "--catalog PATH"),
        (vec!["--silent-seconds", "5"], "--silent-seconds"),
        (vec!["--no-detect"], "--no-detect"),
        (vec!["--quota-mib", "8"], "--quota-mib"),
        (vec!["--flush-seconds", "1"], "--flush-seconds"),
        (vec!["--token", "t"], "--token"),
        (vec!["--allow-unauthenticated"], "--allow-unauthenticated"),
        (vec!["--tls-cert", c, "--tls-key", c], "--tls-cert, --tls-key"),
        (
            vec!["--watchdog-seconds", "1", "--no-detect"],
            "--watchdog-seconds, --no-detect",
        ),
    ] {
        let http = format!("127.0.0.1:{}", free_port());
        let mut args = vec!["--store", s, "--http-listen", &http];
        args.extend(extra.iter().copied());
        let mut process = server_process(&args, dir.path());
        assert_eq!(
            process.exits_within(Duration::from_secs(10)),
            Some(1),
            "{args:?}: {}",
            process.said()
        );
        let said = process.said();
        assert_eq!(said.lines().count(), 1, "{args:?}: {said}");
        assert!(
            said.contains(named) && said.contains("give --listen to ingest"),
            "{args:?}: {said}"
        );
        assert!(
            std::net::TcpListener::bind(&http).is_ok(),
            "{args:?}: its port was bound"
        );
    }
    let viewer = server_process(
        &["--store", s, "--http-listen", "127.0.0.1:0", "--catalog", "off"],
        dir.path(),
    );
    viewer.wait_said("a viewer of the store");
    assert_eq!(viewer.stop().0, Some(0));
}

/// Review of round 7, finding 4: every start error names its path, and a server that fails to start writes nothing
/// on standard output: a store path that is a file (for a viewer and for an ingest server), TLS files not there.
#[test]
fn r8_start_errors_name_their_path_and_print_nothing_on_standard_output() {
    let dir = homes();
    let file = dir.path().join("a-file");
    std::fs::write(&file, "x").unwrap();
    let f = file.to_str().unwrap();
    let missing = dir.path().join("no-cert.pem");
    let m = missing.to_str().unwrap();
    let store = dir.path().join("store");
    let s = store.to_str().unwrap();
    for (args, path) in [
        (vec!["--store", f, "--http-listen", "127.0.0.1:0"], f),
        (vec!["--store", f, "--listen", "127.0.0.1:0"], f),
        (
            vec!["--store", s, "--listen", "127.0.0.1:0", "--tls-cert", m, "--tls-key", m],
            m,
        ),
    ] {
        let child = spawn_piped(&args, dir.path());
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(path), "{args:?}: {stderr}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "", "{args:?}");
    }
}

/// Review of round 7, check 10 (by reading, confirmed here): with working locks, a start that fails on a store.json
/// it cannot read leaves ingest.lock in the store, by design (the file is the lock's, not a state), and the next start
/// on a good store.json takes it.
#[test]
fn r8_a_start_that_fails_on_a_bad_store_json_leaves_the_lock_file() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join("store.json"), "{not json").unwrap();
    let mut process = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(20)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(store.join(store_lock::LOCK_FILE).is_file());
    std::fs::remove_file(store.join("store.json")).unwrap();
    let next = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    let said = next.wait_said("listening on");
    assert!(!said.contains("read-only"), "{said}");
    assert_eq!(next.stop().0, Some(0));
}

/// Review of round 7, finding 6: standard error closed from the start, alone and with standard output: the server
/// serves, a sender's rows are stored, and SIGTERM is a clean stop.
#[test]
fn r8_a_closed_standard_error_does_not_stop_the_server() {
    for both in [false, true] {
        let dir = homes();
        let store = dir.path().join("store");
        let port: u16 = free_port();
        let listen = format!("127.0.0.1:{port}");
        let mut child = spawn_piped(
            &[
                "--store",
                store.to_str().unwrap(),
                "--listen",
                &listen,
                "--flush-seconds",
                "0.2",
            ],
            dir.path(),
        );
        drop(child.stderr.take());
        if both {
            drop(child.stdout.take());
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !accepts(&listen) {
            assert!(
                std::time::Instant::now() < deadline,
                "never listened (both closed: {both})"
            );
            assert_eq!(
                child.try_wait().unwrap(),
                None,
                "the server stopped (both closed: {both})"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        let sender = flight_sender(port, "fr-stderr");
        std::thread::sleep(Duration::from_millis(1_000));
        let last = sender.finish(Duration::from_secs(30));
        assert_eq!(
            stored_steps(&store, "fr-stderr"),
            (0..=last).collect::<Vec<_>>(),
            "both closed: {both}"
        );
        assert_eq!(
            child.try_wait().unwrap(),
            None,
            "the server stopped (both closed: {both})"
        );
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(0), "both closed: {both}");
    }
}

// --- Round 9: the review of round 6's follow.rs ----------------------------------------------------------------------

/// Review of round 6, finding 1: a rank with rows already taken that then waits on ingest reads active with its last
/// step (its beat handed on) while its newer rows wait, never finished early; once they are taken, finished with the
/// last of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r9_a_rank_waiting_after_rows_were_taken_is_not_finished_early() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store");
    let records = dir.path().join("records");
    std::fs::create_dir_all(&records).unwrap();
    let path = records.join("fr-end.rank0.jsonl");
    let text: String = (0..5).map(|step| line_of("fr-end", 0, 1, step)).collect();
    std::fs::write(&path, text).unwrap();
    beat_file(&path, 1, 1, json!({}));
    let ingest = ingest_live(&store);
    let _flusher = ingest.spawn_flusher();
    let refuse = Arc::new(AtomicBool::new(false));
    let sink = Arc::new(RefuseRows {
        inner: Fr4Sink::new(ingest.clone()),
        refuse: refuse.clone(),
    });
    let mut f = Follower::new(
        RankKey {
            run_id: "fr-end".into(),
            rank: 0,
        },
        records_name("fr-end.rank0.jsonl").unwrap(),
        records.clone(),
        sink,
        Arc::new(Memory::default()),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    drive_until(&mut f, Duration::from_secs(30), size(&path)).await;
    assert_eq!(stored(&store, "fr-end").len(), 5);
    let more: String = (5..10).map(|step| line_of("fr-end", 0, 1, step)).collect();
    append(&path, &more);
    end_marker(&path, "closed", size(&path));
    refuse.store(true, Ordering::SeqCst);
    let until = std::time::Instant::now() + Duration::from_secs(4);
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let status = |store: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(store.join("runs/fr-end/watchdog.json")).unwrap()).unwrap()
    };
    ingest.write_watchdog().await;
    let waiting = status(&store);
    let rank = &waiting["ranks"][0];
    eprintln!("while waiting with rows taken: {rank}");
    assert_ne!(rank["state"], json!("finished"), "{waiting}");
    assert!(rank["ended"].is_null(), "{waiting}");
    assert_eq!(rank["last_step"], json!(4), "{waiting}");
    assert!(!rank["heartbeat_age_seconds"].is_null(), "{waiting}");
    refuse.store(false, Ordering::SeqCst);
    drive_until(&mut f, Duration::from_secs(40), size(&path)).await;
    ingest.write_watchdog().await;
    let done = status(&store);
    eprintln!("once read: {}", done["ranks"][0]);
    assert_eq!(done["ranks"][0]["last_step"], json!(9), "{done}");
    assert!(!done["ranks"][0]["ended"].is_null(), "{done}");
}

/// Review of round 6, finding 2: the first line is read once for a waiting rank, whatever its length (a first line
/// over the look's 1 MiB was read at every waiting pass).
#[tokio::test]
async fn r9_a_waiting_rank_reads_its_first_line_once() {
    for big in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-big.rank0.jsonl");
        let pad = if big {
            "x".repeat(2 * 1024 * 1024)
        } else {
            String::new()
        };
        let first = format!(
            "{{\"schema_version\":1,\"run_id\":\"fr-big\",\"rank\":0,\"attempt\":1,\"step\":0,\"ts\":1.5,\"pad\":\"{pad}\"}}\n"
        );
        std::fs::write(&path, first + &line_of("fr-big", 0, 1, 1)).unwrap();
        beat_file(&path, 1, 1, json!({}));
        let sink = Arc::new(StandIn::default());
        sink.refuse_all.store(true, Ordering::SeqCst);
        let mut f = Follower::new(
            RankKey {
                run_id: "fr-big".into(),
                rank: 0,
            },
            records_name("fr-big.rank0.jsonl").unwrap(),
            dir.path().to_path_buf(),
            sink.clone(),
            Arc::new(Memory::default()),
            shared(),
            read_config(500),
            Progress::default(),
            None,
        );
        let until = std::time::Instant::now() + Duration::from_secs(3);
        let mut passes = 0;
        while std::time::Instant::now() < until {
            let _ = f.pass().await;
            passes += 1;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(passes > 20);
        assert_eq!(
            f.first_line_reads(),
            1,
            "a first line of {} bytes, {passes} passes",
            if big { "2 MiB" } else { "a few" }
        );
        // The small one names the beat's attempt: the beat is handed on while the rank waits.
        assert_eq!(sink.beats().is_empty(), big, "big first line: {big}");
    }
}

// --- Round 10: the review of round 8 ----------------------------------------------------------------------------------

/// Connections accepted at `address` while `process` runs, tried every 20 ms until it exits or `within` passes.
fn accepted_while_running(process: &mut ServerProcess, address: &str, within: Duration) -> usize {
    let deadline = std::time::Instant::now() + within;
    let mut accepted = 0;
    while std::time::Instant::now() < deadline && process.child.try_wait().unwrap().is_none() {
        if std::net::TcpStream::connect_timeout(&address.parse().unwrap(), Duration::from_millis(50)).is_ok() {
            accepted += 1;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    accepted
}

/// Review of round 8, finding 1: while either of its ports is still tried again, the server holds neither: on a store
/// without locks (forced) whose lock file is there, with a stranger on --http-listen, and with real locks, the holder
/// stopping at 1 s and a viewer on --http-listen. No connection is accepted on Flight, and the end is the page's line.
#[test]
fn r10_no_port_is_held_while_the_ports_are_tried_again() {
    // Without locks.
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join(store_lock::LOCK_FILE), "").unwrap();
    let stranger = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let http = stranger.local_addr().unwrap().to_string();
    let flight = format!("127.0.0.1:{}", free_port());
    let mut process = server_process_with(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
            "--catalog",
            "off",
        ],
        dir.path(),
        &[("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")],
    );
    let accepted = accepted_while_running(&mut process, &flight, Duration::from_secs(20));
    assert_eq!(
        process.exits_within(Duration::from_secs(5)),
        Some(1),
        "{}",
        process.said()
    );
    assert_eq!(
        accepted, 0,
        "Flight accepted {accepted} connections while --http-listen was tried again"
    );
    let line = format!("tensorquill-server: {http} is in use; to take a free port, give --http-listen 127.0.0.1:0");
    assert!(process.said().lines().any(|said| said == line), "{}", process.said());
    // With locks: the holder stops at 1 s, a viewer holds the read API's port.
    let dir = homes();
    let store = dir.path().join("store");
    let holder = server_process(
        &["--store", store.to_str().unwrap(), "--listen", "127.0.0.1:0"],
        dir.path(),
    );
    holder.wait_said("listening on");
    let http = format!("127.0.0.1:{}", free_port());
    let viewer = server_process(
        &["--store", store.to_str().unwrap(), "--http-listen", &http],
        dir.path(),
    );
    viewer.wait_said("a viewer of the store");
    let flight = format!("127.0.0.1:{}", free_port());
    let mut process = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
        ],
        dir.path(),
    );
    process.wait_said("waiting up to");
    std::thread::sleep(Duration::from_millis(1_000));
    assert_eq!(holder.stop().0, Some(0));
    let accepted = accepted_while_running(&mut process, &flight, Duration::from_secs(20));
    assert_eq!(
        process.exits_within(Duration::from_secs(5)),
        Some(1),
        "{}",
        process.said()
    );
    assert_eq!(
        accepted, 0,
        "Flight accepted {accepted} connections while --http-listen was tried again"
    );
    assert_eq!(viewer.stop().0, Some(0));
}

/// Review of round 8, finding 2: TLS files that are there and are not PEM are refused before any port, any line on
/// standard output and anything of the store, naming both flags and paths.
#[test]
fn r10_tls_files_that_are_not_pem_are_refused_before_anything() {
    let dir = homes();
    let (cert, key) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
    std::fs::write(&cert, "not a certificate").unwrap();
    std::fs::write(&key, "not a key").unwrap();
    let store = dir.path().join("store");
    let before = tree_of(dir.path());
    let child = spawn_piped(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
            "--tls-cert",
            cert.to_str().unwrap(),
            "--tls-key",
            key.to_str().unwrap(),
        ],
        dir.path(),
    );
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "", "{stderr}");
    assert!(
        stderr.contains("--tls-cert") && stderr.contains(cert.to_str().unwrap()),
        "{stderr}"
    );
    assert!(
        stderr.contains("--tls-key") && stderr.contains(key.to_str().unwrap()),
        "{stderr}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    assert_eq!(tree_of(dir.path()), before, "the start made something: {stderr}");
}

/// Review of round 8, finding 3: on a store without locks (forced), a start that gave up (its port in use by the live
/// server for the whole wait) leaves the lock file the live server relies on, so that server's same-flags restart
/// still becomes the ingest server.
#[test]
fn r10_a_start_that_gave_up_leaves_the_live_servers_lock_file() {
    let dir = homes();
    let store = dir.path().join("store");
    let port = format!("127.0.0.1:{}", free_port());
    let args = [
        "--store",
        store.to_str().unwrap(),
        "--listen",
        &port,
        "--catalog",
        "off",
    ];
    let env = [("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")];
    let live = server_process_with(&args, dir.path(), &env);
    live.wait_said("listening on");
    let mut gave_up = server_process_with(&args, dir.path(), &env);
    assert_eq!(
        gave_up.exits_within(Duration::from_secs(30)),
        Some(1),
        "{}",
        gave_up.said()
    );
    assert!(
        store.join(store_lock::LOCK_FILE).is_file(),
        "the start that gave up removed the live server's lock file"
    );
    let restart = server_process_with(&args, dir.path(), &env);
    std::thread::sleep(Duration::from_millis(1_000));
    assert_eq!(live.stop().0, Some(0));
    let said = restart.wait_said("listening on");
    assert!(!said.contains("to take a free port"), "{said}");
    assert_eq!(restart.stop().0, Some(0));
    assert!(
        !store.join(store_lock::LOCK_FILE).exists(),
        "the ingest server's exit removes it"
    );
}

/// Round 11: the ports tried again on IPv6 ([::1]): no connection taken on Flight while the read API's port is held by
/// a stranger, then, once it is let go, both bound and served.
#[test]
fn r11_ports_tried_again_on_ipv6_are_held_by_none_then_served() {
    let dir = homes();
    let store = dir.path().join("store");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(store.join(store_lock::LOCK_FILE), "").unwrap();
    let stranger = std::net::TcpListener::bind("[::1]:0").unwrap();
    let http = stranger.local_addr().unwrap().to_string();
    let flight = std::net::TcpListener::bind("[::1]:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .to_string();
    let mut process = server_process_with(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &flight,
            "--http-listen",
            &http,
            "--catalog",
            "off",
        ],
        dir.path(),
        &[("TENSORQUILL_TEST_STORE_NO_LOCKS", "1")],
    );
    let accepted = accepted_while_running(&mut process, &flight, Duration::from_secs(3));
    assert_eq!(
        accepted, 0,
        "Flight accepted {accepted} connections on [::1] while --http-listen was tried again"
    );
    drop(stranger);
    let said = process.wait_said("http on");
    assert!(said.contains(&format!("listening on {flight}")), "{said}");
    assert!(http_get(&http, "/healthz").starts_with("HTTP/1.1 200"), "{said}");
    assert!(flight_answers(&flight));
    assert_eq!(process.stop().0, Some(0));
}

// --- Round 12: the review of rounds 9 to 11 ---------------------------------------------------------------------------

/// A records file for rank 0 of fr-end, of `attempt`'s lines `steps` (the first padded to `pad` bytes), with its beat
/// file and, when `end`, its end marker, all of `attempt`; written by a rename over the path unless `in_place`.
fn session_file(path: &Path, attempt: i64, steps: std::ops::Range<i64>, pad: usize, end: bool, in_place: bool) {
    let mut text = String::new();
    for step in steps {
        if text.is_empty() && pad > 0 {
            text.push_str(&format!(
                "{{\"schema_version\":1,\"run_id\":\"fr-end\",\"rank\":0,\"attempt\":{attempt},\"step\":{step},\"ts\":1.5,\"pad\":\"{}\"}}\n",
                "x".repeat(pad)
            ));
        } else {
            text.push_str(&line_of("fr-end", 0, attempt, step));
        }
    }
    if in_place {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        file.write_all(text.as_bytes()).unwrap();
    } else {
        let scratch = path.with_extension("scratch");
        std::fs::write(&scratch, text).unwrap();
        std::fs::rename(&scratch, path).unwrap();
    }
    beat_file(path, attempt, 1, json!({}));
    let end_path = path.with_file_name("fr-end.rank0.end.json");
    if end {
        end_marker(path, "closed", size(path));
        let mut marker: Value = serde_json::from_slice(&std::fs::read(&end_path).unwrap()).unwrap();
        marker["attempt"] = json!(attempt);
        write_beside(&end_path, &marker.to_string());
    } else {
        let _ = std::fs::remove_file(&end_path);
    }
}

/// Passes of a follower whose rows ingest refuses (untyped) for `within`; the attempts of the ends it handed on.
async fn waiting_passes<S: FolderSink, O: Offsets>(f: &mut Follower<S, O>, within: Duration) {
    let until = std::time::Instant::now() + within;
    while std::time::Instant::now() < until {
        let _ = f.pass().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn ends_handed(sink: &StandIn) -> Vec<Option<i64>> {
    sink.events()
        .into_iter()
        .filter_map(|event| match event {
            Event::End(_, Some(_), attempt) => Some(attempt),
            _ => None,
        })
        .collect()
}

fn waiting_follower(dir: &Path) -> (Arc<StandIn>, Follower<StandIn, Memory>) {
    let sink = Arc::new(StandIn::default());
    sink.refuse_all.store(true, Ordering::SeqCst);
    let f = Follower::new(
        RankKey {
            run_id: "fr-end".into(),
            rank: 0,
        },
        records_name("fr-end.rank0.jsonl").unwrap(),
        dir.to_path_buf(),
        sink.clone(),
        Arc::new(Memory::default()),
        shared(),
        read_config(500),
        Progress::default(),
        None,
    );
    (sink, f)
}

/// Review of rounds 9 to 11, findings 1 and 2: a rank waiting with no row taken whose records file is replaced (its
/// first line over 1 MiB, then a short one) hands on the replacing file's end while it waits, as the page has it.
#[tokio::test]
async fn r12_a_replaced_file_has_its_first_line_read_again_while_waiting() {
    for pad in [2 * 1024 * 1024, 0] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fr-end.rank0.jsonl");
        session_file(&path, 1, 0..5, pad, false, false);
        let (sink, mut f) = waiting_follower(dir.path());
        waiting_passes(&mut f, Duration::from_millis(1_500)).await;
        assert!(ends_handed(&sink).is_empty());
        session_file(&path, 2, 0..3, 0, true, false);
        waiting_passes(&mut f, Duration::from_millis(1_500)).await;
        assert_eq!(ends_handed(&sink), vec![Some(2)], "first line of {pad} bytes replaced");
        assert!(watermarked(&sink).is_empty(), "no row taken while ingest refuses them");
    }
}

/// The same with a file replaced by one whose first line names the same attempt: nothing changes, its end is handed
/// on once.
#[tokio::test]
async fn r12_a_file_replaced_by_the_same_attempt_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    session_file(&path, 1, 0..5, 0, true, false);
    let (sink, mut f) = waiting_follower(dir.path());
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(ends_handed(&sink), vec![Some(1)]);
    session_file(&path, 1, 0..5, 0, true, false);
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(ends_handed(&sink), vec![Some(1)]);
    assert_eq!(f.first_line_reads(), 2, "read again for the file that replaced it");
}

/// A file truncated to nothing and written again in place (the same inode) by another attempt, and a file replaced
/// twice between two passes: the last file's first line is the one read.
#[tokio::test]
async fn r12_a_file_rewritten_in_place_or_replaced_twice_is_read_as_it_is_now() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fr-end.rank0.jsonl");
    session_file(&path, 1, 0..5, 0, false, false);
    let (sink, mut f) = waiting_follower(dir.path());
    waiting_passes(&mut f, Duration::from_millis(1_000)).await;
    std::fs::write(&path, "").unwrap();
    waiting_passes(&mut f, Duration::from_millis(300)).await;
    session_file(&path, 2, 0..5, 0, true, true);
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(
        ends_handed(&sink),
        vec![Some(2)],
        "truncated and written again in place"
    );
    session_file(&path, 3, 0..4, 0, false, false);
    session_file(&path, 4, 0..2, 0, true, false);
    waiting_passes(&mut f, Duration::from_millis(1_500)).await;
    assert_eq!(
        ends_handed(&sink),
        vec![Some(2), Some(4)],
        "replaced twice between two passes"
    );
}

/// Review of rounds 9 to 11, item 3: one port given to --listen and --http-listen is refused by the flags' names at
/// once, before the store is looked at.
#[test]
fn r12_one_port_for_flight_and_the_read_api_is_refused_at_once() {
    let dir = homes();
    let store = dir.path().join("store");
    let port = format!("127.0.0.1:{}", free_port());
    let before = tree_of(dir.path());
    let started = std::time::Instant::now();
    let mut process = server_process(
        &[
            "--store",
            store.to_str().unwrap(),
            "--listen",
            &port,
            "--http-listen",
            &port,
        ],
        dir.path(),
    );
    assert_eq!(
        process.exits_within(Duration::from_secs(10)),
        Some(1),
        "{}",
        process.said()
    );
    assert!(started.elapsed() < Duration::from_secs(3));
    let said = process.said();
    assert_eq!(said.lines().count(), 1, "{said}");
    assert!(
        said.contains("--listen") && said.contains("--http-listen") && said.contains("name one port"),
        "{said}"
    );
    assert_eq!(tree_of(dir.path()), before);
}

/// Round 12, measured by hand (`--ignored --nocapture`, alone): 50 ranks whose rows ingest refuses, each file's first
/// line 2 MiB with a beat file of its attempt, followed for 30 s with the server's 1 s poll: the process's CPU time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn r12_fifty_waiting_ranks_measured() {
    fn cpu() -> f64 {
        // SAFETY: a valid, writable rusage for getrusage(2) to fill.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6;
        t(usage.ru_utime) + t(usage.ru_stime)
    }
    let dir = tempfile::tempdir().unwrap();
    let mut tasks = Vec::new();
    let (stop, stopped) = tokio::sync::watch::channel(false);
    for rank in 0..50 {
        let folder = dir.path().join(format!("r{rank}"));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("fr-end.rank0.jsonl");
        session_file(&path, 1, 0..5, 2 * 1024 * 1024, false, false);
        let sink = Arc::new(StandIn::default());
        sink.refuse_all.store(true, Ordering::SeqCst);
        let mut config = read_config(500);
        config.poll = Duration::from_secs(1);
        let f = Follower::new(
            RankKey {
                run_id: "fr-end".into(),
                rank: 0,
            },
            records_name("fr-end.rank0.jsonl").unwrap(),
            folder,
            sink,
            Arc::new(Memory::default()),
            shared(),
            config,
            Progress::default(),
            None,
        );
        tasks.push(tokio::spawn(f.with_stop(stopped.clone()).run()));
    }
    tokio::time::sleep(Duration::from_secs(3)).await;
    let before = cpu();
    tokio::time::sleep(Duration::from_secs(30)).await;
    let used = cpu() - before;
    stop.send(true).unwrap();
    for task in tasks {
        let _ = task.await;
    }
    println!("50 waiting ranks, first lines of 2 MiB: {used:.2} s of CPU in 30 s");
}
