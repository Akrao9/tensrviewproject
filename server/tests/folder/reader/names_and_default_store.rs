//! Names (sections 1.1, 5.2 and 7) and the default store (section 3), at the library level and through the
//! binary.

use super::*;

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

// --- Round 2: what the review found, through the reader as a whole -------------------------------------------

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
    let Some(dir) = default_store_homes() else {
        return;
    };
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

// --- Round 4: what the review of round 3's binary found ---------------------------------------------------------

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

/// Review finding 10: the default-store route through the binary, its cache folder outside any temporary folder:
/// a restart finds the same store, two records folders of one name get two stores, a refusal leaves nothing.
#[test]
fn r4_the_default_store_route_through_the_binary() {
    let Some(dir) = default_store_homes() else {
        return;
    };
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
