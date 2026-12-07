use super::*;

#[test]
fn a_staging_name_is_an_object_name_and_a_number() {
    for (staging, object) in [
        ("part-00000000-00000004.parquet#1", "part-00000000-00000004.parquet"),
        ("watchdog.json#12", "watchdog.json"),
        ("exp%231.rank0.jsonl.json#3", "exp%231.rank0.jsonl.json"),
        ("store.json#0", "store.json"),
    ] {
        assert_eq!(staged_object(staging), Some(object), "{staging}");
    }
    for kept in [
        "part-00000000-00000004.parquet",
        "notes#abc",
        "#1",
        "x#",
        "x#1a",
        "x#-1",
        "x# 1",
    ] {
        assert_eq!(staged_object(kept), None, "{kept}");
    }
}

/// Only the server's own objects' staging files, in the folders it writes them in, are removed: another
/// program's `Invoice#2`, `notes.txt#1` and `a#b#3` beside the store, a look-alike in `runs/` whose object
/// name the server never writes, a folder, a link, and a store nested in this one are left (a check of Dec 4,
/// 2026 found every one of the first three removed).
#[test]
fn only_the_servers_own_staging_files_are_removed() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let write = |path: &str, text: &[u8]| {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    let staged = [
        "store.json#1",
        "runs/r/watchdog.json#2",
        "runs/r/run.json#1",
        "runs/r/rank=0/incidents.json#1",
        "runs/r/rank=0/attempts.json#4",
        "runs/r/rank=0/attempt=1/part-00000005-00000009.parquet#1",
        "runs/r/rank=0/attempt=1/scalars-00000000-00000004.parquet#2",
        "folder/r.rank0.jsonl.json#1",
        "folder/exp%231.rank0.jsonl.gz.json#5",
        // Runs named as a store's markers are runs, not nested stores.
        "runs/store.json/watchdog.json#1",
        "runs/ingest.lock/rank=0/incidents.json#1",
        "runs/r/rank=10/attempt=0/part-00000000-00000004.parquet#1",
    ];
    let left = [
        "runs/r/rank=0/attempt=1/part-00000000-00000004.parquet",
        "docs/Invoice#2",
        "docs/sub/notes.txt#1",
        "docs/a#b#3",
        "runs/r/notes.txt#1",
        // Only store.json is written at the root, and nothing directly in runs/.
        "Invoice#2",
        "part-0-9.parquet#1",
        "runs/watchdog.json#1",
        "runs/r/incidents.json#1",
        // Ranks and attempts as the server never writes them.
        "runs/r/rank=007/incidents.json#1",
        "runs/r/rank=+0/incidents.json#1",
        "runs/r/rank=0/attempt=-1/part-00000000-00000004.parquet#1",
        "runs/r/rank=0/attempt=01/part-00000000-00000004.parquet#1",
        "runs/r/rank=0/attempt=1/legacy.parquet#1",
        "runs/r/rank=0/attempt=1/part-00000000-00000004.json#1",
        "runs/r/rank=0/watchdog.json#1",
        "runs/r/rank=x/incidents.json#1",
        "runs/bad id/watchdog.json#1",
        "folder/notes.json#1",
        "store.json#x",
        "runs/r/notes#abc",
        "runs/r/folder#3/inside",
        // A store nested in this one: its own server's staging files.
        "runs/nested/store.json",
        "runs/nested/watchdog.json#1",
        "sub/ingest.lock",
        "sub/runs/r/watchdog.json#1",
    ];
    for path in staged.iter().chain(&left) {
        write(path, b"x");
    }
    std::fs::create_dir_all(root.join("runs/r/watchdog.json#9")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(root.join("docs/a#b#3"), root.join("runs/r/run.json#7")).unwrap();
    let swept = remove_staging(root);
    let mut expected: Vec<std::path::PathBuf> = staged.iter().map(std::path::PathBuf::from).collect();
    expected.sort();
    assert_eq!(swept.removed, expected);
    assert!(swept.failed.is_empty() && swept.unlisted.is_empty(), "{swept:?}");
    for path in left {
        assert!(root.join(path).is_file(), "{path} was removed");
    }
    assert!(root.join("runs/r/watchdog.json#9").is_dir());
    #[cfg(unix)]
    assert!(std::fs::symlink_metadata(root.join("runs/r/run.json#7")).is_ok());
    let line = swept.line().unwrap();
    assert!(
        line.contains("removed 12 staging files") && line.contains("and 9 more"),
        "{line}"
    );
    assert_eq!(remove_staging(root).line(), None);
}

#[test]
fn the_line_names_three_and_says_folders_not_listed_apart() {
    let swept = StagingSwept {
        removed: (1..=5).map(|n| std::path::PathBuf::from(format!("x#{n}"))).collect(),
        failed: vec![],
        unlisted: vec![],
    };
    let line = swept.line().unwrap();
    assert!(
        line.contains("removed 5 staging files") && line.contains("x#3, and 2 more"),
        "{line}"
    );
    assert!(!line.contains("x#4"), "{line}");
    let swept = StagingSwept {
        unlisted: vec![("runs/r".into(), "Permission denied".into())],
        ..StagingSwept::default()
    };
    let line = swept.line().unwrap();
    assert!(
        line.contains("removed 0 staging files")
            && line.contains("1 folder could not be listed")
            && line.contains("runs/r: Permission denied")
            && !line.contains("could not be removed"),
        "{line}"
    );
}

/// A folder that cannot be listed is said as one, not as a staging file that could not be removed.
#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_listed_is_said_as_a_folder() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("runs/r");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join("watchdog.json#1"), b"x").unwrap();
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o000)).unwrap();
    let swept = remove_staging(dir.path());
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o755)).unwrap();
    if std::fs::read_dir(&run).is_ok() && swept.unlisted.is_empty() && swept.removed.len() == 1 {
        return; // run as root, which lists any folder: nothing to see here
    }
    assert!(swept.removed.is_empty() && swept.failed.is_empty(), "{swept:?}");
    assert_eq!(swept.unlisted.len(), 1, "{swept:?}");
    assert!(swept.line().unwrap().contains("1 folder could not be listed"));
}

/// A root that cannot be listed is said as `.`, not as an empty path.
#[cfg(unix)]
#[test]
fn a_root_that_cannot_be_listed_is_said_as_a_dot() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("store");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o000)).unwrap();
    let swept = remove_staging(&root);
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
    if swept.unlisted.is_empty() {
        return; // run as root, which lists any folder: nothing to see here
    }
    let line = swept.line().unwrap();
    assert!(line.contains("(.: ") && !line.contains("(: "), "{line}");
}

/// What lands on disk for a records file whose name holds a `#`: `object_store` writes it as `%23`, so the
/// offset object's name holds none, and its staging file's `#` is the only one.
#[tokio::test]
async fn an_offset_object_of_a_name_with_a_hash_holds_none_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let store = object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap();
    let offsets = crate::folder::offset::OffsetStore::new(Arc::new(store), Path::default());
    let location = offsets.location("exp#1.rank0.jsonl");
    let local = object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap();
    local.put(&location, PutPayload::from_static(b"{}")).await.unwrap();
    let names: Vec<String> = std::fs::read_dir(dir.path().join("folder"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(names, ["exp%231.rank0.jsonl.json"]);
    assert!(Written::Offsets.writes(&names[0]));
}
