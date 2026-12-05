//! The staging files a create of a ledger entry or of the probe leaves on local disk when the server is killed in the
//! middle of it (`<object>#<n>`, `LocalFileSystem`'s): `remove_staging` removes them as it removes a part's, and
//! leaves any other file in a ledger folder.

use tensorquill_server::storage::remove_staging;

#[test]
fn a_ledger_entrys_and_the_probes_staging_files_are_removed() {
    let folder = tempfile::tempdir().unwrap();
    let root = folder.path();
    let ledger = root.join("runs/r/rank=0/attempt=1/ledger");
    std::fs::create_dir_all(&ledger).unwrap();
    let staged = ledger.join("00000000000000000007.json#1");
    let other = ledger.join("notes.txt#1");
    let entry = ledger.join("00000000000000000006.json");
    let probe = root.join("create-probe-0123456789abcdef0123456789abcdef.json#1");
    for path in [&staged, &other, &entry, &probe] {
        std::fs::write(path, b"x").unwrap();
    }
    let swept = remove_staging(root);
    assert!(!staged.exists() && !probe.exists(), "{swept:?}");
    assert!(other.exists() && entry.exists());
    assert_eq!(swept.removed.len(), 2, "{swept:?}");
}
