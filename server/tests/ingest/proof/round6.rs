//! Lane S2, round 6 (Dec 5, 2026): the scalar-only twin of the review's part with no ledger folder taken up while the
//! attempt's folder is mode 644. Scalar rows 0 to 9 stored, the ledger folder removed (a crash between the first
//! object and the first entry), the folder 644 at take-up: a replay of 0 to 4 is refused; once the folder is 755 the
//! same replay must not be stored a second time.

use std::time::Duration;

use super::review5::client;
use super::support::*;

#[cfg(unix)]
fn chmod(path: &std::path::Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn scalar_rows_without_a_ledger_folder_taken_up_while_644_are_not_stored_twice() {
    let dir = tempfile::tempdir().unwrap();
    let src = Source::plain((0..10).map(|n| scalar(n, n, 0.5)).collect());
    {
        let server = crate::lane_aa3_support::start(dir.path()).await;
        let mut a = client(&server.address).await;
        a.send(&src, 0, 10).await;
        let (_, error, _) = a.finish().await;
        assert!(error.is_none(), "{error:?}");
        server.ingest.shutdown().await.unwrap();
    }
    let folder = attempt_dir(dir.path(), ATTEMPT);
    assert_eq!(objects(dir.path(), ATTEMPT), ["scalars-00000000-00000009.parquet"]);
    std::fs::remove_dir_all(folder.join("ledger")).unwrap();
    chmod(&folder, 0o644);
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let mut b = client(&server.address).await;
    b.send(&src, 0, 5).await;
    let during = b.next(Duration::from_secs(10)).await;
    eprintln!("scalar replay while 644: {during:?}");
    chmod(&folder, 0o755);
    let mut c = client(&server.address).await;
    c.send(&src, 0, 5).await;
    let after = c.next(Duration::from_secs(10)).await;
    eprintln!("scalar replay after 755: {after:?}");
    let _ = c.finish().await;
    server.ingest.shutdown().await.unwrap();
    assert_eq!(
        objects(dir.path(), ATTEMPT),
        ["scalars-00000000-00000009.parquet"],
        "scalar rows stored a second time"
    );
}
