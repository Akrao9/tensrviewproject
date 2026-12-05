//! Lane S2, round 4 (Dec 5, 2026, after the review of the joined tip): a part that cannot be opened no longer stalls
//! its rank. A stored object the store refuses to give (permission denied on its get) is unreadable, as one whose
//! fetched bytes do not decode: its rows are unproven, one finding names it, and the step watermark comes from the
//! objects' names; a failure of the store itself (a timeout, a connection, a 5xx) is still UNAVAILABLE, tried again.

use serde_json::{json, Value};

use super::support::*;
use crate::lane_aa3_support;

/// The review's sequence: rows 0 to 19 stored, the server stopped, the part made unreadable (mode 000), the server
/// started again; rows 20 to 29, sent from the saved offset, are stored and acknowledged, and a replay of 0 to 19 is
/// unproven, with one finding naming the part. With the part readable again (mode 644) and another restart, the same
/// replay is replayed.
#[cfg(unix)]
#[tokio::test]
async fn a_part_the_store_will_not_give_is_unreadable_and_stalls_nothing() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let source = Source::plain((0..30).map(|n| step(n, 0.5)).collect());
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 0, 20).await;
        let reply = put.reply().await.unwrap();
        assert_eq!(verdicts(&reply), [20, 0, 0, 0, 0, 0], "{reply}");
    }
    let parts = objects(dir.path(), ATTEMPT);
    assert_eq!(parts, ["part-00000000-00000019.parquet"]);
    let part = attempt_dir(dir.path(), ATTEMPT).join(&parts[0]);
    let mode = |bits: u32| std::fs::set_permissions(&part, std::fs::Permissions::from_mode(bits)).unwrap();
    mode(0o000);
    if std::fs::read(&part).is_ok() {
        mode(0o644);
        eprintln!("skipped: this user reads a file of mode 000 (root)");
        return;
    }
    {
        let server = lane_aa3_support::start(dir.path()).await;
        let mut put = open(&server, true).await;
        source.send(&mut put, 20, 30).await;
        let reply = put.reply().await.expect("rows past the unreadable part are taken");
        assert_eq!(reply["end_byte_offset"].as_i64(), Some(source.starts[30]), "{reply}");
        assert_eq!(verdicts(&reply), [10, 0, 0, 0, 0, 0], "{reply}");
        source.send(&mut put, 0, 20).await;
        let reply = put.reply().await.expect("a replay over the unreadable part is judged");
        assert_eq!(verdicts(&reply), [0, 0, 0, 0, 0, 20], "{reply}");
    }
    let found = findings(dir.path(), ATTEMPT);
    let of_object: Vec<&Value> = found.iter().filter(|finding| finding.get("step").is_none()).collect();
    assert_eq!(
        of_object,
        vec![&json!({"kind": "unproven", "attempt": ATTEMPT, "file": "part-00000000-00000019.parquet"})],
        "{found:?}"
    );
    mode(0o644);
    let server = lane_aa3_support::start(dir.path()).await;
    let mut put = open(&server, true).await;
    source.send(&mut put, 0, 20).await;
    let reply = put.reply().await.unwrap();
    assert_eq!(verdicts(&reply), [0, 20, 0, 0, 0, 0], "{reply}");
    assert_eq!(
        objects(dir.path(), ATTEMPT),
        ["part-00000000-00000019.parquet", "part-00000020-00000029.parquet"]
    );
}
