//! The real binary: the bearer token, bad requests, SIGTERM and SIGKILL, a public bind, the duration flags and
//! `--silent-factor`, and a stream error said on standard error.

use super::*;

#[tokio::test]
async fn a_wrong_bearer_token_is_unauthenticated() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), Some("s3cret")).await;
    for token in [None, Some("wrong"), Some("s3cret-and-more")] {
        let mut put = open_as(&server, RUN, 0, token).await;
        put.send(batch(0, 0..5), 5).await;
        assert_eq!(put.ack().await, Err(Code::Unauthenticated));
    }
    let mut put = open_as(&server, RUN, 0, Some("s3cret")).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.finish().await, vec![5]);
    assert_eq!(stored_steps(dir.path())[&0], [0, 1, 2, 3, 4]);
}

#[tokio::test]
async fn bad_requests_are_invalid_argument() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;

    let mut put = open_as(&server, "../escape", 0, None).await;
    put.send(batch(0, 0..5), 5).await;
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));

    let mut put = open(&server, 0).await;
    // Version 2 is protocol 5's (wave AL), 3 the proof's (lane S2, Dec 2026); 4 is read by no server.
    let version_4 = format!("{{\"schema_version\":4,\"run_id\":\"{RUN}\",\"rank\":0,\"end_byte_offset\":5}}");
    put.send_with_metadata(batch(0, 0..5), version_4).await;
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));

    let mut put = open(&server, 0).await;
    put.send(batch(1, 0..5), 5).await; // rows of rank 1 on rank 0's stream
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));

    assert!(part_files(dir.path()).is_empty());
}

/// A run ID becomes a folder's name in the store, and a folder's name holds at most 255 bytes (on Linux and
/// macOS): a longer one is refused at the descriptor with INVALID_ARGUMENT and the reason, as the read API
/// already takes no such run ID. Until Dec 2, 2026 it was taken there and, on this local-disk store, failed at
/// the write as UNAVAILABLE, which reads as an outage. One of 255 bytes is stored.
#[tokio::test]
async fn a_run_id_longer_than_a_folder_name_is_invalid_argument() {
    async fn put_of(server: &TestServer, run_id: &str) -> Put {
        let mut put = open_as(server, run_id, 0, None).await;
        let rows = RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int32Array::from(vec![1; 5])),
                Arc::new(StringArray::from(vec![run_id; 5])),
                Arc::new(Int32Array::from(vec![0; 5])),
                Arc::new(Int64Array::from((0..5).collect::<Vec<i64>>())),
                Arc::new(Float64Array::from(vec![0.5; 5])),
                Arc::new(StringArray::from(vec!["{}"; 5])),
            ],
        )
        .unwrap();
        let metadata = format!(
            "{{\"schema_version\":1,\"run_id\":\"{run_id}\",\"rank\":0,\"min_step\":null,\"max_step\":null,\"end_byte_offset\":5}}"
        );
        put.send_with_metadata(rows, metadata).await;
        put
    }
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    for length in [256, 300] {
        let mut put = put_of(&server, &"r".repeat(length)).await;
        assert_eq!(
            put.ack().await,
            Err(Code::InvalidArgument),
            "a run ID of {length} bytes"
        );
    }
    assert!(part_files(dir.path()).is_empty());
    let put = put_of(&server, &"r".repeat(255)).await;
    assert_eq!(put.finish().await, vec![5]);
    assert_eq!(part_files(dir.path()).len(), 1);
}

/// The real binary: `SIGTERM` must write what is buffered before the process exits, and only
/// then the last status, so the last `watchdog.json` covers the last part stored. (Until Nov 18, 2026 the
/// stopped status was written before the buffers were. Until Nov 30, 2026 the server's own detectors also
/// judged that part before the last status, and this test asked for its `incidents.json`.)
#[cfg(unix)]
#[tokio::test]
async fn sigterm_flushes_buffered_rows_before_exit() {
    use std::io::{BufRead, BufReader};

    let dir = tempfile::tempdir().unwrap();
    // A part only at the end of a stream or at shutdown; the status rewritten every 0.1 s.
    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args([
            "--listen",
            "127.0.0.1:0",
            "--flush-seconds",
            "3600",
            "--watchdog-seconds",
            "0.1",
        ])
        .arg("--store")
        .arg(dir.path())
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let address = line.trim().rsplit(' ').next().unwrap().to_string();

    let mut put = open_at(&format!("http://{address}"), RUN, 0, None).await;
    put.send(batch(0, 0..50), 4242).await;
    // The server has the rows once its status names their last step. Waited for, not slept on:
    // a signal sent before the rows arrive would find nothing to write.
    let status_path = dir.path().join("runs").join(RUN).join("watchdog.json");
    until_within("the batch taken", SLOW_BOUND, || {
        json_file(&status_path)["ranks"][0]["last_step"] == 49
    })
    .await;
    assert!(
        put.no_ack_within(Duration::from_millis(200)).await,
        "50 steps are only buffered"
    );
    assert!(part_files(dir.path()).is_empty());
    let live = json_file(&status_path);
    assert_eq!(live["server_running"], true);
    assert!(run_state_codes(&live).contains(&"no_steps".to_string()), "{live}");

    assert!(Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap()
        .success());
    let status = tokio::task::spawn_blocking(move || child.wait().unwrap())
        .await
        .unwrap();
    assert!(status.success(), "{status}");
    assert_eq!(stored_steps(dir.path())[&0], (0..50).collect::<Vec<_>>());
    assert_eq!(
        part_names(dir.path()),
        ["runs/run-a/rank=0/attempt=0/part-00000000-00000049.parquet"]
    );
    // The last status was written after that part: it says the server stopped, with rank 0 at its last step.
    // No judge reported (a bare server), so the rank is not judged, and the run state says why.
    let stopped = json_file(&status_path);
    assert_eq!(
        (stopped["summary"].as_str(), stopped["server_running"].as_bool()),
        (Some("server_stopped"), Some(false))
    );
    assert_eq!(stopped["ranks"][0]["last_step"], 49, "{stopped}");
    let unknown = stopped["run_state"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .find(|reason| reason["code"] == "ranks_unknown")
        .cloned()
        .unwrap_or_else(|| panic!("no ranks_unknown: {stopped}"));
    assert!(
        unknown["detail"]
            .as_str()
            .unwrap()
            .contains("python -m tensorquill serve"),
        "{stopped}"
    );
}

/// The binary refuses to listen beyond loopback with no token and no explicit flag.
#[test]
fn the_binary_refuses_an_unauthenticated_public_bind() {
    let dir = tempfile::tempdir().unwrap();
    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args(["--listen", "0.0.0.0:0", "--store"])
        .arg(dir.path())
        .env_remove("TENSORQUILL_TOKEN")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("TENSORQUILL_TOKEN"));
}

/// Beyond loopback with a token and no TLS, the server serves and says once that the token travels in cleartext; on
/// loopback it says nothing of it (from Dec 2, 2026).
#[test]
fn a_token_beyond_loopback_without_tls_is_said_once_at_start() {
    use std::io::{BufRead, BufReader, Read};
    for (listen, said) in [("0.0.0.0:0", true), ("127.0.0.1:0", false)] {
        let dir = tempfile::tempdir().unwrap();
        let state_home = tempfile::tempdir().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state_home.path())
            .env("TENSORQUILL_TOKEN", "s3cret-of-at-least-thirty-two-chars")
            .args(["--listen", listen, "--catalog", "off", "--store"])
            .arg(dir.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(line.starts_with("tensorquill-server listening on "), "{line}");
        // SAFETY: a signal sent to the child this test started.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        let mut stderr = String::new();
        child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        assert!(child.wait().unwrap().success(), "{stderr}");
        assert_eq!(
            stderr.matches("travels in cleartext").count(),
            usize::from(said),
            "{listen}: {stderr}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The watchdog across a restart, on local disk.

/// A server process that is killed when dropped, so a failed assertion leaves none running.
struct Reaped(std::process::Child);

impl Reaped {
    fn kill(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for Reaped {
    fn drop(&mut self) {
        self.kill();
    }
}

/// The real binary, killed with SIGKILL: its last file stays, and the next one takes the run up
/// with a fresh window for its rank.
#[cfg(unix)]
#[tokio::test]
async fn the_binary_killed_with_sigkill_takes_its_run_up_with_a_fresh_window() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    let launch = || {
        // A state folder of the test's own: no catalog in the user's state folder.
        let state_home = tempfile::tempdir().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state_home.path())
            .args([
                "--listen",
                "127.0.0.1:0",
                "--silent-seconds",
                "1",
                "--critical-seconds",
                "2",
            ])
            .args(["--watchdog-seconds", "0.2", "--store"])
            .arg(dir.path())
            .env_remove("TENSORQUILL_TOKEN")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let address = format!("http://{}", line.trim().rsplit(' ').next().unwrap());
        (Reaped(child), address)
    };
    let (mut child, address) = launch();
    let mut put = open_at(&address, RUN, 0, None).await;
    put.send_with_metadata(batch(0, 0..10), world_metadata(0, 1, 50)).await;
    let path = dir.path().join("runs").join(RUN).join("watchdog.json");
    // Quiet for longer than the floor: stalled. Wait for the file to say so.
    let mut before = serde_json::Value::Null;
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(bytes) = std::fs::read(&path) {
            before = serde_json::from_slice(&bytes).unwrap_or_default();
            if before["summary"] == "stalled" {
                break;
            }
        }
    }
    assert_eq!(before["summary"], "stalled", "{before}");
    child.kill();
    drop(put);
    // The file as the dead server left it: the first newer one is the new server's, and its quiet
    // time is compared with this one (a dead server writes nothing more).
    let before: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(before["summary"], "stalled");
    let quiet_before = before["ranks"][0]["seconds_since_progress"].as_f64().unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await; // an outage longer than the floor and than the bound below

    let (_child, address) = launch(); // restores before it listens
    let mut first = serde_json::Value::Null;
    for _ in 0..100 {
        if let Ok(bytes) = std::fs::read(&path) {
            let status: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
            if status["written_at_ms"].as_i64() > before["written_at_ms"].as_i64() {
                first = status;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // The first file the new server wrote has no stall: the rank has a fresh window from the
    // restart (decided Nov 17, 2026). It shows the quiet time it had.
    assert_eq!(first["server_running"], true, "{first}");
    assert_eq!(first["summary"], "active");
    assert_eq!(first["incidents"], serde_json::json!([]));
    assert_eq!(first["ranks"][0]["state"], "reconnecting");
    assert_eq!(first["ranks"][0]["last_step"], 9);
    let quiet = first["ranks"][0]["seconds_since_progress"].as_f64().unwrap();
    assert!(
        quiet >= quiet_before && quiet < quiet_before + 1.5,
        "{quiet_before} -> {quiet}: the outage must not count"
    );
    // A sender comes back and steps on: the run is active again.
    let mut put = open_at(&address, RUN, 0, None).await;
    put.send_with_metadata(batch(0, 10..20), world_metadata(0, 1, 90)).await;
    let mut active = false;
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        active = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|status| status["summary"] == "active" && status["ranks"][0]["last_step"] == 19);
        if active {
            break;
        }
    }
    assert!(active);
    drop(put);
}

// --- Lane V6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// RS15. A duration flag that is not a number of seconds the server can hold (NaN, negative,
/// infinite, too large, or too large once turned into the refresh time or hours) and a quota whose
/// bytes overflow are refused with a message naming the flag. They panicked with exit code 101.
#[test]
fn a_duration_flag_out_of_range_is_refused_with_its_name() {
    let dir = tempfile::tempdir().unwrap();
    for (flag, named) in [
        ("--flush-seconds=NaN", "--flush-seconds"),
        ("--store-retry-seconds=-1", "--store-retry-seconds"),
        ("--silent-seconds=inf", "--silent-seconds"),
        ("--critical-seconds=1e20", "--critical-seconds"),
        ("--pause-seconds=-0.5", "--pause-seconds"),
        ("--start-seconds=nan", "--start-seconds"),
        ("--watchdog-seconds=1e19", "--watchdog-seconds"), // three times it is too long
        ("--watchdog-seconds=1e-10", "--watchdog-seconds"), // above 0 and shorter than 10 ms
        ("--abandon-hours=1e300", "--abandon-hours"),
        ("--quota-mib=18446744073709551615", "--quota-mib"),
    ] {
        // A state folder of the test's own: no catalog in the user's state folder.
        let state_home = tempfile::tempdir().unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .env("XDG_STATE_HOME", state_home.path())
            .args(["--listen", "127.0.0.1:0", flag, "--store"])
            .arg(dir.path())
            .env_remove("TENSORQUILL_TOKEN")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            matches!(output.status.code(), Some(1 | 2)),
            "{flag}: {:?} {stderr}",
            output.status
        );
        assert!(
            stderr.contains(named) && !stderr.contains("panicked"),
            "{flag}: {stderr}"
        );
    }
}

/// RS15. Zero is a valid value of every duration flag: the server starts and stops cleanly.
#[cfg(unix)]
#[tokio::test]
async fn zero_is_a_valid_duration_for_every_flag() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args(["--listen", "127.0.0.1:0"])
        .args([
            "--flush-seconds=0",
            "--silent-seconds=0",
            "--critical-seconds=0",
            "--pause-seconds=0",
            "--start-seconds=0",
            "--watchdog-seconds=0",
            "--store-retry-seconds=0",
            "--abandon-hours=0",
        ])
        .arg("--store")
        .arg(dir.path())
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.starts_with("tensorquill-server listening on"), "{line:?}");
    assert!(Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap()
        .success());
    let output = tokio::task::spawn_blocking(move || child.wait_with_output().unwrap())
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "{:?} {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

/// RUST-18. A stream that ends in an error is counted, and the binary says so on stderr with the
/// run, rank and code, without the bytes the sender sent.
#[cfg(unix)]
#[tokio::test]
async fn a_stream_error_is_counted_and_logged_without_its_payload() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    assert_eq!(server.ingest.stream_errors(), 0);
    let mut put = open(&server, 0).await;
    put.send_with_metadata(batch(0, 0..10), "{\"end_byte_offset\":\"SECRET-PAYLOAD\"}".into())
        .await;
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));
    assert_eq!(server.ingest.stream_errors(), 1);

    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0", "--store"])
        .arg(dir.path())
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let address = line.trim().rsplit(' ').next().unwrap().to_string();
    let mut put = open_at(&format!("http://{address}"), RUN, 3, None).await;
    put.send_with_metadata(batch(3, 0..10), "{\"end_byte_offset\":\"SECRET-PAYLOAD\"}".into())
        .await;
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));
    assert!(Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap()
        .success());
    let output = tokio::task::spawn_blocking(move || child.wait_with_output().unwrap())
        .await
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    let logged: Vec<&str> = stderr.lines().filter(|line| line.contains("stream")).collect();
    assert_eq!(logged.len(), 1, "{stderr}");
    assert!(
        logged[0].contains("run-a rank 3") && logged[0].contains("code InvalidArgument"),
        "{stderr}"
    );
    assert!(!stderr.contains("SECRET-PAYLOAD"), "{stderr}");
}

// --- Lane X6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// Starts the binary with `flags`. `None` when it started (it printed the line it listens on):
/// it is then killed. Otherwise its exit code and stderr.
#[cfg(unix)]
fn exit_of_the_binary_with(flags: &[&str]) -> Option<(Option<i32>, String)> {
    use std::io::{BufRead, BufReader, Read};
    let dir = tempfile::tempdir().unwrap();
    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0"])
        .args(flags)
        .arg("--store")
        .arg(dir.path())
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    if line.starts_with("tensorquill-server listening on") {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    let status = child.wait().unwrap();
    let mut stderr = String::new();
    child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
    Some((status.code(), stderr))
}

/// RS15's open part. A `--silent-factor` the watchdog cannot use is refused at startup, naming the
/// flag. Until Nov 19, 2026 the server started with any number: NaN or a negative one left the
/// floor alone, as 0 does, and `inf` made every rank with a cadence never silent, never critical.
/// 0 (the floor alone, which the SDK's tests use) and any finite number above 1 start.
#[cfg(unix)]
#[test]
fn a_silent_factor_the_watchdog_cannot_use_is_refused_at_startup() {
    for bad in ["NaN", "inf", "-inf", "-1", "-0.5", "0.5", "1", "1e400"] {
        let flag = format!("--silent-factor={bad}");
        let Some((code, stderr)) = exit_of_the_binary_with(&[&flag]) else {
            panic!("{flag}: the server started");
        };
        assert_eq!(code, Some(2), "{flag}: {stderr}");
        assert!(
            stderr.contains("--silent-factor") && !stderr.contains("panicked"),
            "{flag}: {stderr}"
        );
    }
    for good in ["0", "1.5", "5", "1000"] {
        let flag = format!("--silent-factor={good}");
        assert_eq!(
            exit_of_the_binary_with(&[&flag]),
            None,
            "{flag}: the server did not start"
        );
    }
}
