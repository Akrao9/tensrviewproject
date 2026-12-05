//! `--exit-with-parent` (Nov 30, 2026): a server whose parent ends stops as at SIGTERM,
//! within about a second: its last flush is stored, every status of its runs says it stopped, and the store's lock
//! is free for the next server. A program of its own because, on Linux, it makes itself the subreaper of the
//! orphaned server to read its exit status, which is a setting of the whole process.

#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const RUN: &str = "ewp";
const STEPS: usize = 20;

fn records(folder: &Path) {
    std::fs::create_dir_all(folder).unwrap();
    let mut file = std::fs::File::create(folder.join(format!("{RUN}.rank0.jsonl"))).unwrap();
    for step in 0..STEPS {
        writeln!(
            file,
            r#"{{"schema_version": 1, "run_id": "{RUN}", "rank": 0, "attempt": 1, "step": {step}, "ts": {step}.0, "grad_norm": 1.0}}"#
        )
        .unwrap();
    }
}

/// Stops the server `pid` when dropped if it is still running (SIGKILL), so that a test that fails, or one that only
/// signals it, leaves no server behind: the servers here are orphans of a shell, whose parent is then process 1.
struct Reaped(i32);

impl Drop for Reaped {
    fn drop(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while alive(self.0) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if alive(self.0) {
            // SAFETY: the pid is the server this test started, still alive.
            unsafe {
                libc::kill(self.0, libc::SIGKILL);
            }
        }
    }
}

fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 checks that the process exists and sends nothing.
    unsafe { libc::kill(pid, 0) == 0 }
}

/// The last step of the parts stored for the run's rank 0, from their names.
fn last_stored(store: &Path) -> Option<i64> {
    let rank = store.join("runs").join(RUN).join("rank=0");
    let mut last = None;
    for attempt in std::fs::read_dir(rank).ok()?.flatten() {
        let Ok(parts) = std::fs::read_dir(attempt.path()) else {
            continue; // the rank's attempts.json
        };
        for part in parts.flatten() {
            let name = part.file_name().to_string_lossy().into_owned();
            if let Some(step) = name.strip_suffix(".parquet").and_then(|n| n.rsplit('-').next()) {
                last = last.max(step.parse::<i64>().ok());
            }
        }
    }
    last
}

#[test]
fn a_server_whose_parent_ends_stops_as_at_sigterm_with_its_last_flush_stored() {
    #[cfg(target_os = "linux")]
    // SAFETY: a flag of this process; the orphaned server is then given to it, so its exit status can be read.
    unsafe {
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
    }
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    let store = dir.path().join("store");
    let log = dir.path().join("server.log");
    records(&folder);
    // A shell that starts the server in the background, says its pid and ends 3 s later: the server's parent ends.
    // --flush-seconds 600: no part is written before the stop, so what is stored is the stop's last flush.
    let shell = Command::new("sh")
        .arg("-c")
        .arg(r#""$0" "$@" --exit-with-parent=$$ >"$SERVER_LOG" 2>&1 & echo $!; sleep 3"#)
        .arg(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--records"])
        .arg(&folder)
        .arg("--store")
        .arg(&store)
        .args([
            "--flush-seconds",
            "600",
            "--watchdog-seconds",
            "0.5",
            "--catalog",
            "off",
        ])
        .env("SERVER_LOG", &log)
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .output()
        .unwrap();
    let pid: i32 = String::from_utf8_lossy(&shell.stdout).trim().parse().unwrap();
    let _reaped = Reaped(pid);
    let ended = Instant::now();
    #[cfg(target_os = "linux")]
    let status = {
        let mut status = 0;
        // SAFETY: waits for the orphaned server, which this process now reaps; `status` outlives the call.
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
        status
    };
    while alive(pid) {
        assert!(
            ended.elapsed() < Duration::from_secs(10),
            "the server outlived its parent by 10 s"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let took = ended.elapsed();
    #[cfg(target_os = "linux")]
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "status {status:#x}"
    );
    let said = std::fs::read_to_string(&log).unwrap();
    assert!(
        said.contains("the process that started it has ended (--exit-with-parent): stopping"),
        "{said}"
    );
    assert!(!said.contains("panicked"), "{said}");
    assert!(took < Duration::from_secs(5), "stopped {took:?} after its parent ended");
    assert_eq!(last_stored(&store), Some(STEPS as i64 - 1), "{said}");
    let status: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("runs").join(RUN).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(status["server_running"], false, "{status}");
    // The lock is free: the next server on the store starts at once.
    let mut next = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--listen", "127.0.0.1:0", "--store"])
        .arg(&store)
        .args(["--catalog", "off"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(next.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.starts_with("tensorquill-server listening on "), "{line:?}");
    next.kill().unwrap();
    next.wait().unwrap();
}

/// A server told a parent that is not its own (the supervisor ended before the server started watching) stops at
/// once, as at SIGTERM, and exits 0.
#[test]
fn a_server_whose_named_parent_is_not_its_parent_stops_at_once() {
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    records(&folder);
    let began = Instant::now();
    let done = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("--records")
        .arg(&folder)
        .arg("--store")
        .arg(dir.path().join("store"))
        .args(["--catalog", "off", "--exit-with-parent=1"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&done.stderr);
    assert!(done.status.success(), "{:?} {said}", done.status);
    assert!(said.contains("(--exit-with-parent): stopping"), "{said}");
    assert!(began.elapsed() < Duration::from_secs(10), "{:?}", began.elapsed());
}

#[test]
fn without_the_flag_a_server_outlives_its_parent() {
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    records(&folder);
    let shell = Command::new("sh")
        .arg("-c")
        .arg(r#""$0" "$@" >/dev/null 2>&1 & echo $!"#)
        .arg(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("--records")
        .arg(&folder)
        .arg("--store")
        .arg(dir.path().join("store"))
        .args(["--catalog", "off"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .output()
        .unwrap();
    let pid: i32 = String::from_utf8_lossy(&shell.stdout).trim().parse().unwrap();
    // Until Dec 5, 2026 the server was sent SIGTERM and not waited for: one still stopping when the test process
    // ended stayed, a child of process 1 (found by the review of lane S2). It is now waited for, and killed past 10 s.
    let _reaped = Reaped(pid);
    std::thread::sleep(Duration::from_secs(2));
    let running = alive(pid);
    // SAFETY: stops the server this test started; the pid is that process's while it is alive.
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    assert!(
        running,
        "a server without --exit-with-parent stopped when its parent ended"
    );
}
