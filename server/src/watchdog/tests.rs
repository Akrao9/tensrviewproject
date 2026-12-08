//! The unit tests of `watchdog.rs`, moved out of its inline `mod tests`; they use everything of the parent
//! (`use super::*`).

use super::*;
use crate::storage::AttemptOrder;

#[test]
fn a_stopped_ranks_stack_becomes_stuck_at_the_way_python_reads_it() {
    // The same cases as `test_watchdog.py`: Python's `stuck_at` is the reference.
    let site = "/venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py";
    let frame = |function: &str, file: &str, line: i64| json!({"function": function, "file": file, "line": line});
    let stack = |frames: Vec<Value>| {
        json!({"still_seconds": 140.0, "unchanged_seconds": 95.0, "threads": [
            {"name": "loader", "main": false, "frames": [frame("get", "/job/data.py", 3)]},
            {"name": "MainThread", "main": true, "frames": frames},
        ]})
    };
    let rank = |rank: i64, state: &str, stack: Value| json!({"rank": rank, "state": state, "severity": "warning", "last_step": 9, "stack": stack});
    let status =
        |ranks: Vec<Value>| json!({"summary": "stalled", "ranks": ranks, "missing_ranks": [], "written_at_ms": 7});
    let mut own = frame(
        "replica_spread",
        "/venv/lib/python3.12/site-packages/tensorquill/distributed.py",
        150,
    );
    own["own"] = json!(true);
    let hit = &incidents(&status(vec![
        rank(
            0,
            "silent",
            stack(vec![
                frame("all_reduce", site, 2940),
                frame("train_step", "/job/train.py", 88),
            ]),
        ),
        rank(1, "unresponsive", Value::Null),
        rank(
            2,
            "silent",
            stack(vec![
                frame("all_gather", site, 3100),
                own,
                frame("loop", "/job/tensorquill/run.py", 7),
            ]),
        ),
        rank(3, "active", stack(vec![frame("step", "/job/train.py", 1)])),
    ]))[0];
    assert_eq!(
        hit["stuck_at"],
        json!([
            {"rank": 0, "function": "all_reduce", "file": site, "line": 2940, "still_seconds": 140.0, "unchanged_seconds": 95.0,
             "caller": {"function": "train_step", "file": "/job/train.py", "line": 88}},
            {"rank": 2, "function": "all_gather", "file": site, "line": 3100, "still_seconds": 140.0, "unchanged_seconds": 95.0,
             "caller": {"function": "loop", "file": "/job/tensorquill/run.py", "line": 7},
             "in_tensorquill": {"function": "replica_spread", "file": "/venv/lib/python3.12/site-packages/tensorquill/distributed.py", "line": 150}},
        ])
    );
    assert!(hit["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .all(|rank| rank.get("stack").is_none()));
    // A stack that is not one gives no `stuck_at`, and nothing else changes.
    for bad in [
        json!("frames"),
        json!([]),
        json!({}),
        json!({"threads": "x"}),
        json!({"threads": [{"main": true}]}),
        json!({"threads": [{"main": true, "frames": []}]}),
        json!({"threads": [{"main": true, "frames": [{"line": 3}, 7]}]}),
        json!({"threads": [{"main": false, "frames": [{"file": "a.py"}]}]}),
        json!({"threads": [{"main": 1, "frames": [{"file": "a.py"}]}]}),
    ] {
        let hit = &incidents(&status(vec![rank(0, "silent", bad)]))[0];
        assert!(hit.get("stuck_at").is_none(), "{hit}");
    }
    // Names and numbers that are not: `?` for the function, the seconds left out.
    let odd = json!({"still_seconds": true, "unchanged_seconds": "9", "threads": [{"main": true, "frames": [{"file": "a.py", "function": 7}]}]});
    assert_eq!(
        incidents(&status(vec![rank(0, "silent", odd)]))[0]["stuck_at"],
        json!([{"rank": 0, "function": "?", "file": "a.py", "line": null}])
    );
}

#[test]
fn a_lost_rank_labels_the_stall_when_it_explains_it() {
    // The same cases as `test_watchdog.py`'s `test_a_lost_rank_labels_the_stall_when_it_explains_it`.
    let rank = |rank: i64, state: &str, last_step: i64| json!({"rank": rank, "state": state, "severity": "critical", "last_step": last_step});
    let status = |summary: &str, ranks: Vec<Value>| json!({"summary": summary, "ranks": ranks, "missing_ranks": [], "written_at_ms": 7});
    let read = |found: Vec<Value>| {
        (
            found[0]["kind"].clone(),
            found[0]["assessment"].clone(),
            found[0].get("lost_ranks").cloned(),
        )
    };
    // One rank killed and the others blocked in a collective waiting for it: the job stopped,
    // and the lost rank explains it.
    assert_eq!(
        read(incidents(&status(
            "stalled",
            vec![rank(0, "silent", 40), rank(1, "lost", 40), rank(2, "unresponsive", 40)]
        ))),
        (json!("job_stalled"), json!("lost_connection"), Some(json!([1])))
    );
    // Every stopped rank lost, the rest stepping: a lost connection too.
    assert_eq!(
        read(incidents(&status(
            "degraded",
            vec![rank(0, "active", 90), rank(1, "lost", 40)]
        ))),
        (json!("rank_silent"), json!("lost_connection"), Some(json!([1])))
    );
    // A lost rank beside a silent one while another steps: the silent rank does not wait for
    // the lost one, so it is a suspected hang, and the lost rank is still named.
    assert_eq!(
        read(incidents(&status(
            "degraded",
            vec![rank(0, "active", 90), rank(1, "lost", 40), rank(2, "silent", 60)]
        ))),
        (json!("rank_silent"), json!("suspected_hang"), Some(json!([1])))
    );
    // `rank_silent` lists the ranks that are not stopped, briefly, as Python does.
    let silent = incidents(&status("degraded", vec![rank(0, "active", 90), rank(2, "silent", 60)]));
    assert_eq!(
        silent[0]["other_ranks"],
        json!([{"rank": 0, "state": "active", "last_step": 90, "attempt": null}])
    );
    // No lost rank: a suspected hang, with no `lost_ranks`.
    assert_eq!(
        read(incidents(&status("stalled", vec![rank(0, "silent", 40)]))),
        (json!("job_stalled"), json!("suspected_hang"), None)
    );
}

#[test]
fn a_status_is_read_as_incidents_the_way_python_reads_it() {
    let rank = |rank: i64, state: &str, severity: Value, last_step: Value| json!({"rank": rank, "state": state, "severity": severity, "last_step": last_step});
    let status = |summary: &str, ranks: Vec<Value>, missing: Value| {
        json!({"summary": summary, "ranks": ranks, "missing_ranks": missing, "written_at_ms": 7,
                   "silent_floor_seconds": 300.0, "critical_seconds": 900.0, "world_size": 3})
    };
    // Nothing to report while the run is active, finished or the server stopped.
    for summary in ["active", "finished", "server_stopped"] {
        assert!(incidents(&status(
            summary,
            vec![rank(0, "silent", json!("warning"), json!(5))],
            json!([])
        ))
        .is_empty());
    }
    // One rank lost and one silent while a third goes on: the oldest of the stopped steps.
    let found = incidents(&status(
        "degraded",
        vec![
            rank(0, "active", Value::Null, json!(90)),
            rank(1, "lost", json!("critical"), json!(40)),
            rank(2, "silent", json!("warning"), json!(60)),
        ],
        json!([]),
    ));
    assert_eq!(found.len(), 1);
    assert_eq!(
        (
            &found[0]["kind"],
            &found[0]["step"],
            &found[0]["newest_step"],
            &found[0]["assessment"],
            &found[0]["severity"]
        ),
        (
            &json!("rank_silent"),
            &json!(40),
            &json!(90),
            &json!("suspected_hang"),
            &json!("critical")
        )
    );
    assert_eq!(found[0]["ranks"].as_array().unwrap().len(), 2);
    // Every rank stopped: the newest step, and the finished ranks are left out.
    let found = incidents(&status(
        "stalled",
        vec![
            rank(0, "finished", Value::Null, json!(99)),
            rank(1, "lost", json!("warning"), json!(40)),
        ],
        json!([2]),
    ));
    assert_eq!(
        (
            &found[0]["kind"],
            &found[0]["step"],
            &found[0]["assessment"],
            &found[0]["missing_ranks"]
        ),
        (
            &json!("job_stalled"),
            &json!(99),
            &json!("lost_connection"),
            &json!([2])
        )
    );
    assert_eq!(found[0]["ranks"].as_array().unwrap().len(), 1);
    assert!(found[0].get("newest_step").is_none());
    // A rank that never connected and has no step yet.
    let found = incidents(&status(
        "degraded",
        vec![rank(0, "starting", Value::Null, Value::Null)],
        json!([1, 2]),
    ));
    assert_eq!(
        (&found[0]["step"], &found[0]["assessment"], &found[0]["severity"]),
        (&json!(0), &json!("ranks_never_connected"), &json!("warning"))
    );
}

fn key(rank: i32) -> Key {
    ("run".to_string(), rank)
}

fn at(base: Instant, seconds: u64) -> Instant {
    base + Duration::from_secs(seconds)
}

fn summary(dog: &Watchdog, now: Instant) -> String {
    dog.statuses(now, true)["run"]["summary"].as_str().unwrap().to_string()
}

fn states(dog: &Watchdog, now: Instant) -> Vec<String> {
    dog.statuses(now, true)["run"]["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["state"].as_str().unwrap().to_string())
        .collect()
}

fn config(floor: u64) -> WatchdogConfig {
    WatchdogConfig {
        silent_floor: Duration::from_secs(floor),
        silent_factor: 5.0,
        critical: Duration::from_secs(floor * 3),
        pause_limit: Duration::from_secs(floor * 10),
        start_limit: Duration::from_secs(floor * 10),
        abandon: Duration::from_secs(floor * 100),
    }
}

#[test]
fn a_hung_rank_keeps_its_stream_open_and_goes_silent() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
    }
    for second in [10, 20, 30] {
        for rank in 0..2 {
            dog.batch(&key(rank), 1, Some(second as i64 * 5), Some(2), at(t0, second));
        }
    }
    assert_eq!(summary(&dog, at(t0, 40)), "active");
    // Rank 1 stops; rank 0 goes on.
    for second in [40, 50, 60, 70, 80, 90, 100, 110] {
        dog.batch(&key(0), 1, Some(second as i64 * 5), Some(2), at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 110)), ["active", "silent"]);
    assert_eq!(summary(&dog, at(t0, 110)), "degraded");
}

#[test]
fn when_every_rank_goes_quiet_the_job_is_stalled() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 5));
    }
    assert_eq!(summary(&dog, at(t0, 30)), "active");
    assert_eq!(summary(&dog, at(t0, 90)), "stalled");
    let status = &dog.statuses(at(t0, 90), true)["run"];
    assert_eq!(status["ranks"][0]["last_step"], 9);
    assert_eq!(status["ranks"][0]["stream"], "open");
}

#[test]
fn the_threshold_follows_the_rank_s_own_cadence() {
    // Batches 400 s apart (slow steps): 5 x 400 s is the threshold, not the 60 s floor.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for n in 1..=4u64 {
        dog.batch(&key(0), 1, Some(n as i64 * 50), Some(1), at(t0, n * 400));
    }
    assert_eq!(summary(&dog, at(t0, 1600 + 1500)), "active");
    assert_eq!(summary(&dog, at(t0, 1600 + 2100)), "stalled");
}

#[test]
fn resent_rows_are_not_progress() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    dog.batch(&key(0), 1, None, Some(1), at(t0, 100)); // every row already stored
    assert_eq!(summary(&dog, at(t0, 100)), "stalled");
}

#[test]
fn a_clean_end_is_finished_and_a_dropped_stream_becomes_lost() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
    }
    dog.stream_ended(&key(0), true, at(t0, 2));
    dog.stream_ended(&key(1), false, at(t0, 2));
    assert_eq!(states(&dog, at(t0, 10)), ["finished", "reconnecting"]);
    assert_eq!(summary(&dog, at(t0, 10)), "active");
    assert_eq!(states(&dog, at(t0, 100)), ["finished", "lost"]);
    assert_eq!(summary(&dog, at(t0, 100)), "stalled");
    // The sender comes back: the rank is active again.
    dog.stream_opened(&key(1), at(t0, 101));
    dog.batch(&key(1), 1, Some(19), Some(2), at(t0, 102));
    assert_eq!(states(&dog, at(t0, 103)), ["finished", "active"]);
}

#[test]
fn ranks_that_never_connected_are_missing_by_world_size_or_by_gap_after_the_grace_period() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in [0, 1, 3] {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(6), at(t0, 1));
    }
    // Ranks start a moment apart: inside the floor nothing is missing yet.
    let status = &dog.statuses(at(t0, 5), true)["run"];
    assert_eq!(status["missing_ranks"], json!([]));
    assert_eq!(status["summary"], "active");
    for rank in [0, 1, 3] {
        dog.batch(&key(rank), 1, Some(19), Some(6), at(t0, 70));
    }
    let status = &dog.statuses(at(t0, 71), true)["run"];
    assert_eq!(status["missing_ranks"], json!([2, 4, 5])); // world_size 6 names 4 and 5 too
    assert_eq!(status["summary"], "degraded");
    // Without a world size only gaps below the highest rank can be seen.
    let dog = Watchdog::new(config(60));
    for rank in [0, 3] {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), None, at(t0, 1));
        dog.batch(&key(rank), 1, Some(19), None, at(t0, 70));
    }
    assert_eq!(dog.statuses(at(t0, 71), true)["run"]["missing_ranks"], json!([1, 2]));
}

#[test]
fn a_stopped_server_says_so_instead_of_leaving_its_last_verdict() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    assert_eq!(dog.statuses(at(t0, 2), true)["run"]["summary"], "active");
    let stopped = &dog.statuses(at(t0, 2), false)["run"];
    assert_eq!(stopped["summary"], "server_stopped");
    assert_eq!(stopped["server_running"], false);
}

#[test]
fn a_run_is_finished_only_when_every_rank_and_the_whole_world_finished() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(3), at(t0, 1));
        dog.stream_ended(&key(rank), true, at(t0, 2));
    }
    // Rank 2 is not missing yet (inside the grace), and the run has not finished without it
    // (until Nov 19, 2026 this read "finished": RS02).
    let early = dog.statuses(at(t0, 3), true)["run"].clone();
    assert_eq!(
        (&early["summary"], &early["missing_ranks"]),
        (&json!("active"), &json!([]))
    );
    for rank in 0..2 {
        dog.stream_opened(&key(rank), at(t0, 4));
        dog.stream_ended(&key(rank), true, at(t0, 70));
    }
    assert_eq!(summary(&dog, at(t0, 71)), "degraded"); // rank 2 never connected
    let dog = Watchdog::new(config(60));
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
        dog.stream_ended(&key(rank), true, at(t0, 2));
    }
    assert_eq!(summary(&dog, at(t0, 3)), "finished");
}

fn rank_field(dog: &Watchdog, now: Instant, field: &str) -> Value {
    dog.statuses(now, true)["run"]["ranks"][0][field].clone()
}

#[test]
fn a_declared_pause_with_heartbeats_is_paused_and_is_measured() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 2));
    // Evaluation starts; nothing steps for four minutes but the heartbeats go on.
    dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, 10));
    for second in (25..250).step_by(15) {
        dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 250)), ["paused"]);
    assert_eq!(summary(&dog, at(t0, 250)), "active");
    assert_eq!(rank_field(&dog, at(t0, 250), "phase"), "eval");
    assert_eq!(rank_field(&dog, at(t0, 250), "severity"), Value::Null);
    // Training resumes: the pause is on record and sizes a threshold.
    dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 250));
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 251));
    let status = &dog.statuses(at(t0, 252), true)["run"];
    assert_eq!(status["pauses"]["eval"]["count"], 1);
    assert_eq!(status["pauses"]["eval"]["max_seconds"], 240.0);
    assert_eq!(status["recommended_silent_seconds"], 480.0); // twice the longest pause
    assert_eq!(status["summary"], "active");
}

#[test]
fn a_rank_in_training_with_live_heartbeats_that_stops_stepping_is_silent_then_critical() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // critical after 180 s
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    for second in (5..400).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, second));
    }
    // The process is alive and says it is training, yet no step: a suspected hang.
    assert_eq!(states(&dog, at(t0, 100)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 100), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 200), "severity"), "critical");
    assert_eq!(summary(&dog, at(t0, 200)), "stalled");
}

#[test]
fn without_a_heartbeat_the_phase_is_unknown_and_a_quiet_rank_is_only_suspect() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    assert_eq!(states(&dog, at(t0, 100)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 100), "heartbeat_age_seconds"), Value::Null);
}

#[test]
fn heartbeats_that_stop_make_a_quiet_rank_unresponsive() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 5));
    // A frozen process: no step and, past three intervals, no heartbeat either.
    assert_eq!(states(&dog, at(t0, 70)), ["unresponsive"]);
    assert_eq!(summary(&dog, at(t0, 70)), "stalled");
    // A heartbeat missing while steps continue is not a problem for the job.
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 71));
    assert_eq!(states(&dog, at(t0, 72)), ["active"]);
}

#[test]
fn before_its_first_step_a_rank_is_starting_for_the_start_limit_then_silent() {
    // No training step yet (compiling, loading data, its first collective): starting for the
    // start limit (600 s here), then a suspected hang, critical 180 s after that.
    let t0 = Instant::now();
    let new = |beats_until: u64| {
        let dog = Watchdog::new(config(60));
        dog.stream_opened(&key(0), t0);
        for second in (5..beats_until).step_by(15) {
            dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
        }
        dog
    };
    let dog = new(2000);
    assert_eq!(states(&dog, at(t0, 590)), ["starting"]);
    assert_eq!(summary(&dog, at(t0, 590)), "active");
    assert_eq!(rank_field(&dog, at(t0, 590), "severity"), Value::Null);
    assert_eq!(states(&dog, at(t0, 610)), ["silent"]);
    assert_eq!(summary(&dog, at(t0, 610)), "stalled");
    assert_eq!(rank_field(&dog, at(t0, 610), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 770), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 790), "severity"), "critical");
    let status = &dog.statuses(at(t0, 790), true)["run"];
    assert_eq!(
        (&status["ranks"][0]["last_step"], &status["ranks"][0]["work"]),
        (&Value::Null, &json!(0))
    );
    assert_eq!(status["start_seconds"], 600.0);
    let stall = &status["incidents"][0];
    assert_eq!(
        (&stall["kind"], &stall["step"], &stall["severity"], &stall["assessment"]),
        (
            &json!("job_stalled"),
            &json!(0),
            &json!("critical"),
            &json!("suspected_hang")
        )
    );
    // The first stored batch ends it, however late.
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 800));
    assert_eq!(states(&dog, at(t0, 801)), ["active"]);
    assert_eq!(rank_field(&dog, at(t0, 801), "severity"), Value::Null);
    // A process that froze during startup is still caught by its heartbeats stopping.
    let dog = new(100);
    assert_eq!(states(&dog, at(t0, 200)), ["unresponsive"]);
    // A rank that sends no heartbeat has no counter: the same limit.
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert_eq!(states(&dog, at(t0, 590)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 610)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 610), "heartbeat_age_seconds"), Value::Null);
}

#[test]
fn a_rank_that_steps_and_then_stops_before_its_first_batch_is_silent_then_critical() {
    // 40 steps, then nothing, with `every` at 50: no batch was ever stored. The heartbeats go
    // on and their counter stands at 40.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // critical after 180 s
    dog.stream_opened(&key(0), t0);
    for second in (5..1000).step_by(15) {
        let work = if second < 35 { 0 } else { 40 };
        dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
    }
    // The counter last moved at 35 s; the threshold is the 60 s floor.
    assert_eq!(states(&dog, at(t0, 90)), ["starting"]);
    assert_eq!(rank_field(&dog, at(t0, 90), "severity"), Value::Null);
    assert_eq!(states(&dog, at(t0, 100)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 100), "severity"), "warning");
    assert_eq!(summary(&dog, at(t0, 100)), "stalled");
    assert_eq!(rank_field(&dog, at(t0, 210), "severity"), "warning"); // 175 s still
    assert_eq!(rank_field(&dog, at(t0, 220), "severity"), "critical"); // 185 s
    let status = &dog.statuses(at(t0, 220), true)["run"];
    assert_eq!(
        (&status["ranks"][0]["last_step"], &status["ranks"][0]["work"]),
        (&Value::Null, &json!(40))
    );
    assert_eq!(status["incidents"][0]["kind"], "job_stalled");
    // It was not the start limit that caught it (600 s here).
    assert!(dog.statuses(at(t0, 220), true)["run"]["restart"][0]["stepped"] == true);
}

#[test]
fn a_first_report_above_zero_is_a_rank_that_has_stepped() {
    // The steps were taken before the first heartbeat arrived.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for second in (5..400).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(40), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 60)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 70)), ["silent"]);
}

#[test]
fn a_floor_shorter_than_the_heartbeats_does_not_call_a_stepping_rank_silent_between_them() {
    // The server sees the counter once a beat (15 s here): with a floor of 2 s the threshold
    // is three beats, or a healthy rank would be silent between any two.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(2));
    dog.stream_opened(&key(0), t0);
    for second in (1..200).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(second as i64 / 2), None, at(t0, second));
        assert_eq!(states(&dog, at(t0, second + 14)), ["starting"], "at {second} s");
    }
    assert_eq!(states(&dog, at(t0, 196 + 44)), ["starting"]);
}

#[test]
fn a_slow_first_batch_is_not_a_stop_while_the_counter_moves() {
    let t0 = Instant::now();
    // A step every 30 s: 50 of them take 1,500 s, far past the start limit (600 s) and the
    // critical time (180 s), and nothing is said.
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for second in (5..1500).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(second as i64 / 30), None, at(t0, second));
        assert_eq!(states(&dog, at(t0, second + 14)), ["starting"], "at {second} s");
    }
    assert_eq!(summary(&dog, at(t0, 1500)), "active");
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1500));
    assert_eq!(states(&dog, at(t0, 1501)), ["active"]);
    // A step every 400 s, slower than the floor: the time to the first step sets the threshold
    // (5 x 410 s as the server saw it), so the waits between steps are not stops.
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for second in (5..3000).step_by(15) {
        dog.heartbeat(
            &key(0),
            "train",
            15.0,
            Some((second as i64 / 400).min(3)),
            None,
            at(t0, second),
        );
        assert_eq!(states(&dog, at(t0, second + 14)), ["starting"], "at {second} s");
    }
    // It stopped at step 3, seen at 1,205 s: silent 5 x 400 s later, critical after three of those.
    for second in (3005..9000).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(3), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 1205 + 1900)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 1205 + 2100)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 1205 + 5900), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 1205 + 6100), "severity"), "critical");
}

#[test]
fn a_slow_first_step_is_warned_of_and_not_called_critical_early() {
    // 700 s to the first step (a long compilation), with a start limit of 600 s: a warning from
    // 600 s that the first step ends. Critical would have come at 780 s.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    let mut said = Vec::new();
    for second in (5..1000).step_by(15) {
        let work = if second < 700 {
            0
        } else {
            (second as i64 - 700) / 15 + 1
        };
        dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
        let severity = rank_field(&dog, at(t0, second + 10), "severity");
        if said.last() != Some(&severity) {
            said.push(severity);
        }
    }
    assert_eq!(said, [Value::Null, json!("warning"), Value::Null]);
    assert_eq!(states(&dog, at(t0, 999)), ["starting"]);
}

#[test]
fn work_in_another_phase_before_the_first_step_is_a_sign_of_work_and_not_a_step() {
    // Lightning's sanity validation: ticks in `eval` for 1,000 s, then `train` and a first step
    // that takes long. The ticks keep it starting; the limit counts from the last of them.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // start limit 600 s
    dog.stream_opened(&key(0), t0);
    for second in (5..1000).step_by(15) {
        dog.heartbeat(&key(0), "eval", 15.0, Some(second as i64), None, at(t0, second));
        assert_eq!(states(&dog, at(t0, second + 14)), ["starting"]);
    }
    for second in (1000..2000).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(990), None, at(t0, second));
    }
    assert_eq!(dog.statuses(at(t0, 1500), true)["run"]["restart"][0]["stepped"], false);
    assert_eq!(states(&dog, at(t0, 1590)), ["starting"]); // 600 s from the change of phase at 1,000 s
    assert_eq!(states(&dog, at(t0, 1610)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 1610), "severity"), "warning");
}

#[test]
fn a_declared_pause_before_the_first_batch_is_a_pause() {
    // 30 steps, then an evaluation that does not tick: paused up to the pause limit, as later on.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // pause limit 600 s
    dog.stream_opened(&key(0), t0);
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 5));
    dog.heartbeat(&key(0), "train", 15.0, Some(30), None, at(t0, 20));
    for second in (30..900).step_by(15) {
        dog.heartbeat(&key(0), "eval", 15.0, Some(30), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 60)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 300)), ["paused"]);
    assert_eq!(rank_field(&dog, at(t0, 300), "severity"), Value::Null);
    assert_eq!(states(&dog, at(t0, 700)), ["silent"]);
}

#[test]
fn a_rank_that_had_not_stored_a_batch_gets_a_fresh_window_at_a_restart() {
    // config(60): floor 60 s, critical 180 s, start limit 600 s.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for second in (5..200).step_by(15) {
        let work = if second < 35 { 0 } else { 40 };
        dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
    }
    let before = dog.statuses(at(t0, 80), true)["run"].clone();
    assert_eq!(before["ranks"][0]["state"], "starting");
    assert_eq!(before["restart"][0]["step_seconds"], json!([0.875])); // 35 s over 40 steps
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    fresh.stream_opened(&key(0), now);
    for second in (1..400).step_by(15) {
        fresh.heartbeat(&key(0), "train", 15.0, Some(40), None, at(now, second));
    }
    // It has stepped (the counter rose in training), so its window is its own threshold (60 s)
    // from the restart, not what was left of it when the server stopped (15 s).
    assert_eq!(states(&fresh, at(now, 10)), ["starting"]);
    assert_eq!(states(&fresh, at(now, 55)), ["starting"]);
    assert_eq!(states(&fresh, at(now, 65)), ["silent"]);
    assert_eq!(rank_field(&fresh, at(now, 170), "severity"), "warning");
    assert_eq!(rank_field(&fresh, at(now, 190), "severity"), "critical");
    // A status written before these were kept is still taken up, as a rank that has not
    // stepped: the start limit from the restart.
    let mut older = before.clone();
    for field in ["stepped", "step_seconds"] {
        older["restart"][0].as_object_mut().unwrap().remove(field);
    }
    let fresh = restarted(&older, 60, now);
    fresh.stream_opened(&key(0), now);
    for second in (1..700).step_by(15) {
        fresh.heartbeat(&key(0), "train", 15.0, Some(40), None, at(now, second));
    }
    assert_eq!(states(&fresh, at(now, 20)), ["starting"]);
    assert_eq!(states(&fresh, at(now, 590)), ["starting"]);
    assert_eq!(states(&fresh, at(now, 610)), ["silent"]);
    // Silent at warning when the server stopped, 85 s after the counter last moved (critical
    // was due at 180 s, 95 s later). The first file of the new server has no stopped rank, and
    // the warning's clock starts again: silent 60 s after the restart, critical 180 s after.
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for second in (5..180).step_by(15) {
        let work = if second < 95 { 0 } else { 40 };
        dog.heartbeat(&key(0), "train", 15.0, Some(work), None, at(t0, second));
    }
    let before = dog.statuses(at(t0, 180), true)["run"].clone();
    assert_eq!(
        (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
        (&json!("silent"), &json!("warning"))
    );
    let fresh = restarted(&before, 60, now);
    assert_eq!(states(&fresh, at(now, 1)), ["reconnecting"]);
    assert_eq!(rank_field(&fresh, at(now, 1), "severity"), Value::Null);
    assert!(fresh.statuses(at(now, 1), true)["run"]["incidents"]
        .as_array()
        .unwrap()
        .is_empty());
    fresh.stream_opened(&key(0), at(now, 55));
    for second in (56..400).step_by(15) {
        fresh.heartbeat(&key(0), "train", 15.0, Some(40), None, at(now, second));
    }
    assert_eq!(states(&fresh, at(now, 58)), ["starting"]);
    assert_eq!(states(&fresh, at(now, 65)), ["silent"]);
    assert_eq!(rank_field(&fresh, at(now, 170), "severity"), "warning");
    assert_eq!(rank_field(&fresh, at(now, 190), "severity"), "critical");
    // A rank that never stepped: a warning from the start limit (600 s), critical at 780 s,
    // and a restart at 650 s. It gets the start limit again from the restart, whether its
    // sender comes back (silent at 600 s) or not (lost at 600 s), and is critical 180 s later.
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for second in (5..650).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    let before = dog.statuses(at(t0, 650), true)["run"].clone();
    assert_eq!(
        (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
        (&json!("silent"), &json!("warning"))
    );
    let away = restarted(&before, 60, now);
    let back = restarted(&before, 60, now);
    back.stream_opened(&key(0), at(now, 55));
    for second in (56..900).step_by(15) {
        back.heartbeat(&key(0), "train", 15.0, Some(0), None, at(now, second));
    }
    for (dog, after) in [(&away, "lost"), (&back, "silent")] {
        assert_eq!(rank_field(dog, at(now, 1), "severity"), Value::Null);
        assert_eq!(
            states(dog, at(now, 590)),
            [if after == "lost" { "reconnecting" } else { "starting" }]
        );
        assert_eq!(states(dog, at(now, 610)), [after]);
        assert_eq!(rank_field(dog, at(now, 610), "severity"), "warning");
        assert_eq!(rank_field(dog, at(now, 770), "severity"), "warning");
        assert_eq!(rank_field(dog, at(now, 790), "severity"), "critical");
    }
}

#[test]
fn the_cost_of_the_fresh_window_with_the_default_timings() {
    // The defaults: floor 300 s, critical 900 s, start limit 1,800 s. A rank hung for 800 s
    // (a warning, 100 s short of critical) when the server restarts: its sender comes back at
    // once and nothing more arrives. Critical 900 s after the restart instead of 100 s: called
    // 800 s later, the time it had already been quiet.
    let defaults = WatchdogConfig::default();
    let t0 = Instant::now();
    let dog = Watchdog::new(defaults);
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 10));
    for second in (15..810).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(50), None, at(t0, second));
    }
    let before = dog.statuses(at(t0, 810), true)["run"].clone();
    assert_eq!(
        (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
        (&json!("silent"), &json!("warning"))
    );
    let now = Instant::now();
    let fresh = Watchdog::new(defaults);
    assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
    fresh.stream_opened(&key(0), at(now, 1));
    for second in (2..1000).step_by(15) {
        fresh.heartbeat(&key(0), "train", 15.0, Some(50), None, at(now, second));
    }
    assert_eq!(states(&fresh, at(now, 100)), ["active"]); // critical here before the change
    assert_eq!(states(&fresh, at(now, 299)), ["active"]);
    assert_eq!(states(&fresh, at(now, 301)), ["silent"]);
    assert_eq!(rank_field(&fresh, at(now, 899), "severity"), "warning");
    assert_eq!(rank_field(&fresh, at(now, 901), "severity"), "critical");
    // What the status shows is kept: 800 s since its last progress at the restart.
    assert_eq!(
        fresh.statuses(now, true)["run"]["ranks"][0]["seconds_since_progress"],
        800.0
    );
    // A job killed 800 s before the restart (lost, a warning): lost again 300 s after it and
    // critical 900 s after, where it was due 100 s after; 800 s later too.
    let dog = Watchdog::new(defaults);
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 10));
    dog.stream_ended(&key(0), false, at(t0, 10));
    let before = dog.statuses(at(t0, 810), true)["run"].clone();
    assert_eq!(
        (&before["ranks"][0]["state"], &before["ranks"][0]["severity"]),
        (&json!("lost"), &json!("warning"))
    );
    let fresh = Watchdog::new(defaults);
    assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
    assert_eq!(states(&fresh, at(now, 299)), ["reconnecting"]);
    assert_eq!(states(&fresh, at(now, 301)), ["lost"]);
    assert_eq!(rank_field(&fresh, at(now, 899), "severity"), "warning");
    assert_eq!(rank_field(&fresh, at(now, 901), "severity"), "critical");
    // A rank that never stepped: 1,800 s from the restart, then critical 900 s after that.
    let dog = Watchdog::new(defaults);
    dog.stream_opened(&key(0), t0);
    let before = dog.statuses(at(t0, 100), true)["run"].clone();
    let fresh = Watchdog::new(defaults);
    assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
    assert_eq!(states(&fresh, at(now, 1799)), ["reconnecting"]);
    assert_eq!(states(&fresh, at(now, 1801)), ["lost"]);
    assert_eq!(rank_field(&fresh, at(now, 2699), "severity"), "warning");
    assert_eq!(rank_field(&fresh, at(now, 2701), "severity"), "critical");
}

/// What a rank remembers of its refusals is bounded (from the review of Dec 6, 2026: 50 batches each naming another
/// source left 50 entries in memory, in watchdog.json's restart carry and in the let-go copy): at most
/// `REFUSALS_KEPT` places by column and source. A refusal of a column and source not among them, past the bound, is
/// counted and not remembered, so the same bytes refused again are counted again: past the bound the count can be
/// over, never under. The carry stays small at the bound, and a restart and a letting go keep the same places.
#[test]
fn a_rank_remembers_at_most_refusals_kept_places_and_counts_every_refusal_past_them() {
    let t0 = Instant::now();
    let dog = Watchdog::new(WatchdogConfig::default());
    dog.stream_opened(&key(0), t0);
    let source = |n: usize| format!("{n:064x}");
    for n in 0..50 {
        assert!(dog.refused(&key(0), "step", &source(n), [i64::MAX, i64::from(i32::MAX)], t0));
    }
    // Remembered: the same bytes again are not counted. Past the bound: counted again.
    assert!(!dog.refused(&key(0), "step", &source(0), [0, 0], t0));
    assert!(dog.refused(&key(0), "step", &source(49), [0, 0], t0));
    // Another column of a remembered source is a new place, past the bound: counted, not remembered.
    assert!(dog.refused(&key(0), "attempt", &source(0), [0, 0], t0));
    assert!(dog.refused(&key(0), "attempt", &source(0), [0, 0], t0));
    let status = dog.statuses(t0, true)["run"].clone();
    assert_eq!(status["ranks"][0]["refused_batches"], 53);
    let carried = &status["restart"][0]["refused_at"];
    let kept: usize = carried
        .as_object()
        .unwrap()
        .values()
        .map(|sources| sources.as_object().unwrap().len())
        .sum();
    assert_eq!(kept, REFUSALS_KEPT, "{carried}");
    let bytes = carried.to_string().len();
    assert!(bytes <= REFUSALS_KEPT * 110, "the carry's refused_at is {bytes} bytes");
    let fresh = Watchdog::new(WatchdogConfig::default());
    assert_eq!(fresh.restore("run", &as_file(&status), t0), Ok(true));
    assert!(!fresh.refused(&key(0), "step", &source(0), [0, 0], t0));
    assert!(fresh.refused(&key(0), "step", &source(49), [0, 0], t0));
    let mut settled = status;
    settled["summary"] = json!("finished");
    let ranks = let_go_ranks(&settled).unwrap();
    assert!(ranks[&0].refused_before("step", &source(0), [0, 0]));
    // Once the settled rank already filled REFUSALS_KEPT places, an unremembered source past the cap does not wake it.
    assert!(ranks[&0].refused_before("step", &source(49), [0, 0]));
}

/// A refused batch is counted by where it begins in its source (Dec 6, 2026): one that begins at or before the
/// furthest one the rank refused of that source is those bytes sent again and is not counted, also after a
/// restart, and a rank of a settled run let go of remembers it (`LetGo::refused_before`). Until then only the
/// rank's last refusal was kept, by its column and end: two refused batches sent again in turn were both counted.
#[test]
fn a_refused_batch_is_counted_by_where_it_begins_also_after_a_restart() {
    let t0 = Instant::now();
    let dog = Watchdog::new(WatchdogConfig::default());
    dog.stream_opened(&key(0), t0);
    let refused = |dog: &Watchdog, source: &str, at: [i64; 2]| dog.refused(&key(0), "step", source, at, t0);
    assert!(refused(&dog, "a", [100, 0])); // a gzip span's batch, from its first member's first line
    assert!(refused(&dog, "a", [200, 3])); // a line of a later member, put alone
    assert!(!refused(&dog, "a", [100, 0])); // the span's batch read again
    assert!(!refused(&dog, "a", [200, 3])); // and its line
    assert!(!refused(&dog, "a", [200, 1]));
    assert!(refused(&dog, "a", [200, 4]));
    assert!(refused(&dog, "b", [0, 0])); // another source
    assert!(dog.refused(&key(0), "attempt", "a", [100, 0], t0)); // another column at a place counted for step
    let before = dog.statuses(t0, true)["run"].clone();
    assert_eq!(before["ranks"][0]["refused_batches"], 5);
    let fresh = Watchdog::new(WatchdogConfig::default());
    assert_eq!(fresh.restore("run", &as_file(&before), t0), Ok(true));
    assert!(!refused(&fresh, "a", [200, 4]));
    assert!(!refused(&fresh, "b", [0, 0]));
    assert!(refused(&fresh, "a", [300, 0]));
    let mut settled = before;
    settled["summary"] = json!("finished");
    let ranks = let_go_ranks(&settled).unwrap();
    assert!(ranks[&0].refused_before("step", "a", [200, 4]));
    assert!(!ranks[&0].refused_before("step", "a", [200, 5]));
    assert!(!ranks[&0].refused_before("step", "c", [0, 0]));
    assert!(ranks[&0].refused_before("attempt", "a", [100, 0]));
    assert!(!ranks[&0].refused_before("source_lines", "a", [0, 0]));
}

#[test]
fn a_job_started_again_by_a_sender_without_attempts_reads_stalled_until_it_stores_a_batch() {
    // A sender from before Nov 17, 2026 names no attempt in its heartbeats: the server learns a
    // new attempt only from its first stored batch. Until then a rank whose new process has
    // connected is judged from the old attempt's last batch, so it reads silent and critical at
    // once. The trigger does not fire for it: the status's `attempt` and `last_step` are still
    // the old attempt's, the stall episode that already fired.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // critical after 180 s
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), false, at(t0, 6)); // killed
    assert_eq!(rank_field(&dog, at(t0, 300), "severity"), "critical");
    // Started again: a new process connects and beats, and has stored nothing yet.
    dog.stream_opened(&key(0), at(t0, 400));
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 401));
    assert_eq!(states(&dog, at(t0, 402)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 402), "severity"), "critical");
    assert_eq!(rank_field(&dog, at(t0, 402), "attempt"), 1);
    // Its first batch, of attempt 2 and below the old highest step: active, attempt 2, and its
    // step (until Nov 18, 2026 the status kept the old attempt's 99).
    dog.batch(&key(0), 2, Some(29), Some(1), at(t0, 450));
    assert_eq!(states(&dog, at(t0, 451)), ["active"]);
    assert_eq!(rank_field(&dog, at(t0, 451), "attempt"), 2);
    assert_eq!(rank_field(&dog, at(t0, 451), "last_step"), 29);
}

#[test]
fn a_new_attempt_seen_in_its_heartbeats_gets_a_start_window_of_its_own() {
    // config(60): floor 60 s, critical 180 s, start limit 600 s.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 1));
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), false, at(t0, 6)); // killed
    assert_eq!(rank_field(&dog, at(t0, 300), "severity"), "critical");
    // Started again: the new process's first beat comes before its stream is open.
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 400)));
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 400));
    let status = &dog.statuses(at(t0, 401), true)["run"];
    assert_eq!(
        (
            &status["ranks"][0]["attempt"],
            &status["ranks"][0]["attempt_without_steps"]
        ),
        (&json!(2), &json!(true))
    );
    assert_eq!(status["ranks"][0]["state"], "reconnecting");
    // No step of its own yet: the earlier attempt's 99 is not shown as this one's (contract 1,
    // decided Nov 19, 2026; until then `last_step` stayed 99).
    assert_eq!(status["ranks"][0]["last_step"], json!(null));
    assert!(status["incidents"].as_array().unwrap().is_empty());
    // Its stream opens; it beats and takes no step: starting for the start limit from its first
    // beat, a warning after it, critical 180 s later.
    dog.stream_opened(&key(0), at(t0, 402));
    for second in (415..1500).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 403)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 999)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 1001)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 1001), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 1179), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 1181), "severity"), "critical");
    // A reconnect of the same attempt, and a beat of the earlier attempt's process still alive,
    // change nothing; the earlier attempt's rows sent late are kept and are not its progress.
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 1182)));
    assert!(!dog.attempt_seen(&key(0), 1, at(t0, 1183)));
    dog.batch(&key(0), 1, Some(120), Some(1), at(t0, 1184));
    let status = &dog.statuses(at(t0, 1185), true)["run"];
    assert_eq!(
        (
            &status["ranks"][0]["attempt"],
            &status["ranks"][0]["attempt_without_steps"],
            &status["ranks"][0]["last_step"]
        ),
        // The late rows do not raise `last_step` either (contract 1; until Nov 19, 2026 it read 120).
        (&json!(2), &json!(true), &json!(null))
    );
    assert_eq!(status["ranks"][0]["severity"], "critical");
    // Its first batch, below the old highest step: active, and judged by its batches from now;
    // its step is the rank's from here on, below the late rows' 120.
    dog.batch(&key(0), 2, Some(29), Some(1), at(t0, 1200));
    let status = &dog.statuses(at(t0, 1201), true)["run"];
    assert_eq!(status["ranks"][0]["state"], "active");
    assert!(status["ranks"][0].get("attempt_without_steps").is_none());
    assert_eq!(status["ranks"][0]["last_step"], 29);
    // Its first gap is from its first beat (800 s), not from the earlier attempt's last batch.
    assert_eq!(status["restart"][0]["gaps_seconds"], json!([5.0, 800.0]));
    dog.batch(&key(0), 2, Some(59), Some(1), at(t0, 1230));
    assert_eq!(rank_field(&dog, at(t0, 1231), "last_step"), 59);
}

/// RS08's open part. Before a new attempt's first row, `seconds_since_progress` counts from when
/// the attempt took the rank (its first beat), as its verdicts do, not from the earlier attempt's
/// last batch: the earlier attempt's progress is not the owner's (contract 1). It is kept over a
/// restart, as the other clocks the status shows are, and the first batch ends it. Until
/// Nov 19, 2026 it read 396 s one second after the claim here, and a silent new attempt's
/// incident said none of its ranks had sent a step for the whole downtime.
#[test]
fn a_new_attempts_time_since_progress_counts_from_when_it_took_the_rank() {
    // config(60): floor 60 s, critical 180 s, start limit 600 s.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 1));
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), false, at(t0, 6)); // killed
    assert_eq!(rank_field(&dog, at(t0, 300), "seconds_since_progress"), json!(295.0));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 400)));
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 400));
    assert_eq!(rank_field(&dog, at(t0, 401), "seconds_since_progress"), json!(1.0));
    dog.stream_opened(&key(0), at(t0, 402));
    for second in (415..1100).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    // Silent after its start limit: quiet for as long as its time since progress says.
    let entry = &dog.statuses(at(t0, 1001), true)["run"]["ranks"][0];
    assert_eq!(
        (&entry["state"], &entry["seconds_since_progress"]),
        (&json!("silent"), &json!(601.0))
    );
    // Kept over a restart.
    let before = as_file(&dog.statuses(at(t0, 1001), true)["run"]);
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    assert_eq!(rank_field(&fresh, at(now, 10), "seconds_since_progress"), json!(611.0));
    // Its first batch ends it.
    dog.batch(&key(0), 2, Some(29), Some(1), at(t0, 1200));
    assert_eq!(rank_field(&dog, at(t0, 1203), "seconds_since_progress"), json!(3.0));
}

#[test]
fn last_step_is_the_newest_attempts_once_it_stores_rows_and_stall_timing_is_unchanged() {
    // config(60): floor 60 s, critical 180 s. Attempt 1 reaches step 119; attempt 2 resumes
    // from the checkpoint at step 100, with no attempt in its heartbeats (an older sender).
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for (second, step) in [(10, 39), (20, 79), (30, 119)] {
        dog.batch(&key(0), 1, Some(step), Some(1), at(t0, second));
    }
    dog.batch(&key(0), 2, Some(109), Some(1), at(t0, 40));
    let status = &dog.statuses(at(t0, 41), true)["run"];
    assert_eq!(
        (&status["ranks"][0]["attempt"], &status["ranks"][0]["last_step"]),
        (&json!(2), &json!(109))
    );
    // The same gaps, states and severities as before last_step followed the attempt: a batch
    // is progress whatever its step, and the clocks are those of the batches.
    assert_eq!(status["restart"][0]["gaps_seconds"], json!([10.0, 10.0, 10.0, 10.0]));
    assert_eq!(states(&dog, at(t0, 99)), ["active"]);
    assert_eq!(states(&dog, at(t0, 101)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 219), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 221), "severity"), "critical");
    // A resend of rows already stored (no step kept) changes nothing.
    dog.batch(&key(0), 2, None, Some(1), at(t0, 230));
    assert_eq!(rank_field(&dog, at(t0, 231), "last_step"), 109);
    // A late row of the earlier attempt, once the newer one owns the rank, is not progress,
    // whatever its number (contract 1, decided Nov 19, 2026; until then a lower attempt with
    // rows stored after the newer one's took the rank back: RS05).
    dog.batch(&key(0), 1, Some(5), Some(1), at(t0, 240));
    assert_eq!(
        (
            rank_field(&dog, at(t0, 241), "attempt"),
            rank_field(&dog, at(t0, 241), "last_step")
        ),
        (json!(2), json!(109))
    );
    assert_eq!(states(&dog, at(t0, 241)), ["silent"]);
}

#[test]
fn a_new_attempt_seen_while_its_stream_is_open_and_then_killed_is_lost_after_the_floor() {
    // The stream opened before the beat that names the attempt; the new process is killed 30 s
    // later, before its first batch. It is lost after the floor from the drop, not held as
    // reconnecting for the start window.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), false, at(t0, 6));
    dog.stream_opened(&key(0), at(t0, 400));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 401)));
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, 401));
    assert_eq!(states(&dog, at(t0, 402)), ["starting"]);
    dog.stream_ended(&key(0), false, at(t0, 431));
    assert_eq!(states(&dog, at(t0, 431 + 59)), ["reconnecting"]);
    assert_eq!(states(&dog, at(t0, 431 + 61)), ["lost"]);
    assert_eq!(rank_field(&dog, at(t0, 431 + 61), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 431 + 181), "severity"), "critical");
}

#[test]
fn a_restart_with_a_lower_attempt_number_is_watched_as_before() {
    // A job restarted on a host whose clock is behind: its attempt sorts below the stored one.
    // It is not seen as a new attempt before it stores a step, and its beats and batches are
    // taken as those of a sender that names no attempt: it is active as it steps.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1_000, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), false, at(t0, 6));
    dog.stream_opened(&key(0), at(t0, 400));
    for (n, second) in (400..700).step_by(15).enumerate() {
        assert!(dog.attempt_seen(&key(0), 900, at(t0, second)));
        dog.heartbeat(&key(0), "train", 15.0, Some(n as i64 * 10), None, at(t0, second));
        dog.batch(&key(0), 900, Some(n as i64 * 10), Some(1), at(t0, second));
    }
    let status = &dog.statuses(at(t0, 700), true)["run"];
    assert_eq!(status["ranks"][0]["state"], "active");
    assert_eq!(status["ranks"][0]["attempt"], 900);
    assert!(status["incidents"].as_array().unwrap().is_empty());
}

#[test]
fn a_new_attempt_without_steps_keeps_its_window_over_a_server_restart() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 100)));
    for second in (100..400).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    let before = dog.statuses(at(t0, 400), true)["run"].clone();
    assert_eq!(before["restart"][0]["attempt_without_steps"], true);
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    assert_eq!(rank_field(&fresh, now, "attempt_without_steps"), true);
    // The same process reconnects: not a new attempt, and the start limit from the restart.
    fresh.stream_opened(&key(0), now);
    assert!(fresh.attempt_seen(&key(0), 2, at(now, 1)));
    for second in (1..700).step_by(15) {
        fresh.heartbeat(&key(0), "train", 15.0, Some(0), None, at(now, second));
    }
    assert_eq!(states(&fresh, at(now, 590)), ["starting"]);
    assert_eq!(states(&fresh, at(now, 610)), ["silent"]);
    // A status written before the field was kept restores as an attempt that has stored steps.
    let mut older = before.clone();
    older["restart"][0]
        .as_object_mut()
        .unwrap()
        .remove("attempt_without_steps");
    let fresh = restarted(&older, 60, now);
    assert_eq!(rank_field(&fresh, now, "attempt_without_steps"), Value::Null);
}

#[test]
fn a_new_attempt_that_hangs_before_its_first_step_is_critical_2700_s_after_its_first_beat_by_default() {
    let defaults = WatchdogConfig::default();
    let t0 = Instant::now();
    let dog = Watchdog::new(defaults);
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), false, at(t0, 6));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 4000)));
    dog.stream_opened(&key(0), at(t0, 4001));
    for second in (4000..7000).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 4000 + 1799)), ["starting"]);
    assert_eq!(rank_field(&dog, at(t0, 4000 + 1801), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 4000 + 2699), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 4000 + 2701), "severity"), "critical");
}

#[test]
fn a_rank_whose_heartbeats_had_stopped_stays_unresponsive_after_its_window() {
    // A frozen process cannot reconnect: after its window it is not called a lost connection.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    dog.heartbeat(&key(0), "train", 15.0, Some(10), None, at(t0, 5));
    assert_eq!(states(&dog, at(t0, 200)), ["unresponsive"]);
    let before = dog.statuses(at(t0, 200), true)["run"].clone();
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    assert_eq!(states(&fresh, at(now, 59)), ["reconnecting"]);
    assert_eq!(states(&fresh, at(now, 61)), ["unresponsive"]);
    let status = &fresh.statuses(at(now, 200), true)["run"];
    assert_eq!(status["incidents"][0]["assessment"], "suspected_hang");
    assert_eq!(status["ranks"][0]["severity"], "critical"); // 180 s after the restart
}

#[test]
fn the_time_to_the_first_batch_sets_the_cadence_and_the_critical_point_scales() {
    // 400 s to the first batch: the rank is slow, so its threshold is 5 x 400 = 2000 s and its
    // critical point 3 x that, not the configured 180 s.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 400));
    assert_eq!(states(&dog, at(t0, 400 + 1500)), ["active"]);
    assert_eq!(states(&dog, at(t0, 400 + 2100)), ["silent"]);
    assert_eq!(rank_field(&dog, at(t0, 400 + 2100), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 400 + 6100), "severity"), "critical");
}

#[test]
fn a_pause_is_bounded_unless_its_work_counter_moves() {
    let t0 = Instant::now();
    let new = || {
        let dog = Watchdog::new(config(60)); // pause limit 600 s
        dog.stream_opened(&key(0), t0);
        dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
        dog
    };
    // No work reported, or no sign of it: paused up to the limit, then a suspected hang.
    let dog = new();
    for second in (10..900).step_by(15) {
        dog.heartbeat(&key(0), "eval", 15.0, Some(7), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 300)), ["paused"]);
    assert_eq!(states(&dog, at(t0, 500)), ["paused"]);
    assert_eq!(states(&dog, at(t0, 800)), ["silent"]);
    // Work that keeps moving (an evaluation batch per beat) is not limited.
    let dog = new();
    for (n, second) in (10..5000).step_by(15).enumerate() {
        dog.heartbeat(&key(0), "eval", 15.0, Some(7 + n as i64), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 4900)), ["paused"]);
    // Work that moved and then stopped is a stuck evaluation, whatever the limit.
    let dog = new();
    for (n, second) in (10..400).step_by(15).enumerate() {
        let work = if second < 100 { 7 + n as i64 } else { 12 };
        dog.heartbeat(&key(0), "eval", 15.0, Some(work), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 399)), ["silent"]);
}

/// The status as a file holds it: written as JSON and read back.
fn as_file(status: &Value) -> Value {
    serde_json::from_slice(&serde_json::to_vec_pretty(status).unwrap()).unwrap()
}

#[test]
fn a_stalled_ranks_stack_is_kept_until_it_works_again_and_over_a_restart() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    dog.heartbeat(&key(0), "train", 15.0, Some(10), None, at(t0, 5));
    assert_eq!(rank_field(&dog, at(t0, 6), "stack"), Value::Null);
    let stack = json!({"still_seconds": 61.0, "unchanged_seconds": 0.0, "threads": [
        {"name": "MainThread", "main": true, "frames": [{"file": "train.py", "line": 7, "function": "step"}]},
    ]});
    dog.heartbeat(&key(0), "train", 15.0, Some(10), Some(stack.clone()), at(t0, 70));
    // The heartbeats stop: the rank is unresponsive and still says where it was.
    assert_eq!(states(&dog, at(t0, 200)), ["unresponsive"]);
    assert_eq!(rank_field(&dog, at(t0, 200), "stack"), stack);
    let before = dog.statuses(at(t0, 200), true)["run"].clone();
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    assert_eq!(rank_field(&fresh, now, "stack"), stack);
    // A beat with no stack is the rank at work again.
    dog.heartbeat(&key(0), "train", 15.0, Some(11), None, at(t0, 210));
    assert_eq!(rank_field(&dog, at(t0, 211), "stack"), Value::Null);
}

/// A new server, started `now`, takes up `status` (a file the old server wrote).
fn restarted(status: &Value, floor: u64, now: Instant) -> Watchdog {
    let dog = Watchdog::new(config(floor));
    assert_eq!(dog.restore("run", &as_file(status), now), Ok(true));
    dog
}

#[test]
fn a_stalled_run_gets_a_fresh_window_at_a_restart_and_keeps_the_quiet_time_it_shows() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // critical after 180 s
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 5));
    }
    // Both ranks have been quiet for 200 s: silent, critical, the job stalled.
    for running in [true, false] {
        // `false` is the file a clean stop leaves (`server_stopped`, no incidents); `true` the
        // last file of a server that was killed.
        let before = dog.statuses(at(t0, 205), running)["run"].clone();
        assert_eq!(before["summary"], if running { "stalled" } else { "server_stopped" });
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        // The first status after the restart, before any sender has reconnected: no stall and
        // no incident, while the senders have their window (the threshold, 60 s); the quiet
        // time it shows is the one it had.
        let status = &fresh.statuses(now, true)["run"];
        assert_eq!(status["summary"], "active");
        assert_eq!(states(&fresh, now), ["reconnecting", "reconnecting"]);
        assert!(status["incidents"].as_array().unwrap().is_empty());
        assert_eq!(status["ranks"][0]["seconds_since_progress"], 200.0);
        assert_eq!(status["ranks"][0]["last_step"], 9);
        // A sender that comes back with nothing new is judged from the restart: active for its
        // threshold, then silent. A new batch keeps the other active.
        fresh.stream_opened(&key(0), now);
        fresh.stream_opened(&key(1), now);
        fresh.batch(&key(1), 1, Some(19), Some(2), at(now, 2));
        assert_eq!(states(&fresh, at(now, 59)), ["active", "active"]);
        assert_eq!(states(&fresh, at(now, 61)), ["silent", "active"]);
        assert_eq!(fresh.statuses(at(now, 61), true)["run"]["summary"], "degraded");
        assert_eq!(rank_field(&fresh, at(now, 179), "severity"), "warning");
        assert_eq!(rank_field(&fresh, at(now, 181), "severity"), "critical");
        // A rank whose sender never returns is reconnecting for the window, then lost.
        let away = restarted(&before, 60, now);
        assert_eq!(states(&away, at(now, 59)), ["reconnecting", "reconnecting"]);
        assert_eq!(states(&away, at(now, 61)), ["lost", "lost"]);
        let status = &away.statuses(at(now, 61), true)["run"];
        assert_eq!(
            (
                &status["summary"],
                &status["incidents"][0]["assessment"],
                &status["incidents"][0]["severity"]
            ),
            (&json!("stalled"), &json!("lost_connection"), &json!("warning"))
        );
    }
}

#[test]
fn time_the_server_was_not_running_is_not_held_against_a_rank() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 5));
    let before = dog.statuses(at(t0, 8), true)["run"].clone(); // active, 3 s since progress
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    // However long the outage was, the file says only how long things had lasted.
    let status = &fresh.statuses(now, true)["run"];
    assert_eq!(status["ranks"][0]["seconds_since_progress"], 3.0);
    assert_eq!(
        (status["summary"].as_str(), states(&fresh, now)),
        (Some("active"), vec!["reconnecting".to_string()])
    );
    // Its sender comes back: active at once. If nobody does, it is lost after the floor.
    assert_eq!(states(&fresh, at(now, 59)), ["reconnecting"]);
    assert_eq!(states(&fresh, at(now, 61)), ["lost"]);
    fresh.stream_opened(&key(0), at(now, 10));
    assert_eq!(states(&fresh, at(now, 11)), ["active"]);
}

#[test]
fn a_slow_ranks_cadence_survives_a_restart() {
    // Batches 400 s apart: the threshold is 5 x 400 s, not the 60 s floor.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    for n in 1..=4u64 {
        dog.batch(&key(0), 1, Some(n as i64 * 50), Some(1), at(t0, n * 400));
    }
    let before = dog.statuses(at(t0, 1600 + 1500), true)["run"].clone();
    assert_eq!(before["summary"], "active");
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    fresh.stream_opened(&key(0), now);
    // Its threshold (5 x 400 s) is kept, and is its window from the restart: 1,600 s quiet
    // when the server stopped, active until 2,000 s after the restart, silent after that.
    assert_eq!(states(&fresh, at(now, 600)), ["active"]);
    assert_eq!(states(&fresh, at(now, 1999)), ["active"]);
    assert_eq!(states(&fresh, at(now, 2001)), ["silent"]);
}

#[test]
fn a_pause_in_progress_and_the_pauses_measured_survive_a_restart() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // pause limit 600 s
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    dog.heartbeat(&key(0), "checkpoint", 15.0, None, None, at(t0, 2));
    dog.heartbeat(&key(0), "train", 15.0, None, None, at(t0, 62)); // a 60 s checkpoint, on record
    dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, 100));
    for second in (115..250).step_by(15) {
        dog.heartbeat(&key(0), "eval", 15.0, None, None, at(t0, second));
    }
    let before = dog.statuses(at(t0, 250), true)["run"].clone();
    assert_eq!(states(&dog, at(t0, 250)), ["paused"]);
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    let status = &fresh.statuses(now, true)["run"];
    assert_eq!(status["pauses"]["checkpoint"]["max_seconds"], 60.0);
    assert_eq!(status["recommended_silent_seconds"], 120.0);
    assert_eq!(status["ranks"][0]["phase"], "eval");
    assert_eq!(status["ranks"][0]["phase_seconds"], 150.0);
    // Its sender and heartbeats come back: active for its window (60 s from the restart),
    // then paused, not silent. Training resumes and the pause is measured without the outage.
    fresh.stream_opened(&key(0), now);
    fresh.heartbeat(&key(0), "eval", 15.0, None, None, at(now, 15));
    assert_eq!(states(&fresh, at(now, 16)), ["active"]);
    assert_eq!(states(&fresh, at(now, 25)), ["active"]);
    let longer = restarted(&before, 60, now);
    longer.stream_opened(&key(0), now);
    for second in (15..200).step_by(15) {
        longer.heartbeat(&key(0), "eval", 15.0, None, None, at(now, second));
    }
    assert_eq!(states(&longer, at(now, 70)), ["paused"]);
    fresh.heartbeat(&key(0), "train", 15.0, None, None, at(now, 30));
    let status = &fresh.statuses(at(now, 31), true)["run"];
    assert_eq!(status["pauses"]["eval"]["count"], 1);
    assert_eq!(status["pauses"]["eval"]["max_seconds"], 180.0);
    assert_eq!(status["pauses"]["checkpoint"]["count"], 1);
}

#[test]
fn missing_ranks_and_the_world_size_survive_a_restart() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in [0, 1] {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(4), at(t0, 1));
        dog.batch(&key(rank), 1, Some(19), Some(4), at(t0, 70));
    }
    let before = dog.statuses(at(t0, 71), true)["run"].clone();
    assert_eq!(before["missing_ranks"], json!([2, 3]));
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    // The run was seen for longer than the floor: the missing ranks are still named at once.
    let status = &fresh.statuses(now, true)["run"];
    assert_eq!(
        (&status["world_size"], &status["missing_ranks"]),
        (&json!(4), &json!([2, 3]))
    );
}

#[test]
fn finished_abandoned_and_unusable_runs_are_not_taken_up() {
    let t0 = Instant::now();
    let fresh = || Watchdog::new(config(60)); // abandoned after 6,000 s
    let new_run = || {
        let dog = fresh();
        for rank in 0..2 {
            dog.stream_opened(&key(rank), t0);
            dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
        }
        dog
    };
    let restore = |status: &Value| {
        let dog = fresh();
        let result = dog.restore("run", &as_file(status), t0);
        (result, dog.statuses(t0, true).len())
    };
    // Finished: nothing to watch.
    let dog = new_run();
    for rank in 0..2 {
        dog.stream_ended(&key(rank), true, at(t0, 2));
    }
    let status = dog.statuses(at(t0, 3), true)["run"].clone();
    assert_eq!(status["summary"], "finished");
    assert_eq!(restore(&status), (Ok(false), 0));
    // Both streams dropped long ago: abandoned. With one stream open and hung, never.
    let dog = new_run();
    for rank in 0..2 {
        dog.stream_ended(&key(rank), false, at(t0, 2));
    }
    let status = dog.statuses(at(t0, 2 + 6000), true)["run"].clone();
    assert_eq!(
        (&status["abandoned"], &status["summary"]),
        (&json!(true), &json!("stalled"))
    );
    assert_eq!(restore(&status), (Ok(false), 0));
    assert_eq!(dog.statuses(at(t0, 2 + 5999), true)["run"]["abandoned"], false);
    let dog = new_run();
    dog.stream_ended(&key(0), false, at(t0, 2));
    let status = dog.statuses(at(t0, 100_000), true)["run"].clone();
    assert_eq!(status["abandoned"], false); // rank 1 is hung with its stream open
    assert_eq!(restore(&status).0, Ok(true));
    // A status an older server wrote has no `restart`.
    let mut old = status.clone();
    old.as_object_mut().unwrap().remove("restart");
    assert_eq!(restore(&old), (Ok(false), 0));
    // A status that cannot be read takes up none of the run's ranks.
    let mut bad = status.clone();
    bad["restart"][1]["gaps_seconds"] = json!("x");
    let (result, ranks) = restore(&bad);
    assert!(result.is_err() && ranks == 0, "{result:?} {ranks}");
    for (field, value) in [("run_id", json!("other")), ("schema_version", json!(2))] {
        let mut wrong = status.clone();
        wrong[field] = value;
        assert!(restore(&wrong).0.is_err());
    }
    let mut negative = status.clone();
    negative["ranks"][0]["seconds_since_progress"] = json!(-1.0);
    assert!(restore(&negative).0.is_err());
}

#[test]
fn a_rank_that_connected_before_the_restore_is_left_alone() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    let before = dog.statuses(at(t0, 5), true)["run"].clone();
    let fresh = Watchdog::new(config(60));
    let now = Instant::now();
    fresh.stream_opened(&key(0), now);
    assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
    let status = &fresh.statuses(now, true)["run"];
    assert_eq!(status["ranks"][0]["last_step"], Value::Null);
    assert_eq!(status["ranks"][0]["stream"], "open");
}

#[test]
fn an_age_longer_than_the_host_has_been_up_is_never_taken_for_zero() {
    let now = Instant::now();
    // Whatever the platform's clock reaches back to, the age is positive, never above what was
    // asked, and nothing panics for absurd values.
    for seconds in [
        1.0,
        86_400.0 * 5.0,
        86_400.0 * 365.0 * 40.0,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        -3.0,
    ] {
        let age = now.saturating_duration_since(ago(now, seconds));
        let asked = Duration::try_from_secs_f64(seconds).unwrap_or(Duration::from_secs(10 * 365 * 86_400));
        assert!(
            age <= asked.min(Duration::from_secs(10 * 365 * 86_400)),
            "{seconds}: {age:?}"
        );
        if seconds >= 1.0 {
            assert!(age > Duration::ZERO, "{seconds}");
        }
    }
    assert_eq!(
        now.saturating_duration_since(ago(now, 1.5)),
        Duration::from_millis(1500)
    );
}

fn state_of(status: &Value, reports: &[(i32, &[&str], &[&str])]) -> (String, Vec<String>) {
    let reports: BTreeMap<i32, RankReport> = reports
        .iter()
        .map(|(rank, kinds, checks)| {
            (
                *rank,
                RankReport {
                    kinds: kinds.iter().map(|k| k.to_string()).collect(),
                    not_checked: checks.iter().map(|k| k.to_string()).collect(),
                    ..Default::default()
                },
            )
        })
        .collect();
    let found = run_state(status, &reports);
    let codes = found["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["code"].as_str().unwrap().to_string())
        .collect();
    (found["state"].as_str().unwrap().to_string(), codes)
}

fn two_ranks(summary: &str) -> Value {
    json!({"summary": summary, "ranks": [{"rank": 0}, {"rank": 1}], "missing_ranks": [], "incidents": [], "world_size": 2})
}

#[test]
fn the_run_state_is_healthy_only_when_every_rank_is_judged_and_clean() {
    let none: &[&str] = &[];
    let clean = [(0, none, none), (1, none, none)];
    assert_eq!(state_of(&two_ranks("active"), &clean), ("healthy".into(), vec![]));
    assert_eq!(state_of(&two_ranks("finished"), &clean), ("healthy".into(), vec![]));
    // Rank 1 not judged: no current report from the judge for it.
    assert_eq!(
        state_of(&two_ranks("active"), &clean[..1]),
        ("unknown".into(), vec!["ranks_unknown".into()])
    );
    // No report at all (a bare server, or no judge has reported yet): no rank is judged, and the reason says
    // why in one sentence that names the judge's command and no `--no-detect` (since
    // Nov 30, 2026; until then a server with `--no-detect` said so here).
    assert_eq!(
        state_of(&two_ranks("active"), &[]),
        ("unknown".into(), vec!["no_steps".into(), "ranks_unknown".into()])
    );
    let detail = run_state(&two_ranks("active"), &BTreeMap::new())["reasons"][1]["detail"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        detail,
        format!("2 ranks without a current report from this server{NO_JUDGE}: nothing is said about incidents on them")
    );
    assert!(
        detail.contains("python -m tensorquill serve") && !detail.contains("--no-detect"),
        "{detail}"
    );
    // With the judge's intake on, a judge is attached and has not reported yet: the words say so and do not
    // send the user to start one; both sentences hold "the judge", which Python's readers look for.
    let pending = run_state_with_intake(&two_ranks("active"), &BTreeMap::new(), true)["reasons"][1]["detail"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        pending,
        format!(
            "2 ranks without a current report from this server{JUDGE_PENDING}: nothing is said about incidents on them"
        )
    );
    assert!(
        !pending.contains("python -m tensorquill serve") && pending.contains("the judge"),
        "{pending}"
    );
    assert!(detail.contains("the judge"), "{detail}");
    // A rank below world_size that never connected, before the status calls it missing.
    let mut early = two_ranks("active");
    early["world_size"] = json!(3);
    assert_eq!(state_of(&early, &clean).1, vec!["ranks_unknown".to_string()]);
    // A rank the status calls missing, with no world_size to expect it by.
    let mut missing = two_ranks("active");
    missing["world_size"] = Value::Null;
    missing["missing_ranks"] = json!([5]);
    let found = run_state(
        &missing,
        &clean
            .iter()
            .map(|(rank, _, _)| (*rank, RankReport::default()))
            .collect(),
    );
    assert_eq!(
        (found["state"].as_str(), &found["reasons"][0]["ranks"]),
        (Some("unknown"), &json!([5]))
    );
    assert_eq!(
        state_of(&two_ranks("server_stopped"), &clean),
        ("unknown".into(), vec!["server_stopped".into()])
    );
    assert_eq!(state_of(&two_ranks("whatever comes next"), &clean).0, "unknown");
    assert_eq!(
        state_of(&two_ranks("stalled"), &clean),
        ("unknown".into(), vec!["status_summary".into()])
    );
    let checks: &[&str] = &["resume_lr"];
    assert_eq!(
        state_of(&two_ranks("active"), &[(0, none, checks), (1, none, none)]),
        ("degraded".into(), vec!["not_checked".into()])
    );
}

#[test]
fn an_incident_on_a_rank_or_in_the_stream_is_unhealthy() {
    let none: &[&str] = &[];
    let spike: &[&str] = &["grad_spike"];
    let (state, codes) = state_of(&two_ranks("active"), &[(0, none, none), (1, spike, none)]);
    assert_eq!((state.as_str(), codes), ("unhealthy", vec!["incidents".to_string()]));
    // A stall is an observation of the stream (a hang, a long pause and a dead sender look
    // the same), so the stalled summary decides: unknown, never healthy.
    let mut stalled = two_ranks("stalled");
    stalled["incidents"] = json!([{"kind": "job_stalled", "step": 4}]);
    assert_eq!(
        state_of(&stalled, &[(0, none, none), (1, none, none)]),
        ("unknown".into(), vec!["status_summary".into(), "observations".into()])
    );
    let mut silent = two_ranks("degraded");
    silent["incidents"] = json!([{"kind": "rank_silent", "step": 4}]);
    assert_eq!(state_of(&silent, &[(0, none, none), (1, none, none)]).0, "unknown");
    // Unhealthy wins over unknown, which wins over degraded; every reason is kept.
    let checks: &[&str] = &["probe"];
    let (state, codes) = state_of(&two_ranks("server_stopped"), &[(0, spike, checks)]);
    assert_eq!(state, "unhealthy");
    assert_eq!(codes, ["incidents", "ranks_unknown", "server_stopped", "not_checked"]);
}

#[test]
fn observations_are_listed_and_never_make_a_run_worse() {
    let none: &[&str] = &[];
    let observed: &[&str] = &["gpu_throttled", "resume_lr_change", "gpu_throttled"];
    let reports: &[(i32, &[&str], &[&str])] = &[(0, observed, none), (1, none, none)];
    assert_eq!(
        state_of(&two_ranks("active"), reports),
        ("healthy".into(), vec!["observations".into()])
    );
    let found = run_state(
        &two_ranks("active"),
        &[(
            0,
            RankReport {
                kinds: observed.iter().map(|k| k.to_string()).collect(),
                ..Default::default()
            },
        )]
        .into_iter()
        .chain([(1, RankReport::default())])
        .collect(),
    );
    assert_eq!(found["reasons"][0]["state"], "healthy");
    assert_eq!(
        found["reasons"][0]["kinds"],
        json!(["gpu_throttled", "resume_lr_change"])
    );
    assert_eq!(
        found["reasons"][0]["detail"],
        "3 observations listed, not counted as failures: gpu_throttled, resume_lr_change"
    );
    // Beside an anomaly: unhealthy, and the observations are still listed after the rest.
    let both: &[&str] = &["gpu_throttled", "grad_spike"];
    assert_eq!(
        state_of(&two_ranks("active"), &[(0, both, none), (1, none, none)]),
        ("unhealthy".into(), vec!["incidents".into(), "observations".into()])
    );
    // Nor lifted: a rank without a report is still unknown.
    assert_eq!(
        state_of(&two_ranks("active"), &[(0, observed, none)]),
        ("unknown".into(), vec!["ranks_unknown".into(), "observations".into()])
    );
    // A kind this version does not know is not assumed harmless.
    let new: &[&str] = &["something_new"];
    assert_eq!(
        state_of(&two_ranks("active"), &[(0, new, none), (1, none, none)]),
        ("unhealthy".into(), vec!["incidents".into()])
    );
}

#[test]
fn the_status_incidents_carry_their_class() {
    let mut status = two_ranks("stalled");
    status["ranks"] = json!([{"rank": 0, "state": "silent", "last_step": 3}]);
    status["duplicate_batches"] = json!({"step": 2, "ranks": [0, 1]});
    let classes: Vec<(String, String)> = incidents(&status)
        .iter()
        .map(|i| (i["kind"].as_str().unwrap().into(), i["class"].as_str().unwrap().into()))
        .collect();
    assert_eq!(
        classes,
        [
            ("job_stalled".into(), "observation".into()),
            ("duplicate_batches".into(), "invariant".into())
        ]
    );
}

/// The judge's cross-rank activation compare raises `replica_activation_mismatch` under `replica.probe.incidents`:
/// the run state counts each as it counts a `replica_drift` from observations, an invariant. A difference kept as
/// evidence (a GPU step entry) or withheld (`not_raised`) is no incident and leaves the run healthy.
#[test]
fn an_activation_mismatch_in_the_cross_rank_object_is_counted_and_evidence_is_not() {
    let ranks0 = || {
        [(0, RankReport::default()), (1, RankReport::default())]
            .into_iter()
            .collect()
    };
    let mut gpu = two_ranks("active");
    gpu["replica"] = json!({"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "probe": {"v": 2,
            "incidents": [], "not_checked": {"check": "replica_probe", "kinds": ["replica_activation_mismatch"],
            "reason": "3 probe steps compared on cuda"}}});
    let found = run_state(&gpu, &ranks0());
    assert_eq!(found["state"], "degraded", "{found}");
    assert_eq!(found["reasons"][0]["checks"], json!(["replica_probe"]), "{found}");
    let none: &[&str] = &[];
    let ranks = || {
        [(0, RankReport::default()), (1, RankReport::default())]
            .into_iter()
            .collect()
    };
    let mut status = two_ranks("active");
    status["replica"] = json!({"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "probe": {"v": 1,
            "steps": [{"step": 999, "result": "differ", "device": "cuda", "can_raise": false,
                       "evidence_only": "bitwise_not_measured_on_gpu"}],
            "incidents": [],
            "not_raised": [{"kind": "replica_activation_mismatch", "step": 1999, "group": [0, 1],
                            "not_read": [{"rank": 1, "column": "extra_json", "step": 1999}]}]}});
    let found = run_state(&status, &ranks());
    assert_eq!(found["state"], "healthy", "{found}");
    assert_eq!(
        state_of(&status, &[(0, none, none), (1, none, none)]),
        ("healthy".into(), Vec::<String>::new())
    );
    status["replica"]["probe"]["incidents"] = json!([{"kind": "replica_activation_mismatch", "step": 999,
            "group": [0, 1, 2], "blocks": ["blocks.1"], "source": "replica_probe"}]);
    let found = run_state(&status, &ranks());
    assert_eq!(found["state"], "unhealthy", "{found}");
    assert_eq!(found["reasons"][0]["code"], "incidents", "{found}");
    assert_eq!(
        found["reasons"][0]["kinds"],
        json!(["replica_activation_mismatch"]),
        "{found}"
    );
    // Beside a drift from observations, both are counted.
    status["replica"]["replica_drift"] = json!([{"step": 99, "parameters": ["w"], "source": "replica"}]);
    let found = run_state(&status, &ranks());
    assert_eq!(
        found["reasons"][0]["kinds"],
        json!(["replica_drift", "replica_activation_mismatch"]),
        "{found}"
    );
}

/// The two kinds of protocol 7 (Nov 30, 2026) are in the class table with the classes `evidence.py` gives them.
/// What the table changes for the server is two things only: the class `with_classes` writes on an incident of
/// the kind (here overriding a wrong one), and whether a kind a report or the cross-rank object lists is an
/// observation, which the run state lists apart and does not count as a failure. Neither new kind is an
/// observation, so the run state with either is the one an unknown kind gives (a kind this version does not know
/// is counted as a failure): the run-state assertions below hold that equality, and the class assertions are
/// what fails without the table's entry. The judge's reports carry no class of their own for the server to
/// read, so a protocol-6 binary given the same reports gives the same run state.
#[test]
fn the_kinds_of_protocol_7_are_classed() {
    assert_eq!(INCIDENT_CLASSES.len(), 36);
    assert_eq!(incident_class("routing_entropy_collapse"), Some("anomaly"));
    assert_eq!(incident_class("replica_activation_mismatch"), Some("invariant"));
    assert_eq!(incident_class("loss_mask_empty"), Some("invariant"));
    let mut found = vec![
        json!({"kind": "routing_entropy_collapse", "step": 3}),
        json!({"kind": "replica_activation_mismatch", "step": 4, "class": "observation"}),
    ];
    with_classes(&mut found);
    assert_eq!(
        (found[0]["class"].as_str(), found[1]["class"].as_str()),
        (Some("anomaly"), Some("invariant"))
    );
    let none: &[&str] = &[];
    for kind in ["routing_entropy_collapse", "replica_activation_mismatch"] {
        let held: &[&str] = &[kind];
        let found = run_state(
            &two_ranks("active"),
            &[(
                0,
                RankReport {
                    kinds: held.iter().map(|k| k.to_string()).collect(),
                    ..Default::default()
                },
            )]
            .into_iter()
            .chain([(1, RankReport::default())])
            .collect(),
        );
        assert_eq!(found["state"], "unhealthy", "{kind}");
        assert_eq!(found["reasons"][0]["kinds"], json!([kind]), "{kind}");
        assert_eq!(
            state_of(&two_ranks("active"), &[(0, held, none), (1, none, none)]).0,
            "unhealthy"
        );
        // The same as an unknown kind gives, and counted because the table says it is no observation.
        let unknown: &[&str] = &["something_new"];
        assert_eq!(
            state_of(&two_ranks("active"), &[(0, held, none), (1, none, none)]),
            state_of(&two_ranks("active"), &[(0, unknown, none), (1, none, none)])
        );
        assert!(
            incident_class(kind).is_some_and(|class| class != "observation"),
            "{kind}"
        );
    }
}

// --- Lane U6 (Nov 19, 2026): a run read as finished or healthy when it is not ---------------

#[test]
fn a_finished_rank_whose_job_starts_again_and_only_beats_is_not_finished() {
    // RS01. config(60): floor 60 s, critical 180 s, start limit 600 s. Attempt 1 stores a
    // batch and closes its stream cleanly: the run is finished.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), true, at(t0, 6));
    assert_eq!(summary(&dog, at(t0, 7)), "finished");
    // A beat of the same attempt after the close (its process's last one) changes nothing.
    assert!(dog.attempt_seen(&key(0), 1, at(t0, 8)));
    assert_eq!(summary(&dog, at(t0, 9)), "finished");
    // The job is started again; the new process beats and never opens its stream.
    for second in (100..1200).step_by(15) {
        assert!(dog.attempt_seen(&key(0), 2, at(t0, second)));
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    let status = &dog.statuses(at(t0, 101), true)["run"];
    let rank = &status["ranks"][0];
    assert_eq!(
        (
            &rank["attempt"],
            &rank["attempt_without_steps"],
            &rank["state"],
            &status["summary"]
        ),
        (&json!(2), &json!(true), &json!("reconnecting"), &json!("active"))
    );
    // Not given up: the time it had been finished is not counted as time disconnected.
    assert_eq!(status["abandoned"], false);
    // It has the start window from its first beat, then it is a stream that did not come
    // back, critical the configured time after the window, as a new attempt dropped is.
    assert_eq!(states(&dog, at(t0, 699)), ["reconnecting"]);
    assert_eq!(states(&dog, at(t0, 701)), ["lost"]);
    assert_eq!(summary(&dog, at(t0, 701)), "stalled");
    assert_eq!(rank_field(&dog, at(t0, 701), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 100 + 781), "severity"), "critical");
    // A restarted server takes the run up: it is not finished.
    let before = dog.statuses(at(t0, 701), true)["run"].clone();
    let now = Instant::now();
    let fresh = Watchdog::new(config(60));
    assert_eq!(fresh.restore("run", &as_file(&before), now), Ok(true));
    let status = &fresh.statuses(now, true)["run"];
    assert_eq!(
        (
            &status["ranks"][0]["state"],
            &status["ranks"][0]["attempt_without_steps"]
        ),
        (&json!("reconnecting"), &json!(true))
    );
    // Its stream opens at last and it stores a batch: active.
    dog.stream_opened(&key(0), at(t0, 1200));
    dog.batch(&key(0), 2, Some(9), Some(1), at(t0, 1210));
    assert_eq!(states(&dog, at(t0, 1211)), ["active"]);
}

#[test]
fn a_new_attempt_that_opens_its_own_stream_and_closes_it_cleanly_is_finished() {
    // RS01's reopening does not keep a rank from finishing: the new attempt opens its stream,
    // stores nothing and closes it cleanly.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 5));
    dog.stream_ended(&key(0), true, at(t0, 6));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 100)));
    assert_eq!(summary(&dog, at(t0, 100)), "active");
    dog.stream_opened(&key(0), at(t0, 101));
    dog.stream_ended(&key(0), true, at(t0, 102));
    assert_eq!(summary(&dog, at(t0, 103)), "finished");
    assert_eq!(summary(&dog, at(t0, 5000)), "finished");
}

#[test]
fn a_run_is_not_finished_while_an_expected_rank_has_not_been_seen() {
    // RS02. A world of two: rank 0 runs and closes cleanly inside the grace; rank 1 has not
    // connected. Inside the grace nothing is missing yet and no alarm is raised, but the run
    // has not finished.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(2), at(t0, 1));
    dog.stream_ended(&key(0), true, at(t0, 2));
    let status = dog.statuses(at(t0, 3), true)["run"].clone();
    assert_eq!(
        (&status["summary"], &status["missing_ranks"]),
        (&json!("active"), &json!([]))
    );
    assert!(status["incidents"].as_array().unwrap().is_empty());
    // After the grace rank 1 is missing.
    let late = dog.statuses(at(t0, 61), true)["run"].clone();
    assert_eq!(
        (&late["summary"], &late["missing_ranks"]),
        (&json!("degraded"), &json!([1]))
    );
    // A restart inside the grace takes the run up; rank 1 is missing once the grace that began
    // when the run was first seen has passed, and the run finishes when it has finished too.
    let now = Instant::now();
    let fresh = Watchdog::new(config(60));
    assert_eq!(fresh.restore("run", &as_file(&status), now), Ok(true));
    assert_eq!(fresh.statuses(now, true)["run"]["summary"], "active");
    let later = now + Duration::from_secs(60);
    assert_eq!(fresh.statuses(later, true)["run"]["missing_ranks"], json!([1]));
    fresh.stream_opened(&key(1), later);
    fresh.batch(&key(1), 1, Some(9), Some(2), later + Duration::from_secs(1));
    fresh.stream_ended(&key(1), true, later + Duration::from_secs(2));
    assert_eq!(
        fresh.statuses(later + Duration::from_secs(3), true)["run"]["summary"],
        "finished"
    );
    // A restart after the grace takes it up too, with rank 1 missing at once.
    let now = Instant::now();
    let fresh = Watchdog::new(config(60));
    assert_eq!(fresh.restore("run", &as_file(&late), now), Ok(true));
    let status = &fresh.statuses(now, true)["run"];
    assert_eq!(
        (&status["summary"], &status["missing_ranks"]),
        (&json!("degraded"), &json!([1]))
    );
}

#[test]
fn a_report_of_an_earlier_attempt_does_not_make_the_rank_judged() {
    // RS04. The rank's report is of attempt 1; attempt 2 has been seen in the beats
    // and has stored nothing. The cached report is not about what the status shows.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    let status = dog.statuses(at(t0, 2), true)["run"].clone();
    let ours = BTreeMap::from([(0, RankReport::default())]);
    // Default reports are of attempt 0, as are status entries without one; here the status
    // names attempt 1, so the report is current only once it names attempt 1 too.
    let mut current = status.clone();
    current["ranks"][0]["attempt"] = json!(0);
    assert_eq!(run_state(&current, &ours)["state"], "healthy");
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 3)));
    let status = dog.statuses(at(t0, 4), true)["run"].clone();
    assert_eq!(status["ranks"][0]["attempt_without_steps"], true);
    let mut stale = status.clone();
    stale["ranks"][0]["attempt"] = json!(0); // the report's attempt, and still without steps
    let found = run_state(&stale, &ours);
    assert_eq!(found["state"], "unknown", "{found}");
    assert_eq!(found["reasons"][1]["ranks"], json!([0]), "{found}");
    let found = run_state(&status, &ours);
    assert_eq!(found["state"], "unknown", "{found}");
    // The incidents it found are still listed: they were found in stored rows.
    let found_one = BTreeMap::from([(
        0,
        RankReport {
            kinds: vec!["non_finite".into()],
            attempt: 1,
            ..Default::default()
        },
    )]);
    let found = run_state(&status, &found_one);
    assert_eq!(found["state"], "unhealthy", "{found}");
    let codes: Vec<&str> = found["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|reason| reason["code"].as_str().unwrap())
        .collect();
    assert_eq!(codes, ["incidents", "no_steps", "ranks_unknown"]);
    // A report behind the store judges nothing either, and its incidents are listed.
    let mut behind = found_one.clone();
    behind.get_mut(&0).unwrap().behind = true;
    let mut same = status.clone();
    same["ranks"][0]["attempt"] = json!(1);
    same["ranks"][0]
        .as_object_mut()
        .unwrap()
        .remove("attempt_without_steps");
    assert_eq!(run_state(&same, &found_one)["reasons"].as_array().unwrap().len(), 1);
    let found = run_state(&same, &behind);
    assert_eq!(
        (&found["state"], &found["reasons"][2]["ranks"]),
        (&json!("unhealthy"), &json!([0])),
        "{found}"
    );
}

/// RS06 (RUST-07). An attempt that died in an evaluation, and the job started again three
/// hours later: the new attempt's first beat in `train` does not close the dead attempt's
/// pause over the whole downtime, which made `recommended_silent_seconds` 21,600.
#[test]
fn a_new_attempt_does_not_measure_the_downtime_as_the_dead_attempts_pause() {
    let t0 = Instant::now();
    let dog = Watchdog::new(WatchdogConfig::default());
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, t0);
    dog.batch(&key(0), 1, Some(49), Some(1), at(t0, 1));
    dog.heartbeat(&key(0), "eval", 15.0, Some(50), None, at(t0, 2)); // an evaluation starts
    dog.stream_ended(&key(0), false, at(t0, 60)); // and the process dies in it
    let t1 = at(t0, 3 * 3600);
    dog.stream_opened(&key(0), t1);
    assert!(dog.attempt_seen(&key(0), 2, t1));
    // The new attempt is in training from its first beat, until it says otherwise.
    assert_eq!(rank_field(&dog, at(t1, 1), "phase"), "train");
    assert_eq!(rank_field(&dog, at(t1, 1), "phase_seconds"), 1.0);
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, t1);
    dog.batch(&key(0), 2, Some(9), Some(1), at(t1, 5));
    let status = &dog.statuses(at(t1, 6), true)["run"];
    assert_eq!(status["pauses"], json!({}), "{status}");
    assert_eq!(status["recommended_silent_seconds"], Value::Null);
    // The new attempt's own pauses are measured as before.
    dog.heartbeat(&key(0), "eval", 15.0, Some(10), None, at(t1, 10));
    dog.heartbeat(&key(0), "train", 15.0, Some(10), None, at(t1, 70));
    let status = &dog.statuses(at(t1, 71), true)["run"];
    assert_eq!(
        (
            &status["pauses"]["eval"]["count"],
            &status["pauses"]["eval"]["max_seconds"]
        ),
        (&json!(1), &json!(60.0))
    );
    assert_eq!(status["recommended_silent_seconds"], 300.0); // the floor
}

/// A rank that trains, then enters `eval` with a beat that also carries the counter's last
/// rise (or, with `moved_after`, whose counter rises that many seconds into the pause), and
/// beats on in `eval` with no more work. The status is written `age` seconds into the pause;
/// the same pause then goes on for 360 s more, once on this server and once on a server
/// restarted from that status at the moment it was written. Their rank entries, in that order.
fn a_pause_over_a_restart(age: f64, moved_after: Option<u64>) -> (Value, Value) {
    let t0 = Instant::now();
    let config = WatchdogConfig::default();
    let dog = Watchdog::new(config);
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.heartbeat(&key(0), "train", 15.0, Some(0), None, t0);
    for i in 1..=10u64 {
        dog.batch(&key(0), 1, Some(i as i64 * 10 - 1), Some(1), at(t0, i));
        dog.heartbeat(&key(0), "train", 15.0, Some(i as i64 * 10), None, at(t0, i));
    }
    let pause = at(t0, 11);
    let work = |second: f64| {
        if moved_after.is_some_and(|after| second >= after as f64) {
            106
        } else {
            105
        }
    };
    dog.heartbeat(&key(0), "eval", 15.0, Some(105), None, pause);
    let mut beats: Vec<f64> = (1..)
        .map(|n| n as f64 * 15.0)
        .take_while(|second| *second < age)
        .collect();
    beats.extend(moved_after.map(|after| after as f64));
    beats.sort_by(f64::total_cmp);
    for second in beats {
        dog.heartbeat(
            &key(0),
            "eval",
            15.0,
            Some(work(second)),
            None,
            pause + Duration::from_secs_f64(second),
        );
    }
    let written = pause + Duration::from_secs_f64(age);
    let status = dog.statuses(written, true)["run"].clone();
    let fresh = Watchdog::new(config);
    assert!(fresh.restore("run", &status, written).unwrap());
    fresh.stream_opened(&key(0), at(written, 1));
    for second in (15..=360).step_by(15) {
        for server in [&dog, &fresh] {
            server.heartbeat(
                &key(0),
                "eval",
                15.0,
                Some(work(age + 360.0)),
                None,
                at(written, second),
            );
        }
    }
    let later = at(written, 361);
    (
        dog.statuses(later, true)["run"]["ranks"][0].clone(),
        fresh.statuses(later, true)["run"]["ranks"][0].clone(),
    )
}

/// RS07 (RUST-08). The time since the counter moved is kept to the millisecond and the
/// phase's age to the tenth, so a pause that began with the counter's last rise, written when
/// its age rounds up, read after a restart as if the counter had moved inside it: `silent`,
/// although without the restart it is `paused`. Both rounding directions, and a counter that
/// did move inside the pause, which is a stuck pause on either side of a restart.
#[test]
fn a_pause_that_began_with_the_counters_last_rise_is_still_a_pause_after_a_restart() {
    for age in [400.04, 400.06, 0.24, 0.266, 0.05, 12.35] {
        let (kept, restarted) = a_pause_over_a_restart(age, None);
        assert_eq!(
            (kept["state"].as_str(), restarted["state"].as_str()),
            (Some("paused"), Some("paused")),
            "written {age} s into the pause: {kept} / {restarted}"
        );
    }
    let (kept, restarted) = a_pause_over_a_restart(400.06, Some(20));
    assert_eq!(
        (kept["state"].as_str(), restarted["state"].as_str()),
        (Some("silent"), Some("silent")),
        "{kept} / {restarted}"
    );
}

/// RS08 (RUST-09). Before its first stored batch an unresponsive rank's quiet time was counted
/// from the rank's creation, so a rank whose heartbeats stopped after a long compile went from
/// `starting` to `critical` with no warning. It is counted as a silent rank's is: from the
/// counter's last rise once it has stepped, and otherwise from its last sign of work with the
/// start limit before it is critical.
#[test]
fn an_unresponsive_rank_before_its_first_batch_is_warned_of_first() {
    let defaults = WatchdogConfig::default(); // start 1,800 s, critical 900 s
    let t0 = Instant::now();
    // A compile of 1,000 s (heartbeats every 15 s, the counter at 0), then the beats stop.
    let dog = Watchdog::new(defaults);
    dog.stream_opened(&key(0), t0);
    for second in (0..=1000).step_by(10) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 1030)), ["starting"]);
    assert_eq!(states(&dog, at(t0, 1060)), ["unresponsive"]);
    assert_eq!(rank_field(&dog, at(t0, 1060), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 2699), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 2701), "severity"), "critical");

    // The same compile, then four training steps on the counter, then the beats stop.
    let dog = Watchdog::new(defaults);
    dog.stream_opened(&key(0), t0);
    for second in (0..=990).step_by(15) {
        dog.heartbeat(&key(0), "train", 15.0, Some(0), None, at(t0, second));
    }
    for (step, second) in [1000, 1015, 1030, 1045].into_iter().enumerate() {
        dog.heartbeat(&key(0), "train", 15.0, Some(step as i64 + 1), None, at(t0, second));
    }
    assert_eq!(states(&dog, at(t0, 1100)), ["unresponsive"]);
    assert_eq!(rank_field(&dog, at(t0, 1100), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 1045 + 899), "severity"), "warning");
    assert_eq!(rank_field(&dog, at(t0, 1045 + 901), "severity"), "critical");
}

/// RS13. A run is let go of only when it is settled: every rank finished (and the whole world
/// seen), or the run abandoned; never with a stream open.
#[test]
fn a_run_is_let_go_of_only_once_it_is_finished_or_abandoned() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60)); // abandoned after 6,000 s
    for rank in 0..2 {
        dog.stream_opened(&key(rank), t0);
        dog.batch(&key(rank), 1, Some(9), Some(2), at(t0, 1));
    }
    dog.stream_ended(&key(0), true, at(t0, 2));
    assert!(!dog.evict("run", at(t0, 3)), "rank 1's stream is open");
    dog.stream_ended(&key(1), false, at(t0, 3));
    assert!(!dog.evict("run", at(t0, 100)), "lost, not abandoned");
    assert_eq!(dog.run_ids().len(), 1);
    assert!(dog.evict("run", at(t0, 6004)), "abandoned");
    assert!(dog.run_ids().is_empty());
    assert!(dog.evict("run", at(t0, 6005)), "nothing held");
    for rank in 0..2 {
        dog.stream_opened(&key(rank), at(t0, 7000));
        dog.batch(&key(rank), 1, Some(19), Some(2), at(t0, 7001));
        dog.stream_ended(&key(rank), true, at(t0, 7002));
    }
    assert!(dog.evict("run", at(t0, 7003)), "finished");
    assert!(dog.run_ids().is_empty());
}

/// RUST-13. The merged pauses' `last_seconds` is the pause that ended last, of any rank; it was
/// the highest rank's.
#[test]
fn the_merged_pauses_last_is_the_one_that_ended_last() {
    for (earlier, newer) in [(1, 0), (0, 1)] {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in [0, 1] {
            dog.stream_opened(&key(rank), t0);
            dog.heartbeat(&key(rank), "train", 15.0, None, None, t0);
        }
        dog.heartbeat(&key(earlier), "eval", 15.0, None, None, at(t0, 10));
        dog.heartbeat(&key(earlier), "train", 15.0, None, None, at(t0, 70)); // 60 s, ended at 70 s
        dog.heartbeat(&key(newer), "eval", 15.0, None, None, at(t0, 100));
        dog.heartbeat(&key(newer), "train", 15.0, None, None, at(t0, 120)); // 20 s, ended at 120 s
        let eval = &dog.statuses(at(t0, 130), true)["run"]["pauses"]["eval"];
        assert_eq!(
            (&eval["count"], &eval["max_seconds"], &eval["last_seconds"]),
            (&json!(2), &json!(60.0), &json!(20.0)),
            "rank {newer}'s pause ended last"
        );
    }
}

/// RUST-13's open part. The order in which the ranks' pauses ended survives a restart: the run's
/// `last_seconds` is still the pause that ended last of any rank, whichever rank it was. Until
/// Nov 19, 2026 the restart carried no end, every restored pause counted as ended at once, and
/// the highest rank's won (60 s here where the newest was 20 s). A status written before the end
/// was carried still restores, as before; a pause that ends after the restart is the newest.
#[test]
fn the_merged_pauses_last_is_the_one_that_ended_last_after_a_restart() {
    for (earlier, newer) in [(1, 0), (0, 1)] {
        let t0 = Instant::now();
        let dog = Watchdog::new(config(60));
        for rank in [0, 1] {
            dog.stream_opened(&key(rank), t0);
            dog.heartbeat(&key(rank), "train", 15.0, None, None, t0);
        }
        dog.heartbeat(&key(earlier), "eval", 15.0, None, None, at(t0, 10));
        dog.heartbeat(&key(earlier), "train", 15.0, None, None, at(t0, 70)); // 60 s, ended at 70 s
        dog.heartbeat(&key(newer), "eval", 15.0, None, None, at(t0, 100));
        dog.heartbeat(&key(newer), "train", 15.0, None, None, at(t0, 120)); // 20 s, ended at 120 s
        let before = as_file(&dog.statuses(at(t0, 130), true)["run"]);
        let now = Instant::now();
        let fresh = restarted(&before, 60, now);
        let eval = &fresh.statuses(now, true)["run"]["pauses"]["eval"];
        assert_eq!(
            (&eval["count"], &eval["max_seconds"], &eval["last_seconds"]),
            (&json!(2), &json!(60.0), &json!(20.0)),
            "rank {newer}'s pause ended last, before the restart"
        );
        // A pause that ends after the restart is newer than both.
        fresh.stream_opened(&key(earlier), now);
        fresh.heartbeat(&key(earlier), "eval", 15.0, None, None, at(now, 1));
        fresh.heartbeat(&key(earlier), "train", 15.0, None, None, at(now, 6));
        let eval = &fresh.statuses(at(now, 7), true)["run"]["pauses"]["eval"];
        assert_eq!(
            eval["last_seconds"],
            json!(5.0),
            "the pause after the restart ended last"
        );
        // A status written before the end was carried restores as before.
        let mut older = before.clone();
        for carry in older["restart"].as_array_mut().unwrap() {
            for stats in carry["pauses"].as_object_mut().unwrap().values_mut() {
                stats.as_object_mut().unwrap().remove("ended_seconds");
            }
        }
        let fresh = restarted(&older, 60, now);
        assert_eq!(fresh.statuses(now, true)["run"]["pauses"]["eval"]["count"], json!(2));
    }
}

/// A sender that names a new phase at every pause keeps at most `PHASES_KEPT` phases by name, in its rank's carry
/// and in the run's pauses; the pauses of the others are added under `OTHER_PHASES`, every one counted, and the
/// longest still sizes `recommended_silent_seconds`. A status that names more, written before the bound, is
/// restored within it. Until Dec 3, 2026 every phase named was kept, and the status grew with each.
#[test]
fn the_phases_a_rank_names_are_bounded_and_the_rest_counted_under_one_name() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in [0, 1] {
        dog.stream_opened(&key(rank), t0);
        dog.heartbeat(&key(rank), "train", 15.0, None, None, t0);
        for i in 0..40u64 {
            let start = 10 + i * 3;
            // Every pause lasts 1 s but the last, of 50 s, in a phase past the bound.
            let end = if i == 39 { start + 50 } else { start + 1 };
            dog.heartbeat(&key(rank), &format!("r{rank}p{i:02}"), 15.0, None, None, at(t0, start));
            dog.heartbeat(&key(rank), "train", 15.0, None, None, at(t0, end));
        }
    }
    let status = dog.statuses(at(t0, 300), true).remove("run").unwrap();
    let counted = |pauses: &Value| -> u64 {
        pauses
            .as_object()
            .unwrap()
            .values()
            .map(|stats| stats["count"].as_u64().unwrap())
            .sum()
    };
    let run = &status["pauses"];
    assert_eq!(run.as_object().unwrap().len(), PHASES_KEPT + 1, "{run}");
    assert_eq!(counted(run), 80, "{run}");
    assert_eq!(run[OTHER_PHASES]["max_seconds"], json!(50.0), "{run}");
    // Rank 0's first phases by name, in rank order, then none of rank 1's.
    assert_eq!(run["r0p00"]["count"], json!(1), "{run}");
    assert!(run.get("r1p00").is_none(), "{run}");
    assert_eq!(status["recommended_silent_seconds"], json!(100.0));
    for carry in status["restart"].as_array().unwrap() {
        assert_eq!(carry["pauses"].as_object().unwrap().len(), PHASES_KEPT + 1, "{carry}");
        assert_eq!(counted(&carry["pauses"]), 40, "{carry}");
    }
    // A status written before the bound, naming 40 phases for rank 0: restored within it, every pause counted.
    let mut before = as_file(&status);
    for carry in before["restart"].as_array_mut().unwrap() {
        if carry["rank"] == 0 {
            let stats = carry["pauses"]["r0p00"].clone();
            carry["pauses"] = Value::Object((0..40).map(|i| (format!("old{i:02}"), stats.clone())).collect());
        }
    }
    let now = Instant::now();
    let fresh = restarted(&before, 60, now);
    let status = fresh.statuses(now, true).remove("run").unwrap();
    let rank0 = status["restart"]
        .as_array()
        .unwrap()
        .iter()
        .find(|carry| carry["rank"] == 0)
        .unwrap()
        .clone();
    assert_eq!(rank0["pauses"].as_object().unwrap().len(), PHASES_KEPT + 1, "{rank0}");
    assert_eq!(counted(&rank0["pauses"]), 40, "{rank0}");
    assert_eq!(status["pauses"].as_object().unwrap().len(), PHASES_KEPT + 1);
}

// Contract 3 (C03, decided Nov 19, 2026): capture stopped, on a streaming run.

#[test]
fn w2_a_stopped_capture_is_its_own_state_in_every_stream_state_and_over_a_restart() {
    // config(60): floor 60 s; beats every 5 s are stale after 30 s.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.heartbeat(&key(0), "train", 5.0, Some(0), None, t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    dog.capture_stopped(&key(0), "sink_error", at(t0, 2));
    // The work counter stands still while training goes on; a stack sent now is not kept.
    for second in (2..=400).step_by(5) {
        dog.heartbeat(
            &key(0),
            "train",
            5.0,
            Some(10),
            Some(json!({"threads": []})),
            at(t0, second),
        );
    }
    let status = &dog.statuses(at(t0, 400), true)["run"];
    let entry = &status["ranks"][0];
    assert_eq!(
        (entry["state"].as_str(), &entry["severity"]),
        (Some("capture_stopped"), &json!(null))
    );
    assert_eq!(entry["capture_stopped"]["reason"], "sink_error");
    assert_eq!(entry["capture_stopped"]["seconds"], 398.0);
    assert!(entry.get("stack").is_none());
    assert_eq!(status["summary"], "capture_stopped");
    assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
    let state = run_state(status, &BTreeMap::new());
    assert_eq!(state["state"], "unknown");
    assert!(state["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["code"] == "capture_stopped" && r["ranks"] == json!([0])));
    // Beats stop with the stream open: a frozen process, and the stop is still on record.
    let entry = &dog.statuses(at(t0, 431), true)["run"]["ranks"][0];
    assert_eq!(entry["state"], "unresponsive");
    assert_eq!(entry["capture_stopped"]["reason"], "sink_error");
    // A restart then keeps the reason; the rank reads capture_stopped again once it beats.
    let status = dog.statuses(at(t0, 431), true)["run"].clone();
    let now = Instant::now();
    let again = restarted(&status, 60, now);
    let entry = &again.statuses(now, true)["run"]["ranks"][0];
    assert_eq!(entry["capture_stopped"]["reason"], "sink_error");
    assert_ne!(again.statuses(now, true)["run"]["summary"], "finished");
    again.heartbeat(&key(0), "train", 5.0, Some(10), None, now);
    assert_eq!(states(&again, now), ["capture_stopped"]);
    // A clean close: still not finished.
    dog.heartbeat(&key(0), "train", 5.0, Some(10), None, at(t0, 440));
    dog.stream_ended(&key(0), true, at(t0, 441));
    let status = &dog.statuses(at(t0, 5000), true)["run"];
    assert_eq!(
        (
            status["ranks"][0]["stream"].as_str(),
            status["ranks"][0]["state"].as_str(),
            status["summary"].as_str()
        ),
        (Some("finished"), Some("capture_stopped"), Some("capture_stopped"))
    );
    // A new attempt takes the rank and is watched again.
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 5001)));
    dog.stream_opened(&key(0), at(t0, 5002));
    dog.batch(&key(0), 2, Some(0), Some(1), at(t0, 5003));
    let entry = &dog.statuses(at(t0, 5004), true)["run"]["ranks"][0];
    assert_eq!(entry["state"], "active");
    assert!(entry.get("capture_stopped").is_none());
}

#[test]
fn w2_a_stopped_capture_beside_an_active_rank_is_degraded_with_no_progress_incident() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    for rank in [0, 1] {
        dog.stream_opened(&key(rank), t0);
        dog.heartbeat(&key(rank), "train", 5.0, Some(0), None, t0);
        dog.batch(&key(rank), 0, Some(9), Some(2), at(t0, 1));
    }
    dog.capture_stopped(&key(1), "writer_behind", at(t0, 2));
    dog.heartbeat(&key(1), "train", 5.0, Some(10), None, at(t0, 20));
    dog.batch(&key(0), 0, Some(19), Some(2), at(t0, 20));
    let status = &dog.statuses(at(t0, 21), true)["run"];
    assert_eq!(status["summary"], "degraded");
    assert!(status["incidents"].as_array().unwrap().is_empty(), "{status}");
}

// Contract 1 (RS05): ownership by the order, not by number.

#[test]
fn w2_the_stores_order_owns_the_rank_over_a_restored_status_and_late_rows_are_counted() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 900, t0));
    dog.batch(&key(0), 900, Some(100), Some(1), at(t0, 10));
    let before_b = dog.statuses(at(t0, 11), true)["run"].clone();
    // A restart from a status written before B's claim, with the store's order [900, 2].
    let now = Instant::now();
    let again = restarted(&before_b, 60, now);
    let mut order = AttemptOrder::default();
    order.place_claim(900, 0);
    order.place_claim(2, 0);
    order.on_disk = true;
    again.load_order(&key(0), order, now);
    let entry = &again.statuses(now, true)["run"]["ranks"][0];
    assert_eq!(
        (&entry["attempt"], &entry["last_step"], &entry["attempt_without_steps"]),
        (&json!(2), &json!(null), &json!(true))
    );
    assert_eq!(entry["severity"], json!(null));
    // A's late step: stored, counted, not progress; A's beat is not taken.
    assert!(!again.attempt_seen(&key(0), 900, now));
    again.superseded(&key(0), 1, now);
    again.batch(&key(0), 900, Some(101), Some(1), now);
    let entry = &again.statuses(now, true)["run"]["ranks"][0];
    assert_eq!(
        (&entry["attempt"], &entry["last_step"], &entry["superseded_rows"]),
        (&json!(2), &json!(null), &json!(1))
    );
    // B's first row.
    again.stream_opened(&key(0), now);
    again.batch(&key(0), 2, Some(30), Some(1), now);
    let entry = &again.statuses(now, true)["run"]["ranks"][0];
    assert_eq!(
        (&entry["attempt"], &entry["last_step"], entry["state"].as_str()),
        (&json!(2), &json!(30), Some("active"))
    );
    assert_eq!(again.statuses(now, true)["run"]["restart"][0]["superseded_rows"], 1);
}

#[test]
fn w2_a_stream_of_an_earlier_attempt_that_closes_cleanly_does_not_finish_the_rank() {
    // RS01's open case: B's first beat while A's stream is still open, then A's clean close.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 10)));
    // `Ingest` finds the open stream named attempt 1, which no longer owns the rank.
    dog.stream_superseded(&key(0), at(t0, 10));
    assert_eq!(states(&dog, at(t0, 11)), ["reconnecting"]);
    // The start window (600 s with config(60)) from the beat at 10 s, then lost.
    assert_eq!(states(&dog, at(t0, 609)), ["reconnecting"], "under the start window");
    assert_eq!(states(&dog, at(t0, 611)), ["lost"]);
}

#[test]
fn w2_a_new_attempt_whose_rows_come_before_its_first_beat_still_owns_the_rank() {
    // A sender that names no `sender_attempt` (every SDK before Nov 19, 2026): attempt 1 is
    // claimed and steps; the job starts again as attempt 2, and its rows reach the server before
    // any beat naming it (its first beat was lost in an outage the stream outlived). On
    // `66b52d7` attempt 2 owned the rank; it must still.
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.batch(&key(0), 1, Some(99), Some(1), at(t0, 10));
    dog.batch(&key(0), 2, Some(30), Some(1), at(t0, 20));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 21)));
    let entry = &dog.statuses(at(t0, 22), true)["run"]["ranks"][0];
    assert_eq!(
        (&entry["attempt"], &entry["last_step"], entry["state"].as_str()),
        (&json!(2), &json!(30), Some("active"))
    );
}

// L30 (wave AE, contract section 6): rows not stored because their step was not newer.

#[test]
fn the_counts_of_rows_not_newer_are_on_the_entry_and_in_restart_only_above_zero_and_survive_a_restart() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    dog.not_newer(&key(0), 0, at(t0, 1));
    dog.late_confirmed(&key(0), 0, at(t0, 1));
    let status = dog.statuses(at(t0, 2), true)["run"].clone();
    for (place, value) in [("entry", &status["ranks"][0]), ("restart", &status["restart"][0])] {
        assert!(
            value.get("rows_not_newer").is_none() && value.get("late_steps_confirmed").is_none(),
            "{place}: {value}"
        );
    }
    dog.not_newer(&key(0), 3, at(t0, 3));
    dog.not_newer(&key(0), 2, at(t0, 3));
    dog.late_confirmed(&key(0), 1, at(t0, 3));
    let status = dog.statuses(at(t0, 4), true)["run"].clone();
    for value in [&status["ranks"][0], &status["restart"][0]] {
        assert_eq!(
            (&value["rows_not_newer"], &value["late_steps_confirmed"]),
            (&json!(5), &json!(1)),
            "{value}"
        );
    }
    let now = Instant::now();
    let again = restarted(&status, 60, now);
    again.not_newer(&key(0), 1, now);
    let entry = &again.statuses(now, true)["run"]["ranks"][0];
    assert_eq!(
        (&entry["rows_not_newer"], &entry["late_steps_confirmed"]),
        (&json!(6), &json!(1)),
        "{entry}"
    );
}

// Wave AL, section 4.5 (lane AL-2′): scalar-only rows not stored because their `seq` was not newer.

#[test]
fn scalars_not_newer_is_on_the_entry_and_in_restart_only_above_zero_survives_a_restart_and_is_no_progress() {
    let t0 = Instant::now();
    let dog = Watchdog::new(config(60));
    dog.stream_opened(&key(0), t0);
    dog.batch(&key(0), 1, Some(9), Some(1), at(t0, 1));
    dog.scalars_not_newer(&key(0), 0, at(t0, 1));
    let status = dog.statuses(at(t0, 2), true)["run"].clone();
    for (place, value) in [("entry", &status["ranks"][0]), ("restart", &status["restart"][0])] {
        assert!(value.get("scalars_not_newer").is_none(), "{place}: {value}");
    }
    dog.scalars_not_newer(&key(0), 2, at(t0, 30));
    let status = dog.statuses(at(t0, 31), true)["run"].clone();
    for value in [&status["ranks"][0], &status["restart"][0]] {
        assert_eq!(value["scalars_not_newer"], json!(2), "{value}");
        assert!(value.get("rows_not_newer").is_none(), "{value}");
    }
    let entry = &status["ranks"][0];
    assert_eq!(entry["last_step"], json!(9), "{entry}");
    assert_eq!(
        entry["seconds_since_progress"],
        json!(30.0),
        "a scalar row is no progress: {entry}"
    );
    let now = Instant::now();
    let again = restarted(&status, 60, now);
    again.scalars_not_newer(&key(0), 1, now);
    let entry = &again.statuses(now, true)["run"]["ranks"][0];
    assert_eq!(entry["scalars_not_newer"], json!(3), "{entry}");
}
