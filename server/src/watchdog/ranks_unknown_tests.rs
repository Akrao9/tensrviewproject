//! Lane AR-4 of wave AR, follow-up 1: the watchdog walks no rank number above the server's limit of
//! 100,000 ranks, whether a sender names it as a world size or as its own rank, and a status lists at
//! most 1,000 missing ranks and counts the rest.
//!
//! On `ce9da4a` `run_status` took the expected ranks as the larger of the largest world size sent
//! and the highest rank seen plus one, and listed every one of them not seen in `missing_ranks`. A
//! world size of 2,147,483,647 made every status of the run walk two thousand million ranks and
//! build a list of about 8 GB; a lone rank 2,147,483,647 overflowed `highest + 1`. These tests show
//! the fault with a few hundred thousand ranks, which the base walks in well under a second: each
//! asserts what the status holds and how large it is, and only then, with a generous bound, how long
//! it took. `i32::MAX` was added to them once the walk was bounded.
//!
//! The clock: a silence floor of 60 s. The rank stores a step at 1 s and at 70 s, and the status is
//! written at 71 s, past the floor, so every rank expected and not seen is missing.

use super::test_support::{at, config, key, RUN};
use super::*;
use serde_json::json;

/// The most bytes the status of a one-rank run may take, whatever world size or rank it names.
const SMALL: usize = 64 * 1024;

/// A generous bound on the time a status takes to write: a second check, after the sizes, since
/// other builds share this machine.
const QUICK: Duration = Duration::from_secs(5);

/// A watchdog of one run whose `ranks` each stored a step at 1 s and at 70 s, naming `world_size`.
fn watched(t0: Instant, ranks: &[i32], world_size: Option<i32>) -> Watchdog {
    let dog = Watchdog::new(config());
    for rank in ranks {
        dog.stream_opened(&key(*rank), t0);
        dog.batch(&key(*rank), 1, Some(9), world_size, at(t0, 1));
        dog.batch(&key(*rank), 1, Some(19), world_size, at(t0, 70));
    }
    dog
}

/// The run's status at 71 s, with its run state as `ingest` adds it (no report: nothing judged),
/// and the time both took.
fn settled(ranks: &[i32], world_size: Option<i32>) -> (Value, Duration) {
    let t0 = Instant::now();
    let dog = watched(t0, ranks, world_size);
    let started = Instant::now();
    let mut status = dog.statuses(at(t0, 71), true).remove(RUN).unwrap();
    status["run_state"] = run_state(&status, &BTreeMap::new());
    (status, started.elapsed())
}

fn size(status: &Value) -> usize {
    serde_json::to_vec(status).unwrap().len()
}

/// The `ranks_unknown` reason of a status's run state.
fn ranks_unknown(status: &Value) -> Value {
    status["run_state"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .find(|reason| reason["code"] == "ranks_unknown")
        .cloned()
        .unwrap_or_else(|| panic!("no ranks_unknown in {}", status["run_state"]))
}

fn ranks(status: &Value) -> Vec<i64> {
    status["ranks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["rank"].as_i64().unwrap())
        .collect()
}

/// A world size over the limit is not one the server takes: the status writes none, walks no rank
/// for it, and reads the run as one with no world size. On the base, 399,999 missing ranks.
#[test]
fn a_world_size_over_the_limit_is_not_taken_and_its_ranks_are_not_walked() {
    let worlds = [400_000, 100_001, i32::MAX];
    for world in worlds {
        let (status, took) = settled(&[0], Some(world));
        let seen = format!(
            "world size {world}: {} bytes, missing_ranks of {} entries",
            size(&status),
            status["missing_ranks"].as_array().map_or(0, Vec::len)
        );
        assert!(size(&status) < SMALL, "{seen}");
        assert_eq!(status["world_size"], Value::Null, "{seen}");
        assert_eq!(status["missing_ranks"], json!([]), "{seen}");
        assert!(status.get("missing_ranks_omitted").is_none(), "{seen}");
        assert_eq!(status["summary"], "active", "{seen}");
        assert!(ranks_unknown(&status).get("ranks_omitted").is_none(), "{seen}");
        assert!(took < QUICK, "{seen}: {took:?}");
    }
}

/// A world size below 1 is stored with its batch and is not one the watchdog uses: the status writes
/// none and reads the run as one with no world size, sent or restored. Until Dec 3, 2026 a world size
/// of -5 was written into the status as it came.
#[test]
fn a_world_size_below_one_is_not_written_in_the_status() {
    for world in [0, -5, i32::MIN] {
        let (status, _) = settled(&[0, 1], Some(world));
        assert_eq!(status["world_size"], Value::Null, "world size {world}");
        assert_eq!(status["missing_ranks"], json!([]), "world size {world}");
        assert_eq!(status["summary"], "active", "world size {world}");
    }
    let t0 = Instant::now();
    let dog = watched(t0, &[0, 1], Some(2));
    let mut before = dog.statuses(at(t0, 71), true).remove(RUN).unwrap();
    before["world_size"] = json!(-5);
    let fresh = Watchdog::new(config());
    let now = Instant::now();
    assert_eq!(fresh.restore(RUN, &before, now), Ok(true));
    let status = fresh.statuses(now, true).remove(RUN).unwrap();
    assert_eq!(status["world_size"], Value::Null, "{status}");
    assert_eq!(ranks(&status), [0, 1], "{status}");
    // One below 1 after one the watchdog uses does not replace it.
    let t0 = Instant::now();
    let dog = watched(t0, &[0], Some(2));
    dog.batch(&key(0), 1, Some(20), Some(-5), at(t0, 70));
    let status = dog.statuses(at(t0, 71), true).remove(RUN).unwrap();
    assert_eq!(status["world_size"], json!(2), "{status}");
}

/// A rank over the limit, with no world size, names no rank below it as expected: the status lists
/// it and walks nothing for it. On the base, 400,000 missing ranks.
#[test]
fn a_rank_over_the_limit_with_no_world_size_is_not_walked() {
    // `i32::MAX`: on the base `highest + 1` overflowed (a panic in a debug build).
    for rank in [400_000, i32::MAX] {
        let (status, took) = settled(&[rank], None);
        let seen = format!(
            "rank {rank}: {} bytes, missing_ranks of {} entries",
            size(&status),
            status["missing_ranks"].as_array().map_or(0, Vec::len)
        );
        assert!(size(&status) < SMALL, "{seen}");
        assert_eq!(ranks(&status), [i64::from(rank)], "{seen}");
        assert_eq!(status["missing_ranks"], json!([]), "{seen}");
        assert_eq!(status["summary"], "active", "{seen}");
        // Beside a rank below the limit, it names no gap either: rank 0 alone is expected.
        let (status, _) = settled(&[0, rank], None);
        assert_eq!(status["missing_ranks"], json!([]), "{seen}");
        assert_eq!(status["summary"], "active", "{seen}");
        assert!(took < QUICK, "{seen}: {took:?}");
    }
}

/// At the limit the world size is taken: its first 1,000 missing ranks are listed and the rest
/// counted in `missing_ranks_omitted`, the incident says the same, and every rank counts for the
/// verdict. The run state's `ranks_unknown` lists its first 1,000 ranks and counts the rest in
/// `ranks_omitted`, and its detail gives the whole count. On the base, 99,999 listed, none counted.
#[test]
fn a_world_size_at_the_limit_lists_the_first_thousand_missing_ranks_and_counts_the_rest() {
    let (status, took) = settled(&[0], Some(100_000));
    let seen = format!(
        "{} bytes, missing_ranks of {} entries",
        size(&status),
        status["missing_ranks"].as_array().map_or(0, Vec::len)
    );
    assert!(size(&status) < SMALL, "{seen}");
    assert_eq!(status["world_size"], 100_000, "{seen}");
    assert_eq!(
        status["missing_ranks"],
        json!((1..=1_000).collect::<Vec<i32>>()),
        "{seen}"
    );
    assert_eq!(status["missing_ranks_omitted"], 98_999, "{seen}");
    assert_eq!(status["summary"], "degraded", "{seen}");
    let incident = &status["incidents"][0];
    assert_eq!(incident["missing_ranks"], status["missing_ranks"], "{seen}");
    assert_eq!(incident["missing_ranks_omitted"], 98_999, "{seen}");
    let unknown = ranks_unknown(&status);
    assert_eq!(unknown["ranks"], json!((0..1_000).collect::<Vec<i32>>()), "{seen}");
    assert_eq!(unknown["ranks_omitted"], 99_000, "{seen}");
    assert!(
        unknown["detail"]
            .as_str()
            .unwrap()
            .starts_with("100000 ranks without a current report"),
        "{unknown}"
    );
    assert!(took < QUICK, "{seen}: {took:?}");
}

/// The same for a gap below the highest rank, with no world size: rank 99,999, the highest the
/// server takes, alone.
#[test]
fn a_gap_up_to_the_limit_is_listed_and_counted_the_same_way() {
    let (status, took) = settled(&[99_999], None);
    let seen = format!(
        "{} bytes, missing_ranks of {} entries",
        size(&status),
        status["missing_ranks"].as_array().map_or(0, Vec::len)
    );
    assert!(size(&status) < SMALL, "{seen}");
    assert_eq!(
        status["missing_ranks"],
        json!((0..1_000).collect::<Vec<i32>>()),
        "{seen}"
    );
    assert_eq!(status["missing_ranks_omitted"], 98_999, "{seen}");
    assert_eq!(status["summary"], "degraded", "{seen}");
    let unknown = ranks_unknown(&status);
    assert_eq!(unknown["ranks"], json!((0..1_000).collect::<Vec<i32>>()), "{seen}");
    assert_eq!(unknown["ranks_omitted"], 99_000, "{seen}");
    // A rank that connects is taken off the count, as off the list.
    let t0 = Instant::now();
    let dog = watched(t0, &[99_999, 5_000], None);
    let status = dog.statuses(at(t0, 71), true).remove(RUN).unwrap();
    assert_eq!(status["missing_ranks"], json!((0..1_000).collect::<Vec<i32>>()));
    assert_eq!(status["missing_ranks_omitted"], 98_998);
    assert!(took < QUICK, "{seen}: {took:?}");
}

/// Exactly 1,000 missing ranks, or 1,000 ranks unknown, are listed whole, with no new key: the status
/// of such a run is the same as before. One more is listed and counted.
#[test]
fn a_thousand_ranks_are_listed_whole_with_no_count() {
    // A world of 1,000 with rank 0 alone: 999 missing, and 1,000 unknown (rank 0 is not judged).
    let (status, _) = settled(&[0], Some(1_000));
    assert_eq!(status["missing_ranks"], json!((1..1_000).collect::<Vec<i32>>()));
    let unknown = ranks_unknown(&status);
    assert_eq!(unknown["ranks"], json!((0..1_000).collect::<Vec<i32>>()));
    assert!(unknown.get("ranks_omitted").is_none(), "{unknown}");
    // A world of 1,001: 1,000 missing, listed whole; 1,001 unknown, one counted.
    let (status, _) = settled(&[0], Some(1_001));
    assert_eq!(status["missing_ranks"], json!((1..=1_000).collect::<Vec<i32>>()));
    assert!(
        status.get("missing_ranks_omitted").is_none(),
        "{}",
        status["missing_ranks_omitted"]
    );
    assert!(status["incidents"][0].get("missing_ranks_omitted").is_none());
    let unknown = ranks_unknown(&status);
    assert_eq!(unknown["ranks"], json!((0..1_000).collect::<Vec<i32>>()));
    assert_eq!(unknown["ranks_omitted"], 1);
    // A world of 1,002: one missing rank counted, two unknown.
    let (status, _) = settled(&[0], Some(1_002));
    assert_eq!(status["missing_ranks"].as_array().unwrap().len(), 1_000);
    assert_eq!(status["missing_ranks_omitted"], 1);
    assert_eq!(ranks_unknown(&status)["ranks_omitted"], 2);
}

/// The status of a small run, written as before to the byte: ranks 0, 1 and 3 of a world of 6, past
/// the floor, so 2, 4 and 5 are missing and the run is degraded. Pinned on `ce9da4a`, with
/// `written_at_ms` set to 0. The `ranks_unknown` reason's detail ends with `watchdog::NO_JUDGE` since Nov 30,
/// 2026 (the server's detectors taken out); nothing else of the pin changed then.
#[test]
fn a_small_run_s_status_is_written_as_before_to_the_byte() {
    let (mut status, _) = settled(&[0, 1, 3], Some(6));
    status["written_at_ms"] = json!(0);
    let mut incident = status["incidents"][0].clone();
    incident["written_at_ms"] = json!(0);
    status["incidents"][0] = incident;
    assert_eq!(serde_json::to_string(&status).unwrap(), PINNED);
}

const PINNED: &str =
    "{\"abandoned\":false,\"critical_seconds\":180.0,\"incidents\":[{\"assessment\":\"ranks_never_connected\",\"class\":\"observation\",\"critical_seconds\":180.0,\"kind\":\"rank_silent\",\"missing_ranks\":[2,4,5],\"newest_step\":19,\"other_ranks\":[{\"attempt\":1,\"last_step\":19,\"rank\":0,\"state\":\"active\"},{\"attempt\":1,\"last_step\":19,\"rank\":1,\"state\":\"active\"},{\"attempt\":1,\"last_step\":19,\"rank\":3,\"state\":\"active\"}],\"ranks\":[],\"severity\":\"warning\",\"silent_floor_seconds\":60.0,\"step\":19,\"world_size\":6,\"written_at_ms\":0}],\"missing_ranks\":[2,4,5],\"pauses\":{},\"ranks\":[{\"attempt\":1,\"heartbeat_age_seconds\":null,\"last_step\":19,\"phase\":\"train\",\"phase_seconds\":71.0,\"rank\":0,\"seconds_since_progress\":1.0,\"severity\":null,\"state\":\"active\",\"stream\":\"open\",\"work\":null},{\"attempt\":1,\"heartbeat_age_seconds\":null,\"last_step\":19,\"phase\":\"train\",\"phase_seconds\":71.0,\"rank\":1,\"seconds_since_progress\":1.0,\"severity\":null,\"state\":\"active\",\"stream\":\"open\",\"work\":null},{\"attempt\":1,\"heartbeat_age_seconds\":null,\"last_step\":19,\"phase\":\"train\",\"phase_seconds\":71.0,\"rank\":3,\"seconds_since_progress\":1.0,\"severity\":null,\"state\":\"active\",\"stream\":\"open\",\"work\":null}],\"recommended_silent_seconds\":null,\"restart\":[{\"age_seconds\":71.0,\"attempt_without_steps\":false,\"dropped_rows\":{},\"gaps_seconds\":[1.0,69.0],\"heartbeat_interval_seconds\":0.0,\"pauses\":{},\"rank\":0,\"refused_batches\":{},\"since_change_seconds\":71.0,\"step_seconds\":[],\"stepped\":false,\"superseded_rows\":0,\"work\":null,\"work_still_seconds\":71.0},{\"age_seconds\":71.0,\"attempt_without_steps\":false,\"dropped_rows\":{},\"gaps_seconds\":[1.0,69.0],\"heartbeat_interval_seconds\":0.0,\"pauses\":{},\"rank\":1,\"refused_batches\":{},\"since_change_seconds\":71.0,\"step_seconds\":[],\"stepped\":false,\"superseded_rows\":0,\"work\":null,\"work_still_seconds\":71.0},{\"age_seconds\":71.0,\"attempt_without_steps\":false,\"dropped_rows\":{},\"gaps_seconds\":[1.0,69.0],\"heartbeat_interval_seconds\":0.0,\"pauses\":{},\"rank\":3,\"refused_batches\":{},\"since_change_seconds\":71.0,\"step_seconds\":[],\"stepped\":false,\"superseded_rows\":0,\"work\":null,\"work_still_seconds\":71.0}],\"run_id\":\"run\",\"run_state\":{\"reasons\":[{\"code\":\"no_steps\",\"detail\":\"no step has been judged yet\",\"state\":\"unknown\"},{\"code\":\"ranks_unknown\",\"detail\":\"6 ranks without a current report from this server (its reports come from the judge, and no judge has reported a current one for them: python -m tensorquill serve starts this server with its judge): nothing is said about incidents on them\",\"ranks\":[0,1,2,3,4,5],\"state\":\"unknown\"},{\"code\":\"status_summary\",\"detail\":\"the server's status says \\\"degraded\\\"\",\"state\":\"unknown\",\"summary\":\"degraded\"},{\"code\":\"observations\",\"detail\":\"1 observation listed, not counted as failures: rank_silent\",\"kinds\":[\"rank_silent\"],\"state\":\"healthy\"}],\"state\":\"unknown\"},\"schema_version\":1,\"server_running\":true,\"silent_factor\":5.0,\"silent_floor_seconds\":60.0,\"start_seconds\":600.0,\"summary\":\"degraded\",\"world_size\":6,\"written_at_ms\":0}";

/// A status a store already holds, written by a server that took a world size and a rank over the
/// limit: a restarted server takes the run up with no world size and without that rank, and writes
/// its status small. On the base both were taken up and 399,998 ranks listed missing.
#[test]
fn a_restored_status_over_the_limit_is_taken_up_without_its_world_size_or_its_rank() {
    // 2^40: a rank no `i32` holds, which the base could not read, so it took up none of the run.
    for (world, rank) in [
        (400_000, 400_000),
        (i64::from(i32::MAX), i64::from(i32::MAX)),
        (1 << 40, 1 << 40),
    ] {
        let t0 = Instant::now();
        let dog = watched(t0, &[0, 1], Some(2));
        let mut before = dog.statuses(at(t0, 71), true).remove(RUN).unwrap();
        over_the_limit(&mut before, world, rank);
        let fresh = Watchdog::new(config());
        let now = Instant::now();
        assert_eq!(fresh.restore(RUN, &before, now), Ok(true), "world {world}, rank {rank}");
        let started = Instant::now();
        let status = fresh.statuses(now, true).remove(RUN).unwrap();
        let took = started.elapsed();
        let seen = format!(
            "world {world}, rank {rank}: {} bytes, missing_ranks of {} entries",
            size(&status),
            status["missing_ranks"].as_array().map_or(0, Vec::len)
        );
        assert!(size(&status) < SMALL, "{seen}");
        assert_eq!(status["world_size"], Value::Null, "{seen}");
        assert_eq!(ranks(&status), [0], "{seen}");
        assert_eq!(status["missing_ranks"], json!([]), "{seen}");
        assert!(took < QUICK, "{seen}: {took:?}");
    }
    // A run whose every rank is over the limit has nothing to take up.
    let t0 = Instant::now();
    let dog = watched(t0, &[1], None);
    let mut before = dog.statuses(at(t0, 71), true).remove(RUN).unwrap();
    over_the_limit(&mut before, 2, i64::from(i32::MAX));
    let fresh = Watchdog::new(config());
    assert_eq!(fresh.restore(RUN, &before, Instant::now()), Ok(false));
    assert!(fresh.statuses(Instant::now(), true).is_empty());
}

/// Makes `status` name `world_size` and makes its rank 1 rank `rank`, in its entries and its carries.
fn over_the_limit(status: &mut Value, world_size: i64, rank: i64) {
    status["world_size"] = json!(world_size);
    for list in ["ranks", "restart"] {
        for entry in status[list].as_array_mut().unwrap() {
            if entry["rank"] == 1 {
                entry["rank"] = json!(rank);
            }
        }
    }
}

// --- the cases shared with the SDK (lane AS-1) -------------------------------------------------------

mod shared_cases {
    //! Lane AS-1 of wave AS: the run state's `ranks_unknown` reason held to the cases it shares with
    //! the SDK (`sdk/tests/fixtures/ranks_unknown/cases.json`, read too by
    //! `sdk/tests/test_run_state_ranks_unknown.py`). [`run_state`] lists the lowest [`LISTED_RANKS`]
    //! unknown ranks, counts the others in `ranks_omitted`, written only when some are left out, and its
    //! `detail` starts with the whole count. This is the shape lane AR-4 gave the server; the cases hold
    //! Python's `run_state` to it. Tests only: the server's behaviour is unchanged.

    use crate::watchdog::*;
    use serde_json::json;

    fn document() -> Value {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/ranks_unknown/cases.json");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        serde_json::from_str(&text).unwrap()
    }

    /// Spans `[first, last]`, both ends included, as the case file writes rank lists.
    fn expand(spans: &Value) -> Vec<i64> {
        spans
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|span| span[0].as_i64().unwrap()..=span[1].as_i64().unwrap())
            .collect()
    }

    /// The status a case gives: one active entry of attempt 1 for each connected rank.
    fn status_of(given: &Value) -> Value {
        let entries: Vec<Value> = given["connected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|rank| json!({"rank": rank, "attempt": 1, "last_step": 19, "state": "active"}))
            .collect();
        let mut status = json!({
            "summary": "degraded", "world_size": given["world_size"], "ranks": entries,
            "missing_ranks": expand(&given["missing_ranks"]),
        });
        if let Some(omitted) = given.get("missing_ranks_omitted") {
            status["missing_ranks_omitted"] = omitted.clone();
        }
        status
    }

    /// A current report of attempt 1 for each judged rank.
    fn reports_of(given: &Value) -> BTreeMap<i32, RankReport> {
        given["judged"]
            .as_array()
            .unwrap()
            .iter()
            .map(|rank| {
                let report = RankReport {
                    kinds: Vec::new(),
                    not_checked: Vec::new(),
                    attempt: 1,
                    last_step: Some(19),
                    behind: false,
                };
                (i32::try_from(rank.as_i64().unwrap()).unwrap(), report)
            })
            .collect()
    }

    #[test]
    fn the_cap_is_the_case_file_s() {
        assert_eq!(document()["cap"], json!(LISTED_RANKS));
    }

    #[test]
    fn the_shared_cases_give_the_written_ranks_unknown() {
        let document = document();
        let cases = document["cases"].as_object().unwrap();
        assert_eq!(cases.len(), 6);
        for (name, case) in cases {
            let given = &case["given"];
            let state = run_state(&status_of(given), &reports_of(given));
            let reason = state["reasons"]
                .as_array()
                .unwrap()
                .iter()
                .find(|reason| reason["code"] == "ranks_unknown")
                .unwrap_or_else(|| panic!("{name}: no ranks_unknown in {state}"));
            let expected = &case["expected"];
            assert_eq!(reason["ranks"], json!(expand(&expected["ranks"])), "{name}");
            assert_eq!(reason.get("ranks_omitted"), expected.get("ranks_omitted"), "{name}");
            let detail = reason["detail"].as_str().unwrap();
            assert!(
                detail.starts_with(expected["detail_starts"].as_str().unwrap()),
                "{name}: {detail}"
            );
        }
    }
}
