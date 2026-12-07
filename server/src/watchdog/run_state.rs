//! A run's state and the incidents its status shows, from the status and the judge's reports ([`RankReport`]): the run
//! state as `evidence.py`'s `run_state` judges it ([`run_state`], [`run_state_with_intake`]), the classes of incident
//! kinds ([`incident_class`], [`with_classes`]), whether a rank's entry is a stopped rank ([`is_stopped`]) and the
//! status's own incidents ([`incidents`]: `job_stalled`, `rank_silent`, `duplicate_batches`). Pure: it reads statuses
//! as JSON values. The table of incident classes and the words for ranks without a current report
//! (`INCIDENT_CLASSES`, `NO_JUDGE`, `JUDGE_PENDING`) stay in the parent with its other constants, where the SDK's
//! tests read them; this module may use those and the parent's limits, and nothing else of the watchdog.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};

use super::{rank_taken, world_size_used, INCIDENT_CLASSES, JUDGE_PENDING, LISTED_RANKS, NO_JUDGE};

/// What the judge last reported for one rank (`ingest/judge_intake.rs`), or a report stored before that a start
/// took up: the incident kinds in order and the checks it could not make (Flight Recorder and TrainCheck left
/// out: they are never expected here), and the attempt and last step it had read, the report's own `attempt`
/// and `last_step`. [`run_state`] lists its incidents whatever rows it read, and judges the rank by it only
/// while it is current: of the attempt the status shows for the rank, and not `behind`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RankReport {
    pub kinds: Vec<String>,
    pub not_checked: Vec<String>,
    pub attempt: i64,
    pub last_step: Option<i64>,
    /// Set by the caller: the report stops before the newest part stored for the rank, and has
    /// for longer than a moment (see `Ingest::write_statuses`).
    pub behind: bool,
}

impl RankReport {
    /// What the run state keeps of a report (`incidents.json`, the judge's or one stored before), from the names
    /// `judge::read_report` read: the incidents' kinds and the `not_checked` checks, `flight_recorder` and
    /// `traincheck` left out (sources the server never has), at `attempt` and `last_step`. Not behind; the caller
    /// says when it is. (Until Nov 30, 2026 `of_document` read them from a parsed report, for the server's own
    /// detectors' reports.)
    pub fn of_names(attempt: i64, last_step: Option<i64>, kinds: Vec<String>, checks: Vec<String>) -> Self {
        RankReport {
            attempt,
            last_step,
            behind: false,
            kinds,
            not_checked: checks
                .into_iter()
                .filter(|check| !matches!(check.as_str(), "flight_recorder" | "traincheck"))
                .collect(),
        }
    }
}

/// The class of an incident kind, or None for a kind this version does not know.
pub fn incident_class(kind: &str) -> Option<&'static str> {
    INCIDENT_CLASSES
        .iter()
        .find(|(known, _)| *known == kind)
        .map(|(_, class)| *class)
}

/// Puts `class` on each incident of a known kind.
pub fn with_classes(incidents: &mut [Value]) {
    for incident in incidents {
        if let Some(class) = incident["kind"].as_str().and_then(incident_class) {
            incident["class"] = json!(class);
        }
    }
}

const RUN_STATES: [&str; 4] = ["healthy", "degraded", "unknown", "unhealthy"];

/// The run state of `run_state` in `evidence.py` (the reference), from this server's own view:
/// the status, and the reports it holds per rank (the judge's, through the intake, or ones stored before that a
/// start took up). `{"state", "reasons"}`, where each reason has `state`, `code`, `detail` and, by code,
/// `kinds`, `ranks`, `summary` or `checks`.
/// A rank this server holds no current report for (no judge has reported for it, or the server has no judge's
/// intake) is unknown; so is a rank whose report is of another attempt than
/// the status shows for it, or that the status marks `attempt_without_steps` (the job was started
/// again and the new attempt has stored nothing), or that is `behind` the store (decided Nov 19,
/// 2026; until then any report the rank had judged it). Such a report's incidents are still
/// listed: they were found in stored rows. So is a missing rank, a stopped server and any summary
/// other than `active` or `finished` (a stall among them: the stream cannot tell a hang from a
/// pause). A reader of a `watchdog.json` that is no longer being rewritten must not trust it:
/// Python calls such a status old, and the run state unknown. Each incident's class comes from
/// its kind ([`incident_class`]): observations are listed under `observations`,
/// a reason whose state is `healthy`, and every other kind, an unknown one among them, makes the
/// run unhealthy.
///
/// The ranks without a current report are named in one reason, `ranks_unknown`, whose detail ends with
/// [`NO_JUDGE`] (this function: a server without the judge's intake) or [`JUDGE_PENDING`]
/// ([`run_state_with_intake`] with the intake on). Until Nov 30, 2026 the server ran detectors of its own, and the
/// words said whether it did, whether it ran with `--no-detect` or whether its reports came from the judge.
pub fn run_state(status: &Value, reports: &BTreeMap<i32, RankReport>) -> Value {
    run_state_with_intake(status, reports, false)
}

/// [`run_state`] for a server whose judge's intake is on (`intake`) or off: the two differ only in the words for
/// the ranks without a current report ([`JUDGE_PENDING`] or [`NO_JUDGE`]).
pub fn run_state_with_intake(status: &Value, reports: &BTreeMap<i32, RankReport>, intake: bool) -> Value {
    let mut reasons: Vec<Value> = Vec::new();
    let ranks: Vec<i32> = status["ranks"]
        .as_array()
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .filter_map(|rank| rank["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()))
        .collect();
    // The reports that judge their rank: not behind the store, of the attempt the status names for
    // the rank (a status entry without one is attempt 0, as a sender that names none), and not of a
    // rank whose new attempt has stored nothing yet.
    let entries = status["ranks"].as_array().map_or(&[][..], Vec::as_slice);
    // Each rank's first entry, found once (lane AD2: a search per rank was quadratic in the world
    // size, 77 to 143 ms at 4,096 ranks in a release build).
    let mut entry_of: HashMap<i64, &Value> = HashMap::new();
    for entry in entries {
        if let Some(rank) = entry["rank"].as_i64() {
            entry_of.entry(rank).or_insert(entry);
        }
    }
    let current = |rank: &i32| -> bool {
        let Some(report) = reports.get(rank).filter(|report| !report.behind) else {
            return false;
        };
        entry_of.get(&i64::from(*rank)).is_some_and(|entry| {
            entry["attempt"].as_i64().unwrap_or(0) == report.attempt
                && entry["attempt_without_steps"] != true
                && entry.get("capture_stopped").is_none_or(Value::is_null)
        })
    };
    let stream = status["incidents"].as_array().map_or(&[][..], Vec::as_slice);
    let mut listed: Vec<String> = Vec::new();
    for rank in &ranks {
        if let Some(report) = reports.get(rank) {
            listed.extend(report.kinds.iter().cloned());
        }
    }
    listed.extend(
        stream
            .iter()
            .map(|incident| incident["kind"].as_str().unwrap_or_default().to_string()),
    );
    // A `replica_drift` the server raised from the ranks' observations (contract 5) is a finding
    // about the run, carried in the status's `replica` object, not in any rank's report. One raised
    // from a gathered spread (`source: "replica_spread"`) is not counted here: the per-rank rule
    // raises it in that rank's report, which is counted above.
    listed.extend(
        status["replica"]["replica_drift"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter(|incident| incident["source"] == "replica")
            .map(|_| "replica_drift".to_string()),
    );
    // A `replica_activation_mismatch` the judge raised from the ranks' probe records (the cross-rank activation
    // compare, `activation_compare.py`) is a finding about the run too, carried in `replica.probe.incidents`. What the
    // compare kept as evidence only (a difference on a GPU, or with a probe batch that was not read) is in its step
    // entries, and what it withheld for a row it could not read is under `not_raised`: neither is an incident.
    listed.extend(
        status["replica"]["probe"]["incidents"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter(|incident| incident["kind"] == "replica_activation_mismatch")
            .map(|_| "replica_activation_mismatch".to_string()),
    );
    let (observed, counted): (Vec<String>, Vec<String>) = listed
        .into_iter()
        .partition(|kind| incident_class(kind) == Some("observation"));
    let distinct = |all: &[String]| {
        let mut seen = std::collections::HashSet::new();
        all.iter()
            .filter(|kind| seen.insert(kind.as_str()))
            .cloned()
            .collect::<Vec<String>>()
    };
    if !counted.is_empty() {
        let (count, kinds) = (counted.len(), distinct(&counted));
        reasons.push(json!({
            "state": "unhealthy", "code": "incidents", "kinds": kinds,
            "detail": format!("{count} incident{} listed: {}", if count == 1 { "" } else { "s" }, kinds.join(", ")),
        }));
    }
    let judged: Vec<i32> = ranks.iter().copied().filter(|rank| current(rank)).collect();
    if judged.is_empty() {
        reasons.push(json!({"state": "unknown", "code": "no_steps", "detail": "no step has been judged yet"}));
    }
    let judged_set: std::collections::HashSet<i32> = judged.iter().copied().collect();
    let mut unknown: Vec<i32> = ranks
        .iter()
        .copied()
        .filter(|rank| !judged_set.contains(rank))
        .collect();
    unknown.extend(
        status["missing_ranks"]
            .as_array()
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter_map(|rank| rank.as_i64().and_then(|rank| i32::try_from(rank).ok())),
    );
    // A rank below `world_size` that has not connected: the status calls it missing only after
    // the silence floor, and until then one connected rank of four must not read healthy. And the
    // missing ranks a status counts and does not list (`missing_ranks_omitted`): every rank not seen
    // below the larger of the world size and the highest rank plus one, as `run_status` found them.
    // Both within the limit, so this walks at most `MAX_RANKS` ranks.
    let listed: std::collections::HashSet<i32> = ranks.iter().copied().collect();
    let mut below = status["world_size"]
        .as_i64()
        .filter(|size| world_size_used(*size))
        .unwrap_or(0);
    if status.get("missing_ranks_omitted").is_some() {
        let after_highest = ranks
            .iter()
            .map(|rank| i64::from(*rank))
            .filter(|rank| rank_taken(*rank))
            .max()
            .map_or(0, |rank| rank + 1);
        below = below.max(after_highest);
    }
    unknown.extend((0..below as i32).filter(|rank| !listed.contains(rank)));
    unknown.sort_unstable();
    unknown.dedup();
    if !unknown.is_empty() {
        let why = if intake { JUDGE_PENDING } else { NO_JUDGE };
        // The lowest `LISTED_RANKS` listed, the others counted, and the detail gives them all.
        let count = unknown.len();
        unknown.truncate(LISTED_RANKS);
        let mut reason = json!({
            "state": "unknown", "code": "ranks_unknown", "ranks": unknown,
            "detail": format!("{count} rank{} without a current report from this server{why}: nothing is said about incidents on them",
                if count == 1 { "" } else { "s" }),
        });
        if count > LISTED_RANKS {
            reason["ranks_omitted"] = json!(count - LISTED_RANKS);
        }
        reasons.push(reason);
    }
    if let Some(reason) = capture_stopped_reason(entries) {
        reasons.push(reason);
    }
    let summary = status["summary"].as_str().unwrap_or_default();
    if summary == "server_stopped" {
        reasons.push(json!({"state": "unknown", "code": "server_stopped",
            "detail": "the server has stopped: no new steps are stored and nothing watches the run for stalls"}));
    } else if !matches!(summary, "active" | "finished") {
        reasons.push(
            json!({"state": "unknown", "code": "status_summary", "summary": status["summary"],
            "detail": format!("the server's status says {summary:?}")}),
        );
    }
    // Folder ranks whose liveness cannot be judged (section 5.4 of the folder route's page): the stall
    // kinds cannot be checked on them, so the run is `degraded`, and the reason says which kinds and why.
    let mut not_live: Vec<i32> = Vec::new();
    let mut why: Vec<&str> = Vec::new();
    for entry in entries.iter().filter(|entry| entry["liveness"] == "not_checked") {
        if let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) {
            not_live.push(rank);
        }
        let reason = entry["liveness_reason"].as_str().unwrap_or("unknown");
        if !why.contains(&reason) {
            why.push(reason);
        }
    }
    if !not_live.is_empty() {
        let count = not_live.len();
        not_live.truncate(LISTED_RANKS);
        let mut reason = json!({
            "state": "degraded", "code": "liveness_not_checked", "ranks": not_live,
            "kinds": ["rank_silent", "job_stalled"],
            "detail": format!("rank_silent and job_stalled not checked on {count} rank{}: {}",
                if count == 1 { "" } else { "s" }, why.join("; ")),
        });
        if count > LISTED_RANKS {
            reason["ranks_omitted"] = json!(count - LISTED_RANKS);
        }
        reasons.push(reason);
    }
    let mut checks: Vec<String> = Vec::new();
    for rank in &judged {
        for check in reports
            .get(rank)
            .map_or(&[][..], |report| report.not_checked.as_slice())
        {
            if !checks.contains(check) {
                checks.push(check.clone());
            }
        }
    }
    // The judge's activation compare, where its check could not be made (a GPU run, a probe batch that was not read,
    // ranks whose buffers differ): its `not_checked` entry under `replica.probe`, counted as a rank's is, so the
    // server's run state reads `degraded` where Python's does.
    if let Some(check) = status["replica"]["probe"]["not_checked"]["check"].as_str() {
        if !checks.iter().any(|held| held == check) {
            checks.push(check.to_string());
        }
    }
    if !checks.is_empty() {
        reasons.push(json!({"state": "degraded", "code": "not_checked", "checks": checks,
            "detail": format!("not checked: {}", checks.join(", "))}));
    }
    if !observed.is_empty() {
        let (count, kinds) = (observed.len(), distinct(&observed));
        reasons.push(json!({
            "state": "healthy", "code": "observations", "kinds": kinds,
            "detail": format!("{count} observation{} listed, not counted as failures: {}",
                if count == 1 { "" } else { "s" }, kinds.join(", ")),
        }));
    }
    let state = reasons
        .iter()
        .filter_map(|reason| RUN_STATES.iter().position(|state| reason["state"] == *state))
        .max()
        .map_or("healthy", |at| RUN_STATES[at]);
    json!({"state": state, "reasons": reasons})
}

/// The run state's `capture_stopped` reason (contract 3): the ranks whose owner attempt stopped capturing, never
/// judged whatever state they read, each with its reason and the step its capture stopped at where the status says
/// it. Placed after `ranks_unknown` and worded as Python's `run_state` places and words it (`evidence.py`), the
/// ranks in its order (by their text), from Dec 2, 2026; until then the server put it first and said only how many
/// ranks. Its keys are as before (`ranks` and `detail`): Python's `reasons` and `steps` are not added here.
fn capture_stopped_reason(entries: &[Value]) -> Option<Value> {
    let mut stopped: Vec<(i64, &Value)> = Vec::new();
    for entry in entries {
        let (Some(rank), Some(stop)) = (
            entry["rank"].as_i64(),
            entry.get("capture_stopped").filter(|stop| !stop.is_null()),
        ) else {
            continue;
        };
        if !stopped.iter().any(|(held, _)| *held == rank) {
            stopped.push((rank, stop));
        }
    }
    if stopped.is_empty() {
        return None;
    }
    stopped.sort_by_key(|(rank, _)| rank.to_string());
    let said: Vec<String> = stopped
        .iter()
        .map(|(rank, stop)| {
            let why = stop["reason"]
                .as_str()
                .filter(|reason| !reason.is_empty())
                .unwrap_or("unknown");
            // `capture_stopped_step_words`: a step the status names, or none before any step; nothing for a status
            // without the key.
            let at = match stop.get("step") {
                Some(Value::Null) => Some("before committing any step".to_string()),
                Some(step) => step.as_i64().map(|step| format!("after committing step {step}")),
                None => None,
            };
            match at {
                Some(at) => format!("rank {rank}: {why}, {at}"),
                None => format!("rank {rank}: {why}"),
            }
        })
        .collect();
    let count = stopped.len();
    Some(json!({
        "state": "unknown", "code": "capture_stopped",
        "ranks": stopped.iter().map(|(rank, _)| *rank).collect::<Vec<_>>(),
        "detail": format!("capture stopped on {count} rank{} while training went on ({}): nothing is judged there since",
            if count == 1 { "" } else { "s" }, said.join(", ")),
    }))
}

/// A status as incidents: Python's `detect_watchdog_incidents`. `job_stalled` when no rank
/// is making progress, `rank_silent` when some are silent, lost or never connected while
/// others go on. These are observations of the stream the server receives; the cause is
/// not known, and a hang is only ever suspected from the stream alone.
/// Where a stopped rank's main thread was, from the stack its process sent: `stuck_at` in
/// `sdk/src/tensorquill/evidence.py`, which is the reference.
fn stuck_at(rank: &Value) -> Option<Value> {
    let stack = rank["stack"].as_object()?;
    let main = stack
        .get("threads")?
        .as_array()?
        .iter()
        .find(|thread| thread["main"] == true)?;
    let frames: Vec<&Value> = main["frames"]
        .as_array()?
        .iter()
        .filter(|frame| frame.is_object() && frame["file"].is_string())
        .collect();
    let brief = |frame: &Value| {
        json!({
            "function": frame["function"].as_str().unwrap_or("?"),
            "file": frame["file"],
            "line": frame["line"],
        })
    };
    let own = |frame: &Value| frame["own"] == true;
    let library = |frame: &Value| {
        let file = frame["file"].as_str().unwrap_or_default();
        file.contains("site-packages")
            || file.contains("dist-packages")
            || file.contains("/lib/python")
            || file.starts_with('<')
    };
    let mut place = brief(frames.first()?);
    place["rank"] = rank["rank"].clone();
    if let Some(caller) = frames.iter().skip(1).find(|frame| !library(frame) && !own(frame)) {
        place["caller"] = brief(caller);
    }
    if let Some(frame) = frames.iter().find(|frame| own(frame)) {
        place["in_tensorquill"] = brief(frame);
    }
    for key in ["unchanged_seconds", "still_seconds"] {
        if stack.get(key).is_some_and(Value::is_number) {
            place[key] = stack[key].clone();
        }
    }
    Some(place)
}

/// The incidents a run's status shows: `job_stalled` or `rank_silent` from its summary, and
/// `duplicate_batches` when the judge's cross-rank object holds one (`ingest/judge_intake.rs`),
/// whatever the summary. The same as Python's `detect_watchdog_incidents`.
pub fn incidents(status: &Value) -> Vec<Value> {
    let mut found = progress_incidents(status);
    if let Some(duplicates) = status["duplicate_batches"].as_object() {
        let mut incident = serde_json::Map::new();
        incident.insert("kind".into(), json!("duplicate_batches"));
        incident.extend(duplicates.clone());
        found.push(Value::Object(incident));
    }
    with_classes(&mut found);
    found
}

/// Whether a rank's entry in a status is a stopped rank: the one rule of every reader here, and of
/// Python's `evidence.rank_is_stopped` (shared cases: `sdk/tests/fixtures/wave_ah/cases.json`).
///
/// `silent`, `lost` and `unresponsive` are stopped. So is a `reconnecting` rank with a severity:
/// the server gives one only to a rank that was already stopped when its stream dropped (wave AH,
/// P1-1). A reconnecting rank with none was healthy at the drop and is not stopped.
pub fn is_stopped(rank: &Value) -> bool {
    match rank["state"].as_str() {
        Some("silent" | "lost" | "unresponsive") => true,
        Some("reconnecting") => matches!(rank["severity"].as_str(), Some("warning" | "critical")),
        _ => false,
    }
}

fn progress_incidents(status: &Value) -> Vec<Value> {
    let summary = status["summary"].as_str().unwrap_or_default();
    if summary != "stalled" && summary != "degraded" {
        return Vec::new();
    }
    let full: &[Value] = status["ranks"].as_array().map_or(&[], Vec::as_slice);
    let places: Vec<Value> = full
        .iter()
        .filter(|rank| is_stopped(rank))
        .filter_map(stuck_at)
        .collect();
    // The stacks stay in the status's `ranks`; an incident carries `stuck_at` instead.
    let without: Vec<Value> = full
        .iter()
        .map(|rank| {
            let mut rank = rank.clone();
            if let Some(fields) = rank.as_object_mut() {
                fields.remove("stack");
            }
            rank
        })
        .collect();
    let ranks: &[Value] = &without;
    let state = |rank: &Value| rank["state"].as_str().unwrap_or_default().to_owned();
    let stopped: Vec<&Value> = ranks.iter().filter(|rank| is_stopped(rank)).collect();
    // A lost rank (its stream dropped and did not come back: a killed or crashed process, or the
    // network) labels the stall when it explains it: every stopped rank is lost, or the whole job
    // stopped, whose connected ranks then wait for the one that is gone. As Python's `_progress_incidents`.
    let lost: Vec<Value> = stopped
        .iter()
        .filter(|rank| state(rank) == "lost")
        .map(|rank| rank["rank"].clone())
        .collect();
    let missing = status["missing_ranks"]
        .as_array()
        .is_some_and(|missing| !missing.is_empty());
    if stopped.is_empty() && !missing {
        // Degraded by a rank whose capture stopped (contract 3): not a progress incident.
        return Vec::new();
    }
    let assessment =
        if !stopped.is_empty() && (lost.len() == stopped.len() || (!lost.is_empty() && summary == "stalled")) {
            "lost_connection"
        } else if !stopped.is_empty() {
            "suspected_hang"
        } else {
            "ranks_never_connected"
        };
    let severity = if stopped.iter().any(|rank| rank["severity"] == "critical") {
        "critical"
    } else {
        "warning"
    };
    let last_steps = |ranks: &mut dyn Iterator<Item = &Value>| -> Vec<i64> {
        ranks.filter_map(|rank| rank["last_step"].as_i64()).collect()
    };
    let newest = last_steps(&mut ranks.iter()).into_iter().max().unwrap_or(0);
    let mut incident = json!({
        "severity": severity,
        "assessment": assessment,
        "written_at_ms": status["written_at_ms"],
        "silent_floor_seconds": status["silent_floor_seconds"],
        "critical_seconds": status["critical_seconds"],
        "world_size": status["world_size"],
        "missing_ranks": status["missing_ranks"],
    });
    if let Some(omitted) = status.get("missing_ranks_omitted") {
        incident["missing_ranks_omitted"] = omitted.clone();
    }
    if !lost.is_empty() {
        incident["lost_ranks"] = json!(lost);
    }
    if !places.is_empty() {
        incident["stuck_at"] = json!(places);
    }
    // A stopped rank whose capture had stopped before it went silent (`STEP_AND_EVIDENCE_CONTRACT.md`,
    // section 3): its entry gains `capture_last_step`, the last step the rank's current attempt
    // stored, or null when it stored none (the entry's `last_step`, which a new attempt clears: a
    // step an earlier attempt stored is not this one's), and the incident keeps its kind and
    // carries the first such rank's (by rank) `capture_stopped`, the status entry's value
    // unchanged, and `capture_last_step`. Python's `_capture_stopped_keys`.
    let capture_last_step = |rank: &Value| {
        if rank["attempt_without_steps"] == true {
            Value::Null
        } else {
            rank["last_step"].clone()
        }
    };
    let capture_stopped = |rank: &Value| is_stopped(rank) && rank.get("capture_stopped").is_some_and(Value::is_object);
    if let Some(rank) = stopped.iter().find(|rank| capture_stopped(rank)) {
        incident["capture_stopped"] = rank["capture_stopped"].clone();
        incident["capture_last_step"] = capture_last_step(rank);
    }
    let with_last_step = |rank: &Value| {
        let mut rank = rank.clone();
        if capture_stopped(&rank) {
            rank["capture_last_step"] = capture_last_step(&rank);
        }
        rank
    };
    if summary == "stalled" {
        incident["kind"] = json!("job_stalled");
        incident["step"] = json!(newest);
        incident["ranks"] = ranks
            .iter()
            .filter(|rank| state(rank) != "finished")
            .map(with_last_step)
            .collect();
    } else {
        incident["kind"] = json!("rank_silent");
        incident["step"] = json!(last_steps(&mut stopped.iter().copied())
            .into_iter()
            .min()
            .unwrap_or(newest));
        incident["ranks"] = stopped.iter().copied().map(with_last_step).collect();
        // The ranks that are not stopped, briefly, as Python's `_progress_incidents` lists them.
        incident["other_ranks"] = ranks
            .iter()
            .filter(|rank| !is_stopped(rank))
            .map(|rank| {
                json!({"rank": rank["rank"], "state": rank["state"], "last_step": rank["last_step"], "attempt": rank["attempt"]})
            })
            .collect::<Vec<_>>()
            .into();
        incident["newest_step"] = json!(newest);
    }
    vec![incident]
}
