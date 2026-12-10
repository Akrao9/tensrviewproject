//! The status document of one run ([`run_status`]), built from the progress of its ranks at one instant, and what of a
//! status a pass compares with what it wrote last ([`status_key`]). Pure: it takes the ranks and the clock it is given,
//! so tests can give it any clock. It may use the parent's limits and configuration, the words and helpers of
//! [`progress`](super::progress) and the status's incidents ([`run_state`](super::run_state)); the table of ranks ([`Watchdog`](super::Watchdog)) calls it and nothing here calls back.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::{
    incidents, pauses_of, rank_taken, world_size_used, Pauses, Progress, RankState, Stream, WatchdogConfig,
    LISTED_RANKS,
};

/// What of a run's status the watchdog makes that a status pass compares with what it wrote last (the clock
/// fields, which change at every pass, are not in it): the summary, the missing ranks, the pauses, whether it
/// was abandoned, and each rank's state, stream, last step, phase, severity, stack, attempt, counts, end,
/// liveness and lines. Part of `Ingest`'s signature of a written status; a run is let go of only when its
/// status has the key of the one last written ([`Watchdog::evict_many`]).
pub fn status_key(status: &Value) -> String {
    json!({
        "summary": status["summary"],
        "running": status["server_running"],
        "missing": status["missing_ranks"],
        "missing_omitted": status["missing_ranks_omitted"],
        "pauses": status["pauses"],
        "abandoned": status["abandoned"],
        "ranks": status["ranks"].as_array().map(|ranks| {
            ranks.iter().map(|r| (r["rank"].clone(), r["state"].clone(), r["stream"].clone(), r["last_step"].clone(), r["phase"].clone(), r["severity"].clone(), r["stack"].is_object(), (r["attempt"].clone(), r["attempt_without_steps"].clone(), r["superseded_rows"].clone(), r["capture_stopped"]["reason"].clone()), r["dropped_row_keys"].clone(), (r["refused_batch_keys"].clone(), r["rows_not_newer"].clone(), r["late_steps_confirmed"].clone(), r["scalars_not_newer"].clone()), (r["ended"].clone(), r["liveness"].clone(), r["lines_skipped"].clone(), r["lines_left_out"].clone()))).collect::<Vec<_>>()
        }),
    })
    .to_string()
}

/// The status document of one run. Pure, so tests can give it any clock.
pub fn run_status(
    run_id: &str,
    members: &[(i32, &Progress)],
    now: Instant,
    written_at_ms: i64,
    config: &WatchdogConfig,
    running: bool,
) -> Value {
    let world_size = members
        .iter()
        .filter_map(|(_, p)| p.world_size)
        .filter(|size| world_size_used(i64::from(*size)))
        .max();
    let highest = members
        .iter()
        .map(|(rank, _)| *rank)
        .filter(|rank| rank_taken(i64::from(*rank)))
        .max()
        .unwrap_or(-1);
    let expected = world_size.map_or(highest + 1, |size| size.max(highest + 1));
    let seen: std::collections::HashSet<i32> = members.iter().map(|(rank, _)| *rank).collect();
    let first_seen = members.iter().map(|(_, p)| p.created).min();
    let settled = first_seen.is_some_and(|first| now.saturating_duration_since(first) > config.silent_floor);
    let unseen_count = usize::try_from(expected.max(0)).unwrap_or(0)
        - seen.iter().filter(|rank| (0..expected).contains(*rank)).count();
    let missing: Vec<i32> = if settled {
        (0..expected)
            .filter(|rank| !seen.contains(rank))
            .take(LISTED_RANKS)
            .collect()
    } else {
        Vec::new()
    };
    let missing_count = if settled { unseen_count } else { 0 };
    let states: Vec<RankState> = members.iter().map(|(_, p)| p.state(now, config)).collect();
    let count = |wanted: &[RankState]| states.iter().filter(|state| wanted.contains(state)).count();
    let held = members
        .iter()
        .zip(&states)
        .filter(|((_, p), state)| **state == RankState::Reconnecting && p.held_as(**state).is_some())
        .count();
    let active = count(&[
        RankState::Active,
        RankState::Reconnecting,
        RankState::Paused,
        RankState::Starting,
    ]) - held;
    let stopped = count(&[RankState::Silent, RankState::Lost, RankState::Unresponsive]) + held;
    let all_finished = !members.is_empty() && count(&[RankState::Finished]) == members.len();
    let capture_stopped = count(&[RankState::CaptureStopped]);
    let summary = if !running {
        "server_stopped"
    } else if all_finished && unseen_count == 0 {
        "finished"
    } else if all_finished && missing_count > 0 {
        "degraded"
    } else if all_finished {
        "active"
    } else if active == 0 && stopped > 0 {
        "stalled"
    } else if stopped > 0 || missing_count > 0 || (capture_stopped > 0 && active > 0) {
        "degraded"
    } else if active == 0 && capture_stopped > 0 {
        "capture_stopped"
    } else {
        "active"
    };
    let ranks: Vec<Value> = members
        .iter()
        .zip(&states)
        .map(|((rank, p), state)| {
            let held = p.held_as(*state);
            let quiet = p.quiet_seconds(*state, now);
            let critical = p.critical_after(held.unwrap_or(*state), config);
            let severity = match state {
                RankState::Silent | RankState::Lost | RankState::Unresponsive => {
                    Some(if quiet > critical { "critical" } else { "warning" })
                }
                RankState::Reconnecting if held.is_some() => Some(if quiet > critical { "critical" } else { "warning" }),
                _ => None,
            };
            let mut entry = json!({
                "rank": rank,
                "phase": p.phase,
                "phase_seconds": (now.saturating_duration_since(p.phase_since).as_secs_f64() * 10.0).round() / 10.0,
                "heartbeat_age_seconds": p.heartbeat_age(now).map(|age| (age * 10.0).round() / 10.0),
                "severity": severity,
                "attempt": p.attempt,
                "last_step": p.last_step,
                "work": p.work,
                "seconds_since_progress": (now.saturating_duration_since(p.last_progress).as_secs_f64() * 10.0).round() / 10.0,
                "stream": match p.stream {
                    Stream::Open => "open",
                    Stream::Finished => "finished",
                    Stream::Dropped => "dropped",
                },
                "state": state.as_str(),
            });
            if let Some(was) = held {
                entry["stopped_as"] = json!(was.as_str());
            }
            if p.attempt_since.is_some() {
                entry["attempt_without_steps"] = json!(true);
            }
            if p.superseded_rows > 0 {
                entry["superseded_rows"] = json!(p.superseded_rows);
            }
            if !p.dropped_rows.is_empty() {
                entry["dropped_rows"] = json!(p.dropped_rows.values().fold(0u64, |sum, rows| sum.saturating_add(*rows)));
                entry["dropped_row_keys"] = json!(p.dropped_rows);
            }
            if !p.refused_batches.is_empty() {
                entry["refused_batches"] =
                    json!(p.refused_batches.values().fold(0u64, |sum, batches| sum.saturating_add(*batches)));
                entry["refused_batch_keys"] = json!(p.refused_batches);
            }
            if p.rows_not_newer > 0 {
                entry["rows_not_newer"] = json!(p.rows_not_newer);
            }
            if p.late_steps_confirmed > 0 {
                entry["late_steps_confirmed"] = json!(p.late_steps_confirmed);
            }
            if p.scalars_not_newer > 0 {
                entry["scalars_not_newer"] = json!(p.scalars_not_newer);
            }
            if let Some((reason, since, step)) = &p.capture_stopped {
                entry["capture_stopped"] = json!({
                    "reason": reason,
                    "seconds": (now.saturating_duration_since(*since).as_secs_f64() * 10.0).round() / 10.0,
                });
                if let Some(step) = step {
                    entry["capture_stopped"]["step"] = json!(step);
                }
            }
            if let Some(stack) = &p.stack {
                entry["stack"] = stack.clone();
            }
            if let Some(end) = &p.ended {
                entry["ended"] = end.to_json();
            }
            if let (Some(why), None) = (&p.liveness_not_checked, &p.ended) {
                entry["liveness"] = json!("not_checked");
                entry["liveness_reason"] = json!(why);
            }
            if p.lines_skipped > 0 {
                entry["lines_skipped"] = json!(p.lines_skipped);
            }
            if p.lines_left_out > 0 {
                entry["lines_left_out"] = json!(p.lines_left_out);
            }
            entry
        })
        .collect();
    let mut pauses: BTreeMap<String, Pauses> = BTreeMap::new();
    for (_, p) in members {
        for (phase, stats) in &p.pauses {
            pauses_of(&mut pauses, phase).add(stats);
        }
    }
    let longest = pauses.values().map(|stats| stats.max).fold(0.0_f64, f64::max);
    let recommended = (longest > 0.0).then(|| (longest * 2.0).ceil().max(config.silent_floor.as_secs_f64()));
    let mut status = json!({
        "schema_version": 1,
        "run_id": run_id,
        "written_at_ms": written_at_ms,
        "server_running": running,
        "silent_floor_seconds": config.silent_floor.as_secs_f64(),
        "silent_factor": config.silent_factor,
        "critical_seconds": config.critical.as_secs_f64(),
        "start_seconds": config.start_limit.as_secs_f64(),
        "pauses": pauses.iter().map(|(phase, stats)| (phase.to_string(), json!({
            "count": stats.count,
            "total_seconds": (stats.total * 10.0).round() / 10.0,
            "max_seconds": (stats.max * 10.0).round() / 10.0,
            "last_seconds": (stats.last * 10.0).round() / 10.0,
        }))).collect::<serde_json::Map<String, Value>>(),
        "recommended_silent_seconds": recommended,
        "world_size": world_size,
        "missing_ranks": missing,
        "summary": summary,
        "ranks": ranks,
    });
    if missing_count > missing.len() {
        status["missing_ranks_omitted"] = json!(missing_count - missing.len());
    }
    status["incidents"] = json!(incidents(&status));
    status["abandoned"] = json!(
        !config.abandon.is_zero()
            && !members.is_empty()
            && members.iter().all(|(_, p)| p
                .disconnected_seconds(now)
                .is_some_and(|idle| idle >= config.abandon.as_secs_f64()))
    );
    status["restart"] = json!(members.iter().map(|(rank, p)| p.carry(*rank, now)).collect::<Vec<_>>());
    status
}
