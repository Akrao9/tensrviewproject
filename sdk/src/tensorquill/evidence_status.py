"""The server's own files and what they make of a run: its progress status (`watchdog.json`,
`read_watchdog`, read by a single look with its clock in `read_status_once`), a rank's report
(`incidents.json`, `read_server_report`, `_report_evidence`), the run state (`run_state`, `RUN_STATES`), a
capture that stopped (`capture_stopped_in`, `capture_stopped_words`), freshness (`freshness_block`,
`_StatusAgeTracker`), and rows the server dropped or that were not newer, in words.

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_records`, `evidence_trends`, `evidence_liveness`, `evidence_thresholds`,
`evidence_checks`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import contextvars
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import manifest as _manifest
from .jsontext import loads as _json_loads
from .identity import MAX_EXPECTED_RANKS
# runs.py imports the evidence modules only inside its functions, so this import makes no cycle.
from .runs import rows_not_newer_note
from .evidence_common import SPIKE_SUSTAIN, _rank_ranges
from .evidence_kinds import INCIDENT_CLASSES, KIND_CHECK_VALUES, KIND_INPUTS, SERVER_KINDS, incident_class, with_classes
from .evidence_records import (
    _attempt_place, _newest_part, _newest_stamp, _own_rank, _read_part, _whole_attempt, rank_number,
    stored_attempt_order,
)
from .evidence_trends import MEASUREMENT_BLOCKS
from .evidence_liveness import (
    _check_other_sources, _missing_counted, _missing_listed, capture_stopped_step_words, detect_watchdog_incidents,
)
from .evidence_thresholds import _count, _given_thresholds, _read_thresholds, _same_threshold, check_thresholds
from .evidence_checks import (
    LIVENESS_KINDS, _NO_STATUS, _liveness_not_checked, checked_where_reported, other_kind_checks,
)


def _watchdog_beside(source: Any) -> Path | None:
    if not isinstance(source, (str, Path)) or not Path(source).is_dir():
        return None
    directory = Path(source).resolve()
    status = directory / "watchdog.json"
    if rank_number(directory.name) is not None and not status.is_file():
        return directory.parent / status.name
    return status


def read_watchdog(source: str | Path | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The server's progress status (`watchdog.json`), or None when there is none to read.

    A missing, half-written or unrecognised file is None, never an error: the status is
    rewritten every few seconds, and a reader may meet it mid-replace.
    """
    if source is None:
        return None
    if isinstance(source, _LookedStatus):
        document: Any = source  # read by a single look, with what was found of its time (`read_status_once`)
    elif isinstance(source, Mapping):
        document = dict(source)
    else:
        try:
            document = _json_loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    if (not isinstance(document, dict) or document.get("schema_version") != 1
            or not isinstance(document.get("ranks"), (list, tuple))):
        return None  # `ranks` absent, or not a list: not a status this version reads
    return document


# How long a watcher waits for the server's report to cover the newest stored part before
# it calls the report stale and works the incidents out itself. Measured with 64 ranks on an
# 8-core laptop: the report followed a part by 0.1 ms at the median and 77 ms at worst, and
# by 6 to 7 s while all 64 ranks were rebuilt from 10,000 stored steps after a restart or a
# new attempt. That rebuild grows with the run, so raise this for runs of 50,000 steps or more.
REPORT_GRACE_SECONDS = 30.0
# While a run is unfinished the server rewrites `watchdog.json` at least every
# `refresh_seconds`, which the status carries (three looks: 30 s by default), whether or not
# anything changed. Older than this many times that while it claims a running server, and
# nothing is watching the run for stalls.
STATUS_STALE_FACTOR = 2.0


# What a rank's `missing` report reads, by what the run's status says of the ranks with no current report. A server
# with the judge's intake on (under `python -m tensorquill serve`) says the judge "has not yet reported" on them
# (`JUDGE_PENDING` in server/src/watchdog.rs). A status is what the server last wrote, and a server does not write
# it again for a finished run, nor at its stop when that run finished (the status then says its server runs
# however long ago it stopped), nor if it is killed. So the reader says only what the status said and when, in the
# past tense: never that a judge or a server is running now, and never to start one (it cannot know that none
# runs). Every other server (one started on its own, or an older one with `--no-detect`) gets the sentence that
# names the command.
MISSING_NO_JUDGE = ("the server holds no incidents.json for this rank: no judge has reported on it (python -m"
                    " tensorquill serve runs the judge beside the server)")
MISSING_JUDGE_PENDING = ("the server holds no incidents.json for this rank yet; when its status was written{written}"
                         " a judge was attached and had not reported on it")
MISSING_SERVER_STOPPED = ("the server holds no incidents.json for this rank; when its status was written{written} the"
                          " server had stopped")
_JUDGE_PENDING_WORDS = "which has not yet reported"
_STATUS_UNREAD = object()


# The times a status or report gives in milliseconds since the epoch (`written_at_ms`) that a reader turns into an
# age: from Jan 1, 2000 to a day after this reader's clock. Any other value (not a number, a bool, NaN, an integer
# too large for a float, 0, a negative number, a time far ahead) is no time: no age is said and nothing raises.
_EARLIEST_MS = 946_684_800_000.0
_AHEAD_MS = 86_400_000.0


def status_time_ms(value: Any) -> float | None:
    """`value` as milliseconds since the epoch when it is a time a status could have been written at, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        stamp = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(stamp) or stamp < _EARLIEST_MS or stamp > time.time() * 1000.0 + _AHEAD_MS:
        return None
    return stamp


def status_age_seconds(value: Any) -> float | None:
    """Seconds since `value` (`status_time_ms`), never below 0, or None when it is no time."""
    stamp = status_time_ms(value)
    return None if stamp is None else max(0.0, time.time() - stamp / 1000.0)


def _written(status: Mapping[str, Any]) -> str:
    """When a status was written, by its own clock (`written_at_ms`), as the sentences put it: " (N s ago)", or
    nothing when it gives no time (`status_time_ms`)."""
    clock = _status_clock(status)
    ahead = clock.get("reader_ahead_seconds") if clock is not None else None
    if clock is not None and clock.get("found") == "rewritten" and clock.get("how", "offset") != "offset":
        return " (written again while this reader watched it)"
    if clock is not None and clock.get("found") == "rewritten" and isinstance(ahead, (int, float)):
        return (f" (written again while this reader watched it; this reader's clock is about {abs(ahead):.0f} s"
                f" {'ahead of' if ahead >= 0 else 'behind'} the server's)")
    if isinstance(ahead, (int, float)) and ahead < 0:
        return f" ({-ahead:.0f} s ahead of this reader's clock)"
    age = status_age_seconds(status.get("written_at_ms"))
    return "" if age is None else f" ({age:.0f} s ago)"


def _missing_reason(folder: Path, status: Any = _STATUS_UNREAD) -> str:
    """The reason of a `missing` report of the rank folder `folder`, from the run's status (`status`, or the
    `watchdog.json` beside the folder, read only here when it is not given and a rank has parts and no report):
    `MISSING_SERVER_STOPPED` for a status that says its server had stopped, `MISSING_JUDGE_PENDING` for one whose
    judge had not reported on the rank, each with how long ago the status was written, and `MISSING_NO_JUDGE` for
    any other (no status, a server on its own, an older one with `--no-detect`). The limit: a status cannot say
    whether its server or its judge still runs, so neither sentence does."""
    if status is _STATUS_UNREAD:
        status = read_watchdog(folder.parent / "watchdog.json")
    if not isinstance(status, Mapping):
        return MISSING_NO_JUDGE
    if status.get("summary") == "server_stopped" or status.get("server_running") is False:
        return MISSING_SERVER_STOPPED.format(written=_written(status))
    state = status.get("run_state")
    reasons = state.get("reasons") if isinstance(state, Mapping) else None
    number = rank_number(folder.name)
    for reason in reasons if isinstance(reasons, list) else ():
        if not isinstance(reason, Mapping) or reason.get("code") != "ranks_unknown":
            continue
        ranks = reason.get("ranks")
        named = not isinstance(ranks, list) or number in ranks or len(ranks) >= LISTED_RANKS
        if named and _JUDGE_PENDING_WORDS in str(reason.get("detail") or ""):
            return MISSING_JUDGE_PENDING.format(written=_written(status))
    return MISSING_NO_JUDGE


def read_server_report(
    folder: str | Path,
    *,
    overload_threshold: float | None = None,
    drift_tolerance: float | None = None,
    starve_window: int | None = None,
    starve_ratio: float | None = None,
    update_window: int | None = None,
    below_precision: str | None = None,
    status: Any = _STATUS_UNREAD,
) -> dict[str, Any]:
    """Read a rank's `incidents.json` from a server's store and say whether it can be used.

    The thresholds are the server's (`tensorquill-server --thresholds`), and the report lists
    the ones it applied (`applied_thresholds`). A reader takes those: a threshold left at None
    here is not compared. Only one given here that differs from what the server applied makes
    the report `other_thresholds`.

    `folder` is `runs/<run_id>/rank=<rank>`. The report has no clock in it; what makes it
    current is that it covers exactly what is stored: its `attempt` and `last_step` are
    those of the newest stored part, which are in the part's path, so no part is opened.
    An empty `incidents` list means "no incidents" only in a report that is current.

    Returns `{"state", "reason", "stored", "report"}`: `stored` is `(attempt, last step)`
    of the newest part or None, `report` the parsed file or None, and `state` one of

    - `current`: the report covers every stored step, and no threshold given here differs
      from the one the server applied.
    - `nothing_stored`: no parts and no report yet.
    - `missing`: parts, but no report (no judge runs beside the server, `python -m tensorquill
      serve`, or the moment between the first part and its report). Its reason is read from the run's status:
      `status`, the one a caller looking at many ranks read once, or else the `watchdog.json` beside the folder,
      read only then (`_missing_reason`).
    - `behind`: the report stops before the newest stored part. Normal for a moment after
      each part; lasting, it means no judge runs or its judging failed, or the judge stopped
      between a part and its report.
    - `unreadable`: the file could not be read or parsed this time.
    - `unusable`: not a report for this rank, from a server with fewer kinds, ahead of the
      store, or beside parts whose names say nothing about their steps.
    - `other_thresholds`: a threshold given here differs from the one the server applied.

    A threshold the detectors refuse (`check_thresholds`: a negative or non-finite number, a
    window below 1 or not whole, a bool) raises `ValueError` before anything is read,
    as `build_evidence` does (L15, Nov 20, 2026: it read as `other_thresholds`, or as `current`
    for a bool equal to the server's value).
    """
    check_thresholds(overload_threshold=overload_threshold, drift_tolerance=drift_tolerance,
                     starve_window=starve_window, starve_ratio=starve_ratio,
                     update_window=update_window, below_precision=below_precision)
    folder = Path(folder)
    stored, _, unknown = _newest_part(folder)
    order, attempt_order = stored_attempt_order(folder)

    def result(state: str, reason: str, report: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"state": state, "reason": reason, "stored": stored, "report": report, "attempt_order": attempt_order}

    try:
        text = (folder / "incidents.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        if stored is None and not unknown:
            return result("nothing_stored", "nothing is stored for this rank yet")
        return result("missing", _missing_reason(folder, status))
    except OSError as error:
        return result("unreadable", f"incidents.json cannot be read ({error})")
    except UnicodeDecodeError:
        # Not UTF-8 (a file cut or overwritten by something else): unreadable this time, as a cut file is,
        # where it raised out of every reader until Nov 30, 2026.
        return result("unreadable", "incidents.json is not UTF-8 text")
    try:
        report = _json_loads(text)
    except ValueError:
        return result("unreadable", "incidents.json is not complete JSON")
    if (
        not isinstance(report, dict) or report.get("schema_version") != 1 or report.get("source") != "tensorquill-server"
        or not isinstance(report.get("incidents"), list) or _whole_attempt(report.get("attempt")) is None
        or not isinstance(report.get("checked") or [], list) or not isinstance(report.get("thresholds") or {}, dict)
    ):
        return result("unusable", "incidents.json is not a report this version can read")
    # An incident's `sentence` (a judge's report gives each one, `judge.report_from_evidence`) is the line a summary
    # prints for it (`incident_line`), for readers of the server: left out here, so every reader of the report has
    # the incident as `build_evidence` gives it and makes its words from it. A report without the key reads the same.
    # So is its `proven` (how the kind's rule has been proven, `kind_support`), which a reader takes from the kind.
    report["incidents"] = [{k: v for k, v in i.items() if k not in ("sentence", "proven")} if isinstance(i, dict) else i
                           for i in report["incidents"]]
    if f"rank={report.get('rank')}" != folder.resolve().name or str(report.get("run_id")) != folder.resolve().parent.name:
        return result("unusable", f"incidents.json is for run {report.get('run_id')!r} rank {report.get('rank')!r}, not this folder")
    absent = [kind for kind in SERVER_KINDS if kind not in (report.get("checked") or ())]
    if absent:
        return result("unusable", f"the server's report does not cover {', '.join(absent)} (an older server wrote it)", report)
    if unknown or stored is None:
        return result("unusable", "the stored parts are not named by attempt and step, so the report cannot be dated", report)
    applied = report.get("thresholds") or {}
    if applied.get("spike_sustain") != SPIKE_SUSTAIN:
        # A server from before Nov 16, 2026 judged gradients by their total alone and named
        # stalled weights at the first onset only: its report is not what this version gives.
        return result("unusable", "the server's report was made without the per-parameter gradient and stalled-weight"
                      " rules (an older server wrote it)", report)
    asked = _given_thresholds({
        "overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
        "starve_window": starve_window, "starve_ratio": starve_ratio,
        "update_window": update_window, "below_precision": below_precision,
    })
    # Only what the reader gave is compared: the rest is taken as the server applied it.
    # `below_precision` is compared as `_read_thresholds` reads it: a report that does not list it was made with
    # "incident" (`BELOW_PRECISION_UNLISTED`).
    applied = {**applied, "below_precision": _read_thresholds(report)[0]["below_precision"]}
    differing = [name for name, value in asked.items() if not _same_threshold(value, applied.get(name))]
    if differing:
        what = ", ".join(f"{name} {applied.get(name)!r} where {asked[name]!r} was asked for" for name in differing)
        return result("other_thresholds", f"the server applied {what}", report)
    last_step = _whole_attempt(report.get("last_step"))  # a whole number, never true or false
    reported = (report["attempt"], last_step if last_step is not None else -(2**63))
    where = f"step {last_step} of attempt {report['attempt']}"
    if reported == stored:
        return result("current", f"the server's report is current through {where}", report)
    # Attempts compared by their place in the rank's stored order (contract 1), not by number.
    if (_attempt_place(order, reported[0]), reported[1]) < (_attempt_place(order, stored[0]), stored[1]):
        return result("behind", f"the server's report stops at {where} and the store holds step {stored[1]} of"
                      f" attempt {stored[0]}", report)
    return result("unusable", f"the server's report reaches {where}, past the stored step {stored[1]} of"
                  f" attempt {stored[0]}", report)


def _detection(look: Mapping[str, Any], source: str, rank: int | None) -> dict[str, Any]:
    """Where an evidence file's incidents came from, for its `detection` key."""
    report, stored = look.get("report") or {}, look.get("stored")
    return {
        "source": source,
        "state": look["state"],
        "reason": look["reason"],
        "rank": report.get("rank", rank),
        **({"stored_attempt": stored[0], "stored_last_step": stored[1]} if stored else {}),
        **({f"report_{key}": report[key] for key in ("attempt", "last_step", "steps", "rebuilds") if key in report}),
        # How the store's attempts were ordered (contract 1): `first_seen`, `numeric_then_first_seen`
        # or `numeric` for a store written before the order was kept.
        **({"attempt_order": look["attempt_order"]} if look.get("attempt_order") else {}),
    }


def _report_evidence(
    folder: Path,
    look: Mapping[str, Any],
    status: Mapping[str, Any] | None,
    *,
    traincheck: str | Path | None = None,
    flight_recorder: str | Path | None = None,
    flight_recorder_prefix: str | None = None,
) -> dict[str, Any]:
    """Evidence built from a current server report and the server's status, with no part read
    (one is, the newest, when a stuck collective has to be dated against the last step).

    The incidents are in the order `build_evidence` gives them. It has no `samples`,
    `weight_trends` or router sizes: those are per-step data, which stays in the parts. The
    probe's `head_trends` are the report's, which a server made them for from every stored
    probe (L15, Nov 20, 2026); a report from an older server has none, and neither does this.
    """
    report = look["report"]
    record_incidents = [dict(incident) for incident in report["incidents"] if isinstance(incident, Mapping)]
    incidents = [i for i in record_incidents if i.get("kind") != "replica_drift"]
    if status is not None and isinstance(status.get("incidents"), list):
        stream_incidents = [dict(incident) for incident in status["incidents"]]
    else:  # a status from a server that did not write the list yet
        stream_incidents = detect_watchdog_incidents(status)
    incidents.extend(stream_incidents)
    # The server lists these two as not checked in every report, since it never has their
    # files. Here they are checked when asked for, as in `build_evidence`.
    not_checked = [
        dict(item) for item in report.get("not_checked") or ()
        if isinstance(item, dict) and item.get("check") not in ("flight_recorder", "traincheck")
    ]

    def newest_ts() -> float | None:
        _, part, _ = _newest_part(folder)
        return _newest_stamp(_read_part(part) if part else ())

    last_step = _whole_attempt(report.get("last_step")) or 0
    traincheck_summary, recorder_summary = _check_other_sources(
        incidents, stream_incidents, not_checked, last_step=last_step, newest_ts=newest_ts,
        traincheck=traincheck, flight_recorder=flight_recorder, flight_recorder_prefix=flight_recorder_prefix,
    )
    incidents.extend(i for i in record_incidents if i.get("kind") == "replica_drift")
    with_classes(incidents)
    # The same values at the top as in `detection.thresholds` (lane AD1: the top took the report's
    # values as they were, and `detection` only those it can read, so one that is not a threshold
    # the detectors take was on top and the default below).
    applied, assumed = _read_thresholds(report)
    own_rank = report.get("rank") if _whole_attempt(report.get("rank")) is not None else _own_rank(folder)
    evidence = {
        "schema_version": 1,
        "run_id": report.get("run_id"),
        "rank": own_rank,
        "run": _manifest.run_block(report.get("run_id"), _manifest.find_manifest(folder, report.get("run_id"))),
        "overload_threshold": applied["overload_threshold"],
        "starve_window": applied["starve_window"],
        "starve_ratio": applied["starve_ratio"],
        "incidents": incidents,
        "samples": [],
        # `thresholds`: the six the server judged by, which a reader takes unless it gave its own;
        # `thresholds_assumed`: those of them the report does not list, given as the defaults.
        "detection": {**_detection(look, "server", None), "moe_flagged": report.get("moe_flagged"),
                      "thresholds": applied, **({"thresholds_assumed": assumed} if assumed else {})},
        **({"not_checked": not_checked} if not_checked else {}),
        # The server's count of skipped updates by who reported them, passed on unchanged.
        **({"skipped_updates": dict(found)} if isinstance(found := report.get("skipped_updates"), Mapping) else {}),
        # The server's `checkpoint_tensors` block (CHECKPOINT_TENSOR_CONTRACT.md, section 4), unchanged.
        **({"checkpoint_tensors": dict(served)} if isinstance(served := report.get("checkpoint_tensors"), Mapping) else {}),
        **({"head_trends": dict(heads)} if isinstance(heads := report.get("head_trends"), Mapping) and heads else {}),
        # `moe_source` as the server carried it from the records (rules contract, part 7; wave AD's seam):
        # without it a reader of a server's report could not say whose assignments the counts are.
        **({"moe_source": dict(source)} if isinstance(source := report.get("moe_source"), Mapping) and source else {}),
        # The four measurements (rules contract, part 6) where the server's report has them, unchanged.
        **{name: dict(block) for name in MEASUREMENT_BLOCKS if isinstance(block := report.get(name), Mapping) and block},
        **({"flight_recorder": recorder_summary} if recorder_summary else {}),
        **({"traincheck": traincheck_summary} if traincheck_summary else {}),
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **_rank_dropped_rows_said(status, own_rank), **_clock_said(status)}} if status else {}),
    }
    # What was checked: the server's own values for the kinds it judges, and this reader's for
    # the rest. A store is expected to hold the server's status. A report from a server older
    # than the key has none, and then this evidence does not say what was checked.
    rank_checks = report.get("kind_checks")
    if isinstance(rank_checks, Mapping) and all(
        isinstance(rank_checks.get(kind), Mapping) and rank_checks[kind].get("value") in KIND_CHECK_VALUES
        for kind in SERVER_KINDS
    ):
        others = other_kind_checks(
            status=status, status_expected=True, not_checked=not_checked,
            flight_recorder=flight_recorder is not None, traincheck=traincheck is not None,
        )
        evidence["kind_checks"] = checked_where_reported({
            kind: dict({**rank_checks, **others}[kind]) for kind in INCIDENT_CLASSES
        }, incidents)
    evidence["run_state"] = _per_rank_run_state(evidence, status, _status_age(status), steps_judged=bool(report.get("steps")),
                                                attempt=_whole_attempt(report.get("attempt")))
    return evidence


# --- One run state -----------------------------------------------------------------------
#
# `evidence["run_state"]`: one word for the whole picture, with every reason behind it.
#   healthy    every expected source is current and no invariant or anomaly is listed
#   degraded   a kind is `unavailable` (see "What was checked"): a check listed in
#              `not_checked`, no progress status where one is expected, so stalls are not
#              watched, or a rank whose liveness the server cannot judge (a records folder's
#              rank with no beat file, or on a network filesystem: `liveness_not_checked`).
#              A kind that is `not_configured` does not degrade a run: a local
#              file that no server was watching has no status to miss
#   unknown    required evidence is stale or missing: no steps judged, a server report that is
#              not current, ranks without a current report, an old status, a stopped server,
#              or a status summary other than `active` or `finished` (a stall among them: the
#              stream cannot tell a hang from a pause or a dead sender)
#   unhealthy  an invariant or anomaly is listed, or a kind this version does not know
#              (incidents are never closed, so it stays so)
# Observations (`INCIDENT_CLASSES`) are listed as a reason of their own whose state is
# `healthy`: they never make the state worse than the other reasons do.
# The worst reason wins. `healthy` is only what is left when nothing at all was found
# against it, and every status summary or report state not named here reads `unknown`.
RUN_STATES = ("healthy", "degraded", "unknown", "unhealthy")
_STATUS_HEALTHY = ("active", "finished")
# The rank states a server's `watchdog.json` writes (`RankState` in watchdog.rs, and contract 3's
# `capture_stopped`). A reader meeting another one says so and never calls the run healthy.
RANK_STATES = ("active", "starting", "paused", "silent", "unresponsive", "reconnecting", "lost", "finished",
               "capture_stopped")
# The most rank numbers the `ranks_unknown` reason lists: the lowest; `ranks_omitted` counts the others,
# a key written only when some are left out, and the reason's `detail` gives the whole count. The
# server's `LISTED_RANKS` in watchdog.rs (wave AR, lane AR-4), matched here by lane AS-1 of wave AS;
# both are held to `sdk/tests/fixtures/ranks_unknown/cases.json`.
LISTED_RANKS = 1_000


def _reason(state: str, code: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"state": state, "code": code, **extra, "detail": detail}


def newest_attempt(records: Iterable[Mapping[str, Any]]) -> int | None:
    """The newest attempt among `records` (a record that names none is attempt 0), or None for
    none: the one that first appears last (contract 1), not the highest number."""
    places = dict.fromkeys(_whole_attempt(r.get("attempt", 0)) or 0 for r in records)
    return next(reversed(places), None)


def capture_stopped_in(status: Mapping[str, Any] | None, ranks: Iterable[int] | None = None,
                       run_ends: Mapping[int, Any] | None = None) -> dict[int, dict[str, Any]]:
    """The one decision on a rank whose capture stopped while training went on (contract 3), which every reader takes
    (Dec 4, 2026): each rank (of `ranks`, or every rank the status lists, each a whole number) whose entry in the
    server's status holds a `capture_stopped` that is not null, with the stop as the entry gives it: `reason`, and
    `step` where the status says it (null: before any step). Such a rank is judged on the steps it stored, and its
    incidents are listed and count as any rank's; from the stop on it is unknown: in the run state's `ranks_unknown`
    (as the server's `run_state` counts it, server/src/watchdog.rs), and in the all-ranks view's `unknown_ranks`,
    never among `judged_ranks` or `clean_ranks`, never called current, and named in `capture_stopped_ranks` with its
    stop under `capture_stopped`. The view's builders, the run listing, `compare` and the MCP tools read it so.

    `run_ends` are the ranks' local records files' ends (`run_end`, `sink.read_end_marker`): one whose stop notice
    beside the file reads `capture_stopped` is the same fact for a run kept as local files, with the notice's reason
    and step. A rank the status names keeps the status's stop."""
    wanted = None if ranks is None else set(ranks)
    found: dict[int, dict[str, Any]] = {}
    for rank, end in (run_ends or {}).items():
        if (isinstance(end, Mapping) and end.get("state") == "capture_stopped" and isinstance(rank, int)
                and not isinstance(rank, bool) and (wanted is None or rank in wanted)):
            found[rank] = {"reason": _stop_reason(end.get("reason")), **({"step": end["step"]} if "step" in end else {}),
                           **{key: end[key] for key in ("step_not_read", "last_stored_step") if key in end}}
    for entry in (status or {}).get("ranks") or ():
        if not isinstance(entry, Mapping) or entry.get("capture_stopped") is None:
            continue
        rank = entry.get("rank")
        if isinstance(rank, int) and not isinstance(rank, bool) and (wanted is None or rank in wanted):
            said = entry["capture_stopped"]
            stop = {"reason": _stop_reason(said.get("reason") if isinstance(said, Mapping) else None)}
            if isinstance(said, Mapping) and "step" in said:
                stop["step"] = said["step"]
            found[rank] = stop
    return dict(sorted(found.items()))


def _stop_reason(reason: Any) -> str:
    """A stop's reason as every reader prints and returns it: text of at most `sink.STOP_REASON_CHARS` characters (the
    writer's and the server's cap), "unknown" for none, empty or not text."""
    from .sink import STOP_REASON_CHARS

    return reason[:STOP_REASON_CHARS] if isinstance(reason, str) and reason else "unknown"


def _kinds_judged(checks: Any) -> dict[str, Any]:
    """Of one rank's own `kind_checks` (`stated_kind_checks`): how many kinds it checked of how many, for
    `judged_to_stop`; empty when its report or evidence does not say."""
    # The kinds judged from a rank's step records (`KIND_INPUTS`), which its report and its evidence give alike: the
    # other kinds (the run's stalls, the external sources) say nothing of its stored steps.
    if not isinstance(checks, Mapping):
        return {}
    own = [checks.get(kind) for kind in KIND_INPUTS]
    return {"kinds_checked": sum(1 for check in own if isinstance(check, Mapping) and check.get("value") == "checked"),
            "kinds": len(KIND_INPUTS)}


def judged_to_stop_words(judged: Mapping[Any, Any] | None) -> str | None:
    """What was judged of the ranks judged up to their capture's stop (a view's `judged_to_stop`: each rank's
    `through_step` and `incidents` on the steps it stored), or None for none: "rank 1's stored steps through step 7 were
    judged, 4 of the 28 kinds read from step records checked: no incident", from the rank's own `kind_checks` of those
    kinds (`kinds_checked`, `kinds`), as its report and its evidence both give them; with none
    checked, "nothing could be checked", never "no incident" (Dec 4, 2026; before, a stopped rank with no incident read
    only as one nothing is said of)."""
    if not judged:
        return None

    def parts(found: Any) -> tuple[str, str]:
        """Through which step, and what was found: with the rank's own kinds checked, "N of the 28 kinds read from step
        records checked: no incident" (0 checked: "nothing could be checked"); without them, the incidents found, if any, and that what was
        checked is not stated, never "no incident"."""
        found = found if isinstance(found, Mapping) else {}
        step, count = found.get("through_step"), found.get("incidents")
        checked, kinds = found.get("kinds_checked"), found.get("kinds")
        through = f"through step {step}" if isinstance(step, int) and not isinstance(step, bool) else ""
        incidents = (f"{count} incident{'s' if count != 1 else ''}" if isinstance(count, int) and not isinstance(count, bool)
                     and count else "no incident" if count == 0 else "")
        if isinstance(checked, int) and isinstance(kinds, int):
            if checked == 0 and not count:
                return through, "nothing could be checked"
            return through, (f"{checked} of the {kinds} kinds read from step records checked"
                             + (f": {incidents}" if incidents else ""))
        # Without the kinds checked, "no incident" is not said: an incident found is, and that what was checked is not.
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return through, f"{incidents} found, what was checked not stated"
        return through, "what was checked not stated"

    ranks = sorted(judged, key=lambda r: int(r))
    if len(ranks) == 1:
        through, what = parts(judged[ranks[0]])
        if what == "nothing could be checked":
            return f"rank {ranks[0]}'s stored steps{' ' + through if through else ''}: nothing could be checked"
        return f"rank {ranks[0]}'s stored steps{' ' + through if through else ''} were judged" + (f", {what}" if what else "")
    listed = []
    for rank in ranks:
        through, what = parts(judged[rank])
        listed.append(f"{rank} ({', '.join(part for part in (through, what) if part) or 'judged'})")
    return "the stored steps of ranks " + "; ".join(listed) + " were judged"

def _stop_said(stop: Any) -> str:
    """One stop in words: its reason (`_stop_reason`) and its step (`capture_stopped_step_words`), or, for a stop notice
    whose step is not one, that its step is not readable from the notice and the file's last stored step."""
    stop = stop if isinstance(stop, Mapping) else {}
    reason = _stop_reason(stop.get("reason"))
    if stop.get("step_not_read"):
        last = stop.get("last_stored_step")
        return (f"{reason}, its step not readable from the stop notice"
                + (f"; the file's last stored step is {last}" if isinstance(last, int) and not isinstance(last, bool) else ""))
    words = capture_stopped_step_words(stop)
    return f"{reason}, {words}" if words else reason


def _ended_stop(rank: Any, end: Any) -> dict[str, Any] | None:
    """A local file's stop as `run_state`'s `stopped_here` takes it (`capture_stopped_in` of its `run_end`), or None."""
    return capture_stopped_in(None, None, {rank: end}).get(rank) if isinstance(rank, int) else None


def _capture_stopped_ranks(status: Mapping[str, Any]) -> list[int]:
    """The ranks `capture_stopped_in` names, in order."""
    return list(capture_stopped_in(status))


def capture_stopped_words(stopped: Mapping[Any, Mapping[str, Any]]) -> str | None:
    """The one sentence every reader prints for the ranks whose capture stopped (`capture_stopped_in`, or a view's
    `capture_stopped`, keyed by rank or its text), or None for none: "rank 1's capture stopped while training went on
    (sink_error, after committing step 7): nothing is judged there since". It says the stop alone: a rank's incidents
    on the steps it stored are listed where they are counted."""
    if not stopped:
        return None
    ranks = sorted(stopped, key=lambda r: int(r))
    one = len(ranks) == 1
    said = _stop_said

    who = (f"rank {ranks[0]}'s capture stopped while training went on ({said(stopped[ranks[0]])})" if one else
           "the capture of ranks " + ", ".join(f"{r} ({said(stopped[r])})" for r in ranks) + " stopped while training went on")
    return f"{who}: nothing is judged there since"


def _not_current_by_status(status: Mapping[str, Any], judged: Mapping[int, int | None]) -> dict[int, str]:
    """The judged ranks that the server's status says were judged by an earlier attempt, with why:
    the status marks the rank `attempt_without_steps` (the job was started again and the new
    attempt has stored nothing), or names another attempt than the one judged. The rule of
    `run_state` in server/src/watchdog.rs (lane U6), applied here (L6, Nov 19, 2026). A status
    entry that names no attempt (a server from before attempts) and an attempt not known here
    (None) are not compared.

    Nor is an entry written before the rank's first batch: attempt 0 with `last_step` null and no
    `attempt_without_steps`. The server gives a rank whose stream is open and that has stored
    nothing attempt 0, its word for "none yet" as well as the attempt of rows that name none, and
    the file is rewritten only every `--watchdog-seconds` (10 by default), so that entry can stand
    for seconds beside a report on steps the rank has stored since. Read as "attempt 0", it left
    the first rank to send out of the all-ranks view (CI, Nov 20, 2026). The server's own rule
    compares in memory, where the two are never out of step.

    Nor, for the same reason, is an entry marked `attempt_without_steps` for the very attempt that
    was judged (lane AD1, Nov 21, 2026). The server marks a new attempt so from its first heartbeat
    until its first batch is stored; a report of that attempt, current with the store, was made
    from batches it stored since, so the entry is a file written before them, whichever of the two
    files was written last. Read as "started again", it left the rank unjudged for up to
    `--watchdog-seconds`. A mark for another attempt than the one judged, or beside a judgment
    whose attempt is not known, is read as before: an earlier attempt's."""
    found: dict[int, str] = {}
    for entry in status.get("ranks") or ():
        if not isinstance(entry, Mapping):
            continue
        rank = entry.get("rank")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank not in judged:
            continue
        shown, was = _whole_attempt(entry.get("attempt")), judged[rank]
        if entry.get("attempt_without_steps") is True and shown is not None and shown == was:
            continue  # written before this attempt's first batch, which the judgment covers
        if entry.get("attempt_without_steps") is True:
            found[rank] = (f"started again{f' as attempt {shown}' if shown is not None else ''}, which has stored no"
                           " step yet: what was judged is an earlier attempt's")
        elif shown == 0 and "last_step" in entry and entry["last_step"] is None:
            continue  # written before the rank's first batch: it names no attempt yet
        elif shown is not None and was is not None and shown != was:
            found[rank] = f"attempt {was} was judged, and the server's status shows attempt {shown}"
    return found


def run_state(
    *,
    incidents: Iterable[Mapping[str, Any]],
    steps_judged: bool,
    status: Mapping[str, Any] | None,
    status_age: float | None = None,
    not_checked: Iterable[Mapping[str, Any]] = (),
    detection: Mapping[str, Any] | None = None,
    unknown_ranks: Mapping[int, str] | None = None,
    judged_ranks: Iterable[int] = (),
    status_expected: bool = True,
    judged_attempts: Mapping[int, int | None] | None = None,
    report_awaited: bool = False,
    stopped_here: Mapping[Any, Mapping[str, Any]] | None = None,
    judged_to_stop: Mapping[Any, Any] | None = None,
) -> dict[str, Any]:
    """The run's state from what the evidence holds: `{"state", "reasons"}`.

    `judged_to_stop`: the all-ranks view's ranks judged up to their capture's stop, each `{"through_step", "incidents"}`:
    the `ranks_unknown` reason says what was judged of them (`judged_to_stop_words`, Dec 4, 2026).

    `stopped_here`: ranks whose local records file has a stop notice beside it (`sink.read_end_marker`
    reads `capture_stopped`, `WAVE_AS_CONTRACT.md` sections 5.1 and 11), each `{"reason", "step"}`. They
    read as the status's `capture_stopped` ranks do (below), so a file-only run whose capture stopped
    is not read as one that is merely not known to have finished; a rank the status also names keeps
    the status's entry.

    `report_awaited`: the watcher is inside its wait for the server's next report
    (`report_grace`), so a `detection` that is not current lists `report_not_current` with the
    state `healthy`, which decides nothing, and the last current result stands (lane AD1). Outside
    the wait it is `unknown`, as before.

    `status` is the server's whole `watchdog.json` (None when there is none) and `status_age`
    how long ago it was last written when that is too long (`_status_age`). A missing status
    is the reason `no_status` (degraded) only when one is expected (`status_expected`): for a
    local file that no server was watching, the stall kinds are not configured and the
    missing status is no reason at all. `detection` is the
    evidence's `detection` (where the incidents came from), `unknown_ranks` the ranks whose
    reports are not current with why and `judged_ranks` those that are (the all-ranks view).
    A rank the status expects (`missing_ranks`, or below `world_size`) that is neither listed in
    it nor judged is unknown too: the status calls a rank missing only after its silence floor,
    and until then a run of one connected rank out of four would otherwise read healthy.
    `judged_attempts` is the attempt each judged rank's incidents come from (None when not
    known): a rank the status marks `attempt_without_steps`, or shows at another attempt, is
    unknown too, as the server judges it (`_not_current_by_status`). Its incidents stay listed:
    they were found in what it stored.
    An incident's class is looked up from its kind (`incident_class`): observations go to the
    `observations` reason, whose state is `healthy`, and every other incident, a kind this
    version does not know among them, to `incidents`. Codes are stable: `incidents`;
    `no_steps`, `report_not_current`, `ranks_unknown`, `status_old`, `server_stopped`,
    `status_summary`, `capture_stopped`, `rank_state_unknown`; `no_status`, `liveness_not_checked`,
    `not_checked`, `clocks_disagree`, `status_rewritten`; `observations`. `status_old`, `clocks_disagree` and
    `status_rewritten` carry `clock` when the status was read by a single look (`read_status_once`); `clocks_disagree` is
    `healthy` (listed) or `degraded`, `status_rewritten` (late, or its time went back) `healthy`. `ranks_unknown` lists the lowest `LISTED_RANKS` (1,000) of its ranks and counts
    the others in `ranks_omitted`, written only when some are left out; its `detail` gives the whole
    count, as the server's (lane AS-1).

    `liveness_not_checked` (WAVE_AS_CONTRACT.md 5.4, Q10 (a)): ranks of a records folder whose
    liveness the server cannot judge (`_liveness_not_checked`) leave `rank_silent` and
    `job_stalled` unchecked, so the run is degraded. The reason has the server's keys and words:
    `ranks` (the first `LISTED_RANKS`, `ranks_omitted` for the others), `kinds`, and a `detail`
    with the count and each distinct reason. It comes after the status's reasons and before
    `not_checked`, where the server puts it.

    `capture_stopped` (contract 3, Nov 19, 2026): a rank whose attempt stopped capture while
    training went on is not judged, whatever state it reads (`capture_stopped`, or
    `unresponsive`, `reconnecting` or `lost` beside the kept stop): unknown, with its ranks and
    each one's reason. A rank the status gives a `capture_stopped` is also counted in `ranks_unknown`, as
    the server counts it (Dec 4, 2026); a stop notice beside a local file alone (`stopped_here`) is not. `rank_state_unknown`: a rank state this version does not know (a newer
    server's) is unknown too, never healthy.
    """
    reasons: list[dict[str, Any]] = []
    listed = list(incidents)
    observed = [i for i in listed if incident_class(i.get("kind")) == "observation"]
    incidents = [i for i in listed if incident_class(i.get("kind")) != "observation"]
    if incidents:
        kinds = list(dict.fromkeys(str(i.get("kind")) for i in incidents))
        reasons.append(_reason("unhealthy", "incidents", f"{len(incidents)} incident{'s' if len(incidents) != 1 else ''}"
                               f" listed: {', '.join(kinds)}", kinds=kinds))
    if not steps_judged:
        reasons.append(_reason("unknown", "no_steps", "no step has been judged yet"))
    if detection is not None and detection.get("source") == "server" and detection.get("state") != "current":
        if report_awaited:
            # Inside the watcher's wait for a report (lane AD1, CLI-10): the last current result is
            # shown as it is, as the all-ranks watcher shows it, beside a `freshness` block when the
            # store holds steps it does not cover. Listed, and not deciding.
            reasons.append(_reason("healthy", "report_not_current",
                                   f"the incidents are from the server's last current report, while its next one is"
                                   f" awaited: {detection.get('reason')}"))
        else:
            reasons.append(_reason("unknown", "report_not_current",
                                   f"the incidents are from the server's last current report: {detection.get('reason')}"))
    unknown = dict(unknown_ranks or {})
    if status is not None:
        judged = set(judged_ranks)
        listed = {r.get("rank") for r in status.get("ranks") or () if isinstance(r, Mapping)}
        world_size = status.get("world_size")
        expected = set(_missing_listed(status))
        if isinstance(world_size, int) and not isinstance(world_size, bool) and 0 < world_size <= MAX_EXPECTED_RANKS:
            expected |= set(range(world_size)) - listed
        expected |= set(_missing_counted(status))  # those the status counts and does not list (lane AR-4)
        for rank in sorted(expected - judged):
            unknown.setdefault(rank, "the server's status expects it and it has not connected")
        for rank, why in _not_current_by_status(status, judged_attempts or {}).items():
            unknown.setdefault(rank, why)
        # A rank whose capture stopped while training went on has no current report, whatever was judged of it
        # before the stop, as the server counts it (Dec 4, 2026; Python judged it before).
        for rank in _capture_stopped_ranks(status):
            unknown.setdefault(rank, CAPTURE_STOPPED_WHY)
    if unknown:
        # The count and the ranges from every unknown rank; the lowest `LISTED_RANKS` listed and the
        # others counted, as the server's `run_state` writes the reason.
        ranks = sorted(unknown)
        # Ranks judged up to their capture's stop (`judged_to_stop`): what was judged of their stored steps is said.
        judged_said = judged_to_stop_words({n: found for n, found in (judged_to_stop or {}).items() if int(n) in unknown})
        tail = ("nothing is said about incidents on them" if not judged_said
                else f"{judged_said}; nothing is said of them after their stop"
                if all(str(n) in {str(k) for k in (judged_to_stop or {})} for n in ranks)
                else f"nothing is said about incidents on them, but {judged_said}")
        reasons.append(_reason("unknown", "ranks_unknown", f"{len(ranks)} rank{'s' if len(ranks) != 1 else ''} without"
                               f" a current report ({_rank_ranges(ranks, 8)}): {tail}", ranks=ranks[:LISTED_RANKS],
                               **({"ranks_omitted": len(ranks) - LISTED_RANKS} if len(ranks) > LISTED_RANKS else {})))
    # The status's ranks and the local files' stop notices alike (contract 3; WAVE_AS_CONTRACT.md 5.1).
    entries = [r for r in (status.get("ranks") or () if status is not None else ()) if isinstance(r, Mapping)]
    stopped = {r.get("rank"): r["capture_stopped"] for r in entries if r.get("capture_stopped") is not None}
    for rank, stop in (stopped_here or {}).items():
        stopped.setdefault(rank, stop)
    if stopped:
        ranks = sorted(stopped, key=str)
        why = {rank: _stop_reason(stop.get("reason") if isinstance(stop, Mapping) else None) for rank, stop in stopped.items()}
        # The step each capture stopped at, where the status says (rules contract, part 7): step 0
        # and null ("before any step") stay apart, and a status without the key gives none.
        at = {rank: stop["step"] for rank, stop in stopped.items() if isinstance(stop, Mapping) and "step" in stop}
        said = {rank: _stop_said(stopped[rank]) for rank in ranks}
        reasons.append(_reason(
            "unknown", "capture_stopped",
            f"capture stopped on {len(ranks)} rank{'s' if len(ranks) != 1 else ''} while training went on"
            f" ({', '.join(f'rank {rank}: {said[rank]}' for rank in ranks)}): nothing is judged there since",
            ranks=ranks, reasons={str(rank): why[rank] for rank in ranks},
            **({"steps": {str(rank): at[rank] for rank in ranks if rank in at}} if at else {})))
    strange = {r.get("rank"): r.get("state") for r in entries if r.get("state") not in RANK_STATES}
    if strange:
        ranks = sorted(strange, key=str)
        words = list(dict.fromkeys(str(strange[rank]) for rank in ranks))
        reasons.append(_reason(
            "unknown", "rank_state_unknown",
            f"the server's status gives a rank state this reader does not know ({', '.join(map(repr, words))},"
            f" {len(ranks)} rank{'s' if len(ranks) != 1 else ''}): a newer server's, so nothing is said about them",
            ranks=ranks, states=words))
    if status is None:
        if status_expected:
            reasons.append(_reason("degraded", "no_status", _NO_STATUS))
    else:
        summary = status.get("summary")
        if summary == "server_stopped":
            reasons.append(_reason("unknown", "server_stopped", "the server has stopped: no new steps are stored and"
                                   " nothing watches the run for stalls"))
        elif status_age is not None:
            clock = _status_clock(status)
            reasons.append(_reason("unknown", "status_old", f"{_status_old_words(status_age, clock)}: nothing is watching"
                                   " the run for stalls", **({"clock": dict(clock)} if clock else {})))
        if (disagree := _clock_reason(_status_clock(status))) is not None:
            reasons.append(disagree)  # a status read once whose time disagrees with this reader's clock
        if summary not in (*_STATUS_HEALTHY, "server_stopped"):
            reasons.append(_reason("unknown", "status_summary", f"the server's status says {summary!r}",
                                   summary=summary))
    # Ranks of a records folder whose liveness the server cannot judge (WAVE_AS_CONTRACT.md 5.4, Q10 (a)).
    unjudged, why = _liveness_not_checked(status)
    if unjudged:
        reasons.append(_reason(
            "degraded", "liveness_not_checked",
            f"{' and '.join(LIVENESS_KINDS)} not checked on {len(unjudged)} rank{'s' if len(unjudged) != 1 else ''}:"
            f" {'; '.join(why)}",
            ranks=unjudged[:LISTED_RANKS], kinds=list(LIVENESS_KINDS),
            **({"ranks_omitted": len(unjudged) - LISTED_RANKS} if len(unjudged) > LISTED_RANKS else {})))
    checks = [item for item in not_checked if isinstance(item, Mapping)]
    if checks:
        names = list(dict.fromkeys(str(item.get("check")) for item in checks))
        reasons.append(_reason("degraded", "not_checked", f"not checked: {', '.join(names)}", checks=names))
    if observed:
        kinds = list(dict.fromkeys(str(i.get("kind")) for i in observed))
        reasons.append(_reason("healthy", "observations", f"{len(observed)} observation{'s' if len(observed) != 1 else ''}"
                               f" listed, not counted as failures: {', '.join(kinds)}", kinds=kinds))
    state = max((r["state"] for r in reasons), key=RUN_STATES.index, default="healthy")
    return {"state": state, "reasons": reasons}


def run_state_line(evidence: Mapping[str, Any]) -> str | None:
    """`Run state: <state>` with the reasons that decide it, for the CLI; None without one."""
    found = evidence.get("run_state")
    if not isinstance(found, Mapping):
        return None
    state = found.get("state")
    deciding = [r["detail"] for r in found.get("reasons") or () if r.get("state") == state]
    # The clocks' disagreement is said whatever decides the state (`read_status_once`).
    deciding += [r["detail"] for r in found.get("reasons") or () if r.get("code") in ("clocks_disagree", "status_rewritten")
                 and r.get("state") != state]
    fresh = freshness_text(evidence.get("freshness"))
    return f"Run state: {state}" + (f" ({'; '.join(deciding)})" if deciding else "") + (f"; {fresh}" if fresh else "")


# --- Steps newer than the last judgment (CLI-10, lane AD1) ---------------------------------------
#
# `evidence["freshness"]`, present only when the judgment does not cover the newest stored step
# under the thresholds in force (the same names as `runs.py`'s rows):
#   {"current": false, "judged_to_step": <int or null>, "records_to_step": <int or null>, "why": ...}
#   records_newer       the store holds steps the last judgment does not cover. The last result is
#                       shown as it is, and its state is not made unknown for it
#   thresholds_changed  the last judgment was made under other thresholds than those in force: no
#                       earlier result is carried over, and the state is unknown
#   nothing_judged      steps are stored and none is judged: the state is unknown
FRESHNESS_WHY = ("records_newer", "thresholds_changed", "nothing_judged")


def freshness_block(judged_to_step: Any, records_to_step: Any, why: str) -> dict[str, Any]:
    """The `freshness` block (see above): a whole step or None for each of the two steps."""
    whole = lambda step: step if isinstance(step, int) and not isinstance(step, bool) else None  # noqa: E731
    return {"current": False, "judged_to_step": whole(judged_to_step), "records_to_step": whole(records_to_step),
            "why": why}


def freshness_text(block: Any) -> str | None:
    """`as of step {judged_to_step}; records reach step {records_to_step}` for a `freshness` block,
    with "nothing judged yet" or "records reach no step" for a step that is null; None without one."""
    if not isinstance(block, Mapping) or block.get("current") is not False:
        return None
    judged, stored = block.get("judged_to_step"), block.get("records_to_step")
    first = f"as of step {judged}" if isinstance(judged, int) else "nothing judged yet"
    second = f"records reach step {stored}" if isinstance(stored, int) else "records reach no step"
    text = f"{first}; {second}"
    return text + (" (judged under other thresholds than those in force)" if block.get("why") == "thresholds_changed" else "")


def _per_rank_run_state(evidence: Mapping[str, Any], status: Mapping[str, Any] | None,
                        status_age: float | None, steps_judged: bool, attempt: int | None = None,
                        report_awaited: bool = False) -> dict[str, Any]:
    """`run_state` of one rank's evidence. `attempt` is the attempt its incidents were judged
    from: the report's, or the newest of the records the detectors read here."""
    # Evidence that says what was checked says whether a status was expected at all; without
    # the key (the server's report read by a watcher) one is, as before.
    checks = evidence.get("kind_checks")
    stall = checks.get("job_stalled") if isinstance(checks, Mapping) else None
    # A local file with a stop notice beside it (`run_end` reads `capture_stopped`, WAVE_AS_CONTRACT.md 5.1).
    ended = evidence.get("run_end")
    stop = _ended_stop(evidence.get("rank", 0), ended)
    stopped_here = {evidence.get("rank", 0): stop} if stop is not None else None
    return run_state(
        incidents=evidence.get("incidents", ()), steps_judged=steps_judged, status=status, status_age=status_age,
        not_checked=evidence.get("not_checked", ()), detection=evidence.get("detection"),
        status_expected=not (isinstance(stall, Mapping) and stall.get("value") == "not_configured"),
        judged_attempts={rank: attempt} if isinstance(rank := evidence.get("rank"), int) and steps_judged else None,
        report_awaited=report_awaited, stopped_here=stopped_here,
    )


def _refresh_seconds(value: Any) -> float | None:
    """A status's `refresh_seconds` as a finite float (a bool as 0 or 1, as it was read before Dec 1, 2026), or None
    for anything else, an integer too large for a float among them."""
    if not isinstance(value, (int, float)):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) else None


def _status_age(status: Mapping[str, Any] | None) -> float | None:
    """Seconds since a status that claims a running server was written, when that is too
    long ago for the server to be still writing it; None otherwise. A status with no
    `refresh_seconds` is from a server that wrote only on a change, and its age says nothing."""
    clock = _status_clock(status)
    if clock is not None and clock.get("found") == "rewritten":
        return None  # written again while a single look watched it: its server is writing it (`read_status_once`)
    age = status_age_seconds((status or {}).get("written_at_ms"))
    if clock is not None and clock.get("found") == "not_rewritten":
        return max(age or 0.0, float(clock["watched_seconds"]))  # unchanged for longer than its server rewrites it
    refresh = _refresh_seconds((status or {}).get("refresh_seconds"))
    if not status or status.get("server_running") is not True or age is None:
        return None
    if status.get("summary") == "finished" or refresh is None or refresh <= 0:
        return None  # every rank closed its stream: there is nothing left to watch
    return age if age > STATUS_STALE_FACTOR * refresh else None


class _StatusAgeTracker:
    """Track `watchdog.json` staleness across polls without trusting cross-host wall clocks alone.

    On poll 1, when clocks agree, this matches `_status_age`. Once `written_at_ms` advances
    during watching, or fails to advance for `STATUS_STALE_FACTOR * refresh_seconds` of local
    monotonic time, staleness comes from `time.monotonic()` directly.

    Whether the status changed is told by `written_at_ms` as it is, compared for equality and never used in
    arithmetic (a NaN counts as equal to itself), so a status whose time is no time (`status_time_ms`: Infinity,
    1e300, an integer too large for a float, a day ahead, before 2000) that stops changing is still old after twice
    its refresh period by this tracker's own timer; only the wall clock's age on the first polls needs a time
    (`_status_age`). Before Dec 1, 2026 such a status was never flagged."""

    _NAN = object()

    def __init__(self) -> None:
        self._written: Any = None
        self._seen_at: float | None = None
        self._observed_live = False

    def _reset(self) -> None:
        self._written = None
        self._seen_at = None
        self._observed_live = False

    def check(self, status: Mapping[str, Any] | None) -> float | None:
        if not status:
            return None
        written, refresh = status.get("written_at_ms"), status.get("refresh_seconds")
        if (
            status.get("server_running") is not True
            or status.get("summary") == "finished"
            or not isinstance(written, (int, float))
            or not isinstance(refresh, (int, float))
            or refresh <= 0
        ):
            self._reset()
            return None
        try:
            stale_after = STATUS_STALE_FACTOR * float(refresh)
        except OverflowError:  # a refresh period too large for a float: the status is never old by it
            self._reset()
            return None
        key = self._NAN if isinstance(written, float) and written != written else written
        now = time.monotonic()
        if self._seen_at is None:
            self._written = key
            self._seen_at = now
            self._observed_live = False
        elif key != self._written:
            self._written = key
            self._seen_at = now
            self._observed_live = True
        mono_age = now - self._seen_at
        if self._observed_live:
            return mono_age if mono_age > stale_after else None
        if mono_age > stale_after:
            return mono_age
        return _status_age(status)


# --- A single look at a status whose time disagrees with this reader's clock ---------------------------------------
#
# A status's age is this reader's clock less the server's `written_at_ms`, so a reader whose clock is ahead of the
# server's calls a live status old, and one behind calls a dead server's status current. The watcher settles it over
# its polls (`_StatusAgeTracker`); a reader that looks once (the command line without --watch, `runs`, `compare`,
# the MCP server) cannot tell a dead server from a skewed clock by the time alone. When a status that claims a running
# server is off by more than `STATUS_STALE_FACTOR` times its refresh period either way, such a reader watches the file
# for a while, without the clock: a new `written_at_ms` means the server is writing it and the clocks disagree; none
# within the bound means it is old. Only a status that looks off is watched, never one that looks current.
#
# The file's modification time is not used: it is stamped by whichever host wrote the file (the server's on its own
# disk, a file server's on a shared one, the copying host's for a store copied from S3 or GCS), so beside
# `written_at_ms` it compares two clocks on the writer's side and says nothing about now, and beside this reader's
# clock it disagrees in the same way `written_at_ms` does. It is read only to tell when to read the file again.
#
# The longest a single look watches a status: a status whose refresh period would need longer (`_recheck_seconds`,
# 30 s by default, which needs 45.25 s) is not watched, and the evidence says what is known.
STATUS_RECHECK_SECONDS = 5.0
# How often the file's size, time and inode are looked at while it is watched; it is read again only when they change.
STATUS_RECHECK_POLL_SECONDS = 0.1
# The most a listing of runs (`runs.list_runs`) waits in all, over every run it reads; a run met once it is spent is
# not watched, and says so.
STATUS_RECHECK_BUDGET_SECONDS = 15.0


def _recheck_seconds(refresh: float) -> float:
    """How long a status must go unchanged to be called old without the clock: a server rewrites it at the first of
    its looks (a third of the refresh period apart) once `refresh` has passed, so within 1.5 times `refresh`, with
    0.25 s for the write."""
    return 1.5 * refresh + 0.25


def _status_clock_off(status: Mapping[str, Any] | None, now: float | None = None) -> float | None:
    """How many seconds this reader's clock reads past a status's `written_at_ms` (negative when it was written ahead
    of this clock), when the status claims a running server that has not finished and stopped, has a refresh period,
    and is off by more than `STATUS_STALE_FACTOR` times it either way; None otherwise."""
    if not status or status.get("server_running") is not True or status.get("summary") in ("finished", "server_stopped"):
        return None
    refresh = _refresh_seconds(status.get("refresh_seconds"))
    stamp = status_time_ms(status.get("written_at_ms"))
    if refresh is None or refresh <= 0 or stamp is None:
        return None
    off = (time.time() if now is None else now) - stamp / 1000.0
    return off if abs(off) > STATUS_STALE_FACTOR * refresh else None


class _LookedStatus(dict):
    """A status read by a single look, with `clock`: None, or what was found of a time that disagreed with this
    reader's clock (`_status_clock`). A plain dict to everything else; `read_watchdog` hands it on as it is."""

    clock: dict[str, Any] | None = None


def _status_clock(status: Any) -> dict[str, Any] | None:
    """The `clock` of a status read by a single look, or None (a plain status, or one whose time agreed):
    `found` is `rewritten` (written again while watched: the server is writing it and the clocks disagree),
    `not_rewritten` (not written again within `_recheck_seconds`: old) or `not_rechecked` (not watched, `why`
    says why); `reader_ahead_seconds` this reader's clock less the status's time (negative: behind it), for the
    status read last; `refresh_seconds`; and `watched_seconds`, how long the same time was seen unchanged or until it
    changed."""
    clock = getattr(status, "clock", None)
    return clock if isinstance(clock, dict) else None


class _StatusLooks:
    """What this process has seen of each status file it read by a single look: the time it held, when that time was
    first and last seen (`time.monotonic`), and, when it was seen to change, the last look before the change, after
    which it was written. A second look in the same command, or a long-lived reader's next call (the MCP server), then
    needs no new wait. At most `LIMIT` files are kept, the oldest dropped."""

    LIMIT = 4096
    _NAN = object()

    def __init__(self) -> None:
        self._seen: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @classmethod
    def key(cls, status: Mapping[str, Any]) -> Any:
        written = status.get("written_at_ms")
        return cls._NAN if isinstance(written, float) and written != written else written

    def note(self, path: str, status: Mapping[str, Any], at: float, window: float) -> dict[str, Any]:
        """Note that `path` held `status` at `at`; a change seen no more than `window` seconds after the last look is
        a write between the two. Returns a copy of the file's entry."""
        key = self.key(status)
        with self._lock:
            entry = self._seen.get(path)
            if entry is None or entry["key"] != key:
                after = entry["last"] if entry is not None and at - entry["last"] <= window else None
                entry = {"key": key, "first": at, "last": at, "after": after,
                         "before": entry["key"] if entry is not None else None}
                self._seen.pop(path, None)
                if len(self._seen) >= self.LIMIT:
                    self._seen.pop(next(iter(self._seen)))
            entry["last"] = max(entry["last"], at)
            self._seen[path] = entry
            return dict(entry)

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()


_STATUS_LOOKS = _StatusLooks()
# The seconds a listing may still wait (`status_wait_budget`), or None outside one: no bound but each look's own.
_STATUS_WAIT_LEFT: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar("status_wait_left", default=None)


class status_wait_budget:
    """`with status_wait_budget(seconds):` bounds the waits of every single look at a status inside it, together."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._token: Any = None

    def __enter__(self) -> "status_wait_budget":
        self._token = _STATUS_WAIT_LEFT.set([float(self.seconds)])
        return self

    def __exit__(self, *_: Any) -> None:
        _STATUS_WAIT_LEFT.reset(self._token)


def _file_mark(path: Path) -> Any:
    try:
        found = os.stat(path)
    except OSError:
        return None
    return (found.st_ino, found.st_size, found.st_mtime_ns)


def read_status_once(path: str | Path | None) -> dict[str, Any] | None:
    """The status at `path` (`read_watchdog`) for a reader that looks once, with what was found of a time that
    disagrees with this reader's clock (`_status_clock`): see the notes above `STATUS_RECHECK_SECONDS`. Waits only
    for a status that looks off by this clock, at most `STATUS_RECHECK_SECONDS` (less inside `status_wait_budget`),
    and returns the newest status read. Never raises: a file that cannot be read is None, as `read_watchdog` says."""
    if path is None:
        return None
    try:
        status = read_watchdog(path)
        return None if status is None else _looked(Path(path), status)
    except Exception:  # noqa: BLE001 - a reader must not fail for this: the status as read, with no clock
        return read_watchdog(path)


def _looked(path: Path, status: dict[str, Any]) -> dict[str, Any]:
    refresh = _refresh_seconds(status.get("refresh_seconds"))
    window = STATUS_STALE_FACTOR * refresh if refresh is not None and refresh > 0 else 0.0
    name = str(path.absolute())
    entry = _STATUS_LOOKS.note(name, status, time.monotonic(), window)
    off = _status_clock_off(status)
    if off is None or refresh is None:
        return status
    bound = _recheck_seconds(refresh)
    now = time.monotonic()

    def found(what: str, latest: dict[str, Any], ahead: float | None, watched: float, why: str | None = None) -> dict:
        looked = _LookedStatus(latest)
        looked.clock = {"found": what, "reader_ahead_seconds": None if ahead is None else round(ahead, 1),
                        "refresh_seconds": refresh, "watched_seconds": round(watched, 1), **({"why": why} if why else {})}
        return looked

    def rewritten(latest: dict[str, Any], before: Any, watched: float) -> dict[str, Any]:
        """A status seen to change, said by what is true of its time: `how` is `offset` (written near now by a clock
        off this reader's by about `reader_ahead_seconds`), `late` (written again within the refresh period of
        this reader's now, at least 1 s: it was late, and the clocks agree as far as this look can tell),
        `time_went_back` (its new time is before the one it replaced: no offset is said) or `no_time`."""
        stamp = status_time_ms(latest.get("written_at_ms"))
        earlier = None if before is _StatusLooks._NAN else status_time_ms(before)
        if stamp is None:
            how, ahead = "no_time", None
        elif earlier is not None and stamp < earlier:
            how, ahead = "time_went_back", None
        else:
            ahead = time.time() - stamp / 1000.0
            how = "late" if abs(ahead) < max(refresh, 1.0) else "offset"
        looked = found("rewritten", latest, ahead, watched)
        looked.clock["how"] = how  # type: ignore[index]
        if how == "time_went_back":
            looked.clock["written_at_ms_before"] = before  # type: ignore[index]
        return looked

    if entry["after"] is not None and now - entry["after"] <= window:
        return rewritten(status, entry["before"], now - entry["after"])  # seen to change by an earlier look
    if now - entry["first"] >= bound:
        return found("not_rewritten", status, off, now - entry["first"])  # seen unchanged for long enough already
    left = _STATUS_WAIT_LEFT.get()
    if bound > STATUS_RECHECK_SECONDS:
        return found("not_rechecked", status, off, now - entry["first"],
                     f"its refresh period of {refresh:g} s needs {bound:g} s, longer than a single look waits"
                     f" ({STATUS_RECHECK_SECONDS:g} s)")
    if left is not None and left[0] < entry["first"] + bound - now:
        return found("not_rechecked", status, off, now - entry["first"],
                     f"the {STATUS_RECHECK_BUDGET_SECONDS:g} s this listing may wait were spent on other runs")
    started, mark = now, _file_mark(path)
    try:
        while (now := time.monotonic()) < entry["first"] + bound:
            time.sleep(max(0.0, min(STATUS_RECHECK_POLL_SECONDS, entry["first"] + bound - now)))
            if (again := _file_mark(path)) == mark:
                _STATUS_LOOKS.note(name, status, time.monotonic(), window)
                continue
            mark = again
            latest = read_watchdog(path)
            if latest is None or _StatusLooks.key(latest) == entry["key"]:
                continue
            seen = time.monotonic()
            _STATUS_LOOKS.note(name, latest, seen, window)
            if latest.get("server_running") is not True or latest.get("summary") in ("finished", "server_stopped"):
                return latest  # the server stopped, or the run finished, while watched: that status says it all
            return rewritten(latest, entry["key"], seen - started)
        _STATUS_LOOKS.note(name, status, time.monotonic(), window)
        return found("not_rewritten", status, off, time.monotonic() - entry["first"])
    finally:
        if left is not None:
            left[0] = max(0.0, left[0] - (time.monotonic() - started))


def _clock_said(status: Any) -> dict[str, Any]:
    """`{"status_clock": ...}` for an evidence's `watchdog` block when the status was read by a single look whose time
    disagreed with this reader's clock (`_status_clock`), else nothing, so the block is as it was."""
    clock = _status_clock(status)
    return {"status_clock": dict(clock)} if clock is not None else {}


def _status_old_words(age: float, clock: Mapping[str, Any] | None) -> str:
    """How a status too old to be its server's is said (`status_old`, the summary's line), before ": nothing is
    watching the run for stalls"."""
    if clock is None:
        return f"the server's status was last written {age:.0f} s ago"
    ahead, refresh = clock.get("reader_ahead_seconds"), clock.get("refresh_seconds")
    when = (f"was written {-ahead:.0f} s ahead of this reader's clock, so the two clocks disagree,"
            if isinstance(ahead, (int, float)) and ahead < 0 else f"was last written {age:.0f} s ago by this reader's clock")
    if clock.get("found") == "not_rewritten":
        return (f"the server's status {when} and was not written again in the {clock.get('watched_seconds'):g} s this"
                f" reader watched it, though a running server rewrites it every {refresh:g} s")
    return (f"the server's status {when} (by that clock alone: it was not watched for a new write, as"
            f" {clock.get('why')}, so a reader whose clock is ahead of the server's reads the same)")


def _clock_reason(clock: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The `clocks_disagree` or `status_rewritten` reason of a status read by a single look: `status_rewritten`
    (listed) when it was written again with no offset of the clocks to say (late, its time gone back, no time);
    `clocks_disagree` listed (`healthy`) when it was written again near now by a clock off this reader's, `degraded` when it was written ahead of this reader's clock and not watched (whether its server
    still runs cannot be told from its time); None otherwise (an old status says it in `status_old`)."""
    if clock is None:
        return None
    ahead = clock.get("reader_ahead_seconds")
    if clock.get("found") == "rewritten" and clock.get("how", "offset") != "offset":
        # Written again, and no offset of the clocks to say (`_looked`): listed, deciding nothing.
        watched, refresh = clock.get("watched_seconds"), clock.get("refresh_seconds")
        said = {
            "late": f"the server's status was late (older than twice its refresh period of {refresh:g} s) and was"
                    f" written again {watched:g} s into this look: its server is writing it again",
            "time_went_back": f"the server's status changed {watched:g} s into this look, but the time it gives went"
                              f" back (written_at_ms {clock.get('written_at_ms_before')} before): something is writing it,"
                              " and its time says nothing of how this reader's clock and the server's compare",
            "no_time": f"the server's status changed {watched:g} s into this look and gives no time: something is"
                       " writing it",
        }.get(str(clock.get("how")))
        return None if said is None else _reason("healthy", "status_rewritten", said, clock=dict(clock))
    if clock.get("found") == "rewritten":
        if not isinstance(ahead, (int, float)):
            return None
        return _reason("healthy", "clocks_disagree", f"the server's status was written again {clock['watched_seconds']:g} s"
                       f" into this look, so its server is writing it: this reader's clock is about {abs(ahead):.0f} s"
                       f" {'ahead of' if ahead >= 0 else 'behind'} the server's", clock=dict(clock))
    if clock.get("found") == "not_rechecked" and isinstance(ahead, (int, float)) and ahead < 0:
        return _reason("degraded", "clocks_disagree", f"the server's status was written {-ahead:.0f} s ahead of this"
                       " reader's clock: the clocks disagree by at least that, so whether its server still runs cannot"
                       f" be told from its time, and it was not watched for a new write, as {clock.get('why')}",
                       clock=dict(clock))
    return None


def _same_place(reported: tuple[Any, Any], stored: Any) -> bool:
    """Whether a report's `(attempt, last_step)` names the stored part's: each a whole number (`_whole_attempt`) and
    equal. A bool or a float is never a step or an attempt here, where `==` took `True` and `1.0` for 1 (lane H1)."""
    places = (*reported, *tuple(stored))
    return len(places) == 4 and all(_whole_attempt(value) is not None for value in places) and tuple(reported) == tuple(stored)


def _report_freshness(look: Mapping[str, Any], judged: bool) -> dict[str, Any] | None:
    """The `freshness` block of evidence built from `look`'s report (CLI-10, lane AD1), or None when
    the report covers the newest stored step: `records_newer` beside a report kept while the next
    one is awaited, `nothing_judged` when it judged no step and steps are stored. Read from the
    report and the newest part's name (`look["stored"]`): no part is opened."""
    report, stored = look.get("report") or {}, look.get("stored")
    if not judged:
        return freshness_block(None, stored[1], "nothing_judged") if stored else None
    if look.get("state") == "current" or not stored:
        return None
    if _same_place((report.get("attempt"), report.get("last_step")), stored):
        return None  # e.g. a report torn for a moment, with nothing stored since the last current one
    return freshness_block(report.get("last_step"), stored[1], "records_newer")


def _rows_not_newer(entries: Iterable[Any]) -> dict[str, Any] | None:
    """`{"rows", "late_steps_confirmed"?, "ranks"}` over the rank entries of a status: each rank's
    `rows_not_newer` and `late_steps_confirmed` as written, where each is a count above zero, and
    the ranks with `rows_not_newer`. None when no rank has `rows_not_newer`: a status without the
    key reads as before. A `late_steps_confirmed` without `rows_not_newer` on its rank is not
    read, since every confirmed late step is among those rows."""
    rows = late = 0
    ranks: list[int] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        rank, count = entry.get("rank"), entry.get("rows_not_newer")
        if not (type(rank) is int and rank >= 0) or not _count(count):
            continue
        ranks.append(rank)
        rows += count
        confirmed = entry.get("late_steps_confirmed")
        late += confirmed if _count(confirmed) else 0
    if not ranks:
        return None
    return {"rows": rows, **({"late_steps_confirmed": late} if late else {}), "ranks": sorted(ranks)}


# What the rows not stored as not newer hide from `repeated_steps` (said beside the page's sentence, not in it).
REPEATS_NOT_SEEN = (
    "A step written twice within one attempt is among such rows: the server stored its first row only, so"
    " repeated_steps, judged from the stored rows, does not see the repeat, and it is not told apart from a row sent"
    " again (a sender's replay after a lost acknowledgement or a restart)."
)


def _rows_not_newer_said(found: Mapping[str, Any], *, ranges: bool) -> dict[str, Any]:
    """The `rows_not_newer` block of a `watchdog` block (WAVE_AE_CONTRACT.md, section 6): the
    counts as the status wrote them, the ranks as ranges in the all-ranks view, and the note.

    And `repeated_steps_note` (`REPEATS_NOT_SEEN`, Dec 2, 2026): `repeated_steps` still reads
    `checked`, since a replay from a sender whose acknowledgement was lost makes such rows on a
    healthy run as often as a repeat does, and most of the server's own cases of them are replays;
    an `unavailable` kind would read such a run `degraded`."""
    return {"rows": found["rows"],
            **({"late_steps_confirmed": found["late_steps_confirmed"]} if "late_steps_confirmed" in found else {}),
            **({"rank_ranges": _rank_ranges(found["ranks"], 8)} if ranges else {}),
            "includes_replays": True,
            "note": rows_not_newer_note(found["rows"], found.get("late_steps_confirmed", 0)),
            "repeated_steps_note": REPEATS_NOT_SEEN}


def _dropped_rows_said(status: Mapping[str, Any] | None) -> dict[str, Any]:
    """`{"dropped_rows": ...}` for the all-ranks view's `watchdog` block, or nothing when no rank
    dropped a row, so such a run's block is as before (L22). The rows the server dropped because
    a key of theirs was null (`runs.dropped_rows`, which reads each rank's `dropped_rows` and
    `dropped_row_keys` in the status): the total, by null key, and the ranks that dropped any,
    as ranges (the first 8 and a count of the rest), so the block stays small however many ranks
    there are; the MCP answers give each rank's count. An upper bound: a
    batch sent again after a lost acknowledgement is counted again.

    And `{"refused_batches": ...}` beside it, or nothing when no rank had a batch refused: the
    batches the server refused whole for a key column that was missing or of another type
    (`runs.refused_batches`, lane AB5), with the same ranges. Its own key, never added to the
    rows, and not an upper bound: the server counts a batch sent again once (wave AB's seam).

    And `{"rows_not_newer": ...}` beside them, or nothing when no rank has the key (L30,
    WAVE_AE_CONTRACT.md, section 6): the rows the server did not store because their step was not
    above one it had kept for their attempt, with `late_steps_confirmed` where the status has it,
    the ranks as ranges, and the page's sentence (`rows_not_newer_note`). Never added to the rows
    dropped."""
    from .runs import dropped_rows, refused_batches

    said: dict[str, Any] = {}
    found = dropped_rows(status)
    if found is not None:
        said["dropped_rows"] = {"rows": found["rows"], **({"by_key": found["by_key"]} if found.get("by_key") else {}),
                                "rank_ranges": _rank_ranges((item["rank"] for item in found["ranks"]), 8),
                                "upper_bound": True, "note": found["note"]}
    refused = refused_batches(status)
    if refused is not None:
        said["refused_batches"] = {"batches": refused["batches"], **({"by_key": refused["by_key"]} if refused.get("by_key") else {}),
                                   "rank_ranges": _rank_ranges((item["rank"] for item in refused["ranks"]), 8),
                                   "note": refused["note"]}
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    not_newer = _rows_not_newer(entries) if isinstance(entries, list) else None
    if not_newer is not None:
        said["rows_not_newer"] = _rows_not_newer_said(not_newer, ranges=True)
    return said


def _rank_dropped_rows_said(status: Mapping[str, Any] | None, rank: Any) -> dict[str, Any]:
    """`{"dropped_rows": ...}` for one rank's evidence built from a server report: the rows the
    server dropped from this rank for a null key, from its entry in the status (`runs.dropped_rows`
    over that entry alone), or nothing when it dropped none, so the block is as before. An upper
    bound, as in the all-ranks view (`_dropped_rows_said`). And `{"refused_batches": ...}` beside
    it for the batches the server refused whole from this rank, on the same terms as there, and
    `{"rows_not_newer": ...}` for this rank's rows not stored because their step was not newer
    (WAVE_AE_CONTRACT.md, section 6), without ranges."""
    from .runs import dropped_rows, refused_batches

    entries = status.get("ranks") if isinstance(status, Mapping) else None
    if not isinstance(rank, int) or not isinstance(entries, list):
        return {}
    own = {"ranks": [e for e in entries if isinstance(e, Mapping) and e.get("rank") == rank]}
    said: dict[str, Any] = {}
    found = dropped_rows(own)
    if found is not None:
        said["dropped_rows"] = {"rows": found["rows"], **({"by_key": found["by_key"]} if found.get("by_key") else {}),
                                "upper_bound": True, "note": found["note"]}
    refused = refused_batches(own)
    if refused is not None:
        said["refused_batches"] = {"batches": refused["batches"], **({"by_key": refused["by_key"]} if refused.get("by_key") else {}),
                                   "note": refused["note"]}
    not_newer = _rows_not_newer(own["ranks"])
    if not_newer is not None:
        said["rows_not_newer"] = _rows_not_newer_said(not_newer, ranges=False)
    return said


# The look state the all-ranks view gives a rank whose report is current with its store while
# the server's status shows that the job was started again on it (L6, Nov 19, 2026).
EARLIER_ATTEMPT = "earlier_attempt"
# The look state it gives a rank whose report is current while the server's status says its capture stopped while
# training went on (`_capture_stopped_ranks`): its stored steps are judged and its incidents count, and it is named
# apart (`capture_stopped_ranks`), never called current or clean, as `run_state` and the server count it in
# `ranks_unknown` (Dec 4, 2026).
CAPTURE_STOPPED_LOOK = "capture_stopped"
CAPTURE_STOPPED_WHY = ("its capture stopped while training went on: its incidents on the steps it stored are listed, and nothing"
                       " is judged there since")  # the reason a look gives; `capture_stopped_words` gives the step too
