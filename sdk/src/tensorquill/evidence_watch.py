"""The watchers: `watch`, which writes a rank's (or every rank's) evidence again whenever its sources change,
and `watch_all_ranks`, with what tells a change (`_status_stamp`, `_other_sources_stamp`) and the detectors'
states kept between looks (`_Incremental`, `_INCREMENTAL_WATCH`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_records`, `evidence_liveness`, `evidence_thresholds`, `evidence_checks`, `evidence_status`,
`evidence_rank`, `evidence_all_ranks`. It must not import `evidence`, nor a module after it in the order
`evidence.py`'s docstring gives.
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Mapping

from .identity import MalformedRecordError
from .sink import is_records_path, read_end_marker
from . import evidence_common as _ev_common
from . import evidence_records as _ev_records
from . import evidence_liveness as _ev_liveness
from . import evidence_thresholds as _ev_thresholds
from . import evidence_checks as _ev_checks
from . import evidence_status as _ev_status
from . import evidence_rank as _ev_rank
from . import evidence_all_ranks as _ev_all_ranks


def _status_stamp(status: Mapping[str, Any] | None, status_age: float | None) -> Any:
    """What of the status is news to a watcher. A status `read_watchdog` passed whose summary is absent, or whose ranks
    hold an entry that is not an object, is stamped from what it holds; it is never raised on."""
    ranks = [r for r in status.get("ranks") or () if isinstance(r, Mapping)] if status else []
    return status and (
        status.get("summary"),
        tuple(_ev_liveness._missing_listed(status)) + _omitted_stamp(status),
        json.dumps(status.get("pauses", {}), sort_keys=True),
        status.get("recommended_silent_seconds"),
        tuple(
            (r.get("rank"), r.get("state"), r.get("last_step"), r.get("severity"), r.get("phase"),
             r.get("attempt"), r.get("attempt_without_steps"))
            for r in ranks
        ),
        status_age is not None,
        tuple((r.get("rank"), _ev_liveness.stack_signature(r)) for r in ranks if r.get("stack")),
        tuple(json.dumps(status.get(name), default=str) for name in _STATUS_SHOWN),
        _not_stored_stamp(status),
    )


_STATUS_SHOWN = ("world_size", "silent_floor_seconds", "critical_seconds")

_RANK_SAID = ("dropped_rows", "dropped_row_keys", "refused_batches", "refused_batch_keys", "rows_not_newer",
              "late_steps_confirmed")


def _not_stored_stamp(status: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """What each rank's entry in a status says of rows the server did not store (dropped for a null
    key, batches refused, rows not newer) and of a capture stop, for the watchers' stamps: these reach
    the evidence (`watchdog.dropped_rows` and the like, `capture_stopped`) and are news at once, also
    inside the wait for a lagging report. A stop is stamped by its reason and step as every reader
    takes them (`capture_stopped_in`), not by the entry itself, whose `seconds` grows at every write
    of the status. Nothing for a status whose ranks say none of them, so a heartbeat, which moves only
    the status's clocks, stays quiet."""
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    said: list[Any] = []
    for entry in entries if isinstance(entries, list) else ():
        if isinstance(entry, Mapping) and any(name in entry for name in _RANK_SAID):
            said.append((json.dumps(entry.get("rank"), default=str),
                         json.dumps({name: entry[name] for name in _RANK_SAID if name in entry}, sort_keys=True,
                                    default=str)))
    if stopped := _ev_status.capture_stopped_in(status):
        said.append(("capture_stopped", json.dumps(stopped, sort_keys=True, default=str)))
    return tuple(said)


def _omitted_stamp(status: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """The count of missing ranks a status does not list, for the watcher's stamps: nothing for a
    status with no count, so its stamp is as before."""
    omitted = _ev_liveness._missing_omitted(status)
    return (("omitted", omitted),) if omitted else ()


def _grace_alert_key(status: Mapping[str, Any] | None, status_age: float | None, other_stamp: Any) -> Any:
    """Status/external-source changes that should surface immediately during `--report-grace`:
    stalls, silent/missing ranks, stopped/stale server status, TrainCheck/FR updates, and a rank's
    rows not stored or capture stop (`_not_stored_stamp`), while ignoring routine `last_step` bumps
    on a healthy status."""
    incidents = (
        status["incidents"]
        if status and isinstance(status.get("incidents"), list)
        else (_ev_liveness.detect_watchdog_incidents(status) if status else [])
    )
    summary = status.get("summary") if status and status.get("summary") in ("stalled", "degraded", "server_stopped") else None
    return (
        summary,
        tuple(_ev_liveness._missing_listed(status)) + _omitted_stamp(status) if status else (),
        json.dumps(incidents, sort_keys=True),
        status_age is not None,
        other_stamp,
        _not_stored_stamp(status),
    )


def _stat_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _other_sources_stamp(
    *,
    traincheck: str | Path | None,
    flight_recorder: str | Path | None,
    flight_recorder_prefix: str | None,
) -> tuple[Any, Any]:
    """Lightweight stat signature for TrainCheck and Flight Recorder inputs."""
    tc_key: Any = None
    if traincheck is not None:
        path = Path(traincheck)
        if path.is_dir():
            files = sorted([*path.glob("violations_summary.json"), *path.glob("*/violations_summary.json")])
            tc_key = ("dir", tuple((str(f), _stat_key(f)) for f in files))
        elif path.is_file():
            tc_key = ("file", _stat_key(path))
        else:
            tc_key = ("missing",)
    fr_key: Any = None
    if flight_recorder is not None:
        directory = Path(flight_recorder)
        if directory.is_dir():
            try:
                files = sorted(
                    p for p in directory.rglob("*")
                    if p.is_file() and (flight_recorder_prefix is None or flight_recorder_prefix in p.name)
                )
                fr_key = ("dir", tuple((str(p.relative_to(directory)), _stat_key(p)) for p in files))
            except OSError:
                fr_key = ("error",)
        else:
            fr_key = ("missing",)
    return (tc_key, fr_key)


_INCREMENTAL_WATCH = True


def check_interval(interval: Any) -> None:
    """Raise `ValueError` unless `interval` is a number of seconds a watcher can wait between looks: finite and not
    below 0. Said before the first look, where a negative or infinite one was raised by `time.sleep` after it, and a
    NaN one too. 0 is taken: the looks follow one another without a pause."""
    number = isinstance(interval, (int, float)) and not isinstance(interval, bool)
    if not number or not math.isfinite(interval) or interval < 0:
        raise ValueError(f"interval must be a finite number of seconds, 0 or more, not {interval!r}")


def watch(
    source: str | Path,
    output: str | Path | None = None,
    *,
    interval: float = 2.0,
    rank: int | str | None = None,
    default_rank: int | None = None,
    polls: int | None = None,
    on_update: Any = None,
    server_reports: bool = True,
    report_grace: float = _ev_status.REPORT_GRACE_SECONDS,
    compact_window: int | None = None,
    trigger: Any = None,
    **build_options: Any,
) -> Path | None:
    """Keep the evidence file up to date while a run is going, until interrupted.

    `rank="all"` is the all-ranks view of a run folder: one evidence file for every
    `rank=<n>` folder in it, or for every rank of the run written to last in a folder of
    records files every rank writes to, in a shape of its own (see `watch_all_ranks`).

    `source` is a `.jsonl` file a job is writing, or a directory `tensorquill-server` is
    writing Parquet parts into. Every `interval` seconds it is looked at again and, when
    something changed, the evidence file is replaced by rename. `polls` stops after that
    many looks, for scripts and tests; `on_update(evidence, path)` is called after each
    write. Returns the evidence path, or None if nothing was ever written.

    What counts as a change (Dec 11, 2026): a report is told from another by any byte of its text
    (`read_server_report`'s `revision`), so a report whose thresholds or incidents changed at the same
    last step is written; the status by what `_status_stamp` takes of it, which includes each rank's
    rows not stored (`dropped_rows`, `refused_batches`, `rows_not_newer`) and its capture stop by reason
    and step, and leaves out its clocks, so a heartbeat writes nothing; a local file by its records and
    by the lines left out, so a line that is not JSON appended alone is counted in the file at once.

    For a rank's folder in a server's store, the incidents are taken from the report the
    server keeps there (`incidents.json`) and from its status, and no part is read, as long
    as `read_server_report` calls that report current. The evidence then has no per-step
    `samples`. When the report is missing or unusable, or has not caught up with the stored
    parts `report_grace` seconds after it was last current, the parts are read and the
    detectors run here, as they do for a `.jsonl` file, at every change (only the new records
    for the costliest detectors, as said below). While waiting for a report inside `report_grace`, status updates and
    external sources (`flight_recorder`, `traincheck`) still trigger fresh writes from the
    last current report. `default_rank`, when set alongside `rank=None`, locks onto that
    rank if a watched run directory ends up holding more than one `rank=*` folder.
    `evidence["detection"]` says which happened and why. `server_reports=False` always
    works the incidents out here.

    Inside the wait, the last current report is shown as it is and its state is not made unknown
    for the wait, as the all-ranks watcher shows it; the steps stored since are said beside it,
    `freshness` with `why: "records_newer"` (CLI-10, lane AD1; see `freshness_block`). A report
    that lists other thresholds than the last current one ends the wait at once
    (`thresholds_changed`): that result is not carried over, and the parts are judged here.
    When the report covers the newest stored step there is no `freshness` key.

    When the detectors run here, a `RankJudge` keeps every rule's state between looks and is fed
    only the records that are new, as long as every record judged before is still judged, in its
    place, with the same options, and the judge can judge the new ones forward; otherwise every record
    is judged again (`_Incremental`; lane AD11, then lane 1 of the one-engine work). The evidence is
    the same either way. Since Dec 11, 2026 the records judged before are known by a cursor into the
    watcher's `_Tail` (the tail, its restart count and how many of its records were fed,
    `_Incremental.judge_tail`), not by comparing them, and the ranks and the newest attempt are kept by
    the tail as it reads: a look after an ordinary append copies, compares and walks none of the
    records judged before. A watcher given `attempt_order` (whose records are put in that order before
    they are judged) keeps comparing them, as `_Incremental.judge` does. Since lane 1 a late row of an attempt a later one replaced is judged again
    in full, where the base fed it to the states as a row that counted for nothing: about 0.73 s at
    the 650 records of the Granite capture (measured by the reviewer of lane 1, Nov 30, 2026). The `samples` handed to `on_update` are the ones kept for the next look: read
    them, do not change them in place.

    A `.jsonl` file cut short, replaced or rewritten under the watcher is read again from the start,
    and so is a store whose parts read have changed or are gone (`_Tail`); a rewrite in place of the
    same length is seen by the file's modification time. The limit: a rewrite in place that keeps
    the same file, at least the same length, the same first and last 4 KiB of what was read and the
    same modification time is not detected, and the watcher goes on from its offset. A file cut to empty still
    writes nothing: the last evidence file is left as it was until the file holds a record again.

    The thresholds (`overload_threshold`, `drift_tolerance`, `starve_window`,
    `starve_ratio`, `update_window`, `below_precision`) are the caller's only when given. For a server's store, one left
    out is the server's: its report is taken with what it applied, and when the detectors have
    to run here they run with those values too, so the incidents do not move with who judged
    them. One given here that differs from the server's makes its report `other_thresholds`,
    and the detectors run here with it. `evidence["detection"]["thresholds"]` lists the five
    that were applied. For a `.jsonl` file one left out is `build_evidence`'s default.

    `compact_window` writes the compact file instead of the full one (`compact.compact_evidence`,
    that many recorded steps each side of a MoE incident), as `<name>.compact.json` unless
    `output` names the file; `on_update` still gets the full evidence.
    `trigger` (a `trigger.Trigger`) fires once for each new incident: it is told of every look
    and handed each evidence written, and never raises into the watcher.

    A record whose identity is not valid (`MalformedRecordError`) at the first look is raised and nothing is
    written, as `build_evidence` refuses the file. Met by a later look, once an evidence file was written (Dec 4,
    2026): the records before it are judged, the evidence file is replaced by one whose `not_checked` holds a
    `records` entry with the refusal's words (`_unread_entry`: every kind judged from a rank's records
    `unavailable`, the run `degraded`), `on_update` and `trigger` are handed it, and the error is then raised, so the
    watcher ends as a single look does. Before, the earlier evidence file was left, reading as it did.
    """
    unknown = [name for name in build_options if name not in _ev_rank._BUILD_OPTIONS]
    if unknown:
        raise TypeError(f"watch() got an unexpected keyword argument {unknown[0]!r}")
    _ev_thresholds.check_thresholds(**{name: build_options[name] for name in _ev_thresholds.THRESHOLD_NAMES if name in build_options})
    check_interval(interval)
    if isinstance(rank, str):
        if rank != _ev_common.ALL_RANKS:
            raise ValueError(f"rank must be a rank number or {_ev_common.ALL_RANKS!r}, not {rank!r}")
        return watch_all_ranks(
            source, output, interval=interval, polls=polls, on_update=on_update,
            server_reports=server_reports, report_grace=report_grace, compact_window=compact_window,
            trigger=trigger, **build_options,
        )
    source = Path(source)
    picked_rank = rank
    tail = _ev_records._Tail(source, picked_rank)
    memo = _Incremental() if _INCREMENTAL_WATCH else None
    written: Path | None = None
    done = 0
    status_file = build_options.pop("watchdog", None)
    status_file = Path(status_file) if isinstance(status_file, (str, Path)) else _ev_status._watchdog_beside(source)
    thresholds = _ev_thresholds._given_thresholds(build_options)
    for name in _ev_thresholds.THRESHOLD_NAMES:
        build_options.pop(name, None)
    adopted: dict[str, Any] = {}
    other_sources = {
        name: build_options.get(name) for name in ("traincheck", "flight_recorder", "flight_recorder_prefix")
    }
    folder: Path | None = None
    waiting_since: float | None = None
    was_current = False
    last_current_report: dict[str, Any] | None = None
    last_current_revision: str | None = None
    emitted: Any = None
    emitted_grace: Any = None
    status_clock = _ev_status._StatusAgeTracker()
    others_seen: set[int] = set()
    told_absent: list[int] | None = None
    def run_looks() -> None:
        nonlocal done, picked_rank, others_seen, emitted, emitted_grace, tail, memo, folder, waiting_since, was_current
        nonlocal last_current_report, last_current_revision, adopted, told_absent, written
        while polls is None or done < polls:
            if done:
                time.sleep(interval)
            done += 1
            if trigger is not None:
                trigger.tick()
            status = ((_ev_status.read_status_once(status_file) if polls == 1 else _ev_status.read_watchdog(status_file))
                      if status_file is not None else None)
            status_age = status_clock.check(status)
            stamp = _status_stamp(status, status_age)
            other_stamp = _other_sources_stamp(**other_sources)

            dirs = _ev_records._rank_dirs(source) if picked_rank is None else None
            if picked_rank is None and default_rank is not None and dirs is not None:
                world_size = status.get("world_size") if status else None
                if len(dirs) > 1 or (dirs and isinstance(world_size, int) and world_size > 1):
                    picked_rank = default_rank
                    others_seen = {n for d in dirs if (n := _ev_records.rank_number(d.name)) is not None}
                    others_seen |= tail.ranks_read
                    if tail.ranks_read - {picked_rank}:
                        emitted = None
                        emitted_grace = None
                        tail = _ev_records._Tail(source, picked_rank)
                        memo = _Incremental() if _INCREMENTAL_WATCH else None
                    else:
                        tail.rank = picked_rank
                    dirs = None
            new_folder = _ev_records._rank_folder(source, picked_rank, dirs) if server_reports else None
            if new_folder != folder:
                if folder is not None and picked_rank is not None:
                    emitted = None
                    emitted_grace = None
                waiting_since, was_current, last_current_report = None, False, None
                adopted = {}
            folder = new_folder

            look: dict[str, Any] | None = None
            report_look: dict[str, Any] | None = None
            refused: MalformedRecordError | None = None
            in_grace = False
            if folder is not None:
                look = _ev_status.read_server_report(folder, **thresholds)
                if look["state"] in ("current", "behind", "other_thresholds"):
                    adopted = {n: v for n, v in _ev_thresholds.applied_thresholds(look["report"]).items() if n not in thresholds}
                if look["state"] == "current":
                    waiting_since, was_current = None, True
                    last_current_report, last_current_revision = look["report"], look.get("revision")
                    report_look = look
                elif look["state"] in ("missing", "behind", "unreadable") and was_current and last_current_report is not None:
                    waiting_since = time.monotonic() if waiting_since is None else waiting_since
                    if time.monotonic() - waiting_since < report_grace:
                        if _ev_thresholds._thresholds_moved(look, last_current_report):
                            pass
                        else:
                            in_grace = True
                            report_look = {**look, "report": last_current_report, "revision": last_current_revision}
                    elif look["state"] == "behind":
                        look["state"] = "stale"
            grace_key = _grace_alert_key(status, status_age, other_stamp)
            if report_look is not None:
                report = report_look["report"]
                seen = (
                    "server",
                    report_look["state"],
                    report["attempt"],
                    report.get("last_step"),
                    report.get("steps"),
                    report.get("rebuilds"),
                    report_look.get("revision"),
                    stamp,
                    other_stamp,
                )
                if seen == emitted or (in_grace and grace_key == emitted_grace):
                    continue
                evidence = _ev_status._report_evidence(folder, report_look, status, **other_sources)
                run_id = str(report.get("run_id") or source.name)
                path = Path(output) if output else Path(f"{run_id}.evidence.json")
            else:
                try:
                    grown = tail.poll()
                    if picked_rank is None and default_rank is not None:
                        ranks_seen = set(tail.ranks_read)
                        if len(ranks_seen) > 1:
                            picked_rank = default_rank
                            others_seen |= ranks_seen
                            tail = _ev_records._Tail(source, picked_rank)
                            memo = _Incremental() if _INCREMENTAL_WATCH else None
                            grown = tail.poll()
                            folder = _ev_records._rank_folder(source, picked_rank) if server_reports else None
                            emitted = None
                            emitted_grace = None
                            waiting_since, was_current, last_current_report = None, False, None
                            adopted = {}
                except MalformedRecordError as error:
                    if written is None:
                        raise
                    refused, grown = error, True
                ended = read_end_marker(source) if is_records_path(source) else None
                seen = ("python", look and look["state"], look and look.get("revision"), stamp, other_stamp,
                        ended and ended["state"], json.dumps(adopted, sort_keys=True, default=str), tail.left_out)
                if not tail.records and refused is None:
                    present = sorted(others_seen - {picked_rank})
                    if rank is None and picked_rank is not None and present and present != told_absent:
                        told_absent = present
                        warnings.warn(
                            f"rank {picked_rank} has no records here yet, and ranks {_ev_common._rank_ranges(present, 8)} do: no"
                            f" evidence is written until rank {picked_rank} has a step. Choose another with rank=N"
                            f" (--rank N), or every rank with rank='all' (--rank all)",
                            RuntimeWarning, stacklevel=2,
                        )
                    continue
                if not grown and seen == emitted:
                    continue
                here = {**adopted, **thresholds}
                judge = (memo.judge_tail(tail, {**_ev_thresholds.THRESHOLD_DEFAULTS, **here})
                         if memo is not None and not build_options.get("attempt_order") else None)
                evidence = _ev_rank._build_evidence(
                    tail.records if judge is None else [], memo if judge is None else None, identity_checked=True,
                    judge=judge,
                    **{"run_manifest": source, "records_file": source, **build_options, **here,
                       **({"watchdog": status_file} if status_file else {})},
                    unread_from=_ev_checks._unread_entry(refused) if refused is not None else None,
                )
                if look is not None:
                    evidence["detection"] = {**_ev_status._detection(look, "python", picked_rank),
                                             "thresholds": {**_ev_thresholds.THRESHOLD_DEFAULTS, **here}}
                if tail.left_out:
                    evidence["lines_left_out"] = tail.left_out
                path = Path(output) if output else _ev_records.default_evidence_path(source, tail.records)
            if status_age is not None and "watchdog" in evidence:
                evidence["watchdog"]["not_written_for_seconds"] = round(status_age, 1)
            if (clock := _ev_status._status_clock(status)) is not None and "watchdog" in evidence:
                evidence["watchdog"]["status_clock"] = dict(clock)
            judged = bool(report_look["report"].get("steps")) if report_look is not None else bool(tail.records)
            attempt = (_ev_records._whole_attempt(report_look["report"].get("attempt")) if report_look is not None
                       else tail.newest_attempt())
            if report_look is not None and (block := _ev_status._report_freshness(report_look, judged)) is not None:
                evidence["freshness"] = block
            evidence["run_state"] = _ev_status._per_rank_run_state(evidence, status, status_age, steps_judged=judged, attempt=attempt,
                                                        report_awaited=in_grace)
            emitted = seen
            emitted_grace = grace_key
            samples_text = None
            if report_look is None and compact_window is None and memo is not None:
                samples_text = memo.samples_text(evidence)
            written = _ev_records._write_output(evidence, path, output is not None, compact_window, samples_text)
            if on_update is not None:
                on_update(evidence, written)
            if trigger is not None:
                own = (_ev_records._own_rank(folder) if report_look is not None
                       else min(tail.ranks_read) if tail.ranks_read else picked_rank or 0)
                trigger.look(evidence, written, rank=own)
            if report_look is None and refused is not None:
                raise refused
    try:
        run_looks()
    except KeyboardInterrupt:
        pass
    return written


def watch_all_ranks(
    source: str | Path,
    output: str | Path | None = None,
    *,
    interval: float = 2.0,
    polls: int | None = None,
    on_update: Any = None,
    server_reports: bool = True,
    report_grace: float = _ev_status.REPORT_GRACE_SECONDS,
    compact_window: int | None = None,
    trigger: Any = None,
    **build_options: Any,
) -> Path | None:
    """Keep one evidence file for every rank of a run up to date: `watch(run_folder, rank="all")`.

    `source` is a run folder in a server's store (`runs/<run_id>`, holding `rank=<n>` folders).
    Each look reads, for every rank, its `incidents.json` and the name of its newest part, and
    the run's `watchdog.json`: nothing else, so a look of 64 ranks stays cheap, and no part is
    opened and no detector run here, in any state. The file is replaced by rename, and only
    when something changed: a rank's report (any byte of it, by its `revision`; since Dec 11, 2026, before
    which only its attempt, last step, steps and rebuilds counted), a rank's state, the ranks present, or
    the status (`_status_stamp`: not its clocks, so a heartbeat writes nothing). A rank whose report was current and is then behind,
    missing or unreadable is waited for `report_grace` seconds from that moment, as one rank's
    watcher waits, and reads as its last current report meanwhile; behind for longer, it is
    `stale`. The evidence is `{"view": "all_ranks", ...}`, not
    the per-rank evidence: see `_all_ranks_evidence` and the README for its keys.

    A rank's incidents count only while its report is current (`read_server_report`); a rank
    that is behind, stale, missing, unreadable, unusable, on other thresholds or has nothing
    stored is `unknown`, with its state and why, and is never listed among the ranks with no
    incidents. So is a rank whose report is current while the server's status shows the job
    started again on it (`earlier_attempt`: marked `attempt_without_steps`, or at another
    attempt than its report's; L6). Rank folders may appear or disappear between looks. `server_reports=False`
    (`--recompute`) is refused, because it asks for the detectors to run here, a rank at a
    time and for the whole run each time; use `rank=<n>` for that. Each rank's report is taken
    with the thresholds its server applied, which the evidence lists (`thresholds`); any of the
    thresholds given here (`overload_threshold`, `drift_tolerance`, `starve_window`, `starve_ratio`,
    `update_window`, `below_precision`) must be the one a rank's server applied, or that rank is `other_thresholds`.
    `flight_recorder` and `traincheck` are read once for the run and their incidents are run-level.
    A rank inside its wait reads as its last current report, with the steps stored since on its
    entry (`freshness`, `records_newer`), and the view has a `freshness` block of its own in three
    cases: a rank inside its wait (`records_newer`), a rank judged under thresholds not in force
    (`thresholds_changed`: its server lists other thresholds than in its last current report, so it
    is not judged until current again, or the rank is `other_thresholds`), or no rank judged while
    steps are stored (`nothing_judged`) (CLI-10, lane AD1; `_all_ranks_freshness`). A rank that is
    `behind` on a first look, `stale`, `missing` or otherwise unjudged beside judged ranks gets no
    block: it is unknown by its state, so the block's absence does not mean every rank's judgment
    covers its store.
    Every rank's incidents come from its report, which the judge made (`python -m tensorquill serve`), and no
    detector runs here. Returns the evidence path, or None if nothing was written.
    """
    if _ev_all_ranks._records_run(Path(source)) is not None:
        _ev_all_ranks._records_options({**build_options, **({"recompute": True} if not server_reports else {})})
        check_interval(interval)
        return _watch_records(Path(source), output, interval=interval, polls=polls, on_update=on_update,
                              compact_window=compact_window, trigger=trigger)
    source = _ev_all_ranks._all_ranks_source(source)
    if not server_reports:
        raise ValueError(
            "rank='all' cannot recompute: that would read the parts and run the detectors for every rank, one after"
            " another, on every change (about 8 s a rank at 10,000 steps); recompute one rank with rank=<n>"
        )
    status_file = _ev_all_ranks._all_ranks_status_file(source, build_options.pop("watchdog", None))
    _ev_thresholds.check_thresholds(**{name: build_options[name] for name in _ev_thresholds.THRESHOLD_NAMES if name in build_options})
    check_interval(interval)
    thresholds = _ev_thresholds._given_thresholds(build_options)
    other_sources = {
        name: build_options.get(name) for name in ("traincheck", "flight_recorder", "flight_recorder_prefix")
    }
    memory: dict[int, _ev_all_ranks._RankMemory] = {}
    status_clock = _ev_status._StatusAgeTracker()
    emitted: Any = None
    written: Path | None = None
    done = 0
    def run_looks() -> None:
        nonlocal done, emitted, written
        while polls is None or done < polls:
            if done:
                time.sleep(interval)
            done += 1
            if trigger is not None:
                trigger.tick()
            status = _ev_status.read_status_once(status_file) if polls == 1 else _ev_status.read_watchdog(status_file)
            status_age = status_clock.check(status)
            stamp = (_status_stamp(status, status_age), _other_sources_stamp(**other_sources))
            if isinstance(status, Mapping) and "replica" in status:
                stamp = (*stamp, json.dumps(status["replica"], sort_keys=True, default=str))
            if dropped := _ev_status._dropped_rows_said(status):
                stamp = (*stamp, json.dumps(dropped, sort_keys=True))
            folders, looks, keys = _ev_all_ranks._look_at_ranks(source, status, memory, thresholds, report_grace)
            if not looks and status is None:
                continue
            seen = (keys, stamp)
            if seen == emitted:
                continue
            evidence = _ev_all_ranks._all_ranks_whole(source, folders, looks, status, status_age, other_sources)
            path = Path(output) if output else Path(f"{evidence['run_id']}.all-ranks.evidence.json")
            emitted = seen
            written = _ev_records._write_output(evidence, path, output is not None, compact_window)
            if on_update is not None:
                on_update(evidence, written)
            if trigger is not None:
                trigger.look(evidence, written)
    try:
        run_looks()
    except KeyboardInterrupt:
        pass
    return written


def _folder_stamp(folder: Path) -> list[tuple[str, int, int]] | None:
    try:
        with os.scandir(folder) as entries:
            found = []
            for entry in entries:
                try:
                    if entry.is_file():
                        stat = entry.stat()
                        found.append((entry.name, stat.st_size, stat.st_mtime_ns))
                except OSError:
                    found.append((entry.name, -1, -1))
            return sorted(found)
    except OSError:
        return None


def _watch_records(source: Path, output: str | Path | None, *, interval: float, polls: int | None, on_update: Any,
                   compact_window: int | None, trigger: Any) -> Path | None:
    """`watch_all_ranks` for a folder of records files (`_records_view`). Each look lists the folder's
    files; when one was added, grew or was changed (its size or modification time), or a rank's file could not be read
    at the last look, every rank is judged again from all its records, and the evidence file is replaced only when the
    view changed (its time of writing aside). A look costs what `compare` costs on the run, in proportion to its
    length, so the interval should be seconds, not less."""
    written: Path | None = None
    done = 0
    seen: Any = None
    emitted: str | None = None
    again = True

    def run_looks() -> None:
        nonlocal done, written, seen, emitted, again
        while polls is None or done < polls:
            if done:
                time.sleep(interval)
            done += 1
            if trigger is not None:
                trigger.tick()
            stamp = _folder_stamp(source)
            if stamp is not None and stamp == seen and not again:
                continue
            evidence = _ev_all_ranks._records_view(source)
            if evidence is None:
                continue
            seen, again = stamp, "not_read" in evidence["ranks_by_state"]
            key = json.dumps({k: v for k, v in evidence.items() if k != "written_at_ms"}, sort_keys=True, default=str)
            if key == emitted:
                continue
            emitted = key
            path = Path(output) if output else Path(f"{evidence['run_id']}.all-ranks.evidence.json")
            written = _ev_records._write_output(evidence, path, output is not None, compact_window)
            if on_update is not None:
                on_update(evidence, written)
            if trigger is not None:
                trigger.look(evidence, written)

    try:
        run_looks()
    except KeyboardInterrupt:
        pass
    return written


def _same_record(kept: Mapping[str, Any], given: Mapping[str, Any]) -> bool:
    """Whether `given` is the record `kept` was: the same keys in the same order, each value the same
    object. `build_evidence` copies each record it is handed (`load_records`), so the copies of one
    record of a watcher's `_Tail` share every value; a record read again from a file shares none."""
    return kept is given or (list(kept) == list(given) and all(kept[key] is given[key] for key in kept))


class _Incremental:
    """A watcher's `RankJudge`, kept between its looks (lane AD11, OPEN_BUGS section 9: `--watch` judged
    the whole run again at every look, 8.1 s at 10,000 steps).

    `judge` is handed a look's records as `build_evidence` reads them (every attempt, in the order
    they were written). When the records handed at the last look are the first records of this one,
    each the same record, and the options are the same, only the records after them are fed to the
    judge kept; otherwise, or when the judge answers `"start_over"` (see `RankJudge`), a new judge
    is fed every record in one feed. `path` says which, and why: `("incremental", new records)`
    or `("full", why)`, where `why` is

    - "first look";
    - "thresholds or a whole-run fact changed": another option (the six thresholds), or a record that
      changes a whole-run fact the judge read (a new router or a larger one, the first record that
      clips);
    - "records judged before changed": a file that was cut short, replaced or rewritten and read
      again from the start (`_Tail` says which rewrite it does not detect);
    - the judge's own reason for `"start_over"` (`RankJudge.why`): a row of an attempt that is
      not the newest, a row at or before a step judged, a step that is not a whole number.

    For `judge`, the records handed at the last look are kept here for that comparison; the judge keeps
    no whole record. The watcher calls `judge_tail` instead, which keeps none and compares none. Each look's `samples` is a new list of the samples the judge keeps,
    which readers must not change in place.
    """

    def __init__(self) -> None:
        self.key: Any = None
        self.records: list[Mapping[str, Any]] = []
        self.tail: Any = None
        self.restarts = 0
        self.consumed = 0
        self.path: tuple[str, Any] = ("full", "first look")
        self.texts: list[str] = []
        self.current: _ev_rank.RankJudge | None = None

    def judge_tail(self, tail: _ev_records._Tail, options: Mapping[str, Any]) -> "RankJudge":
        """The judge of `tail.records` with `options` (the six detector options, every one given), for
        `watch`: `judge`'s rule, with the records judged before told by a cursor rather than compared.

        The cursor is the tail itself, its `restarts` and how many of its records the judge was fed. While
        the tail is the same, has not been read again from the start and holds at least those records,
        the records after them are the new ones, and only they are handed to the judge kept
        (`RankJudge.feed`, which copies each and checks its rank and run against the ones fed before):
        no record judged before is copied, compared or read. Otherwise, or with other options, a judge
        stopped by an error, or a judge that answers "start_over", a new judge is fed every record of the
        tail, and `path` says why in `judge`'s words. An error out of a feed is raised; the judge it
        stopped is kept, so the next look judges every record again.

        Measured on an Apple M1 Pro (16 GB, Python 3.12, shared with other work), Dec 11, 2026, a watcher
        over a `.jsonl` file of 1,000, 10,000 and 50,000 records with one record appended a look (median of
        nine looks, from the change to `on_update`). Records of a step number and a loss: 2.19, 15.36 and
        87.90 ms before, every record copied and compared (1,009, 10,009 and 50,009 of each, counted in a
        separate run), and 0.86, 0.70 and 0.80 ms after, with the one new record fed and no other copied,
        compared or walked; with the command line's default rank 2.18, 15.97 and 93.08 ms before and 0.72,
        0.68 and 0.73 after. Records of two MoE routers with gradients and activations (the MoE samples are
        written into the file): 4.02, 34.78 and 165.36 ms before and 1.08, 6.23 and 32.39 ms after. The limit
        is that what remains still grows with the run where the evidence does: the file's samples are joined
        and written at every look (0.39, 3.45 and 20.87 ms of those looks) and the judge's samples list is
        copied into each evidence (`RankJudge._ruled`)."""
        key = repr(sorted(options.items()))
        records = tail.records
        why = None
        if self.current is None:
            why = "first look"
        elif self.current._error is not None:
            why = "the judge stopped at an error"
        elif key != self.key:
            why = "thresholds or a whole-run fact changed"
        elif tail is not self.tail or tail.restarts != self.restarts or len(records) < self.consumed:
            why = "records judged before changed"
        if why is None:
            assert self.current is not None
            new = records[self.consumed:]
            if self.current.feed(new) == "ok":
                self.path = ("incremental", len(new))
            else:
                why = self.current.why
                if why == "a whole-run fact changed":
                    why = "thresholds or a whole-run fact changed"
        if why is not None:
            self.current = _ev_rank.RankJudge(**options)
            self.texts = []
            self.current.feed(records)
            self.path = ("full", why)
        self.key, self.records = key, []
        self.tail, self.restarts, self.consumed = tail, tail.restarts, len(records)
        return self.current

    def judge(self, records: list[dict[str, Any]], options: Mapping[str, Any]) -> "RankJudge":
        key = repr(sorted(options.items()))
        kept = self.records
        why = None
        if self.current is None:
            why = "first look"
        elif self.current._error is not None:
            why = "the judge stopped at an error"
        elif key != self.key:
            why = "thresholds or a whole-run fact changed"
        elif len(records) < len(kept) or not all(map(_same_record, kept, records)):
            why = "records judged before changed"
        if why is None:
            new = records[len(kept):]
            assert self.current is not None
            if self.current._take(new) == "ok":
                self.path = ("incremental", len(new))
            else:
                why = self.current.why
                if why == "a whole-run fact changed":
                    why = "thresholds or a whole-run fact changed"
        if why is not None:
            self.current = _ev_rank.RankJudge(**options)
            self.current._take(records)
            self.texts = []
            self.path = ("full", why)
        self.key = key
        self.records = list(records)
        self.tail = None
        assert self.current is not None
        return self.current

    def samples_text(self, evidence: Mapping[str, Any]) -> str | None:
        """The JSON text of `evidence["samples"]` as `write_evidence` writes it, when that is the list
        the judge gave last and none of it was replaced; each sample's text is made once. None
        otherwise, and the writer makes it all."""
        samples = evidence.get("samples")
        if (samples is None or self.current is None or samples is not self.current.handed
                or len(self.texts) > len(samples)):
            return None
        for sample in samples[len(self.texts):]:
            self.texts.append(_ev_records._json_text(sample))
        return "[" + ",".join(self.texts) + "]"
