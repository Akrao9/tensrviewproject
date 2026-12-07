"""What the server's progress status and other sources say of a run's liveness: where a stopped rank's main
thread was (`stuck_at`) and the stopped ranks' stacks grouped (`group_stopped_stacks`), the status's incidents
(`detect_watchdog_incidents`, `_progress_incidents`), the words for a capture that stopped at a step, and what
TrainCheck's results and PyTorch's Flight Recorder dumps show (`_check_other_sources`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .identity import MAX_EXPECTED_RANKS
from .evidence_system import _number as _finite
from .evidence_common import _rank_order, _rank_ranges
from .evidence_kinds import with_classes


def _library_file(name: str) -> bool:
    return "site-packages" in name or "dist-packages" in name or "/lib/python" in name or name.startswith("<")


def stuck_at(rank: Mapping[str, Any]) -> dict[str, Any] | None:
    """Where a stopped rank's main thread was at its last heartbeat, from the stack its process
    sent (see `Heartbeat`): the innermost frame, the nearest frame that is not a library's
    (`caller`), for how long the stack had not changed, and whether the call was reached
    through one of TensorQuill's own functions (`in_tensorquill`). None when the rank sent no stack. It is where Python was; a call into
    C or CUDA shows as the Python line that made it."""
    stack = rank.get("stack")
    threads = stack.get("threads") if isinstance(stack, Mapping) else None
    if not isinstance(threads, list):
        return None
    frames = next((t.get("frames") for t in threads if isinstance(t, Mapping) and t.get("main") is True), None)
    if not isinstance(frames, list):
        return None
    frames = [f for f in frames if isinstance(f, Mapping) and isinstance(f.get("file"), str)]
    if not frames:
        return None

    def brief(frame: Mapping[str, Any]) -> dict[str, Any]:
        name = frame.get("function")
        return {"function": name if isinstance(name, str) else "?", "file": frame["file"], "line": frame.get("line")}

    place: dict[str, Any] = {"rank": rank.get("rank"), **brief(frames[0])}
    own = next((f for f in frames if f.get("own") is True), None)
    caller = next((f for f in frames[1:] if not _library_file(f["file"]) and f.get("own") is not True), None)
    if caller is not None:
        place["caller"] = brief(caller)
    if own is not None:
        place["in_tensorquill"] = brief(own)
    for key in ("unchanged_seconds", "still_seconds"):
        if isinstance(stack.get(key), (int, float)) and not isinstance(stack[key], bool):
            place[key] = stack[key]
    return place


# Grouping the stopped ranks' stacks (the all-ranks view's `stopped_stacks`).
#
# What "the same stack" means: the main thread's frames, every frame the heartbeat kept (at most
# `flight.STACK_FRAMES`, innermost first), compared frame by frame on
#   - the function name;
#   - the file, as the path after the last `site-packages/` or `dist-packages/`, else its base
#     name: ranks on other hosts may have other install prefixes and checkout folders, and the
#     heartbeat keeps only a path's last 200 characters;
#   - the line, for frames of the job's own code and TensorQuill's, and not for a library's or
#     Python's: in the job's code two lines are two different calls (a `loss.item()` and a
#     `barrier()`), while a library's line numbers differ between versions, and the hosts of one
#     job may not all have the same patch release. The cost: two ranks blocked at two lines of
#     the same library function, reached the same way, are one group. (Measured Nov 18, 2026 on
#     `thread_stacks` itself, 12 samples each: a main thread in a `queue.get(timeout=...)` loop,
#     `Event.wait()`, an `Event.wait(timeout)` loop and a `time.sleep` loop each kept one line in
#     every sample, so the line is not dropped because waits move; they did not.)
# The whole kept depth, not the innermost few frames: two ranks in the same collective reached
# from different places in the job (one from the forward, one from the optimizer step) are a
# mismatch worth seeing, and the outer frames all ranks share never split a group. A stack
# deeper than the kept depth is compared on what was kept. Other threads are left out: their
# frames are cut to four and they differ by timing (the NCCL watchdog, pin-memory threads).
STACK_ODD_SHARE = 0.25  # an odd group: one rank, or at most this share of the ranks with a stack
_STOPPED_STATES = ("silent", "lost", "unresponsive")


def rank_is_stopped(rank: Any) -> bool:
    """Whether a rank's entry in a server status is a stopped rank: the one rule of every reader
    here, and `is_stopped` in the server's `watchdog.rs` (shared cases:
    `tests/fixtures/wave_ah/cases.json`).

    `silent`, `lost` and `unresponsive` are stopped. So is a `reconnecting` rank with a severity:
    the server gives one only to a rank that was already stopped when its stream dropped, and
    says what it was in `stopped_as` (wave AH, P1-1, Nov 22, 2026: until then a hung rank that was
    killed read as a healthy rank reconnecting for the whole silence floor). A `reconnecting` rank
    with no severity was healthy when its stream dropped and is not stopped."""
    if not isinstance(rank, Mapping):
        return False
    state = rank.get("state")
    return state in _STOPPED_STATES or (state == "reconnecting" and rank.get("severity") in ("warning", "critical"))
_STACK_CAVEATS = (
    "an observation of where each stopped rank's main thread was, never the cause: the papers disagree on whether"
    " the odd rank is the culprit (Mycroft takes it as the stuck one; ByteRobust treats ranks outside the largest"
    " group as suspects to check)",
    "only each rank's main process: a rank stuck in a data-loader worker or another child process shows the main"
    " process waiting for it",
    "each rank's last heartbeat stack, not one snapshot taken at once; and one snapshot cannot name a slow rank,"
    " whose stack looks like everyone's",
)


def _frame_key(frame: Mapping[str, Any]) -> tuple[Any, ...]:
    name = str(frame.get("file", "")).replace("\\", "/")
    for marker in ("site-packages/", "dist-packages/"):
        if marker in name:
            name = name.rsplit(marker, 1)[1]
            break
    else:
        name = name.rsplit("/", 1)[-1]
    library = _library_file(str(frame.get("file", ""))) and frame.get("own") is not True
    return (frame.get("function"), name, None if library else frame.get("line"))


def _main_frames(rank: Mapping[str, Any]) -> list[Mapping[str, Any]] | None:
    stack = rank.get("stack")
    threads = stack.get("threads") if isinstance(stack, Mapping) else None
    if not isinstance(threads, list):
        return None
    frames = next((t.get("frames") for t in threads if isinstance(t, Mapping) and t.get("main") is True), None)
    if not isinstance(frames, list):
        return None
    frames = [f for f in frames if isinstance(f, Mapping) and isinstance(f.get("file"), str)]
    return frames or None


def stack_signature(rank: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """What two stopped ranks must share to be in one group (see above), or None with no stack."""
    frames = _main_frames(rank)
    return tuple(_frame_key(f) for f in frames) if frames else None


def group_stopped_stacks(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The stopped ranks of the server's status (silent, lost, unresponsive) grouped by where
    their main thread was, and the odd group named when one is clearly apart. None when no rank
    is stopped.

    `verdict` is one of `no_stacks` (no stopped rank sent one: an unresponsive rank never does),
    `one_stack`, `two_stacks_differ` (two ranks that differ: nothing says which is odd),
    `all_alike`, `odd_group` (exactly two groups and the smaller is one rank, or at most a quarter
    of the ranks with a stack: `odd_group` indexes `groups`) or `no_clear_odd_group` (an even
    split, or more than two places). The ranks that sent no stack are always listed: one of them
    may be the rank that matters. `caveats` say what this is not."""
    if not status:
        return None
    stopped = [r for r in status.get("ranks", ()) if rank_is_stopped(r)]
    if not stopped:
        return None
    by_place: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    without: list[Any] = []
    for rank in sorted(stopped, key=lambda r: _rank_order(r.get("rank"))):
        signature = stack_signature(rank)
        if signature is None:
            without.append(rank.get("rank"))
        else:
            by_place.setdefault(signature, []).append(rank)
    with_stack = [r.get("rank") for members in by_place.values() for r in members]
    ordered = sorted(by_place.values(), key=lambda members: (-len(members), _rank_order(members[0].get("rank"))))
    groups = []
    for members in ordered:
        place = stuck_at(members[0]) or {}
        ranks = [m.get("rank") for m in members]
        groups.append({
            "ranks": ranks, "rank_ranges": _rank_ranges(ranks),
            "where": {k: place[k] for k in ("function", "file", "line") if k in place},
            **({"caller": place["caller"]} if "caller" in place else {}),
            **({"in_tensorquill": place["in_tensorquill"]} if "in_tensorquill" in place else {}),
            "frames": len(_main_frames(members[0]) or ()),
        })
    count = len(with_stack)
    odd = None
    if count == 0:
        verdict = "no_stacks"
    elif count == 1:
        verdict = "one_stack"
    elif len(groups) == 1:
        verdict = "all_alike"
    elif count == 2:
        verdict = "two_stacks_differ"
    elif len(groups) == 2 and len(groups[1]["ranks"]) < len(groups[0]["ranks"]) and (
            len(groups[1]["ranks"]) == 1 or len(groups[1]["ranks"]) <= STACK_ODD_SHARE * count):
        verdict, odd = "odd_group", 1
    else:
        verdict = "no_clear_odd_group"
    return {
        "stopped_ranks": sorted((r.get("rank") for r in stopped), key=_rank_order),
        "ranks_with_stack": sorted(with_stack, key=_rank_order),
        "ranks_without_stack": without,
        "verdict": verdict,
        "odd_group": odd,
        "groups": groups,
        "same_stack": "the main thread's kept frames (innermost first), each compared on function, file (after"
                      " site-packages, else the base name) and line (the job's and TensorQuill's own code only)",
        "caveats": list(_STACK_CAVEATS),
    }


def detect_watchdog_incidents(status: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Turn the server's progress status into incidents.

    `job_stalled`: no rank is making progress. `rank_silent`: some ranks are silent, lost
    (their stream dropped and did not return) or never connected while others progress.
    `duplicate_batches` (see `data_checks.detect_duplicate_batches`) is the judge's comparison of
    the ranks' batch hashes, put in the server's status, whatever the summary.
    The others are observations of the stream the server receives, and the cause is not known:
    a hang, a long evaluation or checkpoint pause, a crashed launcher and a dead telemetry
    sender all look the same. The server's `--silent-seconds` is the pause it tolerates.
    `stuck_at` lists, for each stopped rank whose process sent its stack, where its main
    thread was (see `stuck_at`); it narrows the cause and does not change the assessment.

    `assessment` labels a stall: `lost_connection` when a rank's stream dropped and did not
    come back (a killed or crashed process, an out-of-memory kill among them, or a network
    failure) and that explains the stall: every stopped rank is lost, or the whole job has
    stopped (`job_stalled`) and at least one rank is lost, since ranks of a job that stops
    together wait for the one that is gone (a collective cannot finish without it).
    `rank_silent` also lists `other_ranks`: the ranks that are not stopped, each with its state,
    last step and attempt, so a reader can tell that a rank which stopped has stepped on since.
    `suspected_hang` when a stopped rank is still connected and no lost rank explains it,
    a lost rank beside a silent one while other ranks step among them. `lost_ranks` names the
    lost ranks whenever there are any. `ranks_never_connected` when no rank stopped. The server
    builds the same incidents (`progress_incidents` in `watchdog.rs`).
    The stacks themselves stay in the status file: an incident's `ranks` are without them.
    Each carries its `class`, as the server's `watchdog.json` writes it.
    """
    duplicates = status.get("duplicate_batches") if status else None
    found = [{"kind": "duplicate_batches", **duplicates}] if isinstance(duplicates, Mapping) else []
    found = _progress_incidents(status) + found
    with_classes(found)
    return found


def _missing_omitted(status: Mapping[str, Any] | None) -> int:
    """How many missing ranks the status counts and does not list (`missing_ranks_omitted`, written by
    a server since wave AR, lane AR-4, only when some are left out), or 0."""
    found = status.get("missing_ranks_omitted") if status else None
    return found if isinstance(found, int) and not isinstance(found, bool) and found > 0 else 0


def _missing_counted(status: Mapping[str, Any] | None) -> list[int]:
    """The ranks a status counts as missing and does not list, as the server's `run_state` rebuilds
    them: every rank not seen below the larger of its world size and its highest connected rank plus
    one, at most `MAX_EXPECTED_RANKS`, less the listed ones. Empty for a status with no count, so such
    a status reads as before."""
    if not _missing_omitted(status):
        return []
    connected = {r.get("rank") for r in status.get("ranks") or () if isinstance(r, Mapping)}
    numbers = [r for r in connected if isinstance(r, int) and not isinstance(r, bool) and 0 <= r < MAX_EXPECTED_RANKS]
    world = status.get("world_size")
    below = world if isinstance(world, int) and not isinstance(world, bool) and 0 < world <= MAX_EXPECTED_RANKS else 0
    below = max(below, max(numbers, default=-1) + 1)
    listed = set(_missing_listed(status))
    return [rank for rank in range(below) if rank not in connected and rank not in listed]


def _missing_listed(status: Mapping[str, Any] | None) -> list[int]:
    """The ranks a status lists as missing (`missing_ranks`): its whole numbers, in its order. Anything else there, or a
    `missing_ranks` that is not a list, names no rank, and is never raised on."""
    listed = status.get("missing_ranks") if status else None
    if not isinstance(listed, (list, tuple)):
        return []
    return [r for r in listed if isinstance(r, int) and not isinstance(r, bool)]


def _progress_incidents(status: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not status or status.get("summary") not in ("stalled", "degraded"):
        return []
    full = [r for r in status.get("ranks") or () if isinstance(r, Mapping)]  # an entry that is not an object names none
    if not status.get("missing_ranks") and not any(rank_is_stopped(r) for r in full):
        # No rank stopped and none is missing: the summary's cause is not progress, as when a rank
        # whose capture stopped is beside an active one (contract 3). As `progress_incidents` in
        # watchdog.rs (lane W2).
        return []
    places = [place for place in map(stuck_at, (r for r in full if rank_is_stopped(r)))
              if place is not None]
    ranks = [{k: v for k, v in r.items() if k != "stack"} for r in full]
    stopped = [r for r in ranks if rank_is_stopped(r)]
    lost = [r.get("rank") for r in stopped if r.get("state") == "lost"]
    # Never "confirmed" from the stream alone: that takes a second source (see build_evidence).
    if stopped and (len(lost) == len(stopped) or (lost and status["summary"] == "stalled")):
        assessment = "lost_connection"
    elif stopped:
        assessment = "suspected_hang"
    else:
        assessment = "ranks_never_connected"
    severity = "critical" if any(r.get("severity") == "critical" for r in stopped) else "warning"
    steps = [r["last_step"] for r in ranks if r.get("last_step") is not None]
    common = {
        "severity": severity,
        "assessment": assessment,
        "written_at_ms": status.get("written_at_ms"),
        "silent_floor_seconds": status.get("silent_floor_seconds"),
        "critical_seconds": status.get("critical_seconds"),
        "world_size": status.get("world_size"),
    }
    if lost:
        common["lost_ranks"] = lost
    if places:
        common["stuck_at"] = places
    if status["summary"] == "stalled":
        held = [r for r in ranks if r.get("state") not in ("finished",)]
        return [{
            "kind": "job_stalled",
            "step": max(steps, default=0),
            "ranks": held,
            "missing_ranks": _missing_listed(status),
            **({"missing_ranks_omitted": _missing_omitted(status)} if _missing_omitted(status) else {}),
            **common,
            **_capture_stopped_keys(held),
        }]
    affected = [r for r in stopped]
    behind = [r["last_step"] for r in affected if r.get("last_step") is not None]
    # The ranks that are not stopped, briefly: what a reader needs to tell that a rank which was
    # silent has stepped on since (the trigger's stall episodes).
    others = [{"rank": r.get("rank"), "state": r.get("state"), "last_step": r.get("last_step"), "attempt": r.get("attempt")}
              for r in ranks if not rank_is_stopped(r)]
    return [{
        "kind": "rank_silent",
        "step": min(behind) if behind else max(steps, default=0),
        "ranks": affected,
        "other_ranks": others,
        "missing_ranks": _missing_listed(status),
        **({"missing_ranks_omitted": _missing_omitted(status)} if _missing_omitted(status) else {}),
        "newest_step": max(steps, default=0),
        **common,
        **_capture_stopped_keys(affected),
    }]


def _capture_stopped_keys(ranks: list[dict[str, Any]]) -> dict[str, Any]:
    """A silence incident's link to a rank whose capture had stopped while training went on
    (STEP_AND_EVIDENCE_CONTRACT.md, section 3). Such a rank is one that stopped (its state is
    `silent`, `lost` or `unresponsive`) and whose status entry has a `capture_stopped` object, as
    the server reads it (`progress_incidents` in watchdog.rs): a rank whose capture stopped and that
    still reads another state in a stalled job gives neither key. Each such rank's entry gains
    `capture_last_step`, the last step its current attempt stored, or null when that attempt stored
    none (a rank the status marks `attempt_without_steps`: a step an earlier attempt stored is not
    this one's); and the incident gains `capture_stopped` (the status entry's value, unchanged) and
    `capture_last_step` of the first such rank, by rank. Nothing for a rank whose capture never
    stopped."""
    stopped = sorted((r for r in ranks if rank_is_stopped(r)
                      and isinstance(r.get("capture_stopped"), Mapping)), key=lambda r: r.get("rank", 0))
    for entry in stopped:
        entry["capture_last_step"] = None if entry.get("attempt_without_steps") else entry.get("last_step")
    if not stopped:
        return {}
    return {"capture_stopped": stopped[0]["capture_stopped"], "capture_last_step": stopped[0]["capture_last_step"]}


def capture_stopped_step_words(said: Any) -> str | None:
    """The step a rank's capture stopped at, as the server's status gives it inside the rank's
    `capture_stopped` (`step`, from the heartbeat's `capture_stopped_step`, rules contract, part 7):
    "after committing step N", "before committing any step" for null, and None for a status
    without the key (a sender older than it), which says nothing of the step."""
    if not isinstance(said, Mapping) or "step" not in said:
        return None
    step = said["step"]
    if step is None:
        return "before committing any step"
    if isinstance(step, int) and not isinstance(step, bool):
        return f"after committing step {step}"
    return None


def _capture_stopped_text(incident: Mapping[str, Any]) -> str:
    """The sentence for a silence incident whose rank's capture had stopped (`_capture_stopped_keys`)."""
    if incident.get("capture_stopped") is None:
        return ""
    # The rank the keys came from: one that stopped after its capture had (`capture_last_step` on its entry).
    named = next((r for r in sorted((r for r in incident.get("ranks") or () if isinstance(r, Mapping)),
                                    key=lambda r: r.get("rank", 0)) if "capture_last_step" in r), {})
    said = incident["capture_stopped"]
    reason = said.get("reason") if isinstance(said, Mapping) else said
    ago = _finite(said.get("seconds")) if isinstance(said, Mapping) else None
    why = f"{reason}" + (f", {ago:.0f} s ago" if ago is not None else "")
    last = incident.get("capture_last_step")
    # The step the capture itself said it stopped at, where the status carries it; else the last
    # step this attempt stored.
    when = capture_stopped_step_words(said) or (
        f"after step {last}" if last is not None else "before this attempt stored a step")
    who = f"Rank {named['rank']}'s capture" if "rank" in named else "Capture"
    return (f" {who} had stopped {when} ({why}) while training went on: TensorQuill cannot tell from this rank"
            " whether training itself stalled.")


def _check_other_sources(
    incidents: list[dict[str, Any]],
    stream_incidents: list[dict[str, Any]],
    not_checked: list[dict[str, Any]],
    *,
    last_step: int,
    newest_ts: Any,
    traincheck: str | Path | None,
    flight_recorder: str | Path | None,
    flight_recorder_prefix: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Add what TrainCheck's results and PyTorch's Flight Recorder dumps show to `incidents`.

    Only Python reads these two: the files are on the training nodes and never reach the
    server. `newest_ts()` gives the time of the last recorded step, and is called only when
    a stuck collective has to be dated against it. Returns the two summaries for the evidence.
    """
    traincheck_summary: dict[str, Any] | None = None
    if traincheck is not None:
        from .invariants import read_traincheck, traincheck_incident

        try:
            found = read_traincheck(traincheck)
        except (OSError, ValueError) as error:
            not_checked.append({"check": "traincheck", "reason": str(error)})
        else:
            traincheck_summary = {k: found[k] for k in ("distinct_invariants_violated", "first_violation_step")}
            hit = traincheck_incident(found, step=last_step)
            if hit is not None:
                incidents.append(hit)
    recorder_summary: dict[str, Any] | None = None
    if flight_recorder is not None:
        from .collectives import analyze_flight_recorder, flight_recorder_incident

        try:
            analysis = analyze_flight_recorder(flight_recorder, prefix=flight_recorder_prefix)
        except (ImportError, OSError, ValueError) as error:
            not_checked.append({"check": "flight_recorder", "reason": str(error)})
        else:
            recorder_summary = {
                k: analysis[k]
                for k in ("dumped_ranks", "collectives", "problem_count", "incomplete_dumps", "ignored_before_buffer_start")
            }
            hit = flight_recorder_incident(analysis, step=last_step)
            if hit is not None:
                incidents.append(hit)
                if hit["kind"] == "collective_hang" and not analysis["incomplete_dumps"]:
                    newest = newest_ts()
                    if newest is not None and analysis["newest_dump_time"] >= newest:
                        # A stuck collective in PyTorch's own dump is a second source for a hang the
                        # stream only suggested, if the dump is complete and was written after the last
                        # step TensorQuill recorded. An old or partial dump proves nothing about now.
                        # Only a stall is corroborated: the status also lists `duplicate_batches`,
                        # which has no assessment (lane U7, Nov 19, 2026: it raised KeyError here).
                        for incident in stream_incidents:
                            if incident.get("kind") in ("job_stalled", "rank_silent") \
                                    and incident.get("assessment") == "suspected_hang":
                                incident["assessment"] = "confirmed_hang"
                                incident["corroborated_by"] = "collective_hang"
    return traincheck_summary, recorder_summary
