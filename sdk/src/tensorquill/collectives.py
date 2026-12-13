"""Read PyTorch's Flight Recorder dumps and say which collective is stuck.

PyTorch already records every collective each rank issues (`TORCH_FR_BUFFER_SIZE`, formerly
`TORCH_NCCL_TRACE_BUFFER_SIZE`), dumps the buffers when a collective times out
(`TORCH_FR_DUMP_ON_TIMEOUT`, formerly `TORCH_NCCL_DUMP_ON_TIMEOUT`) to one pickle per rank
named `<TORCH_FR_DUMP_TEMP_FILE><rank>`, and ships an analyzer that matches the ranks'
collectives against each other (`python -m torch.distributed.flight_recorder.fr_trace`).
TensorQuill does not trace collectives itself: it runs that analyzer over the dump
directory and turns its first problem into an incident, next to the step records that
show how far training got.

The analyzer ships with PyTorch 2.10 and later and its database format may change between
releases ("This script is versioned", it says), so a version that cannot be read is
reported as not checked, not as an error. The analyzer's own documented limits apply: it
does not judge the status of collectives beyond what is described here, and it cannot
match collectives confidently when a buffer does not start at the first collective.
"""

from __future__ import annotations

import contextlib
import logging
import pickle
import re
import threading
from pathlib import Path
from typing import Any, Iterator

_LOGGER_NAME = "Flight Recorder"
_NO_COLLECTIVES = "no usable Flight Recorder collectives"

_lock = threading.Lock()
_taking: dict[int, list[str]] = {}
_users: dict[int, int] = {}
_lowered: dict[int, int] = {}


class _TakeThreads(logging.Filter):
    """A logger filter that keeps the records of a thread running an analysis, at INFO and above,
    in that analysis's list and stops them there, so none reaches a handler or the root logger. A
    filter runs on the thread that logs, before any handler, so it can tell the analyses apart; the
    records of every other thread go on as if it were not there."""

    def filter(self, record: logging.LogRecord) -> bool:
        messages = _taking.get(threading.get_ident())
        if messages is None:
            return True
        if record.levelno >= logging.INFO:
            try:
                messages.append(record.getMessage())
            except Exception:  # noqa: BLE001  a message that cannot be formatted is left out
                pass
        return False


_TAKE = _TakeThreads()


@contextlib.contextmanager
def _messages_of_this_thread(logger: logging.Logger, *, lower: bool = True) -> Iterator[list[str]]:
    """The messages `logger` gets from this thread while the block runs, kept from its handlers.

    The logger's handler list and `propagate` are never touched, so two analyses in two threads,
    or other code adding a handler meanwhile, cannot undo each other. `_TAKE` is added to the
    logger when the first analysis on it starts and removed when the last one ends. The analyzer's culprit sentence is
    logged at INFO: if the logger is set above INFO, it is lowered to INFO while any analysis runs
    and set back when the last one ends, unless other code has set another level meanwhile; while
    it is lowered, another thread's INFO records on that logger reach its handlers too. `lower=False`
    leaves the level alone: around the analyzer's first import, which sets the logger to INFO itself
    and would otherwise be undone at the end of the block."""
    messages: list[str] = []
    ident, key = threading.get_ident(), id(logger)
    with _lock:
        if not _users.get(key):
            logger.addFilter(_TAKE)
            if lower and not logger.isEnabledFor(logging.INFO):
                _lowered[key] = logger.level
                logger.setLevel(logging.INFO)
        _users[key] = _users.get(key, 0) + 1
        outer = _taking.get(ident)
        _taking[ident] = messages
    try:
        yield messages
    finally:
        with _lock:
            if outer is None:
                _taking.pop(ident, None)
            else:
                _taking[ident] = outer
            _users[key] -= 1
            if not _users[key]:
                del _users[key]
                logger.removeFilter(_TAKE)
                level = _lowered.pop(key, None)
                if level is not None and logger.level == logging.INFO:
                    logger.setLevel(level)


def _by_rank(item: tuple[str, Any]) -> tuple[int, int, str]:
    """Sort key for the loader's `{file name: dump}`: the dump's rank, then the name."""
    name, dump = item
    try:
        return (0, int(dump["rank"]), name)
    except (KeyError, TypeError, ValueError):
        return (1, 0, name)


def analyze_flight_recorder(trace_dir: str | Path, *, prefix: str | None = None) -> dict[str, Any]:
    """Run PyTorch's Flight Recorder analyzer over the per-rank dumps in `trace_dir`.

    `prefix` is the common start of the dump file names (`<prefix><rank>`); without it
    PyTorch infers one. Raises `ImportError` when this PyTorch has no analyzer and
    `FileNotFoundError` or `ValueError` when there is nothing readable in the directory, or when
    PyTorch's own analyzer fails on what it read.
    Returns the facts about the first problem, or `problem: None` when every collective
    that was recorded matched and completed. A partial set of dumps is analyzed as far as
    it goes (`incomplete_dumps` says so).
    """
    try:
        with _messages_of_this_thread(logging.getLogger(_LOGGER_NAME), lower=False):
            from torch.distributed.flight_recorder.components.builder import build_db
            from torch.distributed.flight_recorder.components.config_manager import JobConfig
            from torch.distributed.flight_recorder.components.fr_logger import FlightRecorderLogger
            from torch.distributed.flight_recorder.components.loader import read_dir
    except ImportError as error:
        raise ImportError(
            "this PyTorch has no Flight Recorder analyzer (torch.distributed.flight_recorder, "
            "PyTorch 2.10 or later)"
        ) from error
    directory = Path(trace_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} is not a directory of Flight Recorder dumps")
    arguments = [str(directory), "--allow-incomplete-ranks"] + (["-p", prefix] if prefix else [])
    config = JobConfig().parse_args(arguments)
    try:
        details, version = read_dir(config)
    except (AssertionError, EOFError, OSError, ValueError, pickle.UnpicklingError) as error:
        raise ValueError(f"no readable Flight Recorder dumps in {directory}: {error}") from error
    details = dict(sorted(details.items(), key=_by_rank))
    if not any(d["entries"] for d in details.values()):
        ranks = [d["rank"] for d in details.values()]
        raise ValueError(f"{_NO_COLLECTIVES} in {directory} (empty traces for ranks {ranks})")
    usable = {name: d for name, d in details.items() if d["entries"] or d["pg_config"]}
    if len(usable) != len(details):
        details = usable
        version = str(next(iter(details.values()))["version"])

    with _messages_of_this_thread(FlightRecorderLogger().logger) as messages:
        try:
            db = build_db(details, config, version)
        except Exception as error:  # noqa: BLE001  PyTorch's analyzer, on dumps it read and cannot put together
            raise ValueError(
                f"PyTorch's Flight Recorder analyzer could not put the dumps in {directory} together"
                f" ({type(error).__name__}: {error}); they are not read"
            ) from error

    if not db.collectives:
        raise ValueError(f"{_NO_COLLECTIVES} in {directory} after PyTorch analysis")
    dumped = sorted(int(d["rank"]) for d in details.values())
    members: dict[str, set[int]] = {}
    for membership in db.memberships:
        members.setdefault(membership.group_id, set()).add(int(membership.global_rank))

    groups = {g.id: g for g in db.groups}

    def group_of(collective: Any, expected: list[int]) -> Any:
        """The analyzer's group of `collective`, or None.

        A collective names its group by the uid in the dump (`process_group[0]`); the analyzer keys
        its groups by that uid followed by the hash of the group's ranks, `uid +
        str(hash(frozenset(ranks)))` (`build_groups_memberships`, the same from PyTorch 2.5 to 2.15),
        since split groups can share a uid; and a collective's expected ranks are its group's members.
        The hash of a set of ints is the same in every interpreter, and the analyzer ran in this one,
        so that id is looked up first. Should a later analyzer key its groups otherwise, the group is
        the one whose id starts with the uid and whose members are those ranks, when exactly one is
        (groups "1" and "10" on the same ranks are not told apart that way, and give None)."""
        uid, ranks = str(collective.group_id), set(expected)
        try:
            exact = groups.get(uid + str(hash(frozenset(ranks))))
        except TypeError:
            exact = None
        if exact is not None and members.get(exact.id) == ranks:
            return exact
        found = [g for g in db.groups if str(g.id).startswith(uid) and members.get(g.id) == ranks]
        return found[0] if len(found) == 1 else None

    def seq(collective: Any) -> int | str:
        value = collective.collective_seq_id
        return int(value) if str(value).isdigit() else value

    def kind_of(collective: Any) -> str | None:
        if not collective.pass_check:
            return "desync"
        if collective.missing_ranks or str(collective.collective_state) != "completed":
            return "hang"
        return None

    edge: dict[str, int] = {}
    for dump in details.values():
        firsts: dict[str, int] = {}
        for entry in dump["entries"]:
            group_name, number = str(entry["process_group"][0]), str(entry.get("collective_seq_id", ""))
            if not entry.get("is_p2p") and number.isdigit():
                firsts[group_name] = min(firsts.get(group_name, int(number)), int(number))
        for group_name, first_seq in firsts.items():
            edge[group_name] = max(edge.get(group_name, 0), first_seq)

    def judgeable(collective: Any) -> bool:
        number = seq(collective)
        return not isinstance(number, int) or number >= edge.get(str(collective.group_id), 0)

    problems = [(kind_of(c), c) for c in db.collectives]
    flagged = [(kind, c) for kind, c in problems if kind is not None]
    problems = [(kind, c) for kind, c in flagged if judgeable(c)]
    result: dict[str, Any] = {
        "version": version,
        "dumped_ranks": dumped,
        "groups": len(db.groups),
        "collectives": len(db.collectives),
        "newest_dump_time": max(
            (p.stat().st_mtime for p in directory.rglob("*") if p.is_file() and p.name in details), default=0.0
        ),
        "problem_count": len(problems),
        "ignored_before_buffer_start": len(flagged) - len(problems),
        "incomplete_dumps": any(set(group) - set(dumped) for group in members.values()),
        "problem": None,
    }
    if not problems:
        return result
    kind, first = problems[0]
    expected = sorted(int(r) for r in first.expected_ranks)
    group = group_of(first, expected)
    missing = sorted(int(r) for r in (first.missing_ranks or ()) if int(r) in dumped)
    unknown = set(expected) - set(dumped)
    blocks: list[list[str]] = []
    for message in messages:
        if "sequence number:" in message or not blocks:
            blocks.append([])
        blocks[-1].append(message)
    numbered = re.compile(rf"sequence number: {re.escape(str(first.collective_seq_id))}(?!\d)")
    named = f"group info: {first.pg_desc}"
    detail = next(("\n".join(block) for block in blocks if numbered.search(block[0]) and named in block), None)
    culprit = None
    if detail and "Culprit rank" in detail:
        culprit = detail[detail.index("Culprit rank"):].splitlines()[0][:300]
    result["problem"] = {
        "type": kind,
        "group": {"id": first.group_id, "desc": first.pg_desc, "size": group.size if group else None},
        "collective": str(first.collective_name).split(":")[-1],
        "collective_seq_id": seq(first),
        "state": str(first.collective_state),
        "expected_ranks": expected,
        "missing_ranks": missing,
        "all_ranks_entered": False if missing else None if unknown else True,
        "buffer_start": edge.get(str(first.group_id), 0),
        "mismatch": culprit,
    }
    return result


def flight_recorder_incident(analysis: dict[str, Any], *, step: int) -> dict[str, Any] | None:
    """The incident for an analysis, or None when nothing was stuck or mismatched.

    `step` is the last step TensorQuill recorded: the dumps do not know the training
    step, and a stuck collective is one the job reached after its last recorded step.
    """
    problem = analysis.get("problem")
    if not problem:
        return None
    return {
        "kind": "collective_desync" if problem["type"] == "desync" else "collective_hang",
        "step": step,
        "problems": analysis["problem_count"],
        "dumped_ranks": analysis["dumped_ranks"],
        "incomplete_dumps": analysis["incomplete_dumps"],
        **problem,
    }
