"""The judge: the Python detectors over a server's store, and `python -m tensorquill serve`.

From 0.1.0's one-engine work the detectors run in Python only. A server started with `--no-detect` and
`TENSORQUILL_JUDGE_TOKEN` stores what it receives and judges nothing; the judge (`Judge`) reads the parts it
stored, judges each rank with a `RankJudge`, and hands every rank's report and the run's cross-rank object
back over the server's judge intake (`PUT /v1/judge/...`, server/README.md, "The judge's intake"). The
server stays the store's one writer: the judge never writes into the store.

`python -m tensorquill serve <the server's own flags>` (`serve_main`) is the one command: it starts the
server as a child with `--no-detect`, an HTTP listener and a fresh token in the child's environment only,
passes the server's own lines through unchanged, and runs the judge beside it in this process.

What a report holds (`report_from_evidence`) is what the Rust detectors' report held (`fn report` in
server/src/detect.rs), made from `RankJudge.evidence()`, with one key more, `"engine": "python"`. Read back
through `read_server_report` and `_report_evidence` it gives the evidence `build_evidence` gives on the same
records, but for the keys a report never carried (the per-step samples, the weight trends, the router names
and sizes and `top_k`, `superseded_rows`, one rank's own `replica`, `memory` in one rank's view) and three
values a report cannot carry as they are: a NaN or an infinity is `null` (as in the Rust report), a string
with a lone surrogate has U+FFFD in its place, and an integer too large for a double is `null`.

This module imports only the standard library and the package's core at its top; pyarrow is imported where
a part is read, and `serve` says which extra to install when it is missing.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import evidence as _ev
from .data_checks import (
    DATA_STALL_STEPS,
    DUPLICATE_WINDOW,
    ORDER_COMPARE,
    ORDER_MIN_BATCHES,
    SCHEDULER_SLACK,
    _hashed_steps,
    _ranks_compared,
    detect_duplicate_batches,
)
from .evidence_system import (
    INPUT_RISE,
    INPUT_SHARE,
    INPUT_WINDOW,
    MEMORY_GROWTH_BYTES,
    MEMORY_GROWTH_FRACTION,
    MEMORY_GROWTH_READINGS,
    MEMORY_RESERVED_FRACTION,
    THROTTLE_REPORTED,
)
from .identity import is_scalar_record

ENGINE = "python"
TOKEN_ENV = "TENSORQUILL_JUDGE_TOKEN"
DEFAULT_INTERVAL = 2.0
# The address `serve` gives the server when neither --http-listen nor --ui is given (D17 of the read API's
# contract: `--ui` turns on `--http-listen 127.0.0.1:50052`; this server has no `--ui` yet).
DEFAULT_HTTP = "127.0.0.1:50052"
FLIGHT_EXTRA = "pip install 'tensorquill[flight]'"

# Each part the judge reads, appended here when it is a list (tests read it), and one JSON line a part in
# the file this variable names: how a test counts the reads of a `serve` command in another process.
PART_READS: list[dict[str, Any]] | None = None
PART_READS_ENV = "TENSORQUILL_JUDGE_READS"


# --- the report ------------------------------------------------------------------------------------


def report_thresholds(options: Mapping[str, Any]) -> dict[str, Any]:
    """The thresholds a report lists as applied: the six options (`THRESHOLD_NAMES`, `top_k` as a report gives
    it, None for "what the run recorded") and every fixed constant the Rust report listed
    (`Thresholds::applied` in detect.rs), by the same names. `read_server_report` reads `spike_sustain`."""
    six = {**_ev.THRESHOLD_DEFAULTS, **{k: v for k, v in options.items() if k in _ev.THRESHOLD_NAMES}}
    six["top_k"] = _ev._top_k_option(six["top_k"])
    fixed = {
        "activation_dead_rise": _ev.ACT_DEAD_RISE, "activation_drift_factor": _ev.ACT_DRIFT_FACTOR,
        "activation_spike_factor": _ev.ACT_SPIKE_FACTOR, "attention_collapse_ratio": _ev.ATTN_COLLAPSE_RATIO,
        "attention_logit_factor": _ev.ATTN_LOGIT_FACTOR, "attention_min_history": _ev.ATTN_MIN_HISTORY,
        "attention_sustain": _ev.ATTN_SUSTAIN, "attention_uniform": _ev.ATTN_UNIFORM,
        "attention_uniform_rise": _ev.ATTN_UNIFORM_RISE, "attention_window": _ev.ATTN_WINDOW,
        "data_stall_steps": DATA_STALL_STEPS, "diversity_drop": _ev.DIVERSITY_DROP,
        "duplicate_window": DUPLICATE_WINDOW, "input_rise": INPUT_RISE, "input_share": INPUT_SHARE,
        "input_window": INPUT_WINDOW, "memory_growth_bytes": MEMORY_GROWTH_BYTES,
        "memory_growth_fraction": MEMORY_GROWTH_FRACTION, "memory_growth_readings": MEMORY_GROWTH_READINGS,
        "memory_reserved_fraction": MEMORY_RESERVED_FRACTION, "order_compare": ORDER_COMPARE,
        "order_min_batches": ORDER_MIN_BATCHES, "overload_jump": _ev.OVERLOAD_JUMP,
        "resume_lr_tolerance": _ev.RESUME_LR_TOLERANCE, "scale_floor": _ev.SCALE_FLOOR,
        "scale_skip_run": _ev.SCALE_SKIP_RUN, "scheduler_slack": SCHEDULER_SLACK, "spike_factor": _ev.SPIKE_FACTOR,
        "spike_sustain": _ev.SPIKE_SUSTAIN, "spike_window": _ev.SPIKE_WINDOW, "stall_steps": _ev.STALL_STEPS,
        "throttle_reported": list(THROTTLE_REPORTED), "update_alpha": _ev.UPDATE_ALPHA,
    }
    return dict(sorted({**fixed, **six}.items()))


def report_from_evidence(
    evidence: Mapping[str, Any],
    *,
    attempt: int,
    last_step: int | None,
    steps: int,
    rebuilds: int = 0,
    moe_flagged: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One rank's report, as the server stores it as `rank=<rank>/incidents.json`, from the evidence of a
    `RankJudge` fed that rank's records (one-engine contract J5: the inverse of what `read_server_report`
    and `_report_evidence` read).

    `attempt` and `last_step` are those of the newest part the judge was fed, as its name gives them: what
    `read_server_report` calls current, and what the intake compares with the store (I5, I5b). `steps` is
    how many records were judged (readers ask only whether it is 0), `rebuilds` how often the rank was
    judged again from its first part. `moe_flagged` is `{"samples", "last_step"}` of the MoE samples with
    an overloaded or dead expert (`RankJudge.moe_flagged`).

    The incidents are the evidence's own (with `class`, and `scalars` where a step had them), less any read
    from a status, which a report never holds. `kind_checks` is the evidence's entry for each kind the report
    covers (`SERVER_KINDS`, listed under `checked`), `replica_drift`'s as `build_evidence` gives it for one
    rank; the other kinds are the reader's to work out from the status (`other_kind_checks`). The value is not
    made safe for the wire here: `report_body` does that."""
    incidents = [dict(i) for i in evidence.get("incidents") or ()
                 if isinstance(i, Mapping) and i.get("kind") not in _ev._STATUS_INCIDENT_KINDS]
    checks = evidence.get("kind_checks") or {}
    options: dict[str, Any] = {name: evidence[name] for name in ("overload_threshold", "starve_window", "starve_ratio")
                               if name in evidence}
    if isinstance(evidence.get("thresholds"), Mapping):
        options.update(evidence["thresholds"])
    report: dict[str, Any] = {
        "schema_version": 1,
        "source": "tensorquill-server",
        "engine": ENGINE,
        "run_id": evidence.get("run_id"),
        "rank": evidence.get("rank"),
        "attempt": attempt,
        "last_step": last_step,
        "steps": steps,
        "rebuilds": rebuilds,
        "checked": list(_ev.SERVER_KINDS),
        "not_checked": [dict(item) for item in evidence.get("not_checked") or ()],
        "kind_checks": {kind: dict(checks[kind]) for kind in _ev.SERVER_KINDS if isinstance(checks.get(kind), Mapping)},
        "thresholds": report_thresholds(options),
        "moe_flagged": dict(moe_flagged) if moe_flagged is not None else {"samples": 0, "last_step": None},
        "memory": evidence.get("memory"),
        "head_trends": dict(evidence["head_trends"]) if evidence.get("head_trends") else None,
        "incidents": incidents,
    }
    for key in ("moe_source", *_ev.MEASUREMENT_BLOCKS, "skipped_updates", "checkpoint_tensors"):
        if isinstance(evidence.get(key), Mapping) and evidence[key]:
            report[key] = dict(evidence[key])
    return report


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def wire_safe(value: Any) -> Any:
    """`value` as every reader of the server reads it back (I3b; serde_json's rules): a float that is not
    finite, and an integer a double cannot hold, as null (the Rust report wrote null for both); a string or a
    key with a lone surrogate (Python's `json` reads the escape of one into a string) with U+FFFD in its
    place, since the intake refuses the escape `json.dumps` would write for it. A tuple is a list, and a key
    that is not text is its `str`, as `json.dumps` writes it."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        try:
            float(value)
        except OverflowError:
            return None
        return value
    if isinstance(value, str):
        return _LONE_SURROGATE.sub("\ufffd", value)
    if isinstance(value, Mapping):
        return {wire_safe(key if isinstance(key, str) else json.dumps(key)): wire_safe(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire_safe(item) for item in value]
    return wire_safe(str(value))


def report_body(document: Mapping[str, Any]) -> bytes:
    """A report or a cross-rank object as the bytes of one PUT: strict JSON in UTF-8, made safe by `wire_safe`."""
    return json.dumps(wire_safe(document), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


# --- the cross-rank object -------------------------------------------------------------------------


def _replica_part(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the replica comparison reads of a record: its identity and its `replica*` keys."""
    return {key: value for key, value in record.items()
            if key in ("schema_version", "run_id", "rank", "attempt", "step") or key.startswith("replica")}


class RankCross:
    """What one rank gives the run's cross-rank object (contract J6), kept between looks: its last
    `DUPLICATE_WINDOW` steps with a batch hash as `detect_duplicate_batches` reads them (the effective run's,
    in step order), and each record holding a replica observation or a gathered spread, as written, with only
    the keys the comparison reads (one entry an observed step, as `RankJudge` keeps them). It is fed the same
    records as the rank's `RankJudge`, in the same feeds: a feed the judge took forward never replaces a step,
    so the window is appended to; a rank judged again from its first part gets a new one.

    A limit: the observations are compared by the Python reader's `compare_replicas`, which has no bound, where
    the Rust server's live comparison (`Bounds` in server/src/detect/replica.rs) lists at most 256 steps, holds at
    most 32 MiB of observations and says what it dropped under `omitted`. So every observed step is kept and
    compared again after each look at which a rank got rows. Measured on an M1 Pro, Nov 30, 2026 (load 8 to 10):
    two ranks observing 20 parameters at every step took 0.98 s for a 0.9 MB object at 6,500 steps, and 27 s for
    9.2 MB at 65,000, with 1.36 GB at the most."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.hashed: deque[tuple[int, int, str]] = deque(maxlen=DUPLICATE_WINDOW)
        self.replica: list[dict[str, Any]] = []

    def feed(self, records: Iterable[Mapping[str, Any]]) -> None:
        training = [r for r in records if not is_scalar_record(r) and r.get("rank", 0) == self.rank]
        self.hashed.extend(_hashed_steps(_ev.resolve_attempts(training)).get(self.rank, []))
        self.replica.extend(_replica_part(r) for r in training
                            if _ev._observation(r) is not None or _ev._held_spread_table(r) is not None)


def cross_rank_object(ranks: Mapping[int, RankCross], tolerance: float) -> dict[str, Any]:
    """The run's cross-rank object as the intake takes it (I6) and a status carries it: `duplicate_batches`
    without its `kind` (None when nothing is duplicated), `ranks_compared` always, and `replica`, every rank's
    observations compared (`compare_replicas`) as the server's status object (`v`, `tolerance`; empty lists
    for a run without observations, as the Rust server wrote it)."""
    records = [{"rank": rank, "step": step, "data": {"batches": 1, "batch_hash": digest, "data_rank": share}}
               for rank, cross in sorted(ranks.items()) for step, share, digest in cross.hashed]
    found = detect_duplicate_batches(records)
    duplicates = {k: v for k, v in found.items() if k != "kind"} if found else None
    compared = _ranks_compared(_hashed_steps(records))
    observed = [r for _, cross in sorted(ranks.items()) for r in cross.replica]
    result = _ev._ReplicaObservations(tolerance).feed(observed).result()[0]
    return {"duplicate_batches": duplicates, "ranks_compared": compared,
            "replica": _ev._replica_object(result, tolerance)}


# The two entries the Rust report always listed in `not_checked` (`detect.rs`), in its words: the server never has
# these files. Readers leave them out (`_report_evidence`, the server's run state); a report keeps the format.
_SERVER_NOT_CHECKED = (
    {"check": "flight_recorder", "kinds": ["collective_hang", "collective_desync"],
     "reason": "PyTorch's Flight Recorder dumps stay on the training nodes; python -m tensorquill reads them"},
    {"check": "traincheck", "kinds": ["traincheck_violation"],
     "reason": "TrainCheck's results are not sent to the server; python -m tensorquill reads them"},
)


# --- the worker ------------------------------------------------------------------------------------


class _Rank:
    """What the judge keeps of one rank between looks: its `RankJudge` and `RankCross` (None until it is judged,
    and again once dropped), the names of the parts they were fed (relative to the rank's folder; a part is
    immutable, so a name read is never read again), how often the rank was judged again from its first part,
    and whether a report is still to be handed over."""

    __slots__ = ("judge", "cross", "read", "rebuilds", "pending", "skipped", "cross_only")

    def __init__(self) -> None:
        self.judge: _ev.RankJudge | None = None
        self.cross: RankCross | None = None
        self.read: set[str] = set()
        self.rebuilds = 0
        self.pending = False
        # J4: a rank whose stored report was current when the judge started is left alone, with the names of the
        # parts then stored, until a part is added; `cross_only` when its `cross` was read for the run's object.
        self.skipped: set[str] | None = None
        self.cross_only = False

    def drop(self) -> None:
        """Forget what was judged: the rank is judged again from its first part at the next look."""
        self.judge, self.cross, self.read, self.cross_only = None, None, set(), False


class _Stopped(Exception):
    """A stop asked while a look reads a rank: the look ends at the next part."""


def _checked_thresholds(given: Mapping[str, Any]) -> dict[str, Any]:
    """The detector options given, refused as the server's `--thresholds` refuses them: a key that is not one of
    the six, or a value the detectors refuse (`check_thresholds`)."""
    unknown = sorted(set(given) - set(_ev.THRESHOLD_NAMES))
    if unknown:
        raise ValueError(f"unknown thresholds: {', '.join(map(str, unknown))}")
    _ev.check_thresholds(**given)
    return dict(given)


def _address_parts(address: str) -> tuple[str, int]:
    host, _, port = address.rpartition(":")
    return host.strip("[]"), int(port)


class Judge:
    """The judge worker (one-engine contract J2 to J7): the Python detectors over a server's store on local disk,
    handing each rank's report and each run's cross-rank object to the server's intake at `address` with
    `token`.

    Each `look` lists the runs and their ranks, feeds each rank's `RankJudge` (`samples=False`) the parts it has
    not read, and PUTs a report for each rank that got rows; then, for each run one of whose ranks got rows, the
    cross-rank object (`cross_rank_object`). A rank is judged forward part by part: a part the judge refuses
    (`"start_over"`) or one that raises (R8) means the rank is judged again from its first part (`rebuild`),
    and the report's `rebuilds` goes up by one. No part's records are kept after they are fed.

    At the first look a rank whose stored report is current (`read_server_report`, with this judge's thresholds)
    is left alone (J4); once a part is added it is judged from its first part, once. A run's cross-rank object
    needs every rank: a rank left alone so has its parts read for it (`RankCross` only, no judge) when another
    rank of its run gets rows.

    A PUT that fails is tried again at the next look; `409 report_before_held` drops the rank's state, so it is
    judged again from its first part; `409 report_ahead_of_store` (the listing raced the store) is tried again
    at the next look. One rank's error is one line (said again only when it changes) and the others go on.
    """

    def __init__(
        self,
        store: str | os.PathLike[str],
        address: str,
        token: str,
        *,
        thresholds: Mapping[str, Any] | None = None,
        log: Any = None,
        timeout: float = 120.0,
    ) -> None:
        given = _checked_thresholds(thresholds or {})
        self.store = Path(store)
        self.address = address
        self.host, self.port = _address_parts(address)
        self.token = token
        self.given = {k: v for k, v in given.items() if v is not None}
        self.options = {**_ev.THRESHOLD_DEFAULTS, **self.given}
        self.timeout = timeout
        self.log = log if log is not None else (lambda line: print(f"tensorquill judge: {line}", file=sys.stderr, flush=True))
        self.ranks: dict[tuple[str, int], _Rank] = {}
        self.dirty: set[str] = set()  # runs whose cross-rank object is to be handed over
        self.looks = 0
        self._said: dict[Any, str] = {}
        self._stop: threading.Event | None = None

    # --- one look ---------------------------------------------------------------------------------

    def look(self, stop: threading.Event | None = None) -> None:
        """One pass over the store: every rank fed its new parts and reported, then the cross-rank objects."""
        self._stop = stop
        runs_folder = self.store / "runs"
        try:
            with os.scandir(runs_folder) as entries:
                runs = [entry for entry in entries if entry.is_dir(follow_symlinks=False)]
        except FileNotFoundError:
            runs = []
        except OSError as error:
            self._say("store", f"the store's runs cannot be listed ({error})")
            runs = []
        for run_entry in sorted(runs, key=lambda e: e.name):
            run, run_folder = run_entry.name, Path(run_entry.path)
            try:
                with os.scandir(run_folder) as entries:
                    rank_entries = sorted((e for e in entries if e.is_dir(follow_symlinks=False)), key=lambda e: e.name)
            except OSError as error:
                self._say(("run", run), f"run {run}: its ranks cannot be listed ({error})")
                continue
            for entry in rank_entries:
                if stop is not None and stop.is_set():
                    return
                rank = _ev.rank_number(entry.name)
                if rank is None:
                    continue
                try:
                    if self._rank(run, rank, Path(entry.path)):
                        self.dirty.add(run)
                except _Stopped:
                    state = self.ranks.get((run, rank))
                    if state is not None:
                        state.drop()
                    return
                except Exception as error:  # one rank's error is its own (J7)
                    state = self.ranks.get((run, rank))
                    if state is not None:
                        if state.judge is not None or state.read:
                            state.rebuilds += 1
                        state.drop()
                    self._say(("rank", run, rank), f"run {run} rank {rank}: {type(error).__name__}: {error}; judged"
                              " again from its first part at the next look")
            if run in self.dirty and not (stop is not None and stop.is_set()):
                try:
                    self._cross_rank(run, run_folder)
                except _Stopped:
                    return
                except Exception as error:
                    self._say(("cross", run), f"run {run}: its cross-rank object was not made ({type(error).__name__}:"
                              f" {error}); tried again at the next look")
        self.looks += 1

    def _rank(self, run: str, rank: int, folder: Path) -> bool:
        """Feed one rank its new parts and hand over its report. True when the rank got rows."""
        state = self.ranks.get((run, rank))
        parts = _ev._parquet_parts(folder, rank)
        names = [part.relative_to(folder).as_posix() for part in parts]
        if state is None:
            state = self.ranks[(run, rank)] = _Rank()
            # Current with every threshold this judge applies: a report judged by other thresholds is judged again.
            # `read_server_report` compares the five; `top_k` is compared here, since None asks it nothing.
            asked = {name: value for name, value in self.options.items() if value is not None and name != "top_k"}
            look = _ev.read_server_report(folder, **asked) if self.looks == 0 and parts else None
            applied = ((look or {}).get("report") or {}).get("thresholds") or {}
            if (look is not None and look["state"] == "current" and "top_k" in applied
                    and applied["top_k"] == _ev._top_k_option(self.options["top_k"])):
                state.skipped = set(names)
                return False
        if not parts and state.judge is None:
            # A rank folder with no part yet (its attempts file, or scalar-only objects): nothing to judge, and
            # nothing it gives the run's cross-rank object, which must not wait for it.
            state.cross = state.cross or RankCross(rank)
            return False
        if state.skipped is not None:
            if set(names) <= state.skipped:
                return False
            state.skipped = None
            state.cross, state.read, state.cross_only = None, set(), False
        new = [(part, name) for part, name in zip(parts, names) if name not in state.read]
        if new:
            if state.judge is None:
                self._from_first(run, rank, folder, state, parts, names)
            else:
                for part, name in new:
                    records = self._read(run, rank, part)
                    if state.judge.feed(records) == _ev.START_OVER:
                        del records
                        self.rebuild(run, rank, folder, state)
                        break
                    state.cross.feed(records)
                    state.read.add(name)
            state.pending = True
        if state.pending and state.judge is not None:
            self._report(run, rank, folder, state)
        return bool(new)

    def _from_first(self, run: str, rank: int, folder: Path, state: _Rank, parts: list[Path], names: list[str]) -> None:
        """Judge a rank not judged yet from its first part, a part at a time: the first feed takes the first part
        in any order, each later part forward (`RankJudge`). A part it refuses means a rebuild of the whole rank."""
        state.judge = _ev.RankJudge(rank=rank, samples=False, **self.options)
        state.cross = RankCross(rank)
        state.read = set()
        for part, name in zip(parts, names):
            records = self._read(run, rank, part)
            if state.judge.feed(records) == _ev.START_OVER:
                del records
                self.rebuild(run, rank, folder, state)
                return
            state.cross.feed(records)
            state.read.add(name)

    def rebuild(self, run: str, rank: int, folder: Path, state: _Rank) -> None:
        """Judge the rank again from its first part, in one feed (`RankJudge`'s rule after `"start_over"`), and
        count it. The one place that holds a whole rank's records at once: with `RankJudge.feed_all` (R7) this
        becomes `judge.feed_all(lambda: (self._read(run, rank, p) for p in parts))` and `state.cross` is fed
        part by part in the second pass, so that one part's records are alive at a time."""
        state.rebuilds += 1
        parts = _ev._parquet_parts(folder, rank)
        records: list[dict[str, Any]] = []
        for part in parts:
            records.extend(self._read(run, rank, part))
        state.judge = _ev.RankJudge(rank=rank, samples=False, **self.options)
        state.judge.feed(records)
        state.cross = RankCross(rank)
        state.cross.feed(records)
        state.read = {part.relative_to(folder).as_posix() for part in parts}

    def _read(self, run: str, rank: int, part: Path) -> list[dict[str, Any]]:
        if self._stop is not None and self._stop.is_set():
            raise _Stopped  # a stop asked in the middle of a rank: what it read so far is dropped
        records = _ev._checked_part(part)
        said = {"run": run, "rank": rank, "part": part.name, "records": len(records)}
        if PART_READS is not None:
            PART_READS.append(said)
        where = os.environ.get(PART_READS_ENV)
        if where:
            with open(where, "a", encoding="utf-8") as out:
                out.write(json.dumps(said) + "\n")
        return records

    def _newest_read(self, folder: Path, state: _Rank) -> tuple[int, int] | None:
        """The attempt and last step of the newest part fed, by their names and the rank's stored order."""
        order = _ev.stored_attempt_order(folder)[0]
        best: tuple[Any, ...] | None = None
        for name in state.read:
            directory, _, file_name = name.rpartition("/")
            key, _, value = directory.partition("=")
            match = _ev._PART_NAME.search(file_name)
            number = _ev._attempt_number(value) if key == "attempt" else None
            if match is None or number is None:
                continue
            ranked = (_ev._attempt_place(order, number), int(match.group(2)), number)
            if best is None or ranked > best:
                best = ranked
        return (best[2], best[1]) if best is not None else None

    def report(self, folder: Path, state: _Rank) -> dict[str, Any] | None:
        """The rank's report now, or None when nothing was judged."""
        judge = state.judge
        newest = self._newest_read(folder, state)
        if judge is None or newest is None or not getattr(judge, "count", 0):
            return None
        made = report_from_evidence(judge.evidence(), attempt=newest[0], last_step=newest[1], steps=judge.count,
                                    rebuilds=state.rebuilds, moe_flagged=judge.moe_flagged())
        checks = {item.get("check") for item in made["not_checked"]}
        made["not_checked"].extend(dict(item) for item in _SERVER_NOT_CHECKED if item["check"] not in checks)
        return made

    def _report(self, run: str, rank: int, folder: Path, state: _Rank) -> None:
        made = self.report(folder, state)
        if made is None:
            state.pending = False
            return
        path = f"/v1/judge/runs/{_quote(run)}/ranks/{rank}/report"
        status, code, message = self.put(path, report_body(made))
        where = f"run {run} rank {rank}"
        if status == 204:
            state.pending = False
            self._said.pop(("put", run, rank), None)
        elif status == 409 and code == "report_before_held":
            # J7: the server holds a later report than this judge's (another judge's, or one made before a
            # restart from parts since replaced): what is judged here is dropped and made again from the first part.
            state.rebuilds += 1
            state.drop()
            self._say(("put", run, rank), f"{where}: the server holds a later report ({message}); judged again"
                      " from its first part")
        else:
            self._say(("put", run, rank), f"{where}: the report was not taken ({status or 'no answer'} {code}:"
                      f" {message}); tried again at the next look")

    def _cross_rank(self, run: str, run_folder: Path) -> None:
        crosses: dict[int, RankCross] = {}
        for (named, rank), state in sorted(self.ranks.items()):
            if named != run:
                continue
            if state.cross is None and state.skipped is not None:
                # Left alone at the start (J4): its parts read for the run's object only.
                folder = run_folder / f"rank={rank}"
                cross = RankCross(rank)
                for part in _ev._parquet_parts(folder, rank):
                    cross.feed(self._read(run, rank, part))
                state.cross, state.cross_only = cross, True
            if state.cross is None:
                return  # a rank being judged again: the object waits for it (still dirty)
            crosses[rank] = state.cross
        body = report_body(cross_rank_object(crosses, float(self.options["drift_tolerance"])))
        status, code, message = self.put(f"/v1/judge/runs/{_quote(run)}/cross-rank", body)
        if status == 204:
            self.dirty.discard(run)
            self._said.pop(("cross", run), None)
        else:
            self._say(("cross", run), f"run {run}: the cross-rank object was not taken ({status or 'no answer'} {code}:"
                      f" {message}); tried again at the next look")

    # --- the intake -------------------------------------------------------------------------------

    def put(self, path: str, body: bytes) -> tuple[int, str, str]:
        """One PUT on a connection of its own (every intake answer closes it): the status, the error's code and
        message (empty for 204), or `(0, "unreachable", why)`. `http.client`, not `urllib`, so that no proxy
        setting of the environment ever sees the token."""
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.putrequest("PUT", path, skip_host=True, skip_accept_encoding=True)
            connection.putheader("Host", self.address)
            connection.putheader("Authorization", f"Bearer {self.token}")
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(len(body)))
            connection.endheaders(body)
            response = connection.getresponse()
            data = response.read()
            status = response.status
        except (OSError, http.client.HTTPException) as error:
            return 0, "unreachable", str(error) or type(error).__name__
        finally:
            connection.close()
        if status == 204:
            return status, "", ""
        try:
            error = json.loads(data)["error"]
            return status, str(error.get("code", "")), str(error.get("message", ""))
        except (ValueError, KeyError, TypeError, AttributeError):
            return status, "", data[:200].decode("utf-8", "replace")

    def _say(self, key: Any, line: str) -> None:
        """Log `line` unless it is what was said last for `key`: a rank whose PUT fails the same way at every
        look is one line, not one a look."""
        if self._said.get(key) != line:
            self._said[key] = line
            self.log(line)


def _quote(text: str) -> str:
    from urllib.parse import quote

    return quote(text, safe="")


# --- the command -----------------------------------------------------------------------------------

USAGE = """usage: python -m tensorquill serve [--judge-interval SECONDS] <tensorquill-server's own flags>

Starts tensorquill-server as a child with --no-detect, an HTTP listener (--http-listen 127.0.0.1:50052
unless you give --http-listen) and a fresh token for its judge intake, passes its lines through as
they are, and judges the store it writes with the Python detectors in this process, handing every
rank's report and each run's cross-rank object to it. The store must be on local disk. Stop it with
Ctrl-C or SIGTERM: the server is stopped and its exit status is this command's. Needs pyarrow
(""" + FLIGHT_EXTRA + """).

  --judge-interval SECONDS  how often the judge looks at the store (default 2)

The server's own flags follow (tensorquill-server --help):
"""

# Started beside the server, with the read end of a pipe whose write end only this process holds: when this
# process ends without saying "done" (SIGKILL, a crash), the pipe ends, and the server is stopped, by SIGTERM
# and after 30 s by SIGKILL. macOS has no parent-death signal, and the server has no flag to watch its parent.
_REAPER = """
import os, signal, sys, time
pid = int(sys.argv[1])
signal.signal(signal.SIGINT, signal.SIG_IGN)
said = sys.stdin.buffer.read()
if said.startswith(b"done"):
    sys.exit(0)
try:
    os.kill(pid, signal.SIGTERM)
except ProcessLookupError:
    sys.exit(0)
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        sys.exit(0)
    time.sleep(0.1)
try:
    os.kill(pid, signal.SIGKILL)
except ProcessLookupError:
    pass
"""

_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]+)://")
_START_HTTP = "tensorquill-server http on "
_STORE_LINE = re.compile(r"^tensorquill-server: records .*, store (.+)$")


def _say(line: str) -> None:
    print(f"python -m tensorquill serve: {line}", file=sys.stderr, flush=True)


def _flag_value(args: list[str], name: str) -> tuple[bool, str | None]:
    """Whether `name` is among `args` (as `--name`, `--name VALUE` or `--name=VALUE`) and its last value."""
    found, value = False, None
    for index, arg in enumerate(args):
        if arg == name:
            found = True
            value = args[index + 1] if index + 1 < len(args) else None
        elif arg.startswith(name + "="):
            found, value = True, arg[len(name) + 1:]
    return found, value


def local_store(store: str) -> Path | None:
    """The folder of a store the server names `store` (`--store` or its start line), or None when it is not on
    local disk: `file://` is a folder, any other scheme (`s3://`, `gs://`) is not, and a plain path is one."""
    matched = _SCHEME.match(store)
    if matched is None:
        return Path(store)
    if matched.group(1).lower() != "file":
        return None
    from urllib.parse import unquote, urlparse

    return Path(unquote(urlparse(store).path))


def _server_args(argv: list[str]) -> tuple[list[str], float]:
    """`argv` without `--judge-interval`, and its value."""
    out: list[str] = []
    interval = DEFAULT_INTERVAL
    skip = False
    for index, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg == "--judge-interval":
            if index + 1 >= len(argv):
                raise ValueError("--judge-interval needs a number of seconds")
            interval, skip = float(argv[index + 1]), True
        elif arg.startswith("--judge-interval="):
            interval = float(arg.split("=", 1)[1])
        else:
            out.append(arg)
    if not (math.isfinite(interval) and interval > 0):
        raise ValueError(f"--judge-interval must be a number of seconds above 0, got {interval}")
    return out, interval


def _status(address: str) -> dict[str, Any] | None:
    host, port = _address_parts(address)
    connection = http.client.HTTPConnection(host, port, timeout=5)
    try:
        connection.putrequest("GET", "/v1/status", skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", address)
        connection.endheaders()
        response = connection.getresponse()
        body = response.read()
        return json.loads(body) if response.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        connection.close()


class _Child:
    """The server as a child: its two streams passed through line by line, as they are, and what its start
    lines say (the read API's address, and the store a --records server chose)."""

    def __init__(self, command: list[str], env: Mapping[str, str]) -> None:
        self.address: str | None = None
        self.store: str | None = None
        self.started = threading.Event()  # the read API's start line came, or the server ended
        self.ended = threading.Event()
        # A session of its own: a Ctrl-C at the terminal reaches this process alone, which stops the server once.
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, env=dict(env), start_new_session=True)
        self._threads = [
            threading.Thread(target=self._pass, args=(self.process.stdout, sys.stdout, True), daemon=True),
            threading.Thread(target=self._pass, args=(self.process.stderr, sys.stderr, False), daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        threading.Thread(target=self._wait, daemon=True).start()

    def _pass(self, stream: Any, out: Any, is_stdout: bool) -> None:
        target = getattr(out, "buffer", None)
        for line in iter(stream.readline, b""):
            try:
                if target is not None:
                    target.write(line)
                else:
                    out.write(line.decode("utf-8", "replace"))
                out.flush()
            except (OSError, ValueError):
                pass
            text = line.decode("utf-8", "replace").rstrip("\r\n")
            if is_stdout and text.startswith(_START_HTTP) and self.address is None:
                self.address = text[len(_START_HTTP):].strip()
                self.started.set()
            elif not is_stdout and self.store is None:
                found = _STORE_LINE.match(text)
                if found:
                    self.store = found.group(1)
        stream.close()

    def _wait(self) -> None:
        self.process.wait()
        for thread in self._threads:
            thread.join(5)
        self.ended.set()
        self.started.set()

    def stop(self, timeout: float = 120.0) -> int:
        """SIGTERM, a wait of `timeout` seconds, then SIGKILL; the exit status as a shell gives it."""
        if self.process.poll() is None:
            try:
                self.process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            _say(f"tensorquill-server did not stop within {timeout:g} s of SIGTERM; killing it")
            self.process.kill()
            self.process.wait()
        self.ended.wait(10)
        return _exit_status(self.process.returncode)


def _exit_status(code: int | None) -> int:
    if code is None:
        return 1
    return 128 - code if code < 0 else code


def serve_main(argv: list[str]) -> int:
    """`python -m tensorquill serve [--judge-interval S] <server flags>` (one-engine contract J1): the server as a
    child and the judge in this process. Returns the exit status.

    Decisions, with why: a `--no-detect` given is taken (it is what this command gives); a
    `TENSORQUILL_JUDGE_TOKEN` in the environment is not used, and said so: the child gets a fresh token, so no
    other process holds the intake's token unless it reads this process's child's environment; `--thresholds` is
    passed to the server and judged by here. A store that is not on local disk is refused before anything starts.
    The server's lines are passed through unchanged; this command's own lines start with
    `python -m tensorquill serve:` and the judge's with `tensorquill judge:`."""
    if any(arg in ("-h", "--help") for arg in argv):
        print(USAGE, flush=True)
        from .server_detect import find_binary

        binary = find_binary()
        if binary and os.path.isfile(binary):
            return subprocess.call([binary, "--help"])
        return 0
    try:
        args, interval = _server_args(argv)
    except ValueError as error:
        _say(str(error))
        return 2
    thresholds: dict[str, Any] = {}
    given, text = _flag_value(args, "--thresholds")
    if given:
        try:
            thresholds = json.loads(text or "")
            if not isinstance(thresholds, dict):
                raise ValueError("not a JSON object")
            _checked_thresholds(thresholds)
        except ValueError as error:
            _say(f"--thresholds: {error}")
            return 2
    store_given, store_text = _flag_value(args, "--store")
    store: Path | None = None
    if store_given and store_text:
        store = local_store(store_text)
        if store is None:
            _say(f"the judge reads a store on local disk in this version, and {store_text} is not one (cloud stores are"
                 " judged from 0.2.0)")
            return 2
    from .server_detect import find_binary

    binary = find_binary()
    if not binary or not os.path.isfile(binary):
        _say(f"tensorquill-server was not found ({binary or 'not on PATH, and TENSORQUILL_SERVER_BIN is not set'}):"
             " pip install tensorquill-server, or build it (cargo build in server/) and set TENSORQUILL_SERVER_BIN")
        return 2
    try:
        import pyarrow.parquet  # noqa: F401  # the judge reads the server's Parquet parts
    except ImportError:
        _say(f"the judge reads the server's Parquet parts with pyarrow, which is not installed: {FLIGHT_EXTRA}")
        return 2
    command = [binary, *args]
    if "--no-detect" not in args:
        command.append("--no-detect")
    if not _flag_value(args, "--http-listen")[0] and "--ui" not in args:
        command += ["--http-listen", DEFAULT_HTTP]
    env = dict(os.environ)
    if env.get(TOKEN_ENV):
        _say(f"{TOKEN_ENV} is set in this environment and is not used: the server gets a fresh token of its own")
    token = secrets.token_urlsafe(32)
    env[TOKEN_ENV] = token

    stop = threading.Event()
    signalled: list[int] = []
    child: _Child | None = None

    def on_signal(number: int, _frame: Any) -> None:
        signalled.append(number)
        stop.set()
        if child is not None and child.process.poll() is None:
            try:
                child.process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    previous = {number: signal.signal(number, on_signal) for number in (signal.SIGINT, signal.SIGTERM)}
    reaper: subprocess.Popen[bytes] | None = None
    try:
        child = _Child(command, env)
        reaper = subprocess.Popen([sys.executable, "-I", "-c", _REAPER, str(child.process.pid)], stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        # The read API's start line, or the server's end (a refusal at its start, --version, a port in use).
        while not child.started.wait(0.2):
            if stop.is_set():
                break
        if child.ended.is_set() or child.address is None:
            code = child.stop()
            if not signalled and code != 0:
                _say(f"tensorquill-server stopped at its start (exit status {code})")
            return code
        deadline = time.monotonic() + 60
        status = None
        while not stop.is_set() and not child.ended.is_set() and time.monotonic() < deadline:
            status = _status(child.address)
            if status is not None and status.get("judge_intake") is True:
                break
            status = None
            stop.wait(0.1)
        if signalled:
            return child.stop()
        if child.ended.is_set():
            code = child.stop()
            _say(f"tensorquill-server stopped at its start (exit status {code})")
            return code or 1
        if status is None:
            _say("the server's judge intake did not come on within 60 s (/v1/status judge_intake): stopping it")
            child.stop()
            return 1
        if store is None:
            for _ in range(50):
                if child.store is not None:
                    break
                time.sleep(0.1)
            store = local_store(child.store) if child.store is not None else None
            if store is None:
                _say(f"the server's store ({child.store or 'not named on its start lines'}) is not a folder on local"
                     " disk: stopping it")
                child.stop()
                return 2
        judge = Judge(store, child.address, token, thresholds=thresholds)
        threading.Thread(target=lambda: (child.ended.wait(), stop.set()), daemon=True).start()
        failed = ""
        while not stop.is_set():
            try:
                judge.look(stop)
                failed = ""
            except Exception as error:  # a fault of the judge itself: said once, and the next look tries again
                said = f"a look at the store failed ({type(error).__name__}: {error}); tried again at each look"
                if said != failed:
                    _say(said)
                failed = said
            stop.wait(interval)
        if signalled:
            return child.stop()
        code = child.stop()
        _say(f"tensorquill-server stopped while the judge ran (exit status {code}): the judge stops with it")
        return code or 1
    finally:
        if child is not None and child.process.poll() is None:
            child.stop()
        if reaper is not None and reaper.stdin is not None:
            try:
                reaper.stdin.write(b"done")
                reaper.stdin.close()
            except OSError:
                pass
            try:
                reaper.wait(5)
            except subprocess.TimeoutExpired:
                reaper.kill()
        for number, handler in previous.items():
            signal.signal(number, handler)
