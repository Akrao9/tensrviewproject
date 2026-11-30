"""Detectors over the `data` and `checkpoint` fields (see `data.py`): the reference for the
Rust ones in `server/src/detect.rs`.

Each per-rank detector is one forward pass over the records in step order, holding only
what the server's stream holds, so any prefix of a run gives the incidents the whole run
gives up to there. An incident dated before the row that makes it (a stall's or an epoch's
first step) is never dated again.

- `data_stalled`: steps go on but the data does not: `DATA_STALL_STEPS` recorded steps in a
  row drew no batch, or drew the batch the step before drew.
- `epoch_order_repeated`: a pass over the data draws its first batches in the order the pass
  before drew them, while the loader is not known to keep its order (`shuffle` is not
  False): a `DistributedSampler` whose `set_epoch` is never called.
- `duplicate_batches`: two ranks that read different shares of the data drew the same batch
  at the same step. Cross-rank: `detect_duplicate_batches` reads every rank; the server
  writes it into the run's `watchdog.json`.
- `resume_data_mismatch` and `resume_incomplete`: judged at the first step of each resumed
  attempt, as `resume_lr_change` is. The first compares the batch drawn there with the run's
  history (the same step when an earlier attempt reached it, else the step where that batch
  was drawn before: repeated or skipped). The second says what the resume did not bring
  back: components the checkpoint did not hold, an optimizer that starts empty or with its
  step counter at 1, a scheduler whose `last_epoch` is far from the step, a loss scale back
  at its initial value, and, where the load compared the checkpoint's tensors with the model
  (`tensors`, CHECKPOINT_TENSOR_CONTRACT.md), trainable tensors not in it or held with another
  shape. Both are observations: some resumes do these things on purpose.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from typing import Any

DATA_STALL_STEPS = 3  # recorded steps in a row with no new batch
ORDER_MIN_BATCHES = 3  # an epoch's first batches that must match the previous epoch's
ORDER_COMPARE = 64  # positions of each epoch kept for the comparison
DUPLICATE_WINDOW = 4096  # each rank's most recent hashed steps compared across ranks
SCHEDULER_SLACK = 1  # `last_epoch` may differ from the resume step by this much
CHANGES_LISTED = 5


def _data(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    data = record.get("data")
    return data if isinstance(data, Mapping) else None


def _int(value: Any) -> int | None:
    """A whole number, as Rust's `int` (`detect/data.rs`) reads one: an integer that is an `i64`. A
    bool is none, and so is an integer outside `i64` (such as 10**400 or 2**64), as `_count` in
    `evidence_system.py` reads a count. The author (Nov 27, 2026): "bound Python's
    `data_checks._int` at int64, as its sibling `_count` already is. No capture writes such a
    number." Until then Python kept any integer, and the engines differed on one past `i64`."""
    if isinstance(value, int) and not isinstance(value, bool) and -(2**63) <= value < 2**63:
        return value
    return None


def _hash(data: Mapping[str, Any]) -> str | None:
    value = data.get("batch_hash")
    return value if isinstance(value, str) and value else None


def hash_kind(digest: str) -> str:
    """The encoding a batch hash was made with: the text before its first `:` (`"v2"`), or `""`
    for a hash with none, which the writer before that prefix wrote (`data.py`). Equal batches
    hashed by two encodings give two different hashes, so only hashes of one kind are compared
    (C16, Nov 19, 2026). A pair of two kinds is not compared: never a match and never a
    difference. Every detector here asks one of two things of two hashes: whether they are
    equal (a stall, an epoch's order, a duplicate), which a pair of two kinds never is: it is
    treated as a step without a hash is (a stall's stretch and an epoch's comparison end there),
    and a rank is among a duplicate's `ranks_compared` only when another rank wrote a hash of a
    kind it wrote too; or whether they differ (a resume), which `_compare_data` asks only of
    one kind, and a resume of two kinds is listed under `not_checked` (`KINDS_DIFFER`)."""
    kind, colon, _ = digest.partition(":")
    return kind if colon else ""


# A resume whose two sides hold hashes of different kinds, as `not_checked` gives it: the same
# words in the Rust reader (server/src/detect/data.rs).
KINDS_DIFFER = "the batch hashes before and after the resume are of different kinds"


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _number(value: Any) -> float | None:
    """A finite number, else None; a bool is not a number. An integer too large for a float is None
    too, as `evidence._finite` reads it and the Rust detectors read it (`detect/extra_json.rs`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _by_step(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(records, key=lambda r: int(r["step"]))


def detect_data_stalled(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The first stretch of `DATA_STALL_STEPS` recorded steps that drew no new batch.

    A record without `data` (capture not on yet, or a hand-made record) ends a stretch and
    tells nothing. `same_batch` needs the hashes; `no_batch` only the count.
    """
    return DataStalled().feed(_by_step(records)).result()


class DataStalled:
    """`detect_data_stalled`'s state, fed records in step order: the stretch so far and the hash
    before; the incident once found, after which nothing more is read."""

    __slots__ = ("run", "first", "reason", "previous", "found")

    def __init__(self) -> None:
        self.run, self.first, self.reason, self.previous = 0, 0, "", None
        self.found: dict[str, Any] | None = None

    def result(self) -> dict[str, Any] | None:
        return dict(self.found) if self.found is not None else None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "DataStalled":
        if self.found is not None:
            return self
        run, first, reason, previous = self.run, self.first, self.reason, self.previous
        for record in records:
            data = _data(record)
            if data is None:
                run, previous = 0, None
                continue
            batches, digest = _int(data.get("batches")), _hash(data)
            if digest is not None and previous is not None and hash_kind(digest) != hash_kind(previous):
                digest = None  # two kinds: as a step without a hash (C16)
            if batches == 0:
                why = "no_batch"
            elif batches is not None and batches > 0 and digest is not None and digest == previous:
                why = "same_batch"
            else:
                why = None
            if batches is not None and batches > 0:
                previous = digest
            if why is None:
                run = 0
                continue
            if run == 0:
                first, reason = int(record["step"]), why
            run += 1
            if run == DATA_STALL_STEPS:
                incident: dict[str, Any] = {
                    "kind": "data_stalled", "step": first, "reason": reason, "through_step": int(record["step"]),
                }
                if reason == "same_batch":
                    incident["batch_hash"] = previous
                self.found = incident
                break
        self.run, self.first, self.reason, self.previous = run, first, reason, previous
        return self

def detect_epoch_order_repeated(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The first pass whose first batches repeat the previous pass's order.

    Steps that drew batches with an `epoch` are read; a pass is compared with the one
    numbered just before it, position by position from its start, up to `ORDER_COMPARE`
    positions. It is reported once `min(ORDER_MIN_BATCHES, length of the previous pass)`
    positions matched with no mismatch, among them two different batches (so at least two; a
    loader that draws one batch over and over is `data_stalled`). A pass recorded with
    `shuffle` False is meant to keep its order and is not compared.
    """
    return EpochOrder().feed(_by_step(records)).result()


class EpochOrder:
    """`detect_epoch_order_repeated`'s state, fed records in step order: the pass being read and
    the one before it (at most `ORDER_COMPARE` batch hashes each); the incident once found, after
    which nothing more is read."""

    def __init__(self) -> None:
        self.epoch: int | None = None
        self.current: list[str | None] = []
        self.count = self.first = 0
        self.shuffle: bool | None = None
        self.sampler_epoch: int | None = None
        self.previous: list[str | None] | None = None
        self.previous_count = 0
        self.previous_epoch: int | None = None
        self.previous_sampler: int | None = None
        self.equal = True
        self.found: dict[str, Any] | None = None

    def result(self) -> dict[str, Any] | None:
        return dict(self.found) if self.found is not None else None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "EpochOrder":
        if self.found is not None:
            return self
        epoch, current, count, first, shuffle, sampler_epoch = (
            self.epoch, self.current, self.count, self.first, self.shuffle, self.sampler_epoch)
        previous, previous_count, previous_epoch, previous_sampler, equal = (
            self.previous, self.previous_count, self.previous_epoch, self.previous_sampler, self.equal)
        for record in records:
            data = _data(record)
            if data is None or not ((_int(data.get("batches")) or 0) > 0):
                continue
            number = _int(data.get("epoch"))
            if number is None:
                continue
            digest = _hash(data)
            if number != epoch:
                if epoch is not None and number == epoch + 1:
                    previous, previous_count, previous_epoch, previous_sampler = current, count, epoch, sampler_epoch
                else:
                    previous = None
                epoch, current, count, first, equal = number, [], 0, int(record["step"]), True
                shuffle, sampler_epoch = _bool(data.get("shuffle")), _int(data.get("sampler_epoch"))
            position = count
            count += 1
            if position < ORDER_COMPARE:
                current.append(digest)
            if previous is None or not equal or shuffle is False or position >= ORDER_COMPARE:
                continue
            # A position of another kind ends the comparison, as one without a hash does (C16).
            if digest is None or position >= len(previous) or previous[position] != digest:
                equal = False
                continue
            needed = min(ORDER_MIN_BATCHES, previous_count)
            if position + 1 >= needed and len(set(current)) > 1:
                self.found = {
                    "kind": "epoch_order_repeated",
                    "step": first,
                    "epoch": epoch,
                    "previous_epoch": previous_epoch,
                    "batches_compared": position + 1,
                    "shuffle": shuffle,
                    "sampler_epoch": sampler_epoch,
                    "previous_sampler_epoch": previous_sampler,
                    "through_step": int(record["step"]),
                }
                break
        self.epoch, self.current, self.count, self.first, self.shuffle, self.sampler_epoch = (
            epoch, current, count, first, shuffle, sampler_epoch)
        self.previous, self.previous_count, self.previous_epoch, self.previous_sampler, self.equal = (
            previous, previous_count, previous_epoch, previous_sampler, equal)
        return self

def _hashed_steps(records: list[dict[str, Any]]) -> dict[int, list[tuple[int, int, str]]]:
    """Each rank's steps that drew a hashed batch: `(step, data share, hash)`, in step order."""
    by_rank: dict[int, list[tuple[int, int, str]]] = {}
    for record in _by_step(records):
        data = _data(record)
        digest = _hash(data) if data is not None else None
        if data is None or digest is None or not ((_int(data.get("batches")) or 0) > 0):
            continue
        rank = int(record.get("rank", 0))
        share = _int(data.get("data_rank"))
        by_rank.setdefault(rank, []).append((int(record["step"]), rank if share is None else share, digest))
    return by_rank


def _ranks_compared(by_rank: Mapping[int, list[tuple[int, int, str]]]) -> list[int]:
    """The ranks a comparison is made for: each that wrote, among its last `DUPLICATE_WINDOW`
    hashed steps, a hash of a kind another rank wrote there too. Hashes of two kinds are never
    compared (C16, Nov 19, 2026: every rank with a hash was listed, which claimed comparisons
    across an encoding change that were never made). A lone rank with hashed batches is not
    listed: it was compared with no other rank (STEP_AND_EVIDENCE_CONTRACT.md, section 2, "one
    rank observed, zero peers compared"), as the server's `ranks_compared` has it."""
    kinds = {rank: {hash_kind(digest) for _, _, digest in rows[-DUPLICATE_WINDOW:]} for rank, rows in by_rank.items()}
    return sorted(rank for rank in by_rank if any(kinds[rank] & kinds[other] for other in by_rank if other != rank))


def detect_duplicate_batches(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Steps at which ranks reading different shares of the data drew the same batch.

    `records` are several ranks' (after `resolve_attempts`). Each rank's last
    `DUPLICATE_WINDOW` steps with a `batch_hash` are compared; ranks with the same
    `data_rank` (a tensor-parallel group reading one share) are meant to match and are not a
    duplicate. The rank's own number stands in when `data_rank` is not recorded.
    """
    by_rank = _hashed_steps(records)
    if len(by_rank) < 2:
        return None
    compared = _ranks_compared(by_rank)
    if not compared:
        return None
    at: dict[int, list[tuple[int, int, str]]] = {}
    for rank, rows in by_rank.items():
        for step, share, digest in rows[-DUPLICATE_WINDOW:]:
            at.setdefault(step, []).append((rank, share, digest))
    first: tuple[int, list[int]] | None = None
    duplicated = 0
    for step in sorted(at):
        groups: dict[str, list[tuple[int, int]]] = {}
        for rank, share, digest in at[step]:
            groups.setdefault(digest, []).append((rank, share))
        involved = sorted(
            {rank for group in groups.values() if len({share for _, share in group}) > 1 for rank, _ in group}
        )
        if involved:
            duplicated += 1
            if first is None:
                first = (step, involved)
    if first is None:
        return None
    return {
        "kind": "duplicate_batches",
        "step": first[0],
        "ranks": first[1],
        "duplicated_steps": duplicated,
        "ranks_compared": compared,
    }


# --- resumes -------------------------------------------------------------------------------


def _lookup(history: Mapping[int, tuple[str | None, int]], digest: str, resumed_at: int) -> int | None:
    """The step nearest `resumed_at` (the earlier one on a tie) at which the history drew `digest`."""
    before = max((s for s, (h, _) in history.items() if h == digest and s < resumed_at), default=None)
    after = min((s for s, (h, _) in history.items() if h == digest and s > resumed_at), default=None)
    if before is None:
        return after
    if after is None or resumed_at - before <= after - resumed_at:
        return before
    return after


def _compare_data(
    history: Mapping[int, tuple[str | None, int]], new: str | None, resumed_at: int
) -> dict[str, Any] | str | None:
    known = {s: v for s, v in history.items() if v[0] is not None}
    if new is None:
        return "no batch hash recorded at the first step of the resumed attempt" if known else None
    if not known:
        return "no batch hash recorded in the earlier attempts"
    # Only hashes of the resumed batch's encoding are compared with it (`hash_kind`).
    kind = hash_kind(new)
    other = known.get(resumed_at)
    if other is not None and hash_kind(other[0]) != kind:  # type: ignore[arg-type]
        return KINDS_DIFFER
    known = {s: v for s, v in known.items() if hash_kind(v[0]) == kind}  # type: ignore[arg-type]
    if not known:
        return KINDS_DIFFER
    expected = known.get(resumed_at)
    if expected is not None and expected[0] == new:
        return None
    matched = _lookup(known, new, resumed_at)
    if matched is None and expected is None:
        return (
            "the earlier attempts ended before the resume step and drew the resumed batch nowhere: a resume that"
            " repeats no batch looks the same as one that skips"
        )
    finding = "differs" if matched is None else ("repeated" if matched < resumed_at else "skipped")
    return {
        "basis": "same_step" if expected is not None else "lookup",
        "finding": finding,
        "resumed_hash": new,
        "expected_hash": expected[0] if expected is not None else None,
        "matched_step": matched,
        "batches_apart": None if matched is None else abs(resumed_at - matched),
        "previous_attempt": (expected if expected is not None else known[matched])[1],  # type: ignore[index]
    }


def _expected_components(lr_varies: bool, scale_seen: bool) -> list[str]:
    return ["model", "optimizer", *(["scheduler"] if lr_varies else []), *(["scaler"] if scale_seen else []), "rng", "data"]


def _state_findings(
    first: Mapping[str, Any],
    resumed_at: int,
    run_start: int,
    saved: tuple[int, Mapping[str, Any]] | None,
    lr_varies: bool,
    first_scale: float | None,
    previous_scale: float | None,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    """What a resume did not bring back, where the list came from, and whether anything was checked."""
    checkpoint = first.get("checkpoint") if isinstance(first.get("checkpoint"), Mapping) else {}
    findings: list[dict[str, Any]] = []
    checked = False
    load = checkpoint.get("load")
    manifest, source = (load, "load") if isinstance(load, Mapping) else (
        (saved[1], "save") if saved is not None else (None, None)
    )
    if manifest is not None:
        checked = True
        components = manifest.get("components") if isinstance(manifest.get("components"), Mapping) else {}
        for name in _expected_components(lr_varies, first_scale is not None):
            if name not in components:
                # Which entry is the model's state is found by a rule over names and keys, which can
                # miss one that is there: not found is not absent (STEP_AND_EVIDENCE_CONTRACT.md,
                # section 4). `missing` stays for the other components.
                findings.append({"component": name, "finding": "not_identified" if name == "model" else "missing"})
        optimizer = components.get("optimizer")
        if isinstance(optimizer, Mapping) and _int(optimizer.get("entries")) == 0:
            findings.append({"component": "optimizer", "finding": "empty_in_checkpoint"})
        scheduler = components.get("scheduler")
        last_epoch = _int(scheduler.get("last_epoch")) if isinstance(scheduler, Mapping) else None
        if last_epoch is not None and abs(last_epoch - resumed_at) > SCHEDULER_SLACK:
            findings.append({"component": "scheduler", "finding": "position", "last_epoch": last_epoch})
    snapshot = checkpoint.get("optimizer")
    if isinstance(snapshot, Mapping):
        checked = True
        before, after = _int(snapshot.get("entries_before")), _int(snapshot.get("entries_after"))
        step_after = _number(snapshot.get("step_after"))
        if before == 0 and after is not None and after > 0:
            findings.append({"component": "optimizer", "finding": "empty", "entries_after": after})
        elif step_after is not None and step_after <= 1 and resumed_at - run_start > 1:
            findings.append({"component": "optimizer", "finding": "step_reset", "step_after": step_after})
    scale = _number(first.get("grad_scale"))
    if scale is not None and first_scale is not None and previous_scale is not None:
        checked = True
        if scale == first_scale and previous_scale != first_scale:
            findings.append({"component": "scaler", "finding": "initial_scale", "scale": scale,
                             "expected_scale": previous_scale})
    # Then the tensors the load compared with the model (CHECKPOINT_TENSOR_CONTRACT.md, section 4):
    # from a load only, and only where it compared.
    tensors = load_tensors(load) if source == "load" else None
    if tensors is not None and tensors.get("state") == "compared":
        for key, finding in TENSOR_FINDINGS:
            listed = tensor_list(tensors.get(key))
            if listed is not None:
                findings.append({"component": "model", "finding": finding, **listed_as(listed, "tensors")})
    return findings, source, checked


# The lists of a load's `tensors` that raise, and the finding each gives; the five the evidence
# passes on (`missing_frozen`, `missing_buffers` and `unexpected` raise nothing).
TENSOR_FINDINGS = (("missing", "missing_tensors"), ("shape_differs", "shape_differs"))
TENSOR_LISTS = ("missing", "missing_frozen", "missing_buffers", "unexpected", "shape_differs")
_TENSOR_FIELDS = ("state", "why", "entry", "by", "model", "trainable", "checkpoint", "matched")


def load_tensors(load: Any) -> Mapping[str, Any] | None:
    """A load manifest's `tensors`, when it is an object."""
    tensors = load.get("tensors") if isinstance(load, Mapping) else None
    return tensors if isinstance(tensors, Mapping) else None


TENSOR_COUNT_MAX = 2**63 - 1  # the largest count the server can hold; a larger one is not read


def tensor_list(value: Any) -> tuple[int, list[Any]] | None:
    """A list of `tensors` as `(count, names)`, read only when it is an object whose `count` is a
    whole number as `_int` reads one (never a float, a boolean or a string), above 0 and not above
    `TENSOR_COUNT_MAX`; names that are not a list are read as none, and the list is still read.
    Of a list of names only the strings are kept."""
    if not isinstance(value, Mapping):
        return None
    count = _int(value.get("count"))
    if count is None or not 0 < count <= TENSOR_COUNT_MAX:
        return None
    names = value.get("names")
    # A tensor's name is a string: anything else in the list is dropped, as the server drops it
    # (found at the wave's merge, where the two engines differed on `["a", 7, None, "b"]`).
    return count, [name for name in names if isinstance(name, str)] if isinstance(names, list) else []


def listed_as(listed: tuple[int, list[Any]], names_key: str) -> dict[str, Any]:
    return {"count": listed[0], names_key: listed[1]}


def tensor_entry(step: int, rank: Any, attempt: Any, tensors: Mapping[str, Any]) -> dict[str, Any] | None:
    """The evidence's `checkpoint_tensors` entry for one judged resume: its step, rank and attempt,
    the fields the record has, and each list read as its count and names. None when `state` is
    neither `compared` nor `unavailable`."""
    if tensors.get("state") not in ("compared", "unavailable"):
        return None
    out: dict[str, Any] = {"step": step, "rank": rank, "attempt": attempt}
    out.update({key: tensors[key] for key in _TENSOR_FIELDS if key in tensors})
    for key in TENSOR_LISTS:
        listed = tensor_list(tensors.get(key))
        if listed is not None:
            out[key] = listed_as(listed, "names")
    return out


def detect_resume_state(
    records: list[dict[str, Any]], *, not_checked: list[dict[str, Any]] | None = None,
    tensors: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """`resume_data_mismatch` and `resume_incomplete` over every attempt
    (`load_records(..., all_attempts=True)`), or None for either.

    At the first step S of each later attempt that resumed from a checkpoint (it starts after
    the run's first step; a restart of the numbering is `repeated_steps`), the run's history
    as it stood before that attempt (every earlier attempt with each rollback applied) is
    the reference. A resume that cannot be compared is listed in `not_checked`, only for a run
    that records the field at all, so a run without data or checkpoint capture adds nothing.
    Each judged resume whose load recorded a `tensors` object that is `compared` or
    `unavailable` is added to `tensors` (`tensor_entry`), whether or not anything fires.
    """
    by_rank: dict[Any, dict[int, dict[int, dict[str, Any]]]] = {}
    for record in records:
        attempts = by_rank.setdefault(record.get("rank", 0), {})
        attempts.setdefault(record.get("attempt", 0), {})[int(record["step"])] = record
    states = []
    for rank, attempts in sorted(by_rank.items(), key=lambda kv: str(kv[0])):
        state = ResumeState(rank)
        for attempt, steps in attempts.items():
            for step in sorted(steps):
                state.row(attempt, step, steps[step])
        states.append(state)
    if tensors is not None:
        tensors.extend(found for state in states for found in state.tensors)
    return resume_state_result(states, not_checked)


_NO_ATTEMPT = object()


class ResumeState:
    """`detect_resume_state`'s state for one rank, fed its rows attempt by attempt in the order the
    attempts first appear, each attempt's steps in order and each once (`row`). Kept per step, for
    the run's history as it stands (every earlier attempt with each rollback applied, and the attempt
    being read): the batch hash, the loss scale and the learning rates; and the checkpoint saves."""

    def __init__(self, rank: Any) -> None:
        self.rank = rank
        self.attempt: Any = _NO_ATTEMPT
        self.run_start = 0
        self.first_attempt = True
        # Whether the rows read so far (every row of the earlier attempts) had the field.
        self.seen_data = self.seen_checkpoint = False
        self.first_scale: float | None = None
        self.hashes: dict[int, tuple[str | None, Any]] = {}  # step -> (batch hash, attempt)
        self.scales: dict[int, float] = {}
        self.lrs: dict[int, tuple[float, ...]] = {}  # step -> learning rate, rolled back as the rest (DET-09)
        self.saves: list[tuple[int, Mapping[str, Any]]] = []  # (after_step, manifest), in the order written
        self.data_changes: list[dict[str, Any]] = []
        self.state_changes: list[dict[str, Any]] = []
        self.data_skipped: list[dict[str, Any]] = []
        self.state_skipped: list[dict[str, Any]] = []
        self.tensors: list[dict[str, Any]] = []

    def row(self, attempt: Any, step: int, record: Mapping[str, Any]) -> None:
        if self.attempt is _NO_ATTEMPT:
            self.attempt, self.run_start = attempt, step
        elif attempt != self.attempt:
            # A later attempt: this row is its first step.
            self.attempt, self.first_attempt = attempt, False
            self._resumed(attempt, step, record)
        if self.first_attempt and self.first_scale is None:
            self.first_scale = _number(record.get("grad_scale"))
        data = _data(record)
        self.seen_data = self.seen_data or data is not None
        self.seen_checkpoint = self.seen_checkpoint or isinstance(record.get("checkpoint"), Mapping)
        if data is not None and (_int(data.get("batches")) or 0) > 0:
            self.hashes[step] = (_hash(data), attempt)
        scale = _number(record.get("grad_scale"))
        if scale is not None:
            self.scales[step] = scale
        lr = record.get("lr")
        if isinstance(lr, list) and lr and all(_number(v) is not None for v in lr):
            self.lrs[step] = tuple(float(v) for v in lr)
        checkpoint = record.get("checkpoint")
        save = checkpoint.get("save") if isinstance(checkpoint, Mapping) else None
        if isinstance(save, Mapping):
            after = _int(save.get("after_step"))
            self.saves.append((step if after is None else after, copy.deepcopy(save)))  # not the caller's

    def _resumed(self, attempt: Any, resumed_at: int, first: Mapping[str, Any]) -> None:
        rank = self.rank
        if resumed_at > self.run_start:
            hashes, scales, saves = self.hashes, self.scales, self.saves
            data = _data(first)
            has_data = self.seen_data or data is not None
            has_checkpoint = self.seen_checkpoint or isinstance(first.get("checkpoint"), Mapping)
            result = _compare_data(hashes, _hash(data) if data is not None else None, resumed_at)
            if isinstance(result, str):
                if has_data:
                    self.data_skipped.append({"check": "resume_data", "step": resumed_at, "rank": rank, "reason": result})
            elif result is not None:
                self.data_changes.append({"step": resumed_at, "rank": rank, "attempt": attempt, **result})
            earlier = [s for s in scales if s <= resumed_at]
            previous_scale = scales[max(earlier)] if earlier else None
            saved = max((s for s in saves if s[0] < resumed_at), key=lambda s: s[0], default=None)
            if saved is not None:
                # The last one written among those after the same step.
                saved = [s for s in saves if s[0] == saved[0]][-1]
            findings, source, checked = _state_findings(
                first, resumed_at, self.run_start, saved, len(set(self.lrs.values())) > 1, self.first_scale,
                previous_scale,
            )
            loaded = load_tensors(first["checkpoint"].get("load")) if source == "load" else None
            if loaded is not None and (found := tensor_entry(resumed_at, rank, attempt, loaded)) is not None:
                self.tensors.append(found)
            if findings:
                change: dict[str, Any] = {"step": resumed_at, "rank": rank, "attempt": attempt, "source": source,
                                          "findings": findings}
                if source == "save":
                    change["saved_after_step"] = saved[0]  # type: ignore[index]
                self.state_changes.append(change)
            elif not checked and has_checkpoint:
                self.state_skipped.append({
                    "check": "resume_state", "step": resumed_at, "rank": rank,
                    "reason": "no checkpoint manifest, optimizer snapshot or loss scale recorded for this resume",
                })
        # This attempt rolls back whatever earlier attempts recorded from its first step on.
        self.hashes = {k: v for k, v in self.hashes.items() if k < resumed_at}
        self.scales = {k: v for k, v in self.scales.items() if k < resumed_at}
        self.lrs = {k: v for k, v in self.lrs.items() if k < resumed_at}
        self.saves = [s for s in self.saves if s[0] < resumed_at]


def resume_state_result(
    states: Iterable[ResumeState], not_checked: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """`detect_resume_state`'s two incidents from each rank's state, its `not_checked` entries
    added to `not_checked`: every rank's data entries, then every rank's state entries."""
    states = list(states)
    if not_checked is not None:
        not_checked.extend(copy.deepcopy(item) for state in states for item in state.data_skipped)
        not_checked.extend(copy.deepcopy(item) for state in states for item in state.state_skipped)

    def incident(kind: str, changes: list[dict[str, Any]], note: str) -> dict[str, Any] | None:
        if not changes:
            return None
        changes = sorted(changes, key=lambda c: c["step"])
        return {"kind": kind, "step": changes[0]["step"], "resumes": len(changes),
                "changes": copy.deepcopy(changes[:CHANGES_LISTED]), "note": note}

    return (
        incident("resume_data_mismatch", [c for state in states for c in state.data_changes],
                 "an observation: a resume that starts its epoch over on purpose repeats data too"),
        incident("resume_incomplete", [c for state in states for c in state.state_changes],
                 "an observation: a component left out or reset on purpose looks the same"),
    )
