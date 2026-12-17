"""Detectors over the `data` and `checkpoint` fields (see `data.py`).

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
  step counter at 1, a scheduler out of place (`_scheduler_position`), a loss scale back
  at its initial value, and, where the load compared the checkpoint's tensors with the model
  (`tensors`, CHECKPOINT_TENSOR_CONTRACT.md), trainable tensors not in it or held with another
  shape. Both are observations: some resumes do these things on purpose.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from .evidence_system import _count as _int
from .identity import check as _check_identity
from .identity import in_list

DATA_STALL_STEPS = 3
ORDER_MIN_BATCHES = 3
ORDER_COMPARE = 64
DUPLICATE_WINDOW = 4096
EMPTY_RANK_STEPS_LIMIT = 4096
SCHEDULER_SLACK = 1
CHANGES_LISTED = 5


def _data(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    data = record.get("data")
    return data if isinstance(data, Mapping) else None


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


KINDS_DIFFER = "the batch hashes before and after the resume are of different kinds"


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _number(value: Any) -> float | None:
    """A finite number, else None; a bool is not a number. An integer too large for a float is None
    too, as `evidence._finite` reads it."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _by_step(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(records, key=lambda r: int(r["step"]))


class DataStalled:
    """`data_stalled`: the first stretch of `DATA_STALL_STEPS` recorded steps that drew no new batch.

    A record without `data` (capture not on yet, or a hand-made record) ends a stretch and
    tells nothing. `same_batch` needs the hashes; `no_batch` only the count.

    The state, fed records in step order: the stretch so far and the hash before; the incident once
    found, after which nothing more is read. Also the first step that drew a batch, whether any
    such step carried a hash and whether any carried `epoch` (the loader was watched), for `not_checked_entry`
    and `name_not_judged`."""

    __slots__ = ("run", "first", "reason", "previous", "found", "first_drawn", "hashed", "watched")

    def __init__(self) -> None:
        self.run, self.first, self.reason, self.previous = 0, 0, "", None
        self.found: dict[str, Any] | None = None
        self.first_drawn: int | None = None
        self.hashed = False
        self.watched = False

    def result(self) -> dict[str, Any] | None:
        return dict(self.found) if self.found is not None else None

    def unhashed(self) -> bool:
        """Whether steps drew batches, no record of them carried a `batch_hash` and no incident was found: the
        `same_batch` half had nothing to compare."""
        return self.found is None and self.first_drawn is not None and not self.hashed

    def not_checked_entry(self) -> dict[str, Any] | None:
        """The `data_hash` entry of `not_checked` (validation finding, Dec 12, 2026): steps drew batches and no
        record of them carried a `batch_hash`, as with a loader whose `batch_sampler` is a plain list, so a stall
        that draws the same batch again (`same_batch`) could not be seen. Coverage `partial` and no `kinds`, as
        the `layers` entry with some module read: `data_stalled` stays `checked`, since steps that drew no batch
        (`no_batch`) are still judged. None once an incident is found, or when a step drew no batch at all or
        carried a hash.

        Raised only where the loader was watched: some record that drew a batch carries `epoch`, which
        `session.watch_loader` and the Hugging Face callback always write (and `session.data(epoch=...)` when given).
        A plain loop that notes batches with `session.data(batch=...)` and no indices, to count labels or reply
        endings, did not ask for batch identity, so its run is not degraded (narrowed in the join, Dec 12, 2026);
        `name_not_judged` still says `same_batch` was not looked for on the kind's own entry."""
        if not self.unhashed() or not self.watched:
            return None
        return {
            "check": "data_hash",
            "coverage": "partial",
            "step": self.first_drawn,
            "reason": "no record that drew a batch carries a batch hash, so data_stalled could not see the same "
                      "batch drawn again (same_batch); steps that drew no batch (no_batch) are still judged. To have it "
                      "looked for, pass ids= to session.watch_loader (a function from a batch to its sample IDs; "
                      "needed for an IterableDataset), or give the loader a sampler or batch_sampler that yields "
                      "indices rather than a plain list",
        }

    def name_not_judged(self, checks: dict[str, dict[str, Any]], not_checked: Iterable[Mapping[str, Any]]) -> None:
        """Name the stall that was not looked for on the `data_stalled` entry of `checks`, as `reasons_not_judged`
        (`["same_batch"]`), when the kind is not itself `unavailable` and either the `data_hash` entry of
        `not_checked` is there or no record that drew a batch carried a hash (a plain loop, which gets no entry), as
        `modules_not_judged` names an activation kind's modules."""
        check = checks.get("data_stalled")
        if (isinstance(check, dict) and check.get("value") != "unavailable"
                and (self.unhashed()
                     or any(isinstance(item, Mapping) and item.get("check") == "data_hash" for item in not_checked))):
            check["reasons_not_judged"] = ["same_batch"]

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
            if batches is not None and batches > 0:
                if self.first_drawn is None:
                    self.first_drawn = int(record["step"])
                self.hashed = self.hashed or digest is not None
                self.watched = self.watched or "epoch" in data
            if digest is not None and previous is not None and hash_kind(digest) != hash_kind(previous):
                digest = None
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


def _effective_input_tokens(entry: Mapping[str, Any]) -> int | None:
    non_pad = _int(entry.get("non_pad_tokens"))
    if non_pad is not None:
        return non_pad
    inp = _int(entry.get("input_tokens"))
    pad = _int(entry.get("pad_tokens"))
    if inp is not None and pad is not None:
        return max(0, inp - pad)
    return inp


def has_loss_mask_stats(data: Any) -> bool:
    """Whether a step record's `data` block carries token/loss-mask counts (`batch_stats=True`)."""
    if not isinstance(data, Mapping):
        return False
    counted = _int(data.get("batches_counted"))
    if counted is not None and counted > 0:
        return True
    if _int(data.get("loss_tokens")) is not None:
        return True
    mbs = data.get("microbatches")
    return isinstance(mbs, list) and any(isinstance(mb, Mapping) and _int(mb.get("loss_tokens")) is not None for mb in mbs)


def _empty_microbatches(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Microbatches on this step that held real input tokens (`non_pad_tokens > 0`, never
    padding-only) and zero effective supervised targets (`loss_tokens == 0`)."""
    found: list[dict[str, Any]] = []
    mbs = data.get("microbatches")
    if isinstance(mbs, list):
        for entry in mbs:
            if not isinstance(entry, Mapping):
                continue
            if entry.get("padding_only") is True:
                continue
            loss_t = _int(entry.get("loss_tokens"))
            eff_in = _effective_input_tokens(entry)
            is_empty = entry.get("empty") is True or (loss_t == 0 and eff_in is not None and eff_in > 0)
            if not is_empty:
                continue
            item: dict[str, Any] = {}
            mb_idx = _int(entry.get("mb"))
            if mb_idx is not None:
                item["mb"] = mb_idx
            for k in ("input_tokens", "pad_tokens", "non_pad_tokens", "loss_tokens"):
                val = _int(entry.get(k))
                if val is not None:
                    item[k] = val
            if isinstance(entry.get("convention"), str) and entry["convention"]:
                item["convention"] = entry["convention"]
            ref_raw = entry.get("ref")
            if isinstance(ref_raw, Mapping):
                item["ref"] = copy.deepcopy(dict(ref_raw))
            ds_rev = entry.get("dataset_revision")
            if not (isinstance(ds_rev, str) and ds_rev) and isinstance(ref_raw, Mapping):
                ds_rev = ref_raw.get("dataset_revision")
            if isinstance(ds_rev, str) and ds_rev:
                item["dataset_revision"] = ds_rev
            ds_obj = entry.get("dataset")
            if not isinstance(ds_obj, Mapping) and isinstance(ref_raw, Mapping):
                ds_obj = ref_raw.get("dataset")
            if isinstance(ds_obj, Mapping):
                item["dataset"] = copy.deepcopy(dict(ds_obj))
            found.append(item)
    return found


def _has_batch_stats_signal(data: Mapping[str, Any]) -> bool:
    """Whether `data` carries any batch-stats fields (even when 0 microbatches had supervision)."""
    return (
        has_loss_mask_stats(data)
        or _int(data.get("batches_counted")) is not None
        or _int(data.get("input_tokens")) is not None
        or data.get("coverage_complete") is False
    )


def _apply_offending_dataset(
    incident: dict[str, Any],
    offending: list[dict[str, Any]],
    data: Mapping[str, Any],
) -> None:
    """Attribute `dataset_revision` / `dataset` from the offending microbatches themselves first,
    never letting a later healthy microbatch from another revision overwrite the bad one's revision."""
    revs: list[str] = []
    datasets: list[dict[str, Any]] = []
    for item in offending:
        rev = item.get("dataset_revision")
        if isinstance(rev, str) and rev and rev not in revs:
            revs.append(rev)
        ds = item.get("dataset")
        if isinstance(ds, Mapping):
            ds_copy = copy.deepcopy(dict(ds))
            if ds_copy not in datasets:
                datasets.append(ds_copy)
    single_batch = _int(data.get("batches")) == 1
    all_offenders_retained = len(offending) == incident["zero_loss_batches"]
    if len(revs) == 1 and all_offenders_retained and all("dataset_revision" in mb for mb in offending):
        incident["dataset_revision"] = revs[0]
    elif revs:
        incident["dataset_revisions"] = revs
    elif single_batch and isinstance(data.get("dataset_revision"), str) and data["dataset_revision"]:
        incident["dataset_revision"] = data["dataset_revision"]

    if len(datasets) == 1 and all_offenders_retained and all("dataset" in mb for mb in offending):
        incident["dataset"] = datasets[0]
    elif single_batch and not datasets and isinstance(data.get("dataset"), Mapping):
        incident["dataset"] = copy.deepcopy(dict(data["dataset"]))


def empty_step_fields(ranges: list[tuple[int, int]]) -> dict[str, Any]:
    """Serialize inclusive ranges with a bounded list of recent IDs for older readers."""
    recent = []
    for start, end in reversed(ranges):
        remaining = EMPTY_RANK_STEPS_LIMIT - len(recent)
        if remaining == 0:
            break
        recent.extend(range(end, max(start - 1, end - remaining), -1))
    recent.reverse()
    fields: dict[str, Any] = {"all_empty_steps": recent}
    if recent and recent[0] != ranges[0][0]:
        fields["all_empty_step_ranges"] = [[start, end] for start, end in ranges]
    return fields


class LossMaskEmpty:
    """`loss_mask_empty`: one or more microbatches carried real input tokens (`non_pad_tokens > 0`)
    with zero effective supervised targets (`loss_tokens == 0`) under the loss function's target
    alignment.

    - Preserves microbatch findings even when later microbatches in the same accumulated step
      contain valid targets (healthy microbatches cannot hide an empty one).
    - Padding-only microbatches (`non_pad_tokens == 0`) do not trigger this rule.
    - Reports `entire_update_empty = True` ONLY when TensorQuill has complete coverage of the
      relevant microbatches (`batches_counted == batches`) and ranks (`world_size == 1` on a
      single-rank report; multi-rank update-level confirmation is evaluated in `evidence_all_ranks`).
    - Keeps inclusive ranges of fully empty steps for cross-rank confirmation. Consecutive
      steps take one range regardless of the duration of the incident.
    - Tracks partial microbatch coverage (`batches_counted < batches`) so `not_checked` exposes
      uncounted microbatches instead of falsely reporting `checked`.
    """

    __slots__ = ("found", "_empty_ranges", "partial_steps", "partial_batches", "first_partial_step", "last_partial_step")

    def __init__(self) -> None:
        self.found: dict[str, Any] | None = None
        self._empty_ranges: list[tuple[int, int]] = []
        self.partial_steps = 0
        self.partial_batches = 0
        self.first_partial_step: int | None = None
        self.last_partial_step: int | None = None

    def result(self) -> dict[str, Any] | None:
        if self.found is None:
            return None
        incident = copy.deepcopy(self.found)
        if self._empty_ranges:
            incident.update(empty_step_fields(self._empty_ranges))
        return incident

    def not_checked_entry(self) -> dict[str, Any] | None:
        if self.partial_steps <= 0 or self.first_partial_step is None or self.last_partial_step is None:
            return None
        where = (
            f"step {self.first_partial_step}"
            if self.first_partial_step == self.last_partial_step
            else f"steps {self.first_partial_step} to {self.last_partial_step}"
        )
        return {
            "check": "loss_mask_coverage",
            "kinds": ["loss_mask_empty"],
            "steps": self.partial_steps,
            "uncounted_batches": self.partial_batches,
            "first_step": self.first_partial_step,
            "last_step": self.last_partial_step,
            "reason": (
                f"loss_mask_empty had partial microbatch coverage on {self.partial_steps} "
                f"step{'s' if self.partial_steps != 1 else ''} ({where}; {self.partial_batches} "
                f"microbatch{'es' if self.partial_batches != 1 else ''} had unknown supervision), "
                "so uncounted microbatches were not checked"
            ),
        }

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "LossMaskEmpty":
        for record in records:
            data = _data(record)
            if data is None or not _has_batch_stats_signal(data):
                continue
            step = int(record["step"])
            batches = _int(data.get("batches"))
            batches_counted = _int(data.get("batches_counted"))
            if batches_counted is None and has_loss_mask_stats(data):
                batches_counted = batches
            if batches is not None and batches > 0:
                counted_val = batches_counted if batches_counted is not None else 0
                if counted_val < batches:
                    self.partial_steps += 1
                    self.partial_batches += batches - counted_val
                    if self.first_partial_step is None:
                        self.first_partial_step = step
                    self.last_partial_step = step
            if not has_loss_mask_stats(data):
                continue
            offending = _empty_microbatches(data)
            zero_batches = _int(data.get("zero_loss_batches"))
            if not offending and not (zero_batches is not None and zero_batches > 0):
                continue
            empty_count = zero_batches if (zero_batches is not None and zero_batches > 0) else len(offending)
            step_loss = _int(data.get("loss_tokens"))
            step_input = _int(data.get("input_tokens"))
            step_pad = _int(data.get("pad_tokens"))
            step_non_pad = _int(data.get("non_pad_tokens"))
            world_size = _int(data.get("world_size"))
            coverage_complete = bool(
                batches is not None and batches > 0 and batches_counted is not None and batches_counted == batches
            )
            all_microbatches_empty = bool(
                coverage_complete and step_loss == 0 and empty_count > 0
            )
            entire_update_empty = bool(all_microbatches_empty and world_size == 1)
            if all_microbatches_empty:
                if self._empty_ranges and step == self._empty_ranges[-1][1] + 1:
                    self._empty_ranges[-1] = (self._empty_ranges[-1][0], step)
                elif not self._empty_ranges or step > self._empty_ranges[-1][1]:
                    self._empty_ranges.append((step, step))
            scope = (
                "update" if entire_update_empty
                else "rank_step" if all_microbatches_empty
                else "microbatch"
            )
            if self.found is None:
                incident: dict[str, Any] = {
                    "kind": "loss_mask_empty",
                    "step": step,
                    "through_step": step,
                    "steps_affected": 1,
                    "scope": scope,
                    "batches": batches,
                    "batches_counted": batches_counted,
                    "zero_loss_batches": empty_count,
                    "total_empty_microbatches": empty_count,
                    "coverage_complete": coverage_complete,
                    "all_microbatches_empty": all_microbatches_empty,
                    "entire_update_empty": entire_update_empty,
                }
                rank = _int(record.get("rank"))
                if rank is not None:
                    incident["rank"] = rank
                if world_size is not None:
                    incident["world_size"] = world_size
                if step_input is not None:
                    incident["step_input_tokens"] = step_input
                if step_pad is not None:
                    incident["step_pad_tokens"] = step_pad
                if step_non_pad is not None:
                    incident["step_non_pad_tokens"] = step_non_pad
                if step_loss is not None:
                    incident["step_loss_tokens"] = step_loss
                if isinstance(data.get("label_convention"), str) and data["label_convention"]:
                    incident["label_convention"] = data["label_convention"]
                _apply_offending_dataset(incident, offending, data)
                if offending:
                    incident["microbatches"] = offending
                self.found = incident
            else:
                self.found["through_step"] = step
                self.found["steps_affected"] += 1
                self.found["total_empty_microbatches"] += empty_count
                if world_size is not None and "world_size" not in self.found:
                    self.found["world_size"] = world_size
                if all_microbatches_empty:
                    self.found["any_all_microbatches_empty"] = True
                    if not self.found.get("all_microbatches_empty") and "first_all_empty_step" not in self.found:
                        self.found["first_all_empty_step"] = step
                        if offending:
                            self.found["first_all_empty_microbatches"] = offending
                if entire_update_empty:
                    self.found["any_entire_update_empty"] = True
                    self.found.setdefault("first_entire_update_empty_step", step)
        return self


class EpochOrder:
    """`epoch_order_repeated`: the first pass whose first batches repeat the previous pass's order.

    Steps that drew batches with an `epoch` are read; a pass is compared with the one
    numbered just before it, position by position from its start, up to `ORDER_COMPARE`
    positions. It is reported once `min(ORDER_MIN_BATCHES, length of the previous pass)`
    positions matched with no mismatch, among them two different batches (so at least two; a
    loader that draws one batch over and over is `data_stalled`). A pass recorded with
    `shuffle` False is meant to keep its order and is not compared.

    The state, fed records in step order: the pass being read and the one before it (at most
    `ORDER_COMPARE` batch hashes each); the incident once found, after which nothing more is read."""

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
    duplicate. The rank's own number stands in when `data_rank` is not recorded. Records a
    reader has not checked: one whose rank or step cannot be read as a number (absent, null,
    text) is refused by name (`MalformedRecordError`), as a reader refuses it where records are
    loaded (`identity.check`). The records are checked only then, so the judge's records,
    checked already, cost nothing more.
    """
    try:
        by_rank = _hashed_steps(records)
    except (KeyError, TypeError, ValueError):
        for index, record in enumerate(records):
            _check_identity(record, in_list(index), fields=("rank", "attempt", "step"))
        raise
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


def _expected_components(lr_varies: bool, scale_seen: bool, data: bool = True, rng: bool = True) -> list[str]:
    return ["model", "optimizer", *(["scheduler"] if lr_varies else []), *(["scaler"] if scale_seen else []),
            *(["rng"] if rng else []), *(["data"] if data else [])]


def _accelerate_folder(components: Mapping[str, Any]) -> bool:
    """Whether a folder's manifest is one Accelerate's `save_state` wrote: its RNG states are `random_states_<n>.pkl`.
    Accelerate writes a sampler's or a loader's file there only for a `SeedableRandomSampler` or a stateful loader
    (`save_accelerator_state` in accelerate's checkpointing.py), so a folder without one lacks no data position by
    design (lane H1, Dec 5, 2026)."""
    rng = components.get("rng")
    files = rng.get("files") if isinstance(rng, Mapping) else None
    return isinstance(files, list) and any(isinstance(f, str) and f.lower().startswith("random_states") for f in files)


def _lightning(manifest: Mapping[str, Any]) -> bool:
    """Whether a manifest is of a Lightning checkpoint (its `pytorch-lightning_version` key): Lightning saves no RNG state
    by design (it seeds with `seed_everything`), so its checkpoint lacks none (lane H1)."""
    other = manifest.get("other")
    return isinstance(other, list) and "pytorch-lightning_version" in other


def _global_step_trusted(manifest: Mapping[str, Any]) -> bool:
    """Whether a load's `global_step` is the step it resumes at: a Lightning checkpoint's, or a Hugging Face Trainer
    folder's (its `trainer_state.json`), both a count of the optimizer steps done. In a dict of the caller's own it may be
    the index of the last step taken, or anything, so it places nothing there (lane H1, round 5)."""
    if _lightning(manifest):
        return True
    data = _components(manifest).get("data")
    files = data.get("files") if isinstance(data, Mapping) else None
    return isinstance(files, list) and "trainer_state.json" in files


def _identity(components: Mapping[str, Any], name: str, key: str) -> float | None:
    found = components.get(name)
    return _number(found.get(key)) if isinstance(found, Mapping) else None


def _optimizer_step(components: Mapping[str, Any]) -> float | None:
    """The checkpoint's optimizer step counter, when it holds one optimizer."""
    optimizer = components.get("optimizer")
    if not isinstance(optimizer, Mapping):
        return None
    keys, count = optimizer.get("keys"), _int(optimizer.get("count"))
    if (isinstance(keys, list) and len(keys) != 1) or (count is not None and count != 1):
        return None
    return _number(optimizer.get("step"))


def _checkpoint_optimizers(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Each optimizer a manifest holds, in its order: `optimizers` where it holds several, else its one optimizer."""
    found = manifest.get("optimizers")
    if isinstance(found, list) and found:
        return [o for o in found if isinstance(o, Mapping)]
    optimizer = _components(manifest).get("optimizer")
    if not isinstance(optimizer, Mapping):
        return []
    keys, count = optimizer.get("keys"), _int(optimizer.get("count"))
    single = not (isinstance(keys, list) and len(keys) > 1) and count in (None, 1)
    return [optimizer] if single else []


def _presence(components: Mapping[str, Any], lr_varies: bool, scale_seen: bool, data: bool,
              snapshot: Mapping[str, Any] | None, rng: bool = True) -> list[dict[str, Any]]:
    """The components a resume's checkpoint lacks (`missing`, `not_identified` for the model), and an optimizer saved
    with no state (`empty_in_checkpoint`) unless the snapshot shows the optimizer kept none after the step either: torch's
    SGD with momentum 0 keeps no state at all (it writes `momentum_buffer` only with momentum), so its every checkpoint
    is empty (lane H1)."""
    findings: list[dict[str, Any]] = []
    for name in _expected_components(lr_varies, scale_seen, data and not _accelerate_folder(components), rng):
        if name not in components:
            findings.append({"component": name, "finding": "not_identified" if name == "model" else "missing"})
    optimizer = components.get("optimizer")
    stateless = isinstance(snapshot, Mapping) and _int(snapshot.get("entries_after")) == 0
    if isinstance(optimizer, Mapping) and _int(optimizer.get("entries")) == 0 and not stateless:
        findings.append({"component": "optimizer", "finding": "empty_in_checkpoint"})
    return findings


def _tensor_findings(load: Any) -> list[dict[str, Any]]:
    """The tensors a load compared with the model (CHECKPOINT_TENSOR_CONTRACT.md, section 4): only where it compared.
    For a `peft` adapter's checkpoint (lane H1, round 3): one that is another adapter's than the active one
    (`adapter_not_active`: it compares whole with that adapter, or its folder is named for it), and one whose
    `adapter_config.json` differs from the adapter's live configuration in a key that changes what it loads
    (`adapter_config_differs`)."""
    tensors = load_tensors(load)
    if tensors is None or tensors.get("state") != "compared":
        return []
    found = [{"component": "model", "finding": finding, **listed_as(listed, "tensors")}
             for key, finding in TENSOR_FINDINGS if (listed := tensor_list(tensors.get(key))) is not None]
    active = tensors.get("adapters_active")
    if tensors.get("adapter_not_active") is True or isinstance(tensors.get("adapter_folder"), str):
        found.append({"component": "model", "finding": "adapter_not_active",
                      "adapter": tensors.get("adapter_folder") or tensors.get("adapter"),
                      "active": list(active) if isinstance(active, list) else []})
    config = tensors.get("adapter_config")
    differs = config.get("differs") if isinstance(config, Mapping) else None
    if isinstance(differs, list) and differs:
        found.append({"component": "model", "finding": "adapter_config_differs",
                      "keys": [str(k) for k in differs[:20]]})
    return found


def _not_loaded(step_after: float | None, checkpoint_step: float | None) -> dict[str, Any] | None:
    """An optimizer whose step counter after the step is neither the checkpoint's nor one more (the step the loss scaler
    skipped leaves it as loaded): the checkpoint's optimizer state was not loaded into it (lane H1)."""
    if step_after is None or checkpoint_step is None or step_after in (checkpoint_step, checkpoint_step + 1):
        return None
    return {"component": "optimizer", "finding": "not_loaded", "step_after": step_after, "checkpoint_step": checkpoint_step}


def _live_snapshots(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The snapshots of the live optimizers at the step after a load: each one's (`optimizers`) where the checkpoint holds
    several, else the lead's (`optimizer`)."""
    checkpoint = record.get("checkpoint") if isinstance(record.get("checkpoint"), Mapping) else {}
    each = checkpoint.get("optimizers")
    if isinstance(each, list) and each:
        return [s for s in each if isinstance(s, Mapping)]
    snapshot = checkpoint.get("optimizer")
    return [snapshot] if isinstance(snapshot, Mapping) else []


def _optimizer_findings(manifest: Mapping[str, Any], record: Mapping[str, Any], reset_at: Callable[[], bool],
                        unjudged: list[str]) -> list[dict[str, Any]]:
    """What each optimizer the checkpoint holds says against the live one that loaded it, inside an attempt (lane H1,
    round 4). One and one are paired; several by their state's sizes, else their parameter count, where that is unique.
    A pair: it started empty (`empty`); its step counter is back at 1 or less (`step_reset`: where the checkpoint's own
    counter is past 1, else where `reset_at()` says the run is past its first steps, as a counter written as 0 says
    nothing); its step counter after the step is neither the checkpoint's nor one more (`not_loaded`). An optimizer that
    keeps state and no step counter (SGD with momentum, LBFGS) cannot be shown loaded or not: `unjudged`. One with no
    state and no counter (SGD without momentum) holds nothing a load could lose. A live snapshot left unpaired is judged
    alone for `empty`; where several optimizers paired none (two of one shape, a GAN's), their step counters are compared
    as sorted lists, each live one the checkpoint's or one more."""
    findings: list[dict[str, Any]] = []
    theirs, live = _checkpoint_optimizers(manifest), _live_snapshots(record)
    if not theirs or not live:
        return findings
    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    if len(theirs) == 1 and len(live) == 1:
        pairs = [(theirs[0], live[0])]
    else:
        for ours in theirs:
            sizes, params = ours.get("sizes"), ours.get("params")
            twins = [s for s in live if isinstance(sizes, list) and s.get("sizes") == sizes]
            if not twins and params is not None:
                twins = [s for s in live if s.get("params") == params]
            if len(twins) == 1:
                pairs.append((ours, twins[0]))
    paired = {id(s) for _, s in pairs}
    for ours, snapshot in pairs:
        named = {"key": ours["key"]} if len(theirs) > 1 and isinstance(ours.get("key"), str) else {}
        before, after = _int(snapshot.get("entries_before")), _int(snapshot.get("entries_after"))
        step_after, step = _number(snapshot.get("step_after")), _number(ours.get("step"))
        if before == 0 and after is not None and after > 0:
            if _int(ours.get("entries")) != 0:
                findings.append({"component": "optimizer", "finding": "empty", "entries_after": after, **named})
        elif step_after is not None and step_after <= 1:
            if True if step is not None and step > 1 else reset_at():
                findings.append({"component": "optimizer", "finding": "step_reset", "step_after": step_after, **named})
        elif step_after is not None and step is not None:
            if (found := _not_loaded(step_after, step)) is not None:
                findings.append({**found, **named})
        elif step is None and (_int(ours.get("entries")) or 0) > 0:
            unjudged.append("whether the optimizer was loaded (it keeps state and no step counter)")
    for snapshot in live:
        if id(snapshot) not in paired:
            before, after = _int(snapshot.get("entries_before")), _int(snapshot.get("entries_after"))
            if before == 0 and after is not None and after > 0:
                findings.append({"component": "optimizer", "finding": "empty", "entries_after": after})
    if len(theirs) > 1 and not pairs:
        steps = sorted(s for o in theirs if (s := _number(o.get("step"))) is not None)
        after = sorted(s for o in live if (s := _number(o.get("step_after"))) is not None)
        if steps and len(steps) == len(after) and any(a not in (s, s + 1) for s, a in zip(steps, after)):
            findings.append({"component": "optimizer", "finding": "not_loaded", "steps_after": after,
                             "checkpoint_steps": steps})
    return findings


def _last_epoch(components: Mapping[str, Any]) -> int | None:
    """The `last_epoch` of a manifest's scheduler, as a whole number, or None."""
    scheduler = components.get("scheduler")
    return _int(scheduler.get("last_epoch")) if isinstance(scheduler, Mapping) else None


def _scheduler_position(last_epoch: int, resumed_at: int, saves: Iterable[tuple[int, Mapping[str, Any]]],
                        ) -> tuple[dict[str, Any] | None, str | None]:
    """Whether the scheduler a resume at an attempt's start brought back is out of place: a `position` finding, or
    the reason it is compared with nothing (Dec 10, 2026).

    A scheduler's `last_epoch` counts the calls of its `step()` (torch's `LRScheduler.step`, read at v2.6.0 and
    v2.15.0; `ReduceLROnPlateau.step` sets it the same way), which is a count of optimizer steps only for a scheduler
    stepped once an optimizer step. One stepped once an epoch (Lightning's default `interval`), on a plateau, every few
    steps, or several times a step (Accelerate's `AcceleratedScheduler` steps it once a process) counts something else.
    So, in this order:

    - a save recorded in this run after the step before the resume (`after_step + 1` is the step resumed at), holding a
      scheduler `last_epoch`, is where the scheduler should be: a `last_epoch` other than that save's is `position`
      with `saved_last_epoch`, whatever the scheduler counts;
    - else a `last_epoch` within `SCHEDULER_SLACK` of the step resumed at is where a scheduler stepped once an optimizer
      step is, and is taken as in place (a scheduler stepped otherwise would be ahead of its place to agree);
    - else it is compared with the step only where the newest save of this run that holds a scheduler `last_epoch`, past
      the first `2 * SCHEDULER_SLACK` steps, shows it stepped once an optimizer step (its `last_epoch` within
      `SCHEDULER_SLACK` of `after_step + 1`; a scheduler stepped every k >= 2 steps is more than `SCHEDULER_SLACK`
      behind there): then it is `position` as before; where that save shows it stepped otherwise, or no save holds
      one, the reason is returned and nothing is raised."""
    at_resume = [epoch for after, save in saves
                 if after + 1 == resumed_at and (epoch := _last_epoch(_components(save))) is not None]
    if at_resume:
        if last_epoch == at_resume[-1]:
            return None, None
        return {"component": "scheduler", "finding": "position", "last_epoch": last_epoch,
                "saved_last_epoch": at_resume[-1]}, None
    if abs(last_epoch - resumed_at) <= SCHEDULER_SLACK:
        return None, None
    shown = [(after, epoch) for after, save in saves
             if after + 1 > 2 * SCHEDULER_SLACK and (epoch := _last_epoch(_components(save))) is not None]
    if not shown:
        return None, ("no save of this run holds a scheduler last_epoch, so how often the scheduler is stepped is not"
                      " known; record saves with session.checkpoint(state, event=\"save\")")
    after, epoch = shown[-1]
    if abs(epoch - (after + 1)) <= SCHEDULER_SLACK:
        return {"component": "scheduler", "finding": "position", "last_epoch": last_epoch}, None
    return None, (f"the save after step {after} holds last_epoch {epoch}, so the scheduler is stepped other than once"
                  " an optimizer step (once an epoch, on a plateau, every few steps or several times a step), and"
                  " no save is recorded after the step before the resume")


CONTENTS_NOT_READ = {
    "remote": "a remote folder, never fetched",
    "missing": "the folder was not there",
    "unreadable": "the folder could not be listed",
    "layout": "none of its files is one TensorQuill's folder reader knows",
}


def _state_findings(
    first: Mapping[str, Any],
    resumed_at: int,
    run_start: int,
    saved: tuple[int, Mapping[str, Any]] | None,
    lr_varies: bool,
    first_scale: float | None,
    previous_scale: float | None,
    saves: Iterable[tuple[int, Mapping[str, Any]]] = (),
    unjudged: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str | None, bool]:
    """What a resume at an attempt's start did not bring back, where the list came from, and whether anything was
    checked: the rule as it stood at 2fb75ebc, with three changes that each remove a false incident and lose no fault
    (lane H1, round 4): an optimizer saved empty whose snapshot shows it keeps no state after the step either (SGD
    without momentum) is no `empty_in_checkpoint`; a Lightning checkpoint lacks no RNG state; an Accelerate folder lacks
    no data position. Since Dec 10, 2026 the scheduler's `last_epoch` is judged by
    `_scheduler_position` against `saves` (the run's recorded saves before the resume, oldest first), and a reason it
    could not be compared is added to `unjudged`. Since Dec 17, 2026 a manifest whose folder's contents were not read
    (`contents` unavailable, `Session.checkpoint_files(record_folder=True)`) is not compared at all: no component is
    expected of it, and why is added to `unjudged`."""
    checkpoint = first.get("checkpoint") if isinstance(first.get("checkpoint"), Mapping) else {}
    findings: list[dict[str, Any]] = []
    checked = False
    load = checkpoint.get("load")
    snapshot = checkpoint.get("optimizer") if isinstance(checkpoint.get("optimizer"), Mapping) else None
    manifest, source = (load, "load") if isinstance(load, Mapping) else (
        (saved[1], "save") if saved is not None else (None, None)
    )
    contents = manifest.get("contents") if manifest is not None else None
    if isinstance(contents, Mapping) and contents.get("state") == "unavailable":
        if unjudged is not None:
            unjudged.append(f"the contents of the {source}'s folder were not read "
                            f"({CONTENTS_NOT_READ.get(contents.get('why'), 'unavailable')}), so no component is compared")
    elif manifest is not None:
        checked = True
        components = _components(manifest)
        findings += _presence(components, lr_varies, first_scale is not None, True, snapshot, not _lightning(manifest))
        last_epoch = _last_epoch(components)
        if last_epoch is not None:
            placed, why = _scheduler_position(last_epoch, resumed_at, saves)
            if placed is not None:
                findings.append(placed)
            elif why is not None and unjudged is not None:
                unjudged.append(f"the scheduler's last_epoch {last_epoch} not compared: {why}")
    if snapshot is not None:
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
    if source == "load":
        findings += _tensor_findings(load)
    return findings, source, checked


TENSOR_FINDINGS = (("missing", "missing_tensors"), ("shape_differs", "shape_differs"))
TENSOR_LISTS = ("missing", "missing_frozen", "missing_buffers", "unexpected", "shape_differs")
_TENSOR_FIELDS = ("state", "why", "entry", "by", "adapter", "model", "trainable", "checkpoint", "matched")


def load_tensors(load: Any) -> Mapping[str, Any] | None:
    """A load manifest's `tensors`, when it is an object."""
    tensors = load.get("tensors") if isinstance(load, Mapping) else None
    return tensors if isinstance(tensors, Mapping) else None


TENSOR_COUNT_MAX = 2**63 - 1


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


_NO_ATTEMPT = object()
EXACT_COUNTERS = ("global_step",)
NEAR_COUNTERS = ("step", "iteration", "steps", "global_steps")
SAVES_KEPT = 4096
UNPLACED = ('no recorded save or global_step places this load; record saves with session.checkpoint(event="save")')


def record_saves(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every save a record carries, oldest first: its `checkpoint.save`, and those under `checkpoint.more_saves`, which
    found no step's record free of a save before the newest was written (an asynchronous save that completed after
    the last update). Entries that are not objects are passed over."""
    checkpoint = record.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        return []
    more = checkpoint.get("more_saves")
    found = [save for save in [*(more if isinstance(more, list) else []), checkpoint.get("save")]
             if isinstance(save, Mapping)]
    return sorted(found, key=lambda save: _int(save.get("after_step")) or 0)


def _load(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A record's `checkpoint.load` manifest, when both are objects."""
    checkpoint = record.get("checkpoint")
    load = checkpoint.get("load") if isinstance(checkpoint, Mapping) else None
    return load if isinstance(load, Mapping) else None


def _components(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    found = manifest.get("components") if isinstance(manifest, Mapping) else None
    return found if isinstance(found, Mapping) else {}


def _place_facts(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """What a manifest says of where its state stands, but the scheduler's: the optimizer's step counter, the loss scale
    and the step counters (not `epoch`), each present only when recorded."""
    components = _components(manifest)
    facts: dict[str, Any] = {}
    for name, key in (("optimizer", "step"), ("scaler", "scale")):
        value = _identity(components, name, key)
        if value is not None:
            facts[f"{name}.{key}"] = value
    counters = manifest.get("counters")
    for key in (*EXACT_COUNTERS, *NEAR_COUNTERS):
        value = _int(counters.get(key)) if isinstance(counters, Mapping) else None
        if value is not None:
            facts[key] = value
    return facts


_STEPPED = {"optimizer.step", *EXACT_COUNTERS, *NEAR_COUNTERS}


def _is_save(save: Mapping[str, Any], load: Mapping[str, Any]) -> bool:
    """Whether a load repeats a save recorded in this run: every fact of its place both give (not the scheduler's, which
    is compared with that save's afterwards) is the same, and they share one that moves with the steps (the optimizer's
    counter or a step counter)."""
    saved, loaded = _place_facts(save), _place_facts(load)
    shared = set(saved) & set(loaded)
    return bool(shared & _STEPPED) and all(saved[key] == loaded[key] for key in shared)


def _slim(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """A save or load as the state keeps it (bounding the state): its components by name with their identities (no key
    lists, no names, no tensors), its counters, optimizers and identity marks; not the caller's object."""
    slim: dict[str, Any] = {"components": {
        name: {k: copy.deepcopy(v) for k, v in body.items() if k not in ("keys", "keys_hash", "files", "tensors")}
        if isinstance(body, Mapping) else {} for name, body in _components(manifest).items()}}
    for key in ("counters", "optimizers", "other", "shares_live", "state_id", "contents"):
        if key in manifest:
            slim[key] = copy.deepcopy(manifest[key])
    return slim


class ResumeState:
    """`resume_data_mismatch` and `resume_incomplete`: at the first step S of each later attempt that resumed from a
    checkpoint (it starts after the run's first step; a restart of the numbering is `repeated_steps`), the run's
    history as it stood before that attempt (every earlier attempt with each rollback applied) is the reference. A
    resume that cannot be compared is listed in `not_checked`, only for a run that records the field at all, so a run
    without data or checkpoint capture adds nothing. Each judged resume whose load recorded a `tensors` object that is
    `compared` or `unavailable` is kept in `tensors` (`tensor_entry`), whether or not anything fires. A checkpoint
    load recorded on a later row of an attempt is judged too (`_loaded_inside`).

    The state for one rank, fed its rows attempt by attempt in the order the
    attempts first appear, each attempt's steps in order and each once (`row`). Kept per step, for
    the run's history as it stands (every earlier attempt with each rollback applied, and the attempt
    being read): the batch hash, the loss scale, the learning rates and the steps the loss scaler skipped; the
    checkpoint saves (the newest `SAVES_KEPT`, each slim); and the loads of the attempt being read. Every row that
    carries a checkpoint load is judged: an attempt's first row as a resume (`_resumed`), the rank's first row and an
    attempt that restarts the numbering on the tensors (`_loaded_fresh`), and any other row as a load inside the attempt
    (`_loaded_inside`). `placed` is `{"step", "from"}`, the step the last row fed resumes at and what gave it, when it is
    a load inside an attempt placed with a scheduler in its checkpoint (for `resume_lr_change`), else None."""

    def __init__(self, rank: Any) -> None:
        self.rank = rank
        self.attempt: Any = _NO_ATTEMPT
        self.run_start = 0
        self.first_attempt = True
        self.seen_data = self.seen_checkpoint = False
        self.first_scale: float | None = None
        self.hashes: dict[int, tuple[str | None, Any]] = {}
        self.scales: dict[int, float] = {}
        self.lrs: dict[int, tuple[float, ...]] = {}
        self.saves: list[tuple[int, Mapping[str, Any]]] = []
        self.loads: list[tuple[int, Mapping[str, Any]]] = []
        self.data_changes: list[dict[str, Any]] = []
        self.state_changes: list[dict[str, Any]] = []
        self.data_skipped: list[dict[str, Any]] = []
        self.state_skipped: list[dict[str, Any]] = []
        self.tensors: list[dict[str, Any]] = []
        self.placed: dict[str, Any] | None = None

    def row(self, attempt: Any, step: int, record: Mapping[str, Any]) -> None:
        self.placed = None
        load = _load(record)
        if self.attempt is _NO_ATTEMPT:
            self.attempt, self.run_start = attempt, step
            if load is not None:
                self._loaded_fresh(attempt, step, record, load)
        elif attempt != self.attempt:
            self.attempt, self.first_attempt = attempt, False
            self.loads = []
            self._resumed(attempt, step, record)
        elif load is not None:
            self._loaded_inside(attempt, step, record, load)
        if load is not None:
            self.loads = [*self.loads, (step, _slim(load))][-SAVES_KEPT:]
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
        for save in record_saves(record):
            after = _int(save.get("after_step"))
            self.saves = [*self.saves, (step if after is None else after, _slim(save))][-SAVES_KEPT:]

    def _change(self, attempt: Any, step: int, findings: list[dict[str, Any]], **more: Any) -> None:
        if findings:
            self.state_changes.append({"step": step, "rank": self.rank, "attempt": attempt, "source": "load",
                                       **more, "findings": findings})

    def _entry(self, attempt: Any, step: int, load: Mapping[str, Any]) -> None:
        loaded = load_tensors(load)
        if loaded is not None and (found := tensor_entry(step, self.rank, attempt, loaded)) is not None:
            self.tensors.append(found)

    def _loaded_fresh(self, attempt: Any, step: int, record: Mapping[str, Any], load: Mapping[str, Any],
                      where: str = "first_row") -> None:
        """A load on the rank's first row, or at an attempt that starts at or before the run's first step (round 2;
        before, neither was judged and a missing tensor read `checked` with nothing said). No earlier step of the run is
        in hand to say which components it should restore, and a fine-tune from pretrained weights lacks them by
        design: its tensors are judged, and the snapshot's `empty` past step 0 (an optimizer that a resumed job's
        first step found with no state)."""
        findings: list[dict[str, Any]] = []
        checkpoint = record.get("checkpoint")
        snapshot = checkpoint.get("optimizer") if isinstance(checkpoint, Mapping) else None
        if step > 0 and isinstance(snapshot, Mapping):
            before, after = _int(snapshot.get("entries_before")), _int(snapshot.get("entries_after"))
            if before == 0 and after is not None and after > 0:
                findings.append({"component": "optimizer", "finding": "empty", "entries_after": after})
        findings += _tensor_findings(load)
        self._entry(attempt, step, load)
        self._change(attempt, step, findings, fresh=where)

    def _place(self, load: Mapping[str, Any], step: int) -> tuple[int, str, Mapping[str, Any] | None] | None:
        """The step a load inside an attempt resumes at, what gave it, and the save it repeats (lane H1, round 4): exactly
        one save recorded in this run that it repeats (`_is_save`; its `after_step` + 1), else the checkpoint's
        `global_step`. Two saves it repeats, or none and no `global_step`, place nothing: the comparisons that need a
        place are then `not_checked`, never passed and never raised."""
        matched = [(a, save) for a, save in self.saves if a < step and _is_save(save, load)]
        if len({a for a, _ in matched}) == 1:
            return matched[-1][0] + 1, "save", matched[-1][1]
        counters = load.get("counters")
        value = _int(counters.get("global_step")) if isinstance(counters, Mapping) else None
        if value is not None and value >= 0 and not matched and _global_step_trusted(load):
            return value, "global_step", None
        return None

    def _unplaced_why(self, load: Mapping[str, Any], step: int) -> str:
        """Why `_place` placed nothing, for the `not_checked` entries: several recorded saves give the facts the load
        repeats; or saves were recorded and the load holds no fact that moves with the steps (an optimizer with no step
        counter, no counter of the checkpoint's own), so none can be shown to be the one loaded; else `UNPLACED`."""
        matched = {a for a, save in self.saves if a < step and _is_save(save, load)}
        if len(matched) > 1:
            return f"{len(matched)} recorded saves give the facts it repeats, so which one was loaded is not known"
        if self.saves and not set(_place_facts(load)) & _STEPPED:
            return ("the checkpoint's manifest gives no optimizer step counter and no global_step, so no recorded"
                    " save is shown to be the one loaded")
        return UNPLACED

    def _changed_since(self, step: int, load: Mapping[str, Any]) -> dict[str, Any] | None:
        """A checkpoint kept in memory that training moved on since an earlier load (or save) of it (lane H1): the same
        dict object, by the identities of its optimizer state's tensors (`state_id`: each tensor numbered on first sight
        in the session, its number dropped when the tensor is freed, so a copy's tensors are new numbers), loaded again after steps were taken, its
        optimizer state now the training's own (`shares_live`). torch's `Optimizer.load_state_dict` keeps the given CPU
        step tensor (and the moments on the same device and dtype), so a dict loaded once is the live optimizer's from
        then on; a save is so from the start only where it was taken with `state_dict()` and no copy. Where both give a
        step counter, the counter must have grown."""
        identity = load.get("state_id")
        live = load.get("shares_live")
        if not isinstance(identity, str) or not (isinstance(live, Mapping) and (_int(live.get("optimizer")) or 0) > 0):
            return None
        now = _optimizer_step(_components(load))
        for kind, earlier, at in ([("load", m, s) for s, m in reversed(self.loads)]
                                  + [("save", m, a + 1) for a, m in reversed(self.saves)]):
            if earlier.get("state_id") != identity or step - at <= 0:
                continue
            if kind == "save":
                was = earlier.get("shares_live")
                if not (isinstance(was, Mapping) and (_int(was.get("optimizer")) or 0) > 0):
                    continue
            then = _optimizer_step(_components(earlier))
            if now is not None and then is not None and now <= then:
                continue
            return {"component": "optimizer",
                    "finding": "changed_since_loaded" if kind == "load" else "changed_since_saved",
                    **({"first_loaded_at": at} if kind == "load" else {"saved_after_step": at - 1}),
                    **({"step_then": then, "step_now": now} if now is not None and then is not None else {})}
        return None

    def _loaded_inside(self, attempt: Any, step: int, record: Mapping[str, Any], load: Mapping[str, Any]) -> None:
        """A load recorded on a later row of an attempt: a rollback in the same process, an EMA swap, a restore of the
        best weights (lane H1, round 4). Only what the checkpoint holds is judged, and only where the records show it:

        - Always: its tensors (`missing_tensors`, `shape_differs`, a peft adapter's identity and configuration); each
          optimizer it holds against the live one that loaded it (`_optimizer_findings`); and a checkpoint kept in memory
          and moved on by training since an earlier load or save of it (`_changed_since`). No component is expected: a
          checkpoint of the model alone (an EMA swap) lacks nothing.
        - Where a load is placed (`_place`: exactly one recorded save it repeats, or its `global_step`), what needs the
          place, of what the checkpoint holds: the scheduler's `last_epoch` against the same scheduler's at that save
          (a save only; never against a step count), the data position (a loader moved back, to the wrong batch), the
          learning rate (with a scheduler in the checkpoint) and the loss scale (with a scaler in it).
        - Where it is not placed, each of those with its input recorded is `not_checked` (`UNPLACED`).

        A load after the last step (`after_step`, recorded at close: the Trainer's `load_best_model_at_end`, weights
        only) is judged on its tensors alone."""
        rank = self.rank
        after = _int(load.get("after_step")) is not None
        findings = _tensor_findings(load)
        self._entry(attempt, step, load)
        tensors = load_tensors(load)
        if tensors is not None and tensors.get("state") == "unavailable":
            self.state_skipped.append({
                "check": "resume_state", "step": step, "rank": rank,
                "reason": (f"the model's tensors of the checkpoint loaded inside attempt {attempt}, at step {step}, not"
                           f" compared: {tensors.get('why') or 'unavailable'}"),
            })
        if after:
            self._change(attempt, step, findings, inside=True, after_step=True)
            return
        components = _components(load)
        place = self._place(load, step)
        at, by, save = place if place is not None else (None, "", None)
        unjudged: list[str] = []
        unplaced: dict[str, list[str]] = {}
        changed = self._changed_since(step, load)
        if changed is not None:
            findings.insert(0, changed)
        else:
            run_start = self.run_start
            findings = _optimizer_findings(load, record, lambda: (at if at is not None else step) - run_start > 1,
                                           unjudged) + findings
        scheduler = components.get("scheduler")
        last_epoch = _int(scheduler.get("last_epoch")) if isinstance(scheduler, Mapping) else None
        if isinstance(scheduler, Mapping):
            saved_epoch = _identity(_components(save), "scheduler", "last_epoch") if save is not None else None
            if last_epoch is not None and saved_epoch is not None:
                if last_epoch != saved_epoch:
                    findings.append({"component": "scheduler", "finding": "position", "last_epoch": last_epoch,
                                     "saved_last_epoch": saved_epoch, "resumes_at": at})
            elif at is None:
                unplaced.setdefault("resume_state", []).append("the scheduler")
            else:
                missing = ("the load is placed by its global_step, and only a recorded save holds a scheduler"
                           " last_epoch to compare with" if save is None else
                           "no scheduler last_epoch in the checkpoint or in the save it repeats (a scheduler that keeps"
                           " none, as ChainedScheduler)")
                self.state_skipped.append({
                    "check": "resume_state", "step": step, "rank": rank,
                    "reason": (f"the scheduler of the checkpoint loaded inside attempt {attempt}, at step {step}, not"
                               f" compared: {missing}"),
                })
        scale = _number(record.get("grad_scale"))
        first = self.first_scale
        if ("scaler" in components and scale is not None and first is not None and scale == first
                and any(value != first for s, value in self.scales.items() if s < step)):
            if at is None:
                unplaced.setdefault("resume_state", []).append("the loss scale")
            else:
                earlier = [s for s in self.scales if s <= at]
                expected = self.scales[max(earlier)] if earlier else None
                if expected is not None and expected != first:
                    findings.append({"component": "scaler", "finding": "initial_scale", "scale": scale,
                                     "expected_scale": expected})
        if isinstance(scheduler, Mapping) and record.get("lr") is not None:
            if at is None:
                unplaced.setdefault("resume_lr", []).append("the learning rate")
            else:
                self.placed = {"step": at, "from": by}
        if "data" in components:
            self._data_inside(attempt, step, record, at, by, unplaced)
        position = {"position": {"step": at, "from": by}} if at is not None else {}
        self._change(attempt, step, findings, inside=True, **position)
        if unjudged:
            self.state_skipped.append({
                "check": "resume_state", "step": step, "rank": rank,
                "reason": f"a checkpoint loaded inside attempt {attempt}, at step {step}: {', '.join(unjudged)}",
            })
        why = self._unplaced_why(load, step) if unplaced else UNPLACED
        for check, parts in unplaced.items():
            entry = {"check": check, "step": step, "rank": rank,
                     "reason": f"{', '.join(parts)} of the checkpoint loaded inside attempt {attempt}, at step {step},"
                               f" not compared: {why}"}
            (self.data_skipped if check == "resume_data" else self.state_skipped).append(entry)

    def _data_inside(self, attempt: Any, step: int, record: Mapping[str, Any], at: int | None, by: str,
                     unplaced: dict[str, list[str]]) -> None:
        """The data after a load whose checkpoint holds a data position: where the loader was moved back (the batch after
        the load is one the run drew before, and not the one that followed the batch before the load when the two were
        drawn before, which is a loader going on in a repeating order), the batch is compared with the one drawn at the
        place; with no place, that is `not_checked`. A batch the run never drew is a loader that went on."""
        data = _data(record)
        new = _hash(data) if data is not None else None
        known = {s: v for s, v in self.hashes.items() if s < step and v[0] is not None}
        again = [s for s, (digest, _) in known.items() if digest == new] if new is not None else []
        if not again:
            return
        before = known.get(step - 1, (None, None))[0]
        if before is not None and any(known.get(s - 1, (None, None))[0] == before for s in again):
            return
        if at is None:
            unplaced.setdefault("resume_data", []).append("the data position")
            return
        result = _compare_data(known, new, at)
        if isinstance(result, str):
            self.data_skipped.append({"check": "resume_data", "step": step, "rank": self.rank, "reason": result})
        elif result is not None:
            self.data_changes.append({"step": step, "rank": self.rank, "attempt": attempt, "inside": True,
                                      "position": {"step": at, "from": by}, **result})

    def _resumed(self, attempt: Any, resumed_at: int, first: Mapping[str, Any]) -> None:
        rank = self.rank
        if resumed_at <= self.run_start and (load := _load(first)) is not None:
            self._loaded_fresh(attempt, resumed_at, first, load, "restart")
        elif resumed_at > self.run_start:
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
                saved = [s for s in saves if s[0] == saved[0]][-1]
            unjudged: list[str] = []
            findings, source, checked = _state_findings(
                first, resumed_at, self.run_start, saved, len(set(self.lrs.values())) > 1, self.first_scale,
                previous_scale, [s for s in saves if s[0] < resumed_at], unjudged,
            )
            for why in unjudged:
                self.state_skipped.append({
                    "check": "resume_state", "step": resumed_at, "rank": rank,
                    "reason": f"the checkpoint attempt {attempt} resumed from at step {resumed_at}: {why}",
                })
            loaded = load_tensors(first["checkpoint"].get("load")) if source == "load" else None
            if loaded is not None and (found := tensor_entry(resumed_at, rank, attempt, loaded)) is not None:
                self.tensors.append(found)
            if findings:
                change: dict[str, Any] = {"step": resumed_at, "rank": rank, "attempt": attempt, "source": source,
                                          "findings": findings}
                if source == "save":
                    change["saved_after_step"] = saved[0]  # type: ignore[index]
                self.state_changes.append(change)
            elif not checked and has_checkpoint and not unjudged:
                self.state_skipped.append({
                    "check": "resume_state", "step": resumed_at, "rank": rank,
                    "reason": "no checkpoint manifest, optimizer snapshot or loss scale recorded for this resume",
                })
            if checked and source is None and has_checkpoint:
                self.state_skipped.append({
                    "check": "resume_state", "step": resumed_at, "rank": rank,
                    "reason": _unrecorded_resume(first, scales_compared=(
                        _number(first.get("grad_scale")) is not None and self.first_scale is not None
                        and previous_scale is not None)),
                })
        self.hashes = {k: v for k, v in self.hashes.items() if k < resumed_at}
        self.scales = {k: v for k, v in self.scales.items() if k < resumed_at}
        self.lrs = {k: v for k, v in self.lrs.items() if k < resumed_at}
        self.saves = [s for s in self.saves if s[0] < resumed_at]


def _unrecorded_resume(first: Mapping[str, Any], scales_compared: bool) -> str:
    """The `not_checked` reason of a resume judged with no checkpoint load or save recorded (fixed Dec 12, 2026: it
    read as checked before): what was compared, the optimizer snapshot the capture takes at the resumed attempt's first
    step and the loss scale, and what was not."""
    checkpoint = first.get("checkpoint")
    looked = [*(["the optimizer snapshot taken at its first step"] if isinstance(checkpoint, Mapping)
                and isinstance(checkpoint.get("optimizer"), Mapping) else []),
              *(["the loss scale"] if scales_compared else [])]
    return (f"no checkpoint load or save recorded for this resume: only {' and '.join(looked)} compared; the model,"
            " the scheduler, the RNG state and the data position not compared; record the load with"
            ' session.checkpoint(state, event="load")')


def resume_state_result(
    states: Iterable[ResumeState], not_checked: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """`ResumeState`'s two incidents from each rank's state, its `not_checked` entries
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
