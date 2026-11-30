"""Integers past int64, and past a float, inside the JSON fields of a record: what the Python detectors give.

Lane 4H added this file on Nov 30, 2026, so that each rule below keeps a holder when the Rust detectors and
`test_engines_oversized_integers.py` (lanes AR-3 and the author's rulings of Nov 26 and 27, 2026) go. That
file held these records only as "Python's evidence equals Rust's". Here Python's evidence is held to values
written out: what `build_evidence` gave on Nov 30, 2026 at commit 9cf4507, where both engines agreed (the
comparison tests passed with the binary present the same day).

Each record set is written to a `.jsonl` file as the generator writes a run (`record_generator.line`) and
read back by `build_evidence(path)`, the route the comparison took. Needs neither pyarrow nor the server.

- `AGREE`: an integer too large for a float in `system`, `data`, `probe` and `checkpoint` is unreadable
  where a number is wanted, and its valid siblings are still judged (AQ5-D2).
- `BOUNDS`: `data_checks._int` reads a whole number only within int64 (the author, Nov 27, 2026), for each
  integer a rule reports from, at 2**63 - 1, 2**63, -(2**63), -(2**63) - 1 and 2**64.
- `data_rank` is read within int64 too: outside it, rank 1 shares rank 0's data and nothing is duplicated.
- The engines' stated differences, where Python's behaviour stands (`STILL_DIFFER` and the u64 sum, held
  there as strict expected failures): an oversized `unavailable` reason and probe `error` are written as
  their digits, and `overflow_positions` sums exactly past 2**64 - 1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import record_generator as gen
import tensorquill
from tensorquill import evidence
from tensorquill.data_checks import detect_duplicate_batches

BIG = 10**400
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)


def _record(step: int, **fields: Any) -> dict[str, Any]:
    return {"schema_version": 1, "run_id": "aq5", "rank": 0, "attempt": 1, "step": step, **fields}


def _attempt(attempt: int, step: int, **fields: Any) -> dict[str, Any]:
    return {**_record(step, **fields), "attempt": attempt}


def _probe(share: list[float], logits: list[Any]) -> dict[str, Any]:
    return {"attention": {"blk1": {"entropy_share": share, "max_logit": logits}}}


def _evidence(records: list[dict[str, Any]], folder: Path) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "held.rank0.jsonl"
    path.write_text("".join(gen.line(r) for r in records), encoding="utf-8")
    return tensorquill.build_evidence(path)


def _verdict(built: dict[str, Any]) -> tuple:
    """The run's state, the incidents by kind and step, the checks listed as not made, and which kinds were
    unavailable and which checked (the rest are not configured)."""
    checks = built["kind_checks"]
    return (built["run_state"]["state"], [(i["kind"], i.get("step")) for i in built["incidents"]],
            [n["check"] for n in built.get("not_checked", [])],
            sorted(k for k, c in checks.items() if c["value"] == "unavailable"),
            sorted(k for k, c in checks.items() if c["value"] == "checked"))


# The record sets, copied unchanged from test_engines_oversized_integers.py (Nov 30, 2026).
AGREE: dict[str, list[dict[str, Any]]] = {
    # AQ-5's four held cases. Seeds 93, 340, 731, 750, 1490.
    "AQ5-D2 system with an oversized integer": [_record(39, system={"cuda": {"ooms": BIG}})],
    # Seeds 366, 729, 1352, 1413.
    "AQ5-D2 data with an oversized integer": [_record(37, data={"sampler_epoch": BIG})],
    # Seeds 482, 760, 1424; at 1371 Rust missed an attention_collapse incident Python reports.
    "AQ5-D2 probe with an oversized integer": [
        _record(0, probe={"attention": {"blk1": {"max_logit": [3.943363681, -BIG, 3.956723686]}}})],
    "AQ5-D2 checkpoint with an oversized integer": [_record(0, checkpoint={"save": {"after_step": BIG}})],
    # With valid siblings: Python's incident from the sibling, the oversized value none.
    "system: allocator_retries beside an oversized ooms": [
        _record(39, system={"cuda": {"ooms": BIG, "alloc_retries": 3}})],
    "system: a throttle reason list with an oversized member": [
        _record(5, system={"nvml": {"throttle": ["sw_thermal", BIG], "temperature_c": BIG, "power_w": 250.0}})],
    "data: a stall beside an oversized sampler_epoch": [
        _record(s, data={"batches": 1, "batch_hash": "v2:aa", "sampler_epoch": BIG}) for s in range(4)],
    "data: an oversized batch_hash is no hash": [_record(s, data={"batches": 1, "batch_hash": BIG}) for s in range(4)],
    "probe: an attention collapse beside oversized logits": [
        _record(s, probe=_probe([0.9, 0.9] if s < 6 else [0.1, 0.1], [3.9, -BIG, 3.96])) for s in range(10)],
    "probe: head numbers beside an oversized one": [
        _record(s, probe={"head": {"norm": BIG, "mean": 1.5 + s}}) for s in range(3)],
    "checkpoint: a resume's load manifest beside an oversized integer": [
        *(_attempt(1, s) for s in range(3)),
        _attempt(2, 2, checkpoint={"load": {"components": {"model": {}, "optimizer": {"entries": 0}, "rng": {}},
                                            "note": BIG}})],
    "checkpoint: an oversized integer is no tensor name": [
        *(_attempt(1, s) for s in range(3)),
        _attempt(2, 2, checkpoint={"load": {
            "components": {"model": {}, "optimizer": {"entries": 3}, "rng": {}, "data": {}},
            "tensors": {"state": "compared", "missing": {"count": 2, "names": ["a", BIG]},
                        "unexpected": {"count": 1, "names": [BIG]}}}})],
    # AQ-5 found these agree, and they must go on agreeing: each fits a float.
    "the integers that fit a float, in all four columns": [
        _record(s, system={"cuda": {"ooms": n, "alloc_retries": 1}}, data={"batches": 1, "batch_hash": "v2:b", "epoch": n},
                probe=_probe([0.5], [n, 3.0]), checkpoint={"save": {"after_step": n}})
        for s, n in enumerate([2**63, 2**64, -(2**63) - 1, 1e308])],
    # Nov 27, 2026: `_int` bounded at int64, as Rust's `int` reads a whole number. Until then Python
    # kept each of these as an integer and the engines differed.
    "data: an oversized batches count": [_record(s, data={"batches": BIG, "batch_hash": "v2:aa"}) for s in range(4)],
    # A batches count past int64 (2**64), which differed before D2 too, is `BOUNDS`' "batches at 2**64" below.
    "checkpoint: an oversized scheduler last_epoch": [
        *(_attempt(1, s) for s in range(3)),
        _attempt(2, 2, checkpoint={"load": {"components": {"model": {}, "optimizer": {"entries": 3}, "rng": {},
                                                           "scheduler": {"last_epoch": BIG}}}})],
}


# Records that read one integer at `n`, for each integer `_int` reads that a rule reports from or
# acts on. `epoch` is given as a pass and the pass after it, `lo` and `lo + 1`, with `n` one of them.
def _batches(n: int) -> list[dict[str, Any]]:
    return [_record(s, data={"batches": n, "batch_hash": "v2:aa"}) for s in range(4)]


def _passes(first: int, second: int, sampler_epoch: Any = None) -> list[dict[str, Any]]:
    out = []
    for s in range(6):
        data = {"batches": 1, "batch_hash": f"v2:{s % 3}", "epoch": first if s < 3 else second}
        if sampler_epoch is not None:
            data["sampler_epoch"] = sampler_epoch
        out.append(_record(s, data=data))
    return out


def _epoch(n: int) -> list[dict[str, Any]]:
    return _passes(n - 1, n) if n > 0 else _passes(n, n + 1)


def _last_epoch(n: int) -> list[dict[str, Any]]:
    return [*(_attempt(1, s) for s in range(3)),
            _attempt(2, 2, checkpoint={"load": {"components": {"model": {}, "optimizer": {"entries": 3}, "rng": {},
                                                               "scheduler": {"last_epoch": n}}}})]


def _entries_after(n: int) -> list[dict[str, Any]]:
    return [*(_attempt(1, s) for s in range(3)),
            _attempt(2, 2, checkpoint={"optimizer": {"entries_before": 0, "entries_after": n}})]


def _after_step(n: int) -> list[dict[str, Any]]:
    return [_attempt(1, 0, checkpoint={"save": {"after_step": n}}), *(_attempt(1, s) for s in range(1, 3)),
            _attempt(2, 2, data={"batches": 1, "batch_hash": "v2:q"})]


BOUNDARY = {"2**63 - 1": INT64_MAX, "2**63": 2**63, "-(2**63)": INT64_MIN, "-(2**63) - 1": INT64_MIN - 1,
            "2**64": 2**64}
FIELDS = {"batches": _batches, "epoch": _epoch, "sampler_epoch": lambda n: _passes(0, 1, n),
          "last_epoch": _last_epoch, "entries_after": _entries_after, "after_step": _after_step}
# "batches at 2**64" is a batches count past int64, which differed before D2 too.
BOUNDS = {f"{field} at {name}": (make, n) for field, make in FIELDS.items() for name, n in BOUNDARY.items()}


# What `build_evidence` gave on each, Nov 30, 2026: (state, incidents, not_checked, unavailable, checked).
AGREE_VERDICT = {
    "AQ5-D2 system with an oversized integer": ("healthy", [], [], [],
        ["allocator_retries", "memory_growth", "memory_pressure", "repeated_steps"]),
    "AQ5-D2 data with an oversized integer": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "AQ5-D2 probe with an oversized integer": ("healthy", [], [], [],
        ["attention_collapse", "attention_logit_growth", "attention_uniform", "repeated_steps"]),
    "AQ5-D2 checkpoint with an oversized integer": ("healthy", [], [], [], ["repeated_steps", "resume_incomplete"]),
    "system: allocator_retries beside an oversized ooms": ("healthy", [("allocator_retries", 39)], [], [],
        ["allocator_retries", "memory_growth", "memory_pressure", "repeated_steps"]),
    "system: a throttle reason list with an oversized member": ("healthy", [("gpu_throttled", 5)], [], [],
        ["gpu_throttled", "hardware_errors", "repeated_steps"]),
    "data: a stall beside an oversized sampler_epoch": ("unhealthy", [("data_stalled", 1)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "data: an oversized batch_hash is no hash": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "probe: an attention collapse beside oversized logits": ("unhealthy", [("attention_collapse", 6)], [], [],
        ["attention_collapse", "attention_logit_growth", "attention_uniform", "repeated_steps"]),
    "probe: head numbers beside an oversized one": ("healthy", [], [], [], ["repeated_steps"]),
    "checkpoint: a resume's load manifest beside an oversized integer": ("degraded", [("resume_incomplete", 2)],
        ["resume_lr"], ["resume_lr_change"], ["repeated_steps", "resume_incomplete"]),
    "checkpoint: an oversized integer is no tensor name": ("degraded", [("resume_incomplete", 2)], ["resume_lr"],
        ["resume_lr_change"], ["repeated_steps", "resume_incomplete"]),
    "the integers that fit a float, in all four columns": ("unhealthy",
        [("data_stalled", 1), ("allocator_retries", 0)], [], [], ["allocator_retries", "attention_collapse",
        "attention_logit_growth", "attention_uniform", "data_stalled", "epoch_order_repeated", "memory_growth",
        "memory_pressure", "repeated_steps", "resume_data_mismatch", "resume_incomplete"]),
    "data: an oversized batches count": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "checkpoint: an oversized scheduler last_epoch": ("degraded", [("resume_incomplete", 2)], ["resume_lr"],
        ["resume_lr_change"], ["repeated_steps", "resume_incomplete"]),
}

BOUNDS_VERDICT = {
    "batches at 2**63 - 1": ("unhealthy", [("data_stalled", 1)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "batches at 2**63": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "batches at -(2**63)": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "batches at -(2**63) - 1": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "batches at 2**64": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "epoch at 2**63 - 1": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "epoch at 2**63": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "epoch at -(2**63)": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "epoch at -(2**63) - 1": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "epoch at 2**64": ("healthy", [], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "sampler_epoch at 2**63 - 1": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "sampler_epoch at 2**63": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "sampler_epoch at -(2**63)": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "sampler_epoch at -(2**63) - 1": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "sampler_epoch at 2**64": ("unhealthy", [("epoch_order_repeated", 3)], [], [],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_data_mismatch"]),
    "last_epoch at 2**63 - 1": ("degraded", [("resume_incomplete", 2)], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "last_epoch at 2**63": ("degraded", [("resume_incomplete", 2)], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "last_epoch at -(2**63)": ("degraded", [("resume_incomplete", 2)], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "last_epoch at -(2**63) - 1": ("degraded", [("resume_incomplete", 2)], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "last_epoch at 2**64": ("degraded", [("resume_incomplete", 2)], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "entries_after at 2**63 - 1": ("degraded", [("resume_incomplete", 2)], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "entries_after at 2**63": ("degraded", [], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "entries_after at -(2**63)": ("degraded", [], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "entries_after at -(2**63) - 1": ("degraded", [], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "entries_after at 2**64": ("degraded", [], ["resume_lr"], ["resume_lr_change"],
        ["repeated_steps", "resume_incomplete"]),
    "after_step at 2**63 - 1": ("degraded", [], ["resume_lr", "resume_data", "resume_state"],
        ["resume_data_mismatch", "resume_incomplete", "resume_lr_change"],
        ["data_stalled", "epoch_order_repeated", "repeated_steps"]),
    "after_step at 2**63": ("degraded", [("resume_incomplete", 2)], ["resume_lr", "resume_data"],
        ["resume_data_mismatch", "resume_lr_change"],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_incomplete"]),
    "after_step at -(2**63)": ("degraded", [("resume_incomplete", 2)], ["resume_lr", "resume_data"],
        ["resume_data_mismatch", "resume_lr_change"],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_incomplete"]),
    "after_step at -(2**63) - 1": ("degraded", [("resume_incomplete", 2)], ["resume_lr", "resume_data"],
        ["resume_data_mismatch", "resume_lr_change"],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_incomplete"]),
    "after_step at 2**64": ("degraded", [("resume_incomplete", 2)], ["resume_lr", "resume_data"],
        ["resume_data_mismatch", "resume_lr_change"],
        ["data_stalled", "epoch_order_repeated", "repeated_steps", "resume_incomplete"]),
}


def test_every_case_has_its_verdict():
    assert list(AGREE_VERDICT) == list(AGREE) and list(BOUNDS_VERDICT) == list(BOUNDS)


@pytest.mark.parametrize("name", list(AGREE))
def test_an_oversized_integer_in_a_json_field_is_unreadable_and_its_siblings_are_judged(name, tmp_path):
    assert _verdict(_evidence(AGREE[name], tmp_path)) == AGREE_VERDICT[name]


@pytest.mark.parametrize("name", list(BOUNDS))
def test_an_integer_a_rule_reads_is_read_only_within_int64(name, tmp_path):
    make, n = BOUNDS[name]
    assert _verdict(_evidence(make(n), tmp_path)) == BOUNDS_VERDICT[name]


def test_an_oversized_integer_is_no_tensor_name(tmp_path):
    built = _evidence(AGREE["checkpoint: an oversized integer is no tensor name"], tmp_path)
    [incident] = built["incidents"]
    assert incident["changes"][0]["findings"] == [
        {"component": "model", "finding": "missing_tensors", "count": 2, "tensors": ["a"]}]
    assert built["checkpoint_tensors"]["entries"][0]["missing"] == {"count": 2, "names": ["a"]}
    assert built["checkpoint_tensors"]["entries"][0]["unexpected"] == {"count": 1, "names": []}


def test_an_attention_collapse_beside_oversized_logits_keeps_the_readable_logits(tmp_path):
    built = _evidence(AGREE["probe: an attention collapse beside oversized logits"], tmp_path)
    assert built["attention_trends"]["listed"] == [{
        "module": "blk1", "points": 10, "first_step": 0, "last_step": 9, "first": 3.96, "last": 3.96, "growth": 1.0,
        "per_100_steps": 0.0}]


# --- data_rank, across two ranks ---------------------------------------------------------------------------


def _two_ranks(share: Any, folder: Path) -> list[dict[str, Any]]:
    records = []
    for rank, given in ((0, 1), (1, share)):
        path = folder / f"held.rank{rank}.jsonl"
        path.write_text("".join(gen.line({**_record(s, data={"batches": 1, "batch_hash": f"v2:{s}", "data_rank": given}),
                                          "rank": rank}) for s in range(3)), encoding="utf-8")
        records += tensorquill.load_records(path, all_attempts=True)
    return records


DUPLICATED = {"kind": "duplicate_batches", "step": 0, "ranks": [0, 1], "duplicated_steps": 3, "ranks_compared": [0, 1]}


@pytest.mark.parametrize(("share", "found"), [
    (INT64_MAX, DUPLICATED), (INT64_MIN, DUPLICATED), (2**63, None), (INT64_MIN - 1, None), (2**64, None), (BIG, None)],
    ids=["2**63 - 1", "-(2**63)", "2**63", "-(2**63) - 1", "2**64", "10**400"])
def test_a_data_rank_is_read_only_within_int64(share, found, tmp_path):
    """Rank 1's share is `share`, or its own rank where `share` is not read: then it shares rank 0's data, and
    the same batches are no duplicate. Within int64 the two ranks read different shares of one dataset."""
    records = _two_ranks(share, tmp_path)
    assert detect_duplicate_batches(evidence.resolve_attempts(list(records))) == found
    assert evidence.compare_replicas(records) == {"steps": [], "replica_drift": []}


# --- where the two engines were left to differ, and Python's behaviour stands -------------------------------


def test_an_oversized_unavailable_reason_is_written_as_its_digits(tmp_path):
    """The engines' stated difference (STILL_DIFFER, the author, Nov 27, 2026: "a capture never writes an
    integer there"): Python writes `str(10**400)`, Rust wrote the unreadable text."""
    built = _evidence([_record(5, system={"cuda": {"unavailable": BIG}})], tmp_path)
    assert built["not_checked"] == [{**built["not_checked"][0], "check": "cuda_memory", "reason": str(BIG)}]
    assert _verdict(built) == ("degraded", [], ["cuda_memory"], ["allocator_retries", "memory_growth",
                                                                 "memory_pressure"], ["repeated_steps"])


def test_an_oversized_probe_error_is_written_as_its_digits(tmp_path):
    """As above, for a failed probe's `error`: the reason ends with the integer's digits."""
    built = _evidence([_record(0, probe={"error": BIG})], tmp_path)
    [entry] = built["not_checked"]
    assert entry["check"] == "probe" and entry["reason"] == "1 of 1 probe failed, the first at step 0: " + str(BIG)
    assert _verdict(built) == ("degraded", [], ["probe"], ["attention_collapse", "attention_logit_growth",
                                                           "attention_uniform"], ["repeated_steps"])


def _positions(count: int, folder: Path) -> dict[str, Any]:
    records = [_record(s, probe={"head": {"mean": 1.0, "overflow_positions": INT64_MAX}}) for s in range(count)]
    return _evidence(records, folder)["head_trends"]["overflow_positions"]


def test_overflow_positions_sum_two_of_the_largest_int64_exactly(tmp_path):
    assert _positions(2, tmp_path) == {"probes": 2, "positions": 2**64 - 2, "most": INT64_MAX, "first_step": 0,
                                       "latest_step": 1}


def test_overflow_positions_sum_exactly_past_the_largest_u64(tmp_path):
    """The engines' stated difference (held as a strict expected failure on the raw route): Python's sum is
    the exact integer, where Rust's u64 sum stopped at 2**64 - 1. "No capture counts that many positions"."""
    found = _positions(3, tmp_path)
    assert found["positions"] == 3 * INT64_MAX == 27670116110564327421 and found["positions"] > 2**64 - 1
    assert type(found["positions"]) is int and json.loads(json.dumps(found))["positions"] == 3 * INT64_MAX
