"""Generated runs with malformed values (`record_generator.py`) through the Python detectors: nothing raises
but a refusal by name, and the evidence holds its invariants.

Lane 4H added this file on Nov 30, 2026. Until then the only test that ran `build_evidence` over generated runs
was `test_generated_engines.py::test_both_engines_agree_on_a_generated_run`, which compared the two engines and
needed pyarrow and the server binary; this is its Python half, so the rule keeps a holder when the Rust engine
goes. Each case is written as the SDK writes a run, one `.jsonl` file per rank, and read by
`build_evidence(path)`; a case of several ranks is also read across ranks (`detect_duplicate_batches` over
`resolve_attempts`, and `compare_replicas`), as the comparison did.

A refusal is allowed only as the readers refuse by name: `MalformedRecordError` naming an identity field, or the
`ValueError` that names records of more than one run (a record whose `run_id` the generator left out). Any
other exception fails. Which default seeds refuse, and where, is written out (`REFUSED`), as it was on Nov 30,
2026 at commit 9cf4507 with `GENERATOR_VERSION` 1.

The engines' stated difference AQ5-D5 (a router count above 2**53; seed 13, and `HELD` in
`test_generated_engines.py`, both strict expected failures there) is held here on Python's side: Python divides
the exact integers, so a starved expert's share is the correctly rounded quotient of the window's sums.

`TENSORQUILL_GENERATED_SEEDS=<n>` runs seeds 0 to n-1 and `<a>-<b>` seeds a to b-1, as in
`test_generated_engines.py`; `REFUSED` is then checked only on the seeds it names. Needs neither pyarrow nor the
server binary. The 40 default seeds and the tests below took 2.2 s together (Apple M1 Pro, 16 GB, Nov 30, 2026).
"""

from __future__ import annotations

import json
import math
import os
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import record_generator as gen
import tensorquill
from tensorquill import evidence
from tensorquill.data_checks import detect_duplicate_batches
from tensorquill.identity import MalformedRecordError

SEEDS = 40
SEEDS_ENV = "TENSORQUILL_GENERATED_SEEDS"
IDENTITY = ("schema_version", "run_id", "rank", "attempt", "step")
MORE_THAN_ONE_RUN = "these records come from more than one run"

# (seed, rank) -> the field a reader refused, among the default seeds. "run_id" is the ValueError above.
REFUSED = {(5, 0): "step", (14, 0): "schema_version", (37, 0): "run_id"}
# Seeds whose cross-rank reading refuses, and which reading: seed 37's records hold one with no run_id.
REFUSED_ACROSS_RANKS = {37: "compare_replicas"}


def _seeds() -> list[int]:
    given = os.environ.get(SEEDS_ENV, "").strip()
    if not given:
        return list(range(SEEDS))
    if "-" in given:
        low, high = (int(part) for part in given.split("-", 1))
        return list(range(low, high))
    return list(range(int(given)))


def _refused_field(error: Exception) -> str:
    """The field a refusal names; any other exception is raised again."""
    if isinstance(error, MalformedRecordError) and error.field in IDENTITY:
        return error.field
    if type(error) is ValueError and str(error).startswith(MORE_THAN_ONE_RUN) and "run_id" in str(error):
        return "run_id"
    raise error


ALL_KINDS = set(tensorquill.build_evidence([{"run_id": "r", "rank": 0, "step": 0, "grad_norm": 1.0}])["kind_checks"])


def invariant_breaks(built: dict[str, Any]) -> list[str]:
    """What the evidence of one rank must hold whatever its records were (checked on seeds 0 to 399, Nov 30,
    2026: none broken)."""
    found = []
    state = built["run_state"]["state"]
    if state not in ("healthy", "degraded", "unhealthy"):
        found.append(f"run_state {state!r}")
    checks = built["kind_checks"]
    if set(checks) != ALL_KINDS:
        found.append(f"kind_checks has {sorted(set(checks) ^ ALL_KINDS)} apart")
    not_checked = built.get("not_checked", [])
    listed = {n.get("check") for n in not_checked}
    for kind, check in checks.items():
        if check["value"] not in evidence.KIND_CHECK_VALUES:
            found.append(f"{kind}: value {check['value']!r}")
        if "records" in check and check["enough_history"] is not (check["records"] >= check["records_needed"]):
            found.append(f"{kind}: enough_history {check['enough_history']} with {check['records']} of {check['records_needed']}")
        if check["value"] == "unavailable" and check.get("check") not in listed:
            found.append(f"{kind}: unavailable, but its check {check.get('check')!r} is not listed as not made")
    if not all(isinstance(n.get("check"), str) and isinstance(n.get("reason"), str) for n in not_checked):
        found.append("a not_checked entry without a check and a reason")
    if not_checked and state == "healthy":
        found.append("checks were not made and the run reads healthy")
    for incident in built["incidents"]:
        kind = incident.get("kind")
        if not isinstance(kind, str) or checks.get(kind, {}).get("value") != "checked":
            found.append(f"incident {kind!r} of a kind that was not checked")
        if not (incident.get("step") is None or type(incident["step"]) is int):
            found.append(f"incident {kind!r} at step {incident.get('step')!r}")
        if incident.get("class") in ("anomaly", "invariant") and state != "unhealthy":
            found.append(f"{incident.get('class')} {kind!r} in a run that reads {state}")
    steps = [s["step"] for s in built.get("samples", [])]
    if steps != sorted(steps):
        found.append("samples out of step order")
    try:
        json.dumps(built)
    except (TypeError, ValueError) as error:
        found.append(f"not JSON: {error}")
    return found


@pytest.mark.parametrize("seed", _seeds())
def test_a_generated_run_is_judged_or_refused_by_name_and_its_evidence_holds(seed, tmp_path):
    case = gen.generate(seed)
    paths = gen.write(case, tmp_path)
    refused = {}
    for rank, path in paths.items():
        try:
            built = tensorquill.build_evidence(path)
        except Exception as error:  # noqa: BLE001  only a refusal by name passes _refused_field
            refused[(seed, rank)] = _refused_field(error)
            continue
        assert invariant_breaks(built) == [], f"{case.describe()}, rank {rank}"
    if seed < SEEDS:
        assert refused == {key: field for key, field in REFUSED.items() if key[0] == seed}, case.describe()
    if len(paths) > 1:
        try:
            records = [r for path in paths.values() for r in tensorquill.load_records(path, all_attempts=True)]
        except Exception as error:  # noqa: BLE001
            _refused_field(error)
            return
        failed = None
        try:
            detect_duplicate_batches(evidence.resolve_attempts(list(records)))
        except Exception as error:  # noqa: BLE001
            _refused_field(error)
            failed = "detect_duplicate_batches"
        try:
            evidence.compare_replicas(records)
        except Exception as error:  # noqa: BLE001
            _refused_field(error)
            failed = failed or "compare_replicas"
        if seed < SEEDS:
            assert failed == REFUSED_ACROSS_RANKS.get(seed), case.describe()


def test_the_default_seeds_reach_most_kinds_and_are_mostly_judged(tmp_path):
    reached: set[str] = set()
    judged = files = 0
    for seed in range(SEEDS):
        for path in gen.write(gen.generate(seed), tmp_path / str(seed)).values():
            files += 1
            try:
                built = tensorquill.build_evidence(path)
            except Exception as error:  # noqa: BLE001
                _refused_field(error)
                continue
            judged += 1
            reached |= {i["kind"] for i in built["incidents"]}
    assert files == 56 and judged == 53, (files, judged)
    assert len(reached) >= 12, sorted(reached)


def test_the_invariants_catch_what_they_name():
    built = tensorquill.build_evidence([{"run_id": "r", "rank": 0, "step": s, "grad_norm": 1.0} for s in range(3)])
    assert invariant_breaks(built) == []
    broken = json.loads(json.dumps(built))
    broken["not_checked"] = [{"check": "made up", "reason": "x"}]
    broken["kind_checks"]["grad_spike"]["value"] = "unavailable"
    assert invariant_breaks(broken) == ["grad_spike: unavailable, but its check None is not listed as not made",
                                        "checks were not made and the run reads healthy"]


# --- AQ5-D5: a router count above 2**53 ----------------------------------------------------------------------


def _aq5(step: int, **fields: Any) -> dict[str, Any]:
    return {"schema_version": 1, "run_id": "aq5", "rank": 0, "attempt": 1, "step": step, **fields}


def _window_shares(samples: list[dict[str, Any]], router: str, at: int, window: int = 50) -> dict[str, float]:
    """Each expert's share of the router's last `window` samples up to step `at`, as the exact quotient."""
    recent = [s for s in samples if s["router"] == router and s["step"] <= at and not s.get("missing")][-window:]
    assert len(recent) == window
    sums = [sum(column) for column in zip(*(s["counts"] for s in recent))]
    tokens = sum(s["routed_tokens"] for s in recent)
    return {str(expert): float(Fraction(total, tokens)) for expert, total in enumerate(sums, 1)}


def _float_shares(samples: list[dict[str, Any]], router: str, at: int, window: int = 50) -> dict[str, float]:
    recent = [s for s in samples if s["router"] == router and s["step"] <= at and not s.get("missing")][-window:]
    sums = [sum(column) for column in zip(*(s["counts"] for s in recent))]
    tokens = float(sum(s["routed_tokens"] for s in recent))
    return {str(expert): float(total) / tokens for expert, total in enumerate(sums, 1)}


def _diversity(shares: list[float], experts: int) -> float:
    """As `evidence._diversity_from_counts` makes it from the shares."""
    return math.exp(-math.fsum(s * math.log(s) for s in shares if s > 0)) / experts


def test_aq5_d5_a_count_above_2_to_the_53_gives_exact_shares(tmp_path):
    """`HELD`'s record set: 49 steps of counts near 65, then one count of 2**53 + 1. The engines' stated
    difference: Python divides the integers exactly, Rust divided their floats, so `starved_shares` and
    `diversity` differed in the last digits. Python's stands."""
    records = ([_aq5(step, moe={"r1": [68, 64, 70, 66, 61, 65, 64, 62]}) for step in range(49)]
               + [_aq5(49, moe={"r1": [68, 64, 2**53 + 1, 66, 61, 65, 64, 62]})])
    path = tmp_path / "held.rank0.jsonl"
    path.write_text("".join(gen.line(r) for r in records), encoding="utf-8")
    built = tensorquill.build_evidence(path)
    last = built["samples"][-1]
    assert (last["step"], last["routed_tokens"], last["overloaded"], last["starved"]) == (
        49, 9007199254741443, [3], [1, 2, 4, 5, 6, 7, 8])
    exact = _window_shares(built["samples"], "r1", 49)
    assert last["starved_shares"] == {e: exact[e] for e in map(str, last["starved"])}
    assert last["starved_shares"]["1"] == 3.774758283714665e-13
    # The comparison could not tell the two apart unless the float division differs somewhere: it does.
    assert any(_float_shares(built["samples"], "r1", 49)[e] != exact[e] for e in last["starved_shares"])
    # Diversity is exp(entropy) / experts over the step's shares. Made from the exact quotients it is Python's value
    # to the last bit (the same log and exp on both sides of the comparison, so on any platform); made from the
    # quotients of the counts' floats it is not.
    counts = last["counts"]
    total = sum(counts)
    assert last["diversity"] == _diversity([float(Fraction(c, total)) for c in counts], len(counts))
    assert last["diversity"] != _diversity([float(c) / float(total) for c in counts], len(counts))
    assert [(i["kind"], i["step"]) for i in built["incidents"]] == [("moe_imbalance", 49), ("starved_experts", 49)]
    shares = {str(e["expert"]): e["window_share"] for e in built["incidents"][1]["experts"]}
    assert shares == last["starved_shares"]


def test_aq5_d5_seed_13_gives_exact_shares(tmp_path):
    """Generator seed 13 meets the same finding on rank 1 (`KNOWN` in `test_generated_engines.py`)."""
    paths = gen.write(gen.generate(13), tmp_path)
    built = tensorquill.build_evidence(paths[1])
    [sample] = [s for s in built["samples"] if any(abs(c) > 2**53 for c in s["counts"])]
    assert (sample["step"], sample["router"], sample["routed_tokens"]) == (59, "r1", 9007199254741443)
    exact = _window_shares(built["samples"], "r1", 59)
    assert sample["starved_shares"] == {e: exact[e] for e in sample["starved_shares"]}
    assert sorted(sample["starved_shares"], key=int) == ["1", "2", "4", "5", "6", "7", "8"]
    assert any(_float_shares(built["samples"], "r1", 59)[e] != exact[e] for e in sample["starved_shares"])
    assert [s for s in tensorquill.build_evidence(paths[0])["samples"] if any(abs(c) > 2**53 for c in s["counts"])] == []
