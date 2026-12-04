"""The six threshold options and `update_window` each change the Python detectors' verdict as documented, and the
Python behaviours that the engine comparison tests (removed with the Rust detectors) pinned inside their comparisons.

Lane 4H added this file on Nov 30, 2026, so that these keep a holder when the Rust detectors go.
The engine comparisons held every option (`OPTIONS`, `update_window`) only as "Rust gives Python's result",
with "some record set moves" as its one Python claim; the README says each value "changes at least one incident
in Python". Here each value is held to what it changes, on a record set of its own: `everything`, `moe_edges` and
`edges` (`_records.py`), or a top-1 router built below where those sets do not reach a value. The Gate 1
fixtures, which those comparisons also used, are left out (their module builds the held-out records). The
values are what `build_evidence` gave on Nov 30, 2026 at commit 9cf4507.

Also held, from inside those comparison tests: a step written twice in one attempt is
reported with its first writing's scalars; attempts are read in the order they first appear; two ranks without
`rank=` are refused; the all-ranks view refuses a file. Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence
from _records import edges, everything, moe_edges, record, wobble
from test_update_size import quiet, step as update_step

SDK = Path(__file__).resolve().parents[1]
SRC = SDK / "src"


def child_env() -> dict[str, str]:
    """The child imports this checkout's package, as pytest's `pythonpath` makes the tests do. The same body as
    `test_mcp_server.child_env`, which is not imported: importing that module builds the Gate 1 fixtures."""
    inherited = os.environ.get("PYTHONPATH")
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC), *([inherited] if inherited else [])])}


def _router(share: float, start: int, steps: int = 30, experts: int = 8, top_k: int = 1) -> list[dict]:
    """A router of `experts`, even until `start`, then expert 1 takes `share` of 8,000 tokens a step."""
    out = []
    for s in range(steps):
        counts = [1000] * experts
        if s >= start:
            rest = (1 - share) / (experts - 1)
            counts = [int(round(share * 8000))] + [int(round(rest * 8000))] * (experts - 1)
        out.append(record(s, run="options", moe={"r": counts}, moe_top_k={"r": top_k}))
    return out


SETS = {
    "everything": everything(),
    "moe edges": moe_edges(),
    "edge apart": edges()["apart"],
    "a share of 0.3 from step 15": _router(0.3, 15),
    "a share of 0.45 from step 15": _router(0.45, 15),
    "a share of 0.6 from step 15": _router(0.6, 15),
    "a share of 0.45 from step 0": _router(0.45, 0),
}

# (option, record set, kind): the (step, overloaded or None) of that kind's incident without and with the option;
# None where there is no such incident. Every other incident of the set is unchanged by (kind, step).
EFFECTS = [
    ({"overload_threshold": 0.0}, "a share of 0.3 from step 15", "moe_imbalance", None, (15, [1])),
    ({"overload_threshold": 0.2}, "a share of 0.3 from step 15", "moe_imbalance", None, (15, [1])),
    ({"overload_threshold": 0.5}, "a share of 0.45 from step 15", "moe_imbalance", (15, [1]), None),
    ({"overload_threshold": 0.9}, "a share of 0.6 from step 15", "moe_imbalance", (15, [1]), None),
    ({"drift_tolerance": 0.0}, "everything", "replica_drift", (175, None), (0, None)),
    ({"drift_tolerance": 1e-3}, "edge apart", "replica_drift", (3, None), None),
    ({"drift_tolerance": 0.5}, "edge apart", "replica_drift", (3, None), None),
    ({"starve_window": 1}, "everything", "starved_experts", (52, None), (0, None)),
    ({"starve_window": 10}, "everything", "starved_experts", (52, None), (10, None)),
    ({"starve_window": 20}, "everything", "starved_experts", (52, None), (20, None)),
    # No share is below 0 (until Dec 4, 2026 router a's expert 2 held -16 tokens from step 60, flagged at 106).
    ({"starve_ratio": 0.0}, "everything", "starved_experts", (52, None), None),
    ({"top_k": 1}, "everything", "moe_imbalance", (60, list(range(9, 16))), (250, [1])),
    ({"top_k": 2}, "everything", "moe_imbalance", (60, list(range(9, 16))), (250, [1])),
    ({"top_k": 1}, "moe edges", "moe_imbalance", (3, [1, 2, 3, 4]), (3, [])),
    ({"top_k": 2}, "moe edges", "moe_imbalance", (3, [1, 2, 3, 4]), (3, [])),
    ({"top_k": 3}, "a share of 0.45 from step 0", "moe_imbalance", (0, [1]), None),
    ({"top_k": 8}, "a share of 0.45 from step 0", "moe_imbalance", (0, [1]), None),
    ({"overload_threshold": 0.5, "drift_tolerance": 1e-3, "starve_window": 20, "starve_ratio": 0.5, "top_k": 2},
     "everything", "moe_imbalance", (60, list(range(9, 16))), (250, [1])),
    ({"overload_threshold": 0.5, "drift_tolerance": 1e-3, "starve_window": 20, "starve_ratio": 0.5, "top_k": 2},
     "everything", "starved_experts", (52, None), (20, None)),
    ({"overload_threshold": 0.5, "drift_tolerance": 1e-3, "starve_window": 20, "starve_ratio": 0.5, "top_k": 2},
     "edge apart", "replica_drift", (3, None), None),
]
_evidence: dict = {}


def _incidents(name: str, **options) -> list[dict]:
    key = (name, tuple(sorted(options.items())))
    if key not in _evidence:
        _evidence[key] = tensorquill.build_evidence(SETS[name], **options)["incidents"]
    return _evidence[key]


def _of(incidents: list[dict], kind: str):
    found = [i for i in incidents if i["kind"] == kind]
    assert len(found) <= 1
    return (found[0]["step"], found[0].get("overloaded")) if found else None


def _label(effect) -> str:
    option, name, kind = effect[:3]
    return ",".join(f"{k}={v}" for k, v in option.items()) + f"-{name}-{kind}"


@pytest.mark.parametrize("effect", EFFECTS, ids=_label)
def test_an_option_changes_the_incident_it_judges(effect):
    option, name, kind, before, after = effect
    usual, given = _incidents(name), _incidents(name, **option)
    assert _of(usual, kind) == before and _of(given, kind) == after
    if len(option) == 1:  # the combination moves more than one kind: test_the_options_combine below
        others = [(i["kind"], i["step"]) for i in usual if i["kind"] != kind]
        assert [(i["kind"], i["step"]) for i in given if i["kind"] != kind] == others


def test_the_options_combine():
    combined = {"overload_threshold": 0.5, "drift_tolerance": 1e-3, "starve_window": 20, "starve_ratio": 0.5, "top_k": 2}
    assert [(i["kind"], i["step"]) for i in _incidents("everything", **combined)] == [
        ("moe_imbalance", 250), ("starved_experts", 20), ("grad_spike", 150), ("stalled_weights", 245),
        ("loss_scale_trouble", 271), ("activation_spike", 130), ("activation_drift", 185), ("dead_activations", 215),
        ("non_finite", 40), ("replica_drift", 175)]
    assert [(i["kind"], i["step"]) for i in _incidents("everything")] == [
        ("moe_imbalance", 60), ("starved_experts", 52), ("grad_spike", 150), ("stalled_weights", 245),
        ("loss_scale_trouble", 271), ("activation_spike", 130), ("activation_drift", 185), ("dead_activations", 215),
        ("non_finite", 40), ("replica_drift", 175)]


def test_every_option_value_has_an_effect_held():
    values = {(k, v) for option, *_ in EFFECTS for k, v in option.items()}
    for key, given in (("overload_threshold", (0.0, 0.2, 0.5, 0.9)), ("drift_tolerance", (0.0, 1e-3, 0.5)),
                       ("starve_window", (1, 10, 20)), ("starve_ratio", (0.0, 0.5, 0.9)), ("top_k", (1, 2, 3, 8))):
        assert {(key, v) for v in given} - values <= {("starve_ratio", 0.5), ("starve_ratio", 0.9)}, key


STARVED_AT = {  # router a's experts are flagged when their share falls below `ratio` times an even share
    None: (106, 106), 0.5: (83, 84), 0.9: (60, 61),
}


@pytest.mark.parametrize("ratio", [None, 0.5, 0.9])
def test_the_starve_ratio_moves_when_router_a_is_starved(ratio):
    """The higher the ratio, the earlier a share counts as starved: router a's experts after its collapse at step 60
    are flagged at 106 by default (0.1), at 83 with 0.5 and at 60 with 0.9; router b's expert 8 at 52 in each."""
    incidents = _incidents("everything", **({} if ratio is None else {"starve_ratio": ratio}))
    [starved] = [i for i in incidents if i["kind"] == "starved_experts"]
    steps = {(e["router"], e["expert"]): e["step"] for e in starved["experts"]}
    assert starved["step"] == 52 and steps[("b", 8)] == 52 and len(steps) == 25
    first, expert_2 = STARVED_AT[ratio]
    assert {s for (router, e), s in steps.items() if router == "a" and e != 2} == {first}
    assert steps[("a", 2)] == expert_2


@pytest.mark.parametrize("warmup", [1, 4, 11, 12, 500])
def test_the_update_window_is_the_baseline_an_update_spike_needs(warmup):
    """Thirteen records with a jump on the last: found with a baseline of up to eleven changes."""
    built = tensorquill.build_evidence(quiet(12) + [update_step(12, small=0.3, total=4.5)], update_window=warmup)
    assert bool([i for i in built["incidents"] if i["kind"] == "update_spike"]) is (warmup <= 11)
    assert built["kind_checks"]["update_spike"]["records_needed"] == warmup + 2


# --- Python behaviours the engine comparisons pinned inside their comparisons -----------------------------------


def test_a_step_written_twice_in_one_attempt_is_reported_with_the_scalars_of_its_first_writing():
    def row(step, salt):
        return record(step, 1, grad_norm=wobble(step), scalars={"train/loss": 2.0 - step / 100 + salt})

    incidents = tensorquill.build_evidence([row(s, 0) for s in range(40)] + [row(s, 1) for s in range(30, 50)])["incidents"]
    assert [i["kind"] for i in incidents] == ["repeated_steps"]
    assert incidents[0]["scalars"]["train/loss"]["value"] == pytest.approx(1.7)


def test_attempts_are_read_in_the_order_they_first_appear_whatever_their_numbers():
    first = [record(s, 1, grad_norm=wobble(s), lr=[1e-3 * min(1.0, (s + 1) / 100)], scalars={"train/loss": 2.0 - s / 1000})
             for s in range(120)]
    resumed = [record(s, 2, grad_norm=wobble(s), lr=[1e-3 * min(1.0, (s - 99) / 100)],
                      scalars={"train/loss": 2.02 - s / 1000}) for s in range(100, 150)]
    assert [(i["kind"], i["step"]) for i in tensorquill.build_evidence(first + resumed)["incidents"]] == [
        ("resume_lr_change", 100)]
    assert evidence.resolve_attempts(first + resumed) == first[:100] + resumed
    # The other way round, attempt 1 is the later one: it starts the numbering again at step 0, so it replaces
    # every step of attempt 2, and no resume is left to compare. Read by number instead, attempt 2 would be the
    # later one and the run would read as `first + resumed` does.
    assert [(i["kind"], i["step"]) for i in tensorquill.build_evidence(resumed + first)["incidents"]] == [
        ("repeated_steps", 100)]
    assert evidence.resolve_attempts(resumed + first) == first


def test_two_ranks_without_rank_are_refused():
    rows = [record(s, 1) for s in range(5)] + [{**record(s, 1), "rank": 1} for s in range(5)]
    with pytest.raises(ValueError, match="pass rank="):
        tensorquill.build_evidence(rows)


def test_the_all_ranks_view_refuses_a_file(tmp_path):
    capture = tmp_path / "run.jsonl"
    capture.write_text("".join(json.dumps(r) + "\n" for r in moe_edges()), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "tensorquill", str(capture), "--rank", "all"], capture_output=True,
                          text=True, timeout=120, cwd=SDK, env=child_env())
    assert done.returncode == 2, done.stdout
    assert "needs a run folder" in done.stderr
