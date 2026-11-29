"""Lane Y2's tests (Nov 20, 2026), DET-13, the open part: a step a compact file keeps has its
expert load table when the step it is compared with was left out, with every delta `n/a`.
"""

from __future__ import annotations

import json

import pytest

import tensorquill


# --- DET-13: a kept step's expert load when the step it is compared with was left out --------

def _moe(incidents: list[dict], quiet_until: int = 0) -> dict:
    """Hand-built evidence of two routers of four experts over 200 steps (as lane X5's tests):
    router 1 routes no token before `quiet_until`, router 2 routes from step 0."""
    samples = []
    for step in range(200):
        for layer, counts in ((1, [0, 0, 0, 0] if step < quiet_until else [10 + step % 3, 10, 10, 10]),
                              (2, [12 + 6 * (step % 2), 9 + step % 2, 10, 10])):
            samples.append({"step": step, "layer": layer, "router": f"model.layers.{layer}.mlp.router",
                            "counts": counts, "routed_tokens": sum(counts), "diversity": 0.9,
                            "overloaded": [], "dead": [], "starved": []})
    return {"run_id": "y2-moe", "expert_count": 4, "layer_count": 2, "samples": samples, "incidents": incidents}


def _compact(full: dict, window: int) -> dict:
    from tensorquill.compact import compact_evidence

    return json.loads(json.dumps(compact_evidence(full, window=window)))  # as read back from the file


def _deltas(table: str) -> list[str]:
    return [line.split("|")[3].strip() for line in table.splitlines()[4:]]


def _loads(table: str) -> list[str]:
    return [line.split("|")[2].strip() for line in table.splitlines()[4:]]


def test_det13_a_kept_step_whose_baseline_was_left_out_shows_its_loads_with_no_delta():
    full = _moe([{"kind": "moe_imbalance", "step": 100, "layer": 2}])
    small = _compact(full, window=3)
    assert small["compact"]["kept_steps"] == [[97, 103]]
    table = tensorquill.expert_load_table(small, 97, 2)
    heading = table.splitlines()[0]
    assert heading.startswith("**Layer 02 expert load** · step 97 ") and "left out" in heading, heading
    assert "vs." not in heading and "no earlier step" not in heading
    # The loads are the full evidence's; every delta is n/a, never +0.00, and rows go by load.
    whole = tensorquill.expert_load_table(full, 97, 2)
    assert sorted(_loads(table)) == sorted(_loads(whole)) and _deltas(whole) != ["n/a"] * 4
    assert _deltas(table) == ["n/a"] * 4
    shares = [float(load.rstrip("%")) for load in _loads(table)]
    assert shares == sorted(shares, reverse=True)
    # The next kept step is compared with 97, which is here: the full evidence's table.
    assert tensorquill.expert_load_table(small, 98, 2) == tensorquill.expert_load_table(full, 98, 2)


def test_det13_with_a_window_of_0_the_incidents_own_step_has_its_table():
    full = _moe([{"kind": "moe_imbalance", "step": 100, "layer": 2}])
    small = _compact(full, window=0)
    assert small["compact"]["kept_steps"] == [[100, 100]]
    table = tensorquill.expert_load_table(small, 100, 2)
    assert "left out" in table.splitlines()[0] and _deltas(table) == ["n/a"] * 4


def test_det13_a_later_window_is_never_compared_with_an_earlier_one():
    # Two windows: the first step of the second is compared, on the full evidence, with the step
    # before it, which was left out. The routed steps of the first window are not that step.
    full = _moe([{"kind": "moe_imbalance", "step": 50, "layer": 2}, {"kind": "moe_imbalance", "step": 150, "layer": 2}])
    small = _compact(full, window=3)
    assert small["compact"]["kept_steps"] == [[47, 53], [147, 153]]
    table = tensorquill.expert_load_table(small, 147, 2)
    assert "left out" in table.splitlines()[0] and "vs. 53" not in table and _deltas(table) == ["n/a"] * 4
    assert tensorquill.expert_load_table(small, 148, 2) == tensorquill.expert_load_table(full, 148, 2)


def test_det13_a_step_that_was_left_out_still_says_so():
    from tensorquill.compact import SamplesOmitted

    small = _compact(_moe([{"kind": "moe_imbalance", "step": 100, "layer": 2}]), window=3)
    for step in (50, 96, 104):
        with pytest.raises(SamplesOmitted, match=rf"step {step} is not here"):
            tensorquill.expert_load_table(small, step, 2)


def test_det13_an_old_compact_file_without_the_unrouted_marker_shows_the_table_too():
    # Router 1 routed nothing before step 97. A file written before `unrouted_before` cannot tell
    # that from a step left out, so it shows the loads with no delta rather than refusing.
    full = _moe([{"kind": "moe_imbalance", "step": 100, "layer": 2}], quiet_until=97)
    old = _compact(full, window=3)
    old["compact"].pop("unrouted_before")
    table = tensorquill.expert_load_table(old, 97, 1)
    assert "left out" in table.splitlines()[0] and _deltas(table) == ["n/a"] * 4
    assert sorted(_loads(table)) == sorted(_loads(tensorquill.expert_load_table(full, 97, 1)))


def test_det13_a_compact_file_that_kept_every_step_is_the_full_evidence():
    full = _moe([{"kind": "moe_imbalance", "step": 100, "layer": 2}])
    whole = _compact(full, window=500)
    for step in (0, 97, 150):
        assert tensorquill.expert_load_table(whole, step, 2) == tensorquill.expert_load_table(full, step, 2)
