"""BUG-09 over thirty generated runs: which gradient series a run is judged on, through the Python detectors alone.

Lane 4H added this file on Nov 30, 2026. `test_evidence_unreadable_fields.py::test_bug09_thirty_seeds_both_engines_agree_on_the_gradient_kinds`
held these thirty runs only as "both engines agree", and is skipped without `TENSORQUILL_SERVER_BIN`. Here each
run's verdict is held to what its own drawing says, as `build_evidence` gave it on Nov 30, 2026 at commit 9cf4507
(where both engines agreed): the one spike is found at the step it was drawn at, no update spike is found, both
kinds are checked, and the gradient trend is read from `clip_grad_norm` exactly when the run clips. A null
`clip_grad_norm` does not switch a run that does not clip (BUG-09); in a run that clips it, and a skipped step,
each leave one point out of the trend.

Needs neither pyarrow nor the server binary.
"""

from __future__ import annotations

import random

import pytest

from tensorquill import evidence


def _random_run(seed: int) -> list[dict]:
    """Copied unchanged from test_evidence_unreadable_fields.py (Nov 30, 2026)."""
    draw = random.Random(seed)
    clips = seed % 5 == 4
    spike, null_at = draw.randrange(20, 55), draw.randrange(0, 60) if seed % 3 == 0 else None
    rows = []
    for step in range(60):
        total = (25.0 if step == spike else 1.0) * (1 + draw.uniform(-0.05, 0.05))
        row = {"run_id": "r", "rank": 0, "step": step, "grad_norms": {"w": total * 0.8, "b": total * 0.2},
               "update_rms": {"w": 0.01 * total * (1 + draw.uniform(-0.02, 0.02)), "b": 0.001}, "lr": [0.01]}
        if clips:
            row.update(grad_norm=None, clip_grad_norm=total)
        else:
            row["grad_norm"] = total
        if step == null_at:
            row["clip_grad_norm"] = None
        if step == 40 and seed % 4 == 1:
            row["step_skipped"] = True
        rows.append(row)
    return rows


@pytest.mark.parametrize("seed", range(30))
def test_bug09_the_drawn_spike_is_found_on_the_series_the_run_records(seed):
    spike = random.Random(seed).randrange(20, 55)
    clips, skipped, null = seed % 5 == 4, seed % 4 == 1, seed % 3 == 0
    built = evidence.build_evidence(_random_run(seed), detectors="python")
    assert [(i["kind"], i["step"]) for i in built["incidents"] if i["kind"] in ("grad_spike", "update_spike")] == [
        ("grad_spike", spike)]
    assert {k: built["kind_checks"][k]["value"] for k in ("grad_spike", "update_spike")} == {
        "grad_spike": "checked", "update_spike": "checked"}
    trend = built["gradient_trend"]
    assert trend["series"] == ("clip_grad_norm" if clips else "grad_norm")
    assert (trend["first_step"], trend["last_step"]) == (0, 59)
    assert trend["points"] == 60 - skipped - (clips and null)
