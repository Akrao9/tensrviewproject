"""Detector rules changed after the CPU validation campaign of Dec 12, 2026 (`examples/validate_detectors.py`),
each held here on the smallest records that show it.

- `update_spike` is about the update that was applied (Dec 13, 2026): it flags a step whose largest RMS update grew
  from the step before by more than 1 / alpha (20) times the mean of its recent step-to-step changes, whatever the
  gradient norm did. Before, it needed the total gradient norm to rise (Altenbernd et al. eq. 13), so an applied update
  100 times too large on a step whose gradient norm fell was flagged one step late, and a large gradient clipped before
  the optimizer, whose applied update stayed of normal size, lowered the threshold and was flagged.
- `moe_imbalance` judges each step alone: at 16 assignments a step (one sequence of 8 tokens, top-2 of 8 experts) the
  share threshold is 0.373, and one expert chosen by 6 of the 8 tokens (0.375), common under healthy routing over a
  few hundred steps, raises it.
- `resume_incomplete` read checked, with enough history, from the optimizer snapshot alone when nothing else about the
  checkpoint was recorded; fixed Dec 12, 2026: such a resume is listed under `not_checked` (the tests below).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import tensorquill
from tensorquill.evidence import detect_update_spikes

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _update_records(changes, seeded=None):
    """150 records of one parameter: update size 1e-3 moving by a known small amount each step, gradient norm
    alternating around 1. `seeded` maps a step to (update size, gradient norm, pre-clip total or None)."""
    records = []
    size = 1e-3
    for step in range(150):
        size += changes[step % len(changes)]
        grad = 1.0 + (0.01 if step % 2 else -0.01)
        record = {"step": step, "rank": 0, "attempt": 0, "grad_norm": grad, "update_rms": {"w": size}, "lr": [1e-3]}
        if seeded and step in seeded:
            update, grad_norm, clip = seeded[step]
            record["update_rms"] = {"w": update}
            record["grad_norm"] = grad_norm
            if clip is not None:
                record["clip_grad_norm"] = clip
        if seeded and any(v[2] is not None for v in seeded.values()) and "clip_grad_norm" not in record:
            record["clip_grad_norm"] = record["grad_norm"]
        records.append(record)
    return records


def test_an_applied_update_spike_on_a_falling_gradient_is_dated_at_its_step():
    records = _update_records([1e-6, -1e-6], seeded={120: (0.1, 0.98, None), 121: (1e-3, 2.0, None)})
    found = detect_update_spikes(records)
    assert found is not None and found["step"] == 120, found
    assert found["update_rms"] == 0.1 and found["grad_rise"] == 0
    assert found["spike_steps"] == [120]


def test_the_threshold_is_the_baseline_over_alpha_whatever_the_gradient_did():
    records = _update_records([1e-6, -1e-6], seeded={120: (0.1, 5.0, None)})
    found = detect_update_spikes(records)
    assert found is not None and found["step"] == 120
    assert math.isclose(found["threshold"], found["baseline"] / 0.05)


def test_a_clipped_large_gradient_with_a_bounded_update_is_not_flagged():
    records = _update_records([1e-6, -1e-6], seeded={120: (1e-3 + 2e-6, 1.0, 1e4)})
    assert detect_update_spikes(records) is None


def test_a_clipped_large_gradient_with_a_bounded_update_is_grad_spike_alone():
    records = _update_records([1e-6, -1e-6], seeded={120: (1e-3 + 2e-6, 1.0, 1e4)})
    evidence = tensorquill.build_evidence(records)
    kinds = {(i["kind"], i["step"]) for i in evidence["incidents"]}
    assert ("grad_spike", 120) in kinds
    assert not [k for k in kinds if k[0] == "update_spike"]
    assert evidence["kind_checks"]["update_spike"]["value"] == "checked"


def test_one_healthy_step_of_sixteen_assignments_raises_moe_imbalance():
    balanced = [2, 2, 2, 2, 2, 2, 2, 2]
    records = [{"step": step, "rank": 0, "attempt": 0, "moe": {"gate": list(balanced)}, "moe_top_k": {"gate": 2}}
               for step in range(40)]
    records[20]["moe"]["gate"] = [2, 1, 6, 1, 2, 1, 2, 1]
    evidence = tensorquill.build_evidence(records)
    [found] = [i for i in evidence["incidents"] if i["kind"] == "moe_imbalance"]
    assert (found["step"], found["router"], found["overloaded"]) == (20, "gate", [3])
    assert tensorquill.effective_overload_threshold(8, 16) < 6 / 16


def _resumed_records(first_checkpoint):
    """Two attempts of one rank: steps 0 to 9, then a resume at step 6 whose first row carries `first_checkpoint`
    (None for none)."""
    records = [{"run_id": "r", "rank": 0, "attempt": 1, "step": s, "lr": [1e-3], "grad_norm": 1.0} for s in range(10)]
    resumed = [{"run_id": "r", "rank": 0, "attempt": 2, "step": s, "lr": [1e-3], "grad_norm": 1.0} for s in range(6, 13)]
    if first_checkpoint is not None:
        resumed[0]["checkpoint"] = first_checkpoint
    return records + resumed


def test_a_resume_judged_from_the_optimizer_snapshot_alone_is_not_checked():
    """Fixed Dec 12, 2026: a resume with no checkpoint load or save recorded was read as checked from the optimizer
    snapshot the capture takes at the resumed attempt's first step, while the model, scheduler, RNG state and data
    position went uncompared. The resume is now listed under `not_checked` (`resume_state`), saying what was compared
    and what was not, and the kind reads unavailable."""
    snapshot = {"optimizer": {"entries_before": 2, "entries_after": 2, "step_after": 7.0}}
    evidence = tensorquill.build_evidence(_resumed_records(snapshot))
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "unavailable"
    [entry] = [n for n in evidence.get("not_checked", []) if n.get("check") == "resume_state"]
    assert entry["step"] == 6 and entry["rank"] == 0
    assert "only the optimizer snapshot" in entry["reason"] and "the model" in entry["reason"]
    assert not [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]


def test_a_reset_optimizer_seen_in_the_snapshot_is_still_raised_beside_the_entry():
    snapshot = {"optimizer": {"entries_before": 0, "entries_after": 2, "step_after": 1.0}}
    evidence = tensorquill.build_evidence(_resumed_records(snapshot))
    [found] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    assert found["step"] == 6 and found["changes"][0]["findings"][0]["finding"] == "empty"
    assert [n["step"] for n in evidence.get("not_checked", []) if n.get("check") == "resume_state"] == [6]


def test_a_resume_of_a_run_that_records_no_checkpoint_field_adds_nothing():
    evidence = tensorquill.build_evidence(_resumed_records(None))
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "not_configured"
    assert not [n for n in evidence.get("not_checked", []) if n.get("check") == "resume_state"]


def test_a_resume_with_no_checkpoint_recorded_is_not_read_as_checked(tmp_path):
    spec = importlib.util.spec_from_file_location("data_checkpoint_check", EXAMPLES / "data_checkpoint_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["data_checkpoint_check"] = module
    spec.loader.exec_module(module)
    evidence = module.run("unrecorded", tmp_path)
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "unavailable"
    assert not [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    records = tensorquill.load_records(tmp_path / "data-unrecorded.rank0.jsonl", all_attempts=True)
    inspected = [r["checkpoint"] for r in records if r.get("checkpoint")]
    assert [sorted(c) for c in inspected] == [["optimizer"]]
