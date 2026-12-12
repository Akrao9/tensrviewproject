"""Limits of four detector rules found by the CPU validation campaign of Dec 12, 2026 (`examples/validate_detectors.py`),
each held here as the rule behaves today, on the smallest records that show it, so that a change to the rule is a
decision seen in review and not an accident. None of them is a defect of the code against its rule's text; each is a
place where the rule's text and a planted fault (or a healthy run) part ways, and the validation report lists them.

- `update_spike` compares the update's step-to-step change in either direction and needs the total gradient norm to
  rise (Altenbernd et al. eq. 13): an applied update 100 times too large on a step whose gradient norm fell is not
  flagged there; its change joins the baseline (only a flagged change is kept out), and it is flagged one step later,
  when the update falls back and the gradient norm happens to rise enough.
- `update_spike` reads the pre-clip total: a large gradient clipped before the optimizer, whose applied update stayed
  of normal size, lowers the threshold to a fifth of the baseline and an ordinary change is flagged.
- `moe_imbalance` judges each step alone: at 16 assignments a step (one sequence of 8 tokens, top-2 of 8 experts) the
  share threshold is 0.373, and one expert chosen by 6 of the 8 tokens (0.375), common under healthy routing over a
  few hundred steps, raises it.
- `resume_incomplete` reads checked, with enough history, from the optimizer snapshot the capture takes at a resumed
  attempt's first step, when nothing else about the checkpoint was recorded: the model, scheduler, RNG and data
  position were not inspected and the kind's entry does not say so.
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


def test_an_applied_update_spike_on_a_falling_gradient_is_dated_at_its_return():
    records = _update_records([1e-6, -1e-6], seeded={120: (0.1, 0.98, None), 121: (1e-3, 2.0, None)})
    found = detect_update_spikes(records)
    assert found is not None and found["step"] == 121, found
    assert found["previous"] > 0.09 and found["grad_rise"] > 0


def test_a_clipped_large_gradient_with_a_bounded_update_is_flagged():
    records = _update_records([1e-6, -1e-6], seeded={120: (1e-3 + 2e-6, 1.0, 1e4)})
    found = detect_update_spikes(records)
    assert found is not None and found["step"] == 120, found
    assert found["change"] < 1e-5 and math.isclose(found["threshold"], found["baseline"] / (0.05 * math.sqrt(found["grad_rise"])))


def test_one_healthy_step_of_sixteen_assignments_raises_moe_imbalance():
    balanced = [2, 2, 2, 2, 2, 2, 2, 2]
    records = [{"step": step, "rank": 0, "attempt": 0, "moe": {"gate": list(balanced)}, "moe_top_k": {"gate": 2}}
               for step in range(40)]
    records[20]["moe"]["gate"] = [2, 1, 6, 1, 2, 1, 2, 1]
    evidence = tensorquill.build_evidence(records)
    [found] = [i for i in evidence["incidents"] if i["kind"] == "moe_imbalance"]
    assert (found["step"], found["router"], found["overloaded"]) == (20, "gate", [3])
    assert tensorquill.effective_overload_threshold(8, 16) < 6 / 16


def test_a_resume_with_no_checkpoint_recorded_reads_checked_from_the_optimizer_alone(tmp_path):
    spec = importlib.util.spec_from_file_location("data_checkpoint_check", EXAMPLES / "data_checkpoint_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["data_checkpoint_check"] = module
    spec.loader.exec_module(module)
    evidence = module.run("unrecorded", tmp_path)
    check = evidence["kind_checks"]["resume_incomplete"]
    assert (check["value"], check["enough_history"]) == ("checked", True)
    assert not [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    records = tensorquill.load_records(tmp_path / "data-unrecorded.rank0.jsonl", all_attempts=True)
    inspected = [r["checkpoint"] for r in records if r.get("checkpoint")]
    assert [sorted(c) for c in inspected] == [["optimizer"]]
