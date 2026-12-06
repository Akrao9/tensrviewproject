"""Two faults an independent review of lane H1 found at 024b6a71 (Dec 5, 2026), each held as a test that fails there.

- `session.checkpoint()` raises into training on an optimizer-shaped dict whose parameter groups' `params` is not a list:
  the manifest counts them with `len(group.get("params") or ())` (data.py, `_classify`), which raises for an int, a
  tensor of more than one element or an object whose `len` raises. At 2fb75ebc the same calls returned. Capture never
  raises into training (CLAUDE.md, "Rules of the capture path").
- A load inside an attempt of an Accelerate folder whose optimizer is Adam is listed `not_checked` with the reason "the
  optimizer keeps no step counter": Adam keeps one; the folder's manifest (file names only) carries none.
- Two honest rollbacks read an incident: a `global_step` in a dict of the caller's own taken as exact, and a rollback to
  a checkpoint taken before the first step read as an optimizer that started empty.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

import _checkpoint_runs as runs


class _LenRaises:
    def __bool__(self):
        return True

    def __len__(self):
        raise RuntimeError("len")


@pytest.mark.parametrize("params", [5, torch.tensor([1, 2]), _LenRaises()], ids=["int", "tensor", "len_raises"])
@pytest.mark.parametrize("event", ["save", "load"])
def test_checkpoint_does_not_raise_on_parameter_groups_whose_params_are_not_a_list(params, event):
    model = nn.Linear(2, 2)
    session = tensorquill.init(model, run_id="review-h1", sink=MemorySink(), heartbeat_seconds=None)
    try:
        session.checkpoint({"optimizer": {"state": {}, "param_groups": [{"params": params, "lr": 0.1}]}}, event=event)
    finally:
        session.close()


def test_an_accelerate_load_inside_an_attempt_does_not_say_adam_keeps_no_step_counter(tmp_path):
    pytest.importorskip("accelerate")
    evidence = ev.build_evidence(runs.accelerate_load(tmp_path, "inside"))
    reasons = [n["reason"] for n in evidence.get("not_checked", []) if str(n.get("check", "")).startswith("resume")]
    assert not [r for r in reasons if "the optimizer keeps no step counter" in r], reasons


def _rollback(*, global_step=None, record_save=True, from_start=False):
    """Adam with StepLR, 30 steps; the state after step 9 (or before the first step) kept as a copy and loaded back
    whole, honestly, before step 20."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, 5, 0.5)

    def keep():
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                 **({"global_step": global_step} if global_step is not None else {})}
        return copy.deepcopy(state)

    kept = keep() if from_start else None
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(kept)
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
        opt.zero_grad()
        ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean().backward()
        opt.step()
        sched.step()
        if step == 9 and not from_start:
            kept = keep()
            if record_save:
                session.checkpoint(kept, event="save")
    session.close()
    return sink.records


def test_a_global_step_of_the_callers_own_dict_counted_as_the_last_step_index_raises_no_rate_change():
    """A dict of the caller's own whose `global_step` is the index of the last step taken (9 after step 9), no save
    recorded: the load is placed at step 9 as if exact, and the honest rollback reads `resume_lr_change` (the rate at
    step 9 is not the one the load restores). A caller's own counter's sense is not known (data_checks.py says so of
    `step` and the others), and `global_step` in a hand-made dict is one."""
    evidence = ev.build_evidence(_rollback(global_step=9, record_save=False))
    assert [i["kind"] for i in evidence["incidents"] if i["kind"].startswith("resume")] == []


def test_a_rollback_to_a_checkpoint_taken_before_the_first_step_is_no_optimizer_that_started_empty():
    """The checkpoint was taken before any step, so its optimizer holds no state and the load restores exactly that: the
    finding `optimizer/empty` ("did not bring everything back: optimizer started empty") is not what happened."""
    evidence = ev.build_evidence(_rollback(from_start=True))
    findings = [(f["component"], f["finding"]) for i in evidence["incidents"] if i["kind"] == "resume_incomplete"
                for c in i["changes"] for f in c["findings"]]
    assert ("optimizer", "empty") not in findings, findings
