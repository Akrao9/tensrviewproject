"""Review of lane H1 at b10b3261 (a checkpoint loaded inside one attempt), Dec 5, 2026.

The first test holds the prefix rule on a load inside an attempt whose judgment rests on state carried across the cut
(the learning rates and the loss scale of the rows before it), and asserts that the load is judged at every look that
has it: the lane's every-size test passes with the dispatch to `_loaded_inside` taken out, this one does not.

The others show faults at b10b3261 and fail there: honest rollbacks that raise an incident or read unavailable and
degrade the run, and loads with a missing tensor or a forgotten optimizer that read `checked` with nothing said.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

from test_checkpoint_load_inside_an_attempt import COMPONENTS, FIRST, _incident, compared, load, rows
from test_lane_ad11_costs import _text
from test_rank_judge import _hold_the_prefix_rule

KIND = "resume_incomplete"


def _carried() -> list[dict[str, Any]]:
    """Thirty steps of one attempt: the learning rate halves every 5 steps (so a scheduler is expected) and the loss
    scale moves at step 5 and is back at the first at step 20, where a checkpoint without a scheduler, a scaler and
    tensor `b` is loaded."""
    records = rows([(FIRST, range(30))], {(FIRST, 20): load(compared("b"))})
    for record in records:
        step = record["step"]
        record["lr"] = [1e-3 * 0.5 ** (step // 5)]
        record["grad_scale"] = 65536.0 if step < 5 or step == 20 else 32768.0
    return records


def test_the_prefix_rule_holds_where_the_loads_judgment_rests_on_rows_before_the_cut():
    records = _carried()
    assert _hold_the_prefix_rule("a load judged on carried state", records) > 0
    for cut in range(1, len(records)):
        judge = ev.RankJudge()
        assert judge.feed([dict(r) for r in records[:cut]]) == "ok"
        assert judge.feed([dict(r) for r in records[cut:]]) == "ok"
        got = judge.evidence()
        assert _text(got) == _text(ev.build_evidence([dict(r) for r in records])), cut
        hit = _incident(got)
        assert hit is not None and hit["step"] == 20, cut
        # Changed on purpose by lane H1's round 3: a rollback in the same process restores the model and the optimizer, and
        # goes on with the process's own scheduler and scaler, so neither is expected in its checkpoint.
        assert [(f["component"], f["finding"]) for f in hit["changes"][0]["findings"]] == [
            ("model", "missing_tensors")], cut
        # Changed on purpose by lane H1's round 3: the run records its learning rate, so a loss scale that nothing places
        # is not listed (a part is `not_checked` only where the run records no learning rate).
        assert [e for e in got.get("not_checked", []) if e["check"] == "resume_state"] == [], cut


# --- faults at b10b3261 ---------------------------------------------------------------------------


def test_an_honest_rollback_under_a_loss_scale_that_never_moved_reads_checked():
    """`initial_scale` fires only when the scale before the resume is off the run's first; when every scale recorded
    is the first, no resumed position can make it fire, yet the load reads unavailable and the run degraded (every
    rollback of a short run under a GradScaler, whose scale grows only after 2,000 clean steps)."""
    components = {**COMPONENTS, "scaler": {"scale": 65536.0, "growth_tracker": 0, "keys": ["scaler"]}}
    records = rows([(FIRST, range(30))], {(FIRST, 20): load(compared(), components)}, grad_scale=65536.0)
    evidence = ev.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "checked", evidence.get("not_checked")
    assert evidence["run_state"]["state"] == "healthy"


def test_an_honest_rollback_to_a_save_the_run_recorded_with_a_scheduler_reads_checked():
    """The checkpoint's scheduler and optimizer step are those of the save recorded after step 9, so the position it
    resumes from is step 10, and its `last_epoch` can be compared there; it reads unavailable and degrades the run."""
    components = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "step": 10.0, "keys": ["optimizer"]},
                  "scheduler": {"last_epoch": 10, "step_count": 11, "keys": ["scheduler"]}}
    records = rows([(FIRST, range(30))], {(FIRST, 20): load(compared(), components)})
    for record in records:
        record["lr"] = [1e-3 * 0.5 ** (record["step"] // 5)]
    records[9]["checkpoint"] = {"save": {"components": copy.deepcopy(components), "after_step": 9}}
    evidence = ev.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "checked", evidence.get("not_checked")
    assert evidence["run_state"]["state"] == "healthy"


def test_a_load_on_the_ranks_first_row_without_a_tensor_is_not_read_checked_with_nothing_said():
    """A resumed job (start_step 10) whose earlier records are not in hand loads a checkpoint without tensor `b`:
    no incident, no `checkpoint_tensors`, the kind reads checked: the statement the lane was to remove."""
    records = rows([(FIRST, range(10, 30))], {(FIRST, 10): load(compared("b"))})
    evidence = ev.build_evidence(records)
    hit = _incident(evidence)
    said = hit is not None and any(f.get("tensors") == ["b"] for c in hit["changes"] for f in c["findings"])
    assert said or evidence["kind_checks"][KIND]["value"] != "checked", evidence["kind_checks"][KIND]


def _session(optimizer: str = "adam"):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="rv", sink=sink, capture="full", heartbeat_seconds=None)
    make = (lambda: torch.optim.Adam(model.parameters(), lr=1e-3)) if optimizer == "adam" else (
        lambda: torch.optim.SGD(model.parameters(), lr=0.01))
    return model, sink, session, make


def _state(model, opt) -> dict[str, Any]:
    return {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(opt.state_dict()),
            "rng": torch.get_rng_state(), "sampler": {"epoch": 0}}


def _train(model, opt) -> None:
    loss = ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_a_second_load_that_leaves_a_new_optimizer_empty_is_not_read_checked_with_nothing_said():
    """The snapshot is taken at a process's first load only: a second rollback that makes a new optimizer and forgets
    its state raises nothing and the kind reads checked (the first such load raises `optimizer empty`)."""
    model, sink, session, make = _session()
    opt = make()
    saved = None
    for step in range(30):
        if step in (15, 25):
            state = copy.deepcopy(saved)
            model.load_state_dict(state["model"])
            if step == 15:
                opt.load_state_dict(state["optimizer"])
            else:
                opt = make()  # the fault: a new optimizer, its state never loaded
            session.checkpoint(state, event="load", model_state=state["model"])
        _train(model, opt)
        if step == 5:
            saved = _state(model, opt)
    session.close()
    evidence = ev.build_evidence(sink.records)
    hit = _incident(evidence)
    found = hit is not None and any(c["step"] == 25 and ("optimizer", "empty") in [
        (f["component"], f["finding"]) for f in c["findings"]] for c in hit["changes"])
    assert found or evidence["kind_checks"][KIND]["value"] != "checked", (hit, evidence["kind_checks"][KIND])


def test_an_honest_rollback_of_sgd_without_momentum_raises_nothing():
    """SGD with momentum 0 keeps no state (torch/optim/sgd.py writes `momentum_buffer` only when momentum is not
    0), so its checkpoint's optimizer has no entries: read as `empty_in_checkpoint`, on every honest rollback."""
    model, sink, session, make = _session("sgd")
    opt = make()
    saved = None
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(saved)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            session.checkpoint(state, event="load", model_state=state["model"])
        _train(model, opt)
        if step == 9:
            saved = _state(model, opt)
    session.close()
    evidence = ev.build_evidence(sink.records)
    assert _incident(evidence) is None, _incident(evidence)


def test_a_rollback_inside_an_attempt_that_goes_on_with_new_data_raises_nothing():
    """A rollback in the same process keeps its loader where it is (going on past the batches that led to a spike is
    the usual reason to roll back), and Accelerate's `save_state` writes no sampler file for a plain shuffled loader
    (accelerate/checkpointing.py saves one for a SeedableRandomSampler or a stateful loader only): a load of model,
    optimizer and RNG state is read as `data missing`."""
    components = {k: v for k, v in COMPONENTS.items() if k != "data"}
    records = rows([(FIRST, range(30))], {(FIRST, 20): load(compared(), components)})
    assert _incident(ev.build_evidence(records)) is None
