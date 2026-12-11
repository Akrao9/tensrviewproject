"""The fault table of checkpoint loads (lane H1, round 4, Dec 5, 2026): runs that make a real fault, each a real run on the
CPU with its reading written out. The contract: a fault is named where the records show it (`incident: ...`); where they
cannot (a load inside an attempt that no recorded save or `global_step` places, an optimizer with no step counter), the
comparison is `not_checked`; a row the third review marked missed that this round does not name reads as it truly
does, with its reason on the row. Each row's record set also holds the prefix rule at every cut."""

from __future__ import annotations

import copy
import time

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

import _checkpoint_runs as runs
from _checkpoint_runs import OPTIMIZERS, reading, run
from test_lane_ad11_costs import _text
import test_review_h1_round2_faults as r2
import test_review_h1_round3_faults as r3


def _owner(left_out="2.weight"):
    """The owner's case: nn.Sequential(Linear, ReLU, Linear), a load at step 20 of 30 without `2.weight`."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="c", sink=sink, capture="full", heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(30):
        if step == 20:
            state = {k: v for k, v in model.state_dict().items() if k != left_out}
            session.checkpoint({"model": state}, event="load", model_state=state)
            model.load_state_dict(state, strict=False)
        loss = model(torch.randn(3, 4)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    session.close()
    return sink.records


def _another_runs_checkpoint():
    """A checkpoint of another run with the same shapes loaded inside an attempt (no save of this run is it)."""
    other: dict = {}
    run(loads=(), steps=12, kept_out=other)
    return run(loads=(20,), given={**other[9]}, record_save=False)


def _resumed(optimizer, fault=None):
    """A first attempt keeps its state after step 9 (no save recorded); a second starts at step 10 from it."""
    kept: dict = {}
    first = run(optimizer, "none", loads=(), steps=12, kept_out=kept)
    time.sleep(0.01)
    return run(optimizer, "none", loads=(10,), steps=10, given=kept[9], record_save=False, fault=fault,
               session_kwargs={"start_step": 10}, records_before=first)


def _scheduler_of_an_earlier_save(scheduler, record):
    """A first attempt of 12 steps keeps its state after steps 3 and 9, `record` naming those recorded as saves; a second
    starts at step 10 from the state of step 9 with the scheduler of step 3 put in its place (a stale scheduler)."""
    kept: dict = {}
    first = run("adam", scheduler, loads=(), steps=12, saves=(3,), kept_out=kept)
    for found in first:
        save = (found.get("checkpoint") or {}).get("save")
        if isinstance(save, dict) and save.get("after_step") not in record:
            del found["checkpoint"]
    time.sleep(0.01)
    given = {**kept[9], "scheduler": copy.deepcopy(kept[3]["scheduler"])}
    return run("adam", scheduler, loads=(10,), steps=10, given=given, record_save=False,
               session_kwargs={"start_step": 10}, records_before=first)


def _gan_twins(where):
    kept: dict = {}
    if where == "inside":
        return r3._gan(loads=(20,), kept=kept, d_loaded=False)
    first = r3._gan(steps=14, kept=kept)
    time.sleep(0.01)
    return r3._gan(start=10, steps=20, loads=(10,), given=kept[9], d_loaded=False, records_before=first)


# Each row's reading, written out. A row that names nothing says why on `UNNAMED`.
EXPECTED = {
    "SGD with momentum never loaded, at a start": "incident: resume_incomplete optimizer/empty",
    "LBFGS never loaded, at a start": "incident: resume_incomplete optimizer/empty",
    "a fresh SGD with momentum built at the load and never loaded, inside": "incident: resume_incomplete optimizer/empty",
    "a fresh LBFGS built at the load and never loaded, inside": "incident: resume_incomplete optimizer/empty",
    "stale adam save": "incident: resume_incomplete scheduler/position",
    "stale adam no save": "not_checked: resume_lr, resume_state",
    "not_loaded adam save": "incident: resume_incomplete optimizer/not_loaded; resume_lr_change",
    "not_loaded adam no save": "incident: resume_incomplete optimizer/not_loaded | not_checked: resume_lr, resume_state",
    "stale adamw save": "incident: resume_incomplete scheduler/position",
    "stale adamw no save": "not_checked: resume_lr, resume_state",
    "not_loaded adamw save": "incident: resume_incomplete optimizer/not_loaded; resume_lr_change",
    "not_loaded adamw no save": "incident: resume_incomplete optimizer/not_loaded | not_checked: resume_lr, resume_state",
    "stale adafactor save": "incident: resume_incomplete scheduler/position",
    "stale adafactor no save": "not_checked: resume_lr, resume_state",
    "not_loaded adafactor save": "incident: resume_incomplete optimizer/not_loaded; resume_lr_change",
    "not_loaded adafactor no save": "incident: resume_incomplete optimizer/not_loaded | not_checked: resume_lr, resume_state",
    "stale sgd save": "not_checked: resume_lr, resume_state",
    "stale sgd no save": "not_checked: resume_lr, resume_state",
    "not_loaded sgd save": "not_checked: resume_lr, resume_state",
    "not_loaded sgd no save": "not_checked: resume_lr, resume_state",
    "stale sgdm save": "not_checked: resume_lr, resume_state",
    "stale sgdm no save": "not_checked: resume_lr, resume_state",
    "not_loaded sgdm save": "not_checked: resume_lr, resume_state",
    "not_loaded sgdm no save": "not_checked: resume_lr, resume_state",
    "stale lbfgs save": "not_checked: resume_lr, resume_state",
    "stale lbfgs no save": "not_checked: resume_lr, resume_state",
    "not_loaded lbfgs save": "not_checked: resume_lr, resume_state",
    "not_loaded lbfgs no save": "not_checked: resume_lr, resume_state",
    "stale own save": "not_checked: resume_lr, resume_state",
    "stale own no save": "not_checked: resume_lr, resume_state",
    "not_loaded own save": "not_checked: resume_lr, resume_state",
    "not_loaded own no save": "not_checked: resume_lr, resume_state",
    "the owner's case: a tensor left out, inside": "incident: resume_incomplete model/missing_tensors",
    "a step counter reset in the checkpoint, inside": "incident: resume_incomplete optimizer/step_reset | not_checked: resume_lr, resume_state",
    "a step counter reset in the checkpoint, at a start": "incident: resume_incomplete optimizer/step_reset",
    "a GAN's critic of the generator's shapes never loaded, at a start": "incident: resume_incomplete optimizer/empty",
    "a GAN's critic of the generator's shapes never loaded, inside": "incident: resume_incomplete optimizer/not_loaded",
    "a GAN's critic never loaded, ends_step": "incident: resume_incomplete optimizer/not_loaded",
    "a scheduler stale on a flat part of its schedule, at a start": "incident: resume_incomplete scheduler/position",
    "SGD with momentum never loaded, no scheduler, inside": "not_checked: resume_state",
    "a kept dict of SGD with momentum and a scheduler loaded twice": "incident: resume_incomplete optimizer/changed_since_loaded | not_checked: resume_lr, resume_state",
    "a kept dict of Adam loaded twice": "incident: resume_incomplete optimizer/changed_since_loaded | not_checked: resume_lr, resume_state",
    "a kept dict of SGD with momentum loaded twice, no save": "incident: resume_incomplete optimizer/changed_since_loaded | not_checked: resume_state",
    "a save taken with no copy and loaded later": "incident: resume_incomplete optimizer/changed_since_saved",
    "a loader moved back too far, Adam, flat rate, no save": "not_checked: resume_data",
    "a loader moved back too far, SGD, its save recorded": "not_checked: resume_data",
    "a loader moved forward, Adam, StepLR, no save": "not_checked: resume_data, resume_lr, resume_state",
    "a loader moved back too far, Adam, its save recorded": "incident: resume_data_mismatch repeated",
    "a loader moved back too far, SGD, StepLR, no save": "not_checked: resume_data, resume_lr, resume_state",
    "a second optimizer of other shapes never loaded (GAN)": "incident: resume_incomplete optimizer/not_loaded",
    "another run's checkpoint of the same shapes": "not_checked: resume_lr, resume_state",
    "a scheduler stepped every step left at an earlier save, at a start, its save recorded":
        "incident: resume_incomplete scheduler/position",
    "a scheduler stepped every step left at an earlier save, at a start, an earlier save recorded":
        "incident: resume_incomplete scheduler/position",
    "an epoch scheduler left at an earlier save, at a start, its save recorded":
        "incident: resume_incomplete scheduler/position",
    "an epoch scheduler left at an earlier save, at a start, an earlier save recorded": "not_checked: resume_state",
    "an epoch scheduler left at an earlier save, at a start, no save recorded": "not_checked: resume_state",
}
_PLACE = "a load inside an attempt no recorded save or global_step places: the comparisons that need a place are listed"
UNNAMED = {
    **{f"{f} {o} {s}": ("SGD, SGD with momentum, LBFGS and an optimizer of the caller's own keep no step counter, so no"
                        " save is shown to be the one loaded and the load is not placed: " + _PLACE)
       for f in ("stale", "not_loaded") for o in ("sgd", "sgdm", "lbfgs", "own") for s in ("save", "no save")},
    **{f"stale {o} no save": _PLACE for o in ("adam", "adamw", "adafactor")},
    "SGD with momentum never loaded, no scheduler, inside":
        "it keeps state and no step counter: whether it was loaded is listed (resume_state)",
    "a loader moved back too far, Adam, flat rate, no save": _PLACE,
    "a loader moved back too far, SGD, its save recorded": "SGD keeps no step counter: " + _PLACE,
    "a loader moved forward, Adam, StepLR, no save": _PLACE,
    "a loader moved back too far, SGD, StepLR, no save": _PLACE,
    "another run's checkpoint of the same shapes":
        "a checkpoint from a wrong source with the right shapes is a complete load (README: what the kind does not"
        " judge); no save of this run places it, so the comparisons that need a place are listed",
    "an epoch scheduler left at an earlier save, at a start, an earlier save recorded":
        "no save of this run is at the step the attempt resumes at, and the save recorded shows a scheduler stepped"
        " other than once an optimizer step, so its last_epoch is compared with nothing (resume_state)",
    "an epoch scheduler left at an earlier save, at a start, no save recorded":
        "no save of this run shows how the scheduler is stepped, so its last_epoch, far from the step, is compared with"
        " nothing (resume_state)",
}

ROWS: list[tuple[str, object, str]] = []
for _o in OPTIMIZERS:
    for _fault in ("stale", "not_loaded"):
        for _save in (True, False):
            ROWS.append((f"{_fault} {_o} {'save' if _save else 'no save'}",
                         lambda o=_o, f=_fault, save=_save: run(o, "step", record_save=save, fault=f), None))
ROWS += [
    ("the owner's case: a tensor left out, inside", _owner, None),
    ("a step counter reset in the checkpoint, inside", lambda: r3._attempt("adam", "step", loads=(20,),
                                                                           fault="step_reset"), None),
    ("a step counter reset in the checkpoint, at a start", lambda: r3._resumed("adam", "step", fault="step_reset"), None),
    ("a GAN's critic of the generator's shapes never loaded, at a start", lambda: _gan_twins("start"), None),
    ("a GAN's critic of the generator's shapes never loaded, inside", lambda: _gan_twins("inside"), None),
    ("a GAN's critic never loaded, ends_step", lambda: runs._gan(ends_step=True), None),
    ("a scheduler stale on a flat part of its schedule, at a start", lambda: r3._resumed("adam", "flat",
                                                                                          fault="stale"), None),
    ("SGD with momentum never loaded, no scheduler, inside", lambda: r3._attempt("sgdm", None, loads=(20,),
                                                                                  fault="not_loaded"), None),
    ("a kept dict of SGD with momentum and a scheduler loaded twice", lambda: r3._attempt(
        "sgdm", "step", loads=(15, 25), copy_each=False), None),
    ("a kept dict of Adam loaded twice", lambda: run(loads=(15, 25), copy_each=False), None),
    ("a kept dict of SGD with momentum loaded twice, no save", lambda: runs._loop(optimizer="sgdm", kept="kept",
                                                                                  loads=(15, 25)), None),
    ("a save taken with no copy and loaded later", lambda: runs._loop(kept="kept", save_live=True), None),
    ("a loader moved back too far, Adam, flat rate, no save", lambda: r3._attempt(
        "adam", None, loads=(20,), record_save=False, loader=True, fault="moved"), None),
    ("a loader moved back too far, SGD, its save recorded", lambda: r3._attempt(
        "sgd", None, loads=(20,), loader=True, fault="moved"), None),
    ("a loader moved forward, Adam, StepLR, no save", lambda: r3._attempt(
        "adam", "step", loads=(20,), record_save=False, loader=True, fault="forward"), None),
    ("a loader moved back too far, Adam, its save recorded", lambda: r3._attempt(
        "adam", "step", loads=(20,), loader=True, fault="moved"), None),
    ("a loader moved back too far, SGD, StepLR, no save", lambda: run("sgd", "step", record_save=False,
                                                                       loader="moved_too_far"), None),
    ("a second optimizer of other shapes never loaded (GAN)", lambda: _review_gan(), None),
    ("another run's checkpoint of the same shapes", _another_runs_checkpoint, None),
    ("a scheduler stepped every step left at an earlier save, at a start, its save recorded",
     lambda: _scheduler_of_an_earlier_save("step", (3, 9)), None),
    ("a scheduler stepped every step left at an earlier save, at a start, an earlier save recorded",
     lambda: _scheduler_of_an_earlier_save("step", (3,)), None),
    ("an epoch scheduler left at an earlier save, at a start, its save recorded",
     lambda: _scheduler_of_an_earlier_save("every_4", (3, 9)), None),
    ("an epoch scheduler left at an earlier save, at a start, an earlier save recorded",
     lambda: _scheduler_of_an_earlier_save("every_4", (3,)), None),
    ("an epoch scheduler left at an earlier save, at a start, no save recorded",
     lambda: _scheduler_of_an_earlier_save("every_4", ()), None),
    ("SGD with momentum never loaded, at a start", lambda: _resumed("sgdm", "not_loaded"), None),
    ("LBFGS never loaded, at a start", lambda: _resumed("lbfgs", "not_loaded"), None),
    ("a fresh SGD with momentum built at the load and never loaded, inside", lambda: run("sgdm", "none",
                                                                                        fault="rebuilt"), None),
    ("a fresh LBFGS built at the load and never loaded, inside", lambda: run("lbfgs", "none", fault="rebuilt"), None),
]


def _review_gan():
    holder = []

    class Sink(MemorySink):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder.append(self)

    original = r2.MemorySink
    r2.MemorySink = Sink
    try:
        try:
            r2.test_a_second_optimizer_never_loaded_is_named()
        except AssertionError:
            pass
    finally:
        r2.MemorySink = original
    return holder[0].records


ROWS = [(name, make, EXPECTED[name]) for name, make, _ in ROWS]


def test_a_row_that_names_nothing_says_why():
    assert {n for n, e in EXPECTED.items() if not e.startswith("incident")} == set(UNNAMED)


@pytest.mark.parametrize("name,make,expected", ROWS, ids=[r[0] for r in ROWS])
def test_a_faulty_load_reads_as_its_row_says(name, make, expected):
    assert reading(ev.build_evidence(make())) == expected, name


def test_an_epoch_scheduler_left_at_an_earlier_save_is_named_against_the_save_it_should_be():
    """The finding names the save's `last_epoch` beside the checkpoint's: every 4 steps, the save after step 9 holds 2,
    the scheduler of step 3 loaded holds 1."""
    evidence = ev.build_evidence(_scheduler_of_an_earlier_save("every_4", (3, 9)))
    [hit] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    assert hit["changes"][0]["findings"] == [{"component": "scheduler", "finding": "position", "last_epoch": 1,
                                              "saved_last_epoch": 2}]


def _fused_device() -> str | None:
    """A device where a fused Adam steps (its step counter lives there): CUDA, or MPS where this torch has the kernels
    and the capture's hooks have the kernels they use."""
    for device, available in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())):
        if available:
            # Two fused Adams over two parts of a model under a session, stepped as the test below steps them: until
            # Dec 10, 2026 the capture stopped there with torch 2.6.0 on MPS (`index_copy` has no MPS kernel).
            try:
                parts = nn.ModuleDict({"a": nn.Linear(2, 2), "b": nn.Linear(2, 1)}).to(device)
                session = tensorquill.init(parts, run_id="h1-probe", sink=MemorySink(), heartbeat_seconds=None)
                try:
                    for part in (parts["b"], parts["a"]):
                        optimizer = torch.optim.Adam(part.parameters(), fused=True)
                        part(torch.ones(1, 2, device=device)).sum().backward()
                        optimizer.step()
                finally:
                    session.close()
                return device
            except (NotImplementedError, RuntimeError):
                continue
    return None


_DEVICE = _fused_device()


@pytest.mark.skipif(_DEVICE is None, reason="needs a CUDA or MPS device where a fused Adam steps")
def test_a_second_optimizer_whose_step_counter_is_on_a_device_is_read_after_the_load():
    """A GAN of fused Adams on the device (their step counters live there, not on the CPU), the critic's never loaded:
    each optimizer's counter after the step is read at the flush, as the lead's is, so the critic is named. Before
    round 4 only the lead's device counter was read and the critic's step_after was none. Run on the MPS device of an
    Apple M1 Pro, Dec 5, 2026."""
    torch.manual_seed(0)
    generator, critic = nn.Linear(4, 4).to(_DEVICE), nn.Linear(4, 1).to(_DEVICE)
    model, sink = nn.ModuleDict({"g": generator, "d": critic}), MemorySink()
    session = tensorquill.init(model, run_id="h1-device", sink=sink, heartbeat_seconds=None)
    lead = torch.optim.Adam(generator.parameters(), 1e-3, fused=True)
    second = torch.optim.Adam(critic.parameters(), 1e-3, fused=True)
    kept: dict = {}
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(kept)
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            lead.load_state_dict(state["g"])  # the critic's optimizer is never loaded
        x = torch.randn(8, 4, device=_DEVICE)
        second.zero_grad()
        critic(generator(x).detach()).mean().backward()
        second.step()
        lead.zero_grad()
        (-critic(generator(x))).mean().backward()
        lead.step()
        if step == 9:
            kept = copy.deepcopy({"model": model.state_dict(), "g": lead.state_dict(), "d": second.state_dict()})
    session.close()
    [row] = [r for r in sink.records if r["step"] == 20]
    assert all(s["step_after"] is not None for s in row["checkpoint"]["optimizers"])
    assert reading(ev.build_evidence(sink.records)) == "incident: resume_incomplete optimizer/not_loaded"


def test_the_pinned_paths_gather_and_settle_carry_every_optimizers_step_counter():
    """`init(pinned_flush=True)` moves a block's tensors in one copy (`_checkpoints_gather` on the training thread,
    `_checkpoints_settle` on the writer): each optimizer's step counter after a load of a checkpoint holding several is
    planned and settled as the lead's is, on a copy of the row. Run on the CPU, which stands for the device here: the
    plan is the same."""
    from tensorquill.capture import _checkpoints_gather, _checkpoints_settle, _Moves

    row = {"optimizer": {"entries_before": 2, "step_after": torch.tensor(21.0)},
           "optimizers": [{"entries_before": 2, "step_after": torch.tensor(21.0)},
                          {"entries_before": 2, "step_after": torch.tensor(11.0)},
                          {"entries_before": 2, "step_after": torch.tensor([1.0, 2.0])},
                          {"entries_before": 0, "step_after": None}]}
    moves = _Moves()
    gathered = _checkpoints_gather([None, row], moves)
    assert isinstance(row["optimizers"][1]["step_after"], torch.Tensor)  # the training thread's row is not changed
    [_, settled] = _checkpoints_settle(gathered, [t.clone() for t in moves.parts])
    assert settled["optimizer"]["step_after"] == 21.0 and type(settled["optimizer"]["step_after"]) is float
    assert [s["step_after"] for s in settled["optimizers"]] == [21.0, 11.0, None, None]
    assert [type(s["step_after"]) for s in settled["optimizers"][:2]] == [float, float]  # a number, not a tensor


@pytest.mark.parametrize("name,make,expected", ROWS, ids=[r[0] for r in ROWS])
def test_the_rows_hold_the_prefix_rule_at_every_cut(name, make, expected):
    records = make()
    whole = _text(ev.build_evidence([dict(r) for r in records]))
    compared = 0
    for cut in range(1, len(records)):
        judge = ev.RankJudge()
        if judge.feed([dict(r) for r in records[:cut]]) != "ok":
            continue
        assert _text(judge.evidence()) == _text(ev.build_evidence([dict(r) for r in records[:cut]])), (name, cut)
        if judge.feed([dict(r) for r in records[cut:]]) == "ok":
            assert _text(judge.evidence()) == whole, (name, cut)
            compared += 1
    # A second piece that resumes below the first's top starts the judge over (its records are then judged from the
    # store again); every row has cuts where it does not, and those are compared whole.
    assert compared > 0, (name, len(records))
