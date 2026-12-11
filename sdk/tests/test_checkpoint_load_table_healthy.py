"""The healthy table of checkpoint loads (lane H1, round 4, Dec 5, 2026): honest runs, each row a real run on the CPU with
its reading written out. The contract (the coordinator's, from CLAUDE.md): an honest load never raises an incident; where
the records cannot place a load inside an attempt (no recorded save it repeats, no `global_step`), the comparisons that
need a place are `not_checked` (`resume_lr`, `resume_state`, `resume_data`), never passed and never raised. So a row
reads `clean` or `not_checked: ...`, never `incident`. Each row's reading is asserted exactly, and every row's
record set holds the prefix rule (`RankJudge` fed in two pieces at every cut gives `build_evidence` on what it was fed).

One row reads an incident that predates lane H1 (`PREDATES`): a rate halved on purpose at an attempt's start reads as
`resume_lr_change`, an observation, left as it is. Until Dec 11, 2026 (lane evidence) two more did: a warmup set by hand
beside a scheduler stepped once an epoch, and Lightning's fit from its last checkpoint, each a scheduler whose
`last_epoch` was compared with the step it resumed at; the rows `<optimizer> <scheduler> at a start` hold that a
scheduler stepped once an epoch, on a plateau or every 4 steps now reads clean against its save, or `not_checked` with
no save, at an attempt's start.
"""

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
from _checkpoint_runs import OPTIMIZERS, SCHEDULERS, reading, run
from test_lane_ad11_costs import _text
import test_review_h1_round3_faults as r3

UNPLACED = "not_checked: resume_lr, resume_state"  # a scheduler in the checkpoint, no save or global_step to place it


def _rate_changed_at_a_start():
    """SGD with momentum resumed in a second attempt, its state loaded, and its rate halved on purpose."""
    kept: dict = {}
    first = run("sgdm", "none", loads=(), steps=12, kept_out=kept)
    time.sleep(0.01)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="h1-matrix", sink=sink, heartbeat_seconds=None, start_step=10)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    state = copy.deepcopy(kept[9])
    session.checkpoint(state, event="load", model_state=state["model"])
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    for group in opt.param_groups:
        group["lr"] = 0.025
    for _ in range(5):
        opt.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
    session.close()
    return first + sink.records


def _earlier_attempts_save():
    kept: dict = {}
    first = run(loads=(), steps=12, kept_out=kept)
    time.sleep(0.01)
    return run(loads=(10, 18), steps=12, given=kept[9], record_save=False, session_kwargs={"start_step": 10},
               records_before=first)


def _resumed_at_a_start(optimizer):
    """A first attempt keeps its state after step 9 (no save recorded); a second starts at step 10 from it."""
    kept: dict = {}
    first = run(optimizer, "none", loads=(), steps=12, kept_out=kept)
    time.sleep(0.01)
    return run(optimizer, "none", loads=(10,), steps=10, given=kept[9], record_save=False,
               session_kwargs={"start_step": 10}, records_before=first)


def _fine_tune_first_row():
    """Pretrained weights of the model alone loaded at step 0, the start of a fine-tune."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    pretrained = copy.deepcopy(model.state_dict())
    sink = MemorySink()
    session = tensorquill.init(model, run_id="h1-finetune", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for step in range(10):
        if step == 0:
            session.checkpoint({"model": pretrained}, event="load", model_state=pretrained)
            model.load_state_dict(pretrained)
        opt.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
    session.close()
    return sink.records


def _gan_both_loaded(where):
    kept: dict = {}
    if where == "inside":
        return r3._gan(loads=(20,), kept=kept)
    first = r3._gan(steps=14, kept=kept)
    time.sleep(0.01)
    return r3._gan(start=10, steps=20, loads=(10,), given=kept[9], records_before=first)


def _at_start(optimizer, scheduler, save):
    """A first attempt of 12 steps keeps its state after step 9 (recorded as a save with `save`); a second starts at step
    10 from it, with the same optimizer and scheduler stepped as before."""
    kept: dict = {}
    first = run(optimizer, scheduler, loads=(), steps=12, kept_out=kept, record_save=save)
    time.sleep(0.01)
    return run(optimizer, scheduler, loads=(10,), steps=10, given=kept[9], record_save=False,
               session_kwargs={"start_step": 10}, records_before=first)


def _two_rates_resumed(kind):
    kept: dict = {}
    first = r3._two_rates(kind, steps=14, kept=kept)
    time.sleep(0.01)
    at = 10 if kind == "two" else 7
    return r3._two_rates(kind, start=at, steps=10, loads=(at,), given=kept[9 if kind == "two" else 6],
                         records_before=first)


PREDATES = {
    "a rate halved on purpose at an attempt's start":
        "resume_lr_change at a start: a rate changed on purpose reads as a change (an observation), as at 2fb75ebc",
}
EXPECTED = {
    "SGD without momentum resumed at a start": "clean",  # at 2fb75ebc: optimizer/empty_in_checkpoint
    "rollback adam none save": "clean",
    "rollback adam none no save": "clean",
    "rollback adam step save": "clean",
    "rollback adam step no save": "not_checked: resume_lr, resume_state",
    "rollback adam cosine save": "clean",
    "rollback adam cosine no save": "not_checked: resume_lr, resume_state",
    "rollback adam onecycle save": "clean",
    "rollback adam onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback adam lambda save": "clean",
    "rollback adam lambda no save": "not_checked: resume_lr, resume_state",
    "rollback adam warmup save": "clean",
    "rollback adam warmup no save": "not_checked: resume_lr, resume_state",
    "rollback adam chained save": "not_checked: resume_state",
    "rollback adam chained no save": "not_checked: resume_lr, resume_state",
    "rollback adam epoch save": "clean",
    "rollback adam epoch no save": "not_checked: resume_lr, resume_state",
    "rollback adam plateau save": "clean",
    "rollback adam plateau no save": "not_checked: resume_lr, resume_state",
    "rollback adam every_4 save": "clean",
    "rollback adam every_4 no save": "not_checked: resume_lr, resume_state",
    "rollback adamw none save": "clean",
    "rollback adamw none no save": "clean",
    "rollback adamw step save": "clean",
    "rollback adamw step no save": "not_checked: resume_lr, resume_state",
    "rollback adamw cosine save": "clean",
    "rollback adamw cosine no save": "not_checked: resume_lr, resume_state",
    "rollback adamw onecycle save": "clean",
    "rollback adamw onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback adamw lambda save": "clean",
    "rollback adamw lambda no save": "not_checked: resume_lr, resume_state",
    "rollback adamw warmup save": "clean",
    "rollback adamw warmup no save": "not_checked: resume_lr, resume_state",
    "rollback adamw chained save": "not_checked: resume_state",
    "rollback adamw chained no save": "not_checked: resume_lr, resume_state",
    "rollback adamw epoch save": "clean",
    "rollback adamw epoch no save": "not_checked: resume_lr, resume_state",
    "rollback adamw plateau save": "clean",
    "rollback adamw plateau no save": "not_checked: resume_lr, resume_state",
    "rollback adamw every_4 save": "clean",
    "rollback adamw every_4 no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor none save": "clean",
    "rollback adafactor none no save": "clean",
    "rollback adafactor step save": "clean",
    "rollback adafactor step no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor cosine save": "clean",
    "rollback adafactor cosine no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor onecycle save": "clean",
    "rollback adafactor onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor lambda save": "clean",
    "rollback adafactor lambda no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor warmup save": "clean",
    "rollback adafactor warmup no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor chained save": "not_checked: resume_state",
    "rollback adafactor chained no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor epoch save": "clean",
    "rollback adafactor epoch no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor plateau save": "clean",
    "rollback adafactor plateau no save": "not_checked: resume_lr, resume_state",
    "rollback adafactor every_4 save": "clean",
    "rollback adafactor every_4 no save": "not_checked: resume_lr, resume_state",
    "rollback sgd none save": "clean",
    "rollback sgd none no save": "clean",
    "rollback sgd step save": "not_checked: resume_lr, resume_state",
    "rollback sgd step no save": "not_checked: resume_lr, resume_state",
    "rollback sgd cosine save": "not_checked: resume_lr, resume_state",
    "rollback sgd cosine no save": "not_checked: resume_lr, resume_state",
    "rollback sgd onecycle save": "not_checked: resume_lr, resume_state",
    "rollback sgd onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback sgd lambda save": "not_checked: resume_lr, resume_state",
    "rollback sgd lambda no save": "not_checked: resume_lr, resume_state",
    "rollback sgd warmup save": "not_checked: resume_lr, resume_state",
    "rollback sgd warmup no save": "not_checked: resume_lr, resume_state",
    "rollback sgd chained save": "not_checked: resume_lr, resume_state",
    "rollback sgd chained no save": "not_checked: resume_lr, resume_state",
    "rollback sgd epoch save": "not_checked: resume_lr, resume_state",
    "rollback sgd epoch no save": "not_checked: resume_lr, resume_state",
    "rollback sgd plateau save": "not_checked: resume_lr, resume_state",
    "rollback sgd plateau no save": "not_checked: resume_lr, resume_state",
    "rollback sgd every_4 save": "not_checked: resume_lr, resume_state",
    "rollback sgd every_4 no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm none save": "not_checked: resume_state",
    "rollback sgdm none no save": "not_checked: resume_state",
    "rollback sgdm step save": "not_checked: resume_lr, resume_state",
    "rollback sgdm step no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm cosine save": "not_checked: resume_lr, resume_state",
    "rollback sgdm cosine no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm onecycle save": "not_checked: resume_lr, resume_state",
    "rollback sgdm onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm lambda save": "not_checked: resume_lr, resume_state",
    "rollback sgdm lambda no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm warmup save": "not_checked: resume_lr, resume_state",
    "rollback sgdm warmup no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm chained save": "not_checked: resume_lr, resume_state",
    "rollback sgdm chained no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm epoch save": "not_checked: resume_lr, resume_state",
    "rollback sgdm epoch no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm plateau save": "not_checked: resume_lr, resume_state",
    "rollback sgdm plateau no save": "not_checked: resume_lr, resume_state",
    "rollback sgdm every_4 save": "not_checked: resume_lr, resume_state",
    "rollback sgdm every_4 no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs none save": "not_checked: resume_state",
    "rollback lbfgs none no save": "not_checked: resume_state",
    "rollback lbfgs step save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs step no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs cosine save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs cosine no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs onecycle save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs lambda save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs lambda no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs warmup save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs warmup no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs chained save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs chained no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs epoch save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs epoch no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs plateau save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs plateau no save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs every_4 save": "not_checked: resume_lr, resume_state",
    "rollback lbfgs every_4 no save": "not_checked: resume_lr, resume_state",
    "rollback own none save": "clean",
    "rollback own none no save": "clean",
    "rollback own step save": "not_checked: resume_lr, resume_state",
    "rollback own step no save": "not_checked: resume_lr, resume_state",
    "rollback own cosine save": "not_checked: resume_lr, resume_state",
    "rollback own cosine no save": "not_checked: resume_lr, resume_state",
    "rollback own onecycle save": "not_checked: resume_lr, resume_state",
    "rollback own onecycle no save": "not_checked: resume_lr, resume_state",
    "rollback own lambda save": "not_checked: resume_lr, resume_state",
    "rollback own lambda no save": "not_checked: resume_lr, resume_state",
    "rollback own warmup save": "not_checked: resume_lr, resume_state",
    "rollback own warmup no save": "not_checked: resume_lr, resume_state",
    "rollback own chained save": "not_checked: resume_lr, resume_state",
    "rollback own chained no save": "not_checked: resume_lr, resume_state",
    "rollback own epoch save": "not_checked: resume_lr, resume_state",
    "rollback own epoch no save": "not_checked: resume_lr, resume_state",
    "rollback own plateau save": "not_checked: resume_lr, resume_state",
    "rollback own plateau no save": "not_checked: resume_lr, resume_state",
    "rollback own every_4 save": "not_checked: resume_lr, resume_state",
    "rollback own every_4 no save": "not_checked: resume_lr, resume_state",
    "load at step 1": "clean",
    "load at the last step": "clean",
    "loaded twice, a copy each time": "clean",
    "loader goes on": "clean",
    "loader repeats its order": "clean",
    "loader moved back to the save": "clean",
    "the older of two saves with equal facts": "not_checked: resume_data, resume_lr, resume_state",
    "no rng in the checkpoint": "clean",
    "under a loss scaler": "clean",
    "under a loss scaler that skips": "clean",
    "SGD, flat rate, no save, loader moved back": "not_checked: resume_data",
    "an earlier attempt's save, at the start and inside": "clean",
    "a fresh copy just before the load, checkpoint() first": "clean",
    "a fresh copy just before the load, checkpoint() after": "clean",
    "a loop that sets its own rate": "clean",
    "a scheduler stepped before its optimizer": "not_checked: resume_lr, resume_state",
    "a rate halved on purpose at an attempt's start": "incident: resume_lr_change",
    "two schedulers on one optimizer, resumed": "clean",
    "a warmup set by hand beside an epoch scheduler, resumed": "clean",
    "a full load then the rate times 0.8 (PBT)": "not_checked: resume_lr, resume_state",
    "an EMA swap in and out before one step": "clean",
    "pretrained weights at step 0 (a fine-tune)": "clean",
    "a GAN, both optimizers loaded, inside": "clean",
    "a GAN, both optimizers loaded, at a start": "clean",
    "the Trainer's resume": "clean",
    "the Trainer's load_best_model_at_end": "clean",
    "the Trainer's load_best_model_at_end, save_only_model": "clean",
    "the Trainer's load_best_model_at_end, a peft model": "clean",
    "Lightning's fit from its last checkpoint": "not_checked: resume_lr",
    **{f"{o} {s} at a start {'save' if save else 'no save'}":
       "not_checked: resume_state" if s in ("epoch", "plateau", "every_4") and not save else "clean"
       for o in ("adam", "sgdm") for s in SCHEDULERS for save in (True, False)},
    "Accelerate's load_state at a start": "clean",
    "Accelerate's load_state inside an attempt": "not_checked: resume_lr, resume_state",
}

ROWS: list[tuple[str, object, str]] = []
for _o in OPTIMIZERS:
    for _s in SCHEDULERS:
        for _save in (True, False):
            ROWS.append((f"rollback {_o} {_s} {'save' if _save else 'no save'}",
                         lambda o=_o, s=_s, save=_save: run(o, s, record_save=save), None))

for _o in ("adam", "sgdm"):
    for _s in SCHEDULERS:
        for _save in (True, False):
            ROWS.append((f"{_o} {_s} at a start {'save' if _save else 'no save'}",
                         lambda o=_o, s=_s, save=_save: _at_start(o, s, save), None))

ROWS += [
    ("load at step 1", lambda: run(load_from=0, loads=(1,)), None),
    ("load at the last step", lambda: run(loads=(29,)), None),
    ("loaded twice, a copy each time", lambda: run(loads=(15, 25)), None),
    ("loader goes on", lambda: run(loader="goes_on"), None),
    ("loader repeats its order", lambda: run(loader="repeats"), None),
    ("loader moved back to the save", lambda: run(loader="moved_back"), None),
    ("the older of two saves with equal facts", lambda: run(scheduler="epoch", optimizer="sgdm", load_from=11,
                                                            saves=(15,), loader="moved_back"), None),
    ("no rng in the checkpoint", lambda: run(rng=False), None),
    ("under a loss scaler", lambda: run(scaler="plain"), None),
    ("under a loss scaler that skips", lambda: run(scaler="skips"), None),
    ("SGD, flat rate, no save, loader moved back", lambda: run("sgd", "none", record_save=False,
                                                                loader="moved_back"), None),
    ("an earlier attempt's save, at the start and inside", _earlier_attempts_save, None),
    ("a fresh copy just before the load, checkpoint() first", lambda: runs._loop(order="before"), None),
    ("a fresh copy just before the load, checkpoint() after", lambda: runs._loop(order="after"), None),
    ("a loop that sets its own rate", lambda: runs._loop(optimizer="own", kept="kept", lr_by_loop=True), None),
    ("a scheduler stepped before its optimizer", lambda: runs._loop(optimizer="sgdm", kept="kept",
                                                                     scheduler_first=True), None),
    ("a rate halved on purpose at an attempt's start", _rate_changed_at_a_start, None),
    ("two schedulers on one optimizer, resumed", lambda: _two_rates_resumed("two"), None),
    ("a warmup set by hand beside an epoch scheduler, resumed", lambda: _two_rates_resumed("by_hand"), None),
    ("a full load then the rate times 0.8 (PBT)", lambda: r3._attempt("sgd", "step", loads=(15,), lr_scale=0.8), None),
    ("an EMA swap in and out before one step", lambda: _ema_swap(), None),
    ("pretrained weights at step 0 (a fine-tune)", _fine_tune_first_row, None),
    ("SGD without momentum resumed at a start", lambda: _resumed_at_a_start("sgd"), None),
    ("a GAN, both optimizers loaded, inside", lambda: _gan_both_loaded("inside"), None),
    ("a GAN, both optimizers loaded, at a start", lambda: _gan_both_loaded("start"), None),
]


def _ema_swap():
    torch.manual_seed(0)
    model, sink = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), MemorySink()
    session = tensorquill.init(model, run_id="h1-ema", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(30):
        if step in (10, 20):
            live = copy.deepcopy(model.state_dict())
            ema = {k: v * 0.99 for k, v in live.items()}
            session.checkpoint({"model": ema}, event="load", model_state=ema)
            model.load_state_dict(ema)
            session.checkpoint({"model": live}, event="load", model_state=live)
            model.load_state_dict(live)
        opt.zero_grad()
        ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean().backward()
        opt.step()
    session.close()
    return sink.records


FRAMEWORKS = [
    ("the Trainer's resume", runs.hf_resume, None),
    ("the Trainer's load_best_model_at_end", runs.hf_best, None),
    ("the Trainer's load_best_model_at_end, save_only_model", lambda p: runs.hf_best(p, save_only_model=True), None),
    ("the Trainer's load_best_model_at_end, a peft model", lambda p: runs.hf_best(p, peft_model=True), None),
    ("Lightning's fit from its last checkpoint", runs.lightning_resume, None),
    ("Accelerate's load_state at a start", lambda p: runs.accelerate_load(p, "start"), None),
    ("Accelerate's load_state inside an attempt", lambda p: runs.accelerate_load(p, "inside"), None),
]


ROWS = [(name, make, EXPECTED[name]) for name, make, _ in ROWS]
FRAMEWORKS = [(name, make, EXPECTED[name]) for name, make, _ in FRAMEWORKS]


def test_the_table_reads_no_incident_but_where_it_predates_the_lane():
    assert {n for n, e in EXPECTED.items() if e.startswith("incident")} == set(PREDATES)


@pytest.mark.parametrize("name,make,expected", ROWS, ids=[r[0] for r in ROWS])
def test_an_honest_load_reads_as_its_row_says(name, make, expected):
    assert reading(ev.build_evidence(make())) == expected, name


@pytest.mark.parametrize("name,make,expected", FRAMEWORKS, ids=[r[0] for r in FRAMEWORKS])
def test_an_honest_framework_load_reads_as_its_row_says(tmp_path, name, make, expected):
    assert reading(ev.build_evidence(make(tmp_path))) == expected, name


def test_a_scheduler_stepped_once_an_epoch_at_a_start_is_checked_against_its_save_and_listed_without_one():
    """The kind's value and the run's state beside the reading: against the save after the step before the resume the
    kind is `checked` and the run healthy; with no save it is `unavailable`, the run `degraded`, and the reason says
    why the scheduler was compared with nothing."""
    saved = ev.build_evidence(_at_start("adam", "epoch", True))
    assert (saved["kind_checks"]["resume_incomplete"]["value"], saved["run_state"]["state"]) == ("checked", "healthy")
    unsaved = ev.build_evidence(_at_start("adam", "epoch", False))
    assert (unsaved["kind_checks"]["resume_incomplete"]["value"], unsaved["run_state"]["state"]) == (
        "unavailable", "degraded")
    [listed] = [n for n in unsaved["not_checked"] if n["check"] == "resume_state"]
    assert listed["step"] == 10 and "the scheduler's last_epoch 1 not compared: no save of this run holds" in listed["reason"]


PREFIX_ROWS = [r for r in ROWS if r[0].startswith("rollback adam") or not r[0].startswith("rollback")]


@pytest.mark.parametrize("name,make,expected", PREFIX_ROWS, ids=[r[0] for r in PREFIX_ROWS])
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
