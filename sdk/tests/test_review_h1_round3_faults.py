"""Faults from an independent review of lane H1's round 3 at 7bc80068 (every recorded checkpoint load judged). Each
test fails there. Ten are faults a real run makes that the round reads with nothing said, three of them named at
2fb75ebc, before the lane (a regression): a step counter reset in the checkpoint, a GAN's second optimizer of the same
shapes never loaded, and a scheduler stale on a flat part of its schedule, each at an attempt's start. Five are honest
loads the round names: two schedulers stepped together on one optimizer, a warmup set by hand beside a scheduler
stepped once an epoch (each read as a stale scheduler, rate_differs), a learning rate set by hand after a full load
(population-based training), an EMA swap in and out before one step, and a partial load made on purpose, for which
the capture has no way to say so. One is a README
line the round made false. Run on the CPU of an Apple M1 Pro with torch 2.15.0, Dec 5, 2026. Tests only.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

KIND = "resume_incomplete"
S = torch.optim.lr_scheduler


def _attempt(optimizer="adam", scheduler=None, *, start=0, steps=30, loads=(), keep_after=(9,), record_save=True,
             given=None, fault=None, loader=False, kept_out=None, early=None, early_out=None, records_before=None,
             copy_each=True, lr_scale=None):
    """One attempt of a small model; the state after each step of `keep_after` kept as a copy (recorded as a save with
    `record_save`), loaded back before each step of `loads`. `fault`: `step_reset` (the checkpoint's step
    counters at 0), `stale` (the scheduler kept at step 3), `not_loaded` (the optimizer left as it is), `moved`
    (the loader moved back three batches too far), `forward` (moved two batches forward)."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r3", sink=sink, heartbeat_seconds=None,
                               **({"start_step": start} if start else {}))
    opt = {"adam": lambda: torch.optim.Adam(model.parameters(), lr=1e-3),
           "sgd": lambda: torch.optim.SGD(model.parameters(), lr=0.05),
           "sgdm": lambda: torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)}[optimizer]()
    sched = {None: lambda: None, "step": lambda: S.StepLR(opt, 5, 0.5),
             "flat": lambda: S.StepLR(opt, 25, 0.5)}[scheduler]()
    kept, position = {}, start
    for step in range(start, start + steps):
        if step in loads:
            source = given if given is not None else kept[max(kept)]
            state = copy.deepcopy(source) if copy_each else source
            if fault == "stale":
                state["scheduler"] = copy.deepcopy(early)
            if fault == "step_reset":
                for entry in state["optimizer"]["state"].values():
                    entry["step"] = torch.zeros_like(entry["step"])
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            if fault != "not_loaded":
                opt.load_state_dict(state["optimizer"])
            if sched is not None:
                sched.load_state_dict(state["scheduler"])
            if lr_scale is not None:
                for group in opt.param_groups:
                    group["lr"] *= lr_scale
            position = state["sampler"]["position"] - {"moved": 3, "forward": -2}.get(fault, 0)
        if loader:
            session.data(list(range(position * 4, position * 4 + 4)), epoch=0, shuffle=False)
        position += 1
        x, y = torch.randn(8, 4), torch.randn(8, 2)
        opt.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        opt.step()
        if sched is not None:
            sched.step()
        if step == 3 and sched is not None:
            early = copy.deepcopy(sched.state_dict())
        if step in keep_after:
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "sampler": {"position": position},
                     "rng": torch.get_rng_state()}
            if sched is not None:
                state["scheduler"] = sched.state_dict()
            kept[step] = copy.deepcopy(state)
            if record_save:
                session.checkpoint(kept[step], event="save")
    session.close()
    if kept_out is not None:
        kept_out.update(kept)
    if early_out is not None:
        early_out.append(early)
    return (records_before or []) + sink.records


def _resumed(optimizer="adam", scheduler=None, **options):
    """A first attempt saves after step 9 and runs to step 13; a second starts at step 10 from that save."""
    kept, early = {}, []
    first = _attempt(optimizer, scheduler, steps=14, kept_out=kept, early_out=early)
    time.sleep(0.01)
    return _attempt(optimizer, scheduler, start=10, steps=20, loads=(10,), keep_after=(), given=kept[9],
                    early=early[0], records_before=first, **options)


def _findings(records, step):
    evidence = ev.build_evidence(records)
    return [(f["component"], f["finding"]) for i in evidence["incidents"] if i["kind"] == KIND
            for c in i["changes"] if c["step"] == step for f in c["findings"]]


def test_a_step_counter_reset_in_the_checkpoint_is_named_inside_an_attempt():
    assert ("optimizer", "step_reset") in _findings(_attempt("adam", "step", loads=(20,), fault="step_reset"), 20)


def test_a_step_counter_reset_in_the_checkpoint_is_named_at_an_attempts_start():
    """Adam resumed at step 10 from a checkpoint whose step counters were written as 0 (a converter or a save that
    reset them): its bias correction starts over. 2fb75ebc named step_reset; the round trusts the checkpoint's own
    counter (`reset = step > 1` in data_checks._optimizer_findings) and says nothing."""
    assert ("optimizer", "step_reset") in _findings(_resumed("adam", "step", fault="step_reset"), 10)


class _Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
        self.d = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))  # the same shapes as g


def _gan(*, start=0, steps=30, loads=(), given=None, kept=None, d_loaded=True, records_before=None):
    torch.manual_seed(0)
    model, sink = _Pair(), MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r3-gan", sink=sink, heartbeat_seconds=None,
                               **({"start_step": start} if start else {}))
    opt_g = torch.optim.Adam(model.g.parameters(), lr=1e-3)
    opt_d = torch.optim.Adam(model.d.parameters(), lr=1e-3)
    for step in range(start, start + steps):
        if step in loads:
            state = copy.deepcopy(given if given is not None else kept[9])
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            opt_g.load_state_dict(state["opt_g"])
            if d_loaded:
                opt_d.load_state_dict(state["opt_d"])
        x = torch.randn(8, 4)
        opt_d.zero_grad()
        model.d(model.g(x).detach()).mean().backward()
        opt_d.step()
        opt_g.zero_grad()
        (-model.d(model.g(x)).mean()).backward()
        opt_g.step()
        if step == 9 and kept is not None:
            kept[9] = copy.deepcopy({"model": model.state_dict(), "opt_g": opt_g.state_dict(),
                                     "opt_d": opt_d.state_dict(), "rng": torch.get_rng_state(),
                                     "sampler": {"position": step + 1}})
            session.checkpoint(kept[9], event="save")
    session.close()
    return (records_before or []) + sink.records


def test_a_gans_second_optimizer_of_the_same_shapes_never_loaded_is_named_at_an_attempts_start():
    """Two optimizers over networks of one shape: _optimizer_pairs finds two twins for each by their sizes and pairs
    none, so neither snapshot is judged. The critic's optimizer, never loaded in a new process, steps from empty;
    2fb75ebc named it (the snapshot's `empty`)."""
    kept: dict = {}
    first = _gan(steps=14, kept=kept)
    time.sleep(0.01)
    records = _gan(start=10, steps=20, loads=(10,), given=kept[9], d_loaded=False, records_before=first)
    assert ("optimizer", "empty") in _findings(records, 10)


def test_a_gans_second_optimizer_of_the_same_shapes_never_loaded_inside_an_attempt_is_named():
    kept: dict = {}
    assert any(c == "optimizer" for c, _ in _findings(_gan(loads=(20,), kept=kept, d_loaded=False), 20))


def test_a_scheduler_stale_on_a_flat_part_of_its_schedule_is_named_against_the_save_it_was_recorded_with():
    """A StepLR of 25 steps: the scheduler kept at step 3 and the weights at step 9 run one rate, so _scheduler_rate
    sees nothing, and the schedule drops 6 steps late. The save after step 9 was recorded with last_epoch 10, the
    load's is 4: 2fb75ebc named the position at an attempt's start; the round compares last_epoch nowhere."""
    assert any(c == "scheduler" for c, _ in _findings(_resumed("adam", "flat", fault="stale"), 10))


def test_sgd_with_momentum_never_loaded_with_no_scheduler_is_listed_inside_an_attempt():
    """No step counter and no scheduler: the rate rule needs a scheduler in the checkpoint, so nothing is judged; the
    momentum buffers the rollback should have restored are the live ones of step 19.

    Round 4 of lane H1: SGD with momentum keeps no step counter, so the records cannot show whether it was loaded; that
    is listed (resume_state), never passed and never guessed.
    """
    records = _attempt("sgdm", None, loads=(20,), fault="not_loaded")
    evidence = ev.build_evidence(records)
    assert _findings(records, 20) == []
    assert [n["check"] for n in evidence["not_checked"]] == ["resume_state"]


def test_a_kept_dict_of_sgd_with_momentum_and_a_scheduler_loaded_twice_is_named():
    """The README says SGD with momentum is included. With a scheduler and the save recorded, the second load's facts
    (the scheduler's, a snapshot) equal the save's, the place is `save`, and _loaded_inside skips _changed_since."""
    records = _attempt("sgdm", "step", loads=(15, 25), copy_each=False)
    assert ("optimizer", "changed_since_loaded") in _findings(records, 25)


def test_a_loader_moved_back_too_far_under_a_flat_rate_with_no_place_is_listed():
    """Adam with no scheduler and no save recorded: the steps that ran the rate after the load are every step, one of
    them drew the batch, so _data_inside returns. The loader moved three batches too far is a repeat.

    Round 4 of lane H1: no recorded save or global_step places the load, so the data position is listed (resume_data),
    never compared against some other step.
    """
    records = _attempt("adam", None, loads=(20,), record_save=False, loader=True, fault="moved")
    evidence = ev.build_evidence(records)
    assert [i for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch"] == []
    assert [n["check"] for n in evidence["not_checked"]] == ["resume_data"]


def test_a_loader_moved_back_too_far_with_sgd_and_its_save_recorded_is_listed():
    """SGD with no scheduler: the save's facts hold nothing that moves with the steps, so _is_save matches no save,
    and the place is again every step of one rate.

    Round 4 of lane H1: SGD keeps no step counter, so no save is shown to be the one loaded; the load is not placed and
    the data position is listed (resume_data).
    """
    records = _attempt("sgd", None, loads=(20,), loader=True, fault="moved")
    evidence = ev.build_evidence(records)
    assert [i for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch"] == []
    assert [n["check"] for n in evidence["not_checked"]] == ["resume_data"]


def test_a_loader_moved_forward_with_no_place_is_listed():
    """A StepLR of 5 steps, no save recorded and no counter: the place is the steps that ran the rate after the load
    (10 to 14), and the loader moved two batches forward draws the batch of step 12, one of them, so the set excuses it.
    It skipped two batches.

    Round 4 of lane H1: the load is not placed (no save recorded, no global_step), so the data position, the rate and
    the scheduler are listed; the set of steps that excused the skip is gone.
    """
    records = _attempt("adam", "step", loads=(20,), record_save=False, loader=True, fault="forward")
    evidence = ev.build_evidence(records)
    assert [i for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch"] == []
    assert sorted(n["check"] for n in evidence["not_checked"]) == ["resume_data", "resume_lr", "resume_state"]


def test_an_ema_swap_in_and_out_before_one_step_is_not_an_incomplete_resume():
    """Evaluation with EMA weights: the EMA weights loaded, then the live ones loaded back, before the next step, each
    recorded as a load of the model alone. The capture keeps the second only (the row's one `load`) and the round
    reads it as a rollback lacking its optimizer."""
    torch.manual_seed(0)
    model, sink = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r3-ema", sink=sink, heartbeat_seconds=None)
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
    assert [i for i in ev.build_evidence(sink.records)["incidents"] if i["kind"] == KIND] == []


def test_a_partial_load_made_on_purpose_is_named_as_missing_tensors():
    """A head replaced on purpose (`load_state_dict(strict=False)` without it): the fix this review proposes is an
    `expected=` argument naming the components and tensor patterns allowed missing, kept on the manifest and taken
    out of the findings. The round has no such argument (TypeError) and names the head missing.

    Round 4 of lane H1: the `expected=` argument this review proposed is not built (the coordinator's word: no new
    mechanism); a deliberate partial load is named as missing tensors, because they are missing.
    """
    torch.manual_seed(0)
    model, sink = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r3-head", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    kept = None
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(kept)
            state["model"] = {k: v for k, v in state["model"].items() if not k.startswith("2.")}
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"], strict=False)
            opt.load_state_dict(state["optimizer"])
        opt.zero_grad()
        ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean().backward()
        opt.step()
        if step == 9:
            kept = copy.deepcopy({"model": model.state_dict(), "optimizer": opt.state_dict()})
            session.checkpoint(kept, event="save")
    session.close()
    [hit] = [i for i in ev.build_evidence(sink.records)["incidents"] if i["kind"] == KIND]
    assert [(f["component"], f["finding"]) for f in hit["changes"][0]["findings"]] == [("model", "missing_tensors")]


def _two_rates(kind, *, start=0, steps=30, loads=(), given=None, kept=None, records_before=None):
    """SGD with momentum and either two schedulers stepped together on one optimizer and kept under two keys
    (`two`: a LinearLR warmup and an ExponentialLR), or a warmup the loop sets by hand for 8 steps beside a StepLR
    stepped once every 10 steps (`by_hand`). Saves after steps 6 and 9."""
    torch.manual_seed(0)
    model, sink = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r3-rates", sink=sink, heartbeat_seconds=None,
                               **({"start_step": start} if start else {}))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    first = S.LinearLR(opt, 0.1, 1.0, 8) if kind == "two" else S.StepLR(opt, 1, 0.5)
    second = S.ExponentialLR(opt, 0.95) if kind == "two" else None
    for step in range(start, start + steps):
        if step in loads:
            state = copy.deepcopy(given)
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            first.load_state_dict(state["scheduler"])
            if second is not None:
                second.load_state_dict(state["scheduler2"])
        if kind == "by_hand" and step < 8:
            for group in opt.param_groups:
                group["lr"] = 0.1 * (step + 1) / 8
        opt.zero_grad()
        ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean().backward()
        opt.step()
        if second is not None:
            first.step()
            second.step()
        elif (step + 1) % 10 == 0:
            first.step()
        if step in (6, 9) and kept is not None:
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": first.state_dict(),
                     "rng": torch.get_rng_state(), "sampler": {"position": step + 1}}
            if second is not None:
                state["scheduler2"] = second.state_dict()
            kept[step] = copy.deepcopy(state)
            session.checkpoint(kept[step], event="save")
    session.close()
    return (records_before or []) + sink.records


def test_two_schedulers_on_one_optimizer_resumed_honestly_read_no_stale_scheduler():
    """Each scheduler's _last_lr is the rate after its own step, so the first one's is not the optimizer's; the
    manifest keeps the first scheduler only, and _scheduler_rate names it rate_differs.

    Round 4 of lane H1: the rate rule is gone, and at an attempt's start the rule is 2fb75ebc's; nothing is named.
    """
    kept: dict = {}
    first = _two_rates("two", steps=14, kept=kept)
    time.sleep(0.01)
    records = _two_rates("two", start=10, steps=10, loads=(10,), given=kept[9], records_before=first)
    assert _findings(records, 10) == []


def test_a_warmup_set_by_hand_beside_an_epoch_scheduler_resumed_honestly_reads_the_scheduler_position_of_2fb75ebc():
    """Saved during the warmup (after step 6): the optimizer holds the loop's rate, the scheduler the one of its last
    step, both honest.

    Round 4 of lane H1: the rate rule is gone, and at an attempt's start the rule is 2fb75ebc's, by the coordinator's
    word: a scheduler stepped once an epoch has a last_epoch far from the resumed step, which that rule names. This
    honest resume therefore reads a scheduler position, as it did at 2fb75ebc.
    """
    kept: dict = {}
    first = _two_rates("by_hand", steps=14, kept=kept)
    time.sleep(0.01)
    records = _two_rates("by_hand", start=7, steps=10, loads=(7,), given=kept[6], records_before=first)
    assert _findings(records, 7) == [("scheduler", "position")]


def test_a_full_load_then_a_rate_set_by_hand_is_not_an_optimizer_never_loaded():
    """Population-based training's exploit and explore: the whole checkpoint loaded, then the rate multiplied by 0.8.
    SGD keeps no step counter, the checkpoint holds a scheduler and 0.8 times the rate is no rate the run recorded,
    so the rate rule names the optimizer not loaded."""
    records = _attempt("sgd", "step", loads=(15,), lr_scale=0.8)
    assert ("optimizer", "not_loaded") not in _findings(records, 15)


def test_the_readme_does_not_say_lightning_resumes_list_rng_missing():
    """Round 3 made a Lightning checkpoint lack no RNG state (data_checks._lightning); the README's Limits still say
    its resumes list rng missing."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "Lightning saves no RNG state by default, so its resumes list `rng` missing." not in readme
