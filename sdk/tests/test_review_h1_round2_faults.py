"""Review of lane H1's round 2 at 9b6897bc (every recorded checkpoint load judged), Dec 5, 2026.

Each test here fails at 9b6897bc and shows a fault: an honest rollback inside an attempt that raises an incident or
reads `unavailable` and degrades the run, or a fault that is read `checked` with nothing said. The fix each one
asks for is in its docstring. Run on an Apple M1 Pro with torch 2.15.0, transformers 5.23.0 and peft 0.22.0. Tests only.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

KIND = "resume_incomplete"


def _healthy(evidence: dict[str, Any]) -> None:
    assert evidence["incidents"] == [], [ev.incident_line(i) for i in evidence["incidents"]]
    assert evidence.get("not_checked", []) == [], evidence.get("not_checked")
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert evidence["run_state"]["state"] == "healthy"


def _listed_only(evidence: dict[str, Any], checks: list[str]) -> None:
    """No incident of the checkpoint kinds, and exactly `checks` listed under `not_checked` (lane H1, round 4)."""
    assert [i for i in evidence["incidents"] if i["kind"] in (KIND, "resume_lr_change", "resume_data_mismatch")] == [], \
        [ev.incident_line(i) for i in evidence["incidents"]]
    assert sorted({n["check"] for n in evidence.get("not_checked", [])}) == checks, evidence.get("not_checked")


def _findings(evidence: dict[str, Any], step: int) -> list[tuple[str, str]]:
    return [(f["component"], f["finding"]) for i in evidence["incidents"] if i["kind"] == KIND
            for c in i["changes"] if c["step"] == step for f in c["findings"]]


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def _rollback(*, optimizer: str = "adam", scheduler: str = "step", cadence: str = "step", record_save: bool = True,
              rng: bool = True, saves: tuple[int, ...] = (9,), load_from: int = 9, load_at: int = 20,
              loader: str = "none", fault: str | None = None) -> list[dict[str, Any]]:
    """30 steps of one attempt, 10 batches an epoch; the state after each step of `saves` is kept as a deep copy
    (recorded with `event="save"` when `record_save`) and the one after `load_from` is loaded back, a fresh copy, before
    step `load_at`. `cadence`: the scheduler steps every step, once an epoch (`epoch`; `ReduceLROnPlateau` with
    `plateau`) or every 4 steps (`every_4`). `loader`: `rewound` notes the batches (one fixed order) and moves the
    loader back to the save's position at the load. `fault`: `not_loaded` leaves the optimizer as it is, `stale` puts
    the scheduler of step 3 in the copy loaded (the recorded save keeps its own)."""
    model = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r2", sink=sink, heartbeat_seconds=None)
    opt = (torch.optim.Adam(model.parameters(), lr=1e-3) if optimizer == "adam" else
           torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9 if optimizer == "sgdm" else 0.0))
    lrs = torch.optim.lr_scheduler
    sched = (None if scheduler == "none" else lrs.ReduceLROnPlateau(opt, patience=0, factor=0.5) if cadence == "plateau"
             else lrs.CosineAnnealingLR(opt, 30) if scheduler == "cosine" else lrs.StepLR(opt, 5 if cadence == "step" else 1, 0.5))
    kept: dict[int, dict[str, Any]] = {}
    early = None
    position = 0
    for step in range(30):
        if step == load_at:
            state = copy.deepcopy(kept[load_from])
            if fault == "stale":
                state["scheduler"] = copy.deepcopy(early)
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            if fault != "not_loaded":
                opt.load_state_dict(state["optimizer"])
            if sched is not None:
                sched.load_state_dict(state["scheduler"])
            position = state["position"]
        if loader == "rewound":
            session.data(list(range(position % 10 * 8, position % 10 * 8 + 8)), epoch=position // 10, shuffle=False)
        position += 1
        opt.zero_grad()
        ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean().backward()
        opt.step()
        if sched is not None:
            if cadence == "step":
                sched.step()
            elif cadence == "plateau" and (step + 1) % 10 == 0:
                sched.step(float(30 - step))
            elif cadence == "epoch" and (step + 1) % 10 == 0:
                sched.step()
            elif cadence == "every_4" and (step + 1) % 4 == 0:
                sched.step()
        if step == 3 and sched is not None:
            early = copy.deepcopy(sched.state_dict())
        if step in saves:
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "position": position}
            if sched is not None:
                state["scheduler"] = sched.state_dict()
            if rng:
                state["rng"] = torch.get_rng_state()
            kept[step] = copy.deepcopy(state)
            if record_save:
                session.checkpoint(kept[step], event="save")
    session.close()
    return sink.records


# --- honest rollbacks that read as faults --------------------------------------------------------------------------


@pytest.mark.parametrize("cadence", ["epoch", "plateau", "every_4"])
@pytest.mark.parametrize("record_save", [True, False], ids=["to a recorded save", "with no save recorded"])
def test_an_honest_rollback_with_a_scheduler_not_stepped_once_a_step_raises_nothing(cadence, record_save):
    """`last_epoch` counts the scheduler's own steps, which are epochs for a scheduler stepped once an epoch and for
    `ReduceLROnPlateau`, and every 4th step here. `_loaded_inside` compares it with the step the load resumes at, or with the
    optimizer's step counter, as if it counted optimizer steps, and raises a scheduler `position` on an honest rollback
    (data_checks.py, `_loaded_inside`). Fix: judge the scheduler in learning-rate units, which do not depend on how often it
    is stepped: the checkpoint's `_last_lr` against its optimizer's `param_groups` learning rate, both saved at one instant
    (equal in every honest case of nine schedulers by three optimizers, run here), and the learning rate the run records
    after the load against the one it recorded at the step the load resumes at.

    Round 4 of lane H1: no recorded save places the load, so the scheduler and the rate are listed, never raised.
    """
    evidence = ev.build_evidence(_rollback(cadence=cadence, record_save=record_save))
    if record_save:
        _healthy(evidence)
    else:
        _listed_only(evidence, ["resume_lr", "resume_state"])


def test_an_honest_rollback_whose_checkpoint_holds_no_rng_state_raises_nothing():
    """A rollback in the same process goes on with the process's random stream, as it goes on with new data, so an RNG
    state is no more expected in its checkpoint than a data position (which round 2 stopped expecting there). It raises
    `rng` `missing`. Fix: `_presence(..., data=False)` for a load inside an attempt leaves `rng` out of the expected
    components too."""
    _healthy(ev.build_evidence(_rollback(rng=False)))


def test_an_honest_rollback_of_sgd_with_a_scheduler_and_no_save_recorded_is_listed_not_raised():
    """SGD keeps no step counter, so with no save recorded and no counter in the checkpoint nothing places the load, and
    the scheduler's `last_epoch` reads unavailable and the run degraded, on the commonest honest rollback. The learning
    rates the run records place it (the rate after the load continues the recorded schedule from step 10 alone, for
    every per-step schedule of the review's matrix), and the checkpoint's own `_last_lr` against its optimizer's rate
    judges the scheduler with no place at all.

    Round 4 of lane H1: SGD keeps no step counter, so nothing places the load: the scheduler, the rate and whether the
    optimizer was loaded are listed, never raised.
    """
    _listed_only(ev.build_evidence(_rollback(optimizer="sgdm", scheduler="cosine", record_save=False)),
                 ["resume_lr", "resume_state"])


def test_an_honest_rollback_that_moves_the_loader_back_reads_healthy():
    """The loader is moved back to the save's position (the batch after the load is the one drawn after the save, step
    13). With nothing that places the load exactly (SGD, no scheduler), this is listed under `resume_data` and the run reads
    degraded, though a batch drawn again is itself a place and nothing contradicts it. Fix: with no other place, a batch
    the run drew at step P places the load at P; list it only when another place disagrees."""
    _healthy(ev.build_evidence(_rollback(optimizer="sgd", scheduler="none", saves=(12,), load_from=12, loader="rewound")))


def test_a_load_of_the_older_of_two_saves_that_give_equal_facts_is_not_placed_at_the_newer():
    """Two recorded saves in one epoch of a scheduler stepped once an epoch, with SGD (no step counter), give the same
    place facts (`last_epoch` 1). `_place` takes the newest that `_is_save` matches as exact, so the load of the older (after
    step 11) is placed at step 16, and the loader moved back correctly reads as a data position not restored, with a
    scheduler `position` beside it. Fix: a match is exact only when one recorded save matches; several give a set of
    places, and a comparison raises only when it fails at every one.

    Round 4 of lane H1: SGD keeps no step counter, so neither save is shown to be the one loaded; the comparisons that
    need a place are listed, never raised and never placed at the newer save.
    """
    evidence = ev.build_evidence(_rollback(optimizer="sgdm", cadence="epoch", saves=(11, 15), load_from=11,
                                           loader="rewound"))
    _listed_only(evidence, ["resume_lr", "resume_state"])


def test_a_load_after_the_last_step_of_sgd_without_momentum_raises_nothing():
    """A load after the last step has no step after it, so no snapshot shows SGD keeps no state, and its checkpoint's
    empty optimizer raises `empty_in_checkpoint`. Nothing trains after such a load (the Trainer's `load_best_model_at_end`
    loads weights only): fix by judging a load with `after_step` on its tensors alone."""
    model = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1-r2", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    kept = None
    for step in range(10):
        opt.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        if step == 4:
            kept = copy.deepcopy({"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": torch.get_rng_state()})
    session.checkpoint(kept, event="load", model_state=kept["model"])
    model.load_state_dict(kept["model"])
    session.close()
    _healthy(ev.build_evidence(sink.records))


def test_load_best_model_at_end_with_save_only_model_raises_nothing(tmp_path):
    """`save_only_model=True` writes weights only, and `Trainer._load_best_model` loads weights only, so the best model's
    load, which round 2 records on the last step, raises optimizer, scheduler and rng `missing`. Fix: as above, a load
    with `after_step` is judged on its tensors alone."""
    transformers = pytest.importorskip("transformers")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    config = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                      num_key_value_heads=2, vocab_size=32)

    class Data(torch.utils.data.Dataset):
        def __len__(self):
            return 64

        def __getitem__(self, i):
            ids = torch.randint(0, 32, (8,), generator=torch.Generator().manual_seed(i))
            return {"input_ids": ids, "labels": ids}

    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"), max_steps=9, save_steps=3, eval_steps=3, eval_strategy="steps",
        load_best_model_at_end=True, metric_for_best_model="loss", save_only_model=True, per_device_train_batch_size=4,
        per_device_eval_batch_size=4, report_to=[], use_cpu=True, logging_steps=1, disable_tqdm=True)
    torch.manual_seed(0)
    transformers.Trainer(model=transformers.LlamaForCausalLM(config), args=args, train_dataset=Data(), eval_dataset=Data(),
                         callbacks=[TensorQuillCallback(sink=sink, run_id="review-h1-best")]).train()
    evidence = ev.build_evidence(sink.records)
    assert [i for i in evidence["incidents"] if i["kind"] == KIND] == [], [ev.incident_line(i) for i in evidence["incidents"]]


def test_a_dora_adapter_checkpoint_reads_healthy():
    """peft 0.22.0 saves DoRA's magnitude as `...lora_magnitude_vector` (`LoraModel._get_adapter_state_dict` takes `.weight` off
    `lora_magnitude_vector.<adapter>.weight`), where `data._saved_name` expects `...lora_magnitude_vector.weight`, so a
    healthy DoRA checkpoint names the magnitude `missing_tensors` (and a checkpoint that lacks it reads the same). Fix:
    `_saved_name` maps `lora_magnitude_vector.<adapter>.weight` to `lora_magnitude_vector`, as peft does."""
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    config = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                      num_key_value_heads=2, vocab_size=32)
    torch.manual_seed(0)
    model = peft.get_peft_model(transformers.LlamaForCausalLM(config),
                                peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], use_dora=True))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1-dora", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], 1e-3)
    kept = None
    for step in range(8):
        if step == 5:
            state = copy.deepcopy(kept)
            session.checkpoint(state, event="load", model_state=state["model"])
            peft.set_peft_model_state_dict(model, state["model"])
            opt.load_state_dict(state["optimizer"])
        ids = torch.randint(0, 32, (2, 8))
        opt.zero_grad()
        model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        if step == 2:
            kept = copy.deepcopy({"model": peft.get_peft_model_state_dict(model), "optimizer": opt.state_dict(),
                                  "rng": torch.get_rng_state()})
    session.close()
    _healthy(ev.build_evidence(sink.records))


# --- faults read as checked with nothing said ---------------------------------------------------------------------


def test_a_second_optimizer_never_loaded_is_named():
    """A GAN's checkpoint holds two optimizers; the discriminator's is never loaded. `_optimizer_step` compares nothing
    with two optimizers and the snapshot is the lead's, so nothing is said. Fix: the manifest keeps each optimizer's
    identity in order (entries, step, and the parameter count of its groups), the capture snapshots every optimizer that
    owns the model's parameters, matched by parameter count and order, and each is judged as one is now."""
    torch.manual_seed(0)

    class Gan(nn.Module):
        def __init__(self):
            super().__init__()
            self.g, self.d = nn.Linear(4, 4), nn.Linear(4, 1)

    model = Gan()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1-gan", sink=sink, heartbeat_seconds=None)
    opt_g, opt_d = torch.optim.Adam(model.g.parameters(), 1e-3), torch.optim.Adam(model.d.parameters(), 1e-3)
    kept = None
    for step in range(30):
        if step == 20:
            state = copy.deepcopy(kept)
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            opt_g.load_state_dict(state["opt_g"])  # opt_d is never loaded
        z = torch.randn(8, 4)
        opt_d.zero_grad()
        model.d(model.g(z).detach()).mean().backward()
        opt_d.step()
        opt_g.zero_grad()
        (-model.d(model.g(z)).mean()).backward()
        opt_g.step()
        if step == 9:
            kept = copy.deepcopy({"model": model.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                                  "rng": torch.get_rng_state()})
            session.checkpoint(kept, event="save")
    session.close()
    assert any(component == "optimizer" for component, _ in _findings(ev.build_evidence(sink.records), 20))


def test_an_optimizer_without_a_step_counter_never_loaded_is_listed():
    """SGD with momentum, no save recorded, the optimizer never loaded: no step counter, so `not_loaded` cannot fire, and
    the kind reads unavailable with nothing said. The learning rate after the load is the live schedule's, which
    continues no recorded stretch from the checkpoint's place (the review's prototype finds none), and the checkpoint's
    optimizer rate is not the one the step after the load ran with.

    Round 4 of lane H1: with no step counter and no place, whether it was loaded is listed, not guessed.
    """
    evidence = ev.build_evidence(_rollback(optimizer="sgdm", record_save=False, fault="not_loaded"))
    _listed_only(evidence, ["resume_lr", "resume_state"])


def test_a_stale_scheduler_without_a_step_counter_is_listed():
    """SGD with momentum, a recorded save, and the copy loaded given the scheduler of step 3: its `last_epoch` differs from the
    save's, so `_is_save` matches nothing, and with no step counter the kind reads unavailable with nothing said. The
    checkpoint's `_last_lr` (0.1, step 4's) differs from its optimizer's rate (0.025, step 10's): a fact of the checkpoint
    alone, in learning-rate units.

    Round 4 of lane H1: SGD keeps no step counter, so no save places the load and the scheduler is listed.
    """
    evidence = ev.build_evidence(_rollback(optimizer="sgdm", fault="stale"))
    _listed_only(evidence, ["resume_lr", "resume_state"])


def test_a_kept_checkpoint_loaded_twice_is_named_as_changed_since_its_first_load():
    """torch's `Optimizer.load_state_dict` keeps a CPU step tensor of an unfused, non-capturable optimizer as given
    (`_process_value_according_to_param_policy` returns `value` for `step`, at v2.6.0 and now) and the moments when device
    and dtype agree, and Adam increments `step_t` in place, so training moves the kept dict on: at its second load its
    optimizer is at step 20 with a scheduler of step 10. That is read as a scheduler `position`, blaming the scheduler.
    The finding should name the optimizer and say the kept checkpoint changed since it was first loaded (step counter 20
    where the first load had 10)."""
    model = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="review-h1-kept", sink=sink, heartbeat_seconds=None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, 5, 0.5)
    kept = None
    for step in range(30):
        if step in (15, 25):
            session.checkpoint(kept, event="load", model_state=kept["model"])
            model.load_state_dict(kept["model"])
            opt.load_state_dict(kept["optimizer"])
            sched.load_state_dict(kept["scheduler"])
        opt.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
        sched.step()
        if step == 9:
            kept = copy.deepcopy({"model": model.state_dict(), "optimizer": opt.state_dict(),
                                  "scheduler": sched.state_dict(), "rng": torch.get_rng_state()})
            session.checkpoint(kept, event="save")
    session.close()
    found = _findings(ev.build_evidence(sink.records), 25)
    assert ("scheduler", "position") not in found and any(component == "optimizer" for component, _ in found), found
