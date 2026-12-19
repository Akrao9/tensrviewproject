"""The real runs the checkpoint-load tables are made of (lane H1, Dec 5, 2026): small models trained on the CPU with real
torch optimizers and schedulers, checkpoint dicts kept, saved and loaded back, and the frameworks' own resumes (the
Hugging Face Trainer, Lightning, Accelerate). Each returns the records written. `reading` says what the evidence reads
for the checkpoint kinds: `clean`, `not_checked: <checks>`, or `incident: <kind component/finding; ...>`, with
`not_checked` beside an incident where both are there. Nothing here is a test."""

from __future__ import annotations

import copy
import time
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink

RESUME_KINDS = ("resume_incomplete", "resume_lr_change", "resume_data_mismatch")
RESUME_CHECKS = ("resume_state", "resume_lr", "resume_data")


def reading(evidence: dict) -> str:
    """What the evidence reads for the checkpoint kinds, as one line."""
    found = []
    for incident in evidence["incidents"]:
        if incident["kind"] not in RESUME_KINDS:
            continue
        if incident["kind"] == "resume_incomplete":
            found += [f"{incident['kind']} {f['component']}/{f['finding']}" for c in incident["changes"]
                      for f in c["findings"]]
        else:
            found.append(f"{incident['kind']} {incident['changes'][0].get('finding', 'changed')}"
                         if incident["kind"] == "resume_data_mismatch" else incident["kind"])
    listed = sorted({n["check"] for n in evidence.get("not_checked", []) if n.get("check") in RESUME_CHECKS})
    parts = []
    if found:
        parts.append("incident: " + "; ".join(sorted(set(found))))
    if listed:
        parts.append("not_checked: " + ", ".join(listed))
    return " | ".join(parts) or "clean"


KIND = "resume_incomplete"
OPTIMIZERS = ["adam", "adamw", "adafactor", "sgd", "sgdm", "lbfgs", "own"]
SCHEDULERS = ["none", "step", "cosine", "onecycle", "lambda", "warmup", "chained", "epoch", "plateau", "every_4"]


class Own(torch.optim.Optimizer):
    """An optimizer of the caller's own: plain gradient descent that keeps no state and no step counter."""

    def __init__(self, params, lr=0.05):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])
        return loss


def make_optimizer(name: str, params):
    o = torch.optim
    return {"adam": lambda: o.Adam(params, lr=1e-3), "adamw": lambda: o.AdamW(params, lr=1e-3),
            "adafactor": lambda: o.Adafactor(params, lr=1e-2), "sgd": lambda: o.SGD(params, lr=0.05),
            "sgdm": lambda: o.SGD(params, lr=0.05, momentum=0.9), "lbfgs": lambda: o.LBFGS(params, lr=0.05, max_iter=2),
            "own": lambda: Own(params)}[name]()


def make_scheduler(name: str, opt):
    s = torch.optim.lr_scheduler
    return {"none": lambda: None, "step": lambda: s.StepLR(opt, 5, 0.5), "cosine": lambda: s.CosineAnnealingLR(opt, 30),
            "onecycle": lambda: s.OneCycleLR(opt, max_lr=0.05, total_steps=40, cycle_momentum=False),
            "lambda": lambda: s.LambdaLR(opt, lambda e: 0.9 ** e),
            "warmup": lambda: s.SequentialLR(opt, [s.LinearLR(opt, 0.1, 1.0, 5), s.StepLR(opt, 5, 0.5)], [5]),
            "chained": lambda: s.ChainedScheduler([s.ConstantLR(opt, 0.5, 5), s.ExponentialLR(opt, 0.9)]),
            "epoch": lambda: s.StepLR(opt, 1, 0.5), "plateau": lambda: s.ReduceLROnPlateau(opt, patience=0, factor=0.5),
            "every_4": lambda: s.StepLR(opt, 1, 0.5)}[name]()


def step_scheduler(name: str, sched, step: int) -> None:
    if sched is None:
        return
    if name == "plateau":
        if (step + 1) % 10 == 0:
            sched.step(float(30 - step))
    elif name == "epoch":
        if (step + 1) % 10 == 0:
            sched.step()
    elif name == "every_4":
        if (step + 1) % 4 == 0:
            sched.step()
    else:
        sched.step()


def run(optimizer: str = "adam", scheduler: str = "step", *, record_save: bool = True, load_from: int = 9,
        loads: tuple[int, ...] = (20,), steps: int = 30, fault: str | None = None, rng: bool = True,
        copy_each: bool = True, scaler: str | None = None, loader: str = "none", saves: tuple[int, ...] = (),
        session_kwargs: dict | None = None, sink: Any = None, records_before: list | None = None,
        given: dict | None = None, kept_out: dict | None = None) -> list[dict]:
    """One attempt of `steps` steps; the state after `load_from` (and each of `saves`) kept as a copy and recorded as a
    save when `record_save`, loaded back before each step of `loads`. `fault`: `stale` (the scheduler of step 3 in
    the copy loaded), `not_loaded` (the optimizer left as it is) or `rebuilt` (a fresh optimizer built at the load and never
    loaded). `scaler`: `plain` or `skips` (a GradScaler on the
    CPU, every fifth step's gradients made infinite). `loader`: `goes_on` (one order, the loader not moved), `repeats`
    (one order an epoch, not moved) or `moved_back` (moved to the save's position at the load)."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    sink = sink if sink is not None else MemorySink()
    grad_scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 8, growth_interval=3) if scaler else None
    session = tensorquill.init(model, run_id="h1-matrix", sink=sink, heartbeat_seconds=None,
                               **({"scaler": grad_scaler} if grad_scaler else {}), **(session_kwargs or {}))
    opt = make_optimizer(optimizer, model.parameters())
    sched = make_scheduler(scheduler, opt)
    kept: dict[int, dict] = {}
    early = None
    position = 0
    start = (session_kwargs or {}).get("start_step", 0)
    for step in range(start, start + steps):
        if step in loads:
            source = given if given is not None else kept[load_from]
            state = copy.deepcopy(source) if copy_each else source
            if fault == "stale":
                state = {**state, "scheduler": copy.deepcopy(early)}
            session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            if fault == "rebuilt":  # a fresh optimizer built at the load and never loaded
                opt = make_optimizer(optimizer, model.parameters())
                sched = make_scheduler(scheduler, opt)
            elif fault != "not_loaded":
                opt.load_state_dict(state["optimizer"])
            if sched is not None:
                sched.load_state_dict(state["scheduler"])
            if grad_scaler is not None:
                grad_scaler.load_state_dict(state["scaler"])
            if loader == "moved_back":
                position = state["sampler"]["position"]
            elif loader == "moved_too_far":
                position = state["sampler"]["position"] - 7
        if loader != "none":
            index = position % (10 if loader == "repeats" else 1000)
            session.data(list(range(index * 4, index * 4 + 4)), epoch=position // 10, shuffle=False)
        position += 1
        x, y = torch.randn(8, 4), torch.randn(8, 2)

        def closure():
            opt.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            if grad_scaler is not None:
                loss = grad_scaler.scale(loss * (float("inf") if scaler == "skips" and step % 5 == 4 else 1.0))
            loss.backward()
            return loss

        if optimizer == "lbfgs":
            opt.step(closure)
        elif grad_scaler is not None:
            closure()
            grad_scaler.step(opt)
            grad_scaler.update()
        else:
            closure()
            opt.step()
        step_scheduler(scheduler, sched, step)
        if step == start + 3 and sched is not None:
            early = copy.deepcopy(sched.state_dict())
        if step in (load_from, *saves):
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "sampler": {"position": position}}
            if sched is not None:
                state["scheduler"] = sched.state_dict()
            if grad_scaler is not None:
                state["scaler"] = grad_scaler.state_dict()
            if rng:
                state["rng"] = torch.get_rng_state()
            kept[step] = copy.deepcopy(state)
            if record_save:
                session.checkpoint(kept[step], event="save")
    session.close()
    if kept_out is not None:
        kept_out.update(kept)
    return (records_before or []) + sink.records




# --- loads of the honest shapes the second look at round 3 found (from test_checkpoint_load_honest_shapes.py) --------

def _loop(*, optimizer="adam", order="before", kept="fresh", record_save=True, lr_by_loop=False,
          scheduler_first=False, loads=(20,), save_live=False):
    """30 steps; a save after step 9 recorded; at each load a state loaded: `fresh`, a copy taken after the step just
    before it; `kept`, the one copy of step 9 kept and loaded each time. `order`: `checkpoint()` before or after
    `load_state_dict`."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    sink = MemorySink()
    session = tensorquill.init(model, run_id="h1-shapes", sink=sink, heartbeat_seconds=None)
    opt = {"adam": lambda: torch.optim.Adam(model.parameters(), lr=1e-3),
           "sgdm": lambda: torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9),
           "own": lambda: Own(model.parameters())}[optimizer]()
    sched = None if lr_by_loop else torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30) if scheduler_first else None
    kept_state = last = None
    for step in range(30):
        if step in loads:
            state = copy.deepcopy(last) if kept == "fresh" else kept_state
            if order == "before":
                session.checkpoint(state, event="load", model_state=state["model"])
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            if sched is not None:
                sched.load_state_dict(state["scheduler"])
            if order == "after":
                session.checkpoint(state, event="load", model_state=state["model"])
        if lr_by_loop:
            for group in opt.param_groups:
                group["lr"] = 0.05 * 0.9 ** step
        if sched is not None:
            sched.step()  # before the optimizer's step, as some loops do
        opt.zero_grad()
        ((model(torch.randn(8, 4)) - torch.randn(8, 2)) ** 2).mean().backward()
        opt.step()
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 **({"scheduler": sched.state_dict()} if sched is not None else {})}
        last = state if save_live else copy.deepcopy(state)
        if step == 9:
            kept_state = state if save_live else copy.deepcopy(state)
            if record_save:
                session.checkpoint(kept_state, event="save")
    session.close()
    return sink.records


def _gan(ends_step: bool = False):
    torch.manual_seed(0)

    class Gan(nn.Module):
        def __init__(self):
            super().__init__()
            self.g, self.d = nn.Linear(4, 4), nn.Linear(4, 1)

    model = Gan()
    sink = MemorySink()
    opt_g, opt_d = torch.optim.Adam(model.g.parameters(), 1e-3), torch.optim.Adam(model.d.parameters(), 1e-3)
    session = tensorquill.init(model, run_id="h1-gan", sink=sink, heartbeat_seconds=None,
                               **({"ends_step": opt_g} if ends_step else {}))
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
            kept = copy.deepcopy({"model": model.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()})
            session.checkpoint(kept, event="save")
    session.close()
    return sink.records




# --- the frameworks' own resumes -------------------------------------------------------------------------------------


def _llama(transformers):
    return transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=2, vocab_size=32)


class _Data(torch.utils.data.Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        ids = torch.randint(0, 32, (8,), generator=torch.Generator().manual_seed(i))
        return {"input_ids": ids, "labels": ids}


def _trainer(transformers, tmp_path, sink, steps, model=None, **more):
    from tensorquill.integrations.huggingface import TensorQuillCallback

    args = transformers.TrainingArguments(output_dir=str(tmp_path / "out"), max_steps=steps, save_steps=2,
                                          per_device_train_batch_size=8, report_to=[], use_cpu=True, logging_steps=1,
                                          disable_tqdm=True, **more)
    torch.manual_seed(0)
    model = model if model is not None else transformers.LlamaForCausalLM(_llama(transformers))
    return transformers.Trainer(model=model, args=args, train_dataset=_Data(), eval_dataset=_Data(),
                                callbacks=[TensorQuillCallback(sink=sink, run_id="h1-hf")])


def hf_resume(tmp_path):
    transformers = pytest.importorskip("transformers")
    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    _trainer(transformers, tmp_path, first, 4, lr_scheduler_type="linear").train()
    time.sleep(0.01)
    _trainer(transformers, tmp_path, second, 8, lr_scheduler_type="linear").train(
        resume_from_checkpoint=str(tmp_path / "out" / "checkpoint-4"))
    return first.records + second.records


def hf_best(tmp_path, save_only_model=False, peft_model=False):
    transformers = pytest.importorskip("transformers")
    model = None
    if peft_model:
        peft = pytest.importorskip("peft")
        torch.manual_seed(0)
        model = peft.get_peft_model(transformers.LlamaForCausalLM(_llama(transformers)),
                                    peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    sink = tensorquill.MemorySink()
    _trainer(transformers, tmp_path, sink, 6, model=model, eval_strategy="steps", eval_steps=2,
             load_best_model_at_end=True, metric_for_best_model="loss", save_only_model=save_only_model).train()
    return sink.records


def lightning_resume(tmp_path):
    L = pytest.importorskip("lightning.pytorch")
    from tensorquill.integrations.lightning import TensorQuillCallback

    class Module(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Linear(4, 1)

        def training_step(self, batch, _):
            x, y = batch
            return ((self.net(x) - y) ** 2).mean()

        def configure_optimizers(self):
            opt = torch.optim.Adam(self.parameters(), 1e-2)
            return {"optimizer": opt, "lr_scheduler": torch.optim.lr_scheduler.StepLR(opt, 1, 0.9)}

    data = torch.utils.data.TensorDataset(torch.randn(64, 4), torch.randn(64, 1))

    def fit(epochs, sink, ckpt_path=None):
        torch.manual_seed(0)
        trainer = L.Trainer(max_epochs=epochs, accelerator="cpu", logger=False, enable_progress_bar=False,
                            enable_model_summary=False, default_root_dir=str(tmp_path),
                            callbacks=[TensorQuillCallback(sink=sink, run_id="h1-lightning"),
                                       L.callbacks.ModelCheckpoint(dirpath=str(tmp_path / "ckpt"), save_last=True)])
        trainer.fit(Module(), torch.utils.data.DataLoader(data, batch_size=8), ckpt_path=ckpt_path)

    first, second = tensorquill.MemorySink(), tensorquill.MemorySink()
    fit(2, first)
    time.sleep(0.01)
    fit(4, second, ckpt_path=str(tmp_path / "ckpt" / "last.ckpt"))
    return first.records + second.records


def accelerate_load(tmp_path, where):
    accelerate = pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    def attempt(sink, start, steps, load_at=None, save_at=None):
        torch.manual_seed(0)
        accelerator = accelerate.Accelerator(cpu=True)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.Adam(model.parameters(), 1e-2)
        sched = torch.optim.lr_scheduler.StepLR(opt, 1, 0.9)
        model, opt, sched = accelerator.prepare(model, opt, sched)
        session = tensorquill.init(model, run_id="h1-accelerate", sink=sink, heartbeat_seconds=None, start_step=start)
        watch = watch_accelerator(session, loss_name=None, data_wait=False)
        for step in range(start, start + steps):
            if step == load_at:
                accelerator.load_state(str(tmp_path / "state"))
            opt.zero_grad()
            accelerator.backward(((model(torch.randn(8, 4)) - 1) ** 2).mean())
            opt.step()
            sched.step()
            if step == save_at:
                accelerator.save_state(str(tmp_path / "state"))
        watch.close()
        session.close()
        return sink.records

    first = attempt(tensorquill.MemorySink(), 0, 12, save_at=9, load_at=(None if where == "start" else 11))
    if where == "start":
        time.sleep(0.01)
        return first + attempt(tensorquill.MemorySink(), 10, 6, load_at=10)
    return first
