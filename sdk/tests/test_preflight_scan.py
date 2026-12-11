"""`tensorquill.preflight.scan`: the pre-flight report over checks the SDK already makes (Dec 11, 2026).

Each finding is `{"check", "class", "status", "why", "names"}`. Only a trainable parameter no optimizer holds is an
invariant; the rest are observations with their context. What cannot be told before a step reads not_checked, never
ok. The scan registers no hook, runs no forward pass, changes nothing on the model or the optimizers, starts no
thread, writes no file and never raises, also under warnings as errors.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_options
from tensorquill.capture_routers import Router
from tensorquill.preflight import scan
from tensorquill.sink import MemorySink

KEYS = {"check", "class", "status", "why", "names"}


def _by_check(findings):
    out = {}
    for finding in findings:
        assert set(finding) == KEYS
        assert finding["class"] in ("invariant", "observation")
        assert finding["status"] in ("ok", "found", "not_checked")
        out.setdefault(finding["check"], []).append(finding)
    return out


def _one(findings, check):
    [found] = _by_check(findings)[check]
    return found


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))


def test_a_trainable_parameter_no_optimizer_holds_is_the_invariant_found():
    model = _model()
    optimizer = torch.optim.SGD(model[0].parameters(), lr=0.1)
    found = _one(scan(model, [optimizer]), "optimizer_ownership")
    assert found["class"] == "invariant" and found["status"] == "found"
    assert found["names"] == ["2.weight", "2.bias"]


def test_every_trainable_parameter_held_reads_ok_and_a_frozen_one_is_not_asked_for():
    model = _model()
    model[2].bias.requires_grad_(False)
    optimizer = torch.optim.Adam([model[0].weight, model[0].bias, model[2].weight])
    findings = scan(model, optimizer)
    assert _one(findings, "optimizer_ownership")["status"] == "ok"
    assert _one(findings, "optimizer_holds_model_parameters")["status"] == "ok"
    assert _one(findings, "optimizer_holds_other_tensors")["status"] == "ok"


def test_the_invariant_names_what_a_session_names_after_its_first_step():
    model = _model()
    optimizer = torch.optim.SGD(model[0].parameters(), lr=0.1)
    scanned = _one(scan(model, [optimizer]), "optimizer_ownership")["names"]
    session = tensorquill.init(model, run_id="scan", sink=MemorySink(), heartbeat_seconds=None)
    try:
        model(torch.randn(3, 4)).sum().backward()
        optimizer.step()
        assert session._optimizer_ownership() == {"state": "known", "unheld": scanned, "unheld_count": 2}
    finally:
        session.close()


def test_with_no_optimizer_ownership_is_not_checked_never_ok():
    findings = scan(_model())
    for check in ("optimizer_ownership", "optimizer_holds_model_parameters", "optimizer_holds_other_tensors"):
        found = _one(findings, check)
        assert found["status"] == "not_checked" and "no optimizer was given" in found["why"]


def test_an_optimizer_of_other_parameters_is_an_observation_and_ownership_is_not_checked():
    model = _model()
    other = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=0.1)
    findings = scan(model, [other, SimpleNamespace(param_groups="no")])
    held = _one(findings, "optimizer_holds_model_parameters")
    assert held["class"] == "observation" and held["status"] == "found"
    assert held["names"] == ["optimizers[0] (SGD)", "optimizers[1] (SimpleNamespace)"]
    assert _one(findings, "optimizer_ownership")["status"] == "not_checked"


def test_an_optimizer_that_also_holds_master_copies_makes_ownership_unknown_with_the_sessions_reason():
    model = _model()
    copies = [p.detach().clone().float() for p in model[2].parameters()]
    optimizer = torch.optim.SGD([*model[0].parameters(), *copies], lr=0.1)
    findings = scan(model, [optimizer])
    assert _one(findings, "optimizer_holds_other_tensors")["status"] == "found"
    ownership = _one(findings, "optimizer_ownership")
    unknown = capture_options._ownership([optimizer], {id(p) for p in model.parameters()}, [], [], True)
    assert ownership["status"] == "not_checked" and ownership["why"] == unknown["reason"]


def test_sharding_as_the_capture_reads_it_is_an_observation():
    model = _model()
    assert _one(scan(model), "sharding")["status"] == "ok"
    model[0]._is_fsdp_managed_module = True
    found = _one(scan(model), "sharding")
    assert found["class"] == "observation" and found["status"] == "found" and "FSDP1" in found["why"]

    megatron = _model()
    megatron.ddp_config = SimpleNamespace(use_distributed_optimizer=True)
    assert "ddp_config" in _one(scan(megatron), "sharding")["why"]

    sharded = _model()
    shards = [p.detach().view(-1)[:2] for p in sharded.parameters()]
    found = _one(scan(sharded, [torch.optim.SGD(shards, lr=0.1)]), "sharding")
    assert found["status"] == "found" and "shards" in found["why"]


def test_a_parameter_on_meta_and_one_on_mps_are_observations():
    with torch.device("meta"):
        model = _model()
    found = _one(scan(model), "parameters_on_meta")
    assert found["status"] == "found" and found["names"] == ["0.weight", "0.bias", "2.weight", "2.bias"]
    if torch.backends.mps.is_available():
        found = _one(scan(_model().to("mps")), "weights_compared_exactly")
        assert found["status"] == "found" and found["names"] == ["mps:0"]
    assert _one(scan(_model()), "weights_compared_exactly")["status"] == "ok"


def test_routers_as_init_judges_them_before_any_hook():
    model = _model()
    findings = _by_check(scan(model, routers={"0": 4, "missing": 2, "2": Router(2, top_k=0)}))
    refused = [f for f in findings["router_readable"] if f["status"] == "found"]
    assert refused[0]["names"] == ["missing", "2"]
    assert "no module of the model is named 'missing'" in refused[0]["why"]
    assert "top_k must be an integer of 1 or more" in refused[0]["why"]
    named = [f for f in findings["router_readable"] if f["status"] == "not_checked"]
    assert named[0]["names"] == ["0"] and "first forward" in named[0]["why"]
    assert not [f for f in findings["router_readable"] if f["status"] == "ok"]

    by_function = _by_check(scan(model, routers={"0": Router(4, 2, indices=lambda out: out)}))
    [entropy] = by_function["router_token_entropy"]
    assert entropy["status"] == "found" and entropy["names"] == ["0"]


def test_auto_routers_on_a_class_the_registry_does_not_know_are_refused_by_the_class():
    found = _one(scan(_model(), routers="auto"), "router_readable")
    assert found["status"] == "found" and found["names"] == ["torch.nn.modules.container.Sequential"]


def test_no_routers_given_adds_no_router_finding():
    assert "router_readable" not in _by_check(scan(_model()))


def test_numerical_settings_are_reported_with_what_they_promise():
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
              torch.backends.cudnn.benchmark)
    try:
        torch.use_deterministic_algorithms(False)
        found = _one(scan(_model()), "numerical_settings")
        assert found["class"] == "observation" and found["status"] == "found"
        assert "torch.are_deterministic_algorithms_enabled()=False" in found["names"]
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        assert _one(scan(_model()), "numerical_settings")["status"] == "ok"
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cudnn.benchmark = before[2]


def _hooks(model, optimizers):
    from torch.optim import optimizer as optim_module

    names = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks", "_state_dict_hooks",
             "_load_state_dict_pre_hooks")
    counts = [len(getattr(m, n, {}) or {}) for m in model.modules() for n in names]
    counts += [len(p._backward_hooks or {}) if getattr(p, "_backward_hooks", None) else 0 for p in model.parameters()]
    counts += [len(optim_module._global_optimizer_pre_hooks), len(optim_module._global_optimizer_post_hooks)]
    counts += [len(o._optimizer_step_pre_hooks) + len(o._optimizer_step_post_hooks) for o in optimizers]
    counts += [len(torch.nn.modules.module._global_forward_hooks), len(torch.nn.modules.module._global_forward_pre_hooks)]
    return counts


def _digest(model, optimizers):
    buffer = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizers": [o.state_dict() for o in optimizers]}, buffer)
    flags = [(p.requires_grad, p.grad is None) for p in model.parameters()] + [m.training for m in model.modules()]
    return hashlib.sha256(buffer.getvalue()).hexdigest(), flags


@pytest.mark.parametrize("wrap", ["plain", "compiled"])
def test_scan_changes_nothing_and_raises_nothing_under_warnings_as_errors(tmp_path, monkeypatch, wrap):
    monkeypatch.chdir(tmp_path)
    model = _model()
    optimizer = torch.optim.Adam(model[0].parameters())
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    given = torch.compile(model) if wrap == "compiled" else model
    threads = {thread.ident for thread in threading.enumerate()}
    before = (_hooks(model, [optimizer]), _digest(model, [optimizer]), torch.get_rng_state().clone(),
              torch.get_num_threads())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        findings = scan(given, [optimizer], routers={"0": 4})
    after = (_hooks(model, [optimizer]), _digest(model, [optimizer]), torch.get_rng_state(),
             torch.get_num_threads())
    assert before[0] == after[0] and before[1] == after[1] and torch.equal(before[2], after[2])
    assert before[3] == after[3]
    assert {thread.ident for thread in threading.enumerate()} <= threads
    assert os.listdir(tmp_path) == []
    assert _one(findings, "optimizer_ownership")["names"] == ["2.weight", "2.bias"]
    assert _one(findings, "init_before_compile")["status"] == ("found" if wrap == "compiled" else "ok")


def test_scan_reads_a_model_wrapped_by_ddp(tmp_path):
    import torch.distributed as dist

    if not dist.is_available():
        pytest.skip("this PyTorch has no torch.distributed")
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    try:
        model = nn.parallel.DistributedDataParallel(_model())
        optimizer = torch.optim.SGD(model.module[0].parameters(), lr=0.1)
        findings = scan(model, [optimizer], routers={"module.0": 4})
        assert _one(findings, "optimizer_ownership")["names"] == ["module.2.weight", "module.2.bias"]
        assert _one(findings, "sharding")["status"] == "ok"
        assert [f["status"] for f in _by_check(findings)["router_readable"]] == ["not_checked"]
    finally:
        dist.destroy_process_group()


def test_scan_never_raises():
    class Broken(nn.Module):
        def named_parameters(self, *args, **kwargs):
            raise RuntimeError("no parameters today")

    assert scan(Broken()) == [{"check": "model", "class": "observation", "status": "not_checked",
                               "why": "reading it raised RuntimeError: no parameters today", "names": []}]
    assert scan("not a model")[0]["status"] == "not_checked"

    class Groups:
        @property
        def param_groups(self):
            raise RuntimeError("groups gone")

    findings = scan(_model(), [Groups()], routers=object())
    assert all(f["status"] in ("ok", "found", "not_checked") for f in findings)
