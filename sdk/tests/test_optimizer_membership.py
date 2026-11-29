"""Which optimizers and parameters a session records: a replaced lead optimizer (L9), an optimizer
given the model later or holding only frozen parameters (C12, TrainCheck B1), a parameter
unfrozen after `init`, and parameters assigned after `init` or before `to_empty`.
"""

from __future__ import annotations

import json
import os
import threading
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.sink import JsonlSink


# ==== Lane X1 (wave X): L9, and C12 with TrainCheck B1 ============================================
# Written before each fix, against the branch's base. Each test says whether it fails there
# (fail-before) or guards behaviour the fix must keep (guard).
#
# - L9: the lead optimizer was the first that ever stepped, for as long as that object lived. A new
# optimizer on the same model (an LR finder's, or a rebuilt one while the old is kept) never led,
# and its steps were not counted, silently. Now an optimizer that holds parameters the lead holds
# takes the lead when it steps in a later iteration than the lead last did, `step(closure)` included.
# - C12 and TrainCheck B1, the part done here: an optimizer that holds only frozen parameters of the
# model (B1, `init` called after the freezing loops), or a model whose every parameter is frozen at
# `init`, looked like another job's optimizer, and no step was recorded. Now any of the model's
# parameters at `init`, frozen ones included, makes an optimizer this model's. Recording a
# parameter unfrozen after `init` is not done in this lane: both engines' `update_spike` would
# read the growing parameter set as a spike (the lane's hand-over note has the patch and why);
# such a parameter is still named once in a warning.


def _steps(records: list[dict]) -> list[int]:
    return [r["step"] for r in records if "step" in r]


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(8, 4)
    return x, x[:, :1] * 2


def _iterate(model: nn.Module, opt: torch.optim.Optimizer, n: int, *, set_to_none: bool = True) -> None:
    for _ in range(n):
        x, y = _batch()
        opt.zero_grad(set_to_none=set_to_none)
        (model(x) - y).pow(2).mean().backward()
        opt.step()


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))


# --- L9: a replaced lead optimizer ----------------------------------------------------------------


@pytest.mark.parametrize("set_to_none", [True, False])
def test_l9_a_rebuilt_optimizer_whose_predecessor_stays_alive_ends_steps(set_to_none):
    # fail-before: only the first optimizer's 3 steps were recorded.
    model = _model()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=4):
        first = torch.optim.SGD(model.parameters(), lr=0.1)
        _iterate(model, first, 3, set_to_none=set_to_none)
        second = torch.optim.SGD(model.parameters(), lr=0.01)  # `first` is still referenced
        _iterate(model, second, 4, set_to_none=set_to_none)
    assert _steps(sink.records) == list(range(7))
    assert [r["lr"] for r in sink.records] == [[0.1]] * 3 + [[0.01]] * 4
    assert first is not None


def test_l9_a_rebuilt_optimizer_over_a_model_whose_first_layer_is_frozen_ends_steps_from_its_first():
    # guard: the usual fine-tuning shape, both optimizers over every parameter, the first layer frozen.
    # The gradient marked at the lead's step must be one a backward writes, not a frozen parameter's
    # (with ownership judged over every parameter, B1, the mark could fall on a frozen one).
    model = _model()
    model[0].requires_grad_(False)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tensorquill.init(model, sink=sink, every=4):
            first = torch.optim.SGD(model.parameters(), lr=0.1)
            _iterate(model, first, 3)
            second = torch.optim.SGD(model.parameters(), lr=0.01)
            _iterate(model, second, 4)
    assert _steps(sink.records) == list(range(7))
    assert [r["lr"] for r in sink.records] == [[0.1]] * 3 + [[0.01]] * 4
    assert first is not None


def test_l9_an_lr_finder_then_the_real_optimizer_records_every_step_with_its_updates():
    # fail-before: the real optimizer's steps were folded into the finder's last record.
    model = _model()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=3, updates=True, weights=1):
        finder = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for i in range(5):
            for group in finder.param_groups:
                group["lr"] = 1e-4 * 10**i
            _iterate(model, finder, 1)
        real = torch.optim.AdamW(model.parameters(), lr=1e-3)
        _iterate(model, real, 6)
    records = sink.records
    assert _steps(records) == list(range(11))
    assert [r["lr"] for r in records[5:]] == [[1e-3]] * 6
    names = {name for name, _ in model.named_parameters()}
    assert all(set(r["update_rms"]) == names for r in records)
    assert finder is not None and real is not None


def test_l9_under_a_scaler_the_new_lead_gives_the_learning_rate():
    # fail-before: `scaler.update()` ended each step, but the lr was read from the old optimizer.
    model = _model()
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**8)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=4, scaler=scaler):
        first = torch.optim.SGD(model.parameters(), lr=0.1)
        second = torch.optim.SGD(model.parameters(), lr=0.01)
        for i in range(5):
            opt = first if i < 2 else second
            x, y = _batch()
            opt.zero_grad()
            scaler.scale((model(x) - y).pow(2).mean()).backward()
            scaler.step(opt)
            scaler.update()
    assert _steps(sink.records) == list(range(5))
    assert [r["lr"] for r in sink.records] == [[0.1]] * 2 + [[0.01]] * 3


def test_l9_two_optimizers_used_in_turn_by_phase_each_lead_in_their_phase():
    # fail-before: the second phase's steps were not counted.
    model = _model()
    sink = tensorquill.MemorySink()
    a = torch.optim.SGD(model.parameters(), lr=0.1)
    b = torch.optim.SGD(model.parameters(), lr=0.01)
    with tensorquill.init(model, sink=sink, every=5):
        _iterate(model, a, 2)
        _iterate(model, b, 2)
        _iterate(model, a, 2)
    assert _steps(sink.records) == list(range(6))
    assert [r["lr"] for r in sink.records] == [[0.1]] * 2 + [[0.01]] * 2 + [[0.1]] * 2


def test_l9_a_rebuilt_optimizer_stepped_with_a_closure_ends_steps_from_its_first():
    # fail-before (3 steps then). With `step(closure)` the backward runs inside the step, so whether
    # the new optimizer replaces the lead is judged again after its step.
    model = _model()
    sink = tensorquill.MemorySink()

    def run(opt: torch.optim.Optimizer, n: int) -> None:
        for _ in range(n):
            x, y = _batch()

            def closure() -> torch.Tensor:
                opt.zero_grad()
                loss = (model(x) - y).pow(2).mean()
                loss.backward()
                return loss

            opt.step(closure)

    with tensorquill.init(model, sink=sink, every=4):
        first = torch.optim.SGD(model.parameters(), lr=0.1)
        run(first, 3)
        second = torch.optim.SGD(model.parameters(), lr=0.01)
        run(second, 4)
    assert _steps(sink.records) == list(range(7))
    assert [r["lr"] for r in sink.records] == [[0.1]] * 3 + [[0.01]] * 4
    assert first is not None


def test_l9_guard_two_optimizers_on_the_same_parameters_in_one_iteration_stay_one_step():
    # guard: no backward between the two steps, so the second follows the first, as before.
    model = _model()
    a = torch.optim.SGD(model.parameters(), lr=0.1)
    b = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=3, updates=False):
        for _ in range(5):
            x, y = _batch()
            a.zero_grad()
            (model(x) - y).pow(2).mean().backward()
            a.step()
            b.step()
    assert _steps(sink.records) == list(range(5))
    assert all(r["lr"] == [0.1] for r in sink.records)


def test_l9_guard_a_follower_on_other_parameters_that_steps_more_often_never_leads():
    # guard: a critic stepped several times per generator step, the generator stepping first. They
    # share no parameter, so the critic follows, as before: one step per generator step.
    torch.manual_seed(0)
    model = nn.ModuleDict({"gen": nn.Linear(4, 4), "critic": nn.Linear(4, 1)})
    gen = torch.optim.SGD(model["gen"].parameters(), lr=0.1)
    critic = torch.optim.SGD(model["critic"].parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=4, layers=()):
        for _ in range(4):
            gen.zero_grad()
            (-model["critic"](model["gen"](torch.randn(8, 4)))).mean().backward()
            gen.step()
            for _ in range(3):
                critic.zero_grad()
                model["critic"](model["gen"](torch.randn(8, 4)).detach()).mean().backward()
                critic.step()
    assert _steps(sink.records) == list(range(4))
    assert all(r["lr"] == [0.1] for r in sink.records)


def test_l9_guard_nothing_raises_under_warnings_as_errors():
    model = _model()
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tensorquill.init(model, sink=sink, every=2, updates=True):
            first = torch.optim.AdamW(model.parameters(), lr=1e-3)
            _iterate(model, first, 2)
            second = torch.optim.AdamW(model.parameters(), lr=1e-4)
            _iterate(model, second, 3)
    assert _steps(sink.records) == list(range(5))
    assert first is not None


# --- C12 and TrainCheck B1: parameters frozen at init -----------------------------------------------


def _two_layers() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))


def _train(model: nn.Module, opt: torch.optim.Optimizer, n: int) -> None:
    for _ in range(n):
        x, y = _batch()
        opt.zero_grad()
        (model(x) - y).pow(2).mean().backward()
        opt.step()


def test_b1_an_optimizer_that_holds_only_frozen_parameters_still_ends_steps():
    # fail-before: TrainCheck B1 with `init` after the freezing loops recorded no step at all, and
    # warned only of DeepSpeed and Megatron. Only the norm layer trains; the optimizer holds the head.
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Tanh(), nn.Linear(8, 1))
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("1."))
    opt = torch.optim.SGD(model[3].parameters(), lr=0.1)  # frozen parameters only
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tensorquill.init(model, sink=sink, every=5, weights=5):
            for _ in range(20):
                x, y = _batch()
                opt.zero_grad()
                (model(x) - y).pow(2).mean().backward()
                opt.step()
    records = sink.records
    assert _steps(records) == list(range(20))
    checked = [r for r in records if "weight_norms" in r]
    assert checked and all(
        r["optimizer_ownership"] == {"state": "known", "unheld": ["1.weight", "1.bias"], "unheld_count": 2}
        for r in checked
    )
    incidents = tensorquill.build_evidence(records)["incidents"]
    stalled = [i for i in incidents if i["kind"] == "stalled_weights"]
    assert stalled, [i["kind"] for i in incidents]


def test_c12_every_parameter_frozen_at_init_then_the_head_unfrozen_records_every_step():
    # fail-before: with no trainable parameter at init no optimizer looked like this model's.
    # Also holds lane AA1's twin of this test (the same run, without the warning's assertion).
    model = _two_layers()
    model.requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tensorquill.init(model, sink=sink, every=4, weights=1):
            model[2].requires_grad_(True)
            _train(model, opt, 5)
    records = sink.records
    assert _steps(records) == list(range(5))
    # Rewritten by lane AA1 (C12): the head unfrozen after `init` is now recorded from its first
    # trainable step, and said so once.
    assert all(set(r["grad_norms"]) == {"2.weight", "2.bias"} for r in records)
    said = [str(w.message) for w in caught if "'2.weight'" in str(w.message)]
    assert len(said) == 1 and "after tensorquill.init" in said[0] and "recording" in said[0], said


def test_c12_every_parameter_frozen_at_init_and_never_unfrozen_still_records_steps():
    # fail-before: no step recorded. The optimizer holds the model's parameters, all frozen: each
    # step changes nothing, and the record says so by having no gradient and no weight to check.
    model = _two_layers()
    model.requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tensorquill.init(model, sink=sink, every=4, weights=1) as session:
            for _ in range(6):
                x, y = _batch()
                session.log({"train/loss": (model(x) - y).pow(2).mean()})
                opt.zero_grad()
                opt.step()
    records = sink.records
    assert _steps(records) == list(range(6))
    assert all(r["grad_norms"] == {} for r in records)
    assert not any("DeepSpeed" in str(w.message) for w in caught)


def test_c12_guard_nothing_raises_under_warnings_as_errors_when_a_parameter_is_unfrozen():
    model = _two_layers()
    model[0].requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tensorquill.init(model, sink=sink, every=2, weights=1, updates=True):
            _train(model, opt, 2)
            model[0].requires_grad_(True)
            _train(model, opt, 3)
    assert _steps(sink.records) == list(range(5))


# ==== Lane V1 (wave V): C12 =======================================================================
# C12: an optimizer that held none of the model's parameters at its first step, and is later given
# them with `add_param_group`, ends steps again; a parameter unfrozen after `init` is named in a
# warning instead of being left out in silence.
# Each test failed on `main` at 66b52d7 and passes with the lane's change.


def _step_records(records: list[dict]) -> list[dict]:
    return [r for r in records if "step" in r]


# --- C12: optimizer membership changes after init --------------------------------------------------


def test_an_optimizer_given_the_model_with_add_param_group_ends_steps():
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    other = nn.Parameter(torch.ones(3))  # not the model's: the optimizer starts out foreign to it
    opt = torch.optim.SGD([other], lr=0.1)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, weights=1)
    other.grad = torch.ones(3)
    opt.step()  # its first step: it holds none of the model's parameters
    opt.add_param_group({"params": list(model.parameters())})
    before = model.weight.detach().clone()
    for _ in range(3):
        opt.zero_grad()
        model(torch.ones(4, 2)).sum().backward()
        opt.step()
    session.close()
    assert not torch.equal(model.weight.detach(), before)
    assert [r["step"] for r in _step_records(sink.records)] == [0, 1, 2]


def test_a_parameter_unfrozen_after_init_is_named_in_a_warning():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    model[0].weight.requires_grad_(False)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=2, weights=1)
    model[0].weight.requires_grad_(True)  # a transfer-learning schedule unfreezes the backbone
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(4):
            opt.zero_grad()
            model(torch.ones(4, 2)).sum().backward()
            opt.step()
    session.close()
    said = [str(w.message) for w in caught if "0.weight" in str(w.message)]
    assert len(said) == 1, [str(w.message) for w in caught]
    assert "after tensorquill.init" in said[0]


# ==== Lane AA1 (wave AA), item 4 ==================================================================
# The writer's item 4 (the section's own comment below says how its tests failed before).


# =============================================================================================
# Item 2. The launch's second read never runs on, or holds up, the writer thread (decision 2).
#
# Before (on `2e2f4dc`): the writer thread made the read itself, waited for at most 5 s, before
# decoding the first block that carried an observation, so a store that hung or failed slowly
# held the writer, and `close()` waited with it. Now the read starts on a thread of its own at the
# end of the first step, and until it returns the records carry `launch: null` (unknown), never the
# launch `init` read, which the second read may replace.











# =============================================================================================
# Item 4. C12: a parameter frozen at `init` and unfrozen later is recorded from its first trainable
# step. Lane X1's patch (`lane-x1-c12-recording.patch`), applied to today's code; its tests below,
# its guard no longer an expected failure since L13 (lane Y2) made `update_spike` compare only the
# parameters both records name. Before (on the commit before this item): the unfrozen parameter was never in a record.


def _fit(model, opt, n):
    for _ in range(n):
        x, y = _batch()
        opt.zero_grad()
        (model(x) - y).pow(2).mean().backward()
        opt.step()


def _step_numbers(records):
    return [r["step"] for r in records if "step" in r]


FIRST = {"0.weight", "0.bias"}


@pytest.mark.parametrize("every", [1, 3, 50])
def test_c12_a_parameter_unfrozen_after_init_is_recorded_from_its_first_trainable_step(every):
    model = _two_layers()
    model[0].requires_grad_(False)
    sink = tensorquill.MemorySink()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tensorquill.init(model, sink=sink, every=every, weights=1, updates=True) as session:
            _fit(model, opt, 2)
            model[0].requires_grad_(True)  # a fine-tuning schedule unfreezes the first layer
            _fit(model, opt, 4)
    assert session.writer_error is None
    records = sink.records
    assert _step_numbers(records) == list(range(6))
    for r in records[:2]:
        assert not FIRST & (set(r["grad_norms"]) | set(r["weight_norms"]) | set(r["update_rms"])), r["step"]
    for r in records[2:]:
        assert FIRST <= set(r["grad_norms"]) and FIRST <= set(r["weight_norms"]), r["step"]
        assert FIRST <= set(r["update_rms"]), r["step"]
        assert all(r["grad_norms"][name] > 0 for name in FIRST)
    # Its first weight check compares with nothing; the next ones see it change.
    assert not FIRST & set(records[2]["weights_unchanged"])
    assert all(not FIRST & set(r["weights_unchanged"]) for r in records[3:])
    assert {"2.weight", "2.bias"} <= set(records[0]["grad_norms"])


def test_c12_the_warning_says_once_that_the_parameter_is_recorded_from_that_step():
    model = _two_layers()
    model[0].weight.requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tensorquill.init(model, sink=tensorquill.MemorySink(), every=2, weights=1):
            _fit(model, opt, 1)
            model[0].weight.requires_grad_(True)
            _fit(model, opt, 4)
    said = [str(w.message) for w in caught if "0.weight" in str(w.message)]
    assert len(said) == 1, said
    assert "after tensorquill.init" in said[0] and "recording" in said[0] and "from step 1" in said[0], said[0]


def test_c12_blocks_queued_before_the_parameter_was_added_are_written_with_their_own_names():
    # The writer decodes a block later, on its own thread: a block queued before the parameter was
    # added is read with the names it was made with, not the newer ones.
    model = _two_layers()
    model[0].requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    gate = threading.Event()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = tensorquill.init(model, sink=sink, every=2, weights=1)
        decode = session._decode

        def gated(*args):
            assert gate.wait(20)
            return decode(*args)

        session._decode = gated  # type: ignore[method-assign]
        _fit(model, opt, 3)  # steps 0 and 1 queued, the writer held before decoding them
        model[0].requires_grad_(True)
        _fit(model, opt, 3)
        gate.set()
        session.close()
    assert session.writer_error is None
    records = sink.records
    assert _step_numbers(records) == list(range(6))
    assert all(not FIRST & set(r["grad_norms"]) for r in records[:3])
    assert all(FIRST <= set(r["grad_norms"]) for r in records[3:])
    assert records[0]["grad_norms"]["2.weight"] > 0


def _without(records, names):
    """The records as they were written before C12: `names` in none of them, and the total gradient
    norm over the others only."""
    import copy
    import math

    out = copy.deepcopy(records)
    for r in out:
        for key in ("grad_norms", "weight_norms", "update_rms", "optimizer_ownership"):
            if isinstance(r.get(key), dict):
                r[key] = {k: v for k, v in r[key].items() if k not in names}
        if "weights_unchanged" in r:
            r["weights_unchanged"] = [k for k in r["weights_unchanged"] if k not in names]
        if r.get("grad_norms"):
            r["grad_norm"] = math.sqrt(sum(v * v for v in r["grad_norms"].values()))
    return out


def _unfreeze_run(scale):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
    with torch.no_grad():
        model[0].weight.mul_(scale)
    model[0].requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sink = tensorquill.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tensorquill.init(model, run_id="c12", sink=sink, every=10, weights=5, updates=True) as session:
            for i in range(320):
                if i == 120:
                    model[0].requires_grad_(True)
                x, y = _batch()
                opt.zero_grad()
                loss = (model(x) - y).pow(2).mean()
                session.log({"train/loss": loss})
                loss.backward()
                opt.step()
    return sink.records


def _kinds(incidents):
    return sorted((i["kind"], i["step"]) for i in incidents)


@pytest.mark.parametrize("scale", [1.0, 30.0])  # 30: the unfrozen layer then carries most of the gradient
def test_c12_a_parameter_that_appears_mid_run_adds_no_incident_in_python(scale):
    records = _unfreeze_run(scale)
    assert FIRST <= set(records[120]["grad_norms"]) and not FIRST & set(records[119]["grad_norms"])
    now = tensorquill.build_evidence(records)
    before = tensorquill.build_evidence(_without(records, FIRST))
    assert _kinds(now["incidents"]) == _kinds(before["incidents"])
    assert not any(i["kind"] in {"grad_spike", "update_spike", "stalled_weights"} for i in now["incidents"])


def _server_binary():
    path = os.environ.get("TENSORQUILL_SERVER_BIN")
    if path and Path(path).exists():
        return path
    built = Path(__file__).resolve().parents[2] / "server" / "target" / "debug" / "tensorquill-server"
    return str(built) if built.exists() else None


@pytest.mark.skipif(_server_binary() is None, reason="tensorquill-server is not built")
@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_c12_a_parameter_that_appears_mid_run_adds_no_incident_in_rust(scale):
    pytest.importorskip("pyarrow")
    from tensorquill.server_detect import server_report

    records = _unfreeze_run(scale)
    assert FIRST <= set(records[120]["grad_norms"]) and not FIRST & set(records[119]["grad_norms"])
    now = server_report(records, binary=_server_binary())
    before = server_report(_without(records, FIRST), binary=_server_binary())
    assert _kinds(now["incidents"]) == _kinds(before["incidents"])
    assert not any(i["kind"] in {"grad_spike", "update_spike", "stalled_weights"} for i in now["incidents"])


# =============================================================================================
# Item 5. L19: a declared `top_k` above `n_experts` refuses the router on the `indices=` path and on
# the routing-map path too, with C06's reason, as it already did on the default integer path and on
# the top-k-of-logits path. Before (on the commit before this item): both were counted, with `moe_top_k` 12.





# ==== Lane AF-B (wave AF): SDK-01 =================================================================
# SDK-01: in the router-only mode a parameter frozen at `init` and unfrozen later is not
# recorded, also by a hand `record_grads()`: a stated limit, pinned here.


class _Moe(nn.Module):
    """A small model with a router, a BatchNorm and a Dropout: modes, statistics and the RNG."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(6, 8)
        self.norm = nn.BatchNorm1d(8)
        self.drop = nn.Dropout(0.3)
        self.router = nn.Linear(8, 4)
        self.experts = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))
        self.out = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.relu(self.norm(self.inp(x))))
        choice = self.router(h).argmax(-1)
        mixed = torch.stack([e(h) for e in self.experts], 1)
        h = mixed[torch.arange(h.shape[0]), choice]
        return self.out(h)


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---- SDK-01: the router-only mode and a parameter unfrozen later ------------------------------


def test_sdk01_router_only_records_no_parameter_unfrozen_after_init(tmp_path):
    """A stated limit, not a fault: the router-only mode never adds a parameter frozen at `init`,
    also when `record_grads()` is called by hand; the parameters trainable at `init` are recorded."""
    path = tmp_path / "frozen.jsonl"
    torch.manual_seed(0)
    model = _Moe()
    model.out.weight.requires_grad_(False)
    model.out.bias.requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, run_id="frozen", every=2, sink=JsonlSink(path), heartbeat_seconds=None,
                               routers={"router": tensorquill.Router(4, top_k=1)}, auto_step=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i in range(4):
            if i == 2:
                model.out.weight.requires_grad_(True)
                model.out.bias.requires_grad_(True)
            opt.zero_grad()
            model(torch.randn(8, 6)).sum().backward()
            session.record_grads()
            opt.step()
            session.step()
        session.close()
    records = _records(path)
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    for record in records:
        names = set(record.get("grad_norms", {}))
        assert "inp.weight" in names
        assert not names & {"out.weight", "out.bias"}
    assert not any("unfrozen" in str(w.message) or "frozen when" in str(w.message) for w in caught)


# ---- Wave AG, AUD-1: a model trained in eval mode with reentrant checkpointing ---------------



# ==== Lane AD3 (wave AD), item 5 ==================================================================
# A session made before `to_empty` says why it counts no step at the first step. Every test here
# failed on `eb5a71b` and passes with the lane's change.


# --- Router counting in proportion to the assignments ----------------------------------------------



# --- Item 5: a session made before to_empty ---------------------------------------------------------


def test_a_session_made_before_to_empty_says_why_at_the_first_step():
    # `to_empty` replaces the meta parameters with new objects; the optimizer, made after, steps those,
    # so the session counts no step. Before, the first word was a warning after ten steps naming
    # DeepSpeed and Megatron; now the first step says the parameters were replaced.
    with torch.device("meta"):
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=2, weights=1)
    model.to_empty(device="cpu")
    for p in model.parameters():
        nn.init.normal_(p, std=0.1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.warns(RuntimeWarning, match="replaced the ones it had when tensorquill.init ran") as caught:
        model(torch.randn(3, 4)).pow(2).mean().backward()
        opt.step()
    assert sum("TensorQuill" in str(w.message) for w in caught) == 1
    for _ in range(11):  # no second warning, and the old one with another cause is not given
        model(torch.randn(3, 4)).pow(2).mean().backward()
        opt.step()
    session.close()
    assert sink.records == []  # nothing is written for the old parameters, no zero among it


def test_an_optimizer_of_parameters_assigned_after_init_is_warned_of_once_and_the_lead_still_records():
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=2)
    main = torch.optim.SGD(model[0].parameters(), lr=0.1)
    model[2] = nn.Linear(4, 1)  # a head assigned after init, stepped by an optimizer of its own
    head = torch.optim.SGD(model[2].parameters(), lr=0.1)
    with pytest.warns(RuntimeWarning, match="replaced the ones it had"):
        model(torch.randn(3, 4)).pow(2).mean().backward()
        head.step()  # before the main optimizer has ever stepped
    main.step()
    for _ in range(2):
        model(torch.randn(3, 4)).pow(2).mean().backward()
        main.step()
        head.step()
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1, 2]


# --- Item 7 (contract part 7): `layers_not_read` and `moe_source` on the record ---------------------



