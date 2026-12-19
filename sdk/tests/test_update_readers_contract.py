"""The update readers (Dec 14, 2026): what an opt-in reader of the update size (`update_rms`) for an optimizer other
than Adam and AdamW must do, one fault at a time (a reader that raises; a value of the wrong shape, device or dtype,
that requires grad, that is not finite or is below 0, or that is the stale buffer of an earlier step; a tensor that is
not the optimizer's parameter; a parameter left out; a step that raised, a scaler skip, a closure, accumulated
gradients, two optimizers, a follower, a resume, close, two sessions, a compiled model, the manual path, precedence
and a genuine zero), and the parity that holds the records of a run given no reader.

The parity tests and the tests of `capture_updates`'s pure parts passed from the start. Each test of a row that needs the
session wired to a reader was marked `xfail(strict=True)` with its row until items 4 and 5 built it, and asserts the
new behaviour (a value recorded, a reason said); since then every row's test passes, and none is marked.
"""

from __future__ import annotations

import math
import weakref

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill import capture_updates as cu

NAMES = ["0.weight", "0.bias", "2.weight", "2.bias"]


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))


class Plain(torch.optim.Optimizer):
    """Gradient descent with a step of its own, so neither Adam's reading nor any other applies: the direction is the
    gradient, and a parameter without one is left alone."""

    def __init__(self, params, lr=0.1):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])
        return loss


def grad_rms(optimizer) -> dict:
    """Plain's update size for each parameter it moved, read after the step (its step leaves the gradient as it was)."""
    return {p: p.grad.float().norm() * (group["lr"] / math.sqrt(p.numel()))
            for group in optimizer.param_groups for p in group["params"] if p.grad is not None}


class Provided(Plain):
    """Plain, declaring its reader by `tensorquill_updates()`."""

    calls = 0

    def tensorquill_updates(self):
        type(self).calls += 1
        return grad_rms(self)


class Buffered(Plain):
    """Writes each parameter's update size into a 0-d buffer of its own during the step and gives the buffers, as an
    optimizer whose direction is gone after its step must; on the steps in `unwritten` it writes none."""

    def __init__(self, params, lr=0.1, unwritten=()):
        super().__init__(params, lr)
        self.unwritten, self.count = set(unwritten), 0

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                buffer = self.state[p].setdefault("tq_rms", torch.zeros((), device=p.device))
                if self.count not in self.unwritten:
                    buffer.copy_(p.grad.float().norm() * (group["lr"] / math.sqrt(p.numel())))
                p.add_(p.grad, alpha=-group["lr"])
        self.count += 1

    def tensorquill_updates(self):
        return {p: self.state[p]["tq_rms"] for group in self.param_groups for p in group["params"]
                if "tq_rms" in self.state[p]}


def _run(make, steps=3, readers=None, **init):
    """`steps` steps of `make(model)` on the toy, with update sizes on; `readers(optimizer)` gives `update_readers`."""
    model = _model()
    opt = make(model)
    sink = tensorquill.MemorySink()
    extra = {} if readers is None else {"update_readers": readers(opt)}
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), **init, **extra):
        for _ in range(steps):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            opt.step()
    return sink.records, model, opt


def _said(records) -> dict:
    out: dict = {}
    for record in records:
        out.update(record.get("update_not_read", {}))
    return out


def _applied(before, model, lr) -> dict:
    return {name: ((before[name] - p.detach()).norm() / math.sqrt(p.numel())).item()
            for name, p in model.named_parameters()}


ADAM, ADAMW = torch.optim.Adam, torch.optim.AdamW
PATHS = {
    "adam, single tensor": lambda p: ADAM(p, lr=1e-2, foreach=False),
    "adam, foreach": lambda p: ADAM(p, lr=1e-2, foreach=True),
    "adam, fused": lambda p: ADAM(p, lr=1e-2, fused=True),
    "adam, amsgrad": lambda p: ADAM(p, lr=1e-2, amsgrad=True, foreach=False),
    "adamw, single tensor": lambda p: ADAMW(p, lr=1e-2, weight_decay=0.1, foreach=False),
    "adamw, foreach": lambda p: ADAMW(p, lr=1e-2, weight_decay=0.1, foreach=True),
    "adamw, fused": lambda p: ADAMW(p, lr=1e-2, weight_decay=0.1, fused=True),
    "adamw, amsgrad fused": lambda p: ADAMW(p, lr=1e-2, weight_decay=0.1, fused=True, amsgrad=True),
    "adamw, a tensor learning rate": lambda p: ADAMW(p, lr=torch.tensor(1e-2), weight_decay=0.0, foreach=False),
    "adamw, two groups": lambda p: ADAMW([{"params": p[:2], "lr": 3e-3}, {"params": p[2:]}], lr=1e-2),
}


@torch.no_grad()
def _reference_71589701(optimizer, names: dict) -> dict:
    """The CPU branch of `Session._read_updates` as it stands at 71589701, op for op, and the float32 the ring keeps
    (`.to(float32).abs_()`): the number every Adam record has held. A refactor that changes one operation's order
    changes a last bit and fails the test."""
    out = {}
    for group in optimizer.param_groups:
        lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
        second = "max_exp_avg_sq" if group.get("amsgrad") else "exp_avg_sq"
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state or param.grad is None:
                continue
            first, moment = state["exp_avg"], state[second]
            if first.dtype in (torch.float16, torch.bfloat16):
                first, moment = first.float(), moment.float()
            update = torch.sqrt(moment)
            count = max(float(state["step"]), 1.0)
            root, first_correction = math.sqrt(1 - beta2 ** count), 1 / (1 - beta1 ** count)
            update.add_(eps * root)
            torch.div(first, update, out=update)
            rms = torch.linalg.vector_norm(update) * (lr * (root * first_correction / math.sqrt(update.numel())))
            out[names[id(param)]] = torch.stack([rms.reshape(())]).to(torch.float32).abs_().tolist()[0]
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("path", PATHS)
def test_adams_update_rms_is_bit_for_bit_the_reference_of_71589701(path, dtype):
    model = _model().to(dtype)
    opt = PATHS[path](list(model.parameters()))
    names = {id(p): name for name, p in model.named_parameters()}
    sink = tensorquill.MemorySink()
    expected = []
    with tensorquill.init(model, sink=sink, every=2, updates=True, weights=False, layers=()):
        for _ in range(5):
            opt.zero_grad()
            model(torch.randn(8, 4, dtype=dtype)).float().pow(2).mean().backward()
            opt.step()
            expected.append(_reference_71589701(opt, names))
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3, 4]
    assert [r["update_rms"] for r in sink.records] == expected



def _device_for_parity():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return None


@torch.no_grad()
def _reference_on_device_71589701(optimizer, names: dict) -> dict:
    """The device branch of `Session._read_updates` as it stands at 71589701 (a step count, or a rate, held as a tensor on
    the device: fused and capturable Adam), op for op, with the float32 the ring keeps."""
    out = {}
    for group in optimizer.param_groups:
        lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
        second = "max_exp_avg_sq" if group.get("amsgrad") else "exp_avg_sq"
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state or param.grad is None:
                continue
            first, moment = state["exp_avg"], state[second]
            update = torch.sqrt(moment)
            steps = state["step"].clamp(min=1)
            if steps.device.type != "mps":
                steps = steps.double()
            update.div_(((1 - beta2**steps) ** 0.5).to(update.dtype)).add_(eps)
            torch.div(first, update, out=update)
            norm = torch.linalg.vector_norm(update)
            rms = norm * torch.as_tensor(lr / (1 - beta1**steps)).to(norm.dtype) / math.sqrt(update.numel())
            out[names[id(param)]] = torch.stack([rms.reshape(())]).to(torch.float32).abs_().cpu().tolist()[0]
    return out


DEVICE_PATHS = {
    "adamw, fused": lambda p: ADAMW(p, lr=1e-2, weight_decay=0.1, fused=True),
    "adam, capturable": lambda p: ADAM(p, lr=1e-2, capturable=True, foreach=False),
    "adamw, capturable amsgrad": lambda p: ADAMW(p, lr=1e-2, capturable=True, amsgrad=True, foreach=False),
}


@pytest.mark.skipif(_device_for_parity() is None, reason="the device branch needs CUDA or MPS")
@pytest.mark.parametrize("path", DEVICE_PATHS)
def test_adams_update_rms_on_a_device_is_the_reference_of_71589701(path):
    """The device branch of Adam's reading, which the CPU test above does not reach, against its frozen copy within
    1e-6 of itself (the same operations on the same device; the tolerance only allows for a kernel that orders a
    reduction differently between two calls). Runs on CUDA, else on Apple MPS; an MPS pass is not GPU evidence."""
    device = _device_for_parity()
    model = _model().to(device)
    try:
        opt = DEVICE_PATHS[path](list(model.parameters()))
        opt.zero_grad()
        model(torch.randn(8, 4, device=device)).pow(2).mean().backward()
        opt.step()
    except (RuntimeError, NotImplementedError, AssertionError) as error:
        pytest.skip(f"{path} does not run on {device} in this PyTorch: {type(error).__name__}")
    model = _model().to(device)
    opt = DEVICE_PATHS[path](list(model.parameters()))
    names = {id(p): name for name, p in model.named_parameters()}
    sink = tensorquill.MemorySink()
    expected = []
    with tensorquill.init(model, sink=sink, every=2, updates=True, weights=False, layers=()):
        for _ in range(4):
            opt.zero_grad()
            model(torch.randn(8, 4, device=device)).pow(2).mean().backward()
            opt.step()
            assert isinstance(next(iter(opt.state.values()))["step"], torch.Tensor)
            assert next(iter(opt.state.values()))["step"].device.type == device
            expected.append(_reference_on_device_71589701(opt, names))
    assert [list(r["update_rms"]) for r in sink.records] == [NAMES] * 4
    for record, sizes in zip(sink.records, expected):
        assert record["update_rms"] == pytest.approx(sizes, rel=1e-6)


class _OwnStep(torch.optim.AdamW):
    def step(self, closure=None):
        return super().step(closure)


class _OwnGroup(torch.optim.Adam):
    def _init_group(self, *args, **kwargs):
        return super()._init_group(*args, **kwargs)


NOT_ADAM = "{} is not Adam or AdamW: the update size is worked out from the two moments Adam keeps (exp_avg and exp_avg_sq), which this optimizer does not have"
CHANGES = "{} changes Adam's step, so its update is not known to be Adam's"
UNREAD = {
    "SGD": (lambda p: torch.optim.SGD(p, lr=0.1), NOT_ADAM),
    "RMSprop": (lambda p: torch.optim.RMSprop(p, lr=0.01), NOT_ADAM),
    "Adagrad": (lambda p: torch.optim.Adagrad(p, lr=0.01), NOT_ADAM),
    "Plain": (lambda p: Plain(p), NOT_ADAM),
    "_OwnStep": (lambda p: _OwnStep(p, lr=0.01), CHANGES),
    "_OwnGroup": (lambda p: _OwnGroup(p, lr=0.01), CHANGES),
}


@pytest.mark.parametrize("name", UNREAD)
def test_the_reason_for_an_optimizer_with_no_reader_is_word_for_word(name):
    make, sentence = UNREAD[name]
    records, _, opt = _run(lambda m: make(m.parameters()))
    assert capture._not_adam(opt) == sentence.format(name)
    assert cu.resolve(opt) == cu.Resolved(None, None, sentence.format(name))
    assert [r.get("update_not_read") for r in records] == [{name: sentence.format(name)}, None, None]
    assert all("update_rms" not in r for r in records)


class Watched(Plain):
    """Plain, counting every lookup of `tensorquill_updates`, called or not."""

    looked = 0

    @property
    def tensorquill_updates(self):
        type(self).looked += 1
        return lambda: grad_rms(self)


def test_with_updates_off_no_reader_method_is_looked_up_and_nothing_is_allocated():
    Watched.looked = 0
    model = _model()
    opt = Watched(model.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full")
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
    session.close()
    assert Watched.looked == 0
    assert session._update.numel() == 0 and session._ring_update.numel() == 0
    assert all("update_rms" not in r and "update_not_read" not in r for r in sink.records)


def _quiet(count, start=0, **extra):
    return [{"schema_version": 1, "run_id": "words", "rank": 0, "attempt": 1, "step": at, "ts": float(at),
             "grad_norm": 1.0, "update_rms": {"w": 0.010 + 0.001 * (at % 2)}, **extra} for at in range(start, start + count)]


def test_the_coverage_words_read_as_the_contract_says():
    """Disabled, warming up, missing and skipped, each on the fields that exist."""
    needs = tensorquill.build_evidence(_quiet(1))["kind_checks"]["update_spike"]["records_needed"]

    disabled = tensorquill.build_evidence([{k: v for k, v in r.items() if k != "update_rms"} for r in _quiet(5)])
    check = disabled["kind_checks"]["update_spike"]
    assert (check["value"], check["records"]) == ("not_configured", 0)
    assert not [n for n in disabled.get("not_checked", []) if n["check"] == "update_size"]

    warming = tensorquill.build_evidence(_quiet(needs - 1))["kind_checks"]["update_spike"]
    assert (warming["value"], warming["records"], warming["enough_history"]) == ("checked", needs - 1, False)

    records, _, _ = _run(lambda m: torch.optim.SGD(m.parameters(), lr=0.1))
    missing = tensorquill.build_evidence(records)["kind_checks"]["update_spike"]
    assert (missing["value"], missing["check"], missing["records"]) == ("unavailable", "update_size", 0)

    model = _model()
    adam = ADAMW([model[0].weight, model[0].bias], lr=1e-2)
    sgd = torch.optim.SGD([model[2].weight, model[2].bias], lr=0.1)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=()):
        for _ in range(3):
            adam.zero_grad(); sgd.zero_grad()
            model(torch.randn(8, 4)).sum().backward()
            adam.step(); sgd.step()
    mixed = tensorquill.build_evidence(sink.records)["kind_checks"]["update_spike"]
    assert (mixed["value"], mixed["check"], mixed["records"]) == ("unavailable", "update_size", 3)

    rows = _quiet(4)
    rows[2]["step_skipped"] = True
    skipped = tensorquill.build_evidence(rows)["kind_checks"]["update_spike"]
    assert (skipped["value"], skipped["records"]) == ("checked", 3)


def test_a_mixed_run_reports_a_spike_on_its_measured_parameters_and_reads_unavailable():
    """Some parameters measured and an optimizer named under update_not_read: the spike on a measured parameter is
    reported, and the kind reads unavailable with records above 0."""
    needs = tensorquill.build_evidence(_quiet(1))["kind_checks"]["update_spike"]["records_needed"]
    rows = _quiet(needs)
    rows[0]["update_not_read"] = {"Plain": "Plain is not Adam or AdamW"}
    rows.append({**rows[-1], "step": needs, "ts": float(needs), "update_rms": {"w": 0.5}})
    evidence = tensorquill.build_evidence(rows)
    spikes = [i for i in evidence["incidents"] if i["kind"] == "update_spike"]
    assert [(s["step"], s["parameters"][0]["name"]) for s in spikes] == [(needs, "w")]
    check = evidence["kind_checks"]["update_spike"]
    assert (check["value"], check["check"], check["records"]) == ("unavailable", "update_size", needs + 1)


def _reader(optimizer):
    return {}


class _A(Plain):
    pass


class _B(Plain):
    pass


class _AB(_A, _B):
    pass


class _ASteps(_A):
    @torch.no_grad()
    def step(self, closure=None):
        return super().step(closure)


def test_resolve_orders_instance_type_method_builtin():
    params = [nn.Parameter(torch.zeros(2))]
    by_instance, by_type, by_base = (lambda o: {}), (lambda o: {}), (lambda o: {})
    provided = Provided(params)
    table = cu.check_readers({provided: by_instance, Provided: by_type, Plain: by_base}, True)
    assert cu.resolve(provided, table) == cu.Resolved(cu.EXPLICIT, by_instance, None)
    other = Provided(params)
    assert cu.resolve(other, table) == cu.Resolved(cu.EXPLICIT, by_type, None)
    assert cu.resolve(other, cu.check_readers({Plain: by_base}, True)) == cu.Resolved(cu.EXPLICIT, by_base, None)
    found = cu.resolve(other)
    assert (found.source, found.reader.__func__) == (cu.PROVIDER, Provided.tensorquill_updates)
    adam = ADAMW(params)
    assert cu.resolve(adam) == cu.Resolved(cu.BUILTIN, None, None)
    assert cu.resolve(adam, cu.check_readers({ADAMW: by_type}, True)) == cu.Resolved(cu.EXPLICIT, by_type, None)
    assert cu.resolve(torch.optim.SGD(params, lr=0.1)).source is None


def test_resolve_calls_two_unrelated_registered_types_ambiguous():
    params = [nn.Parameter(torch.zeros(2))]
    table = cu.check_readers({_A: _reader, _B: _reader}, True)
    found = cu.resolve(_AB(params), table)
    assert found.source is None and found.why == (
        "_AB is an instance of _A, _B, each given a reader in update_readers and none a subclass of the others: give a "
        "reader for _AB itself")
    assert cu.resolve(_A(params), table).source == cu.EXPLICIT
    nested = cu.check_readers({_A: _reader, Plain: _reader}, True)
    assert cu.resolve(_A(params), nested) == cu.Resolved(cu.EXPLICIT, _reader, None)


def test_resolve_refuses_a_type_reader_for_a_subclass_that_changes_the_step():
    params = [nn.Parameter(torch.zeros(2))]
    found = cu.resolve(_ASteps(params), cu.check_readers({_A: _reader}, True))
    assert found == cu.Resolved(None, None, "_ASteps changes the step of _A, whose reader was given: give a reader for _ASteps itself")
    assert cu.resolve(_ASteps(params), cu.check_readers({_ASteps: _reader}, True)).source == cu.EXPLICIT

    class Stepping(Provided):
        @torch.no_grad()
        def step(self, closure=None):
            return super().step(closure)

    assert cu.resolve(Stepping(params)).why == (
        "Stepping changes the step of Provided, whose reader was given: give a reader for Stepping itself")


@pytest.mark.parametrize("readers, updates, words", [
    ([(_A, _reader)], True,
     "update_readers must be a mapping of optimizers or optimizer types to readers, not a list"),
    ({"SGD": _reader}, True, "update_readers keys must be torch.optim.Optimizer instances or subclasses"),
    ({nn.Linear: _reader}, True, "update_readers keys must be torch.optim.Optimizer instances or subclasses"),
    ({_A: 3}, True,
     "update_readers: the reader for _A is not a reader: a int is neither callable nor has a callable after()"),
    ({_A: type("Half", (cu.UpdateReader,), {"reads_before_step": True, "before": None})()}, True,
     "update_readers: the reader for _A is not a reader: reads_before_step is true and it has no callable before()"),
    ({_A: _reader}, False, "update_readers= reads update sizes, which updates=True turns on: pass updates=True"),
], ids=["not-a-mapping", "a-class-name", "not-an-optimizer-type", "not-a-reader", "before-missing", "updates-off"])
def test_check_readers_refuses(readers, updates, words):
    with pytest.raises(ValueError, match=words.replace("(", r"\(").replace(")", r"\)")):
        cu.check_readers(readers, updates)


def test_check_readers_takes_none_and_an_empty_mapping_with_updates_off():
    for given in (None, {}):
        table = cu.check_readers(given, False)
        assert len(table.instances) == 0 and table.types == ()


@pytest.mark.parametrize("value, key", [
    (0.5, "not_plain"),
    (torch.tensor([0.5]), "shape"),
    (torch.zeros(3, 2), "shape"),
    (torch.tensor(1), "dtype"),
    (torch.tensor(True), "dtype"),
    (torch.tensor(1 + 1j), "dtype"),
    (torch.tensor(0.5, requires_grad=True), "requires_grad"),
    (torch.tensor(0.5, device="meta"), "device"),
    (nn.Parameter(torch.tensor(0.5), requires_grad=False), "not_plain"),
], ids=["a-float", "one-element", "matrix", "integer", "bool", "complex", "requires-grad", "meta", "a-subclass"])
def test_value_refusal_names_each_fault(value, key):
    refused = cu.value_refusal(value, torch.zeros(3, 2))
    assert refused is not None and refused[0] == key
    assert cu.REASONS[key].format(name="w", **refused[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_value_refusal_takes_a_detached_real_scalar_and_a_genuine_zero(dtype):
    assert cu.value_refusal(torch.zeros((), dtype=dtype), torch.zeros(3)) is None


def test_value_refusal_reads_no_value():
    """It decides from attributes alone: a tensor whose every value-reading method raises is judged."""

    class Sealed(torch.Tensor):
        pass

    plain = torch.tensor(0.5)
    original = torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.__bool__, torch.Tensor.__float__
    def boom(*_):
        raise AssertionError("a value was read")
    try:
        torch.Tensor.item = torch.Tensor.tolist = torch.Tensor.__bool__ = torch.Tensor.__float__ = boom
        assert cu.value_refusal(plain, torch.zeros(2)) is None
        assert cu.value_refusal(torch.tensor([0.5]), torch.zeros(2))[0] == "shape"
    finally:
        torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.__bool__, torch.Tensor.__float__ = original


def test_is_stale_follows_the_owner_and_its_version():
    buffer = torch.zeros(3)
    owner, version = cu.version_of(buffer[1])
    assert owner is buffer
    last = (weakref.ref(owner), version)
    assert cu.is_stale(buffer[1], last)
    buffer[1].fill_(2.0)
    assert not cu.is_stale(buffer[1], last)
    assert not cu.is_stale(torch.zeros(()), last)
    assert not cu.is_stale(buffer, None)
    with torch.inference_mode():
        frozen = torch.zeros(())
    held = (weakref.ref(frozen), cu.version_of(frozen)[1])
    assert held[1] is None and cu.is_stale(frozen, held)
    assert not cu.is_stale(torch.zeros(()), held)


def test_is_stale_sees_an_in_place_write_in_a_compiled_function():
    buffer = torch.zeros(())

    @torch.compile(backend="aot_eager", fullgraph=True)
    def write(into, x):
        into.copy_(x.norm())

    write(buffer, torch.ones(4))
    last = (weakref.ref(buffer), cu.version_of(buffer)[1])
    assert cu.is_stale(buffer, last)
    write(buffer, torch.ones(4))
    assert not cu.is_stale(buffer, last)


def test_adapters_that_do_not_apply_leave_adams_values_bit_for_bit():
    plain, _, _ = _run(lambda m: ADAMW(m.parameters(), lr=1e-2, weight_decay=0.1), steps=4)
    given, _, _ = _run(lambda m: ADAMW(m.parameters(), lr=1e-2, weight_decay=0.1), steps=4,
                       readers=lambda opt: {torch.optim.SGD: grad_rms, Plain: grad_rms})
    assert [r["update_rms"] for r in given] == [r["update_rms"] for r in plain]
    assert all("update_not_read" not in r for r in given)


@pytest.mark.parametrize("how", ["explicit", "method", "buffer"])
def test_a_readers_values_are_recorded_and_match_the_update_applied(how):
    make = {"explicit": lambda m: Plain(m.parameters()), "method": lambda m: Provided(m.parameters()),
            "buffer": lambda m: Buffered(m.parameters())}[how]
    model = _model()
    opt = make(model)
    sink = tensorquill.MemorySink()
    extra = {"update_readers": {opt: grad_rms}} if how == "explicit" else {}
    applied = []
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), **extra):
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            opt.step()
            applied.append(_applied(before, model, 0.1))
    for record, sizes in zip(sink.records, applied):
        assert list(record["update_rms"]) == NAMES
        for name in NAMES:
            assert record["update_rms"][name] == pytest.approx(sizes[name], rel=1e-5)
    assert _said(sink.records) == {}


def test_a_reader_that_raises_leaves_training_running_and_is_named():
    calls = []

    def broken(optimizer):
        calls.append(1)
        raise KeyError("tq_rms")

    records, _, _ = _run(lambda m: Plain(m.parameters()), steps=4, readers=lambda opt: {opt: broken})
    assert [r["step"] for r in records] == [0, 1, 2, 3] and len(calls) == 1
    assert _said(records) == {"Plain": "its update reader raised KeyError: 'tq_rms'"}
    assert all("update_rms" not in r for r in records)


@pytest.mark.parametrize("shape", ["one-element", "matrix", "parameter-shaped"])
def test_a_value_of_the_wrong_shape_is_refused(shape):
    def reader(optimizer):
        out = grad_rms(optimizer)
        p = next(iter(out))
        out[p] = {"one-element": out[p].reshape(1), "matrix": out[p].expand(2, 2), "parameter-shaped": p.grad * 0.1}[shape]
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES[1:] for r in records)
    assert "not a 0-d tensor" in _said(records)["Plain"] and "0.weight" in _said(records)["Plain"]


def test_a_value_on_another_device_is_refused():
    def reader(optimizer):
        out = grad_rms(optimizer)
        p = next(iter(out))
        out[p] = torch.zeros((), device="meta")
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES[1:] for r in records)
    assert "on meta, not on the parameter's device cpu" in _said(records)["Plain"]


def test_a_value_for_a_tensor_that_is_not_a_held_parameter_is_refused():
    stranger = torch.zeros(3)

    def reader(optimizer):
        return {**grad_rms(optimizer), stranger: torch.tensor(0.5)}

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES for r in records)
    assert _said(records) == {"Plain": cu.REASONS["foreign"]}


def test_a_parameter_of_another_model_in_the_same_optimizer_is_passed_over_silently():
    other = nn.Linear(2, 1)
    model = _model()
    opt = Plain([*model.parameters(), *other.parameters()])
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: grad_rms}):
        for _ in range(2):
            opt.zero_grad()
            (model(torch.randn(8, 4)).sum() + 1e6 * other(torch.randn(8, 2)).sum()).backward()
            opt.step()
    assert all(list(r["update_rms"]) == NAMES for r in sink.records) and _said(sink.records) == {}
    assert all(size < 10 for r in sink.records for size in r["update_rms"].values())


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.complex64])
def test_a_value_that_is_not_a_real_float_is_refused(dtype):
    def reader(optimizer):
        out = grad_rms(optimizer)
        p = next(iter(out))
        out[p] = torch.ones((), dtype=dtype)
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES[1:] for r in records)
    assert "not a real floating-point one" in _said(records)["Plain"]


def test_a_value_that_requires_grad_is_refused():
    def reader(optimizer):
        out = grad_rms(optimizer)
        p = next(iter(out))
        with torch.enable_grad():
            out[p] = p.norm()
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES[1:] for r in records)
    assert "requires grad" in _said(records)["Plain"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_a_nonfinite_or_negative_value_is_left_out_and_said(bad):
    def reader(optimizer):
        out = grad_rms(optimizer)
        p = next(iter(out))
        out[p] = torch.tensor(bad)
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES[1:] for r in records)
    assert "not a finite number of 0 or more" in _said(records)["Plain"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the sync check needs CUDA")
def test_a_reader_adds_no_sync():
    """From the second step on. The first read of a set of positions copies a few integers to the device
    (`_index`), which the check counts as a synchronizing call; the copy is made again for a set the cache of
    `INDEX_CACHE_SIZE` no longer holds. With the check on from the first step the reader was refused there as
    unreadable, and so was the built-in read of Adam and of SGD; with one step before it, none of the three was
    refused on the five steps after (measured Dec 14, 2026, RTX PRO 6000, PyTorch 2.15)."""
    model = _model().cuda()
    opt = Buffered(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=4, updates=True, weights=False, layers=()):
        x = torch.randn(8, 4, device="cuda")
        for step in range(3):
            opt.zero_grad()
            model(x).pow(2).mean().backward()
            torch.cuda.set_sync_debug_mode("error" if step else 0)
            try:
                opt.step()
            finally:
                torch.cuda.set_sync_debug_mode(0)
    assert len(sink.records) == 3
    assert all(list(r["update_rms"]) == NAMES for r in sink.records)


def test_partial_results_record_the_measured_and_name_the_rest():
    def reader(optimizer):
        out = grad_rms(optimizer)
        params = list(out)
        del out[params[0]]
        out[params[1]] = None
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(list(r["update_rms"]) == NAMES[2:] for r in records)
    assert _said(records) == {"Plain": cu.REASONS["omitted"].format(count=1, name="0.weight")}


def test_a_genuine_zero_is_recorded_and_missing_values_are_absent():
    def reader(optimizer):
        out = grad_rms(optimizer)
        params = list(out)
        out[params[0]] = torch.zeros(())
        out[params[1]] = None
        out[params[2]] = "this reader reads no matrices"
        return out

    records, _, _ = _run(lambda m: Plain(m.parameters()), readers=lambda opt: {opt: reader})
    assert all(r["update_rms"] == {"0.weight": 0.0, "2.bias": r["update_rms"]["2.bias"]} for r in records)
    assert _said(records) == {"Plain": "this reader reads no matrices"}


def test_a_buffer_the_optimizer_did_not_write_this_step_is_refused_as_stale():
    records, _, _ = _run(lambda m: Buffered(m.parameters(), unwritten={2}), steps=4)
    assert [sorted(r.get("update_rms", {})) for r in records] == [sorted(NAMES), sorted(NAMES), [], sorted(NAMES)]
    assert "unwritten since" in _said(records)["Buffered"]


def test_a_step_that_raised_leaves_no_reading_behind():
    seen, made = [], []

    class Before(cu.UpdateReader):
        reads_before_step = True

        def before(self, optimizer):
            made.append(grad_rms(optimizer))
            return made[-1]

        def after(self, optimizer, before):
            seen.append(before)
            return before

    class Fails(Plain):
        count = 0

        def step(self, closure=None):
            self.count += 1
            if self.count == 2:
                raise RuntimeError("out of memory")
            return super().step(closure)

    model = _model()
    opt = Fails(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: Before()}):
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            try:
                opt.step()
            except RuntimeError:
                pass
    assert len(made) == 3 and len(seen) == 2 and seen[0] is made[0] and seen[1] is made[2]
    assert [list(r.get("update_rms", {})) for r in sink.records] == [NAMES, NAMES]


def test_a_scaler_skip_calls_no_reader_and_records_no_update():
    calls = []

    def reader(optimizer):
        calls.append(1)
        return grad_rms(optimizer)

    model = _model()
    opt = Plain(model.parameters())
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), scaler=scaler,
                          update_readers={opt: reader}):
        for i in range(4):
            opt.zero_grad()
            scaler.scale(model(torch.ones(2, 4)).sum()).backward()
            if i == 1:
                model[0].weight.grad[0, 0] = float("inf")
            scaler.step(opt)
            scaler.update()
    assert len(calls) == 3
    assert [r["step_skipped"] for r in sink.records] == [False, True, False, False]
    assert ["update_rms" in r for r in sink.records] == [True, False, True, True]


def test_a_closure_called_twice_is_read_once_after_the_step():
    calls = []

    class Twice(Plain):
        @torch.no_grad()
        def step(self, closure=None):
            with torch.enable_grad():
                closure()
            return super().step(closure)

    def reader(optimizer):
        calls.append(1)
        return grad_rms(optimizer)

    model = _model()
    opt = Twice(model.parameters())
    sink = tensorquill.MemorySink()

    def closure():
        opt.zero_grad()
        loss = model(torch.ones(2, 4)).sum()
        loss.backward()
        return loss

    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: reader}):
        for _ in range(3):
            opt.step(closure)
    assert len(calls) == 3 and all(list(r["update_rms"]) == NAMES for r in sink.records)


@pytest.mark.parametrize("calls", [0, 1, 2])
def test_a_reader_that_reads_before_the_step_needs_one_closure_return(calls):
    class WithClosure(Plain):
        def step(self, closure=None):
            for _ in range(calls):
                closure()
            return super().step()

    class Before(cu.UpdateReader):
        reads_before_step = True

        def before(self, optimizer):
            return grad_rms(optimizer)

        def after(self, optimizer, before):
            return before

    model = _model()
    opt = WithClosure(model.parameters())
    sink = tensorquill.MemorySink()

    def closure():
        opt.zero_grad()
        loss = model(torch.ones(2, 4)).sum()
        loss.backward()
        return loss

    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: Before()}):
        for _ in range(2):
            opt.step(closure)
    assert len(sink.records) == 2
    if calls == 1:
        assert all(list(r["update_rms"]) == NAMES for r in sink.records)
        assert not _said(sink.records)
    else:
        assert all("update_rms" not in r for r in sink.records)
        assert _said(sink.records) == {"WithClosure": cu.REASONS["closure"]}


def test_accumulated_gradients_are_read_once_per_optimizer_step():
    calls = []

    def reader(optimizer):
        calls.append(1)
        return grad_rms(optimizer)

    model = _model()
    opt = Plain(model.parameters())
    sink = tensorquill.MemorySink()
    applied = []
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: reader}):
        for _ in range(2):
            opt.zero_grad()
            for _ in range(4):
                model(torch.randn(8, 4)).pow(2).mean().backward()
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            opt.step()
            applied.append(_applied(before, model, 0.1))
    assert len(calls) == 2 and [r["step"] for r in sink.records] == [0, 1]
    for record, sizes in zip(sink.records, applied):
        assert record["update_rms"] == pytest.approx(sizes, rel=1e-5)


def _two_optimizers(lead_first=True, shared=False, readers=None):
    model = _model()
    first = Plain([model[0].weight, model[0].bias] + ([model[2].bias] if shared else []))
    second = Provided([model[2].weight, model[2].bias])
    order = [first, second] if lead_first else [second, first]
    sink = tensorquill.MemorySink()
    extra = {"update_readers": readers(first, second)} if readers else {}
    with tensorquill.init(model, sink=sink, every=2, updates=True, weights=False, layers=(), **extra):
        for _ in range(4):
            for opt in order:
                opt.zero_grad()
            model(torch.randn(8, 4)).sum().backward()
            for opt in order:
                opt.step()
    return sink.records


def test_two_optimizers_are_each_read_by_their_own_reader():
    records = _two_optimizers(readers=lambda first, second: {first: grad_rms})
    assert all(sorted(r["update_rms"]) == sorted(NAMES) for r in records) and _said(records) == {}


def test_a_parameter_two_optimizers_step_is_not_read_as_one_update():
    records = _two_optimizers(shared=True, readers=lambda first, second: {first: grad_rms})
    assert all(sorted(r["update_rms"]) == ["0.bias", "0.weight", "2.weight"] for r in records)
    assert any("2.bias is stepped by two optimizers" in why for why in _said(records).values())


def test_an_optimizer_that_steps_after_the_lead_is_read_onto_the_leads_record():
    records = _two_optimizers(lead_first=True, readers=lambda first, second: {first: grad_rms})
    late = _two_optimizers(lead_first=False, readers=lambda first, second: {first: grad_rms})
    assert [r["step"] for r in late] == [0, 1, 2, 3]
    assert all(sorted(r["update_rms"]) == sorted(NAMES) for r in late)
    assert [sorted(r["update_rms"]) for r in late] == [sorted(r["update_rms"]) for r in records]


def test_a_resumed_session_reads_from_its_first_step(tmp_path):
    model = _model()
    opt = Buffered(model.parameters())
    out = []
    for start, steps in ((0, 3), (2, 3)):
        sink = tensorquill.MemorySink()
        with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), start_step=start):
            for _ in range(steps):
                opt.zero_grad()
                model(torch.randn(8, 4)).pow(2).mean().backward()
                opt.step()
        out.append(sink.records)
    assert [r["step"] for r in out[1]] == [2, 3, 4]
    assert all(list(r["update_rms"]) == NAMES for records in out for r in records)


def test_no_reader_is_called_after_close():
    Provided.calls = 0
    model = _model()
    opt = Provided(model.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, updates=True, weights=False, layers=())
    for _ in range(2):
        opt.zero_grad()
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
    session.close()
    during = Provided.calls
    for _ in range(2):
        opt.zero_grad()
        model(torch.randn(8, 4)).sum().backward()
        opt.step()
    session.record_updates(opt)
    assert during == 2 and Provided.calls == 2
    assert all(list(r["update_rms"]) == NAMES for r in sink.records)


def test_two_sessions_read_one_provider_without_calling_it_stale():
    left, right = _model(), nn.Linear(4, 1)
    opt = Buffered([*left.parameters(), *right.parameters()])
    sinks = tensorquill.MemorySink(), tensorquill.MemorySink()
    one = tensorquill.init(left, sink=sinks[0], run_id="left", updates=True, weights=False, layers=())
    two = tensorquill.init(right, sink=sinks[1], run_id="right", updates=True, weights=False, layers=())
    for _ in range(3):
        opt.zero_grad()
        (left(torch.randn(8, 4)).sum() + right(torch.randn(8, 4)).sum()).backward()
        opt.step()
    one.close()
    two.close()
    assert all(list(r["update_rms"]) == NAMES for r in sinks[0].records)
    assert all(list(r["update_rms"]) == ["weight", "bias"] for r in sinks[1].records)
    assert _said(sinks[0].records) == {} and _said(sinks[1].records) == {}


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_a_reader_adds_no_graph_break_or_recompile_to_a_compiled_model(backend):
    model = _model()
    opt = Buffered(model.parameters())
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=3, updates=True, weights=False)
    compiled = torch.compile(model, backend=backend)
    torch._dynamo.utils.counters.clear()
    with torch._dynamo.config.patch(error_on_recompile=True):
        for _ in range(5):
            opt.zero_grad()
            compiled(torch.randn(8, 4)).sum().backward()
            opt.step()
    session.close()
    assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
    assert torch._dynamo.utils.counters["frames"]["ok"] >= 1
    assert all(list(r["update_rms"]) == NAMES for r in sink.records)


def test_manual_record_updates_uses_the_same_reader_and_checks():
    model = _model()
    opt = Provided(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), auto_step=False,
                          optimizers=[opt]) as session:
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(8, 4)).sum().backward()
            opt.step()
            session.record_updates(opt)
            session.step()
    assert all(list(r["update_rms"]) == NAMES for r in sink.records)


def test_a_reader_that_reads_before_the_step_is_refused_on_the_manual_path():
    class Before(cu.UpdateReader):
        reads_before_step = True

        def before(self, optimizer):
            return grad_rms(optimizer)

        def after(self, optimizer, before):
            return before

    model = _model()
    opt = Plain(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), auto_step=False,
                          optimizers=[opt], update_readers={opt: Before()}) as session:
        for _ in range(2):
            opt.zero_grad()
            model(torch.randn(8, 4)).sum().backward()
            opt.step()
            session.record_updates(opt)
            session.step()
    assert _said(sink.records).get("Plain") == cu.REASONS["manual_pre_step"]


def test_an_explicit_reader_wins_over_the_optimizers_method_in_a_run():
    Provided.calls = 0
    used = []

    def mine(optimizer):
        used.append(1)
        return grad_rms(optimizer)

    records, _, _ = _run(lambda m: Provided(m.parameters()), readers=lambda opt: {Provided: mine})
    assert len(used) == 3 and Provided.calls == 0
    assert all(list(r["update_rms"]) == NAMES for r in records)


@pytest.mark.parametrize("given", ["a-class-name", "updates-off"])
def test_update_readers_are_checked_at_init(given, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _model()
    readers = {"Plain": grad_rms} if given == "a-class-name" else {Plain: grad_rms}
    with pytest.raises(ValueError, match="update_readers"):
        tensorquill.init(model, run_id="checked", updates=given != "updates-off", update_readers=readers)
    assert not list(tmp_path.iterdir())
    with tensorquill.init(model, sink=tensorquill.MemorySink(), updates=True, update_readers={Plain: grad_rms}) as s:
        assert s.updates



def test_a_step_taken_back_drops_what_its_reader_staged(monkeypatch):
    """Contract 5.17: a cut in `_commit` (a signal handler's exception) takes the step back whole; what the reader
    staged for it is gone, so the next record holds only the next step's own values. Its reader gives 1000 for every
    parameter on the cut step and nothing for `0.weight` after it."""
    from tensorquill import capture

    calls, commits = [], []
    real = capture._StepAccount.commit

    def cut_once(self, *args, **kwargs):
        commits.append(1)
        if len(commits) == 2:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(capture._StepAccount, "commit", cut_once)

    def reader(optimizer):
        calls.append(1)
        values = grad_rms(optimizer)
        if len(calls) == 2:
            return {p: torch.full((), 1000.0) for p in values}
        if len(calls) > 2:
            values[next(iter(values))] = None
        return values

    model = _model()
    opt = Plain(model.parameters())
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, updates=True, weights=False, layers=(), update_readers={opt: reader}):
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            try:
                opt.step()
            except KeyboardInterrupt:
                pass
    assert [r["step"] for r in sink.records] == [0, 1]
    assert list(sink.records[1]["update_rms"]) == NAMES[1:]
    assert all(size < 10 for r in sink.records for size in r["update_rms"].values())