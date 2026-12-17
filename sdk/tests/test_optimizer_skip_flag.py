"""An optimizer's own skip decision on the step record: `session.step(skipped=t)` and `record_step(skipped=t)` with `t`
a 0-d tensor, as an optimizer that skips by a factor of 0 or 1 on the device (OLMo-core's SkipStepAdamW) holds it.

The tensor is kept on its device and read at the flush, where a loss scaler's verdict is read; the record says the
update was skipped and `step_skipped_by` says the optimizer said so (`"optimizer"`), unless a loss scaler skipped the
same update, which is then the scaler's alone.
"""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import tensorquill
from tensorquill import capture_step
from tensorquill.flight import record_to_row, row_to_record


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Linear(4, 1)


def _run(flags, *, every=2, call="step", scaler=(), jsonl=False, **init) -> list[dict]:
    """A manual-step loop that gives `flags[i]` as the `skipped` of update `i` (left out when None). With
    `scaler`, a CPU GradScaler given to `init` steps the optimizer and skips update `i` when `scaler[i]` is
    "skipped" (an Inf planted in a gradient), applies it when "applied"."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    amp = torch.amp.GradScaler("cpu", init_scale=1024.0) if scaler else None
    # In memory, or (`jsonl=True`, or a server's endpoint) the default file under `tensorquill-out/`.
    sink = None if jsonl or "endpoint" in init else tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=every, auto_step=False, run_id="flag",
                               scaler=amp, **init)
    for i, flag in enumerate(flags):
        opt.zero_grad()
        loss = model(torch.ones(2, 4)).sum()
        if amp is not None and scaler[i] != "none":
            amp.scale(loss).backward()
            if scaler[i] == "skipped":
                model.weight.grad[0, 0] = float("inf")
            amp.step(opt)
            amp.update()
        else:
            loss.backward()
            opt.step()
        kwargs = {} if flag is None else {"skipped": flag}
        if call == "step":
            session.step(**kwargs)
        else:
            session.record_step(**kwargs)
    session.close()
    return sink.records if sink is not None else []


class _Syncs(TorchDispatchMode):
    """Counts the reads of a tensor's value on the host (`.item()`, `bool()`, `float()`): on a GPU each is a
    device sync."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("call", ["step", "record_step"])
def test_a_0_d_tensor_of_1_reads_skipped_by_the_optimizer_and_of_0_applied(call):
    records = _run([torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0)], call=call)
    assert [r["step_skipped"] for r in records] == [False, True, False, True]
    assert [r.get("step_skipped_by", "-") for r in records] == ["-", "optimizer", "-", "optimizer"]
    assert all("scaler_applied" not in r and "step_skipped_not_read" not in r for r in records)


@pytest.mark.parametrize("call", ["step", "record_step"])
def test_a_run_whose_only_skip_verdicts_are_an_optimizers_flag_does_not_check_the_loss_scale(call):
    """No loss scaler: every step's verdict is the optimizer's own flag, and one update is skipped. Each record says the
    verdict came from the optimizer (`step_skipped_from`), and `loss_scale_trouble` reads not configured, as in a run
    with no verdict at all: nothing on these records is a loss scaler's observation."""
    flags = [torch.tensor(0.0)] * 3 + [torch.tensor(1.0)] + [torch.tensor(0.0)] * 2
    records = _run(flags, call=call)
    assert [r.get("step_skipped_from") for r in records] == ["optimizer"] * 6
    assert tensorquill.build_evidence(records)["kind_checks"]["loss_scale_trouble"]["value"] == "not_configured"


def test_with_a_loss_scaler_the_verdict_is_not_the_optimizers_alone():
    """With a loss scaler given to `init` beside the optimizer's flag, the record carries no `step_skipped_from`: the
    scaler's verdict is a loss-scale observation, as before."""
    records = _run([torch.tensor(0.0), torch.tensor(1.0)], scaler=["applied", "applied"])
    assert all("step_skipped_from" not in r for r in records)
    assert tensorquill.build_evidence(records)["kind_checks"]["loss_scale_trouble"]["value"] == "checked"


def test_the_flag_is_not_read_at_the_call_and_each_step_keeps_its_own_value():
    """The optimizer writes its flag in place each update, as an optimizer that keeps one tensor would. Nothing of
    the flag is read on the host while the loop runs (the ring holds more steps than the loop, so nothing is flushed
    in it): the same count of host reads as the loop without TensorQuill. Each record still has its own step's value."""
    plan = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]

    def loop(mode, session=None):
        model = _model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        flag = torch.zeros(())
        with mode:
            for value in plan:
                opt.zero_grad()
                model(torch.ones(2, 4)).sum().backward()
                opt.step()
                flag.fill_(value)
                if session is not None:
                    session.step(skipped=flag)
        return model

    control = _Syncs()
    loop(control)
    watched = _Syncs()
    sink = tensorquill.MemorySink()
    model = _model()
    session = tensorquill.init(model, sink=sink, capture="full", every=16, auto_step=False, run_id="flag")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    flag = torch.zeros(())
    with watched:
        for value in plan:
            opt.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            opt.step()
            flag.fill_(value)
            session.step(skipped=flag)
    assert watched.count == control.count
    kept = [row[capture_step._OPTIMIZER_SKIPPED] for row in session._ring_amp]
    assert len(kept) == len(plan) and all(isinstance(t, torch.Tensor) and t is not flag for t in kept)
    assert sink.records == []
    session.close()
    assert [r["step_skipped"] for r in sink.records] == [v == 1.0 for v in plan]
    assert [r.get("step_skipped_by", "-") for r in sink.records] == ["optimizer" if v else "-" for v in plan]


def test_with_a_loss_scaler_each_combination_says_who_skipped():
    """Scaler applied and flag 0: applied. Scaler applied and flag 1: the optimizer's skip, which the scaler was seen
    to apply (`scaler_applied`, as for a caller's skip). Scaler skipped: the scaler's, whatever the flag reads, since
    a GradScaler that skips does not call this optimizer's `step()` and its flag is not of this update."""
    for every in (1, 2, 3):
        records = _run([torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0)],
                       scaler=["applied", "applied", "skipped", "skipped"], every=every)
        assert [r["step_skipped"] for r in records] == [False, True, True, True]
        assert [r.get("step_skipped_by", "-") for r in records] == ["-", "optimizer", "scaler", "scaler"]
        assert [r.get("scaler_applied", "-") for r in records] == ["-", True, "-", "-"]
        assert all("grad_scale" in r for r in records)


@pytest.mark.parametrize("flag", [torch.tensor(True), torch.tensor(1), torch.tensor(1.0, dtype=torch.float64),
                                  torch.tensor(1.0, dtype=torch.bfloat16), torch.tensor(1.0, requires_grad=True)],
                         ids=["bool", "int64", "float64", "bfloat16", "requires_grad"])
def test_a_flag_of_1_in_any_real_dtype_reads_skipped(flag):
    records = _run([flag, flag.detach() * 0])
    assert [(r["step_skipped"], r.get("step_skipped_by", "-")) for r in records] == [(True, "optimizer"), (False, "-")]


@pytest.mark.parametrize("value, words", [(float("nan"), "not finite"), (float("inf"), "not finite"),
                                          (0.5, "neither 0 nor 1"), (2.0, "neither 0 nor 1"), (-1.0, "neither 0 nor 1")])
def test_a_flag_that_cannot_be_read_is_never_an_applied_step(value, words):
    """Read at the flush as not read, with why, and as not applied: `step_skipped` true, so every rule that leaves
    a skipped update out leaves this one out."""
    records = _run([torch.tensor(value), torch.tensor(0.0)])
    assert records[0]["step_skipped"] is True and records[0]["step_skipped_by"] == "optimizer"
    assert words in records[0]["step_skipped_not_read"]
    assert records[1]["step_skipped"] is False and "step_skipped_not_read" not in records[1]
    with_scaler = _run([torch.tensor(value), torch.tensor(value)], scaler=["applied", "skipped"])
    assert [r["step_skipped_by"] for r in with_scaler] == ["optimizer", "scaler"]
    assert [r.get("scaler_applied", "-") for r in with_scaler] == [True, "-"]
    # Where the scaler skipped the update, its flag is not needed to know the update was not applied.
    assert [words in r.get("step_skipped_not_read", "") for r in with_scaler] == [True, False]


@pytest.mark.parametrize("wrong", [torch.tensor([1.0]), torch.zeros(1, 1), torch.tensor([])], ids=["1-d", "2-d", "empty"])
@pytest.mark.parametrize("call", ["step", "record_step"])
def test_a_tensor_that_is_not_0_d_raises_at_the_call_and_records_nothing(wrong, call):
    model = _model()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=1, auto_step=False)
    model(torch.ones(2, 4)).sum().backward()
    with pytest.raises(TypeError, match="skipped must be True, False or None, or a 0-d tensor, not a tensor of"):
        getattr(session, call)(skipped=wrong)
    assert session._grads_recorded is False and session._steps_committed == 0
    session.step(skipped=torch.tensor(1.0))
    session.close()
    assert [(r["step"], r["step_skipped"], r["step_skipped_by"]) for r in sink.records] == [(0, True, "optimizer")]


def test_update_successful_still_takes_a_bool_only():
    model = _model()
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, auto_step=False)
    with pytest.raises(TypeError, match="update_successful must be True, False or None"):
        session.record_step(update_successful=torch.tensor(True))
    session.close()


FLAGS = [torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0), torch.tensor(float("nan")), torch.tensor(1.0)]
SCALER = ["applied", "applied", "skipped", "applied", None]


def _written(tmp_path) -> list[dict]:
    return tensorquill.load_records(tmp_path / "tensorquill-out" / "flag.rank0.jsonl")


def _scaled_flags(**init) -> list[dict]:
    """The five combinations through a GradScaler; the last update goes to the optimizer directly."""
    scaler = [s if s is not None else "none" for s in SCALER]
    return _run(FLAGS, scaler=scaler, **init)


WANT_BY = ["optimizer", "-", "scaler", "optimizer", "optimizer"]


def test_the_new_values_travel_in_extra_json_and_come_back_unchanged(tmp_path, monkeypatch):
    """`step_skipped_by`, `step_skipped_not_read` and `step_skipped_from` are no columns of the Arrow schema: each
    goes in `extra_json` and comes back unchanged, so no protocol change is needed. Read from the JSON Lines file the
    capture wrote."""
    monkeypatch.chdir(tmp_path)
    _scaled_flags(jsonl=True)
    records = _written(tmp_path)
    assert [r.get("step_skipped_by", "-") for r in records] == WANT_BY
    assert ["step_skipped_not_read" in r for r in records] == [False, False, False, True, False]
    assert [r.get("step_skipped_from", "-") for r in records] == ["-", "-", "-", "-", "optimizer"]
    for record in records:
        row = record_to_row(record)
        extra = json.loads(row["extra_json"]) if row["extra_json"] else {}
        for key in ("step_skipped_by", "step_skipped_not_read", "step_skipped_from"):
            assert key not in row
            assert extra.get(key, "-") == record.get(key, "-")
        assert row["step_skipped"] == record["step_skipped"]
        assert row_to_record(row) == record


def test_the_new_values_through_a_real_server(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow.flight")
    import test_flight_e2e as e2e

    if e2e.BINARY is None:
        pytest.skip("tensorquill-server is not built (TENSORQUILL_SERVER_BIN)")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    store = tmp_path / "store"
    server = e2e.Server(store)
    try:
        assert _scaled_flags(endpoint=server.endpoint) == []  # written to the file the sender sends from
        written = _written(tmp_path)
        assert [r.get("step_skipped_by", "-") for r in written] == WANT_BY
        assert written[-1]["step_skipped_from"] == "optimizer"
        assert e2e.stored_records(store, "flag") == written
        assert tensorquill.load_records(store / "runs" / "flag") == written
    finally:
        assert server.terminate() == 0


class FactorSGD(torch.optim.Optimizer):
    """Plain SGD whose whole update is multiplied by a factor of 0 or 1 held on the parameters' device, as OLMo-core's
    SkipStepAdamW multiplies its update, so a skipped update still runs `step()` and leaves the weights as they were.
    `step_skipped` is `1 - factor`, a new 0-d tensor each step. The skips are planted at the steps in `skip_at`."""

    def __init__(self, params, lr: float, skip_at=()) -> None:
        super().__init__(params, {"lr": lr})
        self.skip_at, self.count = set(skip_at), 0
        self.step_skipped = torch.zeros(())

    @torch.no_grad()
    def step(self, closure=None):
        device = self.param_groups[0]["params"][0].device
        factor = torch.tensor(0.0 if self.count in self.skip_at else 1.0, device=device)
        self.count += 1
        self.step_skipped = 1 - factor
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad * factor, alpha=-group["lr"])


def test_a_flag_a_skipping_scaler_left_as_it_was_is_not_credited_to_the_optimizer():
    """GradScaler (torch/amp/grad_scaler.py, `_maybe_opt_step`, read in PyTorch 2.15.0) calls the optimizer's `step()`
    only when it found no Inf or NaN (an optimizer that sets `_step_supports_amp_scaling` is the next test's), so
    on a step the scaler skipped, this optimizer's flag is the previous update's. Here the optimizer skips update 1
    itself (its flag 1), and the scaler skips update 2 with that flag never refreshed: update 1 reads skipped by the
    optimizer, update 2 by the scaler alone, update 3 applied."""
    model = _model()
    opt = FactorSGD(model.parameters(), lr=0.1, skip_at={1})
    amp = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=2, auto_step=False, run_id="flag", scaler=amp)
    for update in range(4):
        opt.zero_grad()
        amp.scale(model(torch.ones(2, 4)).sum()).backward()
        if update == 2:
            model.weight.grad[0, 0] = float("inf")
        amp.step(opt)
        amp.update()
        session.step(skipped=opt.step_skipped)
    session.close()
    assert opt.count == 3 and float(opt.step_skipped) == 0.0
    assert [r.get("step_skipped_by", "-") for r in sink.records] == ["-", "optimizer", "scaler", "-"]
    assert tensorquill.build_evidence(sink.records)["skipped_updates"] == {"caller": 0, "scaler": 1, "both": 0,
                                                                         "optimizer": 1}


def test_a_flag_told_as_not_read_reads_skipped_by_the_optimizer_with_the_reason_given():
    """`skip_flag_not_read` stands for a flag that cannot be given as `skipped`: the update reads skipped by the
    optimizer with the sentence given, as a flag that is not finite at the flush does, and the evidence lists the steps
    under `not_checked`; on an update the scaler skipped it is the scaler's alone, as with any flag. A value that is
    not a str, or one given with `skipped`, is refused before anything of the step is recorded."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    amp = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=2, auto_step=False, run_id="flag", scaler=amp)
    for update in range(3):
        opt.zero_grad()
        amp.scale(model(torch.ones(2, 4)).sum()).backward()
        if update == 1:
            model.weight.grad[0, 0] = float("inf")
        amp.step(opt)
        amp.update()
        if update == 2:
            with pytest.raises(TypeError, match="skip_flag_not_read must be a str or None, not int"):
                session.step(skip_flag_not_read=3)
            with pytest.raises(ValueError, match="pass skipped= or skip_flag_not_read=, not both"):
                session.step(skipped=False, skip_flag_not_read="one flag per group")
        session.step(skip_flag_not_read="one flag per group")
    session.close()
    keys = ("step", "step_skipped", "step_skipped_by", "step_skipped_not_read", "scaler_applied")
    assert [[r.get(k) for k in keys] for r in sink.records] == [
        [0, True, "optimizer", "one flag per group", True], [1, True, "scaler", None, None],
        [2, True, "optimizer", "one flag per group", True]]
    assert [c for c in tensorquill.build_evidence(sink.records)["not_checked"] if c.get("check") == "skip_flag"] == [
        {"check": "skip_flag", "kinds": ["grad_spike"], "steps": 2, "first_step": 0, "reason": "one flag per group"}]


class AmpFactorSGD(FactorSGD):
    """FactorSGD that takes the loss scaler's verdict itself, as an optimizer that sets `_step_supports_amp_scaling`
    does: GradScaler calls its `step()` on every update with `grad_scale` and `found_inf` set on it, and it skips
    an update with Inf or NaN gradients (its flag 1) as well as its own planted skips."""

    _step_supports_amp_scaling = True

    @torch.no_grad()
    def step(self, closure=None):
        skip = self.count in self.skip_at or bool(self.found_inf)
        self.count += 1
        self.step_skipped = torch.tensor(1.0 if skip else 0.0)
        if not skip:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.add_(p.grad / self.grad_scale, alpha=-group["lr"])


def test_an_optimizer_handed_the_scalers_verdict_reads_the_scalers_skip_on_an_inf_and_its_own_elsewhere():
    """With `_step_supports_amp_scaling` GradScaler steps the optimizer on every update and hands it `found_inf`
    (torch/amp/grad_scaler.py, `step`, read in PyTorch 2.15.0 and 2.11.0), so its flag is this update's but cannot
    tell a skip of its own from the scaler's on a step with Inf or NaN gradients. Update 1, its own skip with no Inf,
    reads the optimizer's; update 2, Inf gradients, reads the scaler's (as it would whatever the optimizer did);
    update 3 applied."""
    model = _model()
    opt = AmpFactorSGD(model.parameters(), lr=0.1, skip_at={1})
    amp = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=2, auto_step=False, run_id="flag", scaler=amp)
    for update in range(4):
        opt.zero_grad()
        amp.scale(model(torch.ones(2, 4)).sum()).backward()
        if update == 2:
            model.weight.grad[0, 0] = float("inf")
        amp.step(opt)
        amp.update()
        session.step(skipped=opt.step_skipped)
    session.close()
    assert opt.count == 4
    assert [r.get("step_skipped_by", "-") for r in sink.records] == ["-", "optimizer", "scaler", "-"]
    assert [r.get("scaler_applied", "-") for r in sink.records] == ["-", True, "-", "-"]


def test_a_weight_check_on_a_step_the_optimizer_skipped_lists_every_weight_and_no_stall_is_raised():
    """A loss scaler's skip is told on the host, so no weight check is made on it; an optimizer's is known only at the
    flush, so the check falls on such a step. With a check every step and six skips in a row, each skipped step's
    record lists every weight unchanged, the step reads skipped, and `stalled_weights` judges the run and raises
    nothing: a skipped update adds nothing to a stall's streak."""
    model = _model()
    opt = FactorSGD(model.parameters(), lr=0.1, skip_at=range(3, 9))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, auto_step=False, weights=1, run_id="flag")
    for _ in range(12):
        opt.zero_grad()
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
        session.step(skipped=opt.step_skipped)
    session.close()
    records = sink.records
    assert [r["step"] for r in records if r["step_skipped"]] == list(range(3, 9))
    names = sorted(name for name, _ in model.named_parameters())
    assert all(sorted(r["weights_unchanged"]) == names for r in records if r["step_skipped"])
    assert all(r["weights_unchanged"] == [] for r in records if not r["step_skipped"] and r["step"] > 0)
    evidence = tensorquill.build_evidence(records)
    assert [i["kind"] for i in evidence["incidents"]] == []
    assert evidence["kind_checks"]["stalled_weights"]["value"] == "checked"
    assert evidence["skipped_updates"] == {"caller": 0, "scaler": 0, "both": 0, "optimizer": 6}
    # The same records read as applied raise the stall: the skip is what keeps them out.
    applied = [{k: v for k, v in r.items() if k not in ("step_skipped", "step_skipped_by")} for r in records]
    assert "stalled_weights" in [i["kind"] for i in tensorquill.build_evidence(applied)["incidents"]]


def _flag_loop(session, model, opt, plan) -> None:
    """Each update writes the optimizer's one flag tensor in place, then ends the step with it."""
    flag = torch.zeros((), device=next(model.parameters()).device)
    for value in plan:
        opt.zero_grad()
        model(torch.ones(2, 4, device=flag.device)).sum().backward()
        opt.step()
        flag.fill_(value)
        session.step(skipped=flag)


@pytest.mark.parametrize("mode", ["late", "eager"])
def test_on_the_pinned_flush_each_record_keeps_its_own_steps_flag(monkeypatch, mode):
    """With `pinned_flush=True` the flag is read on the writer thread, after a copy that, in `late` mode, lands only
    when the writer waits for it, by which time the loop has overwritten its flag again. The step's own copy is made
    at the call, so each record has its own step's value, as on the blocking path. This Mac has no CUDA: the CPU
    copier of the pinned path's tests stands in for it."""
    from tensorquill import capture
    from test_pinned_flush import FakeCopies

    plan = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    got = {}
    for pinned in (False, True):
        if pinned:
            copies = FakeCopies(mode)
            monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
        model = _model()
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, capture="full", every=2, auto_step=False, run_id="flag",
                                   pinned_flush=pinned)
        _flag_loop(session, model, torch.optim.SGD(model.parameters(), lr=0.1), plan)
        session.close()
        assert session._pinned_mode is pinned
        got[pinned] = [(r["step"], r["step_skipped"], r.get("step_skipped_by")) for r in sink.records]
    assert got[True] == got[False] == [(i, v == 1.0, "optimizer" if v else None) for i, v in enumerate(plan)]


def test_capture_that_stops_before_the_flush_writes_none_of_the_steps_whose_flags_were_not_read():
    """Steps still in the ring when capture stops are not written, as before: none of them is written as applied."""
    model = _model()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=16, auto_step=False, run_id="flag", quiet=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.warns(RuntimeWarning, match="planted"):
        _flag_loop(session, model, opt, [1.0, 0.0, 1.0])
        session.stop(RuntimeError("planted"))
    _flag_loop(session, model, opt, [0.0, 1.0])
    session.close()
    assert [r for r in sink.records if "step" in r and r.get("seq") is None] == []


def _second_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    pytest.skip("needs a second device beside the CPU (CUDA or Apple MPS)")


@pytest.mark.parametrize("where", ["flag on the CPU, model on the device", "flag on the device, model on the CPU"])
def test_a_flag_on_another_device_than_the_models_is_read_at_the_flush_and_moves_nothing_at_the_call(where):
    """OLMo-core's SkipStepAdamW gives a CPU tensor of 0 before its first step while the model is on the GPU; a flag of
    1 there reads skipped, of 0 applied. Nothing is read or copied off its device at the call: the flag's copy stays
    on the flag's device until the flush."""
    device = _second_device()
    model_on, flag_on = (device, torch.device("cpu")) if where.startswith("flag on the CPU") else (torch.device("cpu"), device)
    model = _model().to(model_on)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=16, auto_step=False, run_id="flag")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for value in (0.0, 1.0, 0.0):
        opt.zero_grad()
        model(torch.ones(2, 4, device=model_on)).sum().backward()
        opt.step()
        session.step(skipped=torch.tensor(value, device=flag_on))
    kept = [row[capture_step._OPTIMIZER_SKIPPED] for row in session._ring_amp]
    assert [t.device.type for t in kept] == [flag_on.type] * 3
    session.close()
    assert [(r["step_skipped"], r.get("step_skipped_by")) for r in sink.records] == [
        (False, None), (True, "optimizer"), (False, None)]


def test_a_flag_that_cannot_be_read_is_named_in_the_evidence_and_its_summary_and_the_run_reads_degraded():
    from tensorquill import evidence

    records = _run([torch.tensor(0.0), torch.tensor(float("nan")), torch.tensor(1.0), torch.tensor(0.5)])
    assert [r.get("step_skipped_by") for r in records] == [None, "optimizer", "optimizer", "optimizer"]
    found = tensorquill.build_evidence(records)
    reason = records[1]["step_skipped_not_read"]
    assert found["not_checked"] == [
        {"check": "skip_flag", "kinds": ["grad_spike"], "steps": 2, "first_step": records[1]["step"], "reason": reason}]
    assert found["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert found["run_state"]["state"] == "degraded"
    assert found["skipped_updates"] == {"caller": 0, "scaler": 0, "both": 0, "optimizer": 3}
    assert f"Not checked (skip_flag): {reason}" in evidence.incident_summary(found)


def test_the_all_ranks_view_names_the_rank_whose_flag_could_not_be_read(tmp_path, monkeypatch):
    """Two ranks write their records files to one folder; rank 1's flag at its third update is not finite. The
    all-ranks view reads `grad_spike` unavailable for the skip flag, rank 0 checked and rank 1 named as unavailable,
    and the run degraded, as rank 1's own evidence does."""
    from tensorquill import evidence

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    for rank in (0, 1):
        monkeypatch.setenv("RANK", str(rank))
        flags = [torch.tensor(float("nan") if rank == 1 and i == 2 else 0.0) for i in range(6)]
        _run(flags, every=1, jsonl=True, heartbeat_seconds=None, stack_seconds=None, quiet=True)
    folder = tmp_path / "tensorquill-out"
    own = tensorquill.build_evidence(evidence.load_records(folder / "flag.rank1.jsonl"))
    view = evidence.all_ranks_evidence(folder)
    check = view["kind_checks"]["grad_spike"]
    assert (check["value"], check["check"], check["ranks"]) == ("unavailable", "skip_flag", {"checked": [0], "unavailable": [1]})
    assert own["kind_checks"]["grad_spike"]["value"] == "unavailable"
    assert view["run_state"]["state"] == own["run_state"]["state"] == "degraded"


@pytest.mark.parametrize("sizes, norms", [(True, True), (False, True), (True, False)],
                         ids=["update-sizes", "no-update-sizes", "update-sizes-alone"])
def test_a_flag_not_read_makes_the_spike_kinds_whose_input_the_run_carries_unavailable(sizes, norms):
    """A step whose flag could not be read is left out whole by the gradient-spike and update-spike rules, so each reads
    `unavailable` once the run carries its input, as for a gradient that was not read: a total gradient norm for the
    one, update sizes for the other, each whatever the run carries of the other's. A run with no update sizes keeps
    `update_spike` not configured, one with no gradient norm `grad_spike` (and `stalled_weights`, which needs the
    gradients). `stalled_weights` and `non_finite` judge the steps around it and its activations, and stay checked."""
    rows = [{"step": s, **({"grad_norm": 1.0, "grad_norms": {"w": 1.0}} if norms else {}), "weights_unchanged": [],
             **({"update_rms": {"w": 1e-3}} if sizes else {}), "layers": {"fc": {"mean": 0.0, "abs_max": 1.0}}}
            for s in range(6)]
    rows[3].update(step_skipped=True, step_skipped_by="optimizer", step_skipped_not_read="not finite")
    found = tensorquill.build_evidence(rows)
    kinds = [kind for kind, carried in (("grad_spike", norms), ("update_spike", sizes)) if carried]
    assert [c.get("kinds") for c in found["not_checked"] if c.get("check") == "skip_flag"] == [kinds]
    values = {kind: found["kind_checks"][kind]["value"] for kind in ("grad_spike", "update_spike", "stalled_weights", "non_finite")}
    assert values == {"grad_spike": "unavailable" if norms else "not_configured",
                      "update_spike": "unavailable" if sizes else "not_configured",
                      "stalled_weights": "checked" if norms else "not_configured", "non_finite": "checked"}
