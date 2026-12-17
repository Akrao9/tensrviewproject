"""A plain PyTorch loop that makes every core call TensorQuill's OLMo-core callback makes, in the same places.

The loop accumulates two microbatches per update, steps by hand (`auto_step=False`) and numbers its updates from 1
as OLMo-core's `global_step` does. As OLMo-core's train module does, it clips with a total norm it computes itself
and never calls `torch.nn.utils.clip_grad_norm_`, so the total is TensorQuill's only through `record_grad_norm`.
The calls, in order: `init(model, auto_step=False, start_step=...)`; `not_a_step()` around a warm-up forward and
backward on other data before the first update (OLMo-core's dry-run batch), ended before the first update, whose
gradients are then cleared; each update, `record_grads()` after the last backward and before clipping, then after
the optimizer's step `record_grad_norm(total, whole=True)` (the total is the job's, as OLMo-core's is reduced across
ranks) and `step(step=n, lr=[...], microbatches=k)`;
`close()` at a clean end, `with session:`'s exit with the exception when training raised, and `stop(error)` when
the loop's own code around TensorQuill raised. Each value recorded is checked against the loop's own arithmetic.
It imports no OLMo-core; the OLMo-core callback's tests compare their records' keys with this loop's.

Deliberate breaks, made in `capture.py` and taken out again (Dec 16, 2026, macOS, Python 3.12, PyTorch 2.11.0):
`Session.stop` made to do nothing fails the two tests of the loop's own error here; `stop` without its check for
a closed or stopped session fails the last test. Run on Python 3.11.18 with PyTorch 2.6.0 in a Linux container too.
"""

from __future__ import annotations

import json
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.capture_updates import SkipStepAdamWReader
from test_skip_step_update_reader import FactorAdamW

RUN = "plain-loop"
DIM, BATCH, MICRO = 8, 4, 2
RATES = (1e-3, 5e-4)
MAX_NORM = 1e-3


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(DIM, DIM)
        self.norm = nn.LayerNorm(DIM)

    def forward(self, x):
        return self.norm(torch.relu(self.linear(x)))


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(DIM, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class Planted(RuntimeError):
    pass


class SkipBySGD(torch.optim.Optimizer):
    """An optimizer that skips by a factor, as OLMo-core's SkipStepAdamW does: it decides on the device whether to
    apply its update, multiplies the whole update by that factor of 0 or 1 and keeps `step_skipped`, `1 - factor`,
    as a 0-d tensor. Here the skips are planted at the updates numbered in `skip_at`."""

    def __init__(self, groups, skip_at) -> None:
        super().__init__(groups, {})
        self.skip_at, self.updates = set(skip_at), 0
        self.step_skipped = torch.tensor(0.0)

    @torch.no_grad()
    def step(self, closure=None):
        self.updates += 1
        factor = torch.tensor(0.0 if self.updates in self.skip_at else 1.0)
        self.step_skipped = 1 - factor
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad * factor, alpha=-group["lr"])


def plain_loop(folder, steps=6, *, start=0, raise_at=None, own_code_raises_at=None, model=None, skip_at=None,
               updates=False, warm_up="marked", microbatches=None):
    """Train `steps` updates numbered `start + 1` on, recording into `folder`; returns what the loop itself read
    of each update before clipping, `{step: {"grad_norms": {...}, "total": ..., "moved": ..., "sizes": ...}}`
    (`moved`: whether the update changed any weight; `sizes`: each parameter's change as an RMS), and the model.
    With `skip_at` the optimizer is `SkipBySGD` skipping the updates numbered there, and its flag is given to `step`
    as the OLMo-core callback gives SkipStepAdamW's. With `updates` it is `FactorAdamW` (skipping at `skip_at`),
    whose reader is registered and read after each step, as the callback does for SkipStepAdamW. `warm_up`:
    `"marked"` runs a warm-up forward and backward on other data (`_spiking`) inside `session.not_a_step()` before the
    first update, as the callback marks OLMo-core's dry run; `"unmarked"` the same outside it; None none.
    `microbatches`: how many microbatches each update runs, in order (`MICRO` each by default); the loop states the
    count at the step call, as the callback states the number OLMo-core splits each batch into."""
    torch.manual_seed(0)
    model = Model() if model is None else model
    groups = [{"params": list(model.blocks.parameters()), "lr": RATES[0]},
              {"params": list(model.head.parameters()), "lr": RATES[1]}]
    if updates:
        optimizer = FactorAdamW(groups, factors=[0.0 if n in (skip_at or ()) else 1.0 for n in range(1, steps + 1)])
    else:
        optimizer = torch.optim.AdamW(groups) if skip_at is None else SkipBySGD(groups, skip_at)
    reading = {"updates": True, "update_adapters": {FactorAdamW: SkipStepAdamWReader()}} if updates else {}
    session = tensorquill.init(model, run_id=RUN, sink=tensorquill.JsonlSink(str(folder / f"{RUN}.rank0.jsonl")),
                               auto_step=False, start_step=start, every=2, heartbeat_seconds=None, quiet=True,
                               **reading)
    seen = {}
    try:
        if warm_up is not None:
            marker = session.not_a_step() if warm_up == "marked" else None
            model(_spiking(model).expand(BATCH, DIM)).pow(2).mean().backward()
            if marker is not None:
                marker.end()
            optimizer.zero_grad(set_to_none=True)
        for step in range(start + 1, start + steps + 1):
            if step == raise_at:
                raise Planted("training raised")
            micro = MICRO if microbatches is None else microbatches[step - start - 1]
            for _ in range(micro):
                x = torch.randn(BATCH, DIM)
                loss = model(x).pow(2).mean() / micro
                loss.backward()
            params = [p for p in model.parameters() if p.grad is not None]
            norms = {name: torch.linalg.vector_norm(p.grad.double()).item()
                     for name, p in model.named_parameters() if p.grad is not None}
            try:
                if step == own_code_raises_at:
                    raise Planted("the loop's own code raised")
                session.record_grads()
            except Exception as error:  # noqa: BLE001  the loop's monitoring never stops its training
                session.stop(error)
            total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in params]))
            coefficient = torch.clamp(MAX_NORM / (total + 1e-6), max=1.0)
            for p in params:
                p.grad.mul_(coefficient)
            before = [p.detach().clone() for p in model.parameters()]
            optimizer.step()
            if updates:
                session.record_updates(optimizer)
            optimizer.zero_grad(set_to_none=True)
            session.record_grad_norm(total, whole=True)
            flag = getattr(optimizer, "step_skipped", None)
            session.step(step=step, lr=[group["lr"] for group in optimizer.param_groups],
                         **({"skipped": flag} if isinstance(flag, torch.Tensor) else {}), microbatches=micro)
            seen[step] = {"grad_norms": norms, "total": sum(n * n for n in norms.values()) ** 0.5,
                          "moved": any(not torch.equal(b, p) for b, p in zip(before, model.parameters())),
                          "sizes": {name: ((p.detach() - b).double().norm() / p.numel() ** 0.5).item()
                                    for b, (name, p) in zip(before, model.named_parameters())}}
    except BaseException as error:
        session.__exit__(type(error), error, error.__traceback__)
        raise
    session.close()
    return seen, model


@torch.no_grad()
def _spiking(model):
    """An input on which the first block's linear layer gives one large value and zeros after its ReLU, so the
    block's LayerNorm output reaches the largest magnitude a LayerNorm of `DIM` features gives, sqrt(DIM - 1), above
    what the loop's own data reach: a warm-up on it leaves a mark on the first record's largest magnitude unless it
    is left out. Draws from no stream."""
    linear = model.blocks[0].linear
    target = torch.zeros(DIM)
    target[0] = 100.0
    return torch.linalg.solve(linear.weight, target - linear.bias)


def records(folder):
    lines = (folder / f"{RUN}.rank0.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if "step" in r and r.get("seq") is None]


def end(folder):
    path = folder / f"{RUN}.rank0.end.json"
    return json.loads(path.read_text()) if path.exists() else None


def test_each_update_is_recorded_with_the_loops_numbers_norms_before_clipping_and_rates(tmp_path):
    seen, _ = plain_loop(tmp_path, steps=6)
    got = records(tmp_path)
    assert [r["step"] for r in got] == [1, 2, 3, 4, 5, 6]
    for record in got:
        mine = seen[record["step"]]
        assert record["grad_norms"].keys() == mine["grad_norms"].keys()
        for name, norm in mine["grad_norms"].items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5)
        assert mine["total"] > 100 * MAX_NORM
        assert record["clip_grad_norm"] == pytest.approx(mine["total"], rel=1e-5)
        assert record["clip_grad_norm_whole"] is True
        assert record["lr"] == list(RATES)
        assert set(record["layers"]) == {"blocks.0", "blocks.1"}
    assert end(tmp_path)["outcome"] == "closed"


def test_a_total_is_marked_the_jobs_only_when_every_call_of_its_update_says_so(tmp_path):
    """A total reduced across ranks before it is recorded (`whole=True`) is the job's value, the same on every rank;
    the record says so (`clip_grad_norm_whole`) only when every `record_grad_norm` of the update did."""
    torch.manual_seed(0)
    model = Model()
    session = tensorquill.init(model, run_id=RUN, sink=tensorquill.JsonlSink(str(tmp_path / f"{RUN}.rank0.jsonl")),
                               auto_step=False, every=1, heartbeat_seconds=None, quiet=True)
    for step, calls in enumerate([(True,), (True, True), (True, False), (False, True), (False,)], start=1):
        model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
        for whole in calls:
            session.record_grad_norm(torch.tensor(3.0), whole=whole)
        session.step(step=step)
    session.close()
    marks = {r["step"]: r.get("clip_grad_norm_whole") for r in records(tmp_path)}
    assert marks == {1: True, 2: True, 3: None, 4: None, 5: None}


def test_a_resumed_loop_continues_its_numbering(tmp_path):
    _, model = plain_loop(tmp_path, steps=3)
    plain_loop(tmp_path, steps=3, start=3, model=model)
    assert [r["step"] for r in records(tmp_path)] == [1, 2, 3, 4, 5, 6]
    evidence = tensorquill.build_evidence([json.loads(line) for line in
                                           (tmp_path / f"{RUN}.rank0.jsonl").read_text().splitlines()])
    assert [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"] == []


def test_training_that_raises_closes_the_session_with_the_outcome(tmp_path):
    with pytest.raises(Planted):
        plain_loop(tmp_path, steps=6, raise_at=4)
    assert [r["step"] for r in records(tmp_path)] == [1, 2, 3]
    assert {k: end(tmp_path)[k] for k in ("outcome", "exception")} == {"outcome": "raised", "exception": "Planted"}


@pytest.mark.parametrize("as_errors", [False, True], ids=["warnings", "warnings-as-errors"])
def test_an_error_in_the_loops_own_code_stops_capture_with_one_warning_and_training_goes_on(tmp_path, caplog,
                                                                                            as_errors):
    (tmp_path / "reference").mkdir()
    _, reference = plain_loop(tmp_path / "reference", steps=6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if as_errors:
            warnings.filterwarnings("error", message="TensorQuill")
        (tmp_path / "stopped").mkdir()
        _, model = plain_loop(tmp_path / "stopped", steps=6, own_code_raises_at=3)
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)] + [
        r.getMessage() for r in caplog.records if r.name == "tensorquill" and r.levelname == "WARNING"]
    assert len(said) == 1 and "the loop's own code raised" in said[0], said
    for (name, value), mine in zip(reference.state_dict().items(), model.state_dict().values()):
        assert torch.equal(value, mine), name
    assert all(r["step"] < 3 for r in records(tmp_path / "stopped"))
    assert end(tmp_path / "stopped") is None
    assert (tmp_path / "stopped" / f"{RUN}.rank0.stop.json").exists()


def test_stop_on_a_closed_or_stopped_session_does_nothing_and_a_disabled_session_has_it(tmp_path):
    session = tensorquill.init(Model(), run_id=RUN, sink=tensorquill.JsonlSink(str(tmp_path / f"{RUN}.rank0.jsonl")),
                               auto_step=False, heartbeat_seconds=None, quiet=True)
    session.close()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.stop(Planted("after close"))
        tensorquill.init(Model(), enabled=False, quiet=True).stop(Planted("disabled"))
    assert [str(w.message) for w in caught if "TensorQuill" in str(w.message)] == []
    assert end(tmp_path)["outcome"] == "closed"


def test_with_update_sizes_each_applied_update_has_its_size_and_a_skipped_one_has_none(tmp_path):
    """The loop reads the update sizes after each step, before it clears the gradients, as the OLMo-core callback does
    from its optimizer step post-hook; the update the optimizer skipped has no size and nothing is said of it."""
    seen, _ = plain_loop(tmp_path, steps=6, skip_at={4}, updates=True)
    got = records(tmp_path)
    assert [r["step"] for r in got if "update_rms" not in r] == [4] and got[3]["step_skipped_by"] == "optimizer"
    for record in got:
        if record["step"] != 4:
            truth = seen[record["step"]]["sizes"]
            assert record["update_rms"] == pytest.approx(truth, rel=5e-4)
    assert all("update_not_read" not in r for r in got)


def test_a_skip_planted_in_an_optimizer_that_skips_by_a_factor_is_on_its_step_and_on_no_other(tmp_path):
    """The optimizer's own flag goes to `step` as a tensor; the record of the update the loop saw move no weight says
    skipped, by the optimizer, and every other record says applied."""
    seen, _ = plain_loop(tmp_path, steps=6, skip_at={4})
    assert [step for step, mine in seen.items() if not mine["moved"]] == [4]
    got = records(tmp_path)
    assert [(r["step"], r["step_skipped"], r.get("step_skipped_by")) for r in got] == [
        (step, not seen[step]["moved"], None if seen[step]["moved"] else "optimizer") for step in range(1, 7)]
    assert all(r["lr"] == list(RATES) for r in got)


def test_a_warm_up_inside_not_a_step_before_the_first_update_leaves_the_records_of_a_loop_without_it(tmp_path):
    """The warm-up's forward and backward (`_spiking`) before the first update and inside the marker, as the callback
    marks OLMo-core's dry run: every record equals that of the loop with no warm-up; outside the marker the first
    record keeps the warm-up's largest magnitude, so the comparison can fail."""
    kept = ("ts", "attempt", "data_wait", "step_time", "system")
    runs = {}
    for warm_up in ("marked", "unmarked", None):
        folder = tmp_path / str(warm_up)
        folder.mkdir()
        plain_loop(folder, steps=4, warm_up=warm_up)
        runs[warm_up] = [{k: v for k, v in r.items() if k not in kept} for r in records(folder)]
    assert [r["step"] for r in runs["marked"]] == [1, 2, 3, 4]
    assert runs["marked"] == runs[None]
    assert runs["unmarked"][0]["layers"] != runs[None][0]["layers"] and runs["unmarked"][1:] == runs[None][1:]


def test_each_record_says_how_many_microbatches_its_update_covered(tmp_path):
    """Stated at the step call as the callback states OLMo-core's split, an uneven last update included."""
    plain_loop(tmp_path, steps=6, microbatches=[2, 2, 3, 1, 2, 1])
    assert [r["microbatches"] for r in records(tmp_path)] == [2, 2, 3, 1, 2, 1]
