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


def test_values_logged_late_for_past_steps_are_scalar_rows_on_those_steps_marked_whole_when_told(tmp_path):
    """A framework hands its metrics over a few updates late, each for the update it was recorded at, as OLMo-core's
    `log_metrics` does every `metrics_collect_interval` updates. `log(values, step=n)` puts them on update n as a
    scalar-only row, never a step; `whole=True` marks values already reduced across ranks as the job's
    (`"whole": true` on the row), and a value the rank computed alone is logged without it."""
    torch.manual_seed(0)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATES[0])
    session = tensorquill.init(model, run_id=RUN, sink=tensorquill.JsonlSink(str(tmp_path / f"{RUN}.rank0.jsonl")),
                               auto_step=False, every=2, heartbeat_seconds=None, quiet=True)
    losses, pending = {}, {}
    for step in range(1, 7):
        loss = model(torch.randn(BATCH, DIM)).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        session.step(step=step)
        losses[step] = pending[step] = loss.item()
        if step % 3 == 0:
            for at in sorted(pending):
                session.log({"train/loss": pending[at]}, step=at, whole=True)
                session.log({"rank/own": float(at)}, step=at)
            pending.clear()
    session.close()
    rows = [json.loads(line) for line in (tmp_path / f"{RUN}.rank0.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records(tmp_path)] == [1, 2, 3, 4, 5, 6]
    forwarded = [r for r in rows if r.get("seq") is not None]
    assert [(r["step"], r["scalars"], r.get("whole")) for r in forwarded] == [
        row for at in range(1, 7) for row in ((at, {"train/loss": losses[at]}, True), (at, {"rank/own": float(at)}, None))]
    tensorquill.init(Model(), enabled=False, quiet=True).log({"x": 1.0}, step=1, whole=True)
    check = tensorquill.init(Model(), sink=tensorquill.MemorySink(), auto_step=False, heartbeat_seconds=None, quiet=True)
    with pytest.raises(ValueError, match="step="):
        check.log({"x": 1.0}, whole=True)
    with pytest.raises(TypeError, match="whole"):
        check.log({"x": 1.0}, step=1, whole="yes")
    check.close()


_THREADS = r'''
import json, queue, sys, threading
import torch, tensorquill

folder = sys.argv[1]
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 1))
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
session = tensorquill.init(model, run_id="threads", sink=tensorquill.JsonlSink(folder + "/threads.rank0.jsonl"),
                           auto_step=False, every=2, heartbeat_seconds=None, quiet=True)
ended, errors, logged = queue.Queue(), [], []

def bookkeeping():
    try:
        while (step := ended.get()) is not None:
            for k in range(3):
                session.log({f"m/{k}": step * 10.0 + k}, step=step, whole=k == 0)
                logged.append([step, k])
    except BaseException as error:
        errors.append(repr(error))

def during_close():
    try:
        step = 1000
        while not stop.is_set():
            session.log({"m/0": float(step)}, step=step)
            logged.append([step, 0])
            step += 1
    except BaseException as error:
        errors.append(repr(error))

thread = threading.Thread(target=bookkeeping)
thread.start()
for step in range(1, 301):
    model(torch.randn(4, 8)).pow(2).mean().backward()
    optimizer.step()
    optimizer.zero_grad()
    session.step(step=step)
    ended.put(step)
ended.put(None)
thread.join()
stop = threading.Event()
thread = threading.Thread(target=during_close)
thread.start()
while not any(step >= 1000 for step, _ in list(logged)):
    pass
before = len(logged)
session.close()
stop.set()
thread.join()
session.log({"m/0": 1.0}, step=10**9)
print(json.dumps({"errors": errors, "logged": logged, "before": before}))
'''


def test_a_second_thread_logging_past_steps_while_training_steps_flushes_and_closes_loses_nothing(tmp_path):
    """Under `python -W error`: a thread logs three rows for each update as soon as it has ended, while the training
    thread goes on stepping and flushing every second update, then logs without pause while the session closes.
    Nothing raises on either thread; every line of the file is whole; every row logged before `close()` was called
    is in it, on its step and with its mark, and none twice; a row logged while it closed is written or left out,
    and one logged after it is left out. The rows are never steps: the file holds exactly the 300 updates."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    source = str(Path(tensorquill.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])}
    done = subprocess.run([sys.executable, "-W", "error", "-c", _THREADS, str(tmp_path)], env=env, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    said = json.loads(done.stdout.splitlines()[-1])
    assert said["errors"] == []
    lines = (tmp_path / "threads.rank0.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["step"] for r in rows if r.get("seq") is None] == list(range(1, 301))
    written = [(r["step"], int(next(iter(r["scalars"])).split("/")[1])) for r in rows if r.get("seq") is not None]
    assert len(written) == len(set(written))
    logged = [tuple(item) for item in said["logged"]]
    assert set(logged[:said["before"]]) <= set(written) <= set(logged)
    for r in rows:
        if r.get("seq") is not None and r["step"] < 1000:
            (name, value), = r["scalars"].items()
            assert value == r["step"] * 10.0 + int(name.split("/")[1]) and r.get("whole") is (True if name == "m/0" else None)
    assert all(step < 10**9 for step, _ in written)


def _late_logging_run(folder, late=None, *, steps=4):
    """Four updates of the plain loop's model, each with its gradients, total norm and rates recorded; `late(session,
    step)` is called after each update's `step`. Returns the file's rows."""
    torch.manual_seed(0)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATES[0])
    folder.mkdir(parents=True, exist_ok=True)
    session = tensorquill.init(model, run_id=RUN, sink=tensorquill.JsonlSink(str(folder / f"{RUN}.rank0.jsonl")),
                               auto_step=False, every=2, heartbeat_seconds=None, quiet=True)
    for step in range(1, steps + 1):
        model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
        session.record_grads()
        total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in model.parameters()]))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        session.record_grad_norm(total, whole=True)
        session.step(step=step, lr=RATES[0])
        if late is not None:
            late(session, step)
    session.close()
    if late is not None:
        late(session, None)
    return [json.loads(line) for line in (folder / f"{RUN}.rank0.jsonl").read_text().splitlines()]


def _steps_only(rows):
    return [{k: v for k, v in r.items() if k not in ("ts", "attempt")} for r in rows if r.get("seq") is None]


@pytest.mark.parametrize("how", ["stopped", "closed"])
def test_values_logged_after_capture_stopped_or_closed_are_dropped_and_change_nothing(tmp_path, how):
    """A value logged for a past step once capture has stopped (after update 2) or the session has closed is dropped
    without a word, with or without `whole=True`: no row, and the evidence is that of the same run without those
    calls, so no step reads as lost for them."""

    def late(session, step):
        if how == "stopped" and step == 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                session.stop(Planted("the loop's own code raised"))
        if (how == "stopped" and step is not None and step >= 2) or (how == "closed" and step is None):
            session.log({"m": 1.0}, step=1)
            session.log({"m": 2.0}, step=2, whole=True)

    def quiet(session, step):
        if how == "stopped" and step == 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                session.stop(Planted("the loop's own code raised"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = _late_logging_run(tmp_path / "late", late)
    twin = _late_logging_run(tmp_path / "twin", quiet)
    assert [r for r in rows if r.get("seq") is not None] == []
    assert _steps_only(rows) == _steps_only(twin)
    assert tensorquill.build_evidence(rows) == tensorquill.build_evidence(twin)


def test_a_logged_name_tensorquill_uses_itself_is_kept_apart_from_its_own_value(tmp_path):
    """`log({"grad_norm": ..., "lr": ..., "step": ...}, step=2)`: the step records keep TensorQuill's own gradient
    norm, rate and step, and every detector reads those (no detector reads a scalar row), so the evidence is that of
    the run without the call; the logged values are the scalar row's, under their names. The MCP series of such a
    name shows the logged value at the step it was logged for, as it shows any scalar-only row's value over a step
    record's at the same step."""
    from tensorquill import mcp_server

    logged = {"grad_norm": -1.0, "lr": 9.0, "step": 77.0}
    rows = _late_logging_run(tmp_path / "late", lambda session, step: step == 3 and session.log(logged, step=2))
    twin = _late_logging_run(tmp_path / "twin")
    assert _steps_only(rows) == _steps_only(twin)
    assert [(r["step"], r["scalars"]) for r in rows if r.get("seq") is not None] == [(2, logged)]
    assert tensorquill.build_evidence(rows) == tensorquill.build_evidence(twin)
    path = tmp_path / "late" / f"{RUN}.rank0.jsonl"
    reply = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "get_series", "arguments": {"name": "grad_norm"}})
    series = json.loads(reply["result"]["content"][0]["text"])
    own = {r["step"]: r["grad_norm"] for r in _steps_only(twin)}
    assert dict(zip(series["steps"], series["values"]["value"])) == pytest.approx({**own, 2: -1.0}, rel=1e-5)


def test_thousands_of_names_in_one_call_and_a_new_name_every_call_are_all_written(tmp_path):
    """`log` sets no limit on names: 5,000 names in one call and 2,000 calls of one new name each, for past steps,
    are all in the file, each on its step."""
    many = {f"many/{n}": float(n) for n in range(5000)}

    def late(session, step):
        if step == 4:
            session.log(many, step=1)
            for n in range(2000):
                session.log({f"new/{n}": float(n)}, step=n % 4 + 1)

    rows = [r for r in _late_logging_run(tmp_path, late) if r.get("seq") is not None]
    assert rows[0]["step"] == 1 and rows[0]["scalars"] == many
    assert [(r["step"], r["scalars"]) for r in rows[1:]] == [(n % 4 + 1, {f"new/{n}": float(n)}) for n in range(2000)]


def test_a_writer_a_full_queue_behind_stops_capture_once_while_another_thread_logs(tmp_path, monkeypatch):
    """The writer is held until its queue is full while a second thread logs values for past steps without pause:
    capture stops with the one warning of a writer behind, training goes on, the second thread's calls before and
    after the stop raise nothing, and nothing is said again."""
    import threading
    import time

    from tensorquill import capture

    monkeypatch.setattr(capture, "QUEUE_STEPS", 2)
    release, done, errors = threading.Event(), threading.Event(), []

    class Slow(tensorquill.MemorySink):
        def write(self, records):
            release.wait(60)
            super().write(records)

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, sink=Slow(), run_id=RUN, auto_step=False, every=1, heartbeat_seconds=None,
                               stack_seconds=None, quiet=True)

    def bookkeeping():
        n = 0
        try:
            while not done.is_set():
                n += 1
                session.log({"m": float(n)}, step=n, whole=True)
        except BaseException as error:  # noqa: BLE001
            errors.append(repr(error))

    thread = threading.Thread(target=bookkeeping)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread.start()
        step, deadline = 0, time.monotonic() + 60
        while not session._stopped and time.monotonic() < deadline:
            step += 1
            model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            session.step(step=step)
        for _ in range(5):
            step += 1
            session.step(step=step)
        done.set()
        thread.join()
        release.set()
        session.close()
    told = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    assert session._stopped and errors == []
    assert len(told) == 1 and "behind training" in told[0], told
