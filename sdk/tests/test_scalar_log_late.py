"""Lane AK-5: where a scalar logged outside a step is recorded; `step=` since wave AL.

The owner's decision of Nov 24 (planning/OPEN_BUGS.md, section 20): a scalar logged while the
session's phase is `"eval"`, or still pending when `close()` runs, is recorded on the newest step,
if that step is still in memory (the ring's last row, or the step kept back when the ring last
filled). A record already handed to the writer is never changed. With no step in memory the value
is left out, said once per session through the warning that never raises.

Moved by wave AL's lane AL-5 (`WAVE_AL_CONTRACT.md` sections 4.2 and Q5): the warning now shows the
call that records such a value, `session.log({...}, step=N)`, and that call writes protocol 5's
scalar-only record instead of raising `TypeError`; a dictionary key `"step"` stays an ordinary
scalar. The pins of the old text and of the refusal moved with it.

The two reproduction scripts of section 20 (`planning/repro/eval_scalar_step_repro.py` and
`eval_scalar_edge_cases.py`) are the first tests here, row by row, with the new results.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill.sink import JsonlSink, MemorySink


SDK = Path(__file__).resolve().parents[1]


REPO = SDK.parent


BASE = "e9b159888975a99c767b0c648279ec72eeef5fd7"  # the lane's base: lane AK-1's mirror, before AK-5


LEFT_OUT = "left out the scalar"  # the warning's words (wave AL, section Q5); it shows the explicit step= call


# ---- helpers ---------------------------------------------------------------------------------


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))


def _open(model: nn.Module, every: int = 2, sink=None, **kwargs):
    sink = MemorySink() if sink is None else sink
    options = dict(sink=sink, every=every, run_id="ak5", heartbeat_seconds=None, stack_seconds=None)
    options.update(kwargs)
    session = tensorquill.init(model, **options)
    return session, sink, torch.optim.SGD(model.parameters(), lr=0.01)


def _step(session, model, opt, value=None) -> float:
    loss = model(torch.randn(8, 4)).pow(2).mean()
    session.log({"train/loss": loss if value is None else value})  # before optimizer.step(): this step's
    loss.backward()
    opt.step()  # the TensorQuill step ends here (auto_step)
    opt.zero_grad()
    return loss.item()


def _by_step(records) -> dict[int, dict]:
    """The step records' scalars by step; a scalar-only record (wave AL, `step=`) is not a step."""
    return {r["step"]: r.get("scalars", {}) for r in records if r.get("record") != "scalars"}


def _on_disk(path: Path) -> list[int]:
    try:
        return [json.loads(line)["step"] for line in path.read_text().splitlines() if line.strip()]
    except FileNotFoundError:
        return []


def _wait_for(path: Path, steps: list[int], seconds: float = 10.0) -> list[int]:
    """The steps in the records file once the writer has written `steps` (or the deadline)."""
    deadline = time.monotonic() + seconds
    while _on_disk(path) != steps and time.monotonic() < deadline:
        time.sleep(0.02)
    return _on_disk(path)


def _left_out_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if LEFT_OUT in str(w.message)]


# ---- section 20's first table (eval_scalar_step_repro.py) --------------------------------------


def test_the_first_reproduction_script_row_by_row():
    model = _model()
    session, sink, opt = _open(model, every=2)
    for i in range(5):
        _step(session, model, opt)
        if i == 2:
            with session.phase("eval"):
                session.log({"eval/loss": 1.8})  # an evaluation after step 2
    session.log({"eval/final": 0.9})  # after the last step, before close()
    session.log({"x": 1.0}, step=500)  # wave AL: a scalar-only record at step 500, never a training step
    session.close()
    scalars = _by_step(sink.records)
    assert sorted(scalars) == [0, 1, 2, 3, 4]
    assert all("train/loss" in s for s in scalars.values())
    assert scalars[2]["eval/loss"] == 1.8 and "eval/loss" not in scalars[3]  # was step 3
    assert scalars[4]["eval/final"] == 0.9  # was in no record
    assert all("x" not in s and "step" not in s for s in scalars.values())
    assert [(r["step"], r["seq"], r["scalars"]) for r in sink.records if r.get("record") == "scalars"] == [
        (500, 0, {"x": 1.0})]


# ---- section 20's second table (eval_scalar_edge_cases.py) -------------------------------------


@pytest.mark.parametrize("then", ["step", "close"])
def test_a_slow_evaluation_at_a_ring_boundary(tmp_path, then):
    path = tmp_path / "slow.jsonl"
    model = _model()
    session, _, opt = _open(model, every=2, sink=JsonlSink(path))
    for i in range(4):
        _step(session, model, opt)  # every=2: the ring filled at step 1 and at step 3, which is kept back
    assert _wait_for(path, [0, 1, 2]) == [0, 1, 2]
    with session.phase("eval"):
        session.log({"eval/loss": 1.5})
        time.sleep(0.3)  # a slow validation: no timer moves step 3 out of memory
        assert _on_disk(path) == [0, 1, 2]
    assert _on_disk(path) == [0, 1, 2]
    if then == "step":
        _step(session, model, opt)
    session.close()
    scalars = _by_step(json.loads(line) for line in path.read_text().splitlines())
    assert scalars[3]["eval/loss"] == 1.5
    assert all("eval/loss" not in s for step, s in scalars.items() if step != 3)
    assert sorted(scalars) == ([0, 1, 2, 3, 4] if then == "step" else [0, 1, 2, 3])


def test_a_slow_evaluation_off_a_ring_boundary(tmp_path):
    path = tmp_path / "slow.jsonl"
    model = _model()
    session, _, opt = _open(model, every=2, sink=JsonlSink(path))
    for i in range(5):
        _step(session, model, opt)  # step 3 written when step 4 ended; step 4 is the ring's only row
    assert _wait_for(path, [0, 1, 2, 3]) == [0, 1, 2, 3]
    with session.phase("eval"):
        time.sleep(0.3)
        session.log({"eval/loss": 1.25})
        assert _on_disk(path) == [0, 1, 2, 3]
    _step(session, model, opt)
    session.close()
    scalars = _by_step(json.loads(line) for line in path.read_text().splitlines())
    assert scalars[4]["eval/loss"] == 1.25 and "eval/loss" not in scalars[5]


def test_flush_then_an_evaluation_is_left_out_with_one_warning(tmp_path):
    path = tmp_path / "flushed.jsonl"
    model = _model()
    session, _, opt = _open(model, every=50, sink=JsonlSink(path))
    for i in range(3):
        _step(session, model, opt)
    session.flush()
    assert _wait_for(path, [0, 1, 2]) == [0, 1, 2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with session.phase("eval"):
            session.log({"eval/loss": 1.8})  # step 2 is already written: no step in memory
            session.log({"eval/acc": 0.5})
    said = _left_out_warnings(caught)
    assert len(said) == 1
    assert "(an evaluation after flush())" in said[0]
    assert "session.log({'eval/loss': value}, step=2), the last step training finished" in said[0]
    _step(session, model, opt)
    session.close()
    scalars = _by_step(json.loads(line) for line in path.read_text().splitlines())
    assert sorted(scalars) == [0, 1, 2, 3]
    assert all("eval/loss" not in s and "eval/acc" not in s for s in scalars.values())  # was on step 3


@pytest.mark.parametrize("steps", [2, 0])
def test_a_baseline_evaluation_before_the_first_step_is_left_out(steps):
    model = _model()
    session, sink, opt = _open(model, every=50)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with session.phase("eval"):
            session.log({"eval/baseline": 2.5})
        session.log({"eval/baseline2": 2.0})  # pending at close too, when no step follows
        for _ in range(steps):
            _step(session, model, opt)
        session.close()
    said = _left_out_warnings(caught)
    assert len(said) == 1 and "eval/baseline" in said[0]
    assert "(a baseline evaluation)" in said[0]
    assert "session.log({'eval/baseline': value}, step=0), the step training starts at" in said[0]
    scalars = _by_step(sink.records)
    assert sorted(scalars) == list(range(steps))
    assert all("eval/baseline" not in s for s in scalars.values())  # was on step 0
    if steps:
        assert scalars[0]["eval/baseline2"] == 2.0  # logged in "train" before step 0: step 0's, as before


def test_values_left_out_never_raise_under_python_w_error(tmp_path):
    script = textwrap.dedent(
        f"""
        import torch, tensorquill
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        s = tensorquill.init(model, sink=tensorquill.JsonlSink({str(tmp_path / 'r.jsonl')!r}), every=50,
                             heartbeat_seconds=None, stack_seconds=None)
        with s.phase("eval"):
            s.log({{"eval/baseline": 2.5}})      # before the first step
        for _ in range(2):
            model(torch.randn(2, 4)).sum().backward(); opt.step(); opt.zero_grad()
        s.flush()
        with s.phase("eval"):
            s.log({{"eval/after_flush": 1.0}})   # no step in memory
        s.log({{"pending": 1.0}})                # pending at close after a flush
        s.close()
        print("ok")
        """
    )
    env = {**os.environ, "PYTHONPATH": str(SDK / "src")}
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into a failed import before TensorQuill runs. Only that message is let through; every other warning is an error.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", script],
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
    assert done.stderr.count(LEFT_OUT) == 1  # said once per session, on the tensorquill logger


def test_step_as_a_keyword_writes_a_scalar_only_record_and_a_step_key_is_a_scalar():
    """Wave AL (section 4.2): `step=` writes a scalar-only record; `step=None` is no step, the same as
    leaving `step=` out (the owner's decision, Nov 24), so its value is the step in progress's. A key
    `"step"` in the dictionary stays an ordinary scalar of the step."""
    model = _model()
    session, sink, opt = _open(model, every=50)
    session.log(eval_loss=1.8, step=500)
    session.log({"b": 2.0}, step=None)  # no step: the step in progress takes it
    session.log({"a": 1.0}, step=3)
    session.log({"step": 5})  # W&B users log a metric named step as a custom x-axis
    _step(session, model, opt)
    session.close()
    steps = [r for r in sink.records if r.get("record") != "scalars"]
    assert steps[0]["scalars"]["step"] == 5 and steps[0]["scalars"]["b"] == 2.0
    assert "eval_loss" not in steps[0]["scalars"] and "a" not in steps[0]["scalars"]
    assert [(r["step"], r["seq"], r["scalars"]) for r in sink.records if r.get("record") == "scalars"] == [
        (500, 0, {"eval_loss": 1.8}), (3, 1, {"a": 1.0})]


def test_the_package_passes_step_to_session_log_only_where_wave_al_put_it():
    """Searched when `step=` was refused (wave AK): no example, test or page passed it to `session.log`.
    Since wave AL two places in the package name the call: the Hugging Face callback's own, with no
    step in memory, and the left-out warning's text, which shows it. Since the OLMo-core callback (Dec 2026) a third
    does: OLMo-core hands its callbacks' `log_metrics(step, metrics)` the step each metric belongs to, often an
    update behind (collected every `metrics_collect_interval` updates, on its bookkeeping thread), so the callback
    logs them on that step, in one call and, when `log` refuses one value, a call a value, and its docstring shows the
    call. No example passes it. The pages (`README.md` and the guides) are not searched now: since wave AL they are
    meant to show the call."""
    import re

    # A call with a value for `step` (the refusal's own words, `step=...)`, are not a call).
    call = re.compile(r"session\.log\([^)]*\bstep\s*=\s*(?!\.\.\.)")
    found = []
    for path in list((SDK / "examples").rglob("*.py")) + list((SDK / "src").rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if call.search(line):
                found.append((path.relative_to(SDK).as_posix(), line.strip()))
    package = "src/tensorquill/"
    assert sorted(name for name, _ in found) == [f"{package}capture.py", f"{package}integrations/huggingface.py",
                                                 *[f"{package}integrations/olmo_core.py"] * 3]
    assert all("value}}, step={self._suggested_step()}" in line for name, line in found
               if name == f"{package}capture.py")
    assert all(line == "self.session.log(values, step=self.session._suggested_step())"
               for name, line in found if name == f"{package}integrations/huggingface.py")
    assert sorted(line for name, line in found if name == f"{package}integrations/olmo_core.py") == [
        "self.session.log(values, step=step, whole=whole)", "self.session.log({name: value}, step=step, whole=whole)",
        "when it runs one) are logged with `session.log(values, step=step)`: scalar rows on the step OLMo-core names,"]


# ---- what else the rule covers ----------------------------------------------------------------


def test_every_1_each_evaluation_lands_on_the_step_it_followed():
    model = _model()
    session, sink, opt = _open(model, every=1)
    for i in range(3):
        _step(session, model, opt)
        with session.phase("eval"):
            session.log({"eval/loss": float(i)})
    session.close()
    scalars = _by_step(sink.records)
    assert [scalars[i]["eval/loss"] for i in range(3)] == [0.0, 1.0, 2.0]


def test_set_phase_eval_as_the_callbacks_set_it():
    model = _model()
    session, sink, opt = _open(model, every=4)
    _step(session, model, opt)
    session.set_phase("eval")
    session.log({"eval/loss": 3.0})
    session.set_phase("train")
    _step(session, model, opt)
    session.close()
    assert _by_step(sink.records)[0]["eval/loss"] == 3.0 and "eval/loss" not in _by_step(sink.records)[1]


def test_an_evaluation_name_logged_twice_keeps_the_last_value():
    model = _model()
    session, sink, opt = _open(model, every=2)
    for i in range(2):
        _step(session, model, opt)  # step 1 kept back (held)
    with session.phase("eval"):
        session.log({"eval/loss": 1.0})
        session.log(**{"eval/loss": 0.5})
    _step(session, model, opt)
    with session.phase("eval"):
        session.log({"eval/loss": 2.0})
        session.log({"eval/loss": 1.5})  # step 2 in the ring, not held
    session.close()
    scalars = _by_step(sink.records)
    assert scalars[1]["eval/loss"] == 0.5 and scalars[2]["eval/loss"] == 1.5


def test_a_value_pending_at_close_does_not_replace_a_name_the_newest_step_holds():
    """A loop that logs its loss after `optimizer.step()` has every loss one step late and the last
    one pending at close. That pending value is not put over the newest step's own; a name the
    newest step does not hold is added."""
    model = _model()
    session, sink, opt = _open(model, every=2)
    losses = []
    for i in range(3):
        loss = model(torch.randn(8, 4)).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        session.log({"loss": float(i)})  # after the step: recorded on the next one
        losses.append(float(i))
    session.log({"eval/final": 0.25})
    session.close()
    scalars = _by_step(sink.records)
    assert "loss" not in scalars[0]
    assert scalars[1]["loss"] == 0.0 and scalars[2]["loss"] == 1.0  # not 2.0, the value pending at close
    assert scalars[2]["eval/final"] == 0.25


def test_a_stopped_session_writes_nothing_more_and_raises_nothing():
    class Failing(MemorySink):
        def write(self, records):
            raise OSError("disk gone")

    model = _model()
    session, sink, opt = _open(model, every=1, sink=Failing())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The stop is said on this thread, at a step after the writer thread has met the failing
        # write. Four quick steps did not always wait for that thread on a loaded machine, so the
        # steps go on until the session has stopped, with one deadline.
        deadline = time.monotonic() + 10
        while True:
            _step(session, model, opt)
            if session._stopped or time.monotonic() > deadline:
                break
            time.sleep(0.01)
        assert session._stopped
        warnings.simplefilter("error")
        with session.phase("eval"):
            session.log({"eval/loss": 1.0})
        session.log({"pending": 1.0})
        session.close()
    assert sink.records == []


def test_a_followers_loss_a_save_and_an_evaluation_share_the_held_step(tmp_path):
    """A follower optimizer's loss (`_add_to_newest`, the Lightning callback's path) and a save after
    the step (`_record_manifest`) still land on the step kept back, beside the evaluation."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    session, sink, _ = _open(model, every=2)
    lead = torch.optim.SGD(model[0].parameters(), lr=0.01)
    follower = torch.optim.SGD(model[1].parameters(), lr=0.01)
    expected = {}
    for i in range(2):
        first = model(torch.randn(8, 4)).pow(2).mean()
        session.log({"train/loss": first})
        first.backward()
        lead.step()  # the lead ends the TensorQuill step
        second = model(torch.randn(8, 4)).pow(2).mean()
        second.backward()
        follower.step()
        assert session._follows(follower)
        session._add_to_newest("train/loss", second.detach())
        lead.zero_grad()
        follower.zero_grad()
        expected[i] = first.item() + second.item()
    assert session._held is not None  # step 1 kept back
    session.checkpoint({"state_dict": model.state_dict()}, event="save")
    with session.phase("eval"):
        session.log({"eval/loss": 0.75})
        session._add_to_newest("eval/extra", torch.tensor(1.0))  # adds under eval too
    session.close()
    records = {r["step"]: r for r in sink.records}
    assert records[0]["scalars"]["train/loss"] == pytest.approx(expected[0], rel=1e-5)
    assert records[1]["scalars"]["train/loss"] == pytest.approx(expected[1], rel=1e-5)
    assert records[1]["scalars"]["eval/loss"] == 0.75 and records[1]["scalars"]["eval/extra"] == 1.0
    assert records[1]["checkpoint"]["save"]["after_step"] == 1
    assert "eval/loss" not in records[0]["scalars"] and "checkpoint" not in records[0]


def test_a_late_cpu_tensor_is_recorded_and_adds_no_transfer_outside_the_held_steps_write(monkeypatch):
    real_copy, real_rows = capture._cpu_copy, capture._scalars_to_cpu
    calls = []

    def counted(part):
        calls.append(1)
        return real_copy(part)

    def counted_rows(rows):
        calls.append(1)
        return real_rows(rows)

    monkeypatch.setattr(capture, "_cpu_copy", counted)
    monkeypatch.setattr(capture, "_scalars_to_cpu", counted_rows)

    def run(late: bool, every: int, n: int) -> tuple[list[int], dict]:
        calls.clear()
        model = _model()
        session, sink, opt = _open(model, every=every)
        for i in range(n):
            _step(session, model, opt, value=torch.tensor(float(i)))
        if late:
            with session.phase("eval"):
                session.log({"eval/loss": torch.tensor(0.5)})
        session.close()
        return list(calls), _by_step(sink.records)

    # Ring not full (every=4, three steps): the late tensor goes with the ring's own one transfer.
    plain, _ = run(False, 4, 3)
    late, scalars = run(True, 4, 3)
    assert late == plain and scalars[2]["eval/loss"] == 0.5
    # The newest step kept back (every=2): read again once when it is written, as a follower's loss is.
    plain, _ = run(False, 2, 2)
    late, scalars = run(True, 2, 2)
    assert late == plain + [1] and scalars[1]["eval/loss"] == 0.5


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_a_late_mps_tensor_is_not_read_when_it_is_logged():
    model = _model().to("mps")
    session = tensorquill.init(model, sink=MemorySink(), every=4, run_id="ak5-mps", heartbeat_seconds=None,
                               stack_seconds=None)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(2):
        loss = model(torch.randn(8, 4, device="mps")).pow(2).mean()
        session.log({"train/loss": loss})
        loss.backward()
        opt.step()
        opt.zero_grad()
    with session.phase("eval"):
        session.log({"eval/loss": torch.tensor(0.5, device="mps")})
    kept = session._ring_scalars[-1]["eval/loss"]
    assert isinstance(kept, torch.Tensor) and kept.device.type == "mps"  # a copy on the device, not read
    session.close()
    assert _by_step(session._sink.records)[1]["eval/loss"] == pytest.approx(0.5)


def test_a_compiled_step_that_logs_is_not_recompiled_by_an_evaluation():
    """Today the evaluation's value sits in the step-in-progress dictionary, whose emptiness the
    compiled step guards on, and the next compiled call recompiles."""
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    model = nn.Linear(4, 1)
    session, sink, opt = _open(model, every=2)
    counter = CompileCounter()

    @torch.compile(backend=counter, fullgraph=True)
    def forward(x):
        loss = model(x).pow(2).mean()
        session.log({"train/loss": loss})
        return loss

    for i in range(6):
        forward(torch.randn(8, 4)).backward()
        opt.step()
        opt.zero_grad()
        if i in (1, 2):
            with session.phase("eval"):
                session.log({"eval/x": float(i)})
    session.close()
    torch._dynamo.reset()
    assert counter.frame_count == 1
    scalars = _by_step(sink.records)
    assert scalars[1]["eval/x"] == 1.0 and scalars[2]["eval/x"] == 2.0


@pytest.mark.parametrize("every", [3, 1])
def test_a_compiled_evaluation_that_logs_compiles_once_and_lands_on_each_step(every):
    """`session.log` traced inside a compiled evaluation: the late path must not read the ring (its
    length, its step numbers, the held step), each a guard that changes at every step."""
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    model = nn.Linear(4, 1)
    session, sink, opt = _open(model, every=every)
    train_counter, eval_counter = CompileCounter(), CompileCounter()

    @torch.compile(backend=train_counter, fullgraph=True)
    def forward(x):
        loss = model(x).pow(2).mean()
        session.log({"train/loss": loss})
        return loss

    @torch.compile(backend=eval_counter, fullgraph=True)
    def evaluate(x):
        with torch.no_grad():
            loss = model(x).pow(2).mean()
        session.log({"eval/loss": loss, "eval/i": 1.0})
        return loss

    expected = {}
    for i in range(7):
        forward(torch.randn(8, 4)).backward()
        opt.step()
        opt.zero_grad()
        with session.phase("eval"):
            expected[i] = evaluate(torch.full((8, 4), float(i))).item()
    session.close()
    torch._dynamo.reset()
    assert train_counter.frame_count == 1 and eval_counter.frame_count == 1
    scalars = _by_step(sink.records)
    assert [scalars[i]["eval/loss"] for i in range(7)] == pytest.approx([expected[i] for i in range(7)])


def test_a_phase_left_behind_sends_the_next_steps_values_to_the_step_before():
    """Pinned as it is, for the owner: `set_phase("eval")` never set back. The next step's values,
    logged before its `optimizer.step()` ends the phase, are taken as late values of the newest step.
    The callbacks set the phase back; the Hugging Face one also does at each step's beginning."""
    model = _model()
    session, sink, opt = _open(model, every=4)
    _step(session, model, opt, value=1.0)
    session.set_phase("eval")
    _step(session, model, opt, value=2.0)  # ends the phase, after its value was logged
    _step(session, model, opt, value=3.0)
    session.close()
    scalars = _by_step(sink.records)
    assert scalars[0]["train/loss"] == 2.0 and "train/loss" not in scalars[1] and scalars[2]["train/loss"] == 3.0


# ---- a run that logs only before optimizer.step(): the same bytes as the base ----------------------


_FROZEN_RUN = textwrap.dedent(
    """
    import sys, time as real_time, types, torch
    from torch import nn
    import tensorquill
    from tensorquill import capture
    clock = types.SimpleNamespace(**{k: getattr(real_time, k) for k in dir(real_time) if not k.startswith("__")})
    clock.time = lambda: 1_790_000_000.0
    capture.time = clock
    capture._next_attempt = lambda: 1_790_000_000_000
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(sys.argv[1]), run_id="ak5", heartbeat_seconds=None,
                               stack_seconds=None, every=3)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for i in range(7):
        loss = model(torch.full((2, 4), float(i))).pow(2).mean()
        loss.backward()
        session.log({"loss": loss.detach(), "i": i})
        opt.step()
        opt.zero_grad()
    session.close()
    """
)


def test_a_run_that_logs_only_before_the_step_writes_the_same_bytes_as_the_base(tmp_path):
    # The comparison needs the lane's base commit. A shallow checkout (CI's) or a source tree with
    # no repository does not have it: the test is then a stated skip, not a failure.
    try:
        known = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", BASE + "^{commit}"], capture_output=True)
    except OSError:
        pytest.skip("git is not installed, so the lane's base commit cannot be read")
    if known.returncode != 0:
        pytest.skip(f"the lane's base commit {BASE[:7]} is not in this checkout (a shallow clone, or no repository)")
    base = tmp_path / "base"
    base.mkdir()
    archive = subprocess.run(["git", "-C", str(REPO), "archive", BASE, "sdk/src"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(base)], input=archive.stdout, check=True)
    out = {}
    for name, src in (("base", base / "sdk" / "src"), ("lane", SDK / "src")):
        env = {**os.environ, "PYTHONPATH": str(src)}
        path = tmp_path / f"{name}.jsonl"
        done = subprocess.run([sys.executable, "-c", _FROZEN_RUN, str(path)], capture_output=True, text=True,
                              env=env, timeout=180)
        assert done.returncode == 0, done.stderr
        out[name] = path.read_bytes()
    assert out["lane"].count(b"\n") == 7 and b'"loss"' in out["lane"]
    assert out["lane"] == out["base"]


# ==== Lane AL-5, change 1 =========================================================================
# Lane AL-5, change 1: a value logged late inside a compiled function, then a flush for a newly
# trainable parameter (`WAVE_AL_CONTRACT.md` section 4.8, row L1).
#
# Cases `scalar_compiled_late_before_unfreeze` (the fix), `scalar_eager_late_before_unfreeze` (the
# reference, kept) and `scalar_compiled_late_at_a_stop` (a stated limit, pinned).
#
# The rule the fix makes true: every path that hands the newest step to the writer drains
# `_late_traced` first, so a value in that buffer always belongs to a step not yet handed over. The
# drain is at the start of `Session._flush`, after its stop check, so `_take_unfrozen` (which writes
# the ring from the optimizer's pre-step hook before the step's gradients are read) drains too.


UNFROZEN = "frozen when the session started"


STOPPED = "no later step is written, nor a scalar still pending"  # the clause every cause's text shares (lane AR-7)


def _late_before_unfreeze(compiled: bool, every: int, unfreeze: bool = True):
    """The contract's scenario: the first layer frozen at `init`; steps 0 and 1, each followed by an
    evaluation under "eval" that logs `eval/x`; the layer made trainable before step 2, whose
    optimizer pre-step hook flushes the ring (`_take_unfrozen`) before step 2 ends.

    Returns the records, the value logged after step 1, the warnings and the compile counter (or
    None). Raises `RuntimeError` when the scenario is not reached, so a test cannot pass for a wrong
    reason."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    model[0].requires_grad_(False)
    sink = tensorquill.MemorySink()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    session = None

    def evaluate(x):
        with torch.no_grad():
            value = model(x).pow(2).mean()
        session.log({"eval/x": value})
        return value

    counter = None
    if compiled:
        from torch._dynamo.testing import CompileCounter

        torch._dynamo.reset()
        counter = CompileCounter()
        evaluate = torch.compile(evaluate, backend=counter, fullgraph=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, every=every, weights=1, updates=True, run_id="al5_late",
                                   heartbeat_seconds=None, stack_seconds=None)
        try:
            for step in range(3):
                if step == 2 and unfreeze:
                    model[0].requires_grad_(True)  # trainable now: this step's pre-step hook flushes the ring
                model(torch.randn(8, 4)).pow(2).mean().backward()
                opt.step()  # the TensorQuill step ends here (auto_step)
                opt.zero_grad()
                if step in (0, 1):
                    with session.phase("eval"):
                        logged = evaluate(torch.full((8, 4), float(step + 1))).item()
        finally:
            session.close()
            if compiled:
                torch._dynamo.reset()
    messages = [str(w.message) for w in caught]
    if compiled and counter.frame_count != 1:
        raise RuntimeError(f"the evaluation compiled {counter.frame_count} frames, not one")
    if unfreeze and sum(UNFROZEN in m for m in messages) != 1:
        raise RuntimeError(f"no flush for a newly trainable parameter: {messages}")
    return sink.records, logged, messages, counter


def _step_scalars(records, step):
    return next(r for r in records if r["step"] == step and r.get("record") != "scalars").get("scalars", {})


@pytest.mark.parametrize("every", [1, 4])
def test_a_compiled_late_value_reaches_its_step_before_an_unfreeze_flush(every):
    """`scalar_compiled_late_before_unfreeze`: on step 1's own record, as eagerly, with no left-out
    warning, the unfreeze said once, and the evaluation compiled once for both calls."""
    records, logged, messages, counter = _late_before_unfreeze(True, every)
    assert not [m for m in messages if LEFT_OUT in m]
    assert _step_scalars(records, 1).get("eval/x") == pytest.approx(logged)
    assert sum(UNFROZEN in m for m in messages) == 1
    assert counter.frame_count == 1
    # The value after step 0 is on step 0, and no record but step 1's holds the second value.
    assert "eval/x" in _step_scalars(records, 0)
    assert "eval/x" not in _step_scalars(records, 2)
    assert [r["step"] for r in records] == [0, 1, 2]


@pytest.mark.parametrize("every", [1, 4])
def test_the_eager_twin_still_reaches_its_step(every):
    """`scalar_eager_late_before_unfreeze`, the reference: unchanged by the fix."""
    records, logged, messages, _ = _late_before_unfreeze(False, every)
    assert not [m for m in messages if LEFT_OUT in m]
    assert _step_scalars(records, 1).get("eval/x") == pytest.approx(logged)
    assert sum(UNFROZEN in m for m in messages) == 1


@pytest.mark.parametrize("every", [1, 4])
def test_compiled_and_eager_write_the_same_scalars(every):
    """Compiling the evaluation changes nothing that is recorded: the eval value of each step is the
    same, compiled or not (the seed and inputs are fixed)."""
    eager, _, _, _ = _late_before_unfreeze(False, every)
    other, _, _, _ = _late_before_unfreeze(True, every)
    assert [r.get("scalars", {}).get("eval/x") for r in other] == pytest.approx(
        [r.get("scalars", {}).get("eval/x") for r in eager])


def test_the_drain_comes_after_the_stop_check_and_before_the_flush_writes():
    """The drain is in `_flush` itself, so any later caller that writes the newest step drains too:
    a compiled late value, then a direct `_flush(hold_newest=False)` (as `_take_unfrozen` calls it)."""
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=4, run_id="al5_flush", heartbeat_seconds=None,
                               stack_seconds=None)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    model(torch.randn(8, 4)).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()
    session._late_traced["eval/x"] = 0.5  # what a traced `_log_late` leaves
    session._flush(hold_newest=False)
    assert session._late_traced == {}
    session.close()
    assert sink.records[0]["scalars"]["eval/x"] == 0.5


@pytest.mark.parametrize("every", [1, 4])
def test_a_compiled_late_value_is_lost_with_its_step_at_a_stop(every):
    """`scalar_compiled_late_at_a_stop`, a stated limit: the compiled evaluation logs `eval/x` after
    step 1, then capture stops before step 1 is handed to the writer (the writer's sink failed, which
    the next step's end turns into a stop). Step 1 and its value are lost together; the stop's own
    warning is the one said, and no left-out warning."""
    from torch._dynamo.testing import CompileCounter

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    sink = tensorquill.MemorySink()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    session = None

    def evaluate(x):
        with torch.no_grad():
            value = model(x).pow(2).mean()
        session.log({"eval/x": value})
        return value

    torch._dynamo.reset()
    counter = CompileCounter()
    evaluate = torch.compile(evaluate, backend=counter, fullgraph=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, every=every, run_id="al5_stop", heartbeat_seconds=None,
                                   stack_seconds=None)
        try:
            for step in range(3):
                if step == 2:
                    # Step 0 is handed over and written at every=1 (step 1 ended it); then the sink fails,
                    # as the writer thread records it, before step 1 is handed over.
                    deadline = time.monotonic() + 10
                    while every == 1 and not sink.records and time.monotonic() < deadline:
                        time.sleep(0.01)
                    session._error = OSError("disk gone")
                model(torch.randn(8, 4)).pow(2).mean().backward()
                opt.step()
                opt.zero_grad()
                if step in (0, 1):
                    with session.phase("eval"):
                        evaluate(torch.full((8, 4), float(step + 1)))
        finally:
            session.close()
            torch._dynamo.reset()
    messages = [str(w.message) for w in caught]
    assert counter.frame_count == 1
    assert session._stopped
    assert [r["step"] for r in sink.records] == ([0] if every == 1 else [])
    assert not [r for r in sink.records if r["step"] == 1]
    assert not [m for m in messages if LEFT_OUT in m]
    stops = [m for m in messages if STOPPED in m]
    assert len(stops) == 1
