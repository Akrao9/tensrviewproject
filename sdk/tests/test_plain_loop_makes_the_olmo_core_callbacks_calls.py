"""A plain PyTorch loop that makes every core call TensorQuill's OLMo-core callback makes, in the same places.

The loop accumulates two microbatches per update, steps by hand (`auto_step=False`) and numbers its updates from 1
as OLMo-core's `global_step` does. As OLMo-core's train module does, it clips with a total norm it computes itself
and never calls `torch.nn.utils.clip_grad_norm_`, so the total is TensorQuill's only through `record_grad_norm`.
The calls, in order: `init(model, auto_step=False, start_step=...)`; each update, `record_grads()` after the last
backward and before clipping, then after the optimizer's step `record_grad_norm(total)` and `step(step=n, lr=[...])`;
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


def plain_loop(folder, steps=6, *, start=0, raise_at=None, own_code_raises_at=None, model=None):
    """Train `steps` updates numbered `start + 1` on, recording into `folder`; returns what the loop itself read
    of each update before clipping: `{step: {"grad_norms": {...}, "total": ...}}` and the model."""
    torch.manual_seed(0)
    model = Model() if model is None else model
    groups = [{"params": list(model.blocks.parameters()), "lr": RATES[0]},
              {"params": list(model.head.parameters()), "lr": RATES[1]}]
    optimizer = torch.optim.AdamW(groups)
    session = tensorquill.init(model, run_id=RUN, sink=tensorquill.JsonlSink(str(folder / f"{RUN}.rank0.jsonl")),
                               auto_step=False, start_step=start, every=2, heartbeat_seconds=None, quiet=True)
    seen = {}
    try:
        for step in range(start + 1, start + steps + 1):
            if step == raise_at:
                raise Planted("training raised")
            for _ in range(MICRO):
                x = torch.randn(BATCH, DIM)
                loss = model(x).pow(2).mean() / MICRO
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
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            session.record_grad_norm(total)
            session.step(step=step, lr=[group["lr"] for group in optimizer.param_groups])
            seen[step] = {"grad_norms": norms, "total": sum(n * n for n in norms.values()) ** 0.5}
    except BaseException as error:
        session.__exit__(type(error), error, error.__traceback__)
        raise
    session.close()
    return seen, model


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
        assert record["lr"] == list(RATES)
        assert set(record["layers"]) == {"blocks.0", "blocks.1"}
    assert end(tmp_path)["outcome"] == "closed"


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
    assert [r["step"] for r in records(tmp_path / "stopped")] in ([], [1], [1, 2])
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
