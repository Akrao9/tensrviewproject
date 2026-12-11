"""A failure inside the capture while a step ends outside the optimizer hooks stops capture, never training
(Dec 11, 2026).

Since Dec 6, 2026 (6e7b2d77) the optimizer hooks stop capture with one warning when a callee raises. The other
places a step ends still raised the capture's own error out of the training loop: `session.step()` (and so
`session.record_step()`, which ends the step through it) with `auto_step=False`, and `scaler.update()` with `scaler=`, both before the scaler's own
update (`_scaler_before_update`, which reads the gradients no optimizer's step read) and after it
(`_scaler_after_update`, which ends the step). Found while reproducing the MPS `index_copy_` raise
(`test_capture_mps_rows.py`): its weight check, made where the step ends, raised out of `session.step()` when a
model's parameters were on two devices. Each now takes the step back, as before, and stops capture with one
warning; an exception that is not an `Exception` (KeyboardInterrupt) and one raised from a signal handler still come
out. Arguments are checked before, and a wrong one still raises.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture as C
from tensorquill.sink import MemorySink


def _fail(*args, **kwargs):
    raise NotImplementedError("an operator this device does not have")


def _parts():
    torch.manual_seed(0)
    return nn.ModuleDict({"a": nn.Linear(2, 2), "b": nn.Linear(2, 1)})


@pytest.mark.parametrize("ender", ["step", "record_step"])
def test_a_failing_weight_check_at_session_step_stops_capture_and_training_goes_on(monkeypatch, ender):
    monkeypatch.setattr(C.Session, "_record_weights", _fail)
    model = _parts()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, run_id="hand", sink=MemorySink(), heartbeat_seconds=None, auto_step=False,
                               capture="full", weights=1, every=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            model["a"](torch.ones(1, 2)).sum().backward()
            optimizer.step()
            getattr(session, ender)()
            optimizer.zero_grad()
    session.close()
    assert isinstance(session.writer_error, NotImplementedError)
    said = [str(w.message) for w in caught if "stopped capturing" in str(w.message)]
    assert len(said) == 1 and "NotImplementedError" in said[0]


def test_session_step_still_raises_for_a_wrong_argument():
    model = _parts()
    session = tensorquill.init(model, run_id="hand", sink=MemorySink(), heartbeat_seconds=None, auto_step=False)
    with pytest.raises(TypeError):
        session.step(step=1.5)
    session.close()


def test_session_step_still_lets_a_keyboard_interrupt_out(monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(C.Session, "_record_weights", interrupt)
    model = _parts()
    session = tensorquill.init(model, run_id="hand", sink=MemorySink(), heartbeat_seconds=None, auto_step=False,
                               capture="full", weights=1)
    model["a"](torch.ones(1, 2)).sum().backward()
    with pytest.raises(KeyboardInterrupt):
        session.step()
    session.close()


@pytest.mark.parametrize("where", ["_record_weights", "_read_rest"])
def test_a_failure_at_the_scalers_update_stops_capture_and_the_update_happens(monkeypatch, where):
    monkeypatch.setattr(C.Session, where, _fail)
    model = _parts()
    optimizers = [torch.optim.SGD(model[k].parameters(), lr=0.1) for k in ("b", "a")]
    scaler = torch.amp.GradScaler("cpu")
    session = tensorquill.init(model, run_id="scaled", sink=MemorySink(), heartbeat_seconds=None, scaler=scaler,
                               capture="full", weights=1, every=2)
    scales = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(3):
            for k, optimizer in zip(("b", "a"), optimizers):
                scaler.scale(model[k](torch.ones(1, 2)).sum()).backward()
                scaler.step(optimizer)
                optimizer.zero_grad()
            scaler.update()
            scales.append(float(scaler.get_scale()))
    session.close()
    assert isinstance(session.writer_error, NotImplementedError)
    assert len(scales) == 3
