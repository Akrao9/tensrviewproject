"""`Session.step`'s `step=` and `lr=`, and the largest step any call takes.

`step(step=...)` is checked by `log(step=)`'s rule (`capture._explicit_step`): a NumPy integer was
written as it came and JSON could not hold it, so capture stopped and the file had no line; a float,
a bool, a negative number or one past Int64 was written, and every reader then refused the whole
file. `log(step=)`, `init(start_step=)` and `step(step=)` take at most 2**63 - 1, the most the step
column's Int64 holds. `step(lr=...)` takes a single NumPy float or a CPU 0-d tensor as one value,
where it raised `TypeError` into training, and leaves a tensor that is not on the CPU unread.
"""

from __future__ import annotations

import logging
import numbers
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import identity
from tensorquill.evidence import load_records
from tensorquill.sink import MemorySink
from _said import nothing_said

MOST = 2**63 - 1


class _Index:
    """An integer that is not an `int`, as a NumPy integer is: `numbers.Integral`."""

    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value

    __index__ = __int__


class _Real:
    """A number that is not a `float`, as a NumPy float32 is: `numbers.Real`, and not iterable."""

    def __init__(self, value):
        self.value = value

    def __float__(self):
        return self.value


numbers.Integral.register(_Index)
numbers.Real.register(_Real)


def _session(sink):
    model = nn.Linear(2, 2)
    session = tensorquill.init(model, sink=sink, every=1, auto_step=False, heartbeat_seconds=None)
    return model, session


def _train(model, session, **step):
    model(torch.ones(1, 2)).sum().backward()
    session.step(**step)
    for p in model.parameters():
        p.grad = None


# ---- step(step=...) ------------------------------------------------------------------------------


@pytest.mark.parametrize("given", [_Index(7), 7], ids=["integral", "int"])
def test_an_integer_step_is_taken_and_written_as_an_int(given):
    sink = MemorySink()
    model, session = _session(sink)
    _train(model, session, step=given)
    _train(model, session)
    session.close()
    assert [r["step"] for r in sink.records] == [7, 8]
    assert all(type(r["step"]) is int for r in sink.records)
    for record in sink.records:
        identity.check(record)
    load_records(sink.records)


def test_a_numpy_integer_step_is_written_and_capture_goes_on():
    np = pytest.importorskip("numpy")
    sink = MemorySink()
    model, session = _session(sink)
    for i in range(3):
        _train(model, session, step=np.int64(10 + i))
    session.close()
    assert not session._stopped
    assert [r["step"] for r in sink.records] == [10, 11, 12]
    load_records(sink.records)


@pytest.mark.parametrize("bad, expected", [
    (True, TypeError), (2.0, TypeError), ("3", TypeError), (torch.tensor(3), TypeError),
    (-1, ValueError), (MOST + 1, ValueError),
], ids=["bool", "float", "text", "tensor", "negative", "past-int64"])
def test_a_step_that_is_no_valid_step_is_refused_at_the_call_before_anything_is_recorded(bad, expected):
    sink = MemorySink()
    model, session = _session(sink)
    _train(model, session)
    model(torch.ones(1, 2)).sum().backward()
    with pytest.raises(expected, match=r"^session\.step\(step=\.\.\.\): step must be"):
        session.step(step=bad)
    session.step()  # the same step, ended as the job would after the refusal
    session.close()
    assert not session._stopped
    assert [r["step"] for r in sink.records] == [0, 1]
    load_records(sink.records)


def test_the_largest_step_int64_holds_is_written_and_read():
    sink = MemorySink()
    model, session = _session(sink)
    _train(model, session, step=MOST)
    session.close()
    assert [r["step"] for r in sink.records] == [MOST]
    identity.check(sink.records[0])


def test_a_tensor_step_is_named_by_its_type_alone():
    sink = MemorySink()
    model, session = _session(sink)
    try:
        with pytest.raises(TypeError) as raised:
            session.step(step=torch.tensor(3))
        assert str(raised.value).endswith("not Tensor")
    finally:
        session.close()


def test_a_closed_session_still_returns_without_raising_for_a_wrong_step():
    sink = MemorySink()
    model, session = _session(sink)
    _train(model, session)
    session.close()
    with nothing_said():
        session.step(step=2.0)
    assert len(sink.records) == 1


# ---- the largest step of log(step=) and init(start_step=) ----------------------------------------


def test_log_refuses_a_step_past_int64_and_takes_the_largest():
    sink = MemorySink()
    model, session = _session(sink)
    try:
        with pytest.raises(ValueError, match=r"^session\.log\(\.\.\., step=\.\.\.\): step must be at most "
                                             + str(MOST)):
            session.log({"a": 1.0}, step=MOST + 1)
        assert session._scalar_records == []
        session.log({"a": 1.0}, step=MOST)
    finally:
        session.close()
    (record,) = [r for r in sink.records if r.get("seq") is not None]
    assert record["step"] == MOST
    identity.check(record)


def test_init_refuses_a_start_step_past_int64_before_anything_is_opened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=r"^start_step must be at most " + str(MOST)):
        tensorquill.init(nn.Linear(2, 2), run_id="r", heartbeat_seconds=None, start_step=MOST + 1)
    assert list(tmp_path.iterdir()) == []


# ---- step(lr=...) --------------------------------------------------------------------------------


def _lr_of(**step):
    sink = MemorySink()
    model, session = _session(sink)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing raises into training under `python -W error`
        _train(model, session, **step)
        _train(model, session, **step)
    session.close()
    return [r.get("lr") for r in sink.records]


@pytest.mark.parametrize("given", [_Real(0.25), torch.tensor(0.25), [torch.tensor(0.25)], 0.25, [0.25]],
                         ids=["real", "cpu-0d", "list-of-cpu-0d", "float", "list"])
def test_a_single_learning_rate_is_one_value(given):
    assert _lr_of(lr=given) == [[0.25], [0.25]]


def test_a_numpy_float32_learning_rate_is_one_value():
    np = pytest.importorskip("numpy")
    assert _lr_of(lr=np.float32(0.5)) == [[0.5], [0.5]]
    assert _lr_of(lr=np.array(0.5)) == [[0.5], [0.5]]


@pytest.mark.parametrize("given", [torch.tensor(0.25, device="meta"), [0.5, torch.tensor(0.25, device="meta")]],
                         ids=["alone", "in-a-list"])
def test_a_learning_rate_on_a_device_is_not_read_and_said_once(given, caplog):
    """A tensor that is not on the CPU is never read (that would be a device sync; meta stands in for a
    GPU here, as reading it raises): the records have no `lr`, and it is said once, logged under the
    error filter as every capture warning is."""
    with caplog.at_level(logging.WARNING, logger="tensorquill"):
        assert _lr_of(lr=given) == [None, None]
    said = [r.getMessage() for r in caplog.records if "session.step(lr=...)" in r.getMessage()]
    assert len(said) == 1 and "not on the CPU" in said[0]


def test_a_learning_rate_that_is_no_number_is_still_refused_at_the_call():
    sink = MemorySink()
    model, session = _session(sink)
    try:
        model(torch.ones(1, 2)).sum().backward()
        with pytest.raises(ValueError):
            session.step(lr="not a number")
        with pytest.raises(TypeError):
            session.step(lr=object())
        session.step(lr=0.1)
    finally:
        session.close()
    assert [r["lr"] for r in sink.records] == [[0.1]]


def test_a_manual_steps_own_warning_names_the_line_that_called_step():
    """`session.step()` reaches the step's end through the step account, one call further down than it did, and
    a warning given there still names the line that called `step()`: here the gradient norm that could not be read."""
    _, session = _session(MemorySink())
    session.record_grad_norm(torch.tensor(1.0, device="meta"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.step()
    session.close()
    said = [w for w in caught if "did not record a total gradient norm" in str(w.message)]
    assert len(said) == 1 and said[0].filename == __file__
