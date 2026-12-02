"""`Session.step`'s `step=` and `lr=`, and the largest step any call takes.

`step(step=...)` is checked by `log(step=)`'s rule (`capture._explicit_step`): a NumPy integer was
written as it came and JSON could not hold it, so capture stopped and the file had no line; a float,
a bool, a negative number or one past Int64 was written, and every reader then refused the whole
file. `log(step=)`, `init(start_step=)` and `step(step=)` take at most 2**63 - 1, the most the step
column's Int64 holds.
"""

from __future__ import annotations

import numbers
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import identity
from tensorquill.evidence import load_records
from tensorquill.sink import MemorySink

MOST = 2**63 - 1


class _Index:
    """An integer that is not an `int`, as a NumPy integer is: `numbers.Integral`."""

    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value

    __index__ = __int__


numbers.Integral.register(_Index)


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
    with warnings.catch_warnings():
        warnings.simplefilter("error")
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
