"""What a heartbeat carries: its own session's attempt (lane V1, C23) and the step at which capture
stopped (lane AD4, item 7).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from torch import nn

import tensorquill
from tensorquill import capture
from tensorquill.flight import Heartbeat


# ==== Lane V1 (wave V): C23 =======================================================================
# C23: a session's heartbeat carries that session's attempt, even when another session took an
# attempt in between. Failed on `main` at 66b52d7, except the guard: a counter set by hand still
# takes the newest attempt.


# --- C23: two sessions starting at once ---------------------------------------------------------------


def _beat() -> Heartbeat:
    """A `Heartbeat` with its attempt logic and no thread or connection (no pyarrow needed)."""
    beat = Heartbeat.__new__(Heartbeat)
    beat._counter = None
    beat.attempt = None
    beat._changed = threading.Event()
    beat.phase = "train"
    beat._pid = os.getpid()
    return beat


class BeatSink(tensorquill.MemorySink):
    """A sink whose heartbeat, when the session reaches for it, first lets `meanwhile` run."""

    def __init__(self, meanwhile=None) -> None:
        super().__init__()
        self._beat = _beat()
        self._meanwhile = meanwhile

    @property
    def heartbeat(self) -> Heartbeat:
        if self._meanwhile is not None:
            meanwhile, self._meanwhile = self._meanwhile, None
            meanwhile()
        return self._beat


def test_a_heartbeat_carries_its_own_session_attempt_when_another_was_taken_in_between():
    sink = BeatSink(meanwhile=capture._next_attempt)  # another session takes an attempt here
    session = tensorquill.init(nn.Linear(2, 1), sink=sink, every=1)
    assert sink._beat.attempt == session.attempt
    session.close()


def test_two_sessions_started_on_two_threads_each_beat_with_their_own_attempt():
    b_started = threading.Event()
    sessions: dict[str, object] = {}

    def start_b() -> None:
        sinks["b"] = BeatSink()
        sessions["b"] = tensorquill.init(nn.Linear(2, 1), run_id="run-b", sink=sinks["b"], every=1)
        b_started.set()

    def a_waits_for_b() -> None:
        other = threading.Thread(target=start_b)
        other.start()
        assert b_started.wait(30)
        other.join(30)

    sinks: dict[str, BeatSink] = {"a": BeatSink(meanwhile=a_waits_for_b)}
    sessions["a"] = tensorquill.init(nn.Linear(2, 1), run_id="run-a", sink=sinks["a"], every=1)
    try:
        assert sessions["a"].attempt != sessions["b"].attempt
        assert sinks["a"]._beat.attempt == sessions["a"].attempt
        assert sinks["b"]._beat.attempt == sessions["b"].attempt
    finally:
        for s in sessions.values():
            s.close()


def test_a_heartbeat_given_a_counter_by_hand_still_takes_the_newest_attempt():
    beat = _beat()
    attempt = capture._next_attempt()
    beat.counter = lambda: 0
    assert beat.attempt == attempt


# ==== Lane AD4 (wave AD): the writer's files, item 7 ==============================================
# The step at which capture stopped, on the heartbeat.


# --- Items 4 and 5: an in-process stand-in for the server, whose ending a test chooses -------

def _flight():
    return pytest.importorskip("pyarrow.flight")


def _wait(condition, timeout: float = 15.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        time.sleep(0.02)


# --- Item 7: the step at which capture stopped, on the heartbeat -----------------------------

@pytest.fixture
def beats():
    import json

    flight = _flight()

    class Beats(flight.FlightServerBase):
        def __init__(self) -> None:
            super().__init__("grpc://127.0.0.1:0")
            self.bodies: list[dict] = []

        def do_action(self, context, action):
            self.bodies.append(json.loads(action.body.to_pybytes()))
            return iter([])

    server = Beats()
    threading.Thread(target=server.serve, daemon=True).start()
    server.endpoint = f"grpc://127.0.0.1:{server.port}"
    yield server
    server.shutdown()


def _beat_after_stop(beats, *stop):
    from tensorquill.flight import Heartbeat

    beat = Heartbeat(beats.endpoint, "run", 0, interval=30.0, stack_seconds=None)
    beat.counter = lambda: 0  # the first beat goes at once
    try:
        _wait(lambda: len(beats.bodies) >= 1)
        before = dict(beats.bodies[-1])
        if stop:
            beat.stop_capture(*stop[:1], **({"step": stop[1]} if len(stop) > 1 else {}))
            _wait(lambda: any("capture_stopped" in body for body in beats.bodies))
        return before, [body for body in beats.bodies if "capture_stopped" in body][-1] if stop else None
    finally:
        beat.close()


def _case(name):
    import json

    cases = json.loads((Path(__file__).parent / "fixtures" / "rules" / "cases.json").read_text())
    return cases["cases"][name]["heartbeat"]


@pytest.mark.parametrize("case, step", [("capture_stopped_at_step_0", 0), ("capture_stopped_before_any_step", None)])
def test_capture_stopped_step_a_beat_carries_the_cases_keys(beats, case, step):
    """`capture_stopped_at_step_0` and `capture_stopped_before_any_step` (detector rules contract,
    part 7): the beat after `stop_capture("sink_error", step)` carries `capture_stopped` and
    `capture_stopped_step` as the case writes them: 0 and null stay apart."""
    before, after = _beat_after_stop(beats, "sink_error", step)
    expected = _case(case)
    assert "capture_stopped" not in before and "capture_stopped_step" not in before
    assert after["capture_stopped"] == expected["capture_stopped"]
    assert "capture_stopped_step" in after and after["capture_stopped_step"] == expected["capture_stopped_step"]
    assert (after["capture_stopped_step"] is None) is (step is None)


def test_capture_stopped_step_a_caller_that_passes_no_step_sends_null(beats):
    """The call site in `capture.py` passes no step until the merge changes it: its beats carry null."""
    _, after = _beat_after_stop(beats, "writer_behind")
    assert after["capture_stopped"] == "writer_behind" and after["capture_stopped_step"] is None


@pytest.mark.parametrize("bad", [True, -1, 2.0, "7"])
def test_capture_stopped_step_a_value_that_is_not_a_step_is_sent_as_null(beats, bad):
    _, after = _beat_after_stop(beats, "sink_error", bad)
    assert after["capture_stopped_step"] is None


def test_capture_stopped_step_later_beats_keep_the_first_stop(beats):
    from tensorquill.flight import Heartbeat

    beat = Heartbeat(beats.endpoint, "run", 0, interval=0.05, stack_seconds=None)
    beat.counter = lambda: 0
    try:
        beat.stop_capture("sink_error", 41)
        beat.stop_capture("close_timeout", 99)  # a second stop changes nothing
        _wait(lambda: sum("capture_stopped" in body for body in beats.bodies) >= 3)
        stopped = [body for body in beats.bodies if "capture_stopped" in body]
        assert all((b["capture_stopped"], b["capture_stopped_step"]) == ("sink_error", 41) for b in stopped)
    finally:
        beat.close()
