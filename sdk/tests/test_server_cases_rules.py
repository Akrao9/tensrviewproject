"""The three `capture_stopped_*` cases of `fixtures/rules/cases.json` (part 7, the wire keys) through the
real `tensorquill-server`: each case's heartbeat is sent to a running server, and the rank's `capture_stopped`
in `watchdog.json` is held to the case, before and after a restart. The status is the server's own (its
watchdog), not a detector's.

The cases over records of the same file are held in Python by `test_detector_rules_cases.py` and
`test_detector_rules_contract.py`; `server/src/watchdog/capture_stopped_tests.rs` holds the same three
cases in Rust.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

CASES = json.loads((Path(__file__).parent / "fixtures" / "rules" / "cases.json").read_text())["cases"]
LIVE = ("capture_stopped_at_step_0", "capture_stopped_before_any_step", "capture_stopped_from_an_older_sender")


def differs(at: str, got: Any, expected: Any, out: list[str]) -> None:
    """Where `got` differs from `expected`: numbers to one part in 1e12, all else exactly."""
    number = (int, float)
    if isinstance(got, number) and isinstance(expected, number) and not isinstance(got, bool) \
            and not isinstance(expected, bool):
        if not math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12):
            out.append(f"{at}: {got} expected {expected}")
    elif isinstance(got, dict) and isinstance(expected, dict):
        for key in expected.keys() | got.keys():
            if key not in got:
                out.append(f"{at}.{key}: absent, expected {expected[key]}")
            elif key not in expected:
                out.append(f"{at}.{key}: {got[key]} not expected")
            else:
                differs(f"{at}.{key}", got[key], expected[key], out)
    elif isinstance(got, list) and isinstance(expected, list) and len(got) == len(expected):
        for index, (a, b) in enumerate(zip(got, expected)):
            differs(f"{at}[{index}]", a, b, out)
    elif got != expected:
        out.append(f"{at}: {got} expected {expected}")


# --- the live status: the step capture stopped at ------------------------------------------------

def _stopped(status: dict[str, Any]) -> dict[str, Any]:
    from test_lane_w2_attempt_order import rank0

    entry = dict(rank0(status)["capture_stopped"])
    assert isinstance(entry.pop("seconds"), (int, float)), entry  # how long ago: no case states it
    return entry


def _live_case(name: str, store: Path) -> list[str]:
    """One case's heartbeat sent to a running server, as written, after a beat and a few steps of
    its attempt; what differs in the rank's `capture_stopped` before and after a restart."""
    flight = pytest.importorskip("pyarrow.flight")
    from test_lane_w2_attempt_order import Server, Stream, rank0, rec, wait_status

    body = CASES[name]
    heartbeat, expected = body["heartbeat"], body["expected"]["status"]["capture_stopped"]
    run_id, attempt = heartbeat["run_id"], heartbeat["attempt"]

    def send(server: Server, payload: dict[str, Any]) -> None:
        client = flight.FlightClient(server.endpoint)
        try:
            action = flight.Action("heartbeat", json.dumps({**payload, "interval_seconds": 0.2}).encode())
            for _ in client.do_action(action, flight.FlightCallOptions(timeout=10.0)):
                pass
        finally:
            client.close()

    def ready(status: dict[str, Any]) -> bool:
        return rank0(status).get("capture_stopped") is not None

    wrong: list[str] = []
    server = Server(store)
    try:
        send(server, {k: v for k, v in heartbeat.items() if not k.startswith("capture_stopped")} | {"work": 0})
        stream = Stream(server.endpoint, attempt, run_id=run_id)
        stream.send([rec(attempt, step, run_id=run_id) for step in range(3)])
        send(server, heartbeat | {"work": 3})
        status = wait_status(store, ready, run_id=run_id)
        differs(f"{name}", _stopped(status), expected, wrong)
        stream.close()
    finally:
        server.kill()
    again = Server(store)
    try:
        status = wait_status(store, lambda s: s["written_at_ms"] >= again.started_ms and ready(s), run_id=run_id)
        assert status["written_at_ms"] >= again.started_ms, status
        differs(f"{name} after a restart", _stopped(status), expected, wrong)
    finally:
        again.stop()
    return wrong


def test_the_step_capture_stopped_at_reaches_the_status_and_survives_a_restart(tmp_path):
    """The three `capture_stopped_*` cases: step 0, null (none committed) and no `step` key (a sender
    older than the key) stay three different things in the status, and over a restart."""
    from test_lane_w2_attempt_order import BINARY

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    wrong = [why for name in LIVE for why in _live_case(name, tmp_path / name)]
    assert wrong == [], "\n".join(wrong)
