"""Lane AB2 of wave AB (Nov 20, 2026): `REPLICA_OBSERVATION_CONTRACT.md`, section 4a (D1), through a real
server, with records sent as the SDK sends them (`flight.send_file`, `record_to_row`): cases of
`attribution_cases.json` sent as one file per rank, and the run's `watchdog.json` holds the case's
attribution under `replica`, and keeps it over a restart of the server.

The run's `replica` comes from the judge beside the server (`_judge_harness.start_server`), which compares
the ranks with the Python functions and hands the result to the server. The cases of
`STEP_AND_EVIDENCE_CONTRACT.md` over records that this file once sent to the server's own detectors are
held in Python by `test_step_and_evidence_rules.py` and `test_step_and_evidence_contract.py`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow.flight")

from tensorquill.flight import send_file  # noqa: E402
from _judge_harness import start_server  # noqa: E402
from test_flight_e2e import BINARY  # noqa: E402

pytestmark = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")

FIXTURES = Path(__file__).parent / "fixtures"
ATTRIBUTION = json.loads((FIXTURES / "replica" / "attribution_cases.json").read_text())
FAST = ("--flush-steps", "50", "--flush-seconds", "0.2", "--watchdog-seconds", "0.5")


def _wait(what: str, read, seconds: float = 60.0):
    deadline = time.monotonic() + seconds
    while True:
        try:
            got = read()
            if got is not None:
                return got
        except (FileNotFoundError, ValueError, KeyError):
            pass
        assert time.monotonic() < deadline, f"the server did not write {what}"
        time.sleep(0.05)


# --- D1 ------------------------------------------------------------------------------------------

D1_CASES = ["three_ranks_two_to_one", "a_set_aside_later_attempt_does_not_vote", "one_clean_step_and_one_attributed"]


def _send_ranks(tmp_path: Path, server: Any, records: list[dict]) -> None:
    """One file per rank, each rank's records in the case's order (contract 1's), sent in turn."""
    for rank in sorted({r["rank"] for r in records}):
        file = tmp_path / f"r1.rank{rank}.jsonl"
        file.write_text("".join(json.dumps(r) + "\n" for r in records if r["rank"] == rank))
        assert send_file(file, server.endpoint, "r1", rank, timeout=30.0)


def _replica(store: Path, steps: int) -> dict | None:
    status = json.loads((store / "runs" / "r1" / "watchdog.json").read_text(encoding="utf-8"))
    replica = status.get("replica")
    complete = [e for e in (replica or {}).get("steps", ()) if e["coverage"] == "complete"]
    return replica if replica is not None and len(complete) >= steps else None


@pytest.mark.parametrize("case", D1_CASES)
def test_the_live_server_writes_attribution_and_keeps_it_over_a_restart(tmp_path, case):
    """The judge beside the server compares the ranks and hands the run's `replica` to the server, which
    writes it into the status. The restarted server is the binary alone, with no judge: the `replica` it
    writes can only be the one it took up from the store."""
    body = ATTRIBUTION["cases"][case]
    expected = body["expected"]
    complete = sum(1 for e in expected["coverage"] if e["coverage"] == "complete")
    store = tmp_path / "store"
    server = start_server(store, *FAST)
    try:
        _send_ranks(tmp_path, server, body["records"])
        replica = _wait("the replica result", lambda: _replica(store, complete))
        assert replica.get("attribution", []) == expected["attribution"]
        assert len(replica["replica_drift"]) == expected["incidents"]
    finally:
        assert server.terminate() == 0
    written = json.loads((store / "runs" / "r1" / "watchdog.json").read_text(encoding="utf-8"))["replica"]
    again = start_server(store, *FAST, "--no-detect")
    try:
        # The restarted server takes up what it wrote, and writes it again unchanged. (The stopped
        # server's last status says it is not running; the restarted one's first says it is.)
        def rewritten():
            status = json.loads((store / "runs" / "r1" / "watchdog.json").read_text(encoding="utf-8"))
            return status if status.get("server_running") is True else None

        status = _wait("the status after the restart", rewritten)
        assert status["replica"].get("attribution", []) == written.get("attribution", []) == expected["attribution"]
    finally:
        assert again.terminate() == 0
