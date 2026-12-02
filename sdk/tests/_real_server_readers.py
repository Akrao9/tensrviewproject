"""A real server of this tree for two reader test files (test_readers_through_a_real_server.py and
test_readers_attempt_order_across_readers.py): the binary the judge's lookup finds, the marks that skip a test
without it or without pyarrow, a records file written by hand, a server on a free port, a file sent to it by
one `FlightSender`, and the MCP series read from the store. Not a test file.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
from pathlib import Path

import pytest

from tensorquill import judge


BINARY = judge.find_binary()
needs_pyarrow = pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow is not installed")
needs_binary = pytest.mark.skipif(BINARY is None or not os.path.isfile(BINARY),
                                  reason="tensorquill-server is not built (TENSORQUILL_SERVER_BIN)")


def _write(path: Path, records: list[dict], tail: str = "") -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail)
    return path


class _Server:
    """A server of this tree on a free port, stopped with SIGTERM by `close`, which returns its stderr."""

    def __init__(self, store: Path) -> None:
        env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
        self.process = subprocess.Popen(
            [BINARY, "--listen", "127.0.0.1:0", "--store", str(store), "--flush-steps", "1",
             "--flush-seconds", "0.2", "--watchdog-seconds", "0.5"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        line = self.process.stdout.readline()
        assert "listening on" in line, line + self.process.stderr.read()
        self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def close(self) -> str:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        self.process.wait(30)
        said = self.process.stderr.read()
        self.process.stdout.close()
        self.process.stderr.close()
        return said


def _sent(tmp_path: Path, path: Path, run_id: str, batch_steps: int, attempt: int | None = None) -> Path:
    """`path` sent by one `FlightSender` cut at `batch_steps`, claiming `attempt`; the run's store folder."""
    from tensorquill import flight

    store = tmp_path / f"store-{run_id}"
    server = _Server(store)
    try:
        sender = flight.FlightSender(path, server.endpoint, run_id, 0, batch_steps=batch_steps,
                                     await_attempt=attempt is not None)
        if attempt is not None:
            sender.attempt = attempt
        assert sender.close(timeout=30.0) is True
        assert sender.acked_offset == path.stat().st_size
    finally:
        server.close()
    return store / "runs" / run_id


def _mcp_points(folder: Path, name: str) -> list[list]:
    from tensorquill.mcp_server import Source, get_series

    answer = get_series(Source(folder), {"kind": "scalar", "name": name})
    return [[step, value] for step, value in zip(answer["steps"], answer["values"]["value"])]
