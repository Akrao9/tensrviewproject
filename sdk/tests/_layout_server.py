"""The real server and the skips that the server's row-layout tests share (`test_lane_al2_server.py`,
`test_lane_al2b_scalars_server.py` and `test_lane_al2b_v2_under_v1.py`): each of their tests is
collected and skipped one by one without pyarrow or without the server binary."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

import pytest

from tensorquill.server_detect import find_binary

try:  # each test is collected and skipped without pyarrow (a module skipped whole collects nothing)
    import pyarrow as pa
    import pyarrow.flight as flight
    import pyarrow.parquet as pq
except ImportError:
    pa = flight = pq = None

BINARY = find_binary()
SKIPS = [
    pytest.mark.skipif(pa is None, reason="pyarrow is not installed"),
    pytest.mark.skipif(not BINARY or not os.path.isfile(BINARY), reason="tensorquill-server is not built"),
]


class Server:
    def __init__(self, store: Path) -> None:
        env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
        self.process = subprocess.Popen(
            [BINARY, "--listen", "127.0.0.1:0", "--store", str(store), "--watchdog-seconds", "0.5",
             "--flush-seconds", "0.2"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        line = self.process.stdout.readline()
        assert "listening on" in line, line + self.process.stderr.read()
        self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def close(self) -> str:
        self.process.send_signal(signal.SIGTERM)
        self.process.wait(30)
        err = self.process.stderr.read()
        self.process.stdout.close()
        self.process.stderr.close()
        return err
