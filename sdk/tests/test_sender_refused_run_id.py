"""A run ID the server refuses for good stops the sender, said once, instead of being sent again for the rest of the
run. The server refuses a stream whose run ID holds a character other than letters, digits, '-', '_' and '.', or more
than 255 bytes, with INVALID_ARGUMENT at the stream's first message (`parse_descriptor` in `server/src/ingest.rs`).
No retry can change that, since every stream of the sender names the same run; before Dec 4, 2026 the sender tried
again at its backoff until the process ended. Other refusals of the same status (a batch the server cannot decode, a
batch metadata version it does not read) and every transient failure are retried as before
(`test_sender_malformed_batch.py`, `test_flight_e2e.py`). The local file stays the source of truth, and training
neither waits nor raises.

The tests run against the real binary; the server's own line for each refused stream ("a stream that named no run
ended in an error") counts the streams the sender opened.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

sys.path.insert(0, str(Path(__file__).parent))

from tensorquill import flight  # noqa: E402
from tensorquill.flight import FlightSender, RunIdRefused, offset_path, read_offset  # noqa: E402
from test_flight_e2e import BINARY, Server  # noqa: E402

needs_server = pytest.mark.skipif(BINARY is None, reason="tensorquill-server is not built")  # as test_flight_e2e.py says it

REFUSED_RUN = "has space"
SERVER_SAID = "a stream that named no run ended in an error"


def _lines(path: Path, run_id: str, steps: range) -> None:
    with open(path, "a", encoding="utf-8") as file:
        for step in steps:
            file.write(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": step, "ts": 1.0,
                                   "grad_norm": 0.5}) + "\n")


def test_the_sdks_copy_of_the_servers_run_id_refusal_is_the_start_of_the_servers_message():
    source = (Path(__file__).resolve().parents[2] / "server" / "src" / "ingest.rs").read_text(encoding="utf-8")
    found = re.findall(r'"(run_id may hold only[^"]*)"', source)
    assert found and all(text.startswith(flight.RUN_ID_REFUSED) for text in found), found


@needs_server
@pytest.mark.parametrize("run_id", [REFUSED_RUN, "r" * 256], ids=["a_space", "256_bytes"])
def test_a_refused_run_id_stops_the_sender_said_once_and_close_returns_false_at_once(tmp_path, capfd, run_id):
    server = Server(tmp_path / "store")
    try:
        path = tmp_path / "refused.rank0.jsonl"
        _lines(path, run_id, range(6))
        before = path.read_bytes()
        sender = FlightSender(path, server.endpoint, run_id, 0, backoff_base=0.02, backoff_cap=0.05)
        deadline = time.monotonic() + 15
        while sender._thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not sender._thread.is_alive(), "the sender kept trying a run ID the server refuses for good"
        time.sleep(1.0)  # at a backoff of 0.05 s, a sender still trying would open about twenty more streams
        assert isinstance(sender.last_error, RunIdRefused) and "for good" in str(sender.last_error)
        started = time.monotonic()
        assert sender.close(timeout=10) is False
        assert time.monotonic() - started < 1.0  # nothing is waited for
    finally:
        server.terminate()
    said = capfd.readouterr().err
    assert said.count(SERVER_SAID) == 1, said            # one stream, never opened again
    assert said.count("refused run ID") == 1, said       # said once by the sender
    assert "were not confirmed" not in said              # and the close adds no line of its own
    assert path.read_bytes() == before                   # the local file is as written
    assert read_offset(offset_path(path)) == 0           # and nothing counts as stored
    assert not (tmp_path / "store" / "runs").exists() or not any((tmp_path / "store" / "runs").iterdir())


@needs_server
def test_a_session_with_a_run_id_the_server_refuses_trains_on_and_keeps_its_file(tmp_path, monkeypatch, capfd):
    """Through `init`: a run ID with a space names its files and is taken here, and the server refuses it. Training
    neither waits nor raises, the sender stops after one stream, said once, and the local file has every step."""
    import torch

    import tensorquill

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    server = Server(tmp_path / "store")
    try:
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        session = tensorquill.init(model, run_id=REFUSED_RUN, every=5, endpoint=server.endpoint, quiet=True)
        for _ in range(20):
            optimizer.zero_grad()
            model(torch.randn(8, 4)).pow(2).mean().backward()
            optimizer.step()
            time.sleep(0.05)
        started = time.monotonic()
        session.close()
        assert time.monotonic() - started < 5.0
    finally:
        server.terminate()
    written = tensorquill.load_records(tmp_path / "tensorquill-out" / f"{REFUSED_RUN}.rank0.jsonl")
    assert [r["step"] for r in written] == list(range(20))
    said = capfd.readouterr().err
    assert said.count(SERVER_SAID) == 1, said
    assert said.count("refused run ID") == 1, said


class _SaysTheWords:
    """A stand-in server that ends every stream at its first message with the server's run ID refusal under `status`:
    "invalid" (INVALID_ARGUMENT, as the server sends it), "unavailable" or "internal"."""

    def __new__(cls, status: str):
        import pyarrow.flight as pa_flight

        errors = {"invalid": lambda text: __import__("pyarrow").ArrowInvalid(text),
                  "unavailable": pa_flight.FlightUnavailableError, "internal": pa_flight.FlightInternalError}

        class Server(pa_flight.FlightServerBase):
            def __init__(self) -> None:
                super().__init__("grpc://127.0.0.1:0")
                self.streams = 0

            def do_put(self, context, descriptor, reader, writer):
                self.streams += 1
                raise errors[status](flight.RUN_ID_REFUSED + ", and at most 255 bytes")

        server = Server()
        import threading

        threading.Thread(target=server.serve, daemon=True).start()
        return server


@pytest.mark.parametrize("status", ["invalid", "unavailable", "internal"])
def test_only_invalid_argument_with_the_words_stops_the_sender(tmp_path, status):
    """The words alone do not stop the sender: under UNAVAILABLE or INTERNAL it retries as for any outage."""
    server = _SaysTheWords(status)
    try:
        path = tmp_path / "w.rank0.jsonl"
        _lines(path, "w", range(3))
        sender = FlightSender(path, f"grpc://127.0.0.1:{server.port}", "w", 0, backoff_base=0.02, backoff_cap=0.05)
        time.sleep(1.5)
        if status == "invalid":
            assert not sender._thread.is_alive() and isinstance(sender.last_error, RunIdRefused)
            assert server.streams == 1
        else:
            assert sender._thread.is_alive() and not isinstance(sender.last_error, RunIdRefused)
            assert server.streams > 3, server.streams
        assert sender.close(timeout=0.5) is False
    finally:
        server.shutdown()
