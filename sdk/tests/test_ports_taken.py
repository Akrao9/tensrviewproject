"""The tests' retry on a fresh port when another process took the TCPStore's port between its choice and the listen
(`_ports.py`): once in CI (Dec 1, 2026) the `tcp` case of
`test_replica_explicit_gather.py::test_l5_ranks_on_different_device_types_all_skip_the_gather` failed with EADDRINUSE.
Each harness that chooses such a port (rank 0's `tcp://` store, rank 0's `TCPStore`, a store the test holds,
torchrun's agent) is given a port taken on every address first, as the port was taken in CI, and must end as it does
on a free one, having chosen again. Other failures are not retried.
"""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import _ports

needs_dist = pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")


@pytest.fixture
def taken():
    """A port listened on, on every address: PyTorch's store listens on all of them, and on macOS a port taken on
    127.0.0.1 alone does not stop it."""
    try:
        sock = socket.socket(socket.AF_INET6)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        sock.bind(("::", 0))
    except OSError:  # no IPv6 here
        sock = socket.socket()
        sock.bind(("0.0.0.0", 0))
    with sock:
        sock.listen(1)
        yield sock.getsockname()[1]


@pytest.fixture
def chosen(monkeypatch, taken):
    """`_ports.free_port` gives the taken port first, then free ones; the ports it gave are listed."""
    given: list[int] = []
    real = _ports.free_port

    def choose() -> int:
        given.append(taken if not given else real())
        return given[-1]

    monkeypatch.setattr(_ports, "free_port", choose)
    return given


def _chose_again(chosen: list[int]) -> bool:
    """The taken port, then one more; or two more, when another process really took the second (once in CI, Dec 2,
    2026, under torchrun: three ports chosen and the job ended as on a free one, which is what the helper is for)."""
    return len(chosen) in (2, 3)


def test_with_a_port_retries_only_a_taken_port(monkeypatch):
    ports = iter(range(1001, 1100))
    monkeypatch.setattr(_ports, "free_port", lambda: next(ports))
    seen: list[int] = []

    def twice_taken(port: int) -> int:
        seen.append(port)
        if len(seen) < 3:
            raise _ports.PortTaken("EADDRINUSE")
        return port

    assert _ports.with_a_port(twice_taken) == 1003 and seen == [1001, 1002, 1003]
    seen.clear()

    def fails(port: int) -> int:
        seen.append(port)
        raise RuntimeError("something else")

    with pytest.raises(RuntimeError, match="something else"):
        _ports.with_a_port(fails, first=7)
    assert seen == [7]  # the given port first, and no retry for another error
    with pytest.raises(pytest.fail.Exception, match="taken 3 times in a row"):
        _ports.with_a_port(lambda port: (_ for _ in ()).throw(_ports.PortTaken("EADDRINUSE")))
    assert _ports.port_taken("The server socket has failed to listen on any local network address. EADDRINUSE")
    assert not _ports.port_taken("Connection reset by peer")


@needs_dist
def test_rank_zeros_tcp_store_in_the_explicit_gather(tmp_path, taken, monkeypatch):
    import test_replica_explicit_gather as g

    given: list[int] = []
    real = _ports.free_port
    monkeypatch.setattr(_ports, "free_port", lambda: given.append(real()) or given[-1])
    found = g._ranks(tmp_path, 2, g._DEVICES_BODY, {"devices": ["cpu", "meta"], "port": taken})
    assert [f["raised"] for f in found] == [None, None] and [f["steps"] for f in found] == [4, 4], found
    assert len(given) == 1 and given[0] != taken  # chosen again, once


@needs_dist
def test_rank_zeros_tcp_store_in_the_run_id_exchange(tmp_path, chosen):
    import test_run_id_ranks as r

    found = r._two_ranks(tmp_path, {"tcp": True}, {})
    assert found[0]["runs"][0]["run_id"] == found[1]["runs"][0]["run_id"], found
    assert _chose_again(chosen)


@needs_dist
def test_a_store_the_test_holds(chosen):
    import test_run_id_launch_exchange as x

    store, port = x._agent_store()
    store.set("k", "v")
    assert store.get("k") == b"v" and port == chosen[-1] and _chose_again(chosen)
    del store


_TINY = """
import torch.distributed as dist
dist.init_process_group("gloo")
dist.barrier()
print("rank", dist.get_rank(), "done", flush=True)
dist.destroy_process_group()
"""


@needs_dist
def test_torchruns_agent(tmp_path, chosen):
    script = tmp_path / "tiny.py"
    script.write_text(_TINY)
    done = _ports.run_with_a_port(
        lambda port: [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=2", "--master-addr",
                      "127.0.0.1", "--master-port", str(port), str(script)],
        timeout=240, cwd=tmp_path)
    # The two ranks' lines can interleave in torchrun's output.
    assert done.returncode == 0 and done.stdout.count("done") == 2, done.stdout[-3000:] + done.stderr[-3000:]
    assert _chose_again(chosen)


@needs_dist
def test_a_failure_that_is_not_the_port_is_not_retried(tmp_path, monkeypatch):
    calls: list[int] = []
    real = _ports.free_port
    monkeypatch.setattr(_ports, "free_port", lambda: calls.append(1) or real())
    script = tmp_path / "fails.py"
    script.write_text("import sys\nsys.exit('not the port')\n")
    done = _ports.run_with_a_port(lambda port: [sys.executable, str(script), str(port)], timeout=60)
    assert done.returncode != 0 and len(calls) == 1


def test_a_retry_starts_from_what_was_there_before_the_failed_attempt(tmp_path, monkeypatch):
    """What the failed attempt made under the folders given is removed before the next; what was there before stays."""
    ports = iter(range(2001, 2100))
    monkeypatch.setattr(_ports, "free_port", lambda: next(ports))
    (tmp_path / "keep.txt").write_text("before")
    (tmp_path / "old").mkdir()
    out = tmp_path / "out"
    seen: list[list[str]] = []

    def attempt(port: int) -> int:
        seen.append(sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")))
        if len(seen) == 1:
            (out / "rank0").mkdir(parents=True)
            (out / "rank0" / "result.json").write_text("{}")
            (tmp_path / "old" / "new.txt").write_text("made")
            (tmp_path / "keep.txt").write_text("changed")
            raise _ports.PortTaken("EADDRINUSE")
        return port

    assert _ports.with_a_port(attempt, folders=[tmp_path]) == 2002
    assert seen[1] == seen[0] == ["keep.txt", "old"]
    assert (tmp_path / "keep.txt").read_text() == "changed"  # a file that was there is left as the attempt left it
