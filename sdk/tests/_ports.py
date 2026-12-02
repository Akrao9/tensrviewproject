"""A port for the TCPStore that rank 0, or torchrun's agent, listens on, and the attempt made again on a fresh port
when another process took the port first.

The tests find a free port by binding port 0 and closing the socket, and the store listens on it a moment later in
another process: another process can take the port in between. PyTorch then says "The server socket has failed to
listen on any local network address" with EADDRINUSE, rank 0 ends, and the other ranks wait for a store that never
comes up (once in CI, Dec 1, 2026: `test_replica_explicit_gather.py`, the `tcp` case of
`test_l5_ranks_on_different_device_types_all_skip_the_gather`). That is the harness's race, not what a test is about,
so the attempt is made again with a new port, `TRIES` attempts in all, and only for that error. Handing the store a
socket already listening, which leaves no gap, is not done: PyTorch 2.6, the floor, was not checked for it.

The example scripts do not import the tests, so `examples/fsdp_check.py` and `examples/megatron_routing_check.py` keep
their own copy of the same rule.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

import pytest

T = TypeVar("T")

# What PyTorch's TCPStore says when its port is taken; `port_taken` looks for any of them.
PORT_TAKEN = ("failed to listen on any local network address", "Address already in use", "EADDRINUSE")
TRIES = 3


class PortTaken(Exception):
    """Rank 0, or torchrun's agent, found its port taken: what it said."""


def free_port() -> int:
    """A port no socket was bound to when this was called, on 127.0.0.1."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def port_taken(said: str) -> bool:
    """Whether a process's output says its store's port was taken."""
    return any(words in said for words in PORT_TAKEN)


def _paths(folders: Sequence[Path]) -> set[Path]:
    """Every path under `folders`, the folders among them, that exists now."""
    found: set[Path] = set()
    for folder in folders:
        if folder.exists() or folder.is_symlink():
            found.add(folder)
            if folder.is_dir() and not folder.is_symlink():
                found.update(folder.rglob("*"))
    return found


def _clear_new(before: set[Path], folders: Sequence[Path]) -> None:
    """Remove what was made under `folders` since `before` was taken, deepest first. A file that was there before and
    was changed is left as it is."""
    for path in sorted(_paths(folders) - before, key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def with_a_port(attempt: Callable[[int], T], *, first: int | None = None, tries: int = TRIES,
                folders: Iterable[str | Path] = ()) -> T:
    """`attempt(port)`, made again with a new port while it raises `PortTaken`, `tries` attempts in all; the first
    attempt takes `first` when given. Before an attempt is made again, what the failed one made under `folders`
    (its work folder, its output folder) is removed, so the next attempt starts as the first did. Any other outcome,
    a failure among them, is the attempt's own. Fails the test when the port was taken every time."""
    said = ""
    watched = [Path(folder) for folder in folders]
    for n in range(tries):
        before = _paths(watched)
        try:
            return attempt(first if n == 0 and first is not None else free_port())
        except PortTaken as taken:
            said = str(taken)
            _clear_new(before, watched)
    pytest.fail(f"the store's port was taken {tries} times in a row (another process took each between its choice and"
                f" the listen); the last said: {said[-2000:]}")


def communicate(procs: Sequence[subprocess.Popen], timeout: float) -> list[str]:
    """Each rank's output, from `Popen` objects started with `stdout=PIPE` and text, rank 0's read first. When rank 0
    said its port was taken, the other ranks (which would wait for its store) are killed and `PortTaken` raised.
    `subprocess.TimeoutExpired` is the caller's, as from `communicate`."""
    first = procs[0].communicate(timeout=timeout)[0] or ""
    if procs[0].returncode != 0 and port_taken(first):
        for proc in procs[1:]:
            proc.kill()
            proc.communicate()
        raise PortTaken(first)
    return [first] + [(proc.communicate(timeout=timeout)[0] or "") for proc in procs[1:]]


def run_with_a_port(argv: Callable[[int], list[str]], *, folders: Iterable[str | Path] = (),
                    **run: Any) -> subprocess.CompletedProcess:
    """`subprocess.run(argv(port), **run)` with `capture_output` (a torchrun command whose `--master-port` is
    `port`), run again on a new port when it failed because the port was taken, after what it made under `folders`
    was removed (`with_a_port`)."""
    def attempt(port: int) -> subprocess.CompletedProcess:
        done = subprocess.run(argv(port), capture_output=True, text=True, **run)
        if done.returncode != 0 and port_taken((done.stdout or "") + (done.stderr or "")):
            raise PortTaken((done.stdout or "")[-2000:] + (done.stderr or "")[-2000:])
        return done
    return with_a_port(attempt, folders=folders)
