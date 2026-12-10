"""Every line the sender says on standard error goes through one function of `flight_sender`, `_say_line`, which makes
the text and prints it inside one guard, so that saying a line never raises into the sender's thread or into training:
not with standard error closed, not with `sys.stderr` None, not with warnings turned into errors (`python -W error`),
and not when making the text raises. Until Dec 10, 2026 the guard was written out at each of the twenty places that
say a line; the comment audit found the copies, and this file holds the one function they became. The texts
themselves are compared by the tests of each notice (`test_sender_refused_run_id.py`, `test_flight_e2e.py` and the
others that read the sender's lines).
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import warnings
from pathlib import Path

from tensorquill.flight_sender import _say_line

SRC = str(Path(__file__).resolve().parents[1] / "src")


class _RaisesOnStr:
    def __str__(self) -> str:
        raise RuntimeError("no text")


def test_the_line_is_printed_as_made_with_its_newline(capsys):
    _say_line(lambda: "tensorquill: one line, as it was made.")
    said = capsys.readouterr()
    assert said.err == "tensorquill: one line, as it was made.\n"
    assert said.out == ""


def test_a_closed_stderr_says_nothing_and_never_raises(monkeypatch):
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stderr", closed)
    _say_line(lambda: "tensorquill: not said.")


def test_with_stderr_none_the_line_goes_where_print_sends_it_and_nothing_raises(monkeypatch, capsys):
    """`print(file=None)` writes to `sys.stdout`: the sender's lines did so before they shared one function, and do so
    still."""
    monkeypatch.setattr(sys, "stderr", None)
    _say_line(lambda: "tensorquill: said on stdout.")
    assert capsys.readouterr().out == "tensorquill: said on stdout.\n"
    monkeypatch.setattr(sys, "stdout", None)
    _say_line(lambda: "tensorquill: said nowhere.")


def test_a_text_that_cannot_be_made_says_nothing_and_never_raises(capsys):
    _say_line(lambda: f"tensorquill: {_RaisesOnStr()}")
    _say_line(lambda: "tensorquill: " + str(1 // 0))
    assert capsys.readouterr().err == ""


def test_warnings_as_errors_change_nothing(monkeypatch, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _say_line(lambda: "tensorquill: said under an error filter.")
        closed = io.StringIO()
        closed.close()
        monkeypatch.setattr(sys, "stderr", closed)
        _say_line(lambda: "tensorquill: not said.")
        monkeypatch.setattr(sys, "stderr", None)
        _say_line(lambda: "tensorquill: said on stdout.")
    assert capsys.readouterr().out == "tensorquill: said on stdout.\n"


def test_under_python_w_error_with_the_process_stderr_closed_and_then_none_nothing_raises():
    """In a process of its own run with `-W error`: the real standard error closed, then `sys.stderr` None and
    `sys.stdout` None. The process ends with status 0 and says what it reached on its own stdout descriptor."""
    script = (
        "import os, sys\n"
        "from tensorquill.flight_sender import _say_line\n"
        "sys.stderr.close()\n"
        "_say_line(lambda: 'tensorquill: closed.')\n"
        "sys.stderr = None\n"
        "_say_line(lambda: 'tensorquill: none.')\n"
        "sys.stdout.flush()\n"
        "sys.stdout = None\n"
        "_say_line(lambda: 'tensorquill: nowhere.')\n"
        "os.write(1, b'reached the end\\n')\n"
    )
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", "")}
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", script],
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, (done.stdout, done.stderr)
    assert done.stdout == "tensorquill: none.\nreached the end\n", done.stdout
