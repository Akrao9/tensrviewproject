"""Where the records go, said on standard error: one line as a session starts (the records file and the
command that reads it) and the file again as it closes, on rank 0 only, never on standard output, never as
a warning, never raising (a missing, closed or broken standard error, `python -W error`). `init(quiet=True)`
or `TENSORQUILL_QUIET` leaves them out; an explicit `quiet=` wins over the variable.
"""

from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from _said import nothing_said
from tensorquill import environment

LAUNCHER_NAMES = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK")


@pytest.fixture
def folder(monkeypatch, tmp_path):
    for name in LAUNCHER_NAMES + (environment.QUIET_ENV, environment.DISABLED_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _train(session, model, steps=2):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        model(torch.randn(3, 2)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()


def _lines(text):
    return [line for line in text.splitlines() if line.startswith("TensorQuill:")]


def test_the_records_file_and_its_command_are_said_on_stderr_once_and_the_file_again_at_close(folder, capsys):
    model = nn.Linear(2, 1)
    with nothing_said():
        session = tensorquill.init(model, run_id="said", every=1)
        _train(session, model)
        session.close()
        session.close()
    out, err = capsys.readouterr()
    path = str(folder / "tensorquill-out" / "said.rank0.jsonl")
    records_dir = str(folder / "tensorquill-out")
    assert _lines(out) == []
    assert _lines(err) == [
        f"TensorQuill: recording run said to {path}. Read it with: python -m tensorquill {shlex.quote(path)}",
        f"TensorQuill: closed; the records of run said are in {path}. Open the page with: python -m tensorquill serve --records {shlex.quote(records_dir)} --ui",
    ]


def test_the_command_said_reads_the_records(folder, capsys):
    model = nn.Linear(2, 1)
    session = tensorquill.init(model, run_id="read-me", every=1)
    _train(session, model, steps=3)
    session.close()
    command = _lines(capsys.readouterr().err)[0].split("Read it with: ", 1)[1]
    assert command.startswith("python -m tensorquill ")
    done = subprocess.run([sys.executable, *shlex.split(command)[1:]], capture_output=True, text=True,
                          cwd=folder / "tensorquill-out", env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert done.returncode == 0, done.stderr
    assert "wrote evidence" in done.stdout


@pytest.mark.parametrize("how", ["argument", "variable"])
def test_quiet_leaves_the_lines_out(folder, capsys, monkeypatch, how):
    if how == "variable":
        monkeypatch.setenv(environment.QUIET_ENV, "1")
    session = tensorquill.init(nn.Linear(2, 1), run_id="hush", **({"quiet": True} if how == "argument" else {}))
    session.close()
    off = tensorquill.init(nn.Linear(2, 1), **({"quiet": True} if how == "argument" else {}), enabled=False)
    off.close()
    assert _lines(capsys.readouterr().err) == []


def test_an_explicit_quiet_wins_over_the_variable(folder, capsys, monkeypatch):
    monkeypatch.setenv(environment.QUIET_ENV, "1")
    tensorquill.init(nn.Linear(2, 1), run_id="loud", quiet=False).close()
    assert len(_lines(capsys.readouterr().err)) == 2
    monkeypatch.setenv(environment.QUIET_ENV, "0")
    tensorquill.init(nn.Linear(2, 1), run_id="hush", quiet=True).close()
    assert _lines(capsys.readouterr().err) == []


@pytest.mark.parametrize("value", ["yes", 1, "False"])
def test_quiet_takes_true_false_or_none_only(folder, value):
    with pytest.raises(ValueError, match="quiet must be True, False or None"):
        tensorquill.init(nn.Linear(2, 1), quiet=value)


def test_a_rank_other_than_zero_says_nothing_and_rank_zero_names_the_world(folder, capsys, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    tensorquill.init(nn.Linear(2, 1), run_id="two").close()
    assert _lines(capsys.readouterr().err) == []
    monkeypatch.setenv("RANK", "0")
    tensorquill.init(nn.Linear(2, 1), run_id="two").close()
    said = _lines(capsys.readouterr().err)
    assert len(said) == 2
    assert "recording run two, rank 0 of 2 (each rank writes a records file of its own) to " in said[0]
    assert said[1].startswith("TensorQuill: closed; the records of run two (rank 0) are in ")


def test_a_close_made_by_an_exception_leaves_the_closing_line_out(folder, capsys):
    """A job that ends with an exception prints its traceback, whose last line stays the last on stderr."""
    with pytest.raises(KeyError):
        with tensorquill.init(nn.Linear(2, 1), run_id="raised"):
            raise KeyError("boom")
    said = _lines(capsys.readouterr().err)
    assert len(said) == 1 and said[0].startswith("TensorQuill: recording run raised to ")


def test_a_job_that_ends_with_an_uncaught_exception_ends_stderr_with_its_traceback(folder):
    script = folder / "job.py"
    script.write_text(
        "import torch, tensorquill\n"
        "session = tensorquill.init(torch.nn.Linear(2, 1), run_id='uncaught')\n"
        "raise RuntimeError('boom in the job')\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_NAMES and not k.startswith("TENSORQUILL_")}
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=folder,
                          env={**env, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=120)
    assert done.returncode == 1 and done.stderr.rstrip().endswith("RuntimeError: boom in the job"), done.stderr
    assert len(_lines(done.stderr)) == 1


def test_a_sink_with_no_records_file_says_nothing(folder, capsys):
    tensorquill.init(nn.Linear(2, 1), sink=tensorquill.MemorySink()).close()
    assert _lines(capsys.readouterr().err) == []


def test_capture_off_is_said_once_on_rank_zero(folder, capsys, monkeypatch):
    tensorquill.init(nn.Linear(2, 1), enabled=False).close()
    assert _lines(capsys.readouterr().err) == [
        "TensorQuill: capture is off for this session (enabled=False): nothing is recorded."]
    monkeypatch.setenv(environment.DISABLED_ENV, "1")
    tensorquill.init(nn.Linear(2, 1))
    assert _lines(capsys.readouterr().err) == [
        f"TensorQuill: capture is off for this session ({environment.DISABLED_ENV} is set): nothing is recorded."]
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    tensorquill.init(nn.Linear(2, 1))
    assert _lines(capsys.readouterr().err) == []


@pytest.mark.parametrize("stream", ["none", "closed"])
def test_a_missing_or_closed_stderr_raises_nothing(folder, monkeypatch, stream):
    if stream == "none":
        monkeypatch.setattr(sys, "stderr", None)
    else:
        closed = io.StringIO()
        closed.close()
        monkeypatch.setattr(sys, "stderr", closed)
    model = nn.Linear(2, 1)
    with nothing_said():
        session = tensorquill.init(model, run_id="no-stderr", every=1)
        _train(session, model)
        session.close()
        tensorquill.init(model, enabled=False).close()
    assert (folder / "tensorquill-out" / "no-stderr.rank0.end.json").is_file()


def test_a_job_under_w_error_with_its_stderr_closed_trains_and_closes(folder):
    script = folder / "job.py"
    script.write_text(
        "import os, torch, tensorquill\n"
        "os.close(2)\n"
        "model = torch.nn.Linear(2, 1)\n"
        "session = tensorquill.init(model, run_id='closed-fd', every=1)\n"
        "opt = torch.optim.SGD(model.parameters(), lr=0.1)\n"
        "for _ in range(2):\n"
        "    model(torch.randn(3, 2)).sum().backward(); opt.step(); opt.zero_grad()\n"
        "session.close()\n"
        "print('trained')\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_NAMES and not k.startswith("TENSORQUILL_")}
    # PyTorch 2.6's first `torch.compiler.disable` call leaves a TemporaryDirectory that Python cleans up at exit
    # with a ResourceWarning, an error under -W error whose traceback, with no stderr, also exits 120 (measured on
    # 2.6.0, Dec 3, 2026; not on 2.15). It is ignored here, as the NumPy warning is.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-W",
                           "ignore::ResourceWarning", str(script)],
                          capture_output=True, text=True, cwd=folder, env={**env, "PYTHONPATH": os.pathsep.join(sys.path)},
                          timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "trained", done.stdout + done.stderr
    assert (folder / "tensorquill-out" / "closed-fd.rank0.end.json").is_file()


def test_the_lines_reach_stderr_and_not_stdout_of_a_job(folder):
    script = folder / "job.py"
    script.write_text(
        "import torch, tensorquill\n"
        "tensorquill.init(torch.nn.Linear(2, 1), run_id='streams').close()\n"
        "print('data')\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_NAMES and not k.startswith("TENSORQUILL_")}
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", str(script)],
                          capture_output=True, text=True, cwd=folder, env={**env, "PYTHONPATH": os.pathsep.join(sys.path)},
                          timeout=120)
    assert done.returncode == 0 and done.stdout == "data\n", done.stdout + done.stderr
    said = _lines(done.stderr)
    assert len(said) == 2 and said[0].startswith("TensorQuill: recording run streams to "), done.stderr
    file_part, page_part = said[1].rsplit(" are in ", 1)[1].split(". Open the page with: ", 1)
    assert Path(file_part) == (folder / "tensorquill-out" / "streams.rank0.jsonl").resolve()
    assert page_part == f"python -m tensorquill serve --records {shlex.quote(str((folder / 'tensorquill-out').resolve()))} --ui"
