"""Which detectors run, and which binary `serve` starts.

- The Rust detectors were retired in this version: `detectors="python"` is the default and only value of
  `build_evidence`, `watch` (one rank or `rank="all"`) and the command line (one read, `--watch`,
  `--rank all`); "rust" and "auto", which chose between the two engines, are refused with one line that says
  so (`evidence.RUST_RETIRED`), before anything is read or written. A library call starts no process.
- "The binary reports one protocol number, and the SDK checks it": `tensorquill.judge` finds the
  `tensorquill-server` binary `python -m tensorquill serve` starts (`TENSORQUILL_SERVER_BIN`, then beside the
  interpreter, then `PATH`), asks it its protocol once per file, and refuses any number but `PROTOCOL`, which
  is the same in `server/src/main.rs`. What `serve` does with a refusal is in test_serve_command.py.

`tests/test_packaging.py` holds the dependency and the `tensorquill-mcp` script.

Only one test needs the built binary (it asks the real one its number); the rest use stand-in programs that
answer `protocol`, and a lookup beside the interpreter pointed at folders of the test's own.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path

import pytest

import tensorquill
import tensorquill.evidence as ev
from tensorquill import judge

ROOT = Path(__file__).resolve().parents[2]
REAL = judge.find_binary()
stand_ins = pytest.mark.skipif(os.name == "nt", reason="the stand-in binaries are shell scripts")


def collapse(steps: int = 40) -> list[dict]:
    """A router that sends nearly everything to one expert from step 20: `moe_imbalance`."""
    return [
        {"schema_version": 1, "run_id": "auto", "rank": 0, "attempt": 1, "step": step, "ts": 1000.0 + step,
         "moe": {"router": [250] * 8 if step < 20 else [1930, 10, 10, 10, 10, 10, 10, 10]},
         "moe_top_k": {"router": 1}}
        for step in range(steps)
    ]


def stand_in(path: Path, protocol_lines: str, rest: str = "exit 3") -> Path:
    """A program that answers `protocol` with `protocol_lines` (shell) and anything else with `rest`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nif [ "$1" = protocol ]; then\n{protocol_lines}\nfi\n{rest}\n', encoding="utf-8")
    path.chmod(0o755)
    return path


def speaks(path: Path, number: int) -> Path:
    return stand_in(path, f"echo {number}; exit 0")


@pytest.fixture
def nowhere(monkeypatch, tmp_path):
    """No binary by any of the three ways: not named, not beside the interpreter, not on PATH."""
    monkeypatch.delenv(judge.BINARY_ENV, raising=False)
    monkeypatch.setattr(judge, "_beside_interpreter", lambda: None)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    return empty


def run_main(monkeypatch, capsys, *argv: str) -> tuple[int, str, str]:
    """`python -m tensorquill <argv>` in this process: exit status, standard output, standard error."""
    monkeypatch.setattr(sys, "argv", ["tensorquill", *map(str, argv)])
    status = 0
    try:
        ev.main()
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else 1
    out = capsys.readouterr()
    return status, out.out, out.err


def capture(tmp_path: Path) -> Path:
    path = tmp_path / "run.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in collapse()), encoding="utf-8")
    return path


def store(tmp_path: Path) -> Path:
    """A run folder of a server's store with one rank and no report: what `rank="all"` reads."""
    run = tmp_path / "store" / "runs" / "auto"
    (run / "rank=0").mkdir(parents=True)
    return run


# --- the Rust detectors were retired: "rust" and "auto" are refused everywhere ---------------------

RETIRED = ["rust", "auto"]


def test_server_binary_is_refused_by_watch_at_once_as_build_evidence_refuses_it(tmp_path):
    """`server_binary=` went with the Rust detectors. `build_evidence` refuses it as Python refuses any keyword it does
    not take; `watch` says the same at its start, before any look, for a file that is not there yet and for the
    all-ranks view (before, it was taken and raised TypeError only at the first look that had records)."""
    with pytest.raises(TypeError) as built:
        ev.build_evidence([], server_binary="x")
    assert str(built.value) == "build_evidence() got an unexpected keyword argument 'server_binary'"
    for rank in (None, "all"):
        with pytest.raises(TypeError) as watched:
            ev.watch(tmp_path / "not-yet.jsonl", tmp_path / "out.json", polls=1, rank=rank, server_binary="x")
        assert str(watched.value) == "watch() got an unexpected keyword argument 'server_binary'"
    assert not (tmp_path / "out.json").exists()


def test_a_detectors_value_that_names_no_engine_is_refused_naming_the_one_value():
    """Not "rust" or "auto" but a name no engine ever had ("server", "", None): refused before anything is read,
    with the one value allowed, by build_evidence, watch and the all-ranks watcher alike."""
    for asked in ("server", "", None):
        with pytest.raises(ValueError, match=re.escape(f"detectors must be 'python', not {asked!r}")):
            ev.build_evidence([], detectors=asked)
        with pytest.raises(ValueError, match=re.escape(f"detectors must be 'python', not {asked!r}")):
            ev.watch("nowhere.jsonl", polls=1, detectors=asked)
        with pytest.raises(ValueError, match=re.escape(f"detectors must be 'python', not {asked!r}")):
            ev.watch("nowhere", polls=1, rank="all", detectors=asked)


@pytest.mark.parametrize("asked", RETIRED)
def test_build_evidence_refuses_the_retired_detectors_and_reads_nothing(tmp_path, asked):
    missing = tmp_path / "not-read.jsonl"  # never opened: the refusal comes first
    for source in (collapse(), missing):
        with pytest.raises(ValueError) as refused:
            tensorquill.build_evidence(source, detectors=asked)
        assert str(refused.value) == f"detectors={asked!r}: {ev.RUST_RETIRED}"
    assert ev.RUST_RETIRED.startswith("the Rust detectors were retired in this version")
    assert tensorquill.build_evidence(collapse(), detectors="python") == tensorquill.build_evidence(collapse())


@pytest.mark.parametrize("asked", RETIRED)
def test_a_watcher_of_one_rank_or_of_all_refuses_them_before_its_first_look(tmp_path, asked):
    path, run = capture(tmp_path), store(tmp_path)
    for source, options in ((path, {}), (run, {"rank": "all"})):
        looked = []
        with pytest.raises(ValueError, match=re.escape(ev.RUST_RETIRED)):
            ev.watch(source, tmp_path / "out.json", interval=0.0, polls=1, detectors=asked,
                     on_update=lambda *a: looked.append(a), **options)
        assert looked == [] and not (tmp_path / "out.json").exists()
    # The Python detectors, asked for by name, are the default's.
    written = ev.watch(path, tmp_path / "python.json", interval=0.0, polls=1, detectors="python")
    assert [i["kind"] for i in json.loads(Path(written).read_text())["incidents"]] == ["moe_imbalance"]


@pytest.mark.parametrize("asked", RETIRED)
@pytest.mark.parametrize("form", ["one-read", "watch", "rank-all", "rank-all-watch"])
def test_the_command_line_refuses_them_with_one_line_and_writes_nothing(tmp_path, monkeypatch, capsys, asked, form):
    path, run = capture(tmp_path), store(tmp_path)
    monkeypatch.setattr(ev, "watch", lambda *a, **k: pytest.fail("the watcher was started"))
    source = run if form.startswith("rank-all") else path
    flags = {"one-read": [], "watch": ["--watch"], "rank-all": ["--rank", "all"],
             "rank-all-watch": ["--rank", "all", "--watch"]}[form]
    status, out, err = run_main(monkeypatch, capsys, source, *flags, "--detectors", asked)
    assert (status, out) == (2, "")
    assert err.splitlines() == [f"tensorquill: detectors={asked!r}: {ev.RUST_RETIRED}"]
    assert "Traceback" not in err
    assert not list(tmp_path.rglob("*.evidence.json")) and sorted(p.name for p in run.iterdir()) == ["rank=0"]


def test_the_command_line_takes_detectors_python_and_it_is_the_default(tmp_path, monkeypatch, capsys):
    path = capture(tmp_path)
    for name, typed in (("default", ()), ("python", ("--detectors", "python"))):
        status, out, err = run_main(monkeypatch, capsys, path, "-o", tmp_path / f"{name}.json", *typed)
        assert (status, err) == (0, "") and "wrote evidence" in out
    default, python = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ("default", "python"))
    assert default == python and "detectors" not in python
    assert [i["kind"] for i in python["incidents"]] == ["moe_imbalance"]


def test_watch_asks_the_watcher_for_python_whatever_is_typed(tmp_path, monkeypatch, capsys, nowhere):
    path = capture(tmp_path)
    asked = []
    monkeypatch.setattr(ev, "watch", lambda *a, **options: asked.append(options.get("detectors", "python")))
    for typed in ((), ("--detectors", "python")):
        status, out, err = run_main(monkeypatch, capsys, path, "--watch", *typed)
        assert (status, err) == (0, "") and out.startswith("watching ")
    assert asked == ["python", "python"]


def test_a_library_call_keeps_the_python_detectors_and_starts_no_process(tmp_path, monkeypatch):
    """`build_evidence` and `watch` run the detectors here, whatever is installed: the same evidence on every
    machine, and nothing started. (The MCP server relies on it.)"""

    def no_process(*args, **kwargs):
        raise AssertionError(f"a process was started: {args}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evidence = tensorquill.build_evidence(collapse())
        path = capture(tmp_path)
        written = ev.watch(path, interval=0.0, polls=1)
    assert "detectors" not in evidence and [i["kind"] for i in evidence["incidents"]] == ["moe_imbalance"]
    assert "detectors" not in json.loads(written.read_text())


@pytest.mark.filterwarnings("error::ResourceWarning")
@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_watch_with_detectors_python_runs_without_the_binary(tmp_path, nowhere):
    """The real command, as a process: it watches, writes the evidence, and is stopped from outside. Both of its
    pipes are closed once read: one left to the collector is a ResourceWarning, which fails this test."""
    path = capture(tmp_path)
    env = {**os.environ, "PATH": str(nowhere), "PYTHONPATH": os.pathsep.join(
        [str(ROOT / "sdk" / "src"), *filter(None, [os.environ.get("PYTHONPATH")])])}
    env.pop(judge.BINARY_ENV, None)
    child = subprocess.Popen(
        [sys.executable, "-m", "tensorquill", str(path), "--watch", "--interval", "0.1", "--detectors", "python"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp_path, env=env,
    )
    try:
        lines = []
        for line in child.stdout:
            lines.append(line)
            if line.startswith("updated "):
                break
    finally:
        child.terminate()
        child.wait(timeout=30)
        err = child.stderr.read()
        child.stdout.close()
        child.stderr.close()
    assert lines[0].startswith("watching ") and "Traceback" not in err and "warning" not in err
    evidence = json.loads(path.with_suffix(".evidence.json").read_text())
    assert "detectors" not in evidence and [i["kind"] for i in evidence["incidents"]] == ["moe_imbalance"]


def test_the_all_ranks_view_runs_no_detector_and_asks_for_no_binary(tmp_path, monkeypatch, capsys, nowhere):
    """`--rank all` reads each rank's report from its server and judges nothing here, so it never looks for
    a binary, with `--watch` or without."""
    monkeypatch.setattr(judge, "find_binary", lambda *a, **k: pytest.fail("the binary was looked for"))
    monkeypatch.setattr(judge, "binary_protocol", lambda *a, **k: pytest.fail("a binary was asked its protocol"))
    asked = []
    monkeypatch.setattr(ev, "watch", lambda *a, **options: asked.append(options) or tmp_path / "x.json")
    for typed in (("--watch",), ()):
        status, _, err = run_main(monkeypatch, capsys, tmp_path, "--rank", "all", *typed)
        assert (status, err) == (0, "")
    assert [o["rank"] for o in asked] == ["all", "all"]


# --- "The binary reports one protocol number, and the SDK checks it." --------------------------


def test_the_server_and_the_sdk_are_built_for_the_same_protocol_number():
    main_rs = ROOT / "server" / "src" / "main.rs"
    if not main_rs.exists():
        pytest.skip("server/ not in this checkout")
    [number] = re.findall(r"^const PROTOCOL: u32 = (\d+);$", main_rs.read_text(encoding="utf-8"), re.M)
    assert int(number) == judge.PROTOCOL, "PROTOCOL in server/src/main.rs and in judge.py must be the same"
    assert judge.PROTOCOL == 7  # since the server's class table grew to 35 kinds (6 when `detect` left the server)


@pytest.mark.skipif(REAL is None or not os.path.isfile(REAL), reason="tensorquill-server is not built")
def test_the_real_binary_reports_the_number_and_is_taken():
    done = subprocess.run([str(REAL), "protocol"], capture_output=True, text=True, timeout=30)
    assert (done.returncode, done.stdout, done.stderr) == (0, f"{judge.PROTOCOL}\n", "")
    assert judge.binary_protocol(REAL) == judge.PROTOCOL
    assert judge.protocol_problem(REAL) is None


@stand_ins
def test_a_binary_is_taken_only_when_it_reports_this_number(tmp_path):
    assert judge.protocol_problem(speaks(tmp_path / "same", judge.PROTOCOL)) is None
    # A newer binary is refused as an older one is: its intake is not the one this judge writes to.
    for other in (judge.PROTOCOL + 1, judge.PROTOCOL - 1):
        message = judge.protocol_problem(speaks(tmp_path / f"speaks-{other}", other))
        assert f"speaks protocol {other}" in message and f"needs protocol {judge.PROTOCOL}" in message
        assert "pip install --upgrade tensorquill tensorquill-server" in message


@stand_ins
@pytest.mark.parametrize("answer", [
    "echo \"error: unrecognized subcommand 'protocol'\" >&2; exit 2",  # from before the number
    "echo one; exit 0",                                               # not a number
    "echo 1.5; exit 0",
    "echo -1; exit 0",
    "exit 0",                                                         # nothing printed
    "echo 1; exit 1",                                                 # a number, and a failure
], ids=["no-subcommand", "a-word", "a-fraction", "negative", "nothing", "failed"])
def test_a_binary_that_reports_no_number_is_refused_with_what_to_install(tmp_path, answer):
    old = stand_in(tmp_path / "old", answer)
    with pytest.raises(RuntimeError) as refused:
        judge.binary_protocol(old)
    message = str(refused.value)
    assert "does not report a protocol number" in message and f"needs protocol {judge.PROTOCOL}" in message
    assert judge.INSTALL_HINT in message
    assert judge.protocol_problem(old) == message


@stand_ins
def test_a_binary_is_asked_once_and_again_only_when_its_file_changes(tmp_path):
    asked = tmp_path / "asked"
    binary = stand_in(tmp_path / "counted", f"echo x >> {asked}; echo {judge.PROTOCOL}; exit 0")
    for _ in range(3):
        assert judge.binary_protocol(binary) == judge.PROTOCOL and judge.protocol_problem(binary) is None
    assert asked.read_text() == "x\n"
    # Replaced by another build: the answer kept for the old file is not used for the new one.
    stand_in(binary, f"echo y >> {asked}; echo {judge.PROTOCOL + 7}; exit 0  # another build")
    assert f"speaks protocol {judge.PROTOCOL + 7}" in judge.protocol_problem(binary)
    assert asked.read_text() == "x\ny\n"


@stand_ins
def test_a_binary_that_never_answers_is_refused_and_not_waited_for(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "_PROTOCOL_TIMEOUT", 0.3)
    with pytest.raises(RuntimeError, match="no answer in 0.3 s"):
        judge.binary_protocol(stand_in(tmp_path / "hangs", "exec sleep 30"))


# --- finding the binary: the name given, the environment, beside the interpreter, PATH --------


def _serve_refusal(monkeypatch, capsys, tmp_path) -> str:
    """`serve`'s one line when it starts nothing for want of a binary."""
    assert judge.serve_main(["--store", str(tmp_path / "store")]) == 2
    [line] = capsys.readouterr().err.splitlines()
    assert not (tmp_path / "store").exists()
    return line


@stand_ins
def test_the_binary_is_looked_for_in_order(tmp_path, monkeypatch, capsys):
    on_path = speaks(tmp_path / "path" / judge.BINARY_NAME, judge.PROTOCOL)
    beside = speaks(tmp_path / "venv" / "bin" / judge.BINARY_NAME, judge.PROTOCOL)
    named = speaks(tmp_path / "named" / "server", judge.PROTOCOL)
    given = speaks(tmp_path / "given" / "server", judge.PROTOCOL)
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setenv(judge.BINARY_ENV, str(named))
    monkeypatch.setattr(sysconfig, "get_path", lambda name, *scheme: str(beside.parent))
    assert judge.find_binary(given) == str(given)
    assert judge.find_binary() == str(named)
    monkeypatch.delenv(judge.BINARY_ENV)
    assert judge.find_binary() == str(beside)   # installed with this Python: before PATH
    beside.unlink()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "elsewhere" / "python"))
    assert judge.find_binary() == str(on_path)
    on_path.unlink()
    assert judge.find_binary() is None
    # None at all: `serve` says what to install and which variable names one.
    line = _serve_refusal(monkeypatch, capsys, tmp_path)
    assert line.startswith("python -m tensorquill serve: tensorquill-server was not found (")
    assert judge.INSTALL_HINT in line and judge.BINARY_ENV in line


def test_beside_the_interpreter_is_its_scripts_folder_its_own_folder_and_the_user_scripts(tmp_path, monkeypatch):
    """Where a `tensorquill-server` wheel puts the binary, on PATH or not: the scripts folder
    of the running interpreter, the folder the interpreter itself is in (a virtual
    environment's `python` is a link there, and is not followed), and `pip install --user`'s."""
    scripts, own, user = tmp_path / "scripts", tmp_path / "venv" / "bin", tmp_path / "user" / "bin"
    for folder in (scripts, own, user):
        folder.mkdir(parents=True)
    base = tmp_path / "base" / "python"
    base.parent.mkdir()
    base.write_text("", encoding="utf-8")
    (own / "python").symlink_to(base)
    monkeypatch.setattr(sys, "executable", str(own / "python"))
    monkeypatch.setattr(sysconfig, "get_path", lambda name, *scheme: str(user if scheme else scripts))
    monkeypatch.delenv(judge.BINARY_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "base"))
    assert judge._beside_interpreter() is None and judge.find_binary() is None
    for folder in (user, own, scripts):  # each found, and the later ones in this loop win over the earlier
        (folder / judge.BINARY_NAME).write_text("", encoding="utf-8")
        assert judge._beside_interpreter() == judge.find_binary() == str(folder / judge.BINARY_NAME)


@stand_ins
def test_a_wrong_name_in_the_environment_is_said_and_not_passed_over(tmp_path, monkeypatch, capsys):
    speaks(tmp_path / "path" / judge.BINARY_NAME, judge.PROTOCOL)
    monkeypatch.setenv("PATH", str(tmp_path / "path"))
    monkeypatch.setenv(judge.BINARY_ENV, str(tmp_path / "missing"))
    assert judge.find_binary() == str(tmp_path / "missing")  # the one on PATH is not taken in its place
    with pytest.raises(RuntimeError, match="cannot be read"):
        judge.binary_protocol(tmp_path / "missing")
    line = _serve_refusal(monkeypatch, capsys, tmp_path)
    assert f"tensorquill-server was not found ({tmp_path / 'missing'})" in line
