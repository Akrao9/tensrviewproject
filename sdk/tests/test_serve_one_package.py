"""`python -m tensorquill serve` and the one distribution: the wheel for a platform the server is built for installs
`tensorquill-server` beside the interpreter and lists it in its RECORD; the `py3-none-any` wheel, an editable install
and a source tree carry none. `serve` says in one line which of these it met when no program is found, and names a
program of the same protocol but another version than the package before it starts it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

import tensorquill
from tensorquill import judge

from _judge_harness import HAS_PYARROW, SDK, serve_env

stand_ins = pytest.mark.skipif(os.name == "nt", reason="the stand-in programs are shell scripts")


def installed(venv: Path, *, program: bool) -> Path:
    """A tensorquill distribution's metadata as pip leaves it in `venv`, its RECORD listing the program in the
    scripts folder or not; returns the site-packages folder."""
    site = venv / "lib" / "python3" / "site-packages"
    info = site / f"tensorquill-{tensorquill.__version__}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: tensorquill\nVersion: {tensorquill.__version__}\n",
                                   encoding="utf-8")
    lines = ["tensorquill/__init__.py,sha256=AAAA,1", f"{info.name}/METADATA,sha256=AAAA,1", f"{info.name}/RECORD,,"]
    if program:
        lines.append("../../../bin/tensorquill-server,sha256=AAAA,1")
    (info / "RECORD").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return site


@pytest.fixture
def no_program(monkeypatch, tmp_path):
    """No program by any of the ways `serve` looks: not named, not beside the interpreter, not on PATH."""
    monkeypatch.delenv(judge.BINARY_ENV, raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr(sysconfig, "get_path", lambda name, *scheme: str(empty))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "elsewhere" / "python"))
    return tmp_path


def refusal(capsys, tmp_path) -> str:
    assert judge.serve_main(["--store", str(tmp_path / "store")]) == 2
    [line] = capsys.readouterr().err.splitlines()
    assert not (tmp_path / "store").exists()
    return line


def test_a_tensorquill_that_came_without_the_program_says_how_to_build_one(no_program, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(installed(no_program / "venv", program=False)))
    line = refusal(capsys, no_program)
    assert line.startswith("python -m tensorquill serve: tensorquill-server was not found: ")
    assert "this platform's tensorquill wheel has no built tensorquill-server" in line
    assert "cargo build --release --manifest-path server/Cargo.toml" in line
    assert "set TENSORQUILL_SERVER_BIN to its server/target/release/tensorquill-server" in line
    assert "pip install" not in line


def installed_at(folder: Path, record_line: str) -> None:
    """A tensorquill distribution's metadata in `folder` (a site-packages or a --target folder), its RECORD listing the
    program by `record_line`."""
    info = folder / f"tensorquill-{tensorquill.__version__}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: tensorquill\nVersion: {tensorquill.__version__}\n",
                                   encoding="utf-8")
    (info / "RECORD").write_text(f"tensorquill/__init__.py,sha256=AAAA,1\n{record_line},sha256=AAAA,1\n", encoding="utf-8")


def program_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_a_program_installed_where_serve_does_not_look_is_named_with_the_variable(no_program, monkeypatch, capsys):
    """`pip install --prefix DIR tensorquill` puts the program in DIR/bin, which is neither beside this interpreter nor
    on PATH: the file is there, so it is named with TENSORQUILL_SERVER_BIN, never said gone."""
    site = installed(no_program / "prefix", program=True)
    program = program_file(no_program / "prefix" / "bin" / "tensorquill-server")
    monkeypatch.syspath_prepend(str(site))
    line = refusal(capsys, no_program)
    assert line.startswith("python -m tensorquill serve: tensorquill-server was not found: ")
    assert f"the tensorquill wheel installed it at {program}, where serve does not look" in line
    assert line.endswith(f"set TENSORQUILL_SERVER_BIN to {program}")
    assert "gone" not in line and "reinstall" not in line


def test_a_program_installed_with_target_is_found_beside_the_package(no_program, monkeypatch, capsys):
    """`pip install --target DIR` writes its RECORD before it moves the files: the program's line (../../bin/...)
    points above DIR, and the file is in DIR/bin."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "../../bin/tensorquill-server")
    program = program_file(target / "bin" / "tensorquill-server")
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert f"the tensorquill wheel installed it at {program}, where serve does not look" in line
    assert line.endswith(f"set TENSORQUILL_SERVER_BIN to {program}")


def test_the_program_at_the_records_path_is_named_before_one_in_the_package_folders_bin(no_program, monkeypatch,
                                                                                     capsys):
    """After `pip install --prefix DIR` the RECORD's path is DIR/bin, where pip put the program; the package folder's
    bin is looked at only when no file is there (the --target case)."""
    prefix = no_program / "prefix"
    site = installed(prefix, program=True)
    recorded = program_file(prefix / "bin" / "tensorquill-server")
    program_file(site / "bin" / "tensorquill-server")
    monkeypatch.syspath_prepend(str(site))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed it at "
        f"{recorded}, where serve does not look (beside this interpreter or on PATH, as an install with --prefix or "
        f"--target leaves it); set TENSORQUILL_SERVER_BIN to {recorded}")


def test_a_program_installed_with_target_and_not_there_names_both_places_and_how_to_get_it(no_program, monkeypatch,
                                                                                           capsys):
    """`pip install --target D torch` and then `pip install --target D tensorquill`: pip leaves D/bin as it was, with
    a warning, so the program is neither in D/bin nor where the RECORD points, above D. Reinstalling into this
    environment would not put it in D, and `--target D --upgrade` would replace D/bin and the other scripts in it."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "../../bin/tensorquill-server")
    program_file(target / "bin" / "torchrun")
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed in {target} "
        f"lists it, and no file is at {no_program / 'deep' / 'bin' / 'tensorquill-server'}, where its RECORD points, "
        f"or at {target / 'bin' / 'tensorquill-server'}, where an install with --target moves it unless "
        f"{target / 'bin'} was there before; install it into a new folder NEW with "
        f"pip install --no-deps --target NEW tensorquill=={tensorquill.__version__} and set TENSORQUILL_SERVER_BIN "
        "to NEW/bin/tensorquill-server")


def test_a_file_above_a_target_folder_is_not_named_before_the_program_in_its_bin(no_program, monkeypatch, capsys):
    """After `pip install --target DIR` the RECORD's line (../../bin/...) points above DIR, where the install put
    nothing: a tensorquill-server there is another install's, and the program in DIR/bin is the one named."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "../../bin/tensorquill-server")
    program_file(no_program / "deep" / "bin" / "tensorquill-server")
    program = program_file(target / "bin" / "tensorquill-server")
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed it at "
        f"{program}, where serve does not look (beside this interpreter or on PATH, as an install with --prefix or "
        f"--target leaves it); set TENSORQUILL_SERVER_BIN to {program}")


def test_a_file_above_a_target_folder_without_the_program_is_said_to_be_another_installs(no_program, monkeypatch,
                                                                                         capsys):
    """`pip install --target D tensorquill` into a D whose bin was there before installs no program, and a
    tensorquill-server where the RECORD points, above D, is not this install's: it is not named as installed, nor
    said to be absent."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "../../bin/tensorquill-server")
    program_file(no_program / "deep" / "bin" / "tensorquill-server")
    program_file(target / "bin" / "torchrun")
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed in {target} "
        f"lists it, and no file is at {target / 'bin' / 'tensorquill-server'}, where an install with --target moves "
        f"it unless {target / 'bin'} was there before; the file at "
        f"{no_program / 'deep' / 'bin' / 'tensorquill-server'}, where its RECORD points, is above {target}, where an "
        f"install with --target puts nothing, so it is another install's; install it into a new folder NEW with pip "
        f"install --no-deps --target NEW tensorquill=={tensorquill.__version__} and set TENSORQUILL_SERVER_BIN to "
        "NEW/bin/tensorquill-server")


def test_a_program_installed_with_uv_target_is_found_in_the_target_folders_bin(no_program, monkeypatch, capsys):
    """`uv pip install --target DIR` (uv 0.14.0) writes the program's line as bin/tensorquill-server, which is DIR/bin,
    and puts the file there: it is named with the line a pip --target install gets."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "bin/tensorquill-server")
    program = program_file(target / "bin" / "tensorquill-server")
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed it at "
        f"{program}, where serve does not look (beside this interpreter or on PATH, as an install with --prefix or "
        f"--target leaves it); set TENSORQUILL_SERVER_BIN to {program}")


@pytest.mark.parametrize("interpreter", ["elsewhere", "target"])
def test_a_program_installed_with_uv_target_and_not_there_is_said_missing_from_the_target_folders_bin(
        no_program, monkeypatch, capsys, interpreter):
    """uv fills a DIR/bin that was there before, so the program is missing only when it was removed; the line names
    DIR/bin once, and never a reinstall here, also when this interpreter's scripts folder is DIR/bin."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "bin/tensorquill-server")
    program_file(target / "bin" / "torchrun")
    if interpreter == "target":
        monkeypatch.setattr(sys, "executable", str(target / "bin" / "python"))
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed in {target} "
        f"lists it at {target / 'bin' / 'tensorquill-server'}, where its RECORD points, and no file is there; install "
        f"it into a new folder NEW with pip install --no-deps --target NEW tensorquill=={tensorquill.__version__} and "
        "set TENSORQUILL_SERVER_BIN to NEW/bin/tensorquill-server")


def test_a_file_of_that_name_inside_the_package_is_not_taken_for_the_program(no_program, monkeypatch, capsys):
    """A RECORD line without ".." is the program only when it is bin/tensorquill-server itself: a file of the same name
    in a bin folder of the package is package data."""
    target = no_program / "deep" / "er" / "target"
    installed_at(target, "tensorquill/bin/tensorquill-server")
    program_file(target / "tensorquill" / "bin" / "tensorquill-server")
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert "this platform's tensorquill wheel has no built tensorquill-server" in line


def test_a_program_installed_with_prefix_and_removed_is_not_answered_with_a_reinstall_here(no_program, monkeypatch,
                                                                                          capsys):
    prefix = no_program / "prefix"
    site = installed(prefix, program=True)
    monkeypatch.syspath_prepend(str(site))
    line = refusal(capsys, no_program)
    assert f"no file is at {prefix / 'bin' / 'tensorquill-server'}, where its RECORD points" in line
    assert line.endswith(f"pip install --no-deps --target NEW tensorquill=={tensorquill.__version__} and set "
                         "TENSORQUILL_SERVER_BIN to NEW/bin/tensorquill-server")
    assert "--force-reinstall" not in line


def test_a_target_folder_inside_this_interpreters_environment_without_the_program_is_not_answered_with_a_reinstall(
        no_program, monkeypatch, capsys):
    """`pip install --target VENV/lib/x tensorquill` into a folder whose bin was there before installs no program, and
    the RECORD's line (../../bin/...) points at VENV/bin, where this interpreter's scripts go: a reinstall here would
    put the program in VENV's own environment and leave VENV/lib/x/bin without it."""
    target = no_program / "venv" / "lib" / "x"
    installed_at(target, "../../bin/tensorquill-server")
    program_file(target / "bin" / "torchrun")
    monkeypatch.setattr(sys, "executable", str(no_program / "venv" / "bin" / "python"))
    monkeypatch.syspath_prepend(str(target))
    line = refusal(capsys, no_program)
    assert line == (
        f"python -m tensorquill serve: tensorquill-server was not found: the tensorquill wheel installed in {target} "
        f"lists it, and no file is at {no_program / 'venv' / 'bin' / 'tensorquill-server'}, where its RECORD points, "
        f"or at {target / 'bin' / 'tensorquill-server'}, where an install with --target moves it unless "
        f"{target / 'bin'} was there before; install it into a new folder NEW with "
        f"pip install --no-deps --target NEW tensorquill=={tensorquill.__version__} and set TENSORQUILL_SERVER_BIN "
        "to NEW/bin/tensorquill-server")


def test_a_program_the_wheel_installed_and_that_is_gone_is_said_missing_with_the_reinstall(no_program, monkeypatch,
                                                                                         capsys):
    """As after `pip uninstall tensorquill-server` of a distribution built before the one package: both wrote the same
    script, and the uninstall removed it. The environment is this interpreter's, so a reinstall puts the program back
    where serve looks."""
    monkeypatch.setattr(sys, "executable", str(no_program / "venv" / "bin" / "python"))
    monkeypatch.syspath_prepend(str(installed(no_program / "venv", program=True)))
    line = refusal(capsys, no_program)
    assert line.startswith("python -m tensorquill serve: tensorquill-server was not found: ")
    assert f"the tensorquill wheel's RECORD puts it at {no_program / 'venv' / 'bin' / 'tensorquill-server'}" in line
    assert "no file is there" in line
    assert line.endswith("so reinstall it: pip install --force-reinstall tensorquill")
    assert "cargo build" not in line


def test_a_named_program_that_is_not_there_is_said_so(no_program, monkeypatch, capsys):
    monkeypatch.setenv(judge.BINARY_ENV, str(no_program / "nowhere"))
    line = refusal(capsys, no_program)
    assert line == (f"python -m tensorquill serve: tensorquill-server was not found: {judge.BINARY_ENV} names "
                    f"{no_program / 'nowhere'}, which is no file")


def program(path: Path, version: str) -> Path:
    """A stand-in that reports protocol 8 and `version`, and leaves a mark when it is started as the server."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nif [ "$1" = protocol ]; then echo {judge.PROTOCOL}; exit 0; fi\n'
                    f'if [ "$1" = --version ]; then echo "tensorquill-server {version}"; exit 0; fi\n'
                    'touch "$0.ran"\nexit 3\n', encoding="utf-8")
    path.chmod(0o755)
    return path


@stand_ins
@pytest.mark.skipif(not HAS_PYARROW, reason="needs the flight extra")
@pytest.mark.parametrize("version", ["0.0.9", tensorquill.__version__])
def test_a_program_of_the_same_protocol_and_another_version_is_named_and_started(tmp_path, version):
    binary = program(tmp_path / "bin" / "tensorquill-server", version)
    done = subprocess.run([sys.executable, "-m", "tensorquill", "serve", "--store", str(tmp_path / "store")],
                          capture_output=True, text=True, timeout=120, cwd=SDK,
                          env=serve_env(tmp_path, TENSORQUILL_SERVER_BIN=str(binary)))
    said = [line for line in done.stderr.splitlines() if line.startswith("python -m tensorquill serve:")]
    note = (f"python -m tensorquill serve: {binary} is tensorquill-server {version} and this tensorquill is "
            f"{tensorquill.__version__}; both speak protocol {judge.PROTOCOL}, so it is started")
    assert (note in said) == (version != tensorquill.__version__), said
    assert (tmp_path / "bin" / "tensorquill-server.ran").exists(), done.stderr


@stand_ins
def test_a_version_query_that_fails_is_no_version_and_no_note(tmp_path):
    """A program that prints a version line and exits non-zero gave no answer: no version, and serve says nothing."""
    binary = tmp_path / "bin" / "tensorquill-server"
    binary.parent.mkdir(parents=True)
    binary.write_text(f'#!/bin/sh\nif [ "$1" = protocol ]; then echo {judge.PROTOCOL}; exit 0; fi\n'
                      'echo "tensorquill-server 0.0.9"; exit 1\n', encoding="utf-8")
    binary.chmod(0o755)
    assert judge.protocol_problem(binary) is None
    assert judge.binary_version(binary) is None
    assert judge.version_note(binary) is None
