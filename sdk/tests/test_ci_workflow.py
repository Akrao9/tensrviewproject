"""What `.github/workflows/ci.yml` runs, read as text: the install steps, the server job, the Python and
PyTorch floors and the lint builds.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


# --------------------------------------------------------------------------------------------------
# Wave AO, lane AO-9: BUG-30's workflow and test-collection parts.
#
# 1. The workflow's Install steps run `packaging/requirements.py` so that its failure fails the
#    step. Each Install block of `.github/workflows/ci.yml` that names `requirements.py` is run
#    here as the runner runs it, by bash with the runner's flags, with stand-ins for `python` and
#    `pip`: when `requirements.py` fails, the block must fail; when it succeeds, pip must be handed
#    what it printed. The workflow is read as text (no YAML package).
# 2. `test_lane_ai1_compiler_gate.py` can be collected in a checkout whose path is short: its lookup
#    of a NeuralDBG clone beside the project indexed the path's parents past the root.
#
# They need bash; each skips where there is none.
# --------------------------------------------------------------------------------------------------


TESTS = Path(__file__).resolve().parent
SDK = TESTS.parent
WORKFLOW = SDK.parent / ".github" / "workflows" / "ci.yml"
BASH = shutil.which("bash")
needs_bash = pytest.mark.skipif(BASH is None, reason="no bash here")


# How the runner calls bash for a `run:` step: with no `shell:` (this workflow names none) and
# with `shell: bash` (GitHub's documentation, "Default shell").
RUNNER_FLAGS = {"default": ["-e"], "shell-bash": ["--noprofile", "--norc", "-eo", "pipefail"]}
# The jobs whose Install block runs requirements.py, in the workflow's order.
BLOCKS = ["docs", "cpu", "extras", "frameworks", "server", "gpu"]

FAKE_PYTHON = """#!/bin/sh
case "$1" in
  packaging/requirements.py)
    if [ -n "$FAIL_REQUIREMENTS" ]; then echo "requirements.py: no extra named 'x'" >&2; exit 3; fi
    echo "dep-from-requirements==1"; exit 0;;
  *) exit 0;;
esac
"""
FAKE_PIP = """#!/bin/sh
echo "pip $*" >> "$PIP_LOG"
while [ $# -gt 0 ]; do
  if [ "$1" = "-r" ]; then echo "--- $2"; cat "$2"; echo "---"; fi >> "$PIP_LOG"
  shift
done
"""


def install_blocks(text: str) -> list[tuple[int, str]]:
    """Each `- name: Install` step's `run: |` block that names requirements.py, with the line it
    starts on, as the runner hands it to the shell: indentation removed, `${{ ... }}` filled in."""
    lines = text.splitlines()
    blocks = []
    for index, line in enumerate(lines):
        if line.strip() != "- name: Install":
            continue
        run = next(i for i in range(index + 1, len(lines)) if lines[i].strip().startswith("run:"))
        assert lines[run].strip() == "run: |", f"line {run + 1}: an Install step's run is not a block"
        indent = len(lines[run]) - len(lines[run].lstrip())
        body = []
        for following in lines[run + 1:]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            body.append(following)
        width = min(len(b) - len(b.lstrip()) for b in body if b.strip())
        script = "\n".join(b[width:] for b in body)
        if "requirements.py" in script:
            blocks.append((run + 2, re.sub(r"\$\{\{[^}]*\}\}", "x", script)))
    return blocks


def run_block(script: str, flags: list[str], tmp_path: Path, fail: bool) -> tuple[int, str, Path]:
    bin_dir, work, temp = tmp_path / "bin", tmp_path / "sdk", tmp_path / "runner-temp"
    for folder in (bin_dir, work, temp):
        folder.mkdir()
    for name, body in (("python", FAKE_PYTHON), ("pip", FAKE_PIP)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "pip.log"
    log.touch()
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}", "RUNNER_TEMP": str(temp), "PIP_LOG": str(log),
           "HOME": str(tmp_path), **({"FAIL_REQUIREMENTS": "1"} if fail else {})}
    (tmp_path / "step.sh").write_text(script + "\n")
    done = subprocess.run([BASH, *flags, str(tmp_path / "step.sh")], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    return done.returncode, log.read_text(), work


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
def test_the_workflow_has_the_six_install_blocks_that_run_requirements_py():
    """One for each job that installs the SDK: docs, the cpu matrix, extras, frameworks, server and gpu."""
    starts = [start for start, _ in install_blocks(WORKFLOW.read_text(encoding="utf-8"))]
    assert len(starts) == len(BLOCKS), starts


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
@needs_bash
@pytest.mark.parametrize("flags", list(RUNNER_FLAGS), ids=list(RUNNER_FLAGS))
@pytest.mark.parametrize("block", range(len(BLOCKS)), ids=BLOCKS)
def test_a_failing_requirements_py_fails_the_install_step(tmp_path, flags, block):
    start, script = install_blocks(WORKFLOW.read_text(encoding="utf-8"))[block]
    code, log, _ = run_block(script, RUNNER_FLAGS[flags], tmp_path, fail=True)
    assert code != 0, f"the Install block at ci.yml line {start} went on after requirements.py failed:\n{log}"
    assert "pip install -r" not in log, log


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
@needs_bash
@pytest.mark.parametrize("block", range(len(BLOCKS)), ids=BLOCKS)
def test_pip_is_handed_what_requirements_py_printed(tmp_path, block):
    start, script = install_blocks(WORKFLOW.read_text(encoding="utf-8"))[block]
    code, log, work = run_block(script, RUNNER_FLAGS["default"], tmp_path, fail=False)
    assert code == 0, f"ci.yml line {start}:\n{log}"
    handed = re.findall(r"^--- [^\n]*\n(.*?)^---$", log, flags=re.M | re.S)
    assert handed == ["dep-from-requirements==1\n"], log
    assert not any(work.iterdir()), "the requirements were written into the checkout"


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
@pytest.mark.parametrize("block", range(len(BLOCKS)), ids=BLOCKS)
def test_each_install_block_asks_requirements_py_for_the_torch_extra(block):
    """torch is the `torch` extra since the packaging fix of Dec 10, 2026, no longer a requirement of
    every install: each job that installs the SDK names it, so the torch its first line installed from PyTorch's
    index is held to the package's floor and kept, as before."""
    start, script = install_blocks(WORKFLOW.read_text(encoding="utf-8"))[block]
    lines = [line.strip() for line in script.splitlines() if "packaging/requirements.py" in line and
             not line.strip().startswith("#")]
    assert lines and all(" torch " in f" {line.split('>', 1)[0]} " for line in lines), f"ci.yml line {start}: {lines}"


@pytest.mark.parametrize("workflow", ["ci.yml", "server-wheels.yml"])
def test_no_job_installs_tomli_since_every_python_it_runs_has_tomllib(workflow):
    """Python 3.10 had no tomllib, so the cpu matrix's floor cell and the GPU job installed tomli before
    packaging/requirements.py read pyproject.toml. The floor is Python 3.11 since Dec 10, 2026, where tomllib is in the
    standard library, and requirements.py imports it alone."""
    path = WORKFLOW.parent / workflow
    if not path.is_file():
        pytest.skip("no workflow in this checkout")
    assert "tomli" not in path.read_text(encoding="utf-8").replace("tomllib", "")
    assert "tomli" not in (SDK / "packaging" / "requirements.py").read_text(encoding="utf-8").replace("tomllib", "")


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
@needs_bash
@pytest.mark.parametrize("flags", list(RUNNER_FLAGS), ids=list(RUNNER_FLAGS))
def test_the_construction_itself(tmp_path, flags):
    """The two constructions side by side, outside the workflow: pip reading a process
    substitution goes on after the command in it failed; a file written first does not."""
    substituted = 'pip install -r <(python packaging/requirements.py dev)'
    written = ('python packaging/requirements.py dev > "$RUNNER_TEMP/requirements.txt"\n'
               'pip install -r "$RUNNER_TEMP/requirements.txt"')
    for name in ("substituted", "written", "written-ok"):
        (tmp_path / name).mkdir()
    code, log, _ = run_block(substituted, RUNNER_FLAGS[flags], tmp_path / "substituted", fail=True)
    assert code == 0 and "pip install -r /dev/fd/" in log  # the failure is lost, and pip read nothing
    assert re.search(r"^--- /dev/fd/\d+\n---$", log, flags=re.M), log
    code, log, _ = run_block(written, RUNNER_FLAGS[flags], tmp_path / "written", fail=True)
    assert code != 0 and log == ""
    code, log, _ = run_block(written, RUNNER_FLAGS[flags], tmp_path / "written-ok", fail=False)
    assert code == 0 and "dep-from-requirements==1" in log


# --- 2. Collecting the compiler gate's tests in a short path ----------------------------------


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
def test_the_compiler_gate_tests_import_in_a_checkout_whose_path_is_short():
    """The test file and the example it imports, copied to a folder right under /tmp (the
    temporary folders pytest makes are too deep for it), imported in a fresh interpreter."""
    root = Path("/tmp")
    if not root.is_dir() or not os.access(root, os.W_OK):
        pytest.skip("no writable /tmp here")
    folder = Path(tempfile.mkdtemp(dir=root))
    try:
        (folder / "sdk" / "tests").mkdir(parents=True)
        (folder / "sdk" / "examples").mkdir()
        copied = folder / "sdk" / "tests" / "test_lane_ai1_compiler_gate.py"
        shutil.copy(TESTS / copied.name, copied)
        shutil.copy(SDK / "examples" / "granite_compiler_gate.py", folder / "sdk" / "examples")
        depth = len(copied.resolve().parents)
        if depth >= 7:
            pytest.skip(f"{folder} is {depth} folders deep: too deep to show the short path")
        import tensorquill
        src = str(Path(tensorquill.__file__).resolve().parents[1])
        code = ("import importlib.util, sys; spec = importlib.util.spec_from_file_location('gate_tests', sys.argv[1]);"
                " module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module);"
                " print('NEURALDBG', module.NEURALDBG)")
        done = subprocess.run([sys.executable, "-c", code, str(copied)], capture_output=True, text=True, timeout=120,
                              env={**os.environ, "PYTHONPATH": src}, cwd=folder)
        assert done.returncode == 0, done.stderr[-3000:]
        assert "NEURALDBG None" in done.stdout
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# --------------------------------------------------------------------------------------------------
# Lane Y5 (wave Y): the seeded-failures example and CI. Rows XC1, XC8 and XC10 of `OPEN_BUGS.md`.
#
# - XC10: CI's server job ran a fixed list of test files, so the server-dependent tests of later
#   lanes were skipped on every Linux job. The job now runs the whole suite with the binary and fails
#   if any test is skipped for want of it.
# --------------------------------------------------------------------------------------------------


REPO = SDK.parent


# The skip reasons a test gives when it has no binary, or no pyarrow to hand it records, as written today: a
# `skipif` or `pytest.skip` of its own, or `pytest.importorskip`'s. (Until the Rust detectors were retired,
# `server_detect`'s errors for a missing binary or one of another protocol were among them; that module went.)
SERVER_SKIPS = (
    "tensorquill-server is not built",
    "tensorquill-server is not built (TENSORQUILL_SERVER_BIN)",
    "TENSORQUILL_SERVER_BIN names no server binary",
    "needs the server binary and pyarrow (TENSORQUILL_SERVER_BIN)",
    "needs the server binary (TENSORQUILL_SERVER_BIN) and pyarrow",
    "needs the built tensorquill-server and POSIX signals",
    "pyarrow or tensorquill-server is not here",
    "pyarrow is not installed",
    "pyarrow is not installed (the judge reads the server's parts)",
    "could not import 'pyarrow': No module named 'pyarrow'",
)


def server_job() -> str:
    if not WORKFLOW.exists():
        pytest.skip("no workflow in this checkout")
    text = WORKFLOW.read_text(encoding="utf-8")
    return text.split("\n  server:\n", 1)[1].split("\n  package:\n", 1)[0]


def server_pytest_step() -> str:
    job = server_job()
    step = job.split("- name: Sender and end-to-end tests", 1)[1]
    return step.split("\n      - name:", 1)[0]


def selected_paths(step: str) -> list[str]:
    """The paths the step's pytest line names (none: pytest's own `testpaths`, the whole suite)."""
    line = next(line for line in step.splitlines() if re.search(r"\bpytest\b", line) and "grep" not in line)
    words = line.split("pytest", 1)[1].split("|", 1)[0].split()
    return [w for w in words if not w.startswith("-") and not w.startswith(("2>", ">"))]


def test_xc10_the_server_job_runs_the_whole_suite_not_a_list_of_files():
    """A list misses every later lane's file (V7, W2 and W3 were missed) and every file that reaches
    the binary through a helper, so the job names no file: pytest's `testpaths`, all of `tests/`. (V7's file
    went with the Rust detectors; its Python halves are in files of other names.)"""
    paths = selected_paths(server_pytest_step())
    assert paths in ([], ["tests"], ["tests/"]), paths
    for name in ("test_lane_w2_attempt_order.py", "test_lane_w3_detector_rules.py"):
        assert (SDK / "tests" / name).exists(), name  # the files the fixed list left out are in the folder it runs


def test_xc10_the_server_job_names_the_binary_and_fails_on_a_skip_for_want_of_it():
    step = server_pytest_step()
    assert "TENSORQUILL_SERVER_BIN: ${{ github.workspace }}/server/target/debug/tensorquill-server" in step
    assert 'test -x "$TENSORQUILL_SERVER_BIN"' in step
    assert "set -o pipefail" in step  # a failing pytest piped into tee still fails the step
    assert re.search(r"pytest -ra\b[^\n]*\| tee ", step)
    guard = step.split("tee", 1)[1]
    assert "grep" in guard and "exit 1" in guard
    pattern = guard_pattern(guard)
    for reason in SERVER_SKIPS:
        assert re.search(pattern, f"SKIPPED [1] tests/test_x.py:10: {reason}"), reason
    for other in ("needs lightning", "could not import 'transformers': No module named 'transformers'",
                  "needs torch.distributed", "the recorded GPU capture is not on this machine"):
        assert not re.search(pattern, f"SKIPPED [1] tests/test_x.py:10: {other}"), other
    assert not re.search(pattern, "PASSED tests/test_flight_e2e.py::test_tensorquill_server_binary_runs")


def guard_pattern(guard: str) -> str:
    return re.search(r"grep -E '([^']+)'", guard).group(1)


def test_xc10_the_triggers_and_every_job_of_the_workflow_are_as_written_here():
    """XC10 changed the server job only, and this held the triggers and the other jobs to what they were. Since
    Nov 29, 2026 the server job is split: `server-binary` builds the binary once, `server` runs the suite against it
    in shards, `server-rust` runs the Rust tests and lints, and `shards-check` checks that the shards of `extras`
    and `server` together ran every test once. The list is every job of the workflow, in order, hyphenated names
    included, and each has a name of its own: a job added, removed or renamed fails this until the list is changed
    with it."""
    if not WORKFLOW.exists():
        pytest.skip("no workflow in this checkout")
    text = WORKFLOW.read_text(encoding="utf-8")
    assert text.split("\njobs:\n", 1)[0].startswith('name: CI\n\non:\n  push:\n    branches: [main, "gate/**"]\n  pull_request:\n')
    jobs = text.split("\njobs:\n", 1)[1]
    expected = ["changes", "docs", "cpu", "extras", "frameworks", "server-binary", "server-rust", "server", "shards-check",
                "package", "gpu", "gate"]
    assert re.findall(r"^  ([\w-]+):", jobs, re.M) == expected
    assert [m.group(1) for m in re.finditer(r"^  ([\w-]+):\n    (?:#.*\n    )*name:", jobs, re.M)] == expected


# --------------------------------------------------------------------------------------------------
# Lane V8 (wave V): the examples, the experiment scripts and CI; here its CI rows of `OPEN_BUGS.md`,
# X11 and CLI-17 (the other rows are in test_example_scripts.py).
# --------------------------------------------------------------------------------------------------


# ---- X11 and CLI-17: CI covers what the package declares, and lints the cloud stores ------


def ci() -> str:
    return (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_x11_ci_runs_python_311_at_the_torch_floor_and_torch_29(tmp_path):
    """The floor runs on every change that is not documents only; PyTorch 2.9 in the full matrix. The floor was Python
    3.10 until Dec 10, 2026."""
    short = cells_of(decided(tmp_path / "short", "pull_request", {"sdk/src/x.py": "x = 2\n"})["cpu_matrix"])
    full = cells_of(decided(tmp_path / "full", "schedule", {"sdk/src/x.py": "x = 2\n"})["cpu_matrix"])
    assert {"python": "3.11", "torch": "2.6"} in short and {"python": "3.11", "torch": "2.6"} in full
    assert not any(cell["python"] == "3.10" for cell in full)
    assert any(cell["torch"] == "2.9" for cell in full)
    pyproject = (SDK / "pyproject.toml").read_text(encoding="utf-8")
    # The jobs test what `requires-python` already declares, and its classifiers name 3.11 (test_packaging.py).
    assert 'requires-python = ">=3.11"' in pyproject


def test_cli17_clippy_runs_with_the_default_features_too():
    lines = [line for line in ci().splitlines() if "cargo clippy" in line]
    assert any("--no-default-features" in line for line in lines)
    assert any("--no-default-features" not in line and "-D warnings" in line for line in lines), lines


def test_c3_every_cargo_command_that_resolves_dependencies_keeps_to_the_lock_file():
    """CI built, tested and linted the server without `--locked` while the wheel build uses it, so a Cargo.lock that
    drifted from Cargo.toml passed CI and failed only when the wheels were built (AUDIT.md C-3). Every cargo build,
    test, nextest run and clippy line of ci.yml, comments aside, names it before any `--`."""
    lines = [line.strip() for line in ci().splitlines() if not line.strip().startswith("#")]
    commands = [line for line in lines if re.search(r"\bcargo (build|test|clippy|nextest run)\b", line)]
    assert len(commands) == 6, commands
    for command in commands:
        assert "--locked" in command.split(" -- ", 1)[0].split(), command


def server_rust_job() -> str:
    return ci().split("\n  server-rust:\n", 1)[1].split("\n  server:\n", 1)[0]


def test_the_server_shards_set_up_node_for_the_pages_javascript_tests():
    """The page's JavaScript tests (server/tests/page/, run by test_ui_page.py) skip where Node is missing, so the job that
    runs the whole suite against the binary sets Node up, pinned by commit like every action here."""
    job = ci().split("\n  server:\n", 1)[1].split("\n  shards-check:\n", 1)[0]
    assert re.search(r"- uses: actions/setup-node@[0-9a-f]{40} # v\d", job), job[:400]
    assert job.index("actions/setup-node@") < job.index("- name: Sender and end-to-end tests")
    assert (SDK.parent / "server" / "tests" / "page" / "run.mjs").is_file()


def test_the_server_job_checks_the_rust_formatting():
    """`cargo fmt --check` ran in no job, so code that rustfmt would change could reach main with every job green.
    It runs in the job that lints the server, after the tests, and even when a step before it failed."""
    job = server_rust_job()
    step = job.split("- name: Formatting", 1)[1].split("\n      - ", 1)[0]
    assert "run: cargo fmt --manifest-path ../server/Cargo.toml --check" in step
    assert "if: ${{ !cancelled() }}" in step



# --------------------------------------------------------------------------------------------------
# What runs when (Dec 3, 2026). The changes job decides for every trigger, a run started by hand on a branch
# included: a change of documents only runs the docs job alone; any other change runs the short SDK matrix (the
# floor and the newest pair) with every other job; the nightly schedule and full=true run the whole matrix. Its
# Python step is run here as the runner runs it, in a repository made for the test.
# --------------------------------------------------------------------------------------------------


GIT = shutil.which("git")
needs_git = pytest.mark.skipif(GIT is None, reason="git is not installed here")

# Every cell the matrix held before the short run was made the default: the full run keeps them all.
EVERY_CELL = [{"python": p, "torch": t} for p in ("3.11", "3.12") for t in ("2.6", "2.10", "2.14", "2.15")] + [
    {"python": "3.13", "torch": "2.15"}, {"python": "3.14", "torch": "2.15"}, {"python": "3.12", "torch": "2.9"}]


def job(name: str) -> str:
    """One job's text, from its line to the next job's."""
    jobs = ci().split("\njobs:\n", 1)[1]
    start = jobs.index(f"\n  {name}:\n") if not jobs.startswith(f"  {name}:\n") else 0
    found = re.search(r"\n  [\w-]+:\n", jobs[start + 1:])
    return jobs[start:start + 1 + found.start()] if found else jobs[start:]


def decide_script() -> str:
    step = job("changes").split("- name: Decide", 1)[1]
    lines = step.split("run: |\n", 1)[1].splitlines()
    body = []
    for line in lines:
        if line.strip() and len(line) - len(line.lstrip()) < 10:
            break
        body.append(line)
    width = min(len(b) - len(b.lstrip()) for b in body if b.strip())
    return "\n".join(b[width:] for b in body) + "\n"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run([GIT, *args], cwd=repo, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t", "GIT_COMMITTER_NAME": "t",
                               "GIT_COMMITTER_EMAIL": "t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def decided(repo: Path, event: str, change: dict[str, str], full: str = "", on_main: bool = False,
            rename: "tuple[str, str] | None" = None) -> dict:
    """The changes job's outputs for `event` in a repository whose tip makes `change` (path -> text) over a
    base that origin/main names; with `on_main`, the tip is origin/main itself."""
    if GIT is None:
        pytest.skip("git is not installed here")
    (repo / "sdk").mkdir(parents=True)
    _git(repo, "init", "-q")
    for path, text in {"sdk/README.md": "a\n", "sdk/src/x.py": "x = 1\n"}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    for path, text in change.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    if rename is not None:
        _git(repo, "mv", *rename)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "tip")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD" if on_main else base)
    script, output = repo.parent / f"{repo.name}-decide.py", repo.parent / f"{repo.name}-output"
    script.write_text(decide_script())
    output.write_text("")
    env = {**os.environ, "EVENT": event, "FULL_INPUT": full, "GITHUB_OUTPUT": str(output),
           "PR_BASE": base if event == "pull_request" else "", "BEFORE": base if event == "push" else ""}
    done = subprocess.run([sys.executable, str(script)], cwd=repo / "sdk", env=env, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stderr
    found = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return {**found, "cpu_matrix": json.loads(found["cpu_matrix"])}


def cells_of(matrix: dict) -> list[dict]:
    """The cpu matrix's cells, in order, each once: every entry is one shard of a cell (`shard` of `shards`), and
    each cell must hold every shard from 1 to its count exactly once, all cells the same count."""
    cells: dict[str, list[int]] = {}
    counts = set()
    for entry in matrix["include"]:
        cell = {key: value for key, value in entry.items() if key not in ("shard", "shards")}
        cells.setdefault(json.dumps(cell, sort_keys=True), []).append(entry["shard"])
        counts.add(entry["shards"])
    assert len(counts) == 1, counts
    (count,) = counts
    for cell, shards in cells.items():
        assert shards == list(range(1, count + 1)), (cell, shards)
    return [json.loads(cell) for cell in cells]


DOCS = {"sdk/README.md": "b\n", "NEW.md": "c\n"}
CODE = {"sdk/README.md": "b\n", "sdk/src/x.py": "x = 2\n"}


@needs_git
def test_a_push_to_main_counts_as_code_whatever_it_holds(tmp_path):
    """The commit before a push may never have been tested: its run is cancelled by the push's own, or failed. Judged
    by its own commits, a page fix pushed after a code commit left main's tip green with the code untested."""
    assert decided(tmp_path / "docs", "push", DOCS)["docs_only"] == "false"


@needs_git
@pytest.mark.parametrize("change", [
    {"experiments/traincheck-bugs/RESULTS.md": "a table\n"},   # its test compares it with the regenerated table
    {"sdk/README.md": "b\n", "experiments/traincheck-bugs/RESULTS.md": "a table\n"},
], ids=["an-experiments-page", "with-another-page"])
def test_a_page_that_another_jobs_tests_read_counts_as_code(tmp_path, change):
    assert decided(tmp_path / "repo", "pull_request", change)["docs_only"] == "false"


@needs_git
def test_a_file_renamed_to_a_page_name_counts_as_code(tmp_path):
    """git diff follows a rename and lists the new name alone; with --no-renames the old name is listed too."""
    repo = tmp_path / "repo"
    found = decided(repo, "pull_request", {"sdk/README.md": "b\n"}, rename=("sdk/src/x.py", "sdk/src/x.md"))
    assert found["docs_only"] == "false"


def test_the_docs_job_installs_pyarrow_so_no_page_test_is_skipped_there():
    docs = WORKFLOW.read_text(encoding="utf-8").split("\n  docs:\n", 1)[1].split("\n  cpu:\n", 1)[0]
    assert "python packaging/requirements.py dev torch flight >" in docs


@needs_git
@pytest.mark.parametrize("event", ["pull_request", "workflow_dispatch"])
def test_a_change_of_documents_only_is_told_on_every_trigger_that_has_a_base(tmp_path, event):
    assert decided(tmp_path / "docs", event, DOCS)["docs_only"] == "true"
    assert decided(tmp_path / "code", event, CODE)["docs_only"] == "false"
    # Asked for the full run, a change of documents only runs everything.
    if event == "workflow_dispatch":
        asked = decided(tmp_path / "asked", event, DOCS, full="true")
        assert (asked["docs_only"], asked["full"]) == ("false", "true")


@needs_git
def test_where_the_base_cannot_be_told_the_change_counts_as_code(tmp_path):
    assert decided(tmp_path / "main", "workflow_dispatch", DOCS, on_main=True)["docs_only"] == "false"
    assert decided(tmp_path / "nightly", "schedule", DOCS)["docs_only"] == "false"


@needs_git
def test_the_short_run_is_the_floor_and_the_newest_pair_and_the_full_run_is_every_cell(tmp_path):
    short = decided(tmp_path / "short", "pull_request", CODE)
    assert short["full"] == "false"
    assert cells_of(short["cpu_matrix"]) == [{"python": "3.11", "torch": "2.6"}, {"python": "3.14", "torch": "2.15"}]
    for name, event, full in (("nightly", "schedule", ""), ("asked", "workflow_dispatch", "true")):
        found = decided(tmp_path / name, event, CODE, full=full)
        assert found["full"] == "true"
        cells = cells_of(found["cpu_matrix"])
        assert len(cells) == len({json.dumps(c, sort_keys=True) for c in cells})
        assert sorted(cells, key=json.dumps) == sorted(EVERY_CELL, key=json.dumps)


def test_the_workflow_runs_nightly_and_takes_full_by_hand_and_the_cpu_job_reads_the_decision():
    header = ci().split("\njobs:\n", 1)[0]
    assert re.search(r"\n  schedule:\n(?:    #.*\n)*    - cron: \"[^\"]+\"\n", header)
    assert re.search(r"\n      full:\n(?:        .*\n)*?        type: boolean\n        default: false\n", header)
    decide = job("changes")
    for line in ("EVENT: ${{ github.event_name }}", "FULL_INPUT: ${{ inputs.full }}",
                 "PR_BASE: ${{ github.event.pull_request.base.sha }}", "BEFORE: ${{ github.event.before }}",
                 "fetch-depth: 0"):
        assert line in decide, line
    assert "matrix: ${{ fromJSON(needs.changes.outputs.cpu_matrix) }}" in job("cpu")


def test_on_a_change_of_documents_only_the_docs_job_runs_the_page_tests_and_no_other_job_runs():
    docs = job("docs")
    assert "if: ${{ needs.changes.outputs.docs_only == 'true' }}" in docs
    run = docs.split("- name: The tests that read the pages", 1)[1]
    assert "pytest -ra tests/test_docs_*.py tests/test_packaging.py tests/test_ci_workflow.py $pages" in run
    assert "README" in run and "RUN_ON_YOUR_JOB" in run
    for name in ("cpu", "extras", "frameworks", "server-binary", "server-rust", "server", "shards-check", "package"):
        text = job(name)
        assert re.search(r"\n    needs: (?:changes|\[changes, [\w, -]+\])\n", text), name
        assert "needs.changes.outputs.docs_only != 'true'" in text.split("\n    runs-on:", 1)[0], name


def test_the_nightly_run_is_not_cancelled_by_a_push_to_main():
    """A scheduled run's ref is main's, so with the ref alone as the group a push to main cancelled the nightly full
    run (cancel-in-progress), and the nightly run cancelled a push's."""
    header = ci().split("\njobs:\n", 1)[0]
    group = re.search(r"\nconcurrency:\n(?:  #.*\n)*  group: (.+)\n  cancel-in-progress: true\n", header).group(1)
    assert "github.ref" in group and "github.event_name == 'schedule'" in group, group


CODE_JOBS = ["cpu", "extras", "frameworks", "server-binary", "server-rust", "server", "shards-check", "package"]


def gate_script() -> str:
    return block_after(job("gate").split("- name: Every job this run needed succeeded", 1)[1], "run: |")


def gate_needs() -> list[str]:
    found = re.search(r"\n    needs: \[([\w, -]+)\]\n", job("gate"))
    assert found, job("gate")
    return [name.strip() for name in found.group(1).split(",")]


def needs_context(docs_only: bool, changed: "dict[str, str] | None" = None) -> dict:
    """The needs context as GitHub hands it to the gate (`toJSON(needs)`: each needed job's `result` and
    `outputs`), with every job's result as a run of that kind leaves it when all goes well: on a change of documents
    only the docs job succeeds and the code jobs are skipped by their `if`, otherwise the other way round. `changed`
    sets some results apart. The changes job's outputs are there unless it was skipped or cancelled before it ran, so a
    failed changes job is told by its result, not by outputs gone missing."""
    results = {"changes": "success", "docs": "success" if docs_only else "skipped",
               **{name: "skipped" if docs_only else "success" for name in CODE_JOBS}, **(changed or {})}
    context = {name: {"result": result, "outputs": {}} for name, result in results.items()}
    if results["changes"] in ("success", "failure"):
        context["changes"]["outputs"] = {"docs_only": "true" if docs_only else "false", "full": "false",
                                         "cpu_matrix": json.dumps({"include": []})}
    return context


def run_gate(tmp_path: Path, needs: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", gate_script()], cwd=tmp_path, env={**os.environ, "NEEDS": needs},
                          capture_output=True, text=True, timeout=60)


GATE_CASES = [
    ("code run, every job succeeded", False, {}, True),
    ("documents only, docs succeeded", True, {}, True),
    ("documents only, docs failed", True, {"docs": "failure"}, False),
    ("documents only, docs cancelled", True, {"docs": "cancelled"}, False),
    ("documents only, docs skipped", True, {"docs": "skipped"}, False),
    ("changes failed", False, {"changes": "failure"}, False),
    ("changes cancelled", False, {"changes": "cancelled"}, False),
    ("changes skipped", False, {"changes": "skipped"}, False),
    *[(f"code run, {name} {result}", False, {name: result}, False)
      for name in CODE_JOBS for result in ("failure", "cancelled", "skipped")],
]


@pytest.mark.parametrize("case, docs_only, changed, passes", GATE_CASES, ids=[case[0] for case in GATE_CASES])
def test_the_gate_passes_only_when_every_job_the_run_needed_succeeded(tmp_path, case, docs_only, changed, passes):
    """The gate's own script, run as the runner runs it, on the needs context of each case. A needed job that failed,
    was cancelled, or was skipped where the run needed it fails the gate; a job skipped by design (docs on a code run,
    the code jobs on a run of documents only) does not."""
    done = run_gate(tmp_path, json.dumps(needs_context(docs_only, changed), indent=2))
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    if not passes:
        assert "::error::" in done.stdout, done.stdout


@pytest.mark.parametrize("needs", ["", "null", "[]", "{not json", json.dumps({"changes": {"outputs": {}}})],
                         ids=["empty", "null", "a list", "not json", "no result"])
def test_the_gate_fails_on_a_needs_context_it_cannot_read(tmp_path, needs):
    assert run_gate(tmp_path, needs).returncode != 0


def test_the_gate_needs_every_job_of_the_workflow_but_the_gpu_job():
    """The gate is the one required check for main, so it needs every job but the GPU job, which runs only when
    started by hand. The list is computed from the workflow: a job added later without the gate fails this."""
    jobs = re.findall(r"^  ([\w-]+):", ci().split("\njobs:\n", 1)[1], re.M)
    assert gate_needs() == [name for name in jobs if name not in ("gpu", "gate")]
    assert [name for name in gate_needs() if name not in ("changes", "docs")] == CODE_JOBS


def test_the_gate_is_one_stable_name_that_reports_even_when_a_needed_job_failed_or_was_skipped():
    """A required check names one check; the other jobs' names carry the matrix. A job skipped by its `if` reports
    success to a required check, and one whose needed job failed is skipped, so the gate runs with `always()`
    (GitHub, "Troubleshooting required status checks"). It has no checkout, so it does not run in the workflow's
    default folder, sdk, and it uses no action: Python from the runner reads the needs context."""
    gate = job("gate")
    assert "\n    name: Gate for main\n" in gate
    assert "\n    if: ${{ always() }}\n" in gate
    assert "\n        working-directory: ${{ github.workspace }}\n" in gate
    assert "uses:" not in gate
    step = gate.split("- name: Every job this run needed succeeded\n", 1)[1]
    assert step.startswith("        shell: python\n"), step
    assert step_env(gate, "Every job this run needed succeeded") == {"NEEDS": "${{ toJSON(needs) }}"}
    named = [line for path in sorted((REPO / ".github" / "workflows").glob("*.y*ml"))
             for line in path.read_text(encoding="utf-8").splitlines() if "Gate for main" in line]
    assert named == ["    name: Gate for main"], named



# --------------------------------------------------------------------------------------------------
# Each cell of the SDK matrix in shards (Dec 4, 2026). The cpu job's cells took 27 to 43 minutes of tests each on
# Dec 3, against a 75-minute limit; each now runs as shards, as the extras and server jobs do (SHARD_PLAN), and
# shards-check holds every cell's shards to every test exactly once. The plan and the check are run here as the
# runner runs them, read from the workflow as text.
# --------------------------------------------------------------------------------------------------


def block_after(text: str, opener: str) -> str:
    """The literal block that follows `opener` (a `key: |` line) in `text`, as YAML hands it over: indentation
    removed, up to the first line indented less than its first line."""
    lines = text.split(opener, 1)[1].split("\n", 1)[1].splitlines()
    first = next(line for line in lines if line.strip())
    indent = len(first) - len(first.lstrip())
    body = []
    for line in lines:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    return "\n".join(body).rstrip() + "\n"


def shard_plan() -> str:
    return block_after(ci().split("\njobs:\n", 1)[0], "\n  SHARD_PLAN: |")


def step_env(job_text: str, step: str) -> dict[str, str]:
    """The `env:` of one step, its values as written (quotes removed)."""
    text = job_text.split(f"- name: {step}\n", 1)[1].split("\n      - ", 1)[0]
    found = {}
    for line in text.split("        env:\n", 1)[1].splitlines():
        if not line.startswith("          "):
            break
        if not line.strip().startswith("#"):
            key, value = line.strip().split(":", 1)
            found[key] = value.strip().strip('"')
    return found


def test_each_cpu_cell_runs_as_shards_and_only_its_first_runs_the_compiler_gate(tmp_path):
    matrix = decided(tmp_path / "short", "pull_request", CODE)["cpu_matrix"]
    assert len(cells_of(matrix)) == 2
    counts = {entry["shards"] for entry in matrix["include"]}
    assert counts == {3}, counts  # 43 minutes a cell on Dec 3, 2026: about 15 a shard
    cpu = job("cpu")
    assert re.search(r"\n    name: (.+)\n", cpu).group(1).endswith(", shard ${{ matrix.shard }} of ${{ matrix.shards }}")
    plan = step_env(cpu, "Choose this shard's test files")
    assert plan["SHARD_TOTAL"] == "${{ matrix.shards }}" and plan["SHARD_INDEX"] == "${{ matrix.shard }}"
    assert 'run: python -c "$SHARD_PLAN"' in cpu
    tests = cpu.split("- name: Tests\n", 1)[1].split("\n      - ", 1)[0]
    assert "PYTEST_ADDOPTS: ${{ steps.shard.outputs.addopts }}" in tests
    assert "set -o pipefail" in tests and re.search(r"pytest -ra 2>&1 \| tee \"\$RUNNER_TEMP/pytest.log\"", tests)
    for name in ("ids-cpu-${{ matrix.python }}-${{ matrix.torch }}-${{ matrix.shard }}",
                 "pytest-log-cpu-${{ matrix.python }}-${{ matrix.torch }}-${{ matrix.shard }}"):
        assert f"name: {name}\n" in cpu, name
    gate = cpu.split("- name: Compiler gate script, CPU fallback\n", 1)[1]
    assert "if: matrix.shard == 1" in gate and "python examples/gpu_check.py --skip-overhead" in gate


def planned(job_name: str, total: int, tmp_path: Path) -> list[set[str]]:
    """Each shard's own test files, as the job's plan step chooses them in this checkout: every file pytest would
    collect, less those its --ignore options name."""
    settings = step_env(job(job_name), "Choose this shard's test files")
    owned = []
    for index in range(1, total + 1):
        output = tmp_path / f"{job_name}-{index}"
        output.write_text("")
        env = {**os.environ, "SHARD_TOTAL": str(total), "SHARD_INDEX": str(index), "GITHUB_OUTPUT": str(output),
               "SHARD_SECONDS_PER_BYTE": settings["SHARD_SECONDS_PER_BYTE"]}
        for key in ("SHARD_HEAD_START", "SHARD_MEASURED_SECONDS"):
            if key in settings:
                env[key] = settings[key]
        done = subprocess.run([sys.executable, "-c", shard_plan()], cwd=SDK, env=env, capture_output=True, text=True,
                              timeout=120)
        assert done.returncode == 0, done.stderr
        (line,) = output.read_text(encoding="utf-8").splitlines()
        assert line.startswith("addopts=")
        ignored = {word.split("=", 1)[1] for word in shlex.split(line[len("addopts="):])}
        every = {path.relative_to(SDK).as_posix() for pattern in ("test_*.py", "*_test.py")
                 for path in (SDK / "tests").rglob(pattern)}
        ignored = {Path(path).resolve().relative_to(SDK).as_posix() for path in ignored}
        assert ignored <= every
        owned.append(every - ignored)
    return owned


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
@pytest.mark.parametrize("job_name, total", [("cpu", 3), ("extras", 2), ("server", 4)])
def test_the_plan_puts_every_test_file_in_exactly_one_shard(tmp_path, job_name, total):
    owned = planned(job_name, total, tmp_path)
    every = {path.relative_to(SDK).as_posix() for pattern in ("test_*.py", "*_test.py")
             for path in (SDK / "tests").rglob(pattern)}
    assert all(owned), [len(files) for files in owned]
    assert set().union(*owned) == every
    assert sum(len(files) for files in owned) == len(every)  # no file in two shards


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="no workflow in this checkout")
def test_the_server_plan_weighs_the_slow_proxy_files_by_their_measured_seconds(tmp_path):
    """The server job names its slow files' measured seconds (SHARD_MEASURED_SECONDS): every entry names a test file
    of this checkout and a positive number of seconds, and the plan places them by those seconds, not their bytes (the
    slowest, alone at the head of the order, goes to the first shard; with every file weighed by bytes it does not)."""
    settings = step_env(job("server"), "Choose this shard's test files")
    entries = dict(entry.rsplit("=", 1) for entry in settings["SHARD_MEASURED_SECONDS"].split())
    assert len(entries) >= 8
    for name, seconds in entries.items():
        assert (SDK / name).is_file(), name
        assert float(seconds) > 0, (name, seconds)
    slowest = max(entries, key=lambda name: float(entries[name]))
    assert slowest in planned("server", 4, tmp_path)[0]


def shards_check_script() -> str:
    return block_after(job("shards-check").split("- name: Compare the shards' lists and runs", 1)[1], "run: |")


def _write_shards(root: Path, job_name: str, ids: list[str], total: int) -> None:
    """A job's shards as its steps leave them: each lists every id and its own share, and its log's closing line
    counts its share as passed."""
    every = "\n".join(ids) + f"\n\n{len(ids)} tests collected in 0.10s\n"
    for shard in range(1, total + 1):
        own = ids[shard - 1::total]
        folder = root / "ids" / f"ids-{job_name}-{shard}"
        folder.mkdir(parents=True)
        (folder / "all.txt").write_text(every)
        (folder / "shard.txt").write_text("\n".join(own) + f"\n\n{len(own)} tests collected in 0.10s\n")
        log = root / "logs" / f"pytest-log-{job_name}-{shard}"
        log.mkdir(parents=True)
        (log / "pytest.log").write_text(f"{'.' * len(own)}\n===== {len(own)} passed in 1.00s =====\n")


def _shards_check(root: Path, matrix: dict) -> subprocess.CompletedProcess:
    env = {**os.environ, "SHARD_IDS": str(root / "ids"), "SHARD_LOGS": str(root / "logs"),
           "CPU_MATRIX": json.dumps(matrix)}
    return subprocess.run([sys.executable, "-c", shards_check_script()], cwd=root, env=env, capture_output=True,
                          text=True, timeout=120)


def test_shards_check_holds_every_cpu_cell_to_every_test_exactly_once(tmp_path):
    """shards-check takes the cells and their shard counts from the changes job's cpu_matrix: a cpu shard that
    lost a test, a cell with a shard missing, and a matrix it cannot read each fail it."""
    matrix = decided(tmp_path / "short", "pull_request", CODE)["cpu_matrix"]
    ids = [f"tests/test_{n}.py::test_{n}" for n in range(12)]

    def made(name: str) -> Path:
        root = tmp_path / name
        _write_shards(root, "extras", ids, 2)
        _write_shards(root, "server", ids, 4)
        for cell in cells_of(matrix):
            _write_shards(root, f"cpu-{cell['python']}-{cell['torch']}", ids, 3)
        return root

    done = _shards_check(made("whole"), matrix)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "cpu-3.11-2.6: 12 test ids collected; by shard [4, 4, 4]" in done.stdout
    assert "cpu-3.14-2.15: 12 test ids collected; by shard [4, 4, 4]" in done.stdout

    lost = made("lost")
    shard = lost / "ids" / "ids-cpu-3.11-2.6-2" / "shard.txt"
    kept = [line for line in ids[1::3] if line != ids[1]]
    shard.write_text("\n".join(kept) + f"\n\n{len(kept)} tests collected in 0.10s\n")
    done = _shards_check(lost, matrix)
    assert done.returncode == 1 and f"cpu-3.11-2.6: in no shard: {ids[1]}" in done.stdout, done.stdout

    missing = made("missing")
    shutil.rmtree(missing / "ids" / "ids-cpu-3.14-2.15-3")
    done = _shards_check(missing, matrix)
    assert done.returncode == 1 and "cpu-3.14-2.15: 2 shards listed their tests, not 3" in done.stdout, done.stdout

    done = _shards_check(made("unread"), {"include": []})
    assert done.returncode == 1 and "the changes job named no cell" in done.stdout, done.stdout


def test_shards_check_counts_two_modules_skipped_at_one_place_in_two_shards(tmp_path):
    """Two test files skipped whole at one place for one reason (both import a module that skips without pyarrow)
    are one line counted 2 in the whole list and, when they fall in two shards, one line counted 1 in each: the
    check compares them without the count. Before, it failed every cpu cell on such a pair (seen on the first run
    of the cells in shards, Dec 4, 2026); a module skip no shard holds still fails it."""
    matrix = decided(tmp_path / "short", "pull_request", CODE)["cpu_matrix"]
    ids = [f"tests/test_{n}.py::test_{n}" for n in range(12)]
    place = "tests/test_helper.py:20: could not import 'an_extra'"

    def made(name: str, holders: tuple) -> Path:
        root = tmp_path / name
        _write_shards(root, "extras", ids, 2)
        _write_shards(root, "server", ids, 4)
        for cell in cells_of(matrix):
            job_name = f"cpu-{cell['python']}-{cell['torch']}"
            _write_shards(root, job_name, ids, 3)
            for shard in range(1, 4):
                folder = root / "ids" / f"ids-{job_name}-{shard}"
                with (folder / "all.txt").open("a") as out:
                    out.write(f"SKIPPED [2] {place}\n")
                if shard in holders:
                    with (folder / "shard.txt").open("a") as out:
                        out.write(f"SKIPPED [1] {place}\n")
                    (root / "logs" / f"pytest-log-{job_name}-{shard}" / "pytest.log").write_text(
                        "....s\n===== 4 passed, 1 skipped in 1.00s =====\n")
        return root

    done = _shards_check(made("two", (1, 2)), matrix)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "cpu-3.11-2.6: 2 module-level skips collected; by shard [1, 1, 0]" in done.stdout, done.stdout
    done = _shards_check(made("one", (1,)), matrix)
    assert done.returncode == 1 and "cpu-3.11-2.6: in no shard: SKIPPED " + place in done.stdout, done.stdout

# --------------------------------------------------------------------------------------------------
# The server wheels' workflow (Dec 3, 2026): each Linux wheel's tag is checked against what auditwheel reads in its
# program, and the SDK wheel and the server wheels of one commit are installed together and must work as one before
# anything can be uploaded.
# --------------------------------------------------------------------------------------------------


WHEELS = REPO / ".github" / "workflows" / "server-wheels.yml"


def wheels_job(name: str) -> str:
    jobs = WHEELS.read_text(encoding="utf-8").split("\njobs:\n", 1)[1]
    start = jobs.index(f"  {name}:\n")
    found = re.search(r"\n  [\w-]+:\n", jobs[start + 1:])
    return jobs[start:start + 1 + found.start()] if found else jobs[start:]


def wheels_step(job: str, name: str) -> str:
    return wheels_job(job).split(f"- name: {name}\n", 1)[1].split("\n      - ", 1)[0]


def test_the_wheels_workflow_installs_the_sdk_and_server_wheels_together_before_any_upload():
    """The `pair` job: the SDK wheel built from the commit and every server wheel made, offered to pip together, on
    the SDK's floor and its newest Python on Linux and on macOS; publish waits for it. Without the job, a server wheel
    whose protocol the SDK of the same commit refuses could be built, checked and uploaded."""
    job = wheels_job("pair")
    assert re.search(r"\n    needs: \[build, fallback\]\n", job), job
    for python in ('"3.11"', '"3.14"'):
        assert f"            python: {python}\n" in job, python
    assert "runner: macos-15" in job and "runner: ubuntu-latest" in job
    assert "pattern: wheel-*" in job and "path: server-wheels" in job
    assert 'python -m build --wheel --outdir "$RUNNER_TEMP/sdk-dist" sdk' in wheels_step("pair", "Build the SDK wheel")
    run = wheels_step("pair", "The installed SDK and server wheels work together")
    assert 'test "$(ls server-wheels/*.whl | wc -l)" -eq 4' in run
    assert "python sdk/packaging/installed_pair.py --server-wheel server-wheels" in run
    assert '--sdk-wheel "$RUNNER_TEMP"/sdk-dist/tensorquill-*.whl' in run
    # Nothing of the job's own goes up: fallback, install and publish take every artifact named wheel-*.
    assert "upload-artifact" not in job
    assert re.search(r"\n    needs: \[build, fallback, install, pair\]\n", wheels_job("publish"))
    assert (REPO / "sdk" / "packaging" / "installed_pair.py").is_file()


def test_the_wheels_workflow_runs_on_a_change_to_the_sdk_too():
    """The SDK's half of the protocol (judge.PROTOCOL) and its pin on tensorquill-server are in sdk/src and
    sdk/pyproject.toml: a change there alone must run the pair job as well."""
    header = WHEELS.read_text(encoding="utf-8").split("\njobs:\n", 1)[0]
    paths = ('["server/**", "sdk/src/**", "sdk/pyproject.toml", "sdk/packaging/**", ".github/workflows/server-wheels.yml",'
             ' "rust-toolchain.toml"]')
    assert f"  push:\n    branches: [main]\n    paths: {paths}\n" in header
    assert f"  pull_request:\n    paths: {paths}\n" in header


def test_the_wheels_workflow_runs_on_a_change_to_the_pinned_rust_toolchain():
    """The wheels are built in server/, where rustup finds the root rust-toolchain.toml and builds with the toolchain
    it pins, so a bump there alone must build and check them again (audit_gemini.md F-28)."""
    header = WHEELS.read_text(encoding="utf-8").split("\njobs:\n", 1)[0]
    paths = re.findall(r"^    paths: (\[.*\])$", header, re.M)
    assert len(paths) == 2, paths
    for listed in paths:
        assert '"rust-toolchain.toml"' in listed, listed
    assert (REPO / "rust-toolchain.toml").is_file()



def test_each_linux_wheel_is_checked_by_auditwheel_against_its_tag():
    """auditwheel show reads the program's glibc symbol versions and the libraries it needs, and exits 0 whatever tag
    that allows; `manylinux_tag.py` fails when the file name claims more. It runs on every Linux build, after the
    wheel's own check and before the wheel is installed or uploaded."""
    job = wheels_job("build")
    step = wheels_step("build", "auditwheel agrees with the tag")
    assert "if: runner.os == 'Linux'" in step
    assert re.search(r"python -m pip install auditwheel==\d+\.\d+\.\d+\n", step), step
    assert "python server/packaging/manylinux_tag.py server/dist/*.whl" in step
    order = [job.index(f"- name: {name}") for name in
             ("Check the wheel's tag and contents", "auditwheel agrees with the tag", "Install and run on glibc 2.17")]
    assert order == sorted(order) and job.index("upload-artifact") > order[-1]
    assert (REPO / "server" / "packaging" / "manylinux_tag.py").is_file()



CHECKED_STEPS = [("frameworks", "The framework cases, offline, each required case run"),
                 ("extras", "The optimizer-update experiments, nanochat's cases skipped for want of a clone")]
FRAMEWORKS = ("transformers", "accelerate", "lightning", "trl", "datasets", "peft")
PINS = SDK / "packaging" / "framework-pins.txt"


def step_text(job_text: str, step: str) -> str:
    return job_text.split(f"- name: {step}\n", 1)[1].split("\n      - ", 1)[0]


def step_list(job_text: str, step: str, key: str) -> list[str]:
    """One of a step's `env:` lists (`key: |`), one id a line, as the runner hands it over."""
    return [line.strip() for line in block_after(step_text(job_text, step), f"\n          {key}: |").splitlines()
            if line.strip()]


def cases_check() -> str:
    return block_after(ci().split("\njobs:\n", 1)[0], "\n  CASES_CHECK: |")


def test_the_frameworks_job_installs_the_six_framework_packages_at_the_pinned_versions_and_keeps_them_optional():
    """The frameworks job installs Transformers, Accelerate and Lightning through their extras, and TRL, Datasets and
    PEFT beside them, all six held by `packaging/framework-pins.txt` to versions run together (on macOS with PyTorch
    2.15, Dec 14, 2026), and imports each before its tests, so a package that did not install fails the install step.
    The pins are a constraints file, not an extra: the package requires none of them, and TRL, Datasets and PEFT are in
    no extra of it. Each pin meets its extra's own range."""
    from packaging.requirements import Requirement

    install = step_text(job("frameworks"), "Install")
    lines = [line.strip() for line in install.split("run: |", 1)[1].splitlines() if line.strip()]
    assert 'pip install "torch==2.15.*" --index-url https://download.pytorch.org/whl/cpu' in lines
    assert 'python packaging/requirements.py dev torch lightning huggingface > "$RUNNER_TEMP/requirements.txt"' in lines
    assert ('pip install -r "$RUNNER_TEMP/requirements.txt" -c packaging/framework-pins.txt trl datasets peft'
            in lines)
    assert "pip install --no-deps -e ." in lines
    [imports] = [line for line in lines if line.startswith('python -c "import torch, ')]
    for name in FRAMEWORKS:
        assert f" {name}," in imports or f" {name};" in imports, name
    pins = {Requirement(line).name: Requirement(line) for line in PINS.read_text(encoding="utf-8").splitlines()}
    assert sorted(pins) == sorted(FRAMEWORKS)
    assert all(str(pin.specifier).startswith("==") and len(pin.specifier) == 1 for pin in pins.values()), pins
    project = tomllib_load(SDK / "pyproject.toml")["project"]
    assert project["dependencies"] == []
    extras = {Requirement(line).name: Requirement(line) for listed in project["optional-dependencies"].values()
              for line in listed}
    for name in ("trl", "datasets", "peft"):
        assert name not in extras, name
    for name in ("transformers", "accelerate", "lightning"):
        version = str(pins[name].specifier).lstrip("=")
        assert extras[name].specifier.contains(version), (name, version, str(extras[name].specifier))
    assert "upload-artifact" not in job("frameworks") and "\n    strategy:" not in job("frameworks")


def tomllib_load(path: Path) -> dict:
    import tomllib

    with path.open("rb") as handle:
        return tomllib.load(handle)


@pytest.mark.parametrize("job_name, step", CHECKED_STEPS, ids=[name for name, _ in CHECKED_STEPS])
def test_each_checked_step_writes_a_junit_report_and_holds_it_to_its_lists(job_name, step):
    """The step runs pytest with a JUnit report whose cases name their files, then the cases check on it, in one
    `run:` block, so the check cannot be dropped without this failing. The framework cases run with the Hugging Face
    libraries offline; the experiments run in the extras job's first shard, beside the other experiments' tests."""
    text = step_text(job(job_name), step)
    run = block_after(text, "run: |").splitlines()
    assert re.match(r'pytest -ra (--rootdir=\.\. )?-o junit_family=xunit1 --junitxml="\$CASES_REPORT" ', run[0]), run
    assert run[1:] == ['python -c "$CASES_CHECK"'], run
    report = step_env(job(job_name), step)["CASES_REPORT"]
    assert report.startswith("${{ runner.temp }}/") and report.endswith(".xml"), report
    assert step_list(job(job_name), step, "REQUIRED_CASES")
    if job_name == "frameworks":
        for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            assert step_env(job(job_name), step)[flag] == "1", flag
    else:
        assert text.startswith("        if: matrix.shard == 1\n"), text[:200]
        assert run[0].endswith(" --rootdir=.. -o junit_family=xunit1 --junitxml=\"$CASES_REPORT\" ../experiments/optimizer_updates")
        before = job("extras").index("- name: Gate 1 fixtures through the SDK pipeline")
        assert job("extras").index(f"- name: {step}") > before


@pytest.mark.parametrize("job_name, step", CHECKED_STEPS, ids=[name for name, _ in CHECKED_STEPS])
def test_every_case_a_step_names_is_collected_from_what_it_runs(job_name, step):
    """Each id in a step's lists is one pytest collects from the paths the step runs, so a renamed test fails here, in
    every job, before the step does. A file skipped whole for want of a package here (the TRL collator's, in a job
    without TRL) cannot be collected: its ids are held to the test functions the file defines instead."""
    pytest.importorskip("torch")
    run = block_after(step_text(job(job_name), step), "run: |").splitlines()[0]
    words = [word for word in shlex.split(run)[1:] if word not in ("-ra", "-o", "junit_family=xunit1")]
    paths = [word for word in words if not word.startswith("--junitxml=")]
    env = {key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"}
    env["PYTHONPATH"] = os.pathsep.join([str(SDK / "src"), os.environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-rs", "-p", "no:cacheprovider",
                           *paths], cwd=SDK, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    collected = {line for line in done.stdout.splitlines() if "::" in line and not line.startswith("SKIPPED")}
    skipped_whole = set(re.findall(r"^SKIPPED \[\d+\] ([^:]+\.py):", done.stdout, re.M))
    listed = step_list(job(job_name), step, "REQUIRED_CASES") + step_list(job(job_name), step, "EXPECTED_SKIPS")
    for case in listed:
        if case in collected:
            continue
        where, test = case.split("::", 1)
        assert where in skipped_whole, f"{case}: not collected from {paths}"
        source = (SDK / where).read_text(encoding="utf-8")
        assert re.search(rf"^def {re.escape(test.split('[', 1)[0])}\(", source, re.M), case


def _report(path: Path, cases: dict, family_file: bool = True) -> Path:
    """A JUnit report as pytest writes it with junit_family=xunit1: one testcase a case id, the outcome given."""
    rows = []
    for case, outcome in cases.items():
        where, name = case.split("::", 1)
        classname = where[:-3].replace("/", ".")
        attributes = f'classname="{classname}" name="{name}"' + (f' file="{where}" line="1"' if family_file else "")
        inner = {"passed": "", "skipped": '<skipped type="pytest.skip" message="could not import x">x</skipped>',
                 "failure": '<failure message="assert 0">assert 0</failure>',
                 "error": '<error message="setup">setup</error>'}[outcome]
        rows.append(f'<testcase {attributes} time="0.1">{inner}</testcase>')
    path.write_text('<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">' + "".join(rows)
                    + "</testsuite></testsuites>", encoding="utf-8")
    return path


def _check(tmp_path: Path, cases: "dict | None", required: list[str], expected: list[str], **report) -> tuple:
    path = tmp_path / "report.xml"
    if cases is not None:
        _report(path, cases, **report)
    env = {**os.environ, "CASES_REPORT": str(path), "REQUIRED_CASES": "\n".join(required) + "\n",
           "EXPECTED_SKIPS": "\n".join(expected) + "\n"}
    done = subprocess.run([sys.executable, "-c", cases_check()], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=60)
    return done.returncode, done.stdout + done.stderr


REQUIRED = ["tests/test_a.py::test_trl[x]", "tests/test_a.py::test_lightning"]
EXPECTED = ["tests/test_a.py::test_deepspeed"]
WHOLE = {"tests/test_a.py::test_trl[x]": "passed", "tests/test_a.py::test_lightning": "passed",
         "tests/test_a.py::test_deepspeed": "skipped", "tests/test_a.py::test_unlisted": "passed"}
CHECK_CASES = [
    ("every required case passed and the expected skip skipped", WHOLE, {}, 0, None),
    ("an expected skip that ran and passed", {**WHOLE, EXPECTED[0]: "passed"}, {}, 0, None),
    ("a required case skipped for want of a package", {**WHOLE, REQUIRED[0]: "skipped"}, {}, 1,
     "tests/test_a.py::test_trl[x]: required, and skipped"),
    ("a required case not in the report", {k: v for k, v in WHOLE.items() if k != REQUIRED[1]}, {}, 1,
     "tests/test_a.py::test_lightning: required, and not in the report"),
    ("a required case failed", {**WHOLE, REQUIRED[1]: "failure"}, {}, 1, "required, and failure"),
    ("a case in neither list skipped", {**WHOLE, "tests/test_a.py::test_unlisted": "skipped"}, {}, 1,
     "tests/test_a.py::test_unlisted: skipped, and not named as an expected skip"),
    ("a case in neither list in error", {**WHOLE, "tests/test_a.py::test_unlisted": "error"}, {}, 1,
     "tests/test_a.py::test_unlisted: error"),
    ("an expected skip not in the report", {k: v for k, v in WHOLE.items() if k != EXPECTED[0]}, {}, 1,
     "named as an expected skip, and not in the report"),
    ("a report whose cases name no file", WHOLE, {"family_file": False}, 1, "required, and not in the report"),
    ("no report", None, {}, 1, "the report could not be read"),
]


@pytest.mark.parametrize("case, cases, report, code, says", CHECK_CASES, ids=[c[0] for c in CHECK_CASES])
def test_the_cases_check_passes_only_when_every_required_case_ran_and_every_skip_was_expected(
        tmp_path, case, cases, report, code, says):
    """The workflow's own CASES_CHECK, run as the runner runs it, on reports made for each case."""
    found, out = _check(tmp_path, cases, REQUIRED, EXPECTED, **report)
    assert found == code, out
    if says:
        assert f"::error::{says}" in out or says in out, out


def test_the_cases_check_refuses_lists_it_cannot_hold_a_run_to(tmp_path):
    """No required case, an id named twice, or an id both required and expected each fail the check, whatever ran."""
    assert "REQUIRED_CASES names no test" in _check(tmp_path, WHOLE, [], EXPECTED)[1]
    code, out = _check(tmp_path, WHOLE, REQUIRED + REQUIRED[:1], EXPECTED)
    assert code == 1 and "named 2 times in REQUIRED_CASES" in out, out
    code, out = _check(tmp_path, WHOLE, REQUIRED, EXPECTED + REQUIRED[:1])
    assert code == 1 and "named both as required and as an expected skip" in out, out
