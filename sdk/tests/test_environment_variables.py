"""TensorQuill's environment variables: every `TENSORQUILL_*` name the SDK's or the server's code reads is in
`environment.KNOWN`, and `init` warns once a process for a `TENSORQUILL_*` variable that is not, with the known
name closest to it, through the warning that never raises into training. Known names, the tests' and CI's
among them, are never said.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest
from torch import nn

import tensorquill
from _said import nothing_said
from tensorquill import environment

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"TENSORQUILL_[A-Z0-9_]*[A-Z0-9]")
# Where a name the project reads is written: the SDK's and the server's code (the server's tests read two), the
# SDK's tests, the example scripts, the experiments and CI.
PLACES = [("sdk/src", "*.py"), ("server/src", "*.rs"), ("server/tests", "*.rs"), ("sdk/tests", "*.py"),
          ("sdk/examples", "*.py"), ("experiments", "*.py"), (".github", "*.yml")]
# Names in the SDK's tests that nothing reads, each left out of KNOWN on purpose, so that a user who sets one is
# warned, and why the test names it. This file's own misspelt names are the warning's cases.
NOT_READ = {
    "TENSORQUILL_PINNED": "tests/test_overhead_harness.py quotes it as an overhead arm's setting, data the harness "
                          "hands to a child's environment",
    "TENSORQUILL_SERVER": "tests/test_example_scripts.py clears it from a child's environment",
    "TENSORQUILL_NAME": "tests/test_docs_pages.py clears it from the environment",
}
CASES_FILE = "sdk/tests/test_environment_variables.py"


def _named():
    found: dict[str, set[str]] = {}
    for folder, pattern in PLACES:
        for path in sorted((ROOT / folder).rglob(pattern)):
            if str(path.relative_to(ROOT)) == CASES_FILE:
                continue
            for name in NAME.findall(path.read_text(encoding="utf-8", errors="replace")):
                found.setdefault(name, set()).add(str(path.relative_to(ROOT)))
    return found


def test_every_name_the_code_reads_is_known():
    if not (ROOT / "server" / "src").is_dir():
        pytest.skip("the repository's server/src folder is not beside sdk/")
    named = _named()
    assert "TENSORQUILL_ENDPOINT" in named and "TENSORQUILL_JUDGE_TOKEN" in named  # the search finds names at all
    missing = {name: sorted(where) for name, where in named.items()
               if name not in environment.KNOWN and name not in NOT_READ}
    assert missing == {}, f"add these to tensorquill.environment.KNOWN, or to NOT_READ with a reason: {missing}"
    # Each name left out is still named somewhere, is not read, and is said to a user who sets it.
    for name in NOT_READ:
        assert name not in environment.KNOWN, name
        assert any(where.startswith("sdk/tests/") for where in named.get(name, ())), (name, named.get(name))
        read_by = [where for where in named[name] if where.startswith(("sdk/src", "server/src"))
                   and where != "sdk/src/tensorquill/environment.py"]  # the list's own comment names them
        assert read_by == [], (name, read_by)


def test_the_new_names_and_the_test_and_ci_names_are_known():
    for name in ("TENSORQUILL_DISABLED", "TENSORQUILL_QUIET", "TENSORQUILL_CAPTURE", "TENSORQUILL_DIR",
                 "TENSORQUILL_SERVER_BIN", "TENSORQUILL_JUDGE_TOKEN", "TENSORQUILL_TEST_STORE_NO_LOCKS",
                 "TENSORQUILL_S3_ENDPOINT"):
        assert name in environment.KNOWN, name


@pytest.fixture
def env(monkeypatch, tmp_path):
    for name in list(__import__("os").environ):
        if name.startswith(environment.PREFIX):
            monkeypatch.delenv(name)
    monkeypatch.setattr(environment, "_said_unknown", set())
    monkeypatch.chdir(tmp_path)
    return monkeypatch


def _init_said(**options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(nn.Linear(2, 1), sink=tensorquill.MemorySink(), **options)
    session.close()
    return [w for w in caught if "reads no environment variable" in str(w.message)], session


def test_an_unknown_name_is_said_once_with_the_closest_known_one(env):
    env.setenv("TENSORQUILL_DISABLE", "1")
    said, session = _init_said()
    assert isinstance(session, tensorquill.Session)  # a misspelt name turns nothing off
    assert [str(w.message) for w in said] == [
        "TensorQuill reads no environment variable named TENSORQUILL_DISABLE (did you mean TENSORQUILL_DISABLED?): "
        "it is ignored."]
    assert said[0].filename == __file__ and said[0].category is RuntimeWarning  # at the line that called init
    assert _init_said()[0] == []  # once a process


def test_several_unknown_names_are_said_together_and_one_with_no_close_name_plainly(env):
    env.setenv("TENSORQUILL_ENDPIONT", "grpc://x:1")
    env.setenv("TENSORQUILL_XYZZY", "1")
    said, _ = _init_said()
    assert [str(w.message) for w in said] == [
        "TensorQuill reads no environment variables named TENSORQUILL_ENDPIONT (did you mean TENSORQUILL_ENDPOINT?), "
        "TENSORQUILL_XYZZY: they are ignored."]
    env.setenv("TENSORQUILL_QUITE", "1")  # a new one later in the process is said then
    assert [str(w.message) for w in _init_said()[0]] == [
        "TensorQuill reads no environment variable named TENSORQUILL_QUITE (did you mean TENSORQUILL_QUIET?): "
        "it is ignored."]


def test_it_is_said_with_capture_off_too(env):
    env.setenv("TENSORQUILL_RUN_NAEM", "x")
    said, session = _init_said(enabled=False)
    assert isinstance(session, tensorquill.DisabledSession) and len(said) == 1 and "TENSORQUILL_RUN_NAME" in str(
        said[0].message)


def test_known_names_are_never_said(env):
    for name in environment.KNOWN:
        if name not in ("TENSORQUILL_ENDPOINT", "TENSORQUILL_DISABLED", "TENSORQUILL_COMPRESS",
                        "TENSORQUILL_CAPTURE", "TENSORQUILL_DIR"):
            env.setenv(name, "1")
    with nothing_said():
        environment.say_unknown()
        tensorquill.init(nn.Linear(2, 1), sink=tensorquill.MemorySink(), quiet=True).close()


def test_under_w_error_it_is_logged_and_init_goes_on(env, caplog):
    env.setenv("TENSORQUILL_COMPRES", "gzip")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with caplog.at_level("WARNING", logger="tensorquill"):
            session = tensorquill.init(nn.Linear(2, 1), sink=tensorquill.MemorySink(), quiet=True)
            session.close()
    assert any("TENSORQUILL_COMPRES (did you mean TENSORQUILL_COMPRESS?)" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("name", ["tensorquill_disabled", "Tensorquill_Quiet", "TENSORQUILL_quiet"])
def test_a_known_name_in_another_case_is_said_with_its_upper_case_name(env, name):
    """Every name is read in upper case, so another case is read by nothing."""
    env.setenv(name, "1")
    said, session = _init_said()
    assert isinstance(session, tensorquill.Session)  # not turned off, nor quiet: the name is not read
    assert [str(w.message) for w in said] == [
        f"TensorQuill reads no environment variable named {name} (did you mean {name.upper()}?): it is ignored."]


@pytest.mark.parametrize("name", sorted(NOT_READ))
def test_a_name_only_the_tests_use_is_said(env, name):
    env.setenv(name, "1")
    assert len(_init_said()[0]) == 1
