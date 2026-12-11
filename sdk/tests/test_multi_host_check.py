"""The multi-host check (sdk/examples/multi_host_check.py) without Docker: its row table, its command line, that
its host side imports nothing but the standard library, and the small rules it shares with the package. The rows
themselves need Docker and run only by hand (the README's "Ranks on several hosts").
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

from tensorquill import evidence as ev

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "multi_host_check.py"
DOCKERFILE = SCRIPT.parent / "multi_host" / "Dockerfile"


def _module():
    spec = importlib.util.spec_from_file_location("multi_host_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_row_has_one_function_and_a_name_of_its_own():
    module = _module()
    ids = [row[0] for row in module.ROWS]
    assert len(set(ids)) == len(ids) == len(module.ROWS)
    assert set(module.ROW_FUNCTIONS) == set(ids)
    assert len({row[1] for row in module.ROWS}) == len(ids)
    assert ids[:3] == ["1", "2", "3"] and ids[-1] == "9"


def test_list_prints_one_line_a_row_without_docker():
    result = subprocess.run([sys.executable, str(SCRIPT), "--list"], capture_output=True, text=True, timeout=60,
                            env={"PATH": "/nonexistent"})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert [line.split(" ", 2)[1] for line in lines] == [row[0] for row in _module().ROWS]
    assert all(line.startswith("row ") and ": " in line for line in lines)


def test_help_and_an_unknown_row():
    assert subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, timeout=60).returncode == 0
    refused = subprocess.run([sys.executable, str(SCRIPT), "--rows", "1,10"], capture_output=True, text=True,
                             timeout=60)
    assert refused.returncode == 2 and "unknown rows ['10']" in refused.stderr


def test_the_host_side_imports_the_standard_library_only():
    code = ("import importlib.util, json, sys; spec = importlib.util.spec_from_file_location('m', sys.argv[1]); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "print(json.dumps(sorted(n for n in ('torch', 'tensorquill', 'pyarrow', 'numpy') if n in sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code, str(SCRIPT)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


def test_a_stopped_rank_is_the_packages_stopped_rank():
    module = _module()
    entries = [{"state": state, "severity": severity}
               for state in ("active", "starting", "paused", "silent", "unresponsive", "reconnecting", "lost",
                             "finished", "capture_stopped")
               for severity in (None, "warning", "critical")]
    assert [module.is_stopped(e) for e in entries] == [ev.rank_is_stopped(e) for e in entries]
    assert module._label_stopped("unresponsive/warning [stream open]")
    assert not module._label_stopped("reconnecting [stream dropped]")
    assert module._label_state("silent/warning (eval)") == "silent"


def test_values_are_compared_as_the_judges_tests_compare_them():
    differences = _module()._differences
    assert differences({"a": [1.0, math.nan]}, {"a": [1.0 + 1e-13, None]}, "x") == []
    assert differences({"a": 1.0}, {"a": 1.0 + 1e-9}, "x") == ["x.a: 1.0 != 1.000000001"]
    assert differences({"a": 1}, {"b": 1}, "x") == ["x: keys differ by ['a', 'b']"]
    assert differences([True], [1], "x") == ["x[0]: True != 1"]


def test_the_image_is_built_on_the_declared_floors():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "FROM python:3.11-" in text and "torch==2.6.0" in text and "pyarrow==17.0.0" in text
