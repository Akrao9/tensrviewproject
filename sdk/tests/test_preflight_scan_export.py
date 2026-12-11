"""`tensorquill.scan` is the pre-flight function, whatever was imported first (the join of the capture and packaging
lanes, Dec 10, 2026).

The package binds its torch-backed names on first use. A submodule named like one of them would take the name over
once imported (Python binds a submodule on its package), which is why the function lives in `preflight.py`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def _python(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


def test_scan_is_the_function_before_and_after_its_module_is_imported():
    done = _python(
        "import tensorquill, torch\n"
        "first = tensorquill.scan\n"
        "import tensorquill.preflight\n"
        "from tensorquill import scan\n"
        "assert first is scan is tensorquill.preflight.scan and callable(scan)\n"
        "model = torch.nn.Linear(2, 2)\n"
        "found = tensorquill.scan(model, torch.optim.SGD(model.parameters(), lr=0.1))\n"
        "print([f['status'] for f in found if f['check'] == 'optimizer_ownership'])\n")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "['ok']"


def test_the_package_has_no_submodule_named_scan():
    assert not (SRC / "tensorquill" / "scan.py").exists() and not (SRC / "tensorquill" / "scan").exists()
