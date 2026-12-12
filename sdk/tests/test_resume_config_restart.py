"""`resume_config_mismatch` across a real process restart: `examples/resume_config_check.py` saves a checkpoint with
`torch.save` and its configuration sidecar in one process, exits, and loads it with `torch.load(weights_only=True)`
in a second process of the same run, against a temporary folder. Its three cases (healthy, detected, unavailable)
must each pass, and its exit status must say so. Added Dec 12, 2026 (0.1.0, row 137 of the detector list).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "resume_config_check.py"
SOURCE = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("case", ["healthy", "detected", "unavailable"])
def test_each_case_passes_across_a_process_restart(tmp_path, case):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(SOURCE), os.environ.get("PYTHONPATH")]))}
    done = subprocess.run([sys.executable, str(EXAMPLE), "--case", case, "--out", str(tmp_path)], env=env,
                          capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    summary = json.loads(done.stdout.strip().splitlines()[-1])
    (result,) = summary["results"]
    assert result["case"] == case and result["problems"] == []
    assert {"healthy": "checked", "detected": "checked", "unavailable": "unavailable"}[case] == result["kind_check"]
    assert result["incident"] is (case == "detected")
    sidecars = sorted(p.name for p in tmp_path.glob("*.tensorquill-config.rank*.json"))
    assert sidecars == ([] if case == "unavailable" else [f"{case}.pt.tensorquill-config.rank0.json"])
