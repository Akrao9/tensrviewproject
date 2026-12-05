"""`python -m tensorquill send`'s usage errors, and the command without pyarrow (lane L, Dec 4, 2026): each ends with
exit code 2 and words that say what to do, and no traceback. Needs neither the server binary nor pyarrow, so the plain
CI jobs run it; the sends themselves are in test_send_command.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import tensorquill

SRC = Path(tensorquill.__file__).resolve().parents[1]
SENDER_ENV = ("TENSORQUILL_ENDPOINT", "TENSORQUILL_TOKEN", "TENSORQUILL_TLS_CA")


def run(cwd: Path, *args: str, code: str | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    child = {k: v for k, v in os.environ.items() if k not in SENDER_ENV}
    child["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
    # Without NumPy (the plain CI jobs), importing PyTorch itself warns on standard error, which is not the command's.
    child["PYTHONWARNINGS"] = "ignore:Failed to initialize NumPy"
    child.update(env or {})
    argv = ["-c", code, *args] if code is not None else ["-m", "tensorquill", "send", *args]
    return subprocess.run([sys.executable, *argv], cwd=cwd, env=child, capture_output=True, text=True, timeout=120)


def records(path: Path, run_id: str = "r", steps: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run_id, "rank": 0, "step": s, "ts": 1.0}) + "\n"
                            for s in range(steps)), encoding="utf-8")
    return path


def test_no_endpoint_is_a_usage_error(tmp_path):
    path = records(tmp_path / "r.rank0.jsonl")
    done = run(tmp_path, str(path))
    assert done.returncode == 2, done.stdout + done.stderr
    assert "TENSORQUILL_ENDPOINT" in done.stderr and "--endpoint" in done.stderr
    assert "Traceback" not in done.stderr and done.stdout == ""


def test_an_endpoint_that_is_not_grpc_is_a_usage_error(tmp_path):
    path = records(tmp_path / "r.rank0.jsonl")
    done = run(tmp_path, str(path), "--endpoint", "http://127.0.0.1:1")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "grpc://" in done.stderr and "Traceback" not in done.stderr


def test_no_records_file_found_is_a_usage_error(tmp_path):
    (tmp_path / "empty").mkdir()
    for args in ([str(tmp_path / "empty")], [], [str(tmp_path / "missing.rank0.jsonl")]):
        done = run(tmp_path, *args, "--endpoint", "grpc://127.0.0.1:1")  # no tensorquill-out/ in tmp_path either
        assert done.returncode == 2, (args, done.stdout + done.stderr)
        assert "no records file" in done.stderr, (args, done.stderr)
        assert "Traceback" not in done.stderr and done.stdout == ""


def test_a_run_id_that_no_file_holds_is_a_usage_error(tmp_path):
    records(tmp_path / "tensorquill-out" / "r.rank0.jsonl")
    done = run(tmp_path, "--run-id", "other", "--endpoint", "grpc://127.0.0.1:1")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "no records file of run 'other'" in done.stderr and "r.rank0.jsonl" not in done.stdout
    assert "Traceback" not in done.stderr


_WITHOUT_PYARROW = """
import sys

class _NoPyarrow:
    def find_spec(self, name, path=None, target=None):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
        return None

sys.meta_path.insert(0, _NoPyarrow())
sys.argv = ["tensorquill", "send", *sys.argv[1:]]
from tensorquill.evidence import main
main()
"""


def test_without_pyarrow_one_line_names_the_extra_and_exit_2(tmp_path):
    path = records(tmp_path / "r.rank0.jsonl")
    done = run(tmp_path, str(path), "--endpoint", "grpc://127.0.0.1:1", code=_WITHOUT_PYARROW)
    assert done.returncode == 2, done.stdout + done.stderr
    said = done.stderr.strip().splitlines()
    assert len(said) == 1 and "flight" in said[0] and "pyarrow" in said[0], done.stderr
    assert "Traceback" not in done.stderr and done.stdout == ""


def test_help_names_the_command_and_its_options(tmp_path):
    done = run(tmp_path, "--help")
    assert done.returncode == 0, done.stderr
    for word in ("--endpoint", "--timeout", "--run-id", "--tls-ca", "TENSORQUILL_TOKEN", "tensorquill-out",
                 "--from-start", "--offsets"):
        assert word in done.stdout, word


def test_timeout_and_jobs_are_bounded(tmp_path):
    path = records(tmp_path / "r.rank0.jsonl")
    for option, value in (("--timeout", "0"), ("--timeout", "1e9"), ("--timeout", "nan"), ("--jobs", "0"),
                          ("--jobs", "1000")):
        done = run(tmp_path, str(path), "--endpoint", "grpc://127.0.0.1:1", option, value)
        assert done.returncode == 2, (option, value, done.stdout + done.stderr)
        assert option in done.stderr and "Traceback" not in done.stderr and done.stdout == ""


def test_an_offsets_folder_that_cannot_be_made_is_a_usage_error(tmp_path):
    path = records(tmp_path / "r.rank0.jsonl")
    blocker = tmp_path / "a-file"
    blocker.write_text("not a folder", encoding="utf-8")
    done = run(tmp_path, str(path), "--endpoint", "grpc://127.0.0.1:1", "--offsets", str(blocker / "below"))
    assert done.returncode == 2, done.stdout + done.stderr
    assert "--offsets" in done.stderr and "unrecognized" not in done.stderr
    assert "Traceback" not in done.stderr and done.stdout == ""
