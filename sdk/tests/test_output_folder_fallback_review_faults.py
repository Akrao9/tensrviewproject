"""Faults a reviewer found in init's fall back to the temporary folder (lane F, reviewed at 80221cfa on Dec 4, 2026).
Each test fails at that tip. Tests only.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from test_output_folder_fallback import _run, denied, place  # noqa: F401  the fixture and helpers of the lane's tests

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX modes and owners only")

SRC = str(Path(tensorquill.__file__).parents[1])


def test_a_fall_back_folder_of_this_users_that_others_can_read_is_not_written_into(place):
    """The lane says the fall back folder is made 0700, for this user alone. A tensorquill-out under the temporary
    folder that this user made earlier at 0755 (mkdir with the usual umask) passes the check, which reads only the
    write bits (0o022): at 80221cfa the records file, the run manifest (with its config), the end marker and the
    beat file are written there at 0644, readable by every user of a shared /tmp."""
    work, temp = place
    (temp / "tensorquill-out").mkdir()
    (temp / "tensorquill-out").chmod(0o755)
    old = os.umask(0o022)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        os.umask(old)
    assert error is None
    written = Path(session._sink.path)
    folder_mode = stat.S_IMODE(written.parent.stat().st_mode)
    assert not folder_mode & 0o077, (str(written), oct(folder_mode))


CWD_UNREADABLE = """
import os, sys, tempfile
import torch, tensorquill
from torch import nn
work, parent, temp = sys.argv[1], sys.argv[2], sys.argv[3]
tempfile.tempdir = temp
sys.path = [p for p in sys.path if p]
os.chdir(work)
os.chmod(work, 0o555)
os.chmod(parent, 0)
try:
    try:
        os.getcwd()
    except OSError:
        print("GETCWD_FAILS")
    else:
        print("GETCWD_WORKS")
    model = nn.Linear(4, 4)
    try:
        session = tensorquill.init(model, run_id="cw", every=1, quiet=True)
    except BaseException as error:
        print("RAISED", type(error).__name__, error)
    else:
        session.close()
        print("RETURNED")
finally:
    os.chmod(parent, 0o755)
    os.chmod(work, 0o755)
"""


def test_a_working_folder_whose_path_cannot_be_read_still_falls_back(tmp_path):
    """The working folder is read-only and os.getcwd() fails (an ancestor of mode 000: EACCES on macOS; Linux's
    getcwd needs no permission, so there this skips). The first open fails with EACCES, a permission reason, and
    at 80221cfa _open_records_file's os.path.abspath(path.parent) (capture.py, before any try) raises
    PermissionError out of init into the training script."""
    temp = tmp_path / "temp"
    temp.mkdir()
    parent = tmp_path / "parent"
    work = parent / "work"
    work.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL_")}
    env["PYTHONPATH"] = os.pathsep.join([SRC, env.get("PYTHONPATH", "")])
    try:
        done = subprocess.run([sys.executable, "-c", CWD_UNREADABLE, str(work), str(parent), str(temp)],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    finally:
        parent.chmod(0o755)
        work.chmod(0o755)
    if "GETCWD_WORKS" in done.stdout:
        pytest.skip("os.getcwd() needs no permission here")
    assert "RETURNED" in done.stdout, done.stdout + done.stderr
