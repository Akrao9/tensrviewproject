"""The page `tensorquill-server --ui` serves (server/ui/): what it holds in common with the SDK and what it reads.

- Its table of each incident kind's class equals `evidence.INCIDENT_CLASSES`, so a kind added or moved in the SDK
  breaks a test, not the page.
- Its pure functions pass their own tests (server/tests/page/), run with Node where Node is installed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tensorquill import evidence

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "server" / "ui"


def ui_file(name: str) -> str:
    path = UI / name
    if not path.is_file():
        pytest.skip("server/ not in this checkout")
    return path.read_text(encoding="utf-8")


def test_the_page_gives_each_kind_the_class_the_sdk_gives_it():
    text = ui_file("js/logic.js")
    block = re.search(r"export const KIND_CLASS = \{(.*?)\n\};", text, re.S)
    assert block, "KIND_CLASS not found in logic.js"
    table = dict(re.findall(r"^\s*([a-z_]+): \"([a-z]+)\",$", block.group(1), re.M))
    assert table == evidence.INCIDENT_CLASSES


def test_the_page_s_pure_functions_pass_their_tests():
    ui_file("js/logic.js")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the page's JavaScript tests run with it")
    done = subprocess.run([node, str(ROOT / "server" / "tests" / "page" / "run.mjs")], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert " passed, 0 failed" in done.stdout
