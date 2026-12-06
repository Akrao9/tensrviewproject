"""The pages at the repository's root (README.md, CHANGELOG.unreleased.md, BREAKING.md): their links resolve, they
promise no PyPI release, dashboard or contact, a web page only as the server's --ui builds it, the quickstart is Python, and the numbers, flags and commands they
state are the tree's own. Read as text, beside the code.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tensorquill import evidence, judge

SDK = Path(__file__).resolve().parents[1]
ROOT = SDK.parent
PAGES = ("README.md", "CHANGELOG.unreleased.md", "BREAKING.md")


def page(name: str) -> str:
    path = ROOT / name
    if not path.is_file():
        pytest.skip(f"no {name} in this checkout")
    return path.read_text(encoding="utf-8")


def server_source() -> str:
    folder = ROOT / "server" / "src"
    if not folder.is_dir():
        pytest.skip("server/ not in this checkout")
    return "\n".join(path.read_text(encoding="utf-8") for path in folder.rglob("*.rs"))


@pytest.mark.parametrize("name", PAGES)
def test_every_link_resolves_and_none_leaves_the_repository(name):
    text = page(name)
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links, name
    for link in links:
        assert not re.match(r"[a-z]+:", link), f"{name} links outside the repository: {link}"
        assert (ROOT / link.split("#", 1)[0]).exists(), f"{name}: {link} does not exist"


@pytest.mark.parametrize("name", PAGES)
def test_no_page_promises_a_release_a_dashboard_or_a_contact(name):
    text = page(name)
    assert not re.search(r"https?://", text), name
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text), name
    # tomli is the one package named: on Python 3.10 requirements.py needs it, as CI's install step does.
    assert not re.search(r"pip install (?!-r |--no-deps |tomli\b)", text.replace("python -m pip", "pip")), name
    assert not re.search(r"(?<!not )on PyPI", text.replace("Neither package is on PyPI", "")), name
    assert not re.search(r"dashboard", text, re.I), name
    if re.search(r"--ui\b|\bweb (page|UI|interface)|\bbrowser\b", text, re.I):
        # The page is the server's (--ui, server/ui/): a page may name it only while the tree builds it.
        source = server_source()
        assert re.search(r"#\[arg\(long\)\]\s*ui: bool,", source) and "pub static FILES" in source, name
        assert (ROOT / "server" / "ui" / "index.html").is_file(), name


def test_the_quickstart_is_python_and_the_readme_states_the_trees_facts():
    text = page("README.md")
    quick = text.split("## Quickstart", 1)[1]
    ast.parse(re.search(r"```python\n(.*?)```", quick, re.S).group(1))
    assert f"one protocol number ({judge.PROTOCOL})" in text
    assert f"{len(evidence.INCIDENT_CLASSES)} kinds of incident" in text
    pyproject = (SDK / "pyproject.toml").read_text(encoding="utf-8")
    assert 'tensorquill-mcp = "tensorquill.mcp_server:main"' in pyproject and "`tensorquill-mcp PATH`" in text
    assert "python -m pip install -r <(python sdk/packaging/requirements.py flight)" in text
    assert "python -m pip install --no-deps -e sdk" in text


def test_the_changes_name_the_trees_protocol_kinds_and_flags():
    changes, breaking = page("CHANGELOG.unreleased.md"), page("BREAKING.md")
    assert f"protocol {judge.PROTOCOL}" in changes and f"at protocol {judge.PROTOCOL}" in breaking
    assert f"{len(evidence.INCIDENT_CLASSES)} in all" in changes
    for kind in ("routing_entropy_collapse", "replica_activation_mismatch"):
        assert kind in evidence.INCIDENT_CLASSES and f"`{kind}`" in changes
    source = server_source()
    for flag in set(re.findall(r"`(--[a-z][a-z-]+)", changes + breaking)):
        if flag in ("--detectors", "--top-k"):  # the SDK's command line had them until Dec 6, 2026: named as gone
            assert flag not in (SDK / "src" / "tensorquill" / "evidence.py").read_text(encoding="utf-8"), flag
        elif flag == "--below-precision":  # the SDK's command line, not the server's
            assert flag in (SDK / "src" / "tensorquill" / "evidence.py").read_text(encoding="utf-8"), flag
        else:
            assert f'"{flag}' in source or f"{flag}" in source, flag
    assert "--thresholds" in breaking and "detect" in breaking
