"""The pages at the repository's root (README.md, CHANGELOG.unreleased.md, BREAKING.md): their links resolve, the
quickstart is Python, and the protocol number, the count of incident kinds and the flags they state are the tree's own.

The user pages that ship (the SDK's and the server's READMEs, the agent instructions, the fuzzing README and every
decision record under docs/adr/): each relative link and heading anchor resolves, and each outside link is a well
formed https address, never fetched. Every docs/adr/ page a file of the repository cites exists.
"""

from __future__ import annotations

import ast
import itertools
import os
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit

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


def test_the_quickstart_is_python_and_the_readme_states_the_trees_facts():
    text = page("README.md")
    quick = text.split("## Quickstart", 1)[1]
    ast.parse(re.search(r"```python\n(.*?)```", quick, re.S).group(1))
    assert f"one protocol number ({judge.PROTOCOL})" in text
    assert f"{len(evidence.INCIDENT_CLASSES)} kinds of incident" in text
    pyproject = (SDK / "pyproject.toml").read_text(encoding="utf-8")
    assert 'tensorquill-mcp = "tensorquill.mcp_server:main"' in pyproject


def test_the_changes_name_the_trees_protocol_kinds_and_flags():
    changes, breaking = page("CHANGELOG.unreleased.md"), page("BREAKING.md")
    assert f"protocol {judge.PROTOCOL}" in changes and f"at protocol {judge.PROTOCOL}" in breaking
    assert f"{len(evidence.INCIDENT_CLASSES)} in all" in changes
    for kind in ("routing_entropy_collapse", "replica_activation_mismatch"):
        assert kind in evidence.INCIDENT_CLASSES
    source = server_source()
    for flag in set(re.findall(r"`(--[a-z][a-z-]+)", changes + breaking)):
        if flag in ("--detectors", "--top-k"):  # the SDK's command line had them until Dec 6, 2026: named as gone
            assert flag not in (SDK / "src" / "tensorquill" / "evidence.py").read_text(encoding="utf-8"), flag
        elif flag == "--below-precision":  # the SDK's command line, not the server's
            assert flag in (SDK / "src" / "tensorquill" / "evidence.py").read_text(encoding="utf-8"), flag
        elif flag == "--thresholds":
            assert flag not in source, "named as gone from the server, and the server's source still holds it"
            assert f'"{flag}"' in (SDK / "src" / "tensorquill" / "judge.py").read_text(encoding="utf-8"), "serve keeps it"
        else:
            assert f'"{flag}' in source or f"{flag}" in source, flag


USER_PAGES = (
    "sdk/README.md",
    "server/README.md",
    "sdk/AGENT_INSTRUCTIONS.md",
    "sdk/RUN_ON_YOUR_JOB.md",
    "sdk/tests/golden/README.md",
    "server/fuzz/README.md",
    "docs/adr/README.md",
    "GPU_RUN_SHEET.md",
    "experiments/gate1/README.md",
    "experiments/moe-bakeoff/README.md",
    "experiments/nanomoe/README.md",
    "experiments/read-api/README.md",
    "experiments/rule-selection/GATE1_AMENDMENT_DRAFT.md",
    "experiments/rule-selection/RESULTS.md",
    "experiments/rule-selection/THRESHOLDS.md",
    "experiments/traincheck-bugs/README.md",
    "experiments/traincheck-bugs/RESULTS.md",
)
ADR_CITATION = re.compile(r"docs/adr/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]*[A-Za-z0-9_-]\.md")
CITING_FOLDERS = ("sdk", "server", "tools", "experiments", "docs", ".claude/skills")
SKIPPED_FOLDERS = {".venv", "target", "node_modules", "__pycache__"}


def shipped_pages() -> list[str]:
    """The user pages that ship, then every decision record under docs/adr/, as paths from the root."""
    adr = ROOT / "docs" / "adr"
    records = sorted(path.relative_to(ROOT).as_posix() for path in adr.rglob("*.md")) if adr.is_dir() else []
    return list(USER_PAGES) + [name for name in records if name not in USER_PAGES]


def github_slug(heading: str) -> str:
    """The anchor GitHub gives a heading: its markup removed, lower case, every character that is not a letter, a
    digit, a mark, an underscore, a hyphen or a space removed, then each space a hyphen. This is GitHub's documented
    rule ("Section links" in "Basic writing and formatting syntax", read Dec 10, 2026), as github-slugger implements
    it; a repeated anchor gets -1, -2 and so on, which `heading_anchors` adds. The page's own example link writes the
    Greek letter in capitals, against its rule that letters are lower-cased; the rule is followed here.
    """
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip())
    text = re.sub(r"<[^>]+>", "", text).replace("`", "").replace("*", "")
    text = re.sub(r"(?<![0-9A-Za-z])_+|_+(?![0-9A-Za-z])", "", text)
    kept = "".join(
        char for char in text.lower()
        if char in "_- " or unicodedata.category(char)[0] in "LNM"
    )
    return kept.replace(" ", "-")


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("Sample Section", "sample-section"),
        ("This'll be a _Helpful_ Section About the Greek Letter Θ!", "thisll-be-a-helpful-section-about-the-greek-letter-θ"),
        ("This heading is not unique in the file", "this-heading-is-not-unique-in-the-file"),
        ("`kind_checks` and `not_checked`", "kind_checks-and-not_checked"),
        ("Gate 1: held-out cases (Dec 4, 2026)", "gate-1-held-out-cases-dec-4-2026"),
        ("A [linked](https://example.com) **bold** word", "a-linked-bold-word"),
        ("Two  spaces", "two--spaces"),
    ],
)
def test_github_slug_follows_githubs_documented_rule(heading, anchor):
    assert github_slug(heading) == anchor


def test_a_repeated_heading_gets_a_numbered_anchor():
    text = "# Example headings\n\n## This heading is not unique in the file\n\n```\n# not a heading\n```\n\n## This heading is not unique in the file\n"
    assert heading_anchors(text) == {
        "example-headings",
        "this-heading-is-not-unique-in-the-file",
        "this-heading-is-not-unique-in-the-file-1",
    }


def without_code(text: str) -> str:
    """The page with its fenced code blocks and inline code spans blanked, so a link written as code is not read."""
    text = re.sub(r"^(`{3,}|~{3,}).*?^\1[^\n]*$", "", text, flags=re.S | re.M)
    return re.sub(r"(`+)(?!`).+?(?<!`)\1(?!`)", "", text, flags=re.S)


def heading_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    for line in re.sub(r"^(`{3,}|~{3,}).*?^\1[^\n]*$", "", text, flags=re.S | re.M).splitlines():
        match = re.match(r" {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$", line)
        if not match:
            continue
        slug = github_slug(match.group(1))
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def markdown_links(text: str) -> list[str]:
    """Every link target of a page: inline links and images, reference definitions and autolinks, outside code."""
    prose = without_code(text)
    inline = re.findall(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)", prose)
    references = re.findall(r"^ {0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)", prose, flags=re.M)
    autolinks = re.findall(r"<([a-z][a-z0-9+.-]*:[^>\s]+)>", prose)
    return inline + references + autolinks


@pytest.mark.parametrize("name", shipped_pages())
def test_every_link_of_a_shipped_page_resolves_or_is_a_well_formed_outside_address(name):
    """A relative link names a file of the repository and an anchor names a heading of the page it points at. An
    outside link is only checked to be https with a host: a test never fetches it.
    """
    text = page(name)
    here = (ROOT / name).parent
    broken = []
    for link in markdown_links(text):
        if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", link):
            parts = urlsplit(link)
            if parts.scheme != "https" or not parts.hostname:
                broken.append(f"{link}: an outside link must be https with a host")
            continue
        target, _, anchor = link.partition("#")
        path = (here / unquote(target)).resolve() if target else (ROOT / name).resolve()
        if ROOT.resolve() not in (path, *path.parents) or not path.exists():
            broken.append(f"{link}: no such file in the repository")
            continue
        if anchor and path.suffix == ".md" and anchor not in heading_anchors(path.read_text(encoding="utf-8")):
            broken.append(f"{link}: no heading of {path.relative_to(ROOT.resolve()).as_posix()} has this anchor")
    assert not broken, f"{name}: " + "; ".join(broken)


def adr_citations() -> dict[str, list[str]]:
    """Every docs/adr/ page named in a source file, test, README or skill of the repository, with where it is named."""
    cited: dict[str, list[str]] = {}
    walks = [os.walk(ROOT / name) for name in CITING_FOLDERS] + [[(str(ROOT), [], [path.name for path in ROOT.glob("*.md")])]]
    for folder, folders, files in itertools.chain.from_iterable(walks):
        folders[:] = [name for name in folders if name not in SKIPPED_FOLDERS]
        for file_name in files:
            path = Path(folder) / file_name
            if path.suffix not in (".py", ".rs", ".md", ".js", ".mjs", ".toml", ".yml", ".yaml", ".json"):
                continue
            where = path.relative_to(ROOT).as_posix()
            if where.startswith("docs/adr/"):
                continue
            for citation in ADR_CITATION.findall(path.read_text(encoding="utf-8", errors="replace")):
                cited.setdefault(citation, []).append(where)
    return cited


def test_every_decision_record_a_file_cites_exists():
    """The comment audit of Dec 10, 2026 moved comments into docs/adr/ pages and left pointers to them in docstrings;
    each pointer names a page that exists.
    """
    if not (ROOT / "docs" / "adr").is_dir():
        pytest.skip("docs/adr/ not in this checkout")
    cited = adr_citations()
    assert cited
    missing = {citation: where for citation, where in cited.items() if not (ROOT / citation).is_file()}
    assert not missing, missing


def declared_version(path: Path, section: str) -> str:
    """The `version = "..."` of one table of a TOML file, read by pattern since Python 3.10 has no tomllib."""
    text = path.read_text(encoding="utf-8")
    table = re.search(rf"^\[{re.escape(section)}\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    assert table, f"{path} has no [{section}] table"
    return re.search(r'^version = "([^"]+)"', table.group(1), re.M).group(1)


def test_the_root_pages_state_the_version_the_packages_declare():
    """sdk/pyproject.toml and server/Cargo.toml declare one version (server/pyproject.toml takes the crate's); the
    root README's install section states it, and so do the first lines of CHANGELOG.unreleased.md and BREAKING.md.
    """
    if not (ROOT / "server" / "Cargo.toml").is_file():
        pytest.skip("server/ not in this checkout")
    version = declared_version(SDK / "pyproject.toml", "project")
    assert declared_version(ROOT / "server" / "Cargo.toml", "package") == version
    assert 'dynamic = ["version"]' in (ROOT / "server" / "pyproject.toml").read_text(encoding="utf-8")
    text = page("README.md")
    install = text.split("## Install", 1)[1].split("\n## ", 1)[0]
    assert re.search(rf"(?<![\w.]){re.escape(version)}(?![\w.]*\d)", install), install
    for name in ("CHANGELOG.unreleased.md", "BREAKING.md"):
        assert re.search(rf"(?<![\w.]){re.escape(version)}(?![\w.]*\d)", page(name).splitlines()[0]), name
