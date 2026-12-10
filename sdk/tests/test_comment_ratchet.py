"""The ban on comments and its ratchet (tools/comments.py), added Dec 10, 2026 with the comment audit.

Held here: what counts as a comment in each language, that the tree is at its allowances, that an added comment fails
and a removed one fails until the allowance is lowered, that an allowance never goes up, and that deleting comments
leaves a file's code as it was.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "comments.py"

spec = importlib.util.spec_from_file_location("tensorquill_comments_tool", TOOL)
comments = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comments)

PYTHON = '''#!/usr/bin/env python
"""A module docstring with a # in it."""
x = 1  # trailing
# own line one
# own line two
y = "# in a string"  # type: ignore
def f():
    """A docstring."""
    # inside

    return (1,  # in an expression
            2)
'''
RUST = '''//! A crate doc comment.
/// An item doc comment.
fn f<'a>(x: &'a str) -> char { // trailing
    let _slash = '/'; let _text = "// in a string"; let _raw = r#"/* in a raw string */ // too"#;
    // SAFETY: a directive
    /* a block
       of two lines */
    let _url = "http://example.invalid"; // another
    x.chars().next().unwrap()
}
'''
JAVASCRIPT = '''const strip = (t) => t.replace(/\\/\\*[\\s\\S]*?\\*\\//g, "").replace(/^\\s*\\/\\/.*$/gm, ""); // trailing
const text = "// in a string";
// own line
const ratio = a / b; /* inline */ const more = 1;
'''
OTHERS = {
    "a.css": ("/* one */\n.a { color: red; } /* two */\n", 2),
    "a.sh": ("#!/bin/sh\n# one\necho '# in a string' # two\n# shellcheck disable=SC2086\n", 2),
    "a.yml": ("# one\nkey: value # two\ntext: 'a # in a string'\n", 2),
    "a.toml": ("# one\nkey = \"a # in a string\"\n[table] # two\n", 2),
}


def test_a_comment_is_counted_and_a_docstring_a_string_and_a_directive_are_not():
    assert comments.counts("a.py", PYTHON) == {"comments": 5, "own_lines": 3, "trailing": 2, "directives": 2}
    assert comments.counts("a.rs", RUST) == {"comments": 3, "own_lines": 2, "trailing": 2, "directives": 1}
    assert comments.counts("a.js", JAVASCRIPT) == {"comments": 3, "own_lines": 1, "trailing": 2, "directives": 0}
    for path, (text, expected) in OTHERS.items():
        assert comments.counts(path, text)["comments"] == expected, path


def test_a_vendored_file_is_left_out_and_a_licence_banner_is_a_directive(tmp_path):
    (tmp_path / "ui" / "vendor").mkdir(parents=True)
    (tmp_path / "ui" / "vendor" / "lib.js").write_text("// theirs\nvar a = 1;\n", encoding="utf-8")
    (tmp_path / "ui" / "own.js").write_text("/*! a licence banner */\n// ours\nvar b = 2;\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    assert comments.count_all(tmp_path, []) == {"ui/own.js": 1}
    assert comments.strip("ui/own.js", (tmp_path / "ui" / "own.js").read_text(encoding="utf-8")) == (
        "/*! a licence banner */\nvar b = 2;\n")


def test_a_hash_colon_line_over_a_name_is_documentation_in_python():
    text = "#: How many steps a window holds.\n#: Measured, not chosen.\nWINDOW = 13\n# ours\n"
    assert comments.counts("a.py", text)["comments"] == 1
    assert comments.strip("a.py", text) == "#: How many steps a window holds.\n#: Measured, not chosen.\nWINDOW = 13\n"


def test_a_block_that_opens_with_two_stars_is_documentation_in_javascript_and_css():
    text = "/** What f gives.\n * @returns {number}\n */\nfunction f() { return 1; } /* ours */\n"
    assert comments.counts("a.js", text)["comments"] == 1
    assert comments.strip("a.js", text) == "/** What f gives.\n * @returns {number}\n */\nfunction f() { return 1; }\n"
    assert comments.counts("a.css", "/** the palette */\n.a { color: red; }\n")["comments"] == 0


def test_the_lines_under_an_own_line_directive_are_the_rest_of_it():
    text = "fn f() {\n    // SAFETY: the pointer is valid,\n    // and nothing else holds it.\n    unsafe { g() }\n    // ours\n}\n"
    assert comments.counts("a.rs", text) == {"comments": 1, "own_lines": 1, "trailing": 0, "directives": 2}
    assert comments.strip("a.rs", text) == (
        "fn f() {\n    // SAFETY: the pointer is valid,\n    // and nothing else holds it.\n    unsafe { g() }\n}\n")


def test_neighbouring_own_line_comments_are_one_unit_with_an_id_of_file_and_first_line():
    found = comments.units("a.py", PYTHON)
    assert [(u["id"], u["end"], u["own"]) for u in found] == [
        ("a.py:3", 3, False), ("a.py:4", 5, True), ("a.py:9", 9, True), ("a.py:11", 11, False)]
    assert found[1]["text"] == "# own line one\n# own line two"
    assert [(u["line"], u["end"]) for u in comments.units("a.rs", RUST)] == [(3, 3), (6, 7), (8, 8)]


@pytest.mark.parametrize("path, text", [("a.py", PYTHON), ("a.rs", RUST), ("a.js", JAVASCRIPT),
                                        *((path, text) for path, (text, _) in OTHERS.items())])
def test_deleting_the_comments_leaves_the_code_and_the_directives(path, text):
    stripped = comments.strip(path, text)
    assert comments.counts(path, stripped)["comments"] == 0
    assert comments.counts(path, stripped)["directives"] == comments.counts(path, text)["directives"]
    assert comments.code_shape(path, stripped) == comments.code_shape(path, text)
    assert comments.strip(path, stripped) == stripped


def test_deleted_python_comments_take_their_lines_and_one_of_two_blank_lines():
    assert comments.strip("a.py", PYTHON) == '''#!/usr/bin/env python
"""A module docstring with a # in it."""
x = 1
y = "# in a string"  # type: ignore
def f():
    """A docstring."""

    return (1,
            2)
'''
    assert comments.strip("a.py", "a = 1\n\n# between\n\nb = 2\n") == "a = 1\n\nb = 2\n"
    assert comments.strip("a.py", "def f():\n    # first\n\n    return 1\n") == "def f():\n    return 1\n"


def test_the_code_shape_differs_when_code_differs():
    assert comments.code_shape("a.py", "x = 1  # one\n") != comments.code_shape("a.py", "x = 2  # one\n")
    assert comments.code_shape("a.rs", 'let a = "x y";\n') != comments.code_shape("a.rs", 'let a = "xy";\n')
    assert comments.code_shape("a.rs", "let a = 1; // c\n") == comments.code_shape("a.rs", "let  a = 1;\n")


def test_a_file_over_its_allowance_fails_and_one_under_it_fails_until_the_allowance_is_lowered():
    allowed = {"old.py": 3}
    assert comments.problems({"old.py": 3}, allowed) == []
    over = comments.problems({"old.py": 4}, allowed)
    assert len(over) == 1 and "old.py: 4 comments where 3 are allowed" in over[0]
    new_file = comments.problems({"old.py": 3, "new.rs": 1}, allowed)
    assert len(new_file) == 1 and "new.rs: 1 comments where 0 are allowed" in new_file[0]
    under = comments.problems({"old.py": 2}, allowed)
    assert len(under) == 1 and "baseline still says 3" in under[0]
    gone = comments.problems({}, allowed)
    assert len(gone) == 1 and "old.py: 0 comments" in gone[0]


def test_lowering_never_raises_an_allowance_and_never_adds_a_file():
    assert comments.lowered({"a.py": 2, "b.py": 9, "new.py": 4}, {"a.py": 5, "b.py": 7, "c.py": 1}) == {"a.py": 2, "b.py": 7}


def test_the_tree_is_at_its_allowances():
    allowed = json.loads((REPO / comments.BASELINE).read_text(encoding="utf-8"))
    found = comments.problems(comments.count_all(REPO, []), allowed)
    assert not found, "\n".join(found)


def test_the_commands_fail_on_an_added_comment_and_pass_again_once_it_is_gone_or_lowered(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    def run(command):
        return subprocess.run([sys.executable, str(TOOL), command, str(tmp_path)], capture_output=True, text=True)

    (tmp_path / "tools").mkdir()
    (tmp_path / "a.py").write_text("x = 1  # one\n# two\n", encoding="utf-8")
    (tmp_path / "b.rs").write_text("fn f() {}\n", encoding="utf-8")
    (tmp_path / comments.BASELINE).write_text('{"a.py": 2}\n', encoding="utf-8")
    git("init", "-q")
    git("add", "-A")
    assert run("check").returncode == 0

    (tmp_path / "b.rs").write_text("// added\nfn f() {}\n", encoding="utf-8")
    added = run("check")
    assert added.returncode == 1 and "b.rs: 1 comments where 0 are allowed" in added.stdout
    assert run("baseline").returncode == 0
    assert json.loads((tmp_path / comments.BASELINE).read_text(encoding="utf-8")) == {"a.py": 2}
    assert run("check").returncode == 1

    (tmp_path / "b.rs").write_text("fn f() {}\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n# two\n", encoding="utf-8")
    removed = run("check")
    assert removed.returncode == 1 and "baseline still says 2" in removed.stdout
    assert run("baseline").returncode == 0
    assert json.loads((tmp_path / comments.BASELINE).read_text(encoding="utf-8")) == {"a.py": 1}
    assert run("check").returncode == 0

    stripped = subprocess.run([sys.executable, str(TOOL), "strip", str(tmp_path), "a.py"], capture_output=True, text=True)
    assert stripped.returncode == 0 and (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert run("check").returncode == 1
    assert run("baseline").returncode == 0
    assert json.loads((tmp_path / comments.BASELINE).read_text(encoding="utf-8")) == {}
