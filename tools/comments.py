"""Comments in the tree: count them, list them, delete them, and hold the count each file may still have.

Comments are banned since Dec 10, 2026. What a comment used to hold goes where it can be found and checked: a
decision in a record under docs/adr/, a weak implementation in an issue, behaviour in a docstring or a test. The
files that still held comments on that day are listed with their counts in tools/comment_baseline.json, and a count
only goes down: a file with more comments than its line allows fails, and so does one with fewer until the line is
lowered (python tools/comments.py baseline .), so the list always says what is left.

A comment here is a '#' comment in Python, shell, YAML or TOML, and a '//' or '/* */' comment in Rust, JavaScript or
CSS. Docstrings, Rust doc comments ('///', '//!'), '/** */' blocks and Python's '#:' lines over a name are
documentation and are not counted. A directive, a
comment that a tool reads ('# type:', '# noqa', '# pragma', '// SAFETY:', a '/*!' licence banner, a shebang), is not
counted and is never deleted. Files under a folder named vendor are someone else's code: not counted, never changed.

Python is read with the standard library's tokenize, the other languages with Pygments' lexers (pytest depends on
Pygments, so it is installed wherever the tests run). Two limits of those lexers, seen on this tree on Dec 10, 2026:
a JavaScript regular expression straight after '=>' and a nested calc() in CSS come out as error tokens; the comments
of both files were still found (their counts equal a count of the lines that start a comment).

Commands, each taking the repository's root first:

    python tools/comments.py check .                  fail (exit 1) on any file away from its allowance
    python tools/comments.py baseline .               lower the allowances to today's counts; never raises one
    python tools/comments.py count . [path ...]       comments per file, as JSON
    python tools/comments.py inventory . [path ...]   every comment as one JSON line: id, file, lines, text
    python tools/comments.py strip . path [path ...]  delete every comment of the files; a file whose code would
                                                      change is left as it was and the exit is 1
"""
from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

BASELINE = "tools/comment_baseline.json"
PY_DIRECTIVE = re.compile(r"#:|#\s*(type:|noqa|pragma|pylint|fmt:|pyright|mypy|nosec|isort:|ruff:)")
PY_FIRST_LINES = re.compile(r"#(!|.*coding[:=])")
LEXED_DIRECTIVE = re.compile(
    r"/\*!|(//|/\*)\s*(SAFETY:|@ts-|eslint|prettier-ignore|#\s*sourceMappingURL|istanbul|c8 )|#(!|\s*(shellcheck|yamllint))")
SAFETY = re.compile(r"//\s*SAFETY:")
LEXED = {".rs": "rust", ".js": "javascript", ".mjs": "javascript", ".css": "css", ".sh": "bash", ".yml": "yaml",
         ".yaml": "yaml", ".toml": "toml"}


def tracked(root: Path, paths: list[str]) -> list[str]:
    """The files git tracks under the paths (all of them for no path) that are in a language read here. A file under
    a folder named vendor is someone else's code and is left out: it is not counted and never changed."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "--", *paths], capture_output=True, text=True, check=True)
    return [f for f in out.stdout.splitlines()
            if Path(f).suffix in {".py", *LEXED} and "vendor" not in Path(f).parts and (root / f).is_file()]


def _python(src: str) -> list[dict]:
    found, code_lines = [], set()
    tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    not_code = (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    for tok in tokens:
        if tok.type not in not_code:
            code_lines.update(range(tok.start[0], tok.end[0] + 1))
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            line, col = tok.start
            directive = bool(PY_DIRECTIVE.match(tok.string)) or (line <= 2 and bool(PY_FIRST_LINES.match(tok.string)))
            found.append({"line": line, "end": line, "col": col, "text": tok.string, "own": line not in code_lines,
                          "directive": directive})
    return found


def _is_comment(kind, value: str) -> bool:
    from pygments.token import Comment, String

    doc = value.lstrip().startswith("/**") and not value.lstrip().startswith("/**/")
    return kind in Comment and kind not in Comment.Preproc and kind not in String.Doc and not doc


def _tokens(src: str, language: str):
    """The lexer's tokens, with each block comment, which the lexer gives in pieces, as one token."""
    from pygments.lexers import get_lexer_by_name
    from pygments.token import Comment

    held = None
    for kind, value in get_lexer_by_name(language, stripnl=False, stripall=False, ensurenl=False).get_tokens(src):
        if kind in Comment.Multiline:
            held = (kind, (held[1] if held else "") + value)
            if held[1].rstrip().endswith("*/") and held[1].count("/*") <= held[1].count("*/"):
                yield held
                held = None
            continue
        if held:
            yield held
            held = None
        yield kind, value
    if held:
        yield held


def _lexed(src: str, language: str) -> list[dict]:
    found, pos, line, line_has_code = [], 0, 1, False
    for kind, value in _tokens(src, language):
        comment = _is_comment(kind, value) and bool(value.strip())
        if comment:
            lead = len(value) - len(value.lstrip())
            body = value.strip()
            start = pos + lead
            found.append({"line": line + value[:lead].count("\n"), "end": line + value[:lead].count("\n") + body.count("\n"),
                          "col": start - (src.rfind("\n", 0, start) + 1), "text": body,
                          "own": not line_has_code or "\n" in value[:lead], "directive": bool(LEXED_DIRECTIVE.match(body)),
                          "start": start, "stop": start + len(body)})
        elif value.strip():
            line_has_code = True
        if "\n" in value:
            line += value.count("\n")
            line_has_code = bool(value.rsplit("\n", 1)[1].strip()) and not comment
        pos += len(value)
    return found


def comments(path: str, src: str) -> list[dict]:
    """Every comment of one file, in order, the directives among them marked. The own-line comments straight under
    an own-line '// SAFETY:' are the rest of it and are marked with it."""
    suffix = Path(path).suffix
    found = _python(src) if suffix == ".py" else _lexed(src, LEXED[suffix])
    for before, c in zip(found, found[1:]):
        rest = c["own"] and c["text"].startswith("//") and c["line"] == before["end"] + 1
        if before["directive"] and before["own"] and SAFETY.match(before["text"]) and rest:
            c["directive"] = True
    return found


def units(path: str, src: str) -> list[dict]:
    """The comments as a reader sees them: a run of neighbouring own-line comments is one, a trailing comment one."""
    out: list[dict] = []
    for c in comments(path, src):
        if c["directive"]:
            continue
        last = out[-1] if out else None
        if last and c["own"] and last["own"] and c["line"] == last["end"] + 1:
            last["end"], last["text"] = c["end"], last["text"] + "\n" + c["text"]
        else:
            out.append({"id": f"{path}:{c['line']}", "file": path, "line": c["line"], "end": c["end"], "own": c["own"],
                        "text": c["text"]})
    return out


def counts(path: str, src: str) -> dict:
    found = comments(path, src)
    plain = [c for c in found if not c["directive"]]
    return {"comments": len(plain), "own_lines": sum(c["end"] - c["line"] + 1 for c in plain if c["own"]),
            "trailing": sum(1 for c in plain if not c["own"]), "directives": len(found) - len(plain)}


def count_all(root: Path, paths: list[str]) -> dict[str, int]:
    """The number of comments in each tracked file that has any."""
    out = {}
    for path in tracked(root, paths):
        n = counts(path, (root / path).read_text(encoding="utf-8"))["comments"]
        if n:
            out[path] = n
    return out


def problems(now: dict[str, int], allowed: dict[str, int]) -> list[str]:
    """What is wrong between today's counts and the allowances; nothing when every file is at its allowance."""
    out = []
    for path in sorted(set(now) | set(allowed)):
        have, may = now.get(path, 0), allowed.get(path, 0)
        if have > may:
            out.append(f"{path}: {have} comments where {may} are allowed. Comments are banned: put a decision in a "
                       "record under docs/adr/, behaviour in a docstring or a test, and a known weakness in an issue.")
        elif have < may:
            out.append(f"{path}: {have} comments where the baseline still says {may}. Lower it: "
                       "python tools/comments.py baseline .")
    return out


def lowered(now: dict[str, int], allowed: dict[str, int]) -> dict[str, int]:
    """The allowances brought down to today's counts. None goes up and no file joins the list."""
    return {path: min(may, now.get(path, 0)) for path, may in sorted(allowed.items()) if now.get(path, 0)}


def code_shape(path: str, src: str):
    """What must be equal before and after a deletion: Python's syntax tree, or for the other languages every token
    that is neither a comment nor white space."""
    suffix = Path(path).suffix
    if suffix == ".py":
        return ast.dump(ast.parse(src))
    from pygments.token import String

    return "".join(value if kind in String else "".join(value.split())
                   for kind, value in _tokens(src, LEXED[suffix]) if not _is_comment(kind, value))


def _blank(rows: list[str], index: int) -> bool:
    return 0 <= index < len(rows) and not rows[index].strip()


def strip(path: str, src: str) -> str:
    """The file without its comments. An own-line comment takes its lines with it, and one of two blank lines it
    stood between; a trailing comment takes the white space before it. Directives stay."""
    chosen = [c for c in comments(path, src) if not c["directive"]]
    if Path(path).suffix == ".py":
        rows = src.split("\n")
        for c in sorted(chosen, key=lambda c: -c["line"]):
            index = c["line"] - 1
            if not c["own"]:
                rows[index] = rows[index][: c["col"]].rstrip()
                continue
            del rows[index]
            opens = index > 0 and rows[index - 1].rstrip().endswith(":")
            if _blank(rows, index) and (index == 0 or _blank(rows, index - 1) or opens):
                del rows[index]
        return "\n".join(rows)
    out = src
    for c in sorted(chosen, key=lambda c: -c["start"]):
        start, stop = c["start"], c["stop"]
        line_start = out.rfind("\n", 0, start) + 1
        line_end = out.find("\n", stop)
        line_end = len(out) if line_end < 0 else line_end
        if out[line_start:start].strip() or out[stop:line_end].strip():
            before = out[:start] if out[stop:line_end].strip() else out[:start].rstrip(" \t")
            out = before + out[stop:]
            continue
        out = out[:line_start] + out[min(line_end + 1, len(out)):]
        before_blank = line_start == 0 or not out[out.rfind("\n", 0, line_start - 1) + 1:line_start].strip()
        next_end = out.find("\n", line_start)
        if before_blank and next_end >= 0 and not out[line_start:next_end].strip():
            out = out[:line_start] + out[next_end + 1:]
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    command, root, paths = argv[1], Path(argv[2]), argv[3:]
    baseline = root / BASELINE
    if command == "check":
        found = problems(count_all(root, []), json.loads(baseline.read_text(encoding="utf-8")))
        print("\n".join(found) if found else "every file is at its allowance")
        return 1 if found else 0
    if command == "baseline":
        allowed = json.loads(baseline.read_text(encoding="utf-8"))
        new = lowered(count_all(root, []), allowed)
        baseline.write_text(json.dumps(new, indent=0, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{sum(allowed.values())} comments allowed in {len(allowed)} files before, "
              f"{sum(new.values())} in {len(new)} now")
        return 0
    if command == "count":
        print(json.dumps(count_all(root, paths), indent=0, sort_keys=True))
        return 0
    if command == "inventory":
        for path in tracked(root, paths):
            for unit in units(path, (root / path).read_text(encoding="utf-8")):
                print(json.dumps(unit, ensure_ascii=False))
        return 0
    if command == "strip":
        if not paths:
            print("strip needs the paths to strip")
            return 2
        refused = 0
        for path in tracked(root, paths):
            src = (root / path).read_text(encoding="utf-8")
            new = strip(path, src)
            if new == src:
                continue
            if code_shape(path, src) != code_shape(path, new) or counts(path, new)["comments"]:
                print(f"left as it was, its code would change: {path}")
                refused += 1
                continue
            (root / path).write_text(new, encoding="utf-8")
            print(f"{path}: {counts(path, src)['comments']} comments and {src.count(chr(10)) - new.count(chr(10))} lines gone")
        return 1 if refused else 0
    print(f"unknown command {command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
