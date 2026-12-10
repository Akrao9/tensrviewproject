---
name: delete-comment
description: "Audit the code comments of a path: class each one (tautology, excuse, stale, decision record), move decisions into docs/adr/ and weak implementations into issues, delete the comments with tools/comments.py, and lower the ratchet in tools/comment_baseline.json. Use when asked to delete comments, shrink the comment baseline, or repeat the comment audit. Trigger: /delete-comment [path ...]"
---

# /delete-comment

Comments are banned in this repository since Dec 10, 2026 (`tools/comments.py`, held by
`sdk/tests/test_comment_ratchet.py`). The files that still hold comments are listed with their counts in
`tools/comment_baseline.json`, and a count only goes down. This skill takes a path (or, with none, the files with the
highest counts in the baseline), classes every comment in it, saves what is worth saving, deletes the comments and
lowers the baseline.

What is a comment: a `#` comment (Python, shell, YAML, TOML) or a `//` or `/* */` comment (Rust, JavaScript, CSS).
Docstrings and Rust doc comments are documentation and stay. Directives a tool reads (`# type:`, `# noqa`,
`# pragma`, `// SAFETY:`, a `/*!` licence banner, a shebang) stay. Files under a folder named `vendor` are not ours
and are never touched.

## Steps

1. **Inventory.** `python tools/comments.py inventory . <path ...>` prints one JSON line a comment: `id`
   (`file:first line`), `file`, `line`, `end`, `own` (true for own-line comments), `text`. A run of neighbouring
   own-line comments is one unit. Count by the tool, never by eye.

2. **Class every unit**, reading the code around it, not the comment alone. Exactly one class each:

   - **tautology**: the code in the same file, or the docstring of the enclosing function, class or module, already
     shows what it says. Field and constant glosses whose uses show the meaning are tautologies. Test: a reader of
     the code alone loses nothing.
   - **excuse**: it lets a weaker implementation stand: TODO, FIXME, "for now", "good enough", "workaround", a
     swallowed error or a known wrong answer explained away. A limit that is the design (stated in a README or held
     by a test) is a decision, and so is a never-raise guard a test requires.
   - **stale**: wrong today: it names something the tree no longer has, or tells the history of code that is gone.
     Prove it with a search of the tree before classing it so.
   - **decision**: why the code is this way when the code cannot say it: a choice between ways, an ordering that
     must hold, a constraint from PyTorch, Arrow, the object store or the operating system, a measured number and
     where it was measured, the bug a line prevents. Test: without it a careful engineer could "fix" the code into
     a bug.

   Do not class by keyword. Keep a ledger (one row a unit: id, class, a reason of at most 25 words) and check that
   its ids equal the inventory's ids, in order.

3. **Save before deleting.**

   - **Decision**: write or extend a record under `docs/adr/`, one record a decision, not a comment: comments
     that rest on one decision share one record, and a decision that already has a record is added to it. A record
     has a title that states the decision, then Context, Decision and Consequences, and lists the source files it
     governs. It carries every fact the comments held (numbers, dates, hardware, versions, the bug prevented) and
     nothing the comments and the code do not show. A stale sentence inside a decision comment goes under
     Consequences as history. Check by script, not by eye, that every number and date of each decision comment is
     in its record (the first audit found 4 of 1,616 records short of one).
   - **Excuse**: write an issue: what the code does now, why that is weak, what done properly would be, and where.
     Do not fix it in the same change. The repository is public: show the user the list of issues and file them on
     GitHub (`gh issue create`) only on their word; until then they are kept with the planning records.
   - **Tautology, stale**: nothing to save.

4. **Delete.** `python tools/comments.py strip . <path ...>` deletes every comment of the files (directives stay).
   It proves each file's code did not change (Python: the syntax tree is equal; other languages: every token that is
   not a comment is equal) and leaves a file untouched, with exit 1, when it would. Then:

   - Rust: `cargo fmt --manifest-path server/Cargo.toml`, then both clippy lines of CLAUDE.md and `cargo test`.
   - Python: compile the changed files with `/usr/bin/python3`; run the tests of the changed modules and every test
     that reads source text (`inspect.getsource`, `read_text` of a file under `sdk/src`, `server/src`,
     `server/ui` or `.github`).
   - The page: `node server/tests/page/run.mjs`.
   - A test that fails because it checked a comment's words is removed with the comment. A test that finds a source
     line by its text (a trace set at a line of `capture.py`) names the line without its trailing comment. A test
     that passed only because a comment held a word (a flag named in a comment) is rewritten to check the code. Any
     other failure means the deletion is wrong.
   - Search the stripped files for docstrings and doc comments that point at a comment ("the comment above", "the
     notes above", "see above", "as each comment says"): point each at the record's path, or state the fact in the
     docstring. The first audit left 22 such pointers.

5. **Lower the ratchet.** `python tools/comments.py baseline .` (it never raises an allowance), then
   `python tools/comments.py check .` must print that every file is at its allowance, and
   `sdk/tests/test_comment_ratchet.py` must pass.

6. **Report**: units by class, records written or extended, issues drafted, comments and lines removed (from the
   strip's output and `git diff --shortstat`), the baseline's total before and after, and what was not checked.

## Limits

- A fact that belongs to behaviour (what a function returns, a limit a caller meets) goes into the docstring, not a
  record; move it there in the same change when no docstring states it.
- One commit for the records, one for the deletion with the lowered baseline. Nothing is pushed without the user's
  word.
- A moved or renamed file that still holds comments fails the check under its new name: move its line in the
  baseline by hand, in the same commit as the move.
