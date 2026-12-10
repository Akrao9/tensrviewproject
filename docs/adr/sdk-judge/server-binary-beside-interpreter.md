# The server binary is looked for beside the unresolved interpreter path

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A virtual environment's interpreter is a link to the interpreter it was made from; the wheel's scripts are installed in the environment's folder, which need not be on PATH (an environment never activated, `uvx`, `pip install --user`).

## Decision

`_beside_interpreter` adds `os.path.dirname(os.path.abspath(sys.executable))`, not resolved, to the folders searched.

## Consequences

Resolving the link would search the base interpreter's folder and miss the binary the environment's wheel installed.

## Where

- sdk/src/tensorquill/judge.py
