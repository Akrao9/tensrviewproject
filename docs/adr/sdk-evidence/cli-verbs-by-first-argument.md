# runs and compare are verbs whenever they come first

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Two verbs come before the path: `runs` (list the runs of a folder or store) and `compare`. Both `python -m tensorquill` and the `tensorquill` console script come to `_main`.

## Decision

The first argument alone decides, whatever is on disk; a file or folder with one of those names is read as `./runs` or `./compare`.

## Consequences

The same command means the same thing everywhere (sdk/README.md: this changed what `python -m tensorquill runs` meant for a folder named `runs`).

## Where

- sdk/src/tensorquill/evidence.py
