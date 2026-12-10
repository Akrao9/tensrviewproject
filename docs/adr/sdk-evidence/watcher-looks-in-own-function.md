# The watchers' looks run in a function of their own, called inside the try

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

On Python 3.12 and 3.13 an interrupt that lands on a loop's jump back to its top (a `continue`, the loop's end) is raised at an instruction the `try`'s exception table does not cover, and would end the watcher with a traceback (and `--watch` with status -2).

## Decision

`watch` and `watch_all_ranks` put their loops in `run_looks()`, called inside the `try`: raised inside the callee, the interrupt reaches the watcher's frame at the call, which the `try` covers.

## Consequences

Inlining the loop back into the `try` brings the traceback back on those Pythons.

## Where

- sdk/src/tensorquill/evidence_watch.py
