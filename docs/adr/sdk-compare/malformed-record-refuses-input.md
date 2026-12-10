# A record that is not valid refuses the whole input of compare, never read as an unreadable rank

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

WAVE_AF_CONTRACT.md section 1 (now in planning/contracts) set the rule: a record that is not valid refuses the input. `MalformedRecordError` (identity.py) is a subclass of `ValueError`, and compare catches `ValueError` (with `OSError` and `ImportError`) to mark a rank's parts or step records as not read, and the command line turns `ValueError` into a parser error.

## Decision

`_load_counted` and `load_records` raise on an invalid record and the reader lets it through. Every `try` that catches `ValueError` around reading records first catches `MalformedRecordError` and re-raises it: when opening a store rank, when judging stale ranks, in part 4 (one rank and every rank), and in `main`. In `_step_records`, `left_out` counts a `.jsonl` file's lines that are not a JSON object (0 for a store's parts); those are torn lines, not invalid records.

## Consequences

An invalid record stops the comparison with its file and line instead of turning a rank into "unknown" or a usage message. Removing a re-raise silently changes the outcome, since the `ValueError` clause would catch it.

## Where

- sdk/src/tensorquill/compare.py
