# A report the intake refuses as too large under the judge's own cap is trimmed once to half its size, then not retried until new records arrive

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The judge trims a report to `INTAKE_CAP` before the PUT, but a server can refuse a smaller body (for example one with a smaller intake cap) with 413. A judge that kept retrying would loop forever.

## Decision

On a 413 when nothing was trimmed yet, the report is trimmed once with `_bounded_report` to `max(len(body) // 2, 4096)` bytes and PUT again. On a 413 after that (or a first 413 after trimming), `state.pending` is set False and one line says the report was refused as too large and is not retried until new records arrive.

## Consequences

`sdk/tests/test_audit_fixes.py::test_f08_bounded_report_preserves_all_kinds_and_stops_413_loop` holds it: exactly two PUTs (the initial one and one trimmed retry), then pending is False. The half size is a guess at the server's limit, not the limit itself.

## Where

- sdk/src/tensorquill/judge.py
