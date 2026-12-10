# The server's line converter reproduces the Python sender's row decisions, including its float and null rules

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The folder route converts JSON lines into Arrow rows in Rust, and the result must equal what the SDK sender (`flight_rows.rows_to_send`, `flight._row`) would send for the same lines.

## Decision

A line whose text column, list items or map names are past the limit is left out and named as the sender's `_unheld_key` names a row no key column refuses. When lines fit alone but not together, the sender's `rows_to_send` raises at its last `from_pylist`; the converter returns Arrow's `OffsetOverflowError` instead of panicking. `past_float` on a big integer parses it as a double and compares `{:.0}` text: a finite float that large is a whole number and `{:.0}` writes it exactly. `float32_exact` refuses a finite value that rounds past float32's range, as Python `struct.pack("f")` does. Capture always writes `ts` and `grad_norm`, as null when it has none, so on a step record those two keep a null column; any other null travels in `extra_json`, and on a scalar-only record so do those two.

## Consequences

A folder upload and a live send of the same file produce the same rows. The comment at convert.rs read: "Each row's extra_json is 40 bytes; two are 80, past a limit of 64. The sender's rows_to_send raises there (its last from_pylist); this returns Arrow's offset overflow error."

## Where

- server/src/convert.rs
- server/src/convert/row.rs
