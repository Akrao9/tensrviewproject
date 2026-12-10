# Floats are written with Rust's shortest digits, corrected to Python's even digit at an exact tie

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Rust's `{:e}` gives the shortest digits that read back as the same double, as Python's repr does; where two texts of that length are equally near the double, Python (David Gay's dtoa, mode 0) takes the even last digit and Rust the one above (seen Nov 28, 2026 on -1.21747589111328125).

## Decision

`write_float` formats with `{:e}` and then calls `even_at_a_tie`.

## Consequences

Float text in extra_json is byte-identical to Python's json.dumps.

## Where

- server/src/convert/json.rs
