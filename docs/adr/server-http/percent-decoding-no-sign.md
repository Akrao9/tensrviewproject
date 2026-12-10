# A percent escape needs two hex digits; a sign is not one

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`u8::from_str_radix` accepts a leading sign, so `%+f` was decoded to the byte 0x0F.

## Decision

`decode_segment` treats "%+f" and "%-0" as three plain characters.

## Consequences

Held by the test in server/src/http/tests.rs.

## Where

- server/src/http/tests.rs
