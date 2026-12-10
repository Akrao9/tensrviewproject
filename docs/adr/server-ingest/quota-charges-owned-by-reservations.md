# Every byte taken from the ingest quota is owned by a reservation that gives it back when dropped

Status: accepted. Decided Dec 10, 2026, from the comment audit's issue on `HeldBuffer::drop`.

## Context

The ingest quota (`Ingest::used`, `--quota-mib`) was taken from and given back to by hand at five places that take (the step rows and the scalar-only rows of a batch, the rows held with them, the table of rows not acknowledged, a message read ahead) and thirteen that give back (two in a flush, five where a batch is abandoned, two where a created object settles the rows held with it, the table shrinking, a run let go of, the read-ahead charge, and the reset of a rank's buffer after a panic). The count of what a rank's buffer held was a plain number, set in a statement apart from the one that took the bytes. A panic between taking a batch's bytes and counting them left them out of the quota with no owner until a restart; a panic in a flush between giving the part's bytes back and clearing the count made the reset give them back a second time, out of what other ranks held; and a run let go of while its buffer was locked kept the table's charge for good.

## Decision

A charge is a `Reservation` (server/src/ingest.rs): the bytes and the quota they came from, taken in one step (`Ingest::reserve`, which keeps the rule that a batch larger than the whole quota is let in when nothing else is held, or `Reservation::take`), and given back when it is released or dropped. What a rank's buffer counts is the reservation itself (`RankBuffer::bytes`, `ScalarBuffer::bytes`, each held row's charge, the table's charge), so the reset after a panic, a buffer let go of and a batch abandoned give back exactly what was taken, once, by dropping it. Nothing outside the reservation adds to or subtracts from `used`; `reserve` is the one compare-and-swap.

## Consequences

The reset after a panic does no arithmetic on the quota. Each held row's charge is 8 bytes larger, since the reservation carries its quota. The tests `a_panic_between_the_quota_charge_and_the_buffer_count_gives_back_exactly_what_was_taken` and `a_panic_in_a_flush_after_the_bytes_were_given_back_gives_none_back_twice` (server/src/ingest/stream_panic_tests.rs) hold it, with panics injected at `Point::Reserved` and `Point::Released`.

## Where

- server/src/ingest.rs
- server/src/ingest/accept.rs
- server/src/ingest/flush.rs
- server/src/ingest/let_go.rs
- server/src/ingest/proving.rs
- server/src/ingest/stream.rs
