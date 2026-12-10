# Every byte the folder route reads is claimed by a batch, refused lines included

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With the record proof (lane S2, batch metadata version 3), each row carries its line's place and hash, and a batch's `skipped` names units no row was kept from. Ingest's ledger holds a refused line's finding `refused` from its put alone.

## Decision

A plain line ingest refuses is claimed by a batch of no row that skips it whole, as the gzip form claims a member whose line was refused (until Dec 6, 2026 it claimed no byte, and the line was in no batch). Reading never goes past a stretch known to hold a refused line; that stretch is halved when the offset reaches it. In the gzip form, lines past `max_line` are left out of what is converted (as `gz::without_long_lines` leaves them out) and skipped. A member whose last put was refused, or that had none, is claimed whole on a batch of no row, so that the new rows hold a claim of its end: the members' last end is what the offset moves to, once an acknowledgement on these rows covers it.

## Consequences

The ledger accounts for every line; the offset can move past refused lines.

## Where

- server/src/folder/follow.rs
