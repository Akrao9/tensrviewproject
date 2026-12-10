# Step and seq watermarks are read after the attempt's ledger opens and never fall below what the ledger names

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The files the ledger names are the truth about what is stored (round 6 of lane S2, Dec 5, 2026). LocalFileSystem's walk passes over what it cannot stat. A watermark read while the ledger could not be opened (an attempt folder of mode 644, whose walk passes every object over) was kept as none before the open failed, and rows resent once the folder was 755 were stored a second time. Round 5: a listing refused for permission was read as an unreadable part, and the watermark kept as none.

## Decision

The attempt's ledger is opened at its first use, before any row is taken and before its watermark is read, for step and scalar rows alike. A part fetched and not readable stops nothing (decided Dec 5, 2026): `max_step` takes its name's last step. Any other failure, a listing's above all, is the store's: UNAVAILABLE, nothing kept, so the next batch reads it again. The step watermark is floored at the last step the ledger's named files give (no I/O: its totals, adopted files and files waiting for its next entry). An attempt's first scalar rows since the server took the rank up read its seq watermark from the names of its `scalars-*` objects (footers only for a name that does not parse), with its step watermark for `last_step`, and it is floored at the last seq the ledger's scalars objects name.

## Consequences

A replay after a restart or a permission fault stores nothing twice.

## Where

- server/src/ingest/accept.rs
