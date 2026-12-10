# A flushed part is listed in the attempt's ledger, and a part name that holds other rows makes the rows conflicts

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

With the upload proof (lane S2), a part created lists in the attempt's next ledger entry with its rows' receipts. Before lane S2 a sealed buffer whose part name already held other rows tried it again for ever. L30: some steps are confirmed late inside a part.

## Decision

A part whose name holds other rows (`Differs`) makes its rows conflicts, recorded and acknowledged as such, and the buffer is let go. Scalar objects are handled the same way. The steps confirmed late inside the part are counted to the watchdog only once the part is stored.

## Consequences

No buffer is retried forever; late counts never precede the stored part.

## Where

- server/src/ingest/flush.rs
