# When part of a batch was kept before a failure, the watchdog is told now and the resend counts the rest

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A piece of a batch can fail (the quota, a store write or read) after others were kept: their rows are in the buffer or stored by a flush that made room, and the step watermark is past them. AO-02 (wave AP): until then the error returned first, and a rank whose rows were stored read `last_step` null, its new attempt without steps, and the run unknown. Until Dec 3, 2026 the resend counted every row the earlier pieces had kept as not newer.

## Decision

The watchdog is told of the kept rows now, as if the batch had been taken at once (a folder's rows of a let-go run tell it only when they kept something, bringing the run back first). The rows the pieces kept are among the rows received and not acknowledged (`Ingest::note_kept`), so the resend does not count them as not newer; counts of not newer and dropped are left to the resend. The batch's proof counts and its held rows' charge are abandoned (the resend counts what it finds, lane S2).

## Consequences

A partial failure neither hides progress nor double-counts rows.

## Where

- server/src/ingest/accept.rs
