# An object gone or unreadable leaves its rows unproven and is named once; any other store failure is UNAVAILABLE and retried

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Replays are proven against stored objects (parts and scalars objects). An object can be unreadable (ledger::is_unreadable: permission denied on its get, or bytes that do not decode) or gone (deleted from under the server), for example a part made unreadable while the server was stopped. Lane S1 calls an unreadable object `Differs` too. Until lane S3 (Dec 5, 2026) every failure left the rows unproven, and a row whose hash and place equalled the object's was replayed unread.

## Decision

Decided Dec 5, 2026: an object of the attempt that cannot be read stops nothing. It is named in one finding `unproven`, with no key, recorded once (the ledger dedupes it at every later open), also when an object the ledger lists is met unreadable later. When an object found for comparison is gone since its proofs were read, its rows are unproven, it is named once, and its proofs are let go, so the next lookup of its keys asks the store again and finds it gone: a gap or a late row, as after a restart. An object fetched and not readable leaves its rows unproven and is named once (named since lane S3). After a create, the object found is read for its keys and rows once, before anything is recorded or let go; one gone or unreadable leaves its keys unproven and the flush is not tried again for it. Any other failure is the store's: UNAVAILABLE, nothing of the batch counted or recorded, and the batch (or the flush, with everything kept) is judged again when it is sent again.

## Consequences

A transient store error never turns into an unproven verdict; only a definitely missing or unreadable object does.

## Where

- server/src/ingest/proving.rs
