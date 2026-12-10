# Keep-alives are answered at once through one message read ahead of a batch, charged to the quota

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane S2, contract point 9: a keep-alive behind a batch waiting on a slow store must be answered at once, or a proxy cuts the stream.

## Decision

While a batch is being taken, at most one message is read ahead (`queued`), and the take is never dropped half done; anything other than a keep-alive waits its turn in order. Nothing is read ahead until the batch has been taking 20 ms (a batch taken at once reads nothing ahead, and its own charges come first) and the quota has room for a message of this batch's size; with the quota full the stream waits, looking again every 20 ms. The message read ahead is charged to the quota whole as it is read (decided Dec 5, 2026) and given back when it is taken in turn. A keep-alive is answered before anything of a batch is placed or taken: no lock, no store, no watermark, and nothing told to the watchdog beyond the message having been received. The answer is held in the stream's one slot, a newer answer replacing an older one not taken, since the sender may be gone or not reading and asks again. The response stream registers its waker before looking at the slot, so an answer offered meanwhile wakes it.

## Consequences

Read-ahead memory is bounded by the quota; a missed wake-up cannot strand a keep-alive answer.

## Where

- server/src/ingest/service.rs
- server/src/ingest/stream.rs
