# The store query batch is answered at once, checks nothing of its columns, and changes no acknowledgement

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A sender that returns with a saved offset first sends a store query: a batch of no rows with an end offset of 0. L3: every acknowledgement carries the store's ID. Until wave AD's trial the query's columns were checked like a data batch's: a sender whose rows the server refused had its query refused too, counted as a refused batch though it held no row, and the refusal named no bytes, so the sender kept its offset and its rows never left (RS10). Until Dec 3, 2026 the query's 0 was held as the rank's pending offset: with rows of a stream that had ended in an error still buffered, its answer waited for the timed flush, which kept 0 as the rank's last acknowledged offset, so a following refusal named its bytes from byte 0 and the sender could not confirm it.

## Decision

No batch is taken before the store's ID is known. The query holds nothing to store, so none of its columns is looked at; it is answered at once on its own stream, after the stream's identity and the store's ID were checked, with offset 0 and the store's ID. It covers no bytes, so it waits for no row to be stored and changes nothing of the rank's acknowledgements: what the server last acknowledged stays, so a refusal after the query names it as where the refused bytes began (the offset the returning sender saved); a server that has acknowledged nothing for the rank (one that started again) still holds nothing after it (wave AE); and it takes no other stream's acknowledgements.

## Consequences

A returning sender can always learn its offset and confirm a following refusal.

## Where

- server/src/ingest/accept.rs
