# A replay is proven by comparing values row by row, after a Parquet round trip, with one verdict per row

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Lane S3, Dec 5, 2026: until then a row whose hash and place equalled the stored ones was replayed unread, so a row sent again with the first send's hash and place and another value was counted as replayed.

## Decision

A different hash or place is a conflict and is read no further. Any other row is compared, values and all, with its buffered twin or the stored row, and is unproven until then. Against the buffer, the sent rows go through one Parquet round trip and the twins of each buffered batch touched through one more, so both are of the types a stored row reads as. Against stored objects, every replay whose hash and place match is compared row by row: the sent rows through one Parquet round trip, each object's rows read once, one object held at a time, let go at the end of the batch. One row, one verdict (decided Dec 5, 2026): a row held as the same line as its buffered twin (same hash and place) gets what that twin is found to be against the object; any other is judged against the object itself, by its hash or its copied row. A row held as anything but the same line as its twin keeps a copy of itself, one row and never a slice of the sent batch (a slice would keep the whole message alive), so that if the twin's create meets another object under its name (`Differs`) it is compared with that object's row as a row in a part would be.

## Consequences

A verdict is the same whichever way round a pair is compared. Memory held for comparison is one object and the copied rows, not whole sent messages.

## Where

- server/src/ingest/proving.rs
