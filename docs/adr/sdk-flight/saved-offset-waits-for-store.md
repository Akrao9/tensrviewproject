# A saved offset is used only once the server has named its store, in answer to an empty first batch

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

L3: the offset file binds its offset to a store ID. An offset that store did not confirm must not be counted as confirmed. The address is not what binds it: the same store at this address or another is the same store.

## Decision

At each stream the counts (confirmed offset, left out, refused, verdicts and the row accounting) start at 0, so a stream from byte 0 is judged afresh; they are set from the offset file (in `_stream`) only once the saved offset is taken. A stream with a saved offset above 0 first writes an empty batch that claims no rows and no bytes and names the file (`source_id`); the server answers it at once with what it already holds (an offset of 0 on this stream) and, when it has one, its store ID. Until then nothing past byte 0 is sent and nothing is counted as confirmed. The ack reader holds that first answer until the stream thread has chosen where the stream starts, and takes nothing of it if the stream failed before choosing.

## Consequences

A different store makes the file go again from byte 0, said once per sender.

## Where

- sdk/src/tensorquill/flight_sender.py
