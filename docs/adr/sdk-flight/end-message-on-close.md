# The rank's end is sent as rank_end on an empty last batch, only on the sender's own clean close, after the rows and before done_writing

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The end message is set out in `WAVE_AS_CONTRACT.md` section 9 (the folder route's page; the owner's Q1 a and Q15 a; key names from the sidecar contract). On the server, a stream that declared `end_version` and then closed cleanly with no end it can read is a dropped stream; the end counts once the stream has ended without error and its rows are stored (server/README.md, "The end of a rank on its stream").

## Decision

With `sends_end` (`attach`, for a session) every batch says `"end_version": 1` (`END_VERSION`), and at its own close, every row sent, the sender sends the rank's end as `rank_end` on the metadata of an empty last batch, after its last rows and before `done_writing()`: the end the session set (`rank_end`), or `CLOSED_END` when none was. `close(end=...)` sets `rank_end` before the stream is told to close, because the close reads it once its rows are sent. Never on the error path, which raised before that line and opens the stream again, nor on a stream the server ended (`ended`). Without `sends_end` (`send_file`, a sender made by hand) neither key is sent, as before, because a stream that declared the version and then closed cleanly with no end would read as a dropped one. With `end_unknown` (a send made after the job) the end message is declared (`sends_end`), but a close given no end sends none, so the server records the rank as closed without notice instead of finished. After the rank's end is sent, the server's own end of the call is waited for, as before (the early stop once every batch is confirmed does not apply).

## Consequences

History, not current behaviour: when the end message was added, a server built before it ignored both keys (its `BatchMetadata` takes unknown keys) and read the clean close as `finished`, as lane AM-0 showed on its binary. Since protocol 8 such a server refuses this sender's batch metadata version 3 altogether (server/README.md, "Across protocols streaming works only between equals").

## Where

- sdk/src/tensorquill/flight_sender.py
