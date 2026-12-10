# A quiet stream is kept alive by an empty batch the server answers, due from the last answer and not put off by data writes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The keep-alive is the wave-1 contract's point 9. Behind nginx a quiet stream was cut by the proxy's idle timers although gRPC PINGs it every 30 s (the client sets `grpc.keepalive_time_ms` 30000), since only a frame the server answers counts there. A first version let a data write put the keep-alive off: behind nginx with every timer at 20 s, rows written after a quiet gap put the keep-alive off by 15 s while the server's answer to them waited for its 10 s flush, and the proxy cut the stream.

## Decision

One interval (`KEEPALIVE_SECONDS`, 15 s by default; 0 turns it off; `KEEPALIVE_ENV`, TENSORQUILL_KEEPALIVE_SECONDS, sets it for every sender) after the later of the server's last answer on the stream (`life["answered_at"]`, set by the ack reader) and the last keep-alive sent (`asked_since`), counted from the stream's start before either, the sender writes an empty batch whose metadata is the store question's with `"keepalive": k`, which a server answers. A data write does not put it off (the coordinator's decision of Dec 5, 2026), so neither side of the stream is silent for longer than the interval (and a round trip) whatever the server's flush time. The keep-alive is written by the sender thread alone, between the batches it writes, so it never races a data batch on the writer. `asked_at` is the count of answers when the last keep-alive went, so any answer after it counts as alive. A server of the proof answers `{"keepalive": k, "store_id"}` with no offset (the store ID absent until the server has read it): it counts as alive, its store is checked as an ack's is, and nothing moves. `KEEPALIVE_MISSED` (2) keep-alives in a row with no answer end the stream, which is opened again. `KEEPALIVE_FLOOR` (1.0 s) is the lowest interval taken: a positive one below it is raised to it and said once (the coordinator's decision of Dec 5, 2026).

## Consequences

A dead stream is let go three intervals after the server's last answer on it (or its start, before any): the first keep-alive goes one interval after that answer, the second one interval later, and one interval after that both are counted unanswered (45 s at the default). The next stream opens once the old call has ended, or after `CALL_END_SECONDS` when the server holds it: 5.05 to 5.07 s after the server's last answer at an interval of 1 s against a stand-in that holds the call (3 intervals and 2 s), three runs on an Apple M1 Pro, Dec 5, 2026, with the keep-alive due from the last answer.

## Where

- sdk/src/tensorquill/flight_sender.py
