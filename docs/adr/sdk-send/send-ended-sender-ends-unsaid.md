# A send ended at another file's verdict ends its sender at once and silently, without waiting for it

Status: accepted. Recorded Dec 10, 2026.

## Context

`send_one` closes its sender in a thread of its own and, when `stop` is set (another file's verdict), returns at once with its own words for the file. Until Dec 10, 2026 the close it left ran on to --timeout and then printed that the file's bytes were not confirmed, into whatever ran next in the process: in the test suite, the stderr a later test read as its own (`test_sender_refused_run_id.py` failed in that order). The sender's thread cannot always be ended promptly: inside `do_put` against a listener that takes the connection and never answers, it waits until gRPC gives up on the connection, about 19 s (measured Dec 10, 2026 on macOS, pyarrow 26.0.1). A gRPC call timeout would bound the whole stream, which lives as long as the run.

## Decision

On `stop`, `send_one` calls `FlightSender._end_unsaid`: the close's deadline becomes now, so the sender stops at its next look at the clock, and the close returns False without a line of its own. `send_one` does not wait for the close: the result's words already say why the send ended, and a wait could last as long as the connection attempt.

## Consequences

Nothing of an ended send is said after `send_one` returns. A sender inside an unanswered `do_put` lingers, silently, until gRPC gives up on the connection; the send command leaves by `os._exit` in that case anyway (send-exit-at-once.md). Held by `test_send_command.py`'s `test_a_send_ended_by_another_files_verdict_leaves_nothing_running_and_says_nothing_later`.

## Where

- sdk/src/tensorquill/send.py
- sdk/src/tensorquill/flight_sender.py
