# Each session has an attempt (its start in Unix milliseconds), named on every batch the sender sends and handed to the heartbeat with the work counter

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A job that resumes from an earlier checkpoint under the same run ID writes the same step numbers again. Under contract 1 every batch the sender sends names the session's attempt (`sender_attempt`). The heartbeat's hand-over releases the stream's first connection.

## Decision

`attempt` is when the session started, in Unix milliseconds (`_next_attempt`), and tells a resumed job's records from the ones they replace. In `_install` the sender's attempt is named before the heartbeat's hand-over. The work counter and the session's own attempt go over to the heartbeat together: `_handing_over` is thread-local and holds the attempt of the session handing its counter on this thread while it does (`Session._install`), read by the heartbeat as the counter is set (`flight.Heartbeat._take_attempt`, `_attempt_handed_over`). Being per thread, a session started on another thread in between cannot give its attempt to this one's heartbeat, as `_last_attempt` alone could.

## Consequences

The stream's first connection never goes out without the attempt named; a heartbeat never carries another session's attempt.

## Where

- sdk/src/tensorquill/capture.py
