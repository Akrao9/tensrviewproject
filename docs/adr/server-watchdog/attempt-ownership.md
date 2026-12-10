# The newest attempt owns a rank; an earlier attempt's late rows are never progress, and senders that name no attempt are taken as before (contract 1)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Contract 1, decided Nov 19, 2026. Attempt numbers order nothing: a job restarted on a host whose clock is behind gets an attempt that sorts below the stored one. Heartbeats name the attempt from Nov 17, 2026, batches (`sender_attempt`) from Nov 19, 2026; a sender before those dates names none, and today `send_file` without an attempt still sends no `sender_attempt` (flight_sender.py).

## Decision

A batch is progress whatever its step, and the clocks are those of the batches: making `last_step` follow the newest attempt changed no gap, state or severity. A new attempt's first batch, even below the old highest step, makes the rank active with that attempt and its own step. Before it has a step, a new attempt shows `last_step` null, not the earlier attempt's. A late row of the earlier attempt, once the newer one owns the rank, is stored and is not progress whatever its number, and does not raise `last_step`. An attempt sorting below the stored one is not seen as a new attempt before it stores a step; its beats and batches are taken as those of a sender that names no attempt, and it is active as it steps. When a sender names no `sender_attempt`, and attempt 2's rows reach the server before any beat naming it (its first beat lost in an outage the stream outlived), attempt 2 owns the rank, as it did on `66b52d7`.

## Consequences

Known limit kept on purpose: for a sender that names no attempt in its heartbeats, the server learns a new attempt only from its first stored batch, so until then a rank whose new process has connected is judged from the old attempt's last batch and reads silent and critical at once; the trigger does not fire again, since the status's `attempt` and `last_step` are still the old attempt's, the stall episode that already fired. History: until Nov 18, 2026 the status kept the old attempt's step 99 after the new attempt's first batch; until Nov 19, 2026 a new attempt without steps showed 99, late rows raised `last_step` to 120, and a lower attempt with rows stored after the newer one's took the rank back (RS05).

## Where

- server/src/watchdog/tests.rs
