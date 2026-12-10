# How a heartbeat's counter and stack are read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A heartbeat carries the phase it is in now, a work counter and sometimes a stack. Contract 3: no stack is kept once capture stopped.

## Decision

A rise of the counter is a training step only when the rank said train as it rose: the phase checked is the one held before this beat (`self.phase`), and for a first report the beat's own phase; a tick in another phase is work, not a step. The newest word wins for the stack: a beat with no stack replaces the kept one, since it says the rank is working again; none is kept once capture stopped.

## Consequences

`Watchdog::capture_stopped` (watchdog.rs:901) drops the kept stack when capture stops.

## Where

- server/src/watchdog/progress.rs
