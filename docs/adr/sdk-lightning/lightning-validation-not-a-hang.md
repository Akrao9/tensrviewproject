# Lightning validation sets the "eval" phase and ticks each batch so the server does not call it a hang

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Validation is a stretch with no training steps; a server that sees no steps reports a suspected hang.

## Decision

on_validation_start sets the phase to "eval" (keeping the outer phase to restore at on_validation_end), and on_validation_batch_end calls session.tick(), showing evaluation is working, not stuck.

## Consequences

Long validation is not reported as a hang while it keeps ticking.

## Where

- sdk/src/tensorquill/lightning.py
