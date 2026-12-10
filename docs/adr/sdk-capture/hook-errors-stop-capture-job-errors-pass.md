# Capture's own errors in the optimizer hooks stop capture instead of raising into training; an exception a signal handler raised is the job's and goes on

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Capture must never raise into the user's `optimizer.step()` (AUDIT A-14, held by sdk/tests/test_capture_never_raises.py:809). A signal handler installed by the job can raise an Exception (an alarm's TimeoutError) while capture code runs.

## Decision

The optimizer hooks and the hand-over in `_commit` catch exceptions and call `_stop` with a reason. An exception whose traceback passes through a signal handler installed now (`_from_signal_handler`) is the job's own, not capture's or the hand-over's, and is raised on, as `_flush` does.

## Consequences

A capture bug stops capture with one warning; the job's own signals still reach it.

## Where

- sdk/src/tensorquill/capture.py
