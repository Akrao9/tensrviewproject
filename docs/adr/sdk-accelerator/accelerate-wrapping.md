# The Accelerate watch's wrappers pass everything through and step aside once their patch is gone

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

(The Accelerate watch's wrapper of session.close passes every argument through) `Session.__exit__` calls `close(_exception=...)`, and the end marker records that exception. (A patched Accelerator method checks that its patch is still the live one before running the hook) The watch replaces `Accelerator` methods for the whole process and restores them when no watch is live. Callers can keep a bound method of the patch beyond the life of that patch.

## Decision

(The Accelerate watch's wrapper of session.close passes every argument through) `close_and_unwatch(*args, **kwargs)` passes whatever `close` takes on to the original, then closes the watch in a `finally`. (A patched Accelerator method checks that its patch is still the live one before running the hook) The wrapper looks its name up in `_patches` and calls the hook only when the registered wrapper is itself; otherwise it calls Accelerate's original method.

## Consequences

(The Accelerate watch's wrapper of session.close passes every argument through) A wrapper that took no arguments would make leaving `with session:` raise and lose the exception in the end marker; tests/test_close_and_clipping.py holds it. (A patched Accelerator method checks that its patch is still the live one before running the hook) A caller holding an old bound method reaches Accelerate's own method after the last watch closes, with nothing recorded.

## Where

- sdk/src/tensorquill/accelerator.py
