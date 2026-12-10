# The data-wait timer is put back on DataLoader __next__ when another wrapper was removed together with it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`watch` installs `_timed_next` on `_BaseDataLoaderIter.__next__` and keeps the method it replaced in `_original_next`. Another library may wrap `__next__` on top of the timer; then the timer stays in that chain (watch's docstring).

## Decision

When `watch` is called while `_original_next` is held and `__next__` is `_original_next` again, the other wrapper was removed together with the timer under it, and `watch` puts `_timed_next` back.

## Consequences

Data wait keeps being measured after another library unwraps the iterator.

## Where

- sdk/src/tensorquill/datawait.py
