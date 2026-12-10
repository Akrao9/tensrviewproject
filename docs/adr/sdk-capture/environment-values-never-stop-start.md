# A bad TENSORQUILL_COMPRESS is warned about and ignored, not raised

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_compress_form` reads `TENSORQUILL_COMPRESS` when `compress=` is not given.

## Decision

An environment value that is not a known form is said once and the plain .jsonl form is written, as a project name from the environment is made to fit (`manifest.resolve_project`): a value TensorQuill was never given in the call does not stop a run from starting. A bad value given as `compress=` still raises.

## Consequences

A typo in the environment silently (with one warning) gives the plain form.

## Where

- sdk/src/tensorquill/capture_options.py
