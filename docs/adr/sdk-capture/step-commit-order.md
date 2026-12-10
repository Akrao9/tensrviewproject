# What _commit does before a step becomes the newest, and in what order

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`_commit` runs when a step ends; several pending things belong to the step before or to this one.

## Decision

A forward held in this step and not claimed is reset so it does not count toward the next step. Traced late logs go on the step they followed before that step can be written. The launch's second read starts at the end of the first step (contract 2). The step kept back when the ring last filled is handed over now that this step ends it; that hand-over can stop capture when the writer is a full queue behind (`_put`), after which only the count goes on.

## Consequences

Values land on the step they belong to.

## Where

- sdk/src/tensorquill/capture.py
