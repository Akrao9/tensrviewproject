# Parameters unfrozen since init are taken on before the step's gradients are read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Parameters frozen at `init` and made trainable later (C12) are added at the end of the buffers by `_take_unfrozen`.

## Decision

On the lead's steps that read gradients or update sizes, `_take_unfrozen` runs before this step's gradients are read; on steps that read none there is nothing to record. A merge into a row whose length does not match the parameter count (a parameter unfrozen since) is skipped until the rows match.

## Consequences

A newly trainable parameter has a gradient norm from the first step that reads gradients after it was unfrozen.

## Where

- sdk/src/tensorquill/capture.py
