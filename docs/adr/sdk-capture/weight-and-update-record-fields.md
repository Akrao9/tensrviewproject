# What weights_unchanged, weights_unchanged_16bit and update_rms hold

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The weight check compares each parameter's norm with the previous check (`_record_weights`), giving 1, 0, or -1 (not compared). What a name in the list asserts is set out at `weights` in `init`.

## Decision

`weights_unchanged` is written when the check compared any parameter (1 or 0, not -1); a parameter it did not compare, the first check included, is left out of the list, never the list: no key means no comparison, an empty list that some were compared and none had an equal norm. `weights_unchanged_16bit` names which of those are held as BF16 or float16 (each parameter's own dtype at the weight check, read on the host), written only when the dtypes are mixed: with one dtype `weight_dtypes` says it; a stall of such a weight is shown apart, not raised (`detect_stalled_weights`). `update_rms` is the RMS of the optimizer's update to each parameter it stepped, weight decay left out: the L2 norm of the update over the square root of its size.

## Consequences

Readers distinguish "not compared" (no key) from "compared, none equal" (empty list).

## Where

- sdk/src/tensorquill/capture.py
