# A stall of a weight held as a 16-bit float is shown under below_precision, not an incident, and below_precision is read like a threshold

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

An update smaller than half the weight's spacing rounds away, and the spacing below a power of two is half the one above it: around 1.0 in BF16 the next values are 0.99609375 and 1.0078125, so 1.0 + 0.0039 gives 1.0 but 1.0 - 0.002 gives 0.99609375, and only a step of 0.00195 or less leaves 1.0 unchanged either way (rounded from float32, PyTorch 2.15 on CPU, Dec 1, 2026). sdk/README.md "Weights held as 16-bit floats" sets out the rule.

## Decision

Such a stall is shown under `kind_checks.stalled_weights.below_precision` and is not an incident unless `below_precision="incident"` is asked for, which judges every stall as before the option. `below_precision` is one of the detector options (`build_evidence`'s and the keys of the judge's `--thresholds`, beside the five numbers) and is read and compared with them, so a report made with one value is not read as the other. A report that does not list it (from before the option, or with a value this version does not read) judged every stall as an incident and is read as made with "incident" (`BELOW_PRECISION_UNLISTED`), never as the default "shown" it was not made with. A stall classed at a later row than its onset (the onset row's `extra_json` not read) carries that row's step under `classed_at`, so a reader that saw it raised from its onset sees why it is shown now.

## Consequences

A report made before the option keeps its incidents when read today.

## Where

- sdk/src/tensorquill/evidence_thresholds.py
- sdk/src/tensorquill/evidence_weights.py
