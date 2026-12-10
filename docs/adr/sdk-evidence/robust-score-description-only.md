# The robust score beside a ratio is a description only; no rule reads it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Rule source: DETECTOR_RULES_CONTRACT.md part 1.

## Decision

Beside a ratio, an incident carries a score: how far the value is from the median of the earlier values its ratio was taken against, in units of their spread, `(value - median) / (1.4826 * MAD)`; 1.4826 turns the median absolute deviation into a standard deviation for normal data. It needs SCORE_MIN_HISTORY (10) earlier finite values, else `short_history`. No rule reads it. The attention rules' score is over the earlier probes of the baseline, at most ATTN_WINDOW, so it is always `short_history`, and it is still added so that no reader leaves it out.

## Consequences

A zero MAD is worded as "the earlier values had zero median absolute deviation", not "the earlier values did not vary": six equal values and four others have a zero MAD.

## Where

- sdk/src/tensorquill/evidence_activations.py
- sdk/src/tensorquill/evidence_common.py
