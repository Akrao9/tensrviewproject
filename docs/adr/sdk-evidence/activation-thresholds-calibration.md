# Activation rules compare each module with its own history; the factors leave a wide margin over healthy Granite

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Trained LLMs carry large outliers by design: on healthy Granite the largest value in middle blocks was 740 to 840 times the standard deviation.

## Decision

Each watched module is compared with its own history, not with a fixed limit. ACT_SPIKE_FACTOR is 5.0 and ACT_DRIFT_FACTOR 3.0.

## Consequences

Healthy Granite (650 steps, 24 blocks) peaked at 2.2x for one-step jumps and 1.27x for drift, so the factors leave a wide margin. The comment at evidence_common.py read: "Activation detectors compare each watched module with its own history, because trained LLMs carry large outliers by design: on healthy Granite the largest value in middle blocks was 740-840 times the standard deviation. Healthy Granite (650 steps, 24 blocks) peaked at 2.2x for one-step jumps and 1.27x for drift, so these leave a wide margin."

## Where

- sdk/src/tensorquill/evidence_common.py
