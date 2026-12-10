# Probe histograms work around torch.histc's limits, and the probe may sync because it is rare

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`torch.histc` rejects bf16 and fp16 on CUDA and needs min < max. For a huge value `lo - 0.5 == lo` in floating point, which PyTorch before 2.10 refuses. The bin index is `(v - lo) * bins / (hi - lo)` in float32, which overflows once `(hi - lo) * bins` passes float32's range, and histc then counts nothing or misses values. The probe runs once every `probe_every` steps.

## Decision

Values are cast to float32. When every value is the same one, the bounds are reported widened by 0.5 as before and all values are counted in the middle bin, where histc puts them when the widening holds. When `max(|lo|, |hi|) * bins` exceeds `_HIST_SCALE_ABOVE` (2^120, about 1.3e36, below which the bin arithmetic stays within float32), values and bounds are multiplied by 2^-64 first, which is exact (values that become subnormal or zero are within a bin of zero), so every bin edge stays where it was. Reading the bounds, and the checks for overflowed rows in the head numbers (`_head_logit_sums`, `_row_sum`, `_square_norm`), are host syncs, accepted because the probe is rare.

## Consequences

Only probe steps pay these syncs.

## Where

- sdk/src/tensorquill/probe.py
