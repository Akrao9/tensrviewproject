# Weight checks are sampled every 50 steps by default (WEIGHT_EVERY)

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A weight check reads every weight once, which no per-step method can make cheap: about 1.5 ms for Granite's 2.6 GB of bf16 weights on an RTX PRO 6000.

## Decision

`weights=True` checks every `WEIGHT_EVERY` = 50 steps (`capture_options.WEIGHT_EVERY`); `weights=N` sets another interval. Sampling follows what wandb.watch (every 1,000 batches) and TrainCheck (`sampling_interval`) also do.

## Consequences

Weight norms and unchanged-weight checks are seen only on sampled steps (sdk/README.md:35 says every 50 steps by default).

## Where

- sdk/src/tensorquill/capture_options.py
