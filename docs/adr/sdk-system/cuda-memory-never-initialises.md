# CUDA memory is read with memory_stats_as_nested_dict, which never initialises CUDA

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Reading memory statistics must not initialise CUDA.

## Decision

`torch.cuda.memory_stats_as_nested_dict` returns {} before CUDA is initialised instead of initialising it; an empty result means nothing is allocated yet and no reading is taken.

## Consequences

No memory reading appears until CUDA has been initialised by the training.

## Where

- sdk/src/tensorquill/system.py
