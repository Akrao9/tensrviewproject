# The run's numerical settings are read as init finds them, never set, each read or said not read

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Whether healthy data-parallel replicas come out bit-identical depends on these settings, so a replica result is only read against them (item OG1). OpGuard's `runtime_policy.py` records the first six before and after it sets them; `CUDA_DEVICE_MAX_CONNECTIONS` is the seventh, since its value hid two DeepSpeed races in their reproductions.

## Decision

Read on the rank that writes the manifest (rank 0) at `init`, never set. Warn-only is its own read of the first setting, and two more TF32 controls are read beside `allow_tf32`: `torch.backends.cuda.matmul.fp32_precision` (the newer control of the same choice, PyTorch 2.9 and later; "none", "ieee" or "tf32") and `torch.backends.cudnn.allow_tf32` (cuDNN's own TF32 switch for convolutions). Each entry is named by what was read and is `{"value": v}` (an unset environment variable is `{"value": None}`) or `{"not_read": why}`: a setting this PyTorch lacks, or whose read raised, is said, never left out or guessed. A warning given while reading is kept beside the value (`"warning"`) and never shown or raised.

## Consequences

`python -W error` does not stop `init`. None of these reads initialises CUDA: they are flags of the process and of the C++ context.

## Where

- sdk/src/tensorquill/manifest.py
