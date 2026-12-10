# How NVML metrics are read: throttle reasons without idle, the device by torch's NVML index, volatile ECC counters

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

NVML renamed its clock reasons from ClocksThrottleReason* to nvmlClocksEventReason*; nvidia-ml-py before 12.535 has only the throttle name. CUDA_VISIBLE_DEVICES renumbers devices for CUDA but not for NVML. ECC aggregate counters stay non-zero for the board's lifetime after rows are remapped.

## Decision

`THROTTLE_REASONS` maps the reason bits; GPU idle (0x1) is left out, since an idle GPU lowering its clocks is not throttling. `_reasons` uses `nvmlDeviceGetCurrentClocksEventReasons` and falls back to `nvmlDeviceGetCurrentClocksThrottleReasons`. The handle is taken by `torch.cuda._get_nvml_device_index(index)`, which honours CUDA_VISIBLE_DEVICES. ECC counts are the volatile ones, as wandb reads them, counting since the driver last loaded.

## Consequences

An ECC count reflects this driver load, not the board's history.

## Where

- sdk/src/tensorquill/system.py
