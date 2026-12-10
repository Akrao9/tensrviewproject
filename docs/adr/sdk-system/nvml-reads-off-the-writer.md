# NVML is read on its own thread with bounded waits; a hung or failing NVML is turned off for the session

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

NVML calls can hang in the driver. The first reading also opens NVML (nvmlInit, the device, the Xid event set).

## Decision

The writer never waits for a reading. The first reading may stay in the driver up to `NVML_OPEN_SECONDS` (10 s) before a later flush turns NVML off, a reading up to `NVML_SLOW_SECONDS` (2 s): opening gets more room rather than turning off an NVML that is only slow to start. A hung driver call's thread is left to it: never joined, never asked again, and what it reads, if it ever returns, is dropped with `pending`. A reading stamps `read_at` when it finished, since it is attached to the record a flush later. A reading that fails in a way the per-metric checks did not catch turns NVML off for the session rather than failing the thread.

## Consequences

A hung driver costs at most one bound and NVML is off afterwards; training never waits.

## Where

- sdk/src/tensorquill/system.py
