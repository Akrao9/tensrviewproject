# The writer never waits for NVML or for the store's launch read; only the sink can hold it back

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

NVML readings and the store's second read of the launch can be slow or hang. The author's decision on L2 is that the writer never waits for NVML (system.py). Contract 2 (provenance) sets the launch a record carries.

## Decision

NVML is asked for on the writer thread and read on a thread of its own; the newest finished reading is attached and nothing waits for one. A failure is written as a note in the record and never stops the writer. The system part is found in the block by its type (`SystemPart`), not its place, so other parts of the block can come after it. So when the writer falls a full queue behind, the stop message names only the sink (for example a stalled network filesystem) as the cause. The launch a record carries is the one the second read gave once it has returned, else null (`_launch_for_records`): the writer never waits for the store.

## Consequences

A record may carry an older NVML reading, or none.

## Where

- sdk/src/tensorquill/capture.py
