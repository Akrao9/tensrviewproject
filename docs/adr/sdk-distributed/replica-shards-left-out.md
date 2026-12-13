# A parameter whose local value is a shard is left out of the replica comparison

Status: accepted. Recorded Dec 13, 2026.

## Context

The replica check compares each rank's fingerprints and signature of a parameter across `replica_group`. Under
FSDP2 a parameter is a DTensor and each rank holds a different shard of it. With `replica_group=` set on such a
model, each rank observed its own shard: where two shards had equal shapes they were compared, and a healthy run
raised `replica_drift` on every step (16 of 16 steps, two L40S over NCCL, PyTorch 2.15.0, Dec 13, 2026). Equal
shapes cannot establish that two ranks hold the same part of a weight.

## Decision

`distributed._replica_exclusions` reads each parameter's placement before it is unwrapped and leaves a parameter
out of the comparison unless its local value is known to be a replica across the group:

- a DTensor is compared only when every rank of the group lies in the slice of the device mesh that shares this
  rank's coordinate on each sharded axis, so the ranks may differ along replicated axes only (the replica axis of
  a hybrid mesh is still compared);
- a partial placement, or one that is neither replicate nor shard, is left out: a partial value still needs a
  reduction;
- an FSDP1 flattened parameter is left out: FSDP1 exposes no placement that proves two local pieces are replicas;
- a parameter whose layout cannot be read is left out, since missing layout data must not interrupt a gather.

A parameter left out keeps its row, with the unread code "the local shard is not known to be replicated across
this group", so an explicit gather has the same shape on every rank even when one rank declines a row. The
session computes the set once at `init`, which is why sharding is set up before `init`.

## Consequences

Under full sharding alone the check has nothing to compare: every parameter is in the observation's `unread`
list and each step reads not compared (`no_parameters`), never compared and never drift. A mixed model keeps its
replicated parameters in the check. An ordinary tensor with no DTensor placement and no FSDP marker (Megatron's
tensor parallelism) is not recognised: `replica_params=` still has to say which parameters are replicas. On the
same two cards the healthy FSDP2 run then raised nothing, and DDP runs with planted drift were found as before.
A planted drift on a sharded model is held on Gloo by sdk/tests/test_replica_shards.py and has not run on GPUs.

## Where

- sdk/src/tensorquill/distributed.py
- sdk/src/tensorquill/capture.py
- sdk/tests/test_replica_shards.py
