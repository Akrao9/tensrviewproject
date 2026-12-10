# Run ID and launch are exchanged through the process group's store, one key per exchange, generation-scoped after a restart

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Every rank calls `init` the same number of times, as for a collective. `init_process_group` puts the group's own prefix on every key. torchrun keeps one store across a restart of its workers, so a restarted rank could find the earlier start's entry under the same key (bug list, L25). The launch is from the replica observation contract, section 2. `store.get` on a missing key waits the group's whole timeout.

## Decision

Whether to exchange depends only on what every rank sees alike (the process group and its size), never on `run_id`, a tracker or the environment, so every rank takes it. The n-th call on every rank reads the n-th key (`tensorquill/run_id/{n}`), so a second `init` never reads the first one's ID. Rank 0 makes a launch nonce at each `init` and sets it under a key of its own (`tensorquill/launch/{n}`) before the run ID's, so the run ID's entry keeps its two items and a rank on an older SDK still reads it. Where a job's generation can be trusted (`_generation`), generation g >= 1 uses scoped keys (`tensorquill/restart/{g}/...`); generation 0 and an untrusted generation use the plain keys. Rank 0 sets the plain keys in every generation too, for older ranks, and first sets `_MARK_KEY`. Order of writes: the mark first, then each pair launch before run ID, the generation's pair before the plain one. A reader takes a plain entry with no mark as an older rank 0's, which never sets a scoped key. `get` is called only after `check` finds the key.

## Consequences

A restarted job does not read its previous start's run ID where its generation is known, and mixed SDK versions still interoperate.

## Where

- sdk/src/tensorquill/tracker.py
