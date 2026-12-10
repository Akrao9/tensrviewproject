# watch_loader records the index batches a sampler yields by swapping the sampler's class for one pass, bounded and pickle-safe

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`session.watch_loader(loader)` notes each batch with the indices its sampler chose. A loader built with a batch sampler may expose an unused `SequentialSampler` as `loader.sampler`, and Accelerate wraps the real one in its shard and skip wrappers. A DataLoader draws ahead of the training loop only as far as its workers prefetch. The recording class replaces `__iter__` and must still pickle as the base class.

## Decision

The sampler is found by following the object that actually chooses indices, through `batch_sampler.sampler` and Accelerate's wrappers, not `loader.sampler`. A watched pass holds at most `_FIFO_LIMIT` (4096) index batches not yet noted; a pass that draws further notes the rest of its batches as unknown rather than risk pairing a batch with another batch's indices. The recording `__iter__` is a plain function, not a generator, so the pass is claimed (the thread-local `_claim` read) when the iterator is made inside `_open`, not at the first `next()`. `__reduce_ex__` replaces `copyreg.__newobj__`, which pickle refuses when its class is not the pickled object's own, with `copyreg._reconstructor`, which makes the same `object.__new__(base)` without that check.

## Consequences

Indices are never mispaired with batches: past the limit they read as unknown. Pickling or copying a watched sampler (as DataLoader workers do) gives an instance of its own class.

## Where

- sdk/src/tensorquill/data.py
