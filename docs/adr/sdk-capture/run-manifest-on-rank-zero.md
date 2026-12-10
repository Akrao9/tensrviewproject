# Rank 0's first writer alone writes the run manifest, and a restarted run keeps its first start's time

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A second writer of a rank happens when its file was held (`<run_id>.rank<N>.<pid>.jsonl`). Provenance: item 8, lane AR-7.

## Decision

A second writer of a rank is not a start of the run: at rank 0 it writes no run manifest, and its settings go beside its own file, as a second writer's of any rank. The project and the name are facts of the run, and a tracker's run exists on rank 0 only, so rank 0 alone resolves and writes them: no collective call is needed. After writing, the manifest is read back, so a run started again under its run ID keeps the first start's time.

## Consequences

Other ranks and second writers have `session.manifest` None.

## Where

- sdk/src/tensorquill/capture.py
