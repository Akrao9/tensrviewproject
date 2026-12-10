# How the store's part files are listed: by rank folder, by name with ASCII digits, with os.scandir

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`load_records` and `_newest_part` list a store's Parquet parts. Lane V3's note: `int("²")` raises. A scalars object's name may not parse; a server then reads its footer instead.

## Decision

With a rank, a directory is read one rank at a time, so a run of many ranks never has to fit in memory at once. Attempt numbers in folder names match `-?[0-9]+`, ASCII digits only. A scalars object whose name does not parse comes after its attempt's named ones (first `seq` taken as 2**63); a part whose name does not parse keeps its place as before (0). `_newest_part` walks names with `os.scandir`, which builds no `Path` per part, counting and leaving out the parts `folder.rglob("part-*.parquet")` gives.

## Consequences

Building a `Path` per part was 94% of a look at 64 ranks with 200 parts a rank (10,000 steps), and that cost grows with the run.

## Where

- sdk/src/tensorquill/evidence_records.py
