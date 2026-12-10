# A repeated JSON key keeps its first place and takes the later value, found by a stable sort of places

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A Python dict built from an object's entries keeps a repeated key at its first place with the later value. A rescanning approach took 6.1 s for 80,000 keys with one repeat (round 1).

## Decision

`once_each` sorts entry places by key with a stable sort, so a key's places stay in line order and the first place of each group is the kept one.

## Consequences

Replacing it with an unstable sort would change which place a repeated key keeps.

## Where

- server/src/convert/json.rs
