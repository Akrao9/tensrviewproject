# Reading a gzip records file's tail: a long member is read whole only if its start inflates; a stretch that changed is left to the next look

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A crash can leave zeros or junk after a gzip header. The file can change between the look ahead and the read.

## Decision

A sink member longer than the chunk is read whole once only when its deflate data is good as far as the chunk holds it, so junk after a header fails at once and is not read whole. When the stretch found by the look ahead decodes to nothing on reading, the look stops and the next look reads it.

## Consequences

A crash's junk costs no large read; a race costs one look.

## Where

- sdk/src/tensorquill/evidence_records.py
