# The watcher reads a .jsonl file again when it was rewritten in place, judged from the size and time of the handle it read through; store parts are read once

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

EV-07: a file rewritten in place with the same length and ends must be read again. A gzip file is only ever appended to, and a write the writer's death stopped before its first byte can move the time and add nothing. The server writes each part once and never changes it.

## Decision

After each read `_Tail` keeps the file's size and modification time from the handle it read through (`os.fstat`), whole lines or none: what a later look compares with. A file written to since without growing is read again; the size compared is the file's at that read, not what was read of it, so a last line finished since is an append. A gzip file's bytes read are then compared whole by hash. A store part already read is not read again unless its stat changed or it is gone.

## Consequences

A stat of the path after the read could see a later write and miss the rewrite.

## Where

- sdk/src/tensorquill/evidence_records.py
