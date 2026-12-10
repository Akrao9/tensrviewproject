# Reading a .jsonl capture: a torn line is left out and counted, a malformed record refuses the file, the line end is cut before parsing

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A line can be torn by a killed process or still being written. A whole record whose identity is not valid is another case (section 1). `json.loads` detects UTF-16 and UTF-32 from a line's bytes.

## Decision

`read_jsonl` refuses the file on a whole record whose identity is not valid and leaves out and counts a torn line. `_jsonl_lines` takes each line's own end off, as `splitlines` does, because one byte of line end after a UTF-16 or UTF-32 line would make it no JSON at all. `_Tail.poll` reads only up to the last newline: a last line with no newline is still being written.

## Consequences

A killed writer never stops a read; a bad record is never judged.

## Where

- sdk/src/tensorquill/evidence_records.py
