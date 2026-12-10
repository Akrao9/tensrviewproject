# The message about the records file's form is said only once the file is open, so it names the file actually written

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`resolve_records_path` returns a message (`said`) when the records file will not be in the form asked for (plain or gzip). `_open_records_file` may fail to open the first path and fall back to a file under the temporary folder.

## Decision

In `capture_files._open_records_file` the first path's message is said only in the `else` branch after `_open_default_sink` succeeded; when the open falls back, the fall back path is resolved again and its own message is said after that open.

## Consequences

A warning never describes a file that was not written. Moving the first `_say` before the open would name the wrong file whenever the open falls back.

## Where

- sdk/src/tensorquill/capture_files.py
