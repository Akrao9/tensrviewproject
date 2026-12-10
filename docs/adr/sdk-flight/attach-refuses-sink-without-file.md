# attach reads the sink's file through records_file_of and refuses a sink with no file by name

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Wave AS. `endpoint=` streams the local .jsonl file. A `path` that is no file's (an int, bytes, an `__fspath__` that raises, no file name) once made pathlib raise a TypeError out of `init`, or a sender was started on a path with no file name.

## Decision

attach reads the sink's file as the capture reads it (`sink.records_file_of`), which gives None for such a path as for a sink with no `path`; attach then refuses it by name with a ValueError saying the sink must be a JsonlSink.

## Consequences

One rule decides a sink's file for the whole capture path.

## Where

- sdk/src/tensorquill/flight.py
