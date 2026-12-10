# Text holding a surrogate is refused by Arrow and travels in extra_json

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Python strings can hold lone surrogates; neither UTF-8 nor Arrow can (Text::as_str returns None for them).

## Decision

A `weights_unchanged` list with one surrogate text goes whole to `extra_json`. A map entry whose name Arrow cannot hold is refused with its value and counted, and in `scalars` such an entry travels alone, counted.

## Consequences

No surrogate text is lost; it is kept in extra_json as the sender keeps it.

## Where

- server/src/convert/row.rs
