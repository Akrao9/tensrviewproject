# A config is kept to 32 levels deep

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

This package's readers take at most 100 levels (`jsontext.DEPTH_LIMIT`), and the manifest's own levels sit around the config. Until Nov 30, 2026 `init(config=...)` with a value 99 dictionaries deep wrote a manifest that `read_manifest` then returned None for, and a dictionary that held itself raised RecursionError out of `init`.

## Decision

`CONFIG_DEPTH = 32`, counting the config's own dictionary as the first level: a dictionary or list nested deeper is replaced by a short text that says so (`_plain`).

## Consequences

Nothing this package writes is refused by its own readers.

## Where

- sdk/src/tensorquill/manifest.py
