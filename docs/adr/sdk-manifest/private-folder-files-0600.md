# Files written beside the records in a private fall-back folder are made 0600, matched by the folder path as written

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`init`'s fall back folder (`sink.fallback_folder`) is written for one user alone. Files written beside the records there: the run manifest, a rank's settings, the end marker, the stop notice, the beat file.

## Decision

`mark_private` records the folder in `_private_folders`; `keep_private` makes each scratch file 0600 whatever the umask before it is renamed into place. Folders are compared by their path as written, not resolved, since those files are named beside the records file's own path.

## Consequences

A path that names the same folder differently is not matched.

## Where

- sdk/src/tensorquill/manifest.py
