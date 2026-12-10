# The catalog's folder is created mode 0700 whatever the umask

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The temporary folder is made private by `prepare_tmp_folder` (server/src/catalog/place.rs). The finding was AUDIT.md B-16 (that file is not in the tree today; the test docstring at server/src/catalog/tests.rs:670 cites it with a usual umask of 022).

## Decision

When the catalog file's parent folder is created, it is created recursively with mode 0o700 on Unix, as the temporary folder is.

## Consequences

Other local users cannot read the catalog folder whatever the umask.

## Where

- server/src/catalog.rs
