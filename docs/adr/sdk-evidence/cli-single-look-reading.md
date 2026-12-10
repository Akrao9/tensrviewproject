# How a single CLI look reads a file, its scalars and the Rerun export

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A records file can hold several ranks; scalar-only records (`seq`) are kept apart from training records.

## Decision

A file is read whole and its rank picked by `build_evidence`, which then says which ranks the file held (L21); a directory is read a rank at a time. The scalar-only records are read for the Rerun export's series (section 4.6) and, in a file, for the check that the rank's records are of one run, theirs included (BUG-29). The Rerun export takes the judged rank's records only: another rank's scalar-only points are not this recording's.

## Consequences

A file of several ranks is refused with a choice rather than mixed, and a scalar from another run or rank does not enter the evidence or the recording.

## Where

- sdk/src/tensorquill/evidence.py
