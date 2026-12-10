# The records file is locked with fcntl on POSIX only, and read through the locked descriptor

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

fcntl exists on POSIX only. The torn-line checks at open read the file's end.

## Decision

Where fcntl is missing (Windows) a records file is written unlocked. When `os.pread` exists the file is opened `a+`, so the torn-line checks read it through this descriptor (`_descriptor_ends_torn`) and no other is opened.

## Consequences

Two writers on Windows are not detected by a lock.

## Where

- sdk/src/tensorquill/sink.py
