# Late writes beside a records file are dropped once a newer session of the process has taken the file

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The stop notice and the beat file are written from threads that a bounded join can leave behind (`Session.close`, `BeatFile.close`). A late write landing after a newer session took the file would bring an old stop notice back beside the new session's records, or let an old attempt's beat overwrite the new one's.

## Decision

A session takes its records file's turn as it opens it (`take_turn`, with its attempt); each of those writes checks just before its rename that the turn is still its attempt's (`_write_beside`); one that is not is dropped (`LateWrite`) and its scratch file removed.

## Consequences

What remains: the moment between the check and the rename (no lock is held across the rename, which may hang on the disk that stopped capture, and a new session would then wait on it), and any other process's session, which this one cannot see.

## Where

- sdk/src/tensorquill/sink.py
