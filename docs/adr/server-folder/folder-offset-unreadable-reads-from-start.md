# A saved offset that is not ours is no offset, and the file is read from its start

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The folder route stores each records file's offset as a JSON object under the offsets folder.

## Decision

An object that does not parse as a saved offset, or names another records file, reads as no saved offset, and the file is read from its start.

## Consequences

A foreign or damaged offset object costs a resend from the start, not a failure.

## Where

- server/src/folder/offset.rs
