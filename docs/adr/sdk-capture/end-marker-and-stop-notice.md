# The stop notice is written once, after the writer has ended; a missing end marker reads as cut off, never better

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A stopped session writes no end marker but a stop notice beside the file (section 5.1, provenance), holding the stop's reason and step and the file's size.

## Decision

The stop notice is written only once the writer has ended, so the size it holds is the file's last: by close() when the writer has ended already, from a thread of its own waited for inside the budget's rest (the disk whose failure stopped capture may be the one that hangs now); otherwise by the writer itself as its last act in `_drain`, after close() has returned and after its last write (`_notice_turn` picks exactly one). Until then a reader finds no notice and the file reads `not_closed`; a writer that never ends leaves none. A failure writing the end marker is swallowed: with no marker the file reads as cut off, which is less than it is, never more.

## Consequences

A file can read worse than it is (cut off, not_closed), never better.

## Where

- sdk/src/tensorquill/capture.py
