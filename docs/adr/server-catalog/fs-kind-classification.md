# Any file-system type not on the network lists is local; the test checks six common local ones

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

`classify` (server/src/catalog/place.rs) returns Network for the listed magics and names and Local for anything else.

## Decision

The test asserts that ext4 (0xEF53), xfs (0x58465342), btrfs (0x9123683E), tmpfs (0x01021994), overlayfs (0x794C7630) and zfs (0x2FC12FC1) are classified local.

## Consequences

The magic numbers in that test are named only here.

## Where

- server/src/catalog/place.rs
