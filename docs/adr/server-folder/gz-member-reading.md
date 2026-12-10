# gzip members are checked as zlib and flate2 check them, header CRC included

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The SDK reads gzip records files through zlib. Shared cases for member reading are in sdk/tests/fixtures/gz_members/cases.json, read by server/tests/lane_gz_members_test.rs.

## Decision

When FHCRC is set (RFC 1952 section 2.3.1), the header's CRC-16 (the low 16 bits of the CRC-32 of the header before it) is checked as zlib checks it and as flate2's own header parser does (gz/mod.rs, flate2 1.1.11): one that does not match is not a member. The unit tests in gz.rs hold only the two smallest files (no byte, and the first two header bytes); the rest are the shared cases.

## Consequences

The server reads exactly the members the SDK's reader would.

## Where

- server/src/folder/gz.rs
