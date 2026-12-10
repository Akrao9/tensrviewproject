# The open-files limit is raised and the connection cap follows it

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The connection cap is derived from the descriptor limit.

## Decision

On macOS the soft limit is raised at most to OPEN_MAX, 10,240 (from <sys/syslimits.h>); elsewhere to the hard limit (Linux raises to a hard limit of 1,048,576 in the test case). At 10,240 there are 9,984 descriptors of room and the default cap is 8,192, the most by default. The `clippy::useless_conversion` allow stays because rlim_t is u64 on the build host but not on every Unix.

## Consequences

The unit test the_connection_cap_follows_the_descriptor_limit holds the numbers.

## Where

- server/src/main.rs
