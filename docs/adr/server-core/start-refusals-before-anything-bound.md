# Every refusal that needs no store read comes before a port is bound, the store opened or a line printed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A start that fails late leaves made folders or printed start lines behind. Round 12: one port given to both listeners made the start retry against its own socket for the whole wait.

## Decision

Refused at start, naming the flag or path, before anything is bound or printed: a viewer given a flag only an ingest server uses (the coordinator's decision of round 8); a store path that names a file; a records folder that cannot be listed (rather than after the start lines); anything the server writes placed in the records folder (section 1.1: the store, --catalog PATH and the catalog's default places); the read API's address and names (section 2.1, Q26); --catalog PATH under the store root, on a network filesystem, or naming a folder or another program's file, all before the store is opened (a local store's folder is made at its opening) and before store.json is put; Catalog::start's own refusal is left only for a path changed between the two looks. One port given to --listen and --http-listen, at one address or with a wildcard for either, is refused by the flags' names before the store is looked at: at one address the second bind never succeeds, and with a wildcard the outcome depends on the system: macOS 27 (Nov 29, 2026), with SO_REUSEADDR sockets, binds a specific address beside the wildcard on one port (`[::]` or `0.0.0.0` then `127.0.0.1` or `[::1]`) and gives that address's connections to the specific listener, so a sender given the loopback address would reach the other listener. Linux was not run. Two different specific addresses on one port are two sockets and are allowed.

## Consequences

A refused start leaves no folder made and no line on standard output.

## Where

- server/src/main.rs
