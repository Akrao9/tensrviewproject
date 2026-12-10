# The saved offset is bound to the server's store, the run, the rank and digests of the file's bytes

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The offset file says how many bytes of the local file the server stored. A sender must not resume at an offset that belongs to another server, store or file. Provenance: lane L3. W&B asks the server for its record of the run before it resumes a file stream (`wandb/core/internal/runbranch/resume.go`, `processAllOffsets`).

## Decision

The offset file (OFFSET_VERSION 2) also records which server (its address, the run and the rank) and which file: a digest of the file's first bytes (HEAD_BYTES) and of the bytes just before the offset (TAIL_BYTES). An append-only file never changes those bytes, so a sender resumes at the offset only when the server's store, the run, the rank and both digests match. Anything else (another server, a file deleted and written again, a file rewritten in place, a file shorter than the offset, an offset file that names no server) sends the file again from its start, which is safe because the server drops the steps it already has. The file's inode is not part of it: a copy of the same bytes resumes, which is right, and a new file under the same inode is told apart by its bytes. A server that names its store returns `store_id` with each ack (`{"end_byte_offset": N, "store_id": "..."}`) and the offset file keeps it, so the offset is bound to the store, not the address: before a stream reuses a saved offset its first message is an empty batch, and the answer names the store. This is how the sender asks, with nothing but the ack the server already sends.

## Consequences

The same store reached at another address resumes; another store (wiped or replaced behind the same address), or an offset saved before the server named its store, sends the file again from its start, said once per sender.

## Where

- sdk/src/tensorquill/flight_file.py
