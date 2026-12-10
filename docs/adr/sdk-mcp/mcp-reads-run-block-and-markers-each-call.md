# Evidence built from a capture is kept, but the run block, the end marker and the other writers are read at every call

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The MCP server keeps evidence built from a capture by the capture's stamp, so the detectors do not run again. XC7, lane Y3, Nov 20, 2026: the project stayed `uncategorized` until the server was started again, because the run manifest beside the capture was written or replaced after the first query while the records stayed the same. WAVE_AS_CONTRACT.md 5.1.

## Decision

The run block (the block build_evidence makes: `run_block` of the manifest `find_manifest` finds, the one thing in the evidence the manifest decides) is read at every call, not kept. The end marker is read at every call too, since it is written after the last record and the file's stamp does not move when it appears. Another process's file of the same run ID and rank beside it (sink.writers_block) is read at every call as the marker is: this file is then one of the rank's writers, not its whole. The stop notice is read the same way (read_end_marker) and gives the run state the reason build_evidence of the file gives (with_run_end), also when it was written after this evidence was kept.

## Consequences

A manifest, marker or stop notice written after the first query shows at the next call without rerunning the detectors.

## Where

- sdk/src/tensorquill/mcp_source.py
