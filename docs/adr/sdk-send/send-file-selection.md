# The send command says what it passes over: folders named like records files, and the gzip twin of a plain file

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

The run listing (`runs.discover_runs`) passes over a folder named like a records file without saying so. A plain records file and its gzip form (`x.rank0.jsonl` and `x.rank0.jsonl.gz`) share one offset file, and each send would bind that offset to itself.

## Decision

A folder named like a records file is listed as `not_a_file`, said in the output, and passed over. When both forms of one file are given, the plain one is sent and the other is marked `other_form` and passed over, as a folder's listing passes it over.

## Consequences

No offset file is bound to two files; every skipped path gets a line saying why.

## Where

- sdk/src/tensorquill/send.py
