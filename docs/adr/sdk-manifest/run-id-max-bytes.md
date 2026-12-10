# A run ID holds at most 171 bytes of UTF-8 so every file name built from it fits in 255 bytes, and every scratch name is built by the shared helpers

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

255 bytes is the most a file name may hold on Linux's and macOS's file systems. Before Dec 4, 2026 a run ID of 240 bytes started a run whose manifest, beat file and end marker could not be written, and one of 250 raised `OSError: File name too long` out of `init`. A file beside a run's records is replaced by writing a scratch file beside it and renaming that over it, and the scratch names are the longest names made of a run ID.

## Decision

`RUN_ID_MAX_BYTES = 171`. The longest name is a scratch file beside a second writer's records (`<id>.rank<N>.<pid>.jsonl`) with rank, pid and thread at their widest: a rank to 2**31 - 1 (`identity.BOUNDS`, 10 digits; the server takes fewer), a pid to 2**31 - 1 (10 digits; Linux's is at most 7), a thread ident to 2**64 - 1 (20 digits). Beside the ID, `.rank<N>.<pid>` is 5 + 10 + 1 + 10 = 26 bytes (the stem's part), then the longest of: the compact copy a `Trigger(compact_window=...)` writes of the compact file `watch(compact_window=...)` wrote (`compact.compact_path` of `<stem>.evidence.compact.json`, a name kept so that no state file is renamed: `trigger.state_path_handed`), `<stem>.evidence.compact.compact.json`, and its scratch (`token_scratch_path`), `.<pid>.<12 hex>.tmp` after it: 30 + 1 + 10 + 1 + 12 + 4 = 58, so 84 in all; the beat file's, stop notice's or offset file's scratch (`thread_scratch_path`), `.<stem>.beat.json.<pid>.<thread>.tmp`: 1 + 10 + 1 + 10 + 1 + 20 + 4 = 47, so 73; the settings' and end marker's (`process_scratch_path`), `.<stem>.settings.json.<pid>.tmp`: 1 + 14 + 1 + 10 + 4 = 30, so 56; the gzip records file `<stem>.jsonl.gz`: 9; the run manifest's scratch `.<id>.run.json.<pid>.tmp`: 25 in all; the all-ranks view's `<id>.all-ranks.evidence.compact.compact.json` and its scratch: 68. So 255 - 84 = 171. Every writer builds its scratch name through `process_scratch_path`, `thread_scratch_path` or `token_scratch_path` (`pid`, `thread` and `token` default to this process's, this thread's and a fresh random one).

## Consequences

`sdk/tests/test_run_id_length.py` builds each of these names through the functions that name the files and their scratch files, and holds the sum; a writer that built its own scratch name would escape that test.

## Where

- sdk/src/tensorquill/manifest.py
