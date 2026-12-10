# A run ID may hold no path separator, drive mark, control character, "." or ".."; a run ID with a path read from a record names no file

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A run ID names the files of a run beside its records (`<run_id>.rank<N>.jsonl`, `<run_id>.run.json`). BUG-06: `../../escaped` wrote outside the output folder, and `sweep1/trial2` wrote into a subfolder whose manifest landed in a doubled one. On Windows `C:x` is a path of its own. The server has its own rule for the folder it makes of the ID (`possible_run_id`, now in `server/src/read/query.rs`: letters, digits, `-`, `_` and `.` only, at most 255 bytes).

## Decision

`RUN_ID_FORBIDDEN = "/\\:"` plus control characters, and `.` or `..`, are refused (`run_id_problem`). This is narrower than the server's rule: an ID such as `exp 1` stays in the folder and is still taken here. Its length is bounded more tightly than the server's 255 bytes (`RUN_ID_MAX_BYTES`). When reading a manifest for a run ID taken from a record, an ID that is not its own basename returns None, since it would name a file outside the folder.

## Consequences

IDs the server would not store (such as `exp 1`) are still accepted locally.

## Where

- sdk/src/tensorquill/manifest.py
