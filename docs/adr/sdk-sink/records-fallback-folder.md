# init falls back to a private folder under the temporary folder when the working folder's records file cannot be made

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

In containers and on managed services the working folder is often read-only. EROFS is a plain OSError, not a PermissionError, as transformers' utils/hub.py notes beside its own handling of it (read Dec 4, 2026).

## Decision

`init` writes `tensorquill-out/<run_id>.rank<N>.jsonl` under the working folder; when that cannot be made, at the start of a run only, it writes the same file name under a folder of the temporary folder (`fallback_folder`) and says so once. The errors answered: EACCES, EPERM, EROFS, ENOENT (a working folder deleted under the job, where os.getcwd() fails too), ENOTDIR, EEXIST (a file named tensorquill-out). Any other error (ENOSPC, a full disk) is raised out of init. A failure once the file is open is not answered here (capture stops). An existing fallback folder is used only if it is this user's, a real folder and not open to others, and its mode is left as found: one its owner cannot write stops there. A folder made here gets chmod 0700 after mkdir, because the umask applies to mkdir's mode (0277 gives 0500, which its owner cannot write); it was made in a folder others cannot rename in. `TENSORQUILL_DIR` sets the default folder, `sink=tensorquill.JsonlSink(path)` chooses any file, and TMPDIR moves the fallback.

## Consequences

A run in a read-only working folder still writes its records.

## Where

- sdk/src/tensorquill/sink.py
