# The fall back folder is never removed, is checked again after the open, and the records file in it is 0600

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

When the working folder cannot be written, records go to `sink.fallback_folder()` under the shared temporary folder. Another process (another rank) may have checked that folder and be about to open its own file in it. An open of a missing folder makes it again with `mkdir` at the umask's mode.

## Decision

The fall back folder is never removed, not even when `init` is undone: it is made by `fallback_folder()` before `_open_default_sink`, so it is not in that open's list of folders to remove (`sink.fallback_folder`). After the open, `fallback_folder_unchanged(folder, identity)` is checked: a folder removed and made again between the check and the open (at the umask's mode), or replaced, is not written into; the sink's undo step is run at once (closing it and removing what the open made) and a PermissionError (EACCES) is raised, which stops capture with one warning. A file the session created there is chmod 0600, this user's alone whatever the umask, as its folder is (0700); `manifest.mark_private(folder)` makes the files written beside the records 0600 too.

## Consequences

Another rank's open in the same folder is never pulled out from under it. A folder another user could have swapped in is not written to. A chmod that fails is passed over (the folder is 0700 already). Also stated in `sink.fallback_folder` and `sink.fallback_folder_unchanged` docstrings.

## Where

- sdk/src/tensorquill/capture_files.py
