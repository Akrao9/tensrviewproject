# The part of a records file before its last megabyte is scanned for ranks and attempts from each line's start, not parsed

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A rank's last line stands only when its attempt is the newest in the file, and an attempt seen only in the middle of a file larger than a megabyte was not seen (L21, lane Z5, Nov 20, 2026). A rank-named file over a megabyte was counted only by the manifest (L21's "1+"); lane AA5 made the scan settle it: a file named for a rank whose every line was read holds the ranks its lines name, no more.

## Decision

The part before the last megabyte is read for the attempts its lines name without parsing them: a record as the sink writes it starts with `schema_version`, `run_id`, `rank` and `attempt`, in that order (`json.dumps` of the record, with or without spaces), and those four are read from the line's start (`_RECORD_HEAD`). Each following line that starts with the same bytes is of the same rank, run and attempt, and one search in C passes over them all; that search is tried only where the next line starts the same way, so a file whose ranks change from line to line is stepped a line at a time, never a pattern a line. A line that does not start so (another writer's order, no `attempt`, a value of another type) is parsed whole, as `compare` reads it. The scan is complete only when it ends exactly at `before`: `before` is where a line starts (`_tail_from`), so a scan that read every line before it stops on it, and one that stopped short (a failed read, a cut file) does not. `complete` means every whole line of the file was read, by the scan or the tail. A split rank's file of a name of its own is read whole anyway and not counted by its lines, so it is not scanned: the scan adds no read where none was made before. Within one process (the MCP server lists the runs at each call) a file that only grew is read from where the last scan stopped (`_SCANNED`). The file is read whole, parsed, only when an attempt newer than the last megabyte's is in the part before it.

## Consequences

The attempts found are the ones a full parse finds, except for a line that is not JSON whose start reads as a record (a killed process's half line with the next record written onto it): its attempt is counted here and not by a reader, which can only add an attempt and so only make the file be read whole (slower, never wrong). A record that names `rank` or `attempt` twice is read by its first here and by its last by a reader; no writer of ours does that. Cost, measured with the files in the page cache (from disk it is the disk's read rate): every byte of each file larger than a megabyte is read at each listing, about 1.5 GB a second on the recorded 6 to 17 MB captures (a full parse is about 120 MB a second) and 0.9 GB a second on a file of a million 114-byte lines of one rank; a file whose ranks change from one line to the next, 8 or 2,000 ranks line by line, takes about 0.6 times a full parse's time, and a new rank or attempt on nearly every line (100,000 ranks) about 1.3 times; lines that start in another order are each parsed, at a full parse's rate. The `runs_scan.py` module docstring pointed at the comment above `_JSON_STRING` for how the scan works and what it costs; since the comment went it points at this record. The `_attempts_in_file` docstring in `runs_ranks.py` said "see the notes above `_RECORD_HEAD`"; it too points here now.

## Where

- sdk/src/tensorquill/runs_ranks.py
- sdk/src/tensorquill/runs_scan.py
