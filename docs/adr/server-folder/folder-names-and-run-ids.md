# Which file names and run IDs the folder reader takes, as the SDK and ingest take them

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Ingest accepts a stream's run ID by `read::possible_run_id`. `sink.records_file_parts` reads a name with Python's greedy `.+`, and a run ID may itself contain ".rank". A rank can be kept in both plain and gzip form, or under several names.

## Decision

A records file whose run ID that rule refuses is listed with the reason (a character other than letters, digits, -, _ and .; nothing of it is stored) and is not read, since ingest would refuse its stream. Its length cannot pass the bound here, because the ID is part of the file's name. `records_name` tries each ".rank" from the right, with at least one character before it, so the longest run ID that leaves a valid rank (and pid) wins. The file a follower already follows for the rank stays the one read until the server stops, whatever form or name comes beside it later. Otherwise: the name as the SDK writes it, the plain form before the gzip one, else the first by name (so a restart reads a rank kept in both forms from the plain file). The listing reason says "until the server is restarted" only where a restart would read another file than the one followed, and never says a file gone is read.

## Consequences

The folder reader never sends a stream ingest will refuse. The server and the SDK agree on the run ID and rank of every file name. A rank's file does not change under a running follower; the listing tells the user what a restart would change.

## Where

- server/src/folder.rs
- server/src/folder/names.rs
