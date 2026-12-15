# tensorquill-server

The ingest server for TensorQuill (the `tensorquill` package), a debugger for PyTorch training runs.
It takes a run's readings over Arrow Flight, or reads the SDK's records folder itself ("Following a
records folder"), and writes partitioned Parquet to local disk, S3 or GCS; it watches each rank's
progress, takes each rank's report from the Python judge ("The judge's intake"), and serves what it
stored over a read-only HTTP API ("The read API"). `python -m tensorquill serve` starts it with the
judge beside it.

```
pip install tensorquill-server
tensorquill-server --help
```

This package holds no Python code. On the platforms below the wheel carries one program,
`tensorquill-server`, which pip puts in the environment's scripts directory (`bin/` in a virtual
environment):

| Platform | Wheel |
|---|---|
| Linux x86_64, glibc 2.17 or newer | `manylinux_2_17_x86_64` |
| Linux arm64, glibc 2.17 or newer | `manylinux_2_17_aarch64` |
| macOS arm64 | `macosx_11_0_arm64` |

On every other platform (Windows, Intel macOS, Alpine and other musl Linux) pip installs a
fallback wheel that holds the license files and nothing else: the install succeeds and there is
no `tensorquill-server` command. The `tensorquill` package still reads records files with its own
detectors; `python -m tensorquill serve` needs the program. To get it there, build it from the
source with `cargo build --release` in the `server` directory.

The `tensorquill` package and this program must speak the same protocol number
(`tensorquill-server protocol` prints it; 8 since Dec 5, 2026, when it began to prove uploads (batch metadata
version 3, the record's hash and place, the ledger, seven counts in the acknowledgement); 7 from Nov 30, 2026,
when its table of incident classes grew to 35 kinds; 6 from earlier that day, when the server's own detectors, its `detect` subcommand and `--thresholds`
were taken out; 5 from Nov 24, 2026, when the stored row's
layout changed; 4 from Nov 21, 2026, when `detect --follow` was added; 3 before). `python -m
tensorquill serve` refuses a binary with another number and says which to install.

Streaming across protocols 4 and 5 works in neither direction. A sender older than protocol 5 sends
protocol 4's JSON-text `layers_json` and `moe_stats_json` columns, and this server refuses a batch
that has either with `INVALID_ARGUMENT`, naming the column and storing nothing of the batch (since
Dec 6, 2026; until then it stored such batches as sent, and no reader read those two columns, so their
rows were judged without layers or MoE statistics). A server older than protocol 5
refuses a protocol 5 sender's stream and stores nothing; the sender says so and keeps its lines
until the server is upgraded. A protocol 4 server started on a store that holds protocol 5 parts
reads them without their layers, MoE statistics and scalar-only records: once a store holds
protocol 5 parts, keep the server and the package at protocol 5 or later.

Across protocols streaming works only between equals (since Dec 6, 2026): this server takes batch metadata version 3
alone, so a sender of protocols 5 to 7 (version 2; protocol 4 and before send 1) is refused with `INVALID_ARGUMENT`
("schema_version 2 is not supported; this server reads version 3") and nothing of it is stored; a server of protocol 7
or before refuses a protocol 8 sender's version 3 and stores nothing, and the sender does not fall back to an older
version. From Dec 5 to Dec 6, 2026 this server also took versions 1 and 2, unchecked.

**No detectors in the server.** Since Nov 30, 2026 (protocol 6) the detectors run in Python only, in
the judge that `python -m tensorquill serve` runs beside this server: it reads the stored parts,
judges each rank, and hands the server each rank's report and the run's cross-rank object over the
judge's intake ("The judge's intake"). A server started without the judge's token stores, watches
liveness and serves as before, and its run state reads every rank `unknown`, the reason saying that
no judge has reported for it and naming `python -m tensorquill serve`; with the judge's intake on (a judge
attached), the reason says instead that the judge has not yet reported a current one for it.
`detect` and `--thresholds` are gone (a usage error, exit 2). A store whose reports
the server's own detectors wrote before is read and served as it is.

Each attempt's folder holds its training steps as Parquet parts (`part-*.parquet`) and, since
protocol 5, its scalar-only records as `scalars-*.parquet` objects of their own, which are never read
as training steps. Beside them, each rank's folder in the store holds `incidents.json` (the rank's
report: the judge's, or, in a store written before Nov 30, 2026, the server's own detectors') and
`attempts.json` (the order in which the job's attempts were first seen,
which decides which attempt owns the rank after a restart). The run's `watchdog.json` says
whether each rank is making progress ("Rank states", below).

A run has at most 100,000 ranks (`watchdog::MAX_RANKS`). A stream of rank 100,000 or more, a batch
whose `world_size` is over 100,000 and a heartbeat of such a rank are refused with
`INVALID_ARGUMENT` ("over this server's limit of 100000 ranks a run") and nothing of them is
stored or walked; the SDK checks the same limit before it streams and starts no stream past it.
A status names at most the lowest 1,000 ranks that never connected in `missing_ranks` and counts
the others in `missing_ranks_omitted` (absent when none is left out), and the run state's
`ranks_unknown` lists its lowest 1,000 and counts the rest in `ranks_omitted`.

At the store root the server keeps `store.json`, which names the store with a random ID written
once, by the first server to find none. Every acknowledgement carries it,
`{"end_byte_offset": N, "store_id": "..."}` (and since protocol 8 `verdicts`, `ledger` and `ledgers`: "The
ledger", below), so a sender can tell a store wiped and made again
behind the same address from the one its saved offset belongs to; a restarted server, and any
other address that reaches the same store, return the same ID. Do not copy `store.json` from one
store to another.

**Durability on local disk.** An acknowledgement follows the part that holds its rows. On a local
store the server syncs every object it writes, and the folder that holds it, to the disk before the
write returns (from Dec 2, 2026; until then a part was renamed into place unsynced, so a power loss
after the acknowledgement could lose rows the sender had moved its offset past). `--no-fsync` turns
it off. Its cost, measured with `examples/live_streams.rs` and `--flush-steps 50` on an Apple M1 Pro
SSD (APFS, where a sync flushes the drive's cache), three runs of each interleaved on Dec 2, 2026 at
a load average of 14 to 30 from other work: 64 ranks of 2,000 steps went from 49,400 to 52,500
steps/s to 8,500 to 9,300 (acknowledgements 44 to 51 ms at the median and 125 to 160 ms at p99
before, 110 to 118 ms and 2.0 to 2.9 s after), and one rank alone from 8,900 to 9,500 steps/s (3.8
ms an acknowledgement) to 3,500 to 3,800 (11.5 to 12.3 ms). Linux was not measured. S3 and GCS are
not affected.

**The ledger** (since Dec 5, 2026, protocol 8). For each run, rank and attempt the server keeps a numbered record
of what it stored and what it found, `runs/<run_id>/rank=<r>/attempt=<a>/ledger/<n:020>.json`, `n` from 1,
zero-padded so that a listing's order is the entries' order. Each entry is created once (create-only, as parts
are), never rewritten or deleted, and written before the acknowledgement of the rows it records. An entry holds
the files stored (`files`: each part or scalars object's name, kind, first and last step or `seq`, rows, bytes,
and whether it has the hash column), the byte ranges of each source file received (`receipts`, by `source_id`; offsets of the
file from 0, as a batch must name them since Dec 6, 2026: a negative `start_byte_offset` or place, or an end below
its start, refuses the batch, and any end up to the largest 64-bit offset is taken;
with `receipt_lines` and `member_lines` for a gzip member taken in part), the `findings`, and its `writer` (the server process's token, the store's ID and the
handle that wrote it). Most entries are a **delta**, holding only what it adds; a **checkpoint** (entry 1, and then
at least one in 256 entries, or sooner when the deltas since the last one outgrow it) holds the receipts
whole, `totals` (files by family, findings by kind) and `prev`, the previous checkpoint, with the
files and findings since that one. A batch that records nothing new writes no entry.

A **finding** is a record the store does not hold as it was sent: `conflict` (its key stored with another hash,
place or value), `gap` (not stored though its place lies inside a range received), `late` (not stored, at or below the
stored steps and outside every range received), `unproven` (it cannot be compared with what is stored, or a stored
object cannot be read), `dropped` (a row of a batch that could not be stored, with the key it lacked) and
`refused` (since Dec 6, 2026: a row of a batch refused for its rows, a key column missing or of another type, that its
sender will not send again; its place and hash and the refusal's sentence, never its values: the sentence is built
from the batch's schema, column and field names and types, and at most a step or `seq` number, which is a key, never
from a cell; an acknowledgement counts none). Each names its source, place, attempt and step, and for a conflict both hashes and the stored file. Every
record of an acknowledgement is counted under one of seven kinds in its `verdicts` (`stored`, `replayed` and the
first five above), with `ledger`, the entry written (null when none was), and `ledgers` (`{attempt: entry}`) when more than
one attempt was touched. The SDK's README says what a sender does with them ("What the server proves about an
upload"). An attempt stored before the ledger is taken as it is: its first entry lists its parts as `adopted`, with
no check of their hashes.

Parts written by a sender of protocol 8 and by the folder route carry five more columns: `record_sha256`
(FixedSizeBinary(32), the SHA-256 of the record's line without its newline) and the record's place in its file,
`source_start`, `source_end` (Int64), `source_line` and `source_lines` (Int32). Parts from older senders have
none. Every replay whose hash and place match, or that has no hash on one side, is compared row by row with the
stored row, value by value (since Dec 5, 2026; until then a row with the stored hash and place was replayed unread,
and on the Flight route both are the sender's word). Rows that cannot be compared (a column of one name with two
types, or a value in a column only one side has) are `unproven`: a part of protocol 4's layout that a build before
Dec 6, 2026 stored is one such case, and every line of it sent again reads `unproven`.

Its cost on a local store is one synced ledger entry for each part stored: measured on an Apple M-series SSD on
Dec 5, 2026, 100,000 rows sent in 500-row batches on loopback were stored at 21 to 28 thousand rows a second with
sync, against 41 to 47 thousand before the ledger, about 11 ms an entry. What a rank holds in memory for the proof,
beside its buffered rows: per attempt seen, its ledger's state (the files of at most 256 entries, and the receipts
and findings whole) and the names and ranges of the attempt's stored objects once listed; the
proofs of at most two stored objects read (key, hash and place, about 120 bytes a row: about 60 KB for a part of 500
rows, an estimate); the decoded rows of one object only while one batch's comparisons run, so a part is read whole
once for each batch that replays its rows; and, per row judged against rows not yet stored, its key, hashes and
place (and a copy of the row unless it is the same line as its twin), charged to the ingest quota. Comparing the
values of every replay costs a resend: on an Apple M1 Pro, Dec 5, 2026 (release build, the defaults above, the machine shared with other work), a
whole-file resend of 200,000 rows of twelve layers (50 a batch, after a restart) used 10.2 to 10.8 s of the server's
CPU against 1.5 to 2.3 s before, and 42 to 45 MB at its peak against 20 MB; one of 100,000 rows with 10,000
scalar-only rows among them, 8.4 s against 1.5 s and 47 MB against 21 MB; each 500-row part was read ten times, and
each scalars object as often. An independent review measured more on the same machine under heavier load (records of its own, Dec 5, 2026): 14.1 to 16.7 s against 1.8 to 2.4 s, linear in rows (2.5 s for 50,000, 51.7 s for 800,000 against 8.9 s), and more with larger parts, since each part a batch meets is read whole: 29.6 s against 1.6 s with 5,000 steps a part, 17.2 s against 9.5 s with 50; a live stream of the same rank beside an 800,000-row resend was not held up (its longest wait for an answer was 12.0 s with and without the change).

What the proof rests on, and its limits (decided Dec 5, 2026). The files the ledger names are the truth about what
an attempt holds; a listing of the folder serves only to find objects no entry names and to take up an attempt
stored before the ledger. So a listing that leaves out a part the ledger names costs nothing: the step watermark is
never below the last step the ledger's file names give, and before a row is called `gap` or `late` the files that
cover its key are asked for by name, once an attempt while the server holds the run (50 parts a listing left out, of 2,000:
50 requests for the first batch that needed them and none after, on local disk on an Apple M1 Pro). A stored object
that cannot be opened (bytes that do not decode, or permission denied on that one object) makes the rows compared
with it `unproven`, with one finding naming it; so does one gone since its keys were read, whose next replay is
then told `gap`; a listing that fails, and any other error of the store, is `UNAVAILABLE`, and nothing is
acknowledged or kept on the strength of it: what a batch finds is applied only once the batch is taken whole, so a
batch answered `UNAVAILABLE` records nothing (round 2 of lane S3). The limits:

- An attempt with no ledger entry (stored before the ledger, or left by a crash between its first part and its
  first entry) under a listing that leaves its parts out cannot be proven: a replay of its rows is told `late`.
- A ledger folder that cannot be listed when the server takes the rank up (seen with the folder at mode 644 on
  local disk) stops that rank until the server is started again: nothing is acknowledged meanwhile, no row is lost,
  and after the restart a replay is told `replayed`.
- A stored object found unreadable, or asked for by name and not found, is held so until the server is started
  again or lets the run go, also when it comes back.
- A part the ledger names that is deleted from the store is not stored again: a replay of its rows is told `gap`,
  at every restart, and the sender's `close()` returns False. That holds for the newest part too, whose rows the
  server stored again before the watermark was floored at what the ledger names (Dec 5, 2026). Nothing of the
  server's deletes a part.
- An object whose name says a later last step than it holds, and that cannot be read, makes new rows at or below
  that step `unproven`, not stored.
- `refused_batches` in the status counts a resend that was held back with an empty range, which the sender does
  not count, when it is the first refusal of those bytes the server saw. A refused batch is counted by where it begins
  in its source (the lowest place of its rows): one that begins at or before the furthest the rank refused of that
  source, for the same column, is taken as those bytes sent again, so a rewritten file that keeps its first line (its
  `source_id`) and is refused at an earlier place is not counted (Dec 6, 2026). A rank remembers at most 16 such
  places (column and source); a refusal past them is counted and not remembered, so the same bytes refused again are
  counted again: the count can be over, never under. For a run let go of such a refusal is news: the run comes back,
  its status is written with the new count, and it is let go of again once settled (Dec 7, 2026). A `source_id` that
  is not 64 lowercase hex digits is remembered under one empty key, not its text, so two batches with such sources are
  counted as one source.
- A refused row is named in the ledger (a finding `refused`: its place, hash and the refusal's sentence) only under
  an attempt the rank or its sender already named: a file whose first lines are refused before any row of the rank
  is taken, with no beat or sender naming its attempt, leaves them counted in `refused_batches` and the lines left
  out, and not in a ledger (Dec 6, 2026).

Not run: any of this on S3 or GCS.

The ID is written with a create that fails if the file already exists, so servers that start at
once on an empty store agree on one. Local disk and GCS always support that, and so does S3 unless
`AWS_CONDITIONAL_PUT=disabled` is set. On a backend that cannot, the server will not write
`store.json` (two servers starting at once could give one store two IDs) and refuses to start until
the ID is provisioned: put a `store.json` at the store root holding
`{"store_id": "<32 lowercase hex digits>"}` (for example from `openssl rand -hex 16`), once, or turn
conditional writes back on. An existing `store.json` is used on any backend.

Beside `store.json`, a local store's root holds `ingest.lock`, the lock of its one ingest server
("Starting the server"), and a store fed from a records folder holds `folder/`, the reader's
offsets, and in a default store `source.json`, which names the records folder ("Following a records
folder").

## Rank states

The run's `watchdog.json` says, for each rank, whether it is making progress: `active`, `starting`,
`paused`, `silent`, `unresponsive`, `reconnecting`, `lost`, `finished`, or `capture_stopped`
(capture stopped while training went on: neither a hang nor finished).

A rank that declared a pause (a heartbeat naming a phase other than `train`, from `session.phase`) reads `paused` while
its heartbeats go on, up to `--pause-seconds` (or for as long as its work counter moves). When the pause ends, its
silence clock starts again (since Dec 12, 2026): it reads `silent` `--silent-seconds` (or its own longer threshold)
after the pause ended with no new stored step, and its severity is counted from then too. Before, the clock ran from
the last step stored before the pause, so a pause longer than the threshold was followed by a `silent` reading until
the next batch landed.

A rank reads `reconnecting` for `--silent-seconds` after its stream drops without ending, and `lost`
after that. A stream drops when its sender closes or resets its connection (a killed process), and when the
sender went away and closed nothing (a host cut off from the network or powered off, a process stopped whole):
the server sends an HTTP/2 PING on a connection that has had nothing from its sender for
`--keepalive-seconds` (30 by default) and closes it when the PING is not answered within
`--keepalive-timeout-seconds` (20), so such a rank reads `reconnecting` about 50 s after the last thing its
sender sent (50.4 s after a cut across Docker hosts, Apple M1 Pro, Dec 1, 2026). TCP keepalive is set beside
the PING, idle for the same time and then probes for about as long, meant for a connection not yet speaking
HTTP/2; it was seen set on the sockets, and a peer found gone by it alone was not run. A sender that is there answers from its gRPC library's
own threads, so a quiet, paused or slow one keeps its stream; one stopped whole for longer is called gone, and
sends again from its offset when it goes on. `--keepalive-seconds 0` turns both off, which leaves such a
stream open for as long as one waits, as before Dec 1, 2026. A request that ends while its response is dropped
before its end (its connection closed under it, or the call was reset with `NO_ERROR`, which hyper reads as
the end of the request) is such a dropped stream, not a clean close, unless it carried the rank's end. `reconnecting` is the state of the connection. A rank that was healthy at the drop has
no severity for that time and counts as active. A rank that was already `silent` or `unresponsive`
at the drop keeps its severity, on the clock it had, and stays in the run's `rank_silent` or
`job_stalled`; its entry says what it was in `stopped_as`. Opening a stream again clears nothing, a
new step recovers the rank, and a newer attempt that takes the rank starts it afresh. A restart of
the server does not carry the kept stall over: every unfinished rank gets a fresh window from the
restart.

**The end of a rank on its stream.** A sender that sends the end message (the `tensorquill` package
from this version on) says `end_version` on every batch and, at its own close, sends the rank's end
as `rank_end` on an empty last batch. The end counts once the stream has ended without error and its
rows are stored, and the server writes it in the rank's entry as `ended`. A closed end reads
`finished`; a capture stopped reads `capture_stopped` with its reason and step, also when every beat
that said so was lost. A stream that declared the end message and closed cleanly with no end it can
read is a dropped stream, `reconnecting` and then `lost`, with `ended`
`{"state": "without_notice", "seen": "clean_close_without_end"}`. A clean close from an older
sender, which sends no `end_version`, reads `finished` as before, and an end on a stream that then
ends in an error is no end. An end that came on a stream closed cleanly stays when an older
connection of the rank ends after it, in an error or not. `ended` is cleared when a stream of the
rank opens again or a newer attempt owns the rank, and is kept over a restart.

**A rank read from a records folder.** With `--records` (see "Following a records folder") a rank
has no stream: its liveness is its beat file, judged by this server's own clock, and no time inside
the file or of the file is read. A change of the file's attempt or beat counter is a heartbeat. Once
no beat has been seen for three of the file's intervals, and at least 30 s (or half
`--silent-seconds` if that is shorter), the rank reads as a stream that dropped then:
`reconnecting`, and `lost` after `--silent-seconds`. A killed job therefore reads `lost` within that
window plus `--silent-seconds` after its last beat, never `finished`. The end marker and the stop
notice beside the records file give the rank's end as a stream's end does; when the file no longer
matches them (it was written again after them), the end is withdrawn and the rank's clocks start
afresh, as at a restart. A rank with no beat file, or one whose beat file the server cannot read,
and every rank of a folder on a network filesystem or on one whose type cannot be read, has a
liveness the server does not judge: it reads `finished` or `capture_stopped` when the folder says so
and `active` otherwise, never `silent`, `reconnecting` or `lost`. Until it ends, its entry says
`liveness: "not_checked"` with `liveness_reason`, and the run state has the `degraded` reason
`liveness_not_checked`, naming `rank_silent` and `job_stalled`. The lines the reader skipped and
left out are on the rank's entry as `lines_skipped` and `lines_left_out`, when not zero.

**Runs let go of.** A run that is finished or abandoned, and whose status was written so, is let go
of from the server's memory an hour after that status is written; its files stay. The server
remembers each run it let go of, up to 1,024 runs and 64 MiB of statuses, and past that reads a
run's status from the store, so a folder's look or rows that show nothing new (a restart, a reader
starting again behind what is stored) change nothing and write nothing. News brings the run back
with every rank it named: new rows, a stream, a Flight heartbeat, a withdrawn end marker, a new
session's beat file, or a batch refused that was not the rank's last refusal. On a resume the other
ranks get a fresh window, as at a restart; news of the same attempt keeps their settled states. A
folder beat looked at after its run settled never moves a settled rank back: a beat naming no
attempt is never news, nor is an ended rank's first beat of the attempt that ended, nor a beat
naming an attempt the store's order places before the rank's; only a beat of a newer attempt brings
the run back.

A rank that comes back on a stream is watched afresh. Its `last_step` is the highest step the store holds for the
rank's attempt, read when the server first reads that attempt's step watermark, also when the stream brings no
newer step (a sender replaying after a lost acknowledgement, or sending scalar-only rows), as after a restart (from
Dec 2, 2026; before, it read null, or the older step of the status it was let go of with). That step is not
progress: no clock moves, and the rank is judged as one that has stored no batch since it came back (`starting`
on an open stream, then `silent`) until a batch brings a newer step.

Its limits:

- On a store with no `attempts.json` for the rank there is no order to place an attempt by, so an
  older attempt's folder beat brings a settled run back, its rank `starting`.
- A Flight heartbeat that names no attempt, or an older attempt, brings a run let go of back as a
  resume.
- A run that comes back reads `run_state` `unknown` until the judge reports on it again, unless the
  judge's intake is on: then its current stored reports are taken up again ("The judge's intake").
- Every teller of a run (a stream's opening, a heartbeat, a folder's look or rows) waits for the
  whole pass that lets runs go, which takes longer the more runs it lets go of at once.

**Refused batches counted.** A batch refused because its key column is missing or of another type is
counted in the rank's `refused_batches` and `refused_batch_keys`, and the same batch sent again
after its stream ended is not counted again. A refused batch is counted by where it begins (the lowest
place of its rows). At most 16 places a rank are carried across a restart or a letting go; a refusal
past them is counted again if it is sent again, so the count can be over and never under, and a run
let go of comes back for it, its status written with the new count, until it is let go of again.

## Starting the server

**Which server ingests.** A server given `--listen`, one given `--records`, and one given neither
`--listen` nor `--http-listen` (the bare `tensorquill-server --store S`, on 127.0.0.1:50051) ingest.
A server given `--http-listen` without `--listen` or `--records` is a viewer: it serves the read API
from the store, binds no Flight port, takes no ingest lock and never writes to the store, not even
its folder, and an ingest server started beside it, before or after, takes the store. A viewer
refuses at start the flags only an ingest server reads (`--catalog PATH`,
`--allow-unauthenticated`, the TLS flags, the quota, flush, watchdog and abandon flags and
`--no-fsync`), and its catalog is off.

**One ingest server a store.** An ingest server takes an advisory lock on `ingest.lock` at a local
store's root and holds it for its life; the lock goes with the process, so a server killed by
SIGKILL leaves no lock held. A server started on a store whose lock another server holds waits up to
10 s for it, so a restart with the same flags becomes the ingest server while the old process stops.
If the lock is still held then, the server serves the read API read-only when given `--http-listen`
(no Flight port, no stream, no folder, nothing written to the store, its catalog off), and otherwise
stops with one line saying another server holds the store. While it holds the lock on a filesystem
read as local, the server looks at `ingest.lock` every 10 s, and when the file has been removed or
replaced it exits with code 1 within about 12 s, the read API with it, without a last flush: the
rows not stored stay with their senders and in the records files.

A write to a local store goes into a staging file beside the object (`<object name>#<n>`) and is renamed into place;
a server killed in the middle of one leaves the staging file, which nothing lists or reads. From Dec 4, 2026 the
ingest server that takes the lock on a filesystem read as local removes them at start, before it writes, and says so
in one line on standard error with their count and the first three names. It reads only the folders it writes in
(the root, `runs/` down to each attempt's folder, and `folder/`), once, so the start lists every run, rank and
attempt folder of the store once, and removes only `<object>#<n>` for an object it writes there
(`store.json`, `watchdog.json`, `run.json`, `incidents.json`, `attempts.json`, `part-*.parquet`,
`scalars-*.parquet`, a records file's offset `.json`): another program's files in or beside the store, a folder, a
link, and a store nested inside this one (a folder holding its own `ingest.lock` or `store.json`) are left. A
read-only server, a viewer, a server on a store where the lock is not enforced (below) and one on an S3 or GCS store
leave them all.

Where the lock cannot hold, one ingest server a store is not enforced, and the server says so once
at start: on an S3 or GCS store, on a store given with `--store` on a filesystem without locks, and,
across machines, on a store given with `--store` on a network filesystem or on one whose type cannot
be read. Run only one ingest server on such a store: two live ingest servers on a store whose
filesystem has no locks are not supported. On a filesystem without locks `ingest.lock` is still
written, and removed when the ingest server stops; a killed server leaves it, which costs the next
start one 10 s wait if something else holds its port. The default store of `--records` on a
filesystem without locks stops the start, naming `--store`.

**Ports.** A port in use stops the server at once with one line that names it and the flag that
takes a free port (`127.0.0.1:0`), before anything of the store is made or touched. One port given
to both `--listen` and `--http-listen` is refused at the start, naming both flags, when the two
addresses are the same or either is a wildcard (`0.0.0.0`, `[::]`). On a store
another server holds, or may hold (a lock file on a filesystem without locks), the server binds no
port while it waits up to 10 s for the store, so a sender meanwhile is refused its connection rather
than left waiting; it then tries its ports again together, holding none, until the 10 s that began
with the wait for the store are over. After that it takes the store, serves reads read-only, or
stops: with the line for a port still in use, after one saying it tried again, or with one line
saying another server holds the store.

**Start errors and start lines.** A start that fails names the flag and the path it is about, such
as TLS files that are not a PEM certificate and key, a `--store` that names a file, or a `--records`
folder that cannot be listed, and writes nothing on standard output; only a failure while serving
comes after the start lines. The start lines, on standard output, are written once the server
serves: `tensorquill-server listening on ADDR` for Flight, then, with `--http-listen`,
`tensorquill-server http on ADDR` and the read API's URL, and under SSH the tunnel command to run on
your own machine. A port given as 0 is shown as the port taken. Everything else the server says goes
to standard error.

**Standard output and standard error.** A line the server cannot write to standard output or
standard error, such as one into a closed pipe (`tensorquill-server ... | head -1`), is dropped and
the server goes on; a standard output that cannot be written is said once on standard error.
A pipe that is open and that nobody reads is not that:
once it is full, a write to it waits, and the server's work waits with it. Read both, or send them
to a file.

**What senders' connections may hold** (from Dec 2, 2026). A client that has no token is refused only once it
sends a request, so before that, and while a message is on its way, these limits are all that bound what a
connection holds:

- At most `--max-connections` Flight connections are open at once. At start the server raises its own soft limit on
  open descriptors to its hard limit (on macOS at most 10,240; with a soft limit of 256, 400 connections that sent
  nothing took every descriptor and a sender's put failed), and by default the cap is that limit less 256 kept back
  for the store, the catalog and the read API, at least 16 and at most 8,192: 8,192 on a Mac whose soft limit is the
  usual 256 (raised to 10,240, less 256 is 9,984) and on a Linux host whose hard limit is 524,288 or 1,048,576, 3,840
  under a limit of 4,096. The server says the cap, and the limit it comes from, on standard error at start;
  `--max-connections` sets another, above 8,192 too (taken down to the limit less what is kept back). Until Dec 4,
  2026 the most by default was 65,536. A rank of the SDK holds two connections, its stream and its
  heartbeat (64 ranks held 128), so the cap serves half as many ranks. One connection past it is closed as soon as
  it is accepted and its sender tries again at its backoff; the server says so at once, and then at most once a
  minute with how many it has closed since the start. Nothing else shows it: a rank none of whose connections is
  taken is in no status (`watchdog.json` does not name it until one is). On the sender's side (from Dec 4, 2026) a
  stream or a heartbeat closed there is said once on stderr, as a connection closed as soon as it was accepted, in
  words that name the cap and then the other usual cause, a proxy or tunnel whose server behind it is down, and kept
  as its `last_error` while it lasts; before, a heartbeat closed there failed with no word.
  (Earlier on Dec 2, 2026 the default was 1,024 whatever the limit, which closed connections at about 512 ranks;
  before that there was no cap.)
- A connection that has not started HTTP/2 (its preface and first frame) within `--handshake-seconds` (10) is
  closed; under TLS the TLS handshake has that long, and what follows it inside TLS is not timed.
- A connection has at most 100 streams (none was set before); a client with more
  long-lived streams on one connection waits for a place. HTTP/2's flow-control windows are fixed at 1 MiB, for a
  connection and for each stream (the adaptive window grew them to 16 MiB).
- A message of 16 KiB or more is read only once its whole length fits in one budget across every stream,
  `--receive-mib` (128, the size of the default quota). A message larger than the whole budget (possible only under a
  budget below 64 MiB, the largest message the server decodes; a larger one is refused) is read once all of the budget
  is free, as before, and
  holds the budget and the bytes beyond it while it is read; from Dec 4, 2026 the server says so on standard error
  once a stream, with the message's size and the budget. Past the budget a new message waits until one before it has
  been taken by its stream, and one that has waited 10 s is refused with `RESOURCE_EXHAUSTED`, which the SDK's sender
  retries from its offset as it retries a full quota. A stream that waits holds its connection's window, so on a
  connection of several streams the one holding the budget may finish only once the one waiting is refused; the
  SDK's sender has one stream a connection. 64 ranks streaming at once under a budget of 2 MiB were each
  acknowledged, none refused, and 64 senders of the SDK on 128 connections confirmed every file.

So messages being received hold at most the budget (or one message larger than it, read alone), plus, per connection,
its window and the first frame (16 KiB) of each stream's message waiting for the budget, plus what the server keeps of
each connection and stream. Measured with the debug binary on an Apple M1 Pro (Dec 2, 2026), each stream stopped 60 MiB
into a message of 63 MiB: 16 connections of one stream held 145 MB above the start (two messages read under the budget,
the others waiting), and 4 connections of 4 streams 128 MB once the streams waiting had been refused, where those 4
connections held 967 MB before; 1,000 connections of one stream held 882 MB, about 0.75 MB a connection; 50 connections
of 100 streams held 123 MB. So the cap is what bounds it, at about 0.75 MB a connection of one stream and up to about
2.5 MB one of 100 streams that each stop in a message (a whole cap of connections taken that way was not measured);
lower `--max-connections` to bound it lower. A client without the token, sending the
same to a server that has one, made it hold 2 MB. Only a client allowed to send (on loopback with no token, or one with
the token) can take the budget: one that declares messages and sends them slowly makes the others wait, and be refused
after 10 s, while it does. The quota of decoded rows (`--quota-mib`) is apart from it.

**Stopping with its parent.** `--exit-with-parent` (Unix) makes the server stop as at SIGTERM (its last flush
stored, every status saying it stopped, the store's lock freed) within about a second of the process that
started it ending: the server reads its parent's pid at start and again every 250 ms, and a change (it was
handed to init or a subreaper) is the stop. `--exit-with-parent=PID` names the parent it is to have: a server
whose parent is already another process when it starts (the supervisor ended in the moment before) stops at
once. `python -m tensorquill serve` gives it with its own pid, so a supervisor killed with SIGKILL at any moment
leaves no server running. No process is looked for by its pid. Elsewhere than on Unix the flag is refused at the
start.

## Following a records folder

`tensorquill-server --records DIR` reads a folder of the SDK's rank files (`<run_id>.rank<N>.jsonl`,
which the SDK writes to `tensorquill-out/` by default) and stores what a streaming sender would send
for them, so the training job needs no `endpoint=` and no `pyarrow`, and a machine that only views
needs no Python. The folder is never written into. It is listed every second, its own entries only
and not the folders below it, so a rank that starts later is taken up. A second writer's file
(`<run_id>.rank<N>.<pid>.jsonl`) is listed and not stored, and a rank of 100,000 or more, or a run
ID the server does not take as a folder name, is listed with the reason and not read. `--records`
has no Flight listener in this version and is refused with `--listen`: a job that streams live and a
folder read cannot feed one store. Give `--http-listen` to read what it stores through the read API.

**The gzip form.** A rank's file in the gzip form, `<run_id>.rank<N>.jsonl.gz` (the SDK's
`compress="gzip"`), is read a member at a time and gives the same lines, rows and counts as the
plain form. Its offset counts the file's own compressed bytes and is always at a member's start, and
the reader's progress counts those bytes too. A member not yet complete is no new line: the rank
waits on it, as on a last line with no newline. A member a killed job left cut is passed over as one
line skipped and counted (`lines_skipped`) once a complete member follows it; while nothing follows,
it is waited on and not counted. A member whose text would pass 256 MiB is never complete and is
read no further than that (the SDK writes members of at most 16 MiB). A server from before this form
does not take a `.jsonl.gz` file up.

**Two files of one rank.** When two files name one rank (both forms, or `r.rank07.jsonl` beside
`r.rank7.jsonl`), a server at its start reads the one named as the SDK writes it, the plain form
before the gzip one, and lists the other with the reason; the two are never merged. A file that
comes later beside the one a rank is already followed from is not read while the server runs,
whichever form it is: the followed file stays the rank's until the server stops, and the newcomer is
listed as not read, with the file that is read and, where a restart would read the other one, that
it is so until the server is restarted. If the followed file leaves the folder, nothing of the rank
is read until a restart, and the listing says so.

**The store.** Without `--store` the parts go to a store of the folder's own in your cache folder,
`$XDG_CACHE_HOME/tensorquill/stores/<folder name>-<key>`, or
`~/Library/Caches/tensorquill/stores/...` on macOS and `~/.cache/tensorquill/stores/...` elsewhere,
named on standard error at start. The key is 16 hex digits of the SHA-256 of the records folder's
real path, with the machine's name added when the cache folder is on a network filesystem or on one
whose type cannot be read, so two machines never share one; the store's `source.json` names the
records folder. With no home folder named, or a cache folder under the temporary folder or inside
the records folder, there is no default store and the start stops, naming `--store`. A store or a
`--catalog` inside the records folder is refused, and so is a records folder inside the store.

**Offsets.** Each records file is read from an offset kept in the store,
`folder/<records file name>.json` at its root, with the file's identity at that offset as the sender
keeps it in its own offset file. The offset moves only once the rows before it are stored, so a
restart resumes each file from its saved offset and stores no step twice. A file whose bytes before
the offset changed (deleted and written again, rewritten in place, cut shorter) is read again from
its start, the step watermark dropping what is already stored; a file rewritten in place is noticed
even on a filesystem that keeps whole-second times.

**Lines.** Each complete line is converted the way the Python sender converts it, so a folder read
and a file sent with `send_file` give the same store. A blank line is passed over. A line that is
not JSON, not an object, or of another run is skipped and counted (`lines_skipped`). A record whose
rank, attempt or step cannot be stored, a line naming another rank than its file's, and a line
longer than 64 MiB are left out and counted (`lines_left_out`); a value its column cannot hold
travels in `extra_json`. A last line with no newline waits until its newline is written. JSON is
read as Python reads it (`NaN` and `Infinity`, integers of up to 4,300 digits, a key given twice
keeping its first place and its last value), with these differences among others: a line nested more
than 100 levels deep is skipped and counted (900 until Dec 8, 2026), the depth past which the SDK's
JSON reader refuses a text (`jsontext.DEPTH_LIMIT`), and
on Python 3.10.0 to 3.10.6, which have no limit on an integer's digits, the sender sends a longer
integer that is skipped here. One thread converted 156 to 295 MB of lines a second on seven recorded
captures (release build, Apple M1 Pro under other load, Nov 28, 2026).

**When ingest refuses.** A line whose rows ingest itself refuses for their content is left out and
counted. Any other refusal (a busy or failing ingest, a store that does not answer) leaves nothing
out, however long it lasts: the rank waits, says so once on standard error, and tries one line again
after 1 s, doubling to 30 s, so once ingest takes rows again the rank is caught up within one wait
and the reading after it. While a rank waits, its beat file and its end are still read and handed
on, so the run's status shows it alive or ended; before any of its rows is taken, this holds when
the file's first line names their attempt, as it does for a file of one session; a file replaced,
cut or rewritten from its start meanwhile has its first line read again (a rewrite in place that
keeps the file's first 4 KiB and makes it no shorter is not seen).

**The first open.** Every rank's file is read from its start, the ranks side by side, converting on
at most half the cores the process may use. Once the files stop changing the folder costs little:
2,000 ranks whose files no longer changed used under 1% of a core after the first minute (release
build, Apple M1 Pro, Nov 28, 2026). With `--http-listen`, the read API's `/v1/status` shows the
reader's progress as `records`: its listings of the folder, its ranks and how many have caught up,
the bytes present, read and stored and the lines skipped and left out over every rank, the first 50
ranks behind (not caught up, or held up, with the bytes of each and what holds it up) with a count
of the rest, and the files listed and not read with why.

**Liveness and ends.** Beside each records file the SDK keeps a beat file
(`<run_id>.rank<N>.beat.json`), and at its close an end marker (`.end.json`) or a stop notice
(`.stop.json`); the SDK's README says what each holds ("Closed or stopped"). How the server reads
them is in "Rank states" above. On a folder on a network filesystem no rank's beat is judged.

## The read API

`--http-listen ADDR` serves a read-only JSON API over HTTP/1.1 beside Flight, from a store on local
disk. It listens on loopback only (127.0.0.0/8 or ::1) until reads have a token; from another
machine, reach it over an SSH tunnel, whose command the server prints when it runs under SSH.
`127.0.0.1:0` takes a free port. Requests must name an allowed host (`localhost`, `127.0.0.1`,
`[::1]`, and each `--allow-host NAME`, such as the name a proxy or a tunnel sends) and carry no
foreign `Origin`; every answer refuses to be framed, and none carries a CORS header. Every path
takes `GET` (and `HEAD`), but the judge's intake (below):

- `/healthz`, answered even past the connection cap: `503 store_unavailable` when the store does not
  answer, when its `store.json` is gone (moved, deleted or wiped), or, saying so, when the store has
  not been made yet (an ingest server makes it).
- `/v1/status`: the server's version, its protocol, the read API's number, the store's ID, the
  catalog's state, whether the judge's intake is on (`judge_intake`, below) and, on a server
  started with `--records`, the folder reader's progress (`records`, "The first open" above).
- `/v1/runs` (`project`, `state`, `limit` from 1 to 1,000, 100 by default, `page_token`),
  `/v1/runs/{run_id}`, `/v1/runs/{run_id}/ranks` (`limit` from 1 to 10,000, 1,000 by default,
  `page_token`) and `/v1/runs/{run_id}/incidents`, which lists the first incident of each kind on each
  rank (a rank's report, below, holds every incident).
- `/v1/runs/{run_id}/status` (the run's `watchdog.json`) and `/v1/runs/{run_id}/ranks/{rank}/report`
  (the rank's `incidents.json`).
- `/v1/runs/{run_id}/ranks/{rank}/series` (`kind`, `name`, `from_step`, `to_step`, `points` from 5
  to 10,000, 1,000 by default, `attempts`) and `/v1/runs/{run_id}/ranks/{rank}/rows` (`columns`,
  `from_step`, `to_step`, `page_size` from 1 to 10,000, 1,000 by default, `page_token`, `attempts`).
- `/v1/runs/{run_id}/ranks/{rank}/router` (`name`, the router, required; `from_step`, `to_step`, `points` from 5 to
  2,000, 500 by default): one router's tokens per expert over steps, below.

**What a read returns.** A series is read whole and returned as at most `points` points (the
buckets' lowest, highest and first non-finite values, with the first and last), `of` counting every
point in range; a logged scalar stored out of step order is sorted at 20 bytes a point, at most the
64 MiB budget for one read (about 3.3 million points), and refused past that with
`503 store_unavailable`. A page of rows is cut at `page_size` rows or 16 MiB and continues with
`page_token`; a row wider than 16 MiB is a page of its own. A page reads only the columns asked for,
a row group at a time, and reserves about what it will hold: each part it reads is sized from its
footer, and in the cases measured a page held at most 1.4 times what it reserved on parts the
server wrote, and 1.6 times on a part written by pyarrow. A
dictionary-encoded column is sized as stored, and a row group of rows of very unequal widths by its
average row; either can hold many times what it reserves. A run's status and a rank's report are
sent as the store holds them, compact, a piece at a time, whatever their size: one replaced by
rename is always one whole version; one rewritten in place while it is checked is
`503 store_unavailable`; and one rewritten in place while it is sent can end the connection short,
or rarely join two versions.

**Series of the records' own fields.** Beside the numbers that have a column of their own, a series' `kind` takes
`attention` (`name` `<module>.entropy_share` or `<module>.max_logit`: from a probe's `probe_json`, the mean of the
heads' finite shares or the largest finite logit, as the judge reads them, on probe steps only), `memory` and `gpu`
(`name` a number of the `system` reading's `cuda` or `nvml` part in `system_json`, such as `allocated` or
`sm_clock_mhz`, on the last step of each flush; a list such as `throttle` gives no point) and `token_entropy`
(`name` a router: its mean token entropy over the step, which has no column and is read from `extra_json`; a row
whose `extra_json` does not name it is passed over unparsed).

**A router's counts.** `.../router` reads the typed `moe_counts` column (a router's list of int64 counts, expert 1
first) in the resolved view of attempts (`attempts` is not taken). The steps from the first stored in range to the
last are cut into columns of `width` whole steps, as few as fit in `points` and in 32,768 cells (columns times
experts: 64 experts take at most 512 columns). Each column gives `first`, `last` and `steps` (the steps read in it),
each expert's `tokens` over them, and `low` and `high`: the lowest and the highest share of one step's tokens the
expert took there, to six significant digits (a share above 0 never reads 0). A mean alone would hide an expert
starved on one step of a wide column, or one that took most tokens on one step; the lowest and the highest keep that
step. A step whose counts are all 0 routed no token: it is counted in `no_tokens` and gives no share (`low` and
`high` are null when no step of the column routed one). A column with no step of the router is null, never zeros. The
number of experts is the length of the first counts read; a step whose list has another length, or holds a null or a
negative count, is counted in `left_out` (with `first_left_out`) and not drawn, and a count past int64, which
travels in `extra_json`, is not read. A router the rank never counted gives `experts: null` and no columns; one of
more than 4,096 experts is `422 too_many_experts`. On one rank of 65,000 steps of 12 routers of 64 experts each
(65 parts of 1,000 rows, 40 MB; release build, Apple M1 Pro, Dec 3, 2026), one router over the whole run took 0.19 s
and gave 0.86 MB for 500 columns, and 1,000 of its steps took 0.015 s; a `token_entropy` series of the same rank took
0.33 s, against 0.007 s for `grad_norm`, as each step's `extra_json` is parsed. A debug build took 5 to 10 s and 3.2 s.

**Memory.** Every read but a summary (a listing, a run, its ranks, its incidents) reserves its
estimate from a 64 MiB budget before it decodes: at most half of the budget from a shared part, and
the rest from an overdraft beside it, so a read wider than the budget leaves the others the shared
half. That half is all the others have: while two reads that each take a half (a 16 MiB page does)
are being built, the shared part is full and a smaller read waits for a share. It is `503 busy` only
when none comes back within its 2 s wait, as when the two pages are built from a store whose every
read of their parts takes 2 s; on local disk a 16 MiB page is built in about a tenth of a second and
the wait ends served. A limit of 0.1.0, measured on local disk on Nov 29, 2026: four `page_size=10000`
pages asked at once over a rank of 7,500 one-row parts took 2.27 to 2.65 s, so a one-row page of
another run asked meanwhile was `503 busy` 3 times of 3; at 6,000 parts it was served. A rank of
thousands of one-row parts comes only from a flush every step. The read API holds at most the budget, the overdraft, 2.5 MiB for each of the
4 reads it runs at once and 1.8 MiB for each of its 128 connections: 304 MiB with no overdraft. The
process can stand above that, because the allocator keeps freed large blocks.

**Errors.** Anything the store holds that cannot be read is `503 store_unavailable`, never 500. A
listing leaves out a run it cannot read, and is `503 store_unavailable` when the store holds runs
and gives none of them; with the catalog on, a listing is what the catalog indexed, the runs it read
before or none.

**Busy, slow and gone clients.** One connection past the 128 is answered at once (`/healthz` as
health, any other request `503 busy`) and closed. A request that cannot have a read permit or its
share of the budget waits 2 s, and up to 8 s while other reads give shares back, and is then
`503 busy` with a `Retry-After`: the time the read it waits on needs at its client's pace, or, when
the shared part is what is full, the seconds waited. No client is cut for another's sake. A client
that takes nothing of an answer is closed with a reset 30 s after its kernel last took bytes of it
(on loopback with default buffers the kernel takes the first 1.2 to 2.6 MB at once, so 30 s after
the answer begins), and keeps its share until then, so clients that take a page's head and then
nothing keep the reads that need their shares `503 busy` for up to 30 s, while a small read can
still be answered. A client that read steadily with the default receive buffer at 4 KiB/s or more
kept its 16 MiB page for the 150 s measured (release build, macOS, Nov 29, 2026). A connection must
send a request's head within 10 s of starting it, and one idle for 5 s between requests is closed. A
report's or a status's first read, which checks it, holds a read permit, so while large ones are
checked other reads can be refused. Work for a request whose client has gone is not cancelled.

## The page

`--ui` serves a read-only web page from the read API's listener: `http://<ADDR>/`, printed after the start lines
(`tensorquill-server page on ...`), and by `python -m tensorquill serve --ui` once its judge runs. With no
`--http-listen` it turns on `127.0.0.1:50052`; with one it serves the page there; in every other way it is
`--http-listen`, so `--ui` alone is a viewer of the store. Without `--ui` every answer is as before.

The page leads with whether anything is wrong and then to the evidence. It has four views, each with an address of
its own (`#/runs`, `#/runs/<id>`, `#/runs/<id>/incidents/<key>`, `#/runs/<id>/ranks`, where `<key>` is the
percent-encoded incident identity key, `rank<N>:<kind>:<step>:<names>`, or `run:<kind>:<assessment>` for liveness
incidents, with `~` and the incident's collective, launch, source, group or violations after it where it has them, so
that two of the run's incidents at one step are told apart by their own fields, not by their place in the list):

- **Runs**: how many need a look, then one row a run (those with an incident first, then live ones, then the newest)
  with a small ribbon of its incidents, its counts by class, last step, ranks and when it last moved.
- **A run**: one sentence (the classes of its incidents and the first step, or how many kinds were checked over which
  steps and how many were not; never "healthy" alone), then the step ribbon: the run from its first stored step to
  its last, each incident a span in its class's row, the steps not judged yet an open outline, and a notch where a
  later attempt of a rank begins (a resume), which says on point and on tab its ranks and the steps of an earlier
  attempt it replaced. Then the incidents,
  earliest first, the ranks' and those only the run's status holds (its liveness incidents and the judge's
  cross-rank replica drift); what was checked, fired, checked and clear, and not checked with each reason; and the
  run's facts. A run no judge has reported on says that nothing on the page says whether it is healthy.
- **An incident**: its sentence (the report's, else its kind, steps, what it names and its ranks), the ribbon with
  its span emphasised, and below it on the same x extent the series that shows it, with its steps shaded, the
  report's baseline or threshold and the firing step marked. Selecting a range reads the series again for those
  steps. For `moe_imbalance`, `starved_experts` and `routing_entropy_collapse` a heatmap of the router's tokens per
  expert comes first, on the same x extent: one row an expert, each cell the step of its column farthest from an even
  share (blue fewer tokens, orange more, grey even; its own ends in each theme; a cell half an even share or less on
  one step and twice or more on another drawn split, fewer above, more below), the incident's steps bracketed above
  and below the rows, never over a cell, the experts the report names labelled, with a legend, the cell under the pointer in words and a text summary of the
  named experts' lowest and highest shares and of what is not drawn. Then the command that writes its rank to a Rerun
  recording (`python -m tensorquill <store>/runs/<run_id> --rank N --rerun ./<run_id>.rankN.rrd`, with a copy button),
  the scalars logged at its step, its fields and its raw record.
- **Ranks**: each rank's state as the status gives it, its last step against the furthest rank, its attempt, host
  and when it was last heard from.

A class is told by a shape as well as a colour (an invariant broken a square, an anomaly a triangle, an observation
a circle, checked and clear a check, not checked a hatch). The page reads again every 5 s while a run is live and its
tab shows. Light and dark themes follow the system, or the button in the top bar.

**How sure.** Beside an incident's class, in its row of a run and in its own view, a small label says how its
kind's rule has been proven, from the report's `proven`: "caught on a GPU run", "caught on CPU only" or "rule not yet
tried on a planted failure". An incident without the key (a report from an older judge, the status's liveness and
cross-rank incidents) or with a value the page does not know has no label; none is worked out from its kind.

**What it loads and how it is served.** Its files are `server/ui/`, compiled into the binary: `/` and `/ui/<name>`,
looked up by exact name, so any other path, `..` and percent escapes among them, is `404`. Every request for them
passes the `Host` and `Origin` checks of the read API, takes `GET` and `HEAD` only, and is answered with a
Content-Security-Policy that allows nothing but this server (`default-src 'self'`, no inline script or style,
`frame-ancestors 'none'`, `base-uri 'none'`, `form-action 'none'`), `X-Frame-Options: DENY`,
`X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-cache` with an `ETag`
(`304` when the browser holds the same file). The page asks for every file and every read relative to its own
address (`./v1/runs`), so it works under a proxy's path prefix; it loads nothing from the network: its one type
family (Recursive, SIL Open Font License, `ui/fonts/`) and its chart library (uPlot 1.6.32, MIT, `ui/vendor/`) are
served from the binary with their licences, 375 KB of files in all. Text from a run (an ID, a parameter's name, a
sentence) is put in the page as text only, never parsed as markup.

Its limits: it shows what the read API serves and no more. An incident whose kind has no series of the read API
(liveness, data and resume identities, collectives, the ranks' probe compare), or whose report names nothing to read
(no router, no attention module), says so. The heatmap draws one router: a `starved_experts` incident over several
draws the first it names and says how many it leaves to the record, and a router the report names only by its
layer's place (`layer-03`) is said to hold no counts. Where a row an expert would be under 2 screen pixels (past
about 180 experts, or 360 on a screen of two pixels a point), the rows are bands of experts in order, each cell the
band's lowest and highest share, and each expert the report names keeps a row of its own; the legend and the
summary say how many experts a band holds. What was checked is read from every rank's report, 16 ranks a page and two
reads at once beside the view's own: until every report is read the bar says from how many and the run is not
judged whole, and a report that could not be read is named and keeps it so (it is tried again after 10 s, three
times). A rank's report is read again when the run's summary says it changed; until a read answers with the report the
summary names, the report read before, of the same attempt, is shown and named with its own step, and the run is not
judged whole. A run's reader is let go when no view shows the run and its reads have ended. A rank's attempts are
found from pages of one row of `.../rows`, halving over the steps: one read for a rank of one attempt, about twenty
for one that resumed and two to four for a rank that resumed where another did; they are read again only when the
rank's attempt changes, so rows an earlier attempt stores after that are not seen until the page is loaded again,
and the incident view's ribbon shows no notch. The Rerun command records every stored step of the one rank, since
the command has no option for a range of steps, reads a store from a folder (`<store>` stands for it: the page does not know where the store is) and also
writes `<run_id>.evidence.json` where it runs. Checked in headless Chrome on macOS at 1280 and 390 pixels wide; the resumes, the reports read and the Rerun
command also in Playwright's builds of WebKit (27.2) and Firefox (159.0) on macOS (Dec 3, 2026, before the
last-known state was added: no error from the page, the notch reached with the keyboard); not in Safari itself, whose
WebDriver needs its remote automation setting turned on.

## The judge's intake

From 0.1.0's one-engine work the detectors run in Python, in a judge outside the server, and the
store keeps one writer, this server. The judge reads the stored parts, judges them, and hands the
server what it found over the read API's listener; the server stores and shows it as it did its own
detectors' report until they were taken out (Nov 30, 2026):

- `PUT /v1/judge/runs/{run_id}/ranks/{rank}/report`: a rank's report, one JSON object in the shape
  of `incidents.json` (`schema_version` 1, `source`, `run_id` and `rank` as in the path, `attempt`,
  `last_step`, `incidents`, `not_checked`, `kind_checks`). It is stored as the rank's `incidents.json`
  with `attempt_order` added, so the catalog, `GET .../report` and `/incidents` read it, and the run
  state in `watchdog.json` judges the rank by it. A report behind the rank's newest part is taken and
  reads behind; one before the report held (an earlier attempt, or a lower
  `last_step`) is `409`. Keys the intake does not read are kept as given: each incident of a judge's report
  carries `sentence`, the line `python -m tensorquill` prints for it (at most 1,000 characters), and `proven`,
  how its kind's rule has been proven (`"gpu"`, `"cpu"` or `"untested"`, from the SDK's `kind_support`), which
  `GET .../report` and `/incidents` serve as stored.
- `PUT /v1/judge/runs/{run_id}/cross-rank`: `{"duplicate_batches", "ranks_compared", "replica"}`,
  written into every status of the run. The run state counts, beside a `replica_drift` from observations,
  each incident under `replica.probe.incidents` (the activation compare's `replica_activation_mismatch`),
  and reads `degraded` for the `not_checked` entry under `replica.probe` (the compare asked for and not
  made: a GPU run, ranks whose buffers differed), as for a rank's report's.

Each answers `204` when taken, `400` naming the key that is wrong, `404` for a run or rank with no
stored part (or a run ID no run can have), `413` past 64 MiB and `503` when the store refuses the
write (nothing is then held). A report is `400` unless the whole of it is JSON every reader of the
server reads (serde_json's rules: valid UTF-8, no lone surrogate escape, no number a double does
not hold, nesting no deeper than 127). Python's `json.dumps` writes a lone surrogate as `\udc80` for a
string that holds one: such a report is refused, so the judge escapes or replaces lone surrogates
before it sends. A report ahead of the store (its attempt has no stored part for the rank, or it
stops after the last step stored for its attempt) is `409`, and nothing is held or written; one
whose `last_step` is null judged no step, and is taken and reads behind. A request whose head
and body have arrived is answered whatever the client then does with its sending side. A body whose
client ends its side inside it is `400` about 250 ms after that end (0.252 to 0.256 s measured); one of which nothing comes for 5 s, or that is not whole
within 60 s, is `408`; one still being read when the server stops is `503` at once. One body is handled at a time: another call waits 2 s for it, then
`503 busy`. The answer to each `PUT` closes its connection.
At a start, and when a run comes back, the reports stored before that are current, and the status's
cross-rank fields, are taken up again, so a run judged before a restart reads judged with no judge
running. "Current" here looks only at the report's attempt and last step, which must be those of the
rank's newest part.

**What a report costs.** A 64 MiB report of about 2.2 million one-line incidents (debug build, M1
Pro, Nov 30, 2026): the intake reads it as a stream and keeps the body and each incident's kind,
182 MiB of RSS at the most; with the status file on, each status pass copies every held report's
kinds (474 MiB at the most); and the catalog parses the stored report whole, as it does the
server's own until Nov 30, 2026, so with the defaults the process peaked at 994 to 1,097 MiB during the PUT and 1,486
to 2,451 MiB while the report was read back through `GET .../report` (five runs), and stayed at 1.0
to 1.8 GB after (macOS keeps freed blocks).

**Off by default.** The intake is on only when `TENSORQUILL_JUDGE_TOKEN` holds a token of at least
32 printable characters at the start, and then the server must ingest with `--http-listen` (it
stops at the start saying so; a viewer is refused). Every call
needs `Authorization: Bearer <token>` (`401` otherwise; compared in constant time, never logged)
besides the read API's host and origin rules. Without the token a `PUT` on either path is `404`
and nothing else changes: every other request, other paths under `/v1/judge` among them, is answered
as before, and so it is with the token for every path but the two. The judge is not part of this server.

## The catalog

The read API answers what it can from the catalog, a small SQLite index of the store on this
machine's own disk: `catalog-<store_id>-v2.sqlite3` in the state folder,
`$XDG_STATE_HOME/tensorquill/` or `~/.local/state/tensorquill/`. If that folder is on a network
filesystem (NFS, SMB, Lustre, GPFS, BeeGFS, Ceph, AFS, 9P, FUSE mounts and others), or its type
cannot be read, the file goes in `$TMPDIR/tensorquill-<uid>/` (`/tmp/tensorquill-<uid>/` without
`TMPDIR`) instead, a folder only you can read; if neither is on a local disk, the server runs
without the catalog and says so in one line at start. 9P counts as network on purpose: it is how a
container or a virtual machine often sees its host's folders. `--catalog PATH` names the file
yourself; a path under the store, on a network filesystem or one whose type cannot be read, in a
folder that does not exist, or that holds anything other than a TensorQuill catalog is refused and
the server does not start, and the file is left as it is. `--catalog off` turns it off, and the read
API then answers from the store with the same bodies. The catalog is only an index: deleting it
loses nothing, and the server rebuilds it from the store at the next start; while it is being built,
listings are answered from the store. After a clean stop the next server opens the catalog as the
last one left it and does not read the store again, so a store changed while no server ran is listed
as it was: a run whose folder was deleted is still listed (its own routes answer 404), a run folder
put there by hand is not listed (its own routes answer), and a copy of a store taken with its
`store.json` has the same store ID, so the same catalog file, and is listed as the store it was
copied from. Delete the catalog file, which the start line names, and the next start rebuilds it
from the store. A second server on the same machine and store runs with its catalog off (one file,
one server), and so do a viewer and a read-only server.

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option.
