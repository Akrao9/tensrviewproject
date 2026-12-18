# tensorquill-server

The ingest server for TensorQuill (the `tensorquill` package), a debugger for PyTorch training runs.
It takes a run's readings over Arrow Flight, or reads the SDK's records folder itself, and writes
partitioned Parquet to local disk, S3 or GCS. It watches each rank's progress, takes each rank's
report from the Python judge, and serves what it stored over a read-only HTTP API and a web page.
`python -m tensorquill serve` starts it with the judge beside it.

```
pip install tensorquill
tensorquill-server --help
```

The program is no package of its own: the `tensorquill` wheel for each platform below carries it,
and pip puts it in the environment's scripts directory (`bin/` in a virtual environment):

| Platform | Wheel |
|---|---|
| Linux x86_64, glibc 2.17 or newer | `manylinux_2_17_x86_64` |
| Linux arm64, glibc 2.17 or newer | `manylinux_2_17_aarch64` |
| macOS arm64 | `macosx_11_0_arm64` |

On every other platform (Windows, Intel macOS, Alpine and other musl Linux) pip installs the
`py3-none-any` wheel, which holds the Python package alone: the install succeeds and there is no
`tensorquill-server` command. The package still reads records files with its own detectors;
`python -m tensorquill serve` needs the program and says how to build it from the source:
`cargo build --release` in the `server` directory, with `TENSORQUILL_SERVER_BIN` set to it.

**Protocol.** The `tensorquill` package and this program must speak the same protocol number
(`tensorquill-server protocol` prints it; 8 in this version). `python -m tensorquill serve` refuses
a program with another number and says to reinstall `tensorquill`. Streaming works only between equals: a
sender of another protocol is refused with `INVALID_ARGUMENT`, nothing of its batch is stored, and
the sender does not fall back to an older version.

**No detectors in the server.** The detectors run in Python only, in the judge that
`python -m tensorquill serve` runs beside this server: it reads the stored parts, judges each rank,
and hands the server each rank's report and the run's cross-rank object over the judge's intake
("The judge's intake"). A server started without the judge's token stores, watches liveness and
serves, and its run state reads every rank `unknown`, the reason saying that no judge has reported
for it and naming `python -m tensorquill serve`.

## The store

Each attempt's folder holds its training steps as Parquet parts (`part-*.parquet`) and its
scalar-only records as `scalars-*.parquet` objects of their own, which are never read as training
steps. Beside them, each rank's folder holds `incidents.json` (the rank's report from the judge) and
`attempts.json` (the order in which the job's attempts were first seen, which decides which attempt
owns the rank after a restart). The run's `watchdog.json` says whether each rank is making progress
("Rank states").

At the store root the server keeps `store.json`, which names the store with a random ID written
once, by the first server to find none. Every acknowledgement carries it, so a sender can tell a
store wiped and made again behind the same address from the one its saved offset belongs to. Do not
copy `store.json` from one store to another. The ID is written with a create that fails if the file
already exists. Local disk and GCS always support that, and so does S3 unless
`AWS_CONDITIONAL_PUT=disabled` is set; on a backend that cannot, the server refuses to start until
you put a `store.json` at the store root holding `{"store_id": "<32 lowercase hex digits>"}` (for
example from `openssl rand -hex 16`), once, or turn conditional writes back on.

Beside `store.json`, a local store's root holds `ingest.lock`, the lock of its one ingest server
("Starting the server"), and a store fed from a records folder holds `folder/`, the reader's
offsets, and in a default store `source.json`, which names the records folder ("Following a records
folder").

A run has at most 100,000 ranks. A stream, a batch or a heartbeat past that is refused with
`INVALID_ARGUMENT` and nothing of it is stored; the SDK checks the same limit before it streams. A
status names at most the lowest 1,000 ranks that never connected in `missing_ranks` and counts the
others in `missing_ranks_omitted`.

**Durability on local disk.** An acknowledgement follows the part that holds its rows. On a local
store the server syncs every object it writes, and the folder that holds it, to the disk before the
write returns. `--no-fsync` turns that off, which is faster and can lose acknowledged rows at a
power loss. S3 and GCS are not affected.

## The ledger

For each run, rank and attempt the server keeps a numbered record of what it stored and what it
found, `runs/<run_id>/rank=<r>/attempt=<a>/ledger/<n:020>.json`, `n` from 1. Each entry is created
once, never rewritten or deleted, and written before the acknowledgement of the rows it records. An
entry holds the files stored (`files`: each object's name, kind, first and last step or `seq`, rows
and bytes), the byte ranges of each source file received (`receipts`, by `source_id`), the
`findings`, and its `writer`. Most entries are a delta, holding only what they add; a checkpoint
(entry 1, and then at least one in 256 entries) holds the receipts whole, `totals` and `prev`, the
previous checkpoint. A batch that records nothing new writes no entry. The files the ledger names
are the truth about what an attempt holds.

A **finding** is a record the store does not hold as it was sent:

| Finding | Meaning |
|---|---|
| `conflict` | its key is stored with another hash, place or value |
| `gap` | not stored, though its place lies inside a range received |
| `late` | not stored, at or below the stored steps and outside every range received |
| `unproven` | it cannot be compared with what is stored, or a stored object cannot be read |
| `dropped` | a row of a batch that could not be stored, with the key it lacked |
| `refused` | a row of a batch refused for its rows, which its sender will not send again |

Every record of an acknowledgement is counted in its `verdicts` under `stored`, `replayed` or one
of the first five findings, with `ledger`, the entry written (null when none was). The SDK's README
says what a sender does with them.

Parts written by a sender of protocol 8 and by the folder route carry five more columns:
`record_sha256` (the SHA-256 of the record's line without its newline) and the record's place in
its file (`source_start`, `source_end`, `source_line`, `source_lines`). A replay is compared row by
row with the stored row, value by value. An attempt stored before the ledger is taken as it is: its
first entry lists its parts as `adopted`, with no check of their hashes.

Limits:

- A stored object that cannot be opened makes the rows compared with it `unproven`. It is held so
  until the server is started again or lets the run go.
- A part the ledger names that is deleted from the store is not stored again: a replay of its rows
  is told `gap`, and the sender's `close()` returns False. Nothing of the server's deletes a part.
- A ledger folder that cannot be listed when the server takes the rank up stops that rank until the
  server is started again; nothing is acknowledged meanwhile and no row is lost.
- Any other error of the store is `UNAVAILABLE`, and nothing is acknowledged on the strength of it.
- Comparing every replayed row costs CPU on a whole-file resend, and each part a batch meets is read
  whole.
- The ledger has not been run on S3 or GCS.

## Rank states

The run's `watchdog.json` says, for each rank, whether it is making progress:

| State | Meaning |
|---|---|
| `starting` | no batch stored and no training step shown yet |
| `active` | storing new steps |
| `paused` | it declared a phase other than `train` (from `session.phase`) and its heartbeats go on |
| `silent` | no new stored step for `--silent-seconds`, or its own longer threshold |
| `unresponsive` | its heartbeats stopped while its stream stayed open, as a frozen process's do |
| `reconnecting` | its stream dropped without ending, for up to `--silent-seconds` |
| `lost` | still gone after that |
| `finished` | it ended cleanly |
| `capture_stopped` | capture stopped while training went on: neither a hang nor finished |

**Pauses.** A paused rank reads `paused` up to `--pause-seconds`, or for as long as its work counter
moves. When the pause ends its silence clock starts again.

**Dropped streams.** A stream drops when its sender closes or resets its connection (a killed
process), and when the sender went away and closed nothing (a host cut off or powered off): the
server sends an HTTP/2 PING on a connection that has had nothing from its sender for
`--keepalive-seconds` (30 by default) and closes it when the PING is not answered within
`--keepalive-timeout-seconds` (20), so such a rank reads `reconnecting` about 50 s after the last
thing its sender sent. A quiet, paused or slow sender answers and keeps its stream.
`--keepalive-seconds 0` turns this off. A rank that was healthy at the drop has no severity for that
time; one that was already `silent` or `unresponsive` keeps its severity, and its entry says what it
was in `stopped_as`. A new step recovers the rank, and a newer attempt that takes the rank starts it
afresh. After a restart of the server every unfinished rank gets a fresh window.

**The end of a rank.** At its own close a sender sends the rank's end on an empty last batch. The
end counts once the stream has ended without error and its rows are stored, and the server writes
it in the rank's entry as `ended`. A closed end reads `finished`; a capture stopped reads
`capture_stopped` with its reason and step. A stream that closed cleanly with no end the server can
read is a dropped stream: `reconnecting` and then `lost`. `ended` is cleared when a stream of the
rank opens again or a newer attempt owns the rank, and is kept over a restart.

**A rank read from a records folder.** With `--records` a rank has no stream: its liveness is its
beat file, judged by this server's own clock. Once no beat has been seen for three of the file's
intervals, and at least 30 s, the rank reads `reconnecting`, and `lost` after `--silent-seconds`. A
killed job therefore reads `lost`, never `finished`. The end marker and the stop notice beside the
records file give the rank's end as a stream's end does. A rank with no beat file, or one the server
cannot read, and every rank of a folder on a network filesystem, has a liveness the server does not
judge: it reads `finished` or `capture_stopped` when the folder says so and `active` otherwise.
Until it ends, its entry says `liveness: "not_checked"` with `liveness_reason`, and the run state
is `degraded` with the reason `liveness_not_checked`.

**Runs let go of.** A run that is finished or abandoned is let go of from the server's memory an
hour after its last status is written; its files stay. News brings the run back with every rank it
named: new rows, a stream, a heartbeat, a withdrawn end marker or a new session's beat file. A run
that comes back reads `run_state` `unknown` until the judge reports on it again, unless the judge's
intake is on: then its current stored reports are taken up again.

**Refused batches.** A batch refused because its key column is missing or of another type is
counted in the rank's `refused_batches` and `refused_batch_keys`. The same bytes sent again are not
counted again for the 16 places a rank remembers; past them the count can be over, never under.

## Starting the server

**Which server ingests.** A server given `--listen`, one given `--records`, and one given neither
`--listen` nor `--http-listen` (the bare `tensorquill-server --store S`, on 127.0.0.1:50051) ingest.
A server given `--http-listen` without `--listen` or `--records` is a viewer: it serves the read API
from the store, binds no Flight port, takes no ingest lock and never writes to the store. A viewer
refuses at start the flags only an ingest server reads, and its catalog is off.

**One ingest server a store.** An ingest server takes an advisory lock on `ingest.lock` at a local
store's root and holds it for its life; a server killed by SIGKILL leaves no lock held. A server
started on a store whose lock another server holds waits up to 10 s for it, so a restart with the
same flags becomes the ingest server while the old process stops. If the lock is still held then,
the server serves the read API read-only when given `--http-listen`, and otherwise stops with one
line saying another server holds the store. A server whose `ingest.lock` is removed or replaced
exits with code 1 within about 12 s; the rows not stored stay with their senders and in the records
files.

The lock is not enforced, and the server says so once at start, on an S3 or GCS store, on a
filesystem without locks, and across machines on a network filesystem. Run only one ingest server
on such a store.

A write to a local store goes into a staging file beside the object (`<object name>#<n>`) and is
renamed into place. A server killed in the middle of one leaves the staging file, which nothing
lists or reads; the next ingest server removes them at start and says how many.

**Ports.** A port in use stops the server at once with one line that names it and the flag that
takes a free port (`127.0.0.1:0`), before anything of the store is made or touched. One port given
to both `--listen` and `--http-listen` is refused at the start.

**Start lines.** A start that fails names the flag and the path it is about and writes nothing on
standard output. The start lines, on standard output, are written once the server serves:
`tensorquill-server listening on ADDR` for Flight, then, with `--http-listen`,
`tensorquill-server http on ADDR` and the read API's URL, and under SSH the tunnel command to run on
your own machine. A port given as 0 is shown as the port taken. Everything else goes to standard
error. Read both streams or send them to a file: a pipe that is open and that nobody reads fills,
and the server's work waits with it.

**What senders' connections may hold.**

- At most `--max-connections` Flight connections are open at once. The server raises its soft limit
  on open descriptors to its hard limit at start and says the cap on standard error. A rank of the
  SDK holds two connections, its stream and its heartbeat, so the cap serves half as many ranks.
  One connection past it is closed as soon as it is accepted and its sender tries again at its
  backoff.
- A connection that has not started HTTP/2 within `--handshake-seconds` (10) is closed.
- A connection has at most 100 streams.
- A message of 16 KiB or more is read only once its whole length fits in one budget across every
  stream, `--receive-mib` (128). Past the budget a new message waits, and one that has waited 10 s
  is refused with `RESOURCE_EXHAUSTED`, which the SDK's sender retries from its offset.

The quota of decoded rows (`--quota-mib`) is apart from that budget.

**Stopping with its parent.** `--exit-with-parent` (Unix) makes the server stop as at SIGTERM (its
last flush stored, every status saying it stopped, the store's lock freed) within about a second of
the process that started it ending. `python -m tensorquill serve` gives it with its own pid, so a
supervisor killed with SIGKILL leaves no server running.

## Following a records folder

`tensorquill-server --records DIR` reads a folder of the SDK's rank files
(`<run_id>.rank<N>.jsonl`, which the SDK writes to `tensorquill-out/` by default) and stores what a
streaming sender would send for them, so the training job needs no `endpoint=`, and a machine that
only views needs no Python. The folder is never written into. It is listed every second, so a rank
that starts later is taken up. `--records` has no Flight listener and is refused with `--listen`: a
job that streams live and a folder read cannot feed one store. Give `--http-listen` to read what it
stores through the read API.

**The gzip form.** A rank's file in the gzip form, `<run_id>.rank<N>.jsonl.gz` (the SDK's
`compress="gzip"`), is read a member at a time and gives the same lines, rows and counts as the
plain form. A member not yet complete is waited on, as a last line with no newline is.

**Two files of one rank.** When two files name one rank, the server reads the one named as the SDK
writes it, the plain form before the gzip one, and lists the other with the reason; the two are
never merged. The followed file stays the rank's until the server stops.

**The store.** Without `--store` the parts go to a store of the folder's own in your cache folder,
`$XDG_CACHE_HOME/tensorquill/stores/<folder name>-<key>`, or
`~/Library/Caches/tensorquill/stores/...` on macOS and `~/.cache/tensorquill/stores/...` elsewhere,
named on standard error at start. The store's `source.json` names the records folder. A store or a
`--catalog` inside the records folder is refused, and so is a records folder inside the store.

**Offsets.** Each records file is read from an offset kept in the store,
`folder/<records file name>.json`. The offset moves only once the rows before it are stored, so a
restart resumes each file from its saved offset and stores no step twice. A file whose bytes before
the offset changed (deleted and written again, rewritten in place, cut shorter) is read again from
its start.

**Lines.** Each complete line is converted the way the Python sender converts it, so a folder read
and a file sent with `send_file` give the same store. A line that is not JSON, not an object, or of
another run is skipped and counted (`lines_skipped`). A record whose rank, attempt or step cannot be
stored, a line naming another rank than its file's, and a line longer than 64 MiB are left out and
counted (`lines_left_out`). A last line with no newline waits until its newline is written.

**When ingest refuses.** A line whose rows ingest refuses for their content is left out and
counted. Any other refusal (a busy or failing ingest, a store that does not answer) leaves nothing
out, however long it lasts: the rank waits, says so once on standard error, and tries again after
1 s, doubling to 30 s.

**Progress.** With `--http-listen`, the read API's `/v1/status` shows the reader's progress as
`records`: its ranks and how many have caught up, the bytes present, read and stored, the lines
skipped and left out, the first 50 ranks behind, and the files listed and not read with why.

**Liveness and ends.** Beside each records file the SDK keeps a beat file
(`<run_id>.rank<N>.beat.json`), and at its close an end marker (`.end.json`) or a stop notice
(`.stop.json`). How the server reads them is in "Rank states" above.

## The read API

`--http-listen ADDR` serves a read-only JSON API over HTTP/1.1 beside Flight, from a store on local
disk. It listens on loopback only (127.0.0.0/8 or ::1); from another machine, reach it over an SSH
tunnel, whose command the server prints when it runs under SSH. `127.0.0.1:0` takes a free port.
Requests must name an allowed host (`localhost`, `127.0.0.1`, `[::1]`, and each `--allow-host NAME`,
such as the name a proxy or a tunnel sends) and carry no foreign `Origin`; every answer refuses to
be framed, and none carries a CORS header. Every path takes `GET` (and `HEAD`), but the judge's
intake:

| Path | Returns |
|---|---|
| `/healthz` | health; `503 store_unavailable` when the store does not answer or its `store.json` is gone |
| `/v1/status` | the server's version, its protocol, the store's ID, the catalog's state, whether the judge's intake is on, and with `--records` the folder reader's progress |
| `/v1/runs` | the runs (`project`, `state`, `limit` from 1 to 1,000, `page_token`) |
| `/v1/runs/{run_id}` | one run |
| `/v1/runs/{run_id}/ranks` | its ranks (`limit` from 1 to 10,000, `page_token`) |
| `/v1/runs/{run_id}/incidents` | the first incident of each kind on each rank |
| `/v1/runs/{run_id}/status` | the run's `watchdog.json` |
| `/v1/runs/{run_id}/ranks/{rank}/report` | the rank's `incidents.json`, which holds every incident |
| `/v1/runs/{run_id}/ranks/{rank}/series` | one series (`kind`, `name`, `from_step`, `to_step`, `points` from 5 to 10,000, `attempts`) |
| `/v1/runs/{run_id}/ranks/{rank}/rows` | stored rows (`columns`, `from_step`, `to_step`, `page_size` from 1 to 10,000, `page_token`, `attempts`) |
| `/v1/runs/{run_id}/ranks/{rank}/router` | one router's tokens per expert over steps (`name`, required; `from_step`, `to_step`, `points` from 5 to 2,000) |

**What a read returns.** A series is read whole and returned as at most `points` points (the
buckets' lowest, highest and first non-finite values, with the first and last), `of` counting every
point in range. A page of rows is cut at `page_size` rows or 16 MiB and continues with
`page_token`; it reads only the columns asked for. A run's status and a rank's report are sent as
the store holds them.

**Series of the records' own fields.** Beside the numbers that have a column of their own, a
series' `kind` takes `attention` (`name` `<module>.entropy_share` or `<module>.max_logit`, on probe
steps only), `memory` and `gpu` (`name` a number of the `system` reading's `cuda` or `nvml` part,
such as `allocated`) and `token_entropy` (`name` a router: its mean token entropy over the step).

**A router's counts.** `.../router` cuts the steps in range into columns of whole steps, as few as
fit in `points`. Each column gives each expert's `tokens` and `low` and `high`, the lowest and the
highest share of one step's tokens the expert took there, so an expert starved on one step of a wide
column still shows. A step whose counts are all 0 is counted in `no_tokens` and gives no share. A
column with no step of the router is null, never zeros. A router of more than 4,096 experts is
`422 too_many_experts`.

**Memory and busy answers.** Every read but a summary reserves its estimate from a 64 MiB budget
before it decodes. A request that cannot have a read permit or its share of the budget waits, and is
then `503 busy` with a `Retry-After`. The API serves at most 128 connections; one more is answered
`503 busy` at once (`/healthz` as health) and closed. A client that takes nothing of an answer for
30 s is closed. A connection must send a request's head within 10 s of starting it, and one idle for
5 s between requests is closed.

**Errors.** Anything the store holds that cannot be read is `503 store_unavailable`, never 500. A
listing leaves out a run it cannot read.

## The page

`--ui` serves a read-only web page from the read API's listener: `http://<ADDR>/`, printed after the
start lines, and by `python -m tensorquill serve --ui` once its judge runs. With no `--http-listen`
it turns on `127.0.0.1:50052`. `--ui` alone is a viewer of the store.

The page leads with whether anything is wrong and then to the evidence. It has four views, each
with an address of its own:

- **Runs** (`#/runs`): how many need a look, then one row a run (those with an incident first, then
  live ones, then the newest) with a small ribbon of its incidents, its counts by class, last step,
  ranks and when it last moved.
- **A run** (`#/runs/<id>`): one sentence (the classes of its incidents and the first step, or how
  many kinds were checked over which steps and how many were not; never "healthy" alone), then the
  step ribbon, the incidents earliest first, what was checked, fired, clear and not checked with
  each reason, and the run's facts. A run no judge has reported on says that nothing on the page
  says whether it is healthy.
- **An incident** (`#/runs/<id>/incidents/<key>`): its sentence, the ribbon with its span
  emphasised, and below it the series that shows it, with its steps shaded and the report's baseline
  or threshold marked. For `moe_imbalance`, `starved_experts` and `routing_entropy_collapse` a
  heatmap of the router's tokens per expert comes first. Then the command that writes its rank to a
  Rerun recording, the scalars logged at its step, its fields and its raw record.
- **Ranks** (`#/runs/<id>/ranks`): each rank's state, its last step against the furthest rank, its
  attempt, host and when it was last heard from.

A class is told by a shape as well as a colour. The page reads again every 5 s while a run is live
and its tab shows. Light and dark themes follow the system, or the button in the top bar.

**How sure.** Beside an incident's class a small label says how its kind's rule has been proven,
from the report's `proven`: "caught on a GPU run", "caught on CPU only" or "rule not yet tried on a
planted failure".

**What it loads.** Its files are compiled into the binary and served at `/` and `/ui/<name>`. Every
request passes the `Host` and `Origin` checks of the read API and is answered with a
Content-Security-Policy that allows nothing but this server. The page asks for every file and every
read relative to its own address, so it works under a proxy's path prefix, and it loads nothing
from the network: its type family (Recursive, SIL Open Font License) and its chart library (uPlot,
MIT) are served from the binary with their licences. Text from a run is put in the page as text
only, never parsed as markup.

**Limits.** The page shows what the read API serves and no more. An incident whose kind has no
series of the read API (liveness, data and resume identities, collectives, the ranks' probe
compare) says so. The heatmap draws one router. Until every rank's report is read, the page says
from how many it reads and the run is not judged whole. Checked in headless Chrome, and in
Playwright's builds of WebKit and Firefox, on macOS; not in Safari itself.

## The judge's intake

The detectors run in Python, in a judge outside the server, and the store keeps one writer, this
server. The judge reads the stored parts, judges them, and hands the server what it found over the
read API's listener:

- `PUT /v1/judge/runs/{run_id}/ranks/{rank}/report`: a rank's report, one JSON object in the shape
  of `incidents.json` (`schema_version` 1, `source`, `run_id` and `rank` as in the path, `attempt`,
  `last_step`, `incidents`, `not_checked`, `kind_checks`). It is stored as the rank's
  `incidents.json`, so the catalog, `GET .../report` and `/incidents` read it, and the run state in
  `watchdog.json` judges the rank by it. Keys the intake does not read are kept as given.
- `PUT /v1/judge/runs/{run_id}/cross-rank`: `{"duplicate_batches", "ranks_compared", "replica"}`,
  written into every status of the run.

Each answers `204` when taken, `400` naming the key that is wrong, `404` for a run or rank with no
stored part, `409` for a report before the one held or ahead of the store, `413` past 64 MiB and
`503` when the store refuses the write. A report must be JSON every reader of the server reads
(valid UTF-8, no lone surrogate escape, no number a double does not hold, nesting no deeper than
127). One body is handled at a time: another call waits 2 s for it, then `503 busy`.

At a start, and when a run comes back, the stored reports that are current are taken up again, so a
run judged before a restart reads judged with no judge running.

**Off by default.** The intake is on only when `TENSORQUILL_JUDGE_TOKEN` holds a token of at least
32 printable characters at the start, and then the server must ingest with `--http-listen`. Every
call needs `Authorization: Bearer <token>` (`401` otherwise; compared in constant time, never
logged) besides the read API's host and origin rules. Without the token a `PUT` on either path is
`404` and nothing else changes.

## The catalog

The read API answers what it can from the catalog, a small SQLite index of the store on this
machine's own disk: `catalog-<store_id>-v2.sqlite3` in the state folder,
`$XDG_STATE_HOME/tensorquill/` or `~/.local/state/tensorquill/`. If that folder is on a network
filesystem, the file goes in `$TMPDIR/tensorquill-<uid>/` instead; if neither is on a local disk,
the server runs without the catalog and says so in one line at start. `--catalog PATH` names the
file yourself, and `--catalog off` turns it off: the read API then answers from the store with the
same bodies.

The catalog is only an index: deleting it loses nothing, and the server rebuilds it from the store
at the next start. After a clean stop the next server opens the catalog as the last one left it and
does not read the store again, so a store changed by hand while no server ran is listed as it was.
Delete the catalog file, which the start line names, and the next start rebuilds it.

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option.
