# Unreleased: 0.1.0

What a user of the SDK or the server sees change since protocol 5 (Nov 24, 2026), newest first. Dates are those of the commits. [BREAKING.md](BREAKING.md) lists the changes that need something done.

## Server

- **A router's tokens per expert, and series of the records' own fields** (Dec 3, 2026): the read API's `.../router?name=<router>` gives a router's tokens per expert over steps as columns that keep each expert's lowest and highest share of one step, and a series' `kind` takes `attention`, `memory`, `gpu` and `token_entropy`. The page draws the router as a heatmap for `moe_imbalance`, `starved_experts` and `routing_entropy_collapse`, and charts those series for the attention, memory, GPU and routing entropy kinds. [server/README.md](server/README.md), "The read API" and "The page".
- **The page** (Dec 3, 2026): `tensorquill-server --ui`, and `python -m tensorquill serve --ui`, serve a read-only page from the read API's listener on loopback (`127.0.0.1:50052` unless `--http-listen` names another): the runs of the store, a run's verdict with what was checked and what was not, each incident with its series, and each rank's state. Its files are compiled into the binary and it asks no other host for anything. What was checked is read from every rank's report, and the run is not judged whole until it is; a resume is a notch on the run's ribbon that names the steps it replaced; an incident shows the command that writes its rank to a Rerun recording. [server/README.md](server/README.md), "The page".

- **Synced parts** (Dec 2, 2026). On a local store the server syncs every part, and the folder that holds it, to the disk before it acknowledges the rows; `--no-fsync` turns it off. It costs ingest speed: 64 ranks sent flat out went from about 50,000 to about 9,000 steps a second on an Apple M1 Pro SSD (server/README.md, "Durability on local disk").
- **Limits on what senders' connections hold** (Dec 2, 2026): `--max-connections` (by default the descriptor limit less 256, from 16 to 65,536), `--handshake-seconds` (10), `--max-streams-per-connection` (100) and `--receive-mib` (128).
- **Run IDs of more than 255 bytes** are refused with `INVALID_ARGUMENT` (Dec 2, 2026).
- **`--exit-with-parent`** (Nov 30, 2026, Unix): the server stops when the process that started it ends; `serve` passes it.
- **No detectors in the server** (Nov 30, 2026, protocol 6): its `detect` subcommand and `--thresholds` are gone, and each rank's report comes from the Python judge that `python -m tensorquill serve` runs beside it.
- **The folder route** (Nov 28 and 29, 2026): `tensorquill-server --records DIR` reads the SDK's records folder itself, plain or gzip, with no `endpoint=` and no pyarrow in the job; `python -m tensorquill serve --records DIR` does the same with the judge.
- **One ingest server a store** (Nov 28, 2026), held by a lock at a local store's root; a server given `--http-listen` alone serves the read API and writes nothing.
- **The read API and the catalog** (Nov 28, 2026): `--http-listen` serves a read-only JSON API on loopback.

## SDK

- **`serve` gives its senders a token of their own** (Dec 4, 2026): `python -m tensorquill serve` starts its server with a fresh senders' token unless `TENSORQUILL_TOKEN` or `--token` is given, so a stream without it is refused on loopback too; it writes the token to `serve-<port>.token` in the state folder (mode 0600), says where in one line and removes it when it ends, and a sender given no token reads it for a loopback endpoint at each connection. The judge's token is a separate secret, unchanged. [BREAKING.md](BREAKING.md).
- **A refused run ID stops the sender** (Dec 4, 2026): the server's refusal of a stream's run ID (a character other than letters, digits, `-`, `_` and `.`, or more than 255 bytes) is said once and ends that sender, instead of being sent again at the backoff for the rest of the run; the local file keeps every line and `close()` returns False. Other failures are retried as before.
- **`close()` is no success over a refused batch** (Dec 4, 2026): `FlightSender.close()` and `flight.send_file` return False when the server refused a batch of that sender for good, which it does not store; the refusal is still said once, when it comes. [BREAKING.md](BREAKING.md).
- **A negative expert count refuses its router** (Dec 4, 2026), by name from that record on, as a router the capture cannot read: `not_checked` `router`, the MoE kinds `unavailable`, never judged and never read as zeros.
- **`--watch` never reads healthy over a record it could not read** (Dec 4, 2026): a later look that meets a record whose identity is not valid replaces the evidence file with one that says nothing from that record on is judged (`not_checked` `records`, every kind judged from the records `unavailable`, the run `degraded`), then ends with status 2 and the line a single look prints.
- **A rank whose capture stopped counts in `ranks_unknown`** (Dec 4, 2026), in the Python readers' run state as in the server's, beside the `capture_stopped` reason.
- **Capture off for one run** (Dec 3, 2026): `init(enabled=False)` or `TENSORQUILL_DISABLED=1` returns a session whose every method does nothing; no hook, file or thread. Turn it off on every rank of a job or on none.
- **The records path said at the start and the end** (Dec 3, 2026), on rank 0's standard error; `init(quiet=True)` or `TENSORQUILL_QUIET=1` turns the lines off. `python -m tensorquill <records folder>` reads the run written to last.
- **An unknown `TENSORQUILL_*` variable is warned about** once a process, with the closest known name (Dec 3, 2026).
- **A weight that changed with no gradient read is named** under `grads_not_read`, so `grad_spike` reads unavailable instead of checked (Dec 3, 2026). Where `.grad` is None and the parameter holds Megatron-LM's `main_grad`, the gradient norm is read from that; checked on the CPU with a stand-in, not on Megatron-LM.
- **Each incident of a judge's report carries `sentence`** (Dec 3, 2026), the line the command line prints for it, served unchanged by the read API; protocol 7 as before.
- **How sure, beside how bad** (Dec 3, 2026): each incident of a judge's report carries `proven`, how its kind's rule has been proven (`"gpu"`, `"cpu"` or `"untested"`, the table in `tensorquill.kind_support`); the command line prints it under each incident, the MCP server gives it beside the class, and the page shows it as a small label beside the incident's class. Protocol 7 as before.

- **Two incident kinds, 35 in all; protocol 7** (Dec 1, 2026): `routing_entropy_collapse`, read with `init(token_entropy=True)`, off by default; and `replica_activation_mismatch`, from `replica_probe=True`, which raises only where every compared rank ran its probe on the CPU. A stall of a weight held in 16 bits is shown under `below_precision` and is no incident by default.
- **One engine** (Nov 30, 2026): the detectors run in Python only; `detectors=` and `--detectors` take `"python"`, the default, and refuse `"rust"` and `"auto"`. `python -m tensorquill serve` starts the server and judges its store.
- **The gzip records file** (Nov 29, 2026): `init(compress="gzip")` or `TENSORQUILL_COMPRESS=gzip`, compressed on the writer thread; every reader takes both forms.
- **The free-space reserve** (Nov 29, 2026): capture stops, and training goes on, when the records file's filesystem has less free space than `init(min_free_bytes=...)`, 1 GiB by default.
- **`routers="auto"`** (Nov 27, 2026): the routers of six Hugging Face MoE families found from a registry, opt-in.
