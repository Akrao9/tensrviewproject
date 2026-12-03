# Unreleased: 0.1.0

What a user of the SDK or the server sees change since protocol 5 (Nov 24, 2026), newest first. Dates are those of the commits. [BREAKING.md](BREAKING.md) lists the changes that need something done.

## Server

- **Synced parts** (Dec 2, 2026). On a local store the server syncs every part, and the folder that holds it, to the disk before it acknowledges the rows; `--no-fsync` turns it off. It costs ingest speed: 64 ranks sent flat out went from about 50,000 to about 9,000 steps a second on an Apple M1 Pro SSD (server/README.md, "Durability on local disk").
- **Limits on what senders' connections hold** (Dec 2, 2026): `--max-connections` (by default the descriptor limit less 256, from 16 to 65,536), `--handshake-seconds` (10), `--max-streams-per-connection` (100) and `--receive-mib` (128).
- **Run IDs of more than 255 bytes** are refused with `INVALID_ARGUMENT` (Dec 2, 2026).
- **`--exit-with-parent`** (Nov 30, 2026, Unix): the server stops when the process that started it ends; `serve` passes it.
- **No detectors in the server** (Nov 30, 2026, protocol 6): its `detect` subcommand and `--thresholds` are gone, and each rank's report comes from the Python judge that `python -m tensorquill serve` runs beside it.
- **The folder route** (Nov 28 and 29, 2026): `tensorquill-server --records DIR` reads the SDK's records folder itself, plain or gzip, with no `endpoint=` and no pyarrow in the job; `python -m tensorquill serve --records DIR` does the same with the judge.
- **One ingest server a store** (Nov 28, 2026), held by a lock at a local store's root; a server given `--http-listen` alone serves the read API and writes nothing.
- **The read API and the catalog** (Nov 27, 2026): `--http-listen` serves a read-only JSON API on loopback.

## SDK

- **Two incident kinds, 35 in all; protocol 7** (Dec 1, 2026): `routing_entropy_collapse`, read with `init(token_entropy=True)`, off by default; and `replica_activation_mismatch`, from `replica_probe=True`, which raises only where every compared rank ran its probe on the CPU. A stall of a weight held in 16 bits is shown under `below_precision` and is no incident by default.
- **One engine** (Nov 30, 2026): the detectors run in Python only; `detectors=` and `--detectors` take `"python"`, the default, and refuse `"rust"` and `"auto"`. `python -m tensorquill serve` starts the server and judges its store.
- **The gzip records file** (Nov 29, 2026): `init(compress="gzip")` or `TENSORQUILL_COMPRESS=gzip`, compressed on the writer thread; every reader takes both forms.
- **The free-space reserve** (Nov 29, 2026): capture stops, and training goes on, when the records file's filesystem has less free space than `init(min_free_bytes=...)`, 1 GiB by default.
- **`routers="auto"`** (Nov 27, 2026): the routers of six Hugging Face MoE families found from a registry, opt-in.
