# Breaking changes in 0.1.0

Against the development builds of protocol 5 (Nov 24, 2026). [CHANGELOG.unreleased.md](CHANGELOG.unreleased.md) has every change.

- **The SDK and the server must both be at protocol 7.** `python -m tensorquill serve` stops, with exit status 2, before it starts a binary that reports another number. Rebuild a server you built with `cargo build` after you upgrade the SDK.
- **The Rust detectors are gone.** `detectors="rust"` and `"auto"` raise `ValueError`, and `--detectors rust` and `--detectors auto` are refused. `tensorquill-server detect` and `--thresholds` are usage errors (exit 2). A server started on its own stores and serves but writes no report: every rank reads unknown until a judge reports, so start it with `python -m tensorquill serve`.
- **Capture stops below 1 GiB of free space.** Where an earlier SDK went on writing, capture now stops (training does not) when the records file's filesystem has less free space than `min_free_bytes`, 1 GiB by default; `min_free_bytes=None` or `0` turns the reserve off.
- **A stall of a 16-bit weight is no incident by default.** It is shown under `kind_checks.stalled_weights.below_precision`; `below_precision="incident"` (`--below-precision incident` on the command line) keeps the earlier behaviour.
- **A local store syncs every part to disk** before it acknowledges, which is slower; `--no-fsync` keeps the earlier behaviour.
- **Connections are capped.** By default at the server's descriptor limit less 256. A rank holds two (its stream and its heartbeat), and a connection past the cap is closed as it is accepted.
- **`FlightSender.close()` and `flight.send_file` return False after a batch refused for good.** The server does not hold that batch, so the file was not all stored; before, they returned True because the saved offset had moved past the refused bytes. The refusal is said once when it comes, as before.
- **Run IDs of more than 255 bytes** are refused by the server with `INVALID_ARGUMENT`.
- **`--records` cannot be given with `--listen`**, and a server given `--http-listen` without either refuses the flags only an ingest server reads.
