# Fuzz targets of the server's decode

One `cargo fuzz` target, from the bytes a client sends up to the rows the server stores:

- `decode_put`: a `DoPut` stream's messages through `ingest::decode_put`, the decode the server's
  `run_stream` and `accept` do before anything is placed or kept.

It must give rows or an error and never panic. The ordinary suite runs a bounded, seeded version of it in
`../tests/decode/generated_input.rs`, with nothing added to the server's dependencies.

Until Nov 30, 2026 there were two targets: `decode_put` also judged the step rows with the server's own
detectors (`detect::judge`), and `detect_stream` gave any bytes to `tensorquill-server detect`'s reader.
The judging and `detect_stream` went with the detectors; the first runs of both targets are kept below as
they were measured, with them.

This folder is a package with its own workspace, so the server's `Cargo.toml` and `Cargo.lock` are
not touched by it. Running it needs `cargo-fuzz` and a nightly toolchain (`libfuzzer-sys` comes as a
crate). Its own lock file is not kept in git, and a fresh resolve takes the newest Arrow release its
requirement allows, which may be newer than the one the server's lock holds (60.2.0 since Dec 6, 2026); so
start it from the server's lock, and the decode under test is the one the server runs. From `server/`:

    cargo install cargo-fuzz
    rustup toolchain install nightly
    cp Cargo.lock fuzz/Cargo.lock
    cargo +nightly fuzz build
    cargo +nightly run --manifest-path fuzz/Cargo.toml --example seeds -- fuzz/corpus
    cargo +nightly fuzz run decode_put fuzz/corpus/decode_put -- -max_total_time=600 -timeout=30

`examples/seeds.rs` writes five seeds, each checked before it is written: four valid runs as the SDK
sends them (a small one of 4 steps in one batch, 30 steps in batches of 7, a resumed run of two
attempts, 40 steps with a gradient spike), and one that Arrow's reader refuses with an error (the small
run's batch with its body cut to half; Arrow 60.1.0 panicked on it). `-timeout=30` reports an input that runs over 30 seconds; libFuzzer's own
default is 1200 seconds, longer than a run of ten minutes. `corpus/`, `artifacts/`, `target/` and
`Cargo.lock` are left out of git (`.gitignore`).

Since Dec 6, 2026 the server runs Arrow 60.2.0 and has no guard around the decode (`src/decode_guard.rs`,
from wave AR's lane AR-4, is deleted). `arrow-ipc` 60.1.0 panicked on a record batch message whose header
names buffers its body does not hold (`AQ5-R1`) and on buffers longer than their values need (`AQ5-R2`);
60.2.0 answers the first with an error, which ends the live stream with `INVALID_ARGUMENT` naming a
malformed record batch, and decodes the second. So `decode_put` treats that status as an error like any
other, and any panic reaches libFuzzer's hook and stops the run.

On Dec 6, 2026, with the server's 60.2.0 lock and the guard gone, `decode_put` ran 488,637 times in 601
seconds on an Apple M1 Pro (nightly, cargo-fuzz 0.13.2) with no crash, timeout or artifact; and Arrow
Flight's own decoder, over 15,000 seeded mutated streams, panicked on 2,934 under 60.1.0 and on none under
60.2.0, nor on 120,000 more.

Both targets were first built and run on Nov 27, 2026 (lane AS-8 of wave AS), on an Apple M1 Pro
(8 cores, 16 GB, macOS 27.2) shared with other builds and tests, with rustc 1.102.0-nightly
(2026-11-25), cargo-fuzz 0.13.2 and libfuzzer-sys 0.4.13, in cargo-fuzz's default build (release with
debug assertions, AddressSanitizer), against Arrow 60.1.0. Each ran once for ten minutes, one after
the other, with one job, from the five seeds above:

| target | runs | runs a second | coverage (`cov`, `ft`) at the start | at the end | corpus at the end | peak memory |
|---|---|---|---|---|---|---|
| `decode_put` | 317,778 | 528 | 7,354, 13,301 | 13,670, 41,895 | 1,594 files, 71 MB | 653 MB |
| `detect_stream` | 463,806 | 771 | 6,239, 11,520 | 12,608, 37,700 | 1,781 files, 74 MB | 878 MB |

Neither run found a crash, a timeout (over 30 seconds) or an out-of-memory stop (libFuzzer's limit of
2048 MB); the slowest input took under a second. Both seeds Arrow 60.1.0 panicked on ran through the guard
of that time to an error, inside the fuzz build, without stopping the run. Ten minutes a target is a smoke run: coverage
was still rising at the end of both, and no input longer than the largest seed (65,662 and 65,160
bytes) was tried. It shows the harness works and the decode holds for this much input, not that
the decode is free of faults.
