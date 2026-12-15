# How the repository came to be as it is

`CLAUDE.md` at the root holds what is true now. This page holds the dated record that stood in it until Dec 13, 2026: when each part changed, what it replaced, and the numbers as they stood on each date. The paragraphs are as they were written there, grouped by the part of the code they are about. How each part works now is in `docs/ARCHITECTURE.md`. Read the section for a part before changing its protocol, its stored layout or its CI jobs. A later change is recorded in `CHANGELOG.unreleased.md`, `BREAKING.md` or a decision record under `docs/adr/`, not here.

## The detectors: two engines until Nov 30, 2026

- The server runs no detector of its own since Nov 30, 2026 (the Rust detectors were retired; `two-engines-9cf4507` is the last tip that had them).
- There is no Rust twin since Nov 30, 2026, and the `detectors=` argument that once chose between them is gone since Dec 6, 2026 (`server_detect.py` and `tensorquill-server detect` went with the Rust detectors).
- A few shared case files are frozen as written at `334f3c9` because their generator ran the Rust detectors (`wave_al`, `wave_af`); their generators say so.
- `server/fuzz/` held a second target, `detect_stream`, which went with the Rust detectors; `decode_put` is the one left.
- The contract pages (`*_CONTRACT.md`) are history, not part of the tests, since Dec 4, 2026: they are kept in `planning/contracts/` (the repository ignores `/*_CONTRACT.md`), no test reads one, and a rule change does not touch a page. Source comments that cite a page and section are left as written.

## The protocol number

`PROTOCOL` in `sdk/src/tensorquill/judge.py` and in `server/src/main.rs` is the number of the seam between the SDK and the server (the intake, the store's layout as the judge reads it, the status's keys).

- It was 6 from Nov 30, 2026, when the Rust detectors went.
- It was 7 from Dec 1, 2026 (35 incident kinds: `routing_entropy_collapse` and `replica_activation_mismatch` joined, both judged in Python only), and stayed 7 when each incident of a report gained `sentence` and `proven` on Dec 4 (the intake keeps keys it does not read).
- It is 8 since Dec 5, 2026 (the upload proof: batch metadata version 3 with each record's hash and place, the ledger under each attempt, seven verdict counts in the acknowledgement; a sender of this SDK is refused by an older server and does not fall back).

The two numbers go up together; `serve` refuses a binary that reports another number.

## The table of how each kind has been proven

`proven` comes from `sdk/src/tensorquill/kind_support.py`, a table of how each kind's rule has been proven, each row quoting the repository line it rests on.

- Dec 4, 2026: 8 gpu, 7 cpu, 20 untested, of 35 kinds. An edit to a quoted README or run-sheet line failed `test_kind_support.py`.
- Dec 8, 2026: 36 kinds, 21 of them untested, when `loss_mask_empty` joined.
- Dec 10, 2026: whether a cited line is still in its file as written is no longer checked (the docstring of `test_every_row_but_an_untested_one_cites_files_that_exist_and_says_what_it_rests_on` says so); the cited files must still exist.
- Dec 13, 2026: 39 kinds, 27 gpu, 7 cpu and 5 untested, after the validation runs of Dec 12 and 13 recorded in the GPU run sheet (out of the repository since Dec 14, 2026; `sdk/README.md` holds the lines `kind_support` quotes from it).

## Flight, ingest and the ledger

- Since Dec 4, 2026 `serve` on loopback makes a senders' token (`TENSORQUILL_TOKEN`) and hands it over in a mode-0600 file (`flight.serve_token_path`), which a sender reads only for an exact loopback endpoint.
- Since Dec 5, 2026 (protocol 8) every record sent is stored or proven an identical replay (`ingest/proving.rs`, `ledger.rs`): each row carries its line's SHA-256 and its place in the file, each attempt has a numbered create-only ledger under `ledger/` (files, receipts, findings), written before the acknowledgement, and the acknowledgement carries seven verdict counts kept per stream (stored, replayed, conflict, gap, late, unproven, dropped).
- Since Dec 6, 2026 there is one row layout (the typed columns) and one batch metadata version, 3 (the upload proof): the server refuses protocol 4's JSON-text columns (`layers_json`, `moe_stats_json`) and metadata versions 1 and 2, and every sender, the folder reader included, sends version 3. A store may still hold protocol 4 parts written before that date.

## The capture path

- A run ID holds at most 171 bytes of UTF-8 (`manifest.RUN_ID_MAX_BYTES`) since Dec 4, 2026.
- A negative expert count in a record refuses its router the same way in every reader (`evidence.routers_refused`) since Dec 4, 2026.

## The page

- Since Dec 4, 2026 the server also serves a read-only page (`--ui`, and `python -m tensorquill serve --ui`): plain HTML, CSS and JavaScript under `server/ui/`, compiled into the binary by `server/src/page.rs`, with no build step.
- Its dark theme is black with neutral greys since Dec 4, 2026; `server/tests/page/style.test.mjs` holds the contrast of every state.

## The division of the large modules, Dec 7, 2026

The large files were divided by moving code only; each old module still gives every name it gave, so imports did not change. `CLAUDE.md` ("Module layout since Dec 7, 2026") says where each concern lives now. On that date `evidence.py` was divided into 20 `evidence_*.py` modules, `flight.py` into nine `flight_*.py` modules, and the page's logic into 16 modules under `server/ui/js/logic/`.

Run after the division: `examples/gpu_check.py --auto-routers` and both pinned-flush lines passed on a GPU at `8786e96c` (Dec 7, 2026; RTX PRO 6000 Blackwell, PyTorch 2.11.0; the GPU run sheet, section 1).

## CI

- Since Nov 29, 2026 the server side runs as three kinds of job: `server-binary` builds the debug binary once as an artifact, `server-rust` runs the Rust tests under cargo-nextest (`server/.config/nextest.toml`) with the doctests and both clippy builds, and `server` runs the whole SDK suite against that binary in four shards, each failing on a skip for want of the binary or pyarrow; the extras job runs in two shards, and `shards-check` fails unless the shards together hold every test id exactly once.
- Since Dec 4, 2026 a `changes` job decides what runs: a push to `main` or to a `gate/` branch always counts as code; a change of documents only (a pull request or a run started by hand) runs the `docs` job alone; code runs a short matrix and every other job, and the full cells run nightly and with `full=true`.
- Since Dec 4, 2026 each matrix cell runs in three shards of 45 minutes each, and `shards-check` holds every cell's shards to every test exactly once. The `server` shards set up Node for the page's tests. `server-wheels.yml` also checks an installed SDK and server wheel together (`pair`).
- Since Dec 10, 2026 the last job, "Gate for main", passes only when every job that ran passed, and branch protection on `main` requires that check on the exact commit.
- Since Dec 11, 2026 a tip is pushed to `gate/<sha>`, which starts CI (GitHub does not count the check of a run started by hand, so `gh workflow run` on a gate branch does not unlock `main`), and `main` is moved fast-forward to the commit that passed.

## The Python floor and the package's requirements, Dec 11, 2026 (`e54170f8`)

The SDK's Python floor is 3.11 (the short matrix's floor cell is 3.11 with PyTorch 2.6, the full matrix has eleven cells, `tomllib` is allowed and the tomli steps are gone); the package required nothing, with `torch` and `server` as extras (`python sdk/packaging/requirements.py dev torch rerun flight`), until Dec 14, 2026, when `tensorquill-server` and pyarrow became its requirements and the `server` extra went; `import tensorquill` does not import torch (the capture names, `scan` included, are bound on first use through `__getattr__` in `__init__.py`, or at the import in a process that has already imported torch, so that torch's compiler is never first imported inside `init`; a new one is added to `_LAZY`, `__all__` and the `TYPE_CHECKING` block together: `tests/test_import_without_torch.py`); `preflight.py` holds `scan()`, the run manifest holds `role` and `hardware`, each rank's evidence holds `compute_at_risk` (not in the judge's report), and `experiments/overhead/run.py` is the overhead benchmark (its real run needs a GPU).

## Tests and conventions

- Tests are grouped by the behaviour they hold, in files named for it, since Nov 29, 2026.
- Code comments were banned from Dec 10 to Dec 14, 2026, by a count for each file that could only go down (`tools/comments.py` and `tools/comment_baseline.json`, both removed with the test that held them). Comments are allowed since, and nothing counts them.
