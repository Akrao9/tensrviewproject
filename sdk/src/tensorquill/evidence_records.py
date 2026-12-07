"""Reading records and writing evidence files: a records file or a store's parts read whole (`load_records`,
`read_jsonl`, `_parquet_parts`, `_read_part`) or followed as it grows (`_Tail`), the refusals of a file that
cannot be read, a resumed job's attempts put in order (`resolve_attempts`, `attempt_order_report`), the
scalar-only rows set apart (`set_apart_scalars`, `scalar_series`), the store's folders (`rank_number`,
`_rank_folder`, `_newest_part`), and the evidence file written (`json_safe`, `write_evidence`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. It imports none of the other evidence modules. It must not import
`evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import secrets
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import manifest as _manifest
from .jsontext import loads as _json_loads
from .identity import (
    MalformedRecordError, check as check_identity, in_file, in_list, in_part, is_scalar_record, plainly_valid,
)
from .sink import (
    MEMBER_MOST_BYTES, _inflate, beside_records, is_gzip_records, is_records_path, read_members, records_lines,
)
from .evidence_system import _number as _finite


def _newest_stamp(records: Iterable[Mapping[str, Any]]) -> float | None:
    """The latest `ts` of `records` that is a finite number (`_finite`), or None: the time of the
    last recorded step that a Flight Recorder dump is compared with. A bool, text and an integer too
    large for a float are no time (wave AO)."""
    stamps = [stamp for stamp in (_finite(r.get("ts")) for r in records) if stamp is not None]
    return max(stamps) if stamps else None


def load_records(
    source: str | Path | Iterable[Mapping[str, Any]],
    *,
    rank: int | None = None,
    all_attempts: bool = False,
    scalars: bool = False,
) -> list[dict[str, Any]]:
    """Read captured step records.

    `source` is a `.jsonl` file from `tensorquill.init` (or its gzip form, `.jsonl.gz`, read by
    `sink.read_records`: a gzip member cut short is one line that is not JSON, as a torn line is), a
    directory of the Parquet parts
    `tensorquill-server` wrote (a run's `runs/<run_id>` directory, or a `rank=<rank>`
    directory inside it), one `.parquet` part, or an iterable of dicts. Reading Parquet
    needs `pyarrow` (`pip install pyarrow`) and gives the same dicts as the
    `.jsonl` file the parts were streamed from.

    A line of a `.jsonl` file that is not a JSON object (one torn by a killed process, a last line
    still being written) is left out, and the records after it are read, as `read_jsonl` reads the
    file; `read_jsonl` also says how many lines were left out. Until Dec 2, 2026 such a line raised
    `ValueError` here.

    `rank` keeps one rank's records. When a job resumed from an earlier checkpoint under
    the same run ID, the records the later attempt replaced are left out (see
    `resolve_attempts`); `all_attempts=True` returns everything that was written.

    Every record read is checked first, whatever its rank (`identity.check`): a record whose
    `schema_version`, `rank`, `attempt` or `step` is not valid raises `MalformedRecordError`,
    which names the field, the value, and the file and line, the part and row, or the place in
    the list (WAVE_AF_CONTRACT.md, section 1). Nothing is judged from such an input.

    Scalar-only records (`identity.is_scalar_record`, written by `session.log(..., step=...)`: WAVE_AL_CONTRACT.md
    section 4) are set apart here, after that check: by default they are left out, so the records
    returned are the training records alone, as before them. `scalars=True` keeps them, in their
    place among the training records, for a reader of series (`scalar_series`); a store's
    `scalars-*` objects are then read beside its parts. Either way the attempts are resolved with
    the training records' cutoffs (`resolve_attempts`).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            # One rank at a time: a run of many ranks never has to fit in memory at once.
            records = [
                r for part in _parquet_parts(path, rank, scalars=scalars) for r in _checked_part(part)
                if rank is None or r.get("rank", 0) == rank
            ]
        elif path.suffix == ".parquet":
            records = _checked_part(path)
        else:
            records, _ = read_jsonl(path)  # a line that is not a JSON object is left out, as it reads them
    else:
        records = []
        for index, item in enumerate(source):
            check_identity(item, in_list(index))
            records.append(dict(item))
    if rank is not None:
        records = [r for r in records if r.get("rank", 0) == rank]
    if not scalars:
        records = [r for r in records if not is_scalar_record(r)]
    return records if all_attempts else resolve_attempts(records)


def attempts_first_seen(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, Any], list[Any]]:
    """Each rank's attempts in the order they first appear in `records`, oldest first, by
    `(run_id, rank)`: the order `resolve_attempts` reads from the records themselves, in the shape
    its `order` takes. Give the whole stream, training and scalar-only records together and before
    any is resolved away: a rollback can leave out an older attempt's first records, and the
    scalar-only records alone can show a newer attempt first (BUG-20)."""
    order: dict[tuple[str, Any], dict[Any, None]] = {}
    for record in records:
        order.setdefault((_run_of(record), record.get("rank", 0)), {}).setdefault(record.get("attempt", 0))
    return {key: list(attempts) for key, attempts in order.items()}


def scalar_points_in_order(
    scalar_only: Iterable[Mapping[str, Any]], *, order: Mapping[tuple[str, Any], Iterable[Any]] | None = None
) -> list[Mapping[str, Any]]:
    """Scalar-only records in the order their points stand at one step, the last standing: by
    attempt, the later attempt last, then by `seq` (Q6 a: the highest `seq` wins). `seq` counts per
    session, so it orders the records of one attempt only; a later attempt's point stands over an
    earlier one's at the same step, as its training records do.

    "Later" is the order the attempts first appear in the whole record stream (WAVE_AL_CONTRACT.md,
    lane AL-4′'s decision 2), which `order` gives as `resolve_attempts` takes it: each rank's
    attempts oldest first by `(run_id, rank)` (`attempts_first_seen` of every record read, or
    `attempt_order_across` for a rank's several files). An attempt `order` does not list keeps its
    place of first appearance among these records, after those it lists. Without `order` the
    records' own first appearance is taken, as before: it is the stream's only when no training
    record came between them, so a caller that has the stream should give its order (BUG-20)."""
    listed = list(scalar_only)
    places: dict[tuple[str, Any], dict[Any, int]] = {}
    for key, attempts in (order or {}).items():
        known = places.setdefault(key, {})
        for attempt in attempts:
            known.setdefault(attempt, len(known))
    for record in listed:
        known = places.setdefault((run_of(record), record.get("rank", 0)), {})
        known.setdefault(record.get("attempt", 0), len(known))
    return sorted(listed, key=lambda r: (places[(run_of(r), r.get("rank", 0))][r.get("attempt", 0)], int(r["seq"])))


def merged_scalar_points(
    training: Iterable[Mapping[str, Any]], scalar_only: Iterable[Mapping[str, Any]],
    *, order: Mapping[tuple[str, Any], Iterable[Any]] | None = None,
) -> dict[str, dict[int, Any]]:
    """Each logged scalar's points, `{name: {step: value}}`, the steps ascending: the training
    records' `scalars` values and the scalar-only records' points, by step (WAVE_AL_CONTRACT.md
    section 4.6). At one step a scalar-only record's value stands over the training records' and,
    among scalar-only records, the later attempt's, then the highest `seq` (`scalar_points_in_order`,
    which `order` is given to; Q6 a). Of training records of one step, the later stands. A step no
    training record has is a point of its own; no record, step or sample is made. Values are as
    recorded (a non-finite one as the sink's string); `None` is no value. Names come in the order
    they first appear, the training records' first."""
    points: dict[str, dict[int, Any]] = {}
    for record in sorted(training, key=lambda r: int(r["step"])):
        logged = record.get("scalars")
        if isinstance(logged, Mapping):
            for name, value in logged.items():
                if value is not None:
                    points.setdefault(str(name), {})[int(record["step"])] = value
    for record in scalar_points_in_order(scalar_only, order=order):
        logged = record.get("scalars")
        if isinstance(logged, Mapping):
            for name, value in logged.items():
                if value is not None:
                    points.setdefault(str(name), {})[int(record["step"])] = value
    return {name: dict(sorted(at.items())) for name, at in points.items()}


def scalar_series(
    source: str | Path | Iterable[Mapping[str, Any]],
    *,
    rank: int | None = None,
    all_attempts: bool = False,
) -> dict[str, list[list[Any]]]:
    """Each logged scalar's series of one rank, `{name: [[step, value], ...]}` in step order: the
    training records' values and the scalar-only records' points, merged by step
    (`merged_scalar_points`). `source` is what `load_records` reads, and the attempts are resolved
    as it resolves them (with the training records' cutoffs), or not with `all_attempts`.

    Records of several ranks with no `rank` given raise `ValueError`, as `build_evidence` refuses
    them, and so do records of several run IDs (`check_one_run`).

    At one step, of two attempts' scalar-only points the later attempt's stands, "later" as the
    attempts first appear in every record read, before any is resolved away (`attempts_first_seen`)."""
    every = load_records(source, rank=rank, all_attempts=True, scalars=True)
    order = attempts_first_seen(every)
    records = every if all_attempts else resolve_attempts(every)
    ranks = sorted({int(r.get("rank", 0)) for r in records})
    if len(ranks) > 1:
        raise ValueError(f"these records come from ranks {ranks}; pass rank= to read one of them")
    check_one_run(records)
    training, scalar_only = set_apart_scalars(records)
    return {name: [[step, value] for step, value in at.items()]
            for name, at in merged_scalar_points(training, scalar_only, order=order).items()}


def set_apart_scalars(records: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The training records and the scalar-only records of `records` (`identity.is_scalar_record`),
    each in the order given (WAVE_AL_CONTRACT.md section 4.6). No engine is given a scalar-only
    record: none of the kinds judges one (D12), and none is a step."""
    training: list[dict[str, Any]] = []
    scalar_only: list[dict[str, Any]] = []
    for record in records:
        (scalar_only if is_scalar_record(record) else training).append(record)  # type: ignore[arg-type]
    return training, scalar_only


def read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Every record of a `.jsonl` capture, and how many lines were left out because they are not
    a JSON object: a line torn by a killed process, which a restarted writer then appends after
    (the writer keeps the fragment on a line of its own, lane U4), or a last line still being
    written. The records after such a line are read (lane U7, Nov 19, 2026: a plain read raised
    on it and gave no evidence at all). A whole last line with no newline is read, as before. A
    `.jsonl.gz` file is read by `sink.read_records`: each gzip member cut short (by a killed write) is
    one line left out here, and a last member not complete is one too, as a torn last line is."""
    records: list[dict[str, Any]] = []
    left_out = 0
    for number, record in _jsonl_lines(path):
        if record is not None:
            # A whole record whose identity is not valid refuses the file (section 1): it is not a
            # torn line, which is left out and counted.
            check_identity(record, in_file(path, number))
            records.append(record)
        else:
            left_out += 1
    return records, left_out


def _jsonl_lines(path: str | Path) -> Iterable[tuple[int, dict[str, Any] | None]]:
    """Each line of a `.jsonl` capture that is not blank, with its number in the file from 1: the record, or None for
    a line that is not a JSON object. Read a line at a time (`sink.records_lines`), never the file whole, and numbered
    as `bytes.splitlines` numbers the whole text (`sink.read_records`), which ends a line at `\\n`, `\\r\\n` and a lone
    `\\r`: a piece that does not end in `\\n` is held until one does, so `\\r\\n` is never split in two."""
    number = 0
    for piece in _whole_pieces(records_lines(path)):
        # The line's own end is taken off, as `splitlines` takes it: `json.loads` reads UTF-16 and UTF-32 from a line's
        # bytes, and one byte of line end after such a line would make it no JSON at all.
        for line in piece.splitlines() if b"\r" in piece else (piece[:-1] if piece.endswith(b"\n") else piece,):
            number += 1
            if not line.strip():
                continue
            try:
                record = _json_loads(line)
            except ValueError:
                record = None
            yield number, record if isinstance(record, dict) else None


def _whole_pieces(pieces: Iterable[bytes]) -> Iterable[bytes]:
    """`pieces` joined so that each ends in `\\n` (the last may not): a piece that does not is held and given with the
    next, so a line, and `\\r\\n`, is never split in two."""
    held = b""
    for piece in pieces:
        if not piece.endswith(b"\n"):
            held += piece
            continue
        if held:
            piece, held = held + piece, b""
        yield piece
    if held:
        yield held


def records_refusal(path: str | Path) -> str | None:
    """Why the readers that read a `.jsonl` capture whole (`read_jsonl`: `compare`, `python -m tensorquill <file>`)
    refuse it: the text of the `MalformedRecordError` its first record whose identity is not valid raises there, the
    same words, file and line; None when every record is valid or the file cannot be read. It reads a line at a time,
    keeps no record and stops at the first such record. `runs` and the MCP `list_runs` call it for a file in which
    they saw such a record."""
    try:
        for number, record in _jsonl_lines(path):
            if record is not None and not plainly_valid(record):
                check_identity(record, in_file(path, number))
    except MalformedRecordError as error:
        return str(error)
    except (OSError, ValueError):
        return None
    return None


def _load_counted(source: Any, rank: int | None, *, checked: bool = False,
                  scalars: bool = False) -> tuple[list[dict[str, Any]], int]:
    """`load_records(source, rank=rank, all_attempts=True, scalars=scalars)`, with a `.jsonl` file
    read by `read_jsonl`: its records and the lines left out (0 for any other source).

    Records whose identity was checked already are copied and not checked again: `read_jsonl`'s,
    checked with their file and line, and with `checked` the records handed in, which a watcher's
    `_Tail` checked as it read them (each once; at 10,000 records a second check at every look was
    about 40 ms of a 0.5 s update, wave AF-W)."""
    if isinstance(source, (str, Path)) and not Path(source).is_dir() and Path(source).suffix not in (".parquet",):
        records, left_out = read_jsonl(source)
        return _copies(records, rank, scalars=scalars), left_out
    if checked and not isinstance(source, (str, Path)):
        return _copies(source, rank, scalars=scalars), 0
    return load_records(source, rank=rank, all_attempts=True, scalars=scalars), 0


def _copies(records: Iterable[Mapping[str, Any]], rank: int | None, *, scalars: bool = False) -> list[dict[str, Any]]:
    """What `load_records(records, rank=rank, all_attempts=True, scalars=scalars)` gives for records
    already checked."""
    return [dict(item) for item in records
            if (rank is None or item.get("rank", 0) == rank) and (scalars or not is_scalar_record(item))]


def lines_left_out_line(evidence: Mapping[str, Any]) -> str | None:
    """One line on the capture's lines that were not whole records, or None."""
    left_out = evidence.get("lines_left_out")
    if not isinstance(left_out, int) or isinstance(left_out, bool) or left_out <= 0:
        return None
    return (f"Lines left out: {left_out} line{'s' if left_out != 1 else ''} of the capture"
            f" {'are' if left_out != 1 else 'is'} not a whole JSON record (torn by a killed process, or still being"
            " written) and were skipped; the steps after them are read.")


def resolve_attempts(
    records: list[dict[str, Any]], *, order: Mapping[tuple[str, Any], list[Any]] | None = None
) -> list[dict[str, Any]]:
    """Leave out the records a later attempt replaced.

    Each `tensorquill.init` stamps its records with `attempt`, its start time. A job that
    resumes from the checkpoint at step S writes step S and onwards again as a new
    attempt; from then on, what earlier attempts of that rank recorded at step S or later
    is history that training rolled back, including steps the new attempt has not reached
    yet. Records without `attempt` (written before it existed) count as attempt 0. The
    order of the remaining records is unchanged.

    "Later" is the order in which a rank's attempts first appear in `records`, not their
    numbers (contract 1, signed off Nov 19, 2026): an attempt number is an identity, and a
    replacement on a host whose clock is behind has a lower one. A local file is appended
    across attempts, so its order is arrival order; a store's parts are read in the rank's
    stored attempt order (`attempts.json`, else by number: `_parquet_parts`). `order` gives a
    rank's attempts oldest first by `(run_id, rank)` where the records alone cannot, as for a
    rank's several files (`resolve_attempts_across`); an attempt it does not list keeps its
    place of first appearance after those it does.

    An attempt is of one run: a later attempt of another run ID never rolls back this one's
    records (lane U7, Nov 19, 2026). A record with no `run_id` is of no named run (`_run_of`).

    Scalar-only records (`identity.is_scalar_record`) are resolved with the training records'
    cutoffs (WAVE_AL_CONTRACT.md section 4.6): one is left out where a later attempt's first
    training step is at or below its step, as a training record of its attempt there would be.
    Their own steps cut nothing, so an attempt whose first line is a baseline at step 0 rolls back
    only from its first training step, and an attempt holding scalar-only records alone rolls
    back nothing. Such an attempt still takes its place in the order of first appearance.
    """
    first_step: dict[tuple[str, Any, int], int] = {}
    appeared_keys: dict[tuple[str, Any, int], None] = {}  # every attempt, in the order it first appears
    for record in records:
        key = (_run_of(record), record.get("rank", 0), record.get("attempt", 0))
        appeared_keys.setdefault(key)
        if is_scalar_record(record):
            continue
        step = int(record["step"])
        if key not in first_step or step < first_step[key]:
            first_step[key] = step
    if len({(run, rank) for run, rank, _ in appeared_keys}) == len(appeared_keys):
        return records  # one attempt per rank of each run: nothing was replaced
    cutoff: dict[tuple[str, Any, int], float] = {}
    for run, rank in {(run, rank) for run, rank, _ in appeared_keys}:
        cut = math.inf
        # `appeared_keys` holds a rank's attempts in the order they first appear.
        appeared = [a for n, r, a in appeared_keys if (n, r) == (run, rank)]
        given = [a for a in (order or {}).get((run, rank), ()) if a in appeared]
        for attempt in reversed(given + [a for a in appeared if a not in given]):
            cutoff[(run, rank, attempt)] = cut
            cut = min(cut, first_step.get((run, rank, attempt), math.inf))
    return [
        record for record in records
        if int(record["step"]) < cutoff[(_run_of(record), record.get("rank", 0), record.get("attempt", 0))]
    ]


def superseded_rows(records: Iterable[Mapping[str, Any]]) -> int:
    """How many records belong to an attempt that is not the newest seen so far, in the order
    given: a late row of a superseded attempt (contract 1, a reader with only the local file).
    They are kept and judged by the rollback as before, and do not move the run's last step."""
    return _Superseded().feed(records).late


class _Superseded:
    """`superseded_rows`'s state, fed records in the order they were written."""

    __slots__ = ("newest", "places", "late")

    def __init__(self) -> None:
        self.newest: dict[tuple[str, Any], int] = {}
        self.places: dict[tuple[str, Any], dict[Any, int]] = {}
        self.late = 0

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_Superseded":
        newest, places = self.newest, self.places
        for record in records:
            key = (_run_of(record), record.get("rank", 0))
            known = places.setdefault(key, {})
            place = known.setdefault(record.get("attempt", 0), len(known))
            if place < newest.get(key, -1):
                self.late += 1
            newest[key] = max(newest.get(key, -1), place)
        return self


def attempt_order_report(
    files: Iterable[Iterable[Mapping[str, Any]]], names: Iterable[str] | None = None
) -> dict[tuple[str, Any], dict[str, Any]]:
    """How the attempts of each rank are ordered when its records are in several local files
    (contract 1, "One run and rank in more than one local file", as the author amended it,
    Nov 19, 2026), by `(run_id, rank)`: `order` (oldest first), `attempt_order` and, when it
    applies, `reason` and `by_number`.

    1. In each file an attempt's place is its first appearance there, and any two attempts in
       one file keep that file's order.
    2. An attempt is placed once every attempt any file puts before it is placed.
    3. Among attempts ready at once, the earliest first-record `ts` goes first (an attempt held
       by several files counts its earliest finite first `ts`); the lower attempt number decides
       when a candidate has no finite `ts`, or two share the earliest. Those pairs are named in
       `by_number`, each with why (`"no ts"` or `"same ts"`).
    4. Files that disagree (one puts A before B, another B before A, directly or through other
       attempts) give numeric order, `attempt_order: "numeric"`, and a `reason` naming the
       attempts and the files (`names`, else "file 1", "file 2", ...).
    5. Otherwise `attempt_order: "first_seen"`. The order the files are given in never decides.
    """
    listed = [list(records) for records in files]
    labels = list(names) if names is not None else [f"file {n}" for n in range(1, len(listed) + 1)]
    firsts: dict[tuple[str, Any], dict[Any, float | None]] = {}
    edges: dict[tuple[str, Any], dict[Any, dict[Any, set[str]]]] = {}  # earlier -> later -> files
    for label, records in zip(labels, listed):
        places: dict[tuple[str, Any], list[Any]] = {}
        for record in records:
            key, attempt = (_run_of(record), record.get("rank", 0)), record.get("attempt", 0)
            here = places.setdefault(key, [])
            if attempt in here:
                continue
            here.append(attempt)  # its first record in this file
            ts, stamps = _finite(record.get("ts")), firsts.setdefault(key, {})
            if attempt not in stamps:
                stamps[attempt] = ts
            elif ts is not None and (stamps[attempt] is None or ts < stamps[attempt]):  # type: ignore[operator]
                stamps[attempt] = ts  # the earliest finite first `ts` among the files
        for key, here in places.items():
            later_of = edges.setdefault(key, {})
            for at, earlier in enumerate(here):
                for later in here[at + 1:]:
                    later_of.setdefault(earlier, {}).setdefault(later, set()).add(label)

    def number(attempt: Any) -> int:
        return _whole_attempt(attempt) or 0

    out: dict[tuple[str, Any], dict[str, Any]] = {}
    for key, stamps in firsts.items():
        later_of = edges.get(key, {})
        clash = sorted(
            ((a, b) for a, laters in later_of.items() for b in laters if a in later_of.get(b, {})), key=str
        )
        waiting = {a: sum(a in laters for laters in later_of.values()) for a in stamps}
        order: list[Any] = []
        by_number: list[dict[str, Any]] = []
        while waiting and not clash:
            ready = [a for a, n in waiting.items() if n == 0]
            if not ready:  # a disagreement through other attempts
                clash = sorted(((a, b) for a in waiting for b in later_of.get(a, {}) if b in waiting), key=str)
                break
            if len(ready) == 1:
                pick = ready[0]
            elif any(stamps[a] is None for a in ready):
                pick = min(ready, key=number)
                by_number += [{"attempts": [pick, other], "why": "no ts"} for other in ready if other != pick]
            else:
                earliest = min(stamps[a] for a in ready)  # type: ignore[type-var]
                tied = [a for a in ready if stamps[a] == earliest]
                pick = min(tied, key=number)
                by_number += [{"attempts": [pick, other], "why": "same ts"} for other in tied if other != pick]
            order.append(pick)
            del waiting[pick]
            for later in later_of.get(pick, {}):
                if later in waiting:
                    waiting[later] -= 1
        if clash:
            attempts = sorted({a for pair in clash for a in pair}, key=number)
            named = sorted({f for a, b in clash for f in later_of[a][b]} | {f for a, b in clash for f in later_of.get(b, {}).get(a, ())})
            out[key] = {
                "order": sorted(stamps, key=number), "attempt_order": "numeric",
                "reason": f"the files disagree on the order of attempts {', '.join(map(str, attempts))}"
                          f" ({', '.join(named)}): ordered by number",
            }
        else:
            out[key] = {"order": order, "attempt_order": "first_seen", **({"by_number": by_number} if by_number else {})}
    return out


def attempt_order_across(
    files: Iterable[Iterable[Mapping[str, Any]]], names: Iterable[str] | None = None
) -> dict[tuple[str, Any], list[Any]]:
    """Each rank's attempts oldest first when its records are in several local files: the
    `order` of `attempt_order_report`."""
    return {key: info["order"] for key, info in attempt_order_report(files, names).items()}


def in_attempt_order(
    records: Iterable[Mapping[str, Any]], order: Mapping[tuple[str, Any], list[Any]]
) -> list[dict[str, Any]]:
    """`records` with each rank's attempts in `order` (oldest first, by `(run_id, rank)`): a
    stable sort, so the records of one attempt keep their order. An attempt `order` does not
    list keeps its place of first appearance after those it lists. Every reader that takes
    first appearance as the order (`resolve_attempts`, the detectors, the stream to the Rust
    detectors) then reads `order`."""
    listed = list(records)
    places: dict[tuple[str, Any], dict[Any, int]] = {}
    for key, attempts in order.items():
        places[key] = {attempt: at for at, attempt in enumerate(attempts)}
    for record in listed:
        known = places.setdefault((_run_of(record), record.get("rank", 0)), {})
        known.setdefault(record.get("attempt", 0), len(known))
    return sorted(listed, key=lambda r: places[(_run_of(r), r.get("rank", 0))][r.get("attempt", 0)])  # type: ignore[return-value]


def resolve_attempts_across(files: Iterable[Iterable[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """`resolve_attempts` over a rank's several files, with the attempts in `attempt_order_across`
    order: the records of every file with those a later attempt replaced left out, each rank's
    attempts in that order (`in_attempt_order`) and one attempt's records in the order the files
    give them. The order the files are given in never decides (contract 1): a reader that takes
    the later record at a step, or first appearance as the attempts' order (`scalar_points_in_order`),
    reads the later attempt last (BUG-21)."""
    listed = [list(records) for records in files]
    order = attempt_order_across(listed)
    return resolve_attempts(in_attempt_order([r for records in listed for r in records], order), order=order)


def check_one_run(records: Iterable[Mapping[str, Any]]) -> None:
    """Raise `ValueError` when `records` are of more than one run. Checked before attempts are
    resolved or any rule runs (lane U7, Nov 19, 2026): two jobs appending to one file gave evidence
    for the first run showing the second's incidents."""
    runs = sorted({_run_of(r) for r in records})
    if len(runs) > 1:
        raise ValueError(
            f"these records come from more than one run ({', '.join(repr(run) if run else 'no run_id' for run in runs)}):"
            " evidence is of one rank of one run, so read each run's records on their own. A record with no run_id"
            " (written before it existed) is of no named run, and joins only records that have none either"
        )


def run_of(record: Mapping[str, Any]) -> str:
    """A record's run ID, with "" for a record that names none (written before `run_id` existed,
    or not a string), so records with no run ID are of one run with each other and of none with a named
    run (the sender sends such a record with "" in the run ID column too)."""
    run = record.get("run_id")
    return run if isinstance(run, str) else ""


# The private name `run_of` had until lane AD1, kept for the modules that import it (`divergence.py`,
# switched to `run_of` when wave AD is merged).
_run_of = run_of


_PART_NAME = re.compile(r"part-(-?\d+)-(-?\d+)\.parquet$")
# A scalars object's name, its first and last `seq` (WAVE_AL_CONTRACT.md section 4.5).
_SCALARS_NAME = re.compile(r"scalars-(-?\d+)-(-?\d+)\.parquet$")
_WHOLE = re.compile(r"-?[0-9]+")  # ASCII digits only: `int("²")` raises (lane V3's note)
ATTEMPT_ORDER_FILE = "attempts.json"


def _attempt_number(value: str) -> int | None:
    return int(value) if _WHOLE.fullmatch(value) else None


def stored_attempt_order(rank_folder: Path) -> tuple[list[int] | None, str]:
    """The rank's attempts oldest first, as the server wrote them to `attempts.json`
    (contract 1), and how the order was set: `"first_seen"`, `"numeric_then_first_seen"` (the
    file lists attempts that were in the store before it, `by: "store"`) or `"numeric"` (no
    readable file: the attempts go by number, as stores written before the file existed do)."""
    try:
        document = _json_loads((rank_folder / ATTEMPT_ORDER_FILE).read_text(encoding="utf-8"))
        entries = document["attempts"]
        order = [entry["attempt"] for entry in entries]
    except (OSError, ValueError, KeyError, TypeError):
        return None, "numeric"
    if not all(isinstance(a, int) and not isinstance(a, bool) for a in order) or len(set(order)) != len(order):
        return None, "numeric"
    by_store = any(isinstance(entry, Mapping) and entry.get("by") == "store" for entry in entries)
    return order, "numeric_then_first_seen" if by_store else "first_seen"


def _attempt_place(order: list[int] | None, attempt: int) -> tuple[int, int]:
    """A sort key for `attempt` in a rank's stored order: by number without one; an attempt the
    file does not list goes just before the newest (contract 1, rule 3), by number among such."""
    if order is None:
        return (attempt, 0)
    if attempt in order:
        return (2 * order.index(attempt), 0)
    return (2 * len(order) - 3, attempt)


_RANK_FOLDER = re.compile(r"rank=([0-9]+)")


def rank_number(name: str) -> int | None:
    """The rank a folder named `rank=<n>` holds, or None for any other name. `<n>` is what the
    server writes (`server/src/storage.rs`): ASCII digits, a rank of at least 0. Every reader of
    the name asks this one (DET-17, Nov 19, 2026: some took `isdecimal()`, which lets in other
    scripts' digits, and some `lstrip("-").isdigit()`, which lets in `--1` and `²` and then
    raised in `int()`)."""
    found = _RANK_FOLDER.fullmatch(name)
    return int(found.group(1)) if found else None


def _other_rank_folder(entry: os.DirEntry[str], rank: int) -> bool:
    number = rank_number(entry.name)
    return number is not None and number != rank


def _parquet_parts(directory: Path, rank: int | None = None, *, scalars: bool = False) -> list[Path]:
    """The server's part files under `directory`, ordered by rank, attempt and first step.

    With `scalars`, also the attempts' `scalars-<first_seq>-<last_seq>.parquet` objects
    (WAVE_AL_CONTRACT.md section 4.5), each after its attempt's parts, by first `seq`, and one whose name
    does not parse after the named ones, by name. Without it they are never listed, as before them: only a
    reader of series reads them. This is the one listing of them in the package.

    Attempts go in the rank's stored order (`attempts.json`, contract 1), or by number in a
    store written before that file. With `rank`, the `rank=<n>` folders of other ranks directly under `directory` are not
    entered: the server writes a rank's records only into its own folder, so reading and
    discarding them would cost every other rank's share of the run on each look. Parts
    anywhere else are listed as before and their records filtered by the caller.
    """

    orders: dict[Path, list[int] | None] = {}

    def order(path: Path) -> tuple[int, tuple[int, int], int, int, str]:
        numbers = {"rank": 0, "attempt": 0}
        rank_folder: Path | None = None
        relative = path.relative_to(directory.parent).parts[:-1]
        for depth, parent in enumerate(relative):
            name, _, value = parent.partition("=")
            if name == "rank" and rank_number(parent) is not None:
                numbers[name] = int(value)
                rank_folder = directory.parent.joinpath(*relative[: depth + 1])
            elif name == "attempt" and (number := _attempt_number(value)) is not None:
                numbers[name] = number
        if rank_folder is None:
            rank_folder = path.parent.parent if path.parent.name.startswith("attempt=") else path.parent
        if rank_folder not in orders:
            orders[rank_folder] = stored_attempt_order(rank_folder)[0]
        family = 1 if path.name.startswith("scalars-") else 0
        match = (_SCALARS_NAME if family else _PART_NAME).search(path.name)
        place = _attempt_place(orders[rank_folder], numbers["attempt"])
        # A scalars object whose name does not parse (a server reads its footer instead) comes after the named
        # ones of its attempt; a part's keeps its place as before.
        first = int(match.group(1)) if match else (2**63 if family else 0)
        return numbers["rank"], place, family, first, path.name

    patterns = ("part-*.parquet", "scalars-*.parquet") if scalars else ("part-*.parquet",)
    found: list[Path] = []
    for pattern in patterns:
        if rank is None:
            found.extend(directory.rglob(pattern))
        else:
            found.extend(directory.glob(pattern))
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False) and not _other_rank_folder(entry, rank):
                        found.extend((directory / entry.name).rglob(pattern))
    return sorted(found, key=order)


def _checked_part(path: Path) -> list[dict[str, Any]]:
    """`_read_part`, each row's identity checked (`identity.check`) with the part and its row."""
    rows = _read_part(path)
    for row, record in enumerate(rows):
        check_identity(record, in_part(path, row))
    return rows


def _read_part(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError('reading Parquet parts needs pyarrow: pip install pyarrow') from error
    from .flight import row_to_record

    # `partitioning=None`: the part's own columns only. Left to itself, pyarrow before 22 also
    # reads `rank=<n>` and `attempt=<n>` out of the store's folder names, as dictionary
    # columns that clash with the file's own `rank` and `attempt` (seen with pyarrow 21.0.0).
    return [row_to_record(row) for row in pq.read_table(path, partitioning=None).to_pylist()]


def json_safe(value: Any) -> Any:
    """`value` with every NaN and infinity as the string the capture writes for it (`"nan"`,
    `"inf"`, `"-inf"`, as `sink._finite` does), so it is strict JSON. The evidence in memory keeps
    its floats; only what is written changes (lane U7, Nov 19, 2026: a bare NaN made the file
    unreadable to a strict JSON parser on exactly the job that was failing)."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, Mapping):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def replace_atomically(path: Path, text: str) -> None:
    """Write `text` to `path` through a temporary file of this writer's own in the same folder
    and a rename, so a reader never sees half of it and two writers to one path never take each
    other's temporary file (lane U7, Nov 19, 2026: both used `<path>.tmp`, and the second rename
    raised `FileNotFoundError`). The file gets the usual permissions, as `write_text` gives them."""
    tmp = _manifest.token_scratch_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _json_text(value: Any) -> str:
    """`json.dumps(json_safe(value), separators=(",", ":"), allow_nan=False)`. A value that is plain
    JSON already (dicts, lists and tuples of finite numbers, strings, bools and None) is dumped as it
    is, which gives the same text, without the walk `json_safe` makes over every value (lane AD11:
    4.5 s of a 10,000-step watcher's update); anything else, a NaN among it, goes through `json_safe`."""
    try:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError):
        return json.dumps(json_safe(value), separators=(",", ":"), allow_nan=False)


# Stands for the samples in the text of the rest of an evidence file (`_evidence_text`).
_SAMPLES_HERE = f"\x00tensorquill samples {secrets.token_hex(16)}\x00"


def _evidence_text(evidence: Mapping[str, Any], samples_text: str | None = None) -> str:
    """The text `write_evidence` writes. With `samples_text`, the text of `evidence["samples"]`
    made beforehand (`_Incremental.samples_text`), which is put in the place the samples have in the
    rest of the text, as `json.dumps` puts a list: "[" + its items joined by "," + "]"."""
    if samples_text is not None and "samples" in evidence:
        rest = _json_text({key: (_SAMPLES_HERE if key == "samples" else value) for key, value in evidence.items()})
        here = json.dumps(_SAMPLES_HERE)
        if rest.count(here) == 1:
            return rest.replace(here, samples_text) + "\n"
    return _json_text(evidence) + "\n"


def write_evidence(evidence: Mapping[str, Any], path: str | Path) -> Path:
    """Write `evidence` as strict JSON (`json_safe`) through a temporary file and a rename, so
    a reader polling the file never sees half of it."""
    return _write_evidence_text(_evidence_text(evidence), path)


def _write_evidence_text(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_atomically(path, text)
    return path


def _write_output(evidence: Mapping[str, Any], path: Path, named: bool, compact_window: int | None,
                  samples_text: str | None = None) -> Path:
    """`write_evidence`, or with `compact_window` set the compact file instead (`compact.write_compact`).
    `samples_text` is the text of the samples made beforehand (`_Incremental.samples_text`)."""
    if compact_window is None:
        return _write_evidence_text(_evidence_text(evidence, samples_text), path)
    from .compact import write_compact

    return write_compact(evidence, path, window=compact_window, named=named)


def _sink_member_length(data: bytes) -> int | None:
    """The whole length a member of the sink's at the start of `data` declares in its fixed header
    (`sink.gzip_member`'s TQ field), when it is one and its length is within what a reader takes
    (`sink.MEMBER_MOST_BYTES` and a MiB more for the deflate data's own overhead); else None."""
    if len(data) < 20 or data[:4] != b"\x1f\x8b\x08\x04" or data[10:16] != b"\x08\x00TQ\x04\x00":
        return None
    length = int.from_bytes(data[16:20], "little")
    return length if 30 <= length <= MEMBER_MOST_BYTES + (1 << 20) else None


class _Tail:
    """Reads what is new in a `.jsonl` file or a directory of Parquet parts.

    A file cut short, replaced or rewritten is read again from the start (lane AD11): a `.jsonl`
    file that is shorter than what was read, that is another file at the path (another device or
    inode), or whose first CHECKED_BYTES or last CHECKED_BYTES read have changed; and a part that was
    read and has changed (its size, time or file) or is gone. Before, such a file was read on from
    where it was, or not at all, and the evidence went on showing rows the source no longer holds.

    A `.jsonl` file whose modification time (`st_mtime_ns`) changed while it did not grow since the
    last read is read again from the start too (WAVE_AF_CONTRACT.md, section 3, EV-07): a rewrite in
    place of the same length and the same ends. An append, which also moves the time, grows the file
    and is still read as an append, from the offset. A `touch` that changes no byte is read again
    and gives the same records. A `.jsonl.gz` file in that case is read again whole and its bytes
    `[0, offset)` compared with the ones read (a SHA-256 of exactly the bytes decoded, kept as they
    are read): read again from the start only if one of them changed, so a write stopped by the
    writer's death before its first byte, which can move the time and add nothing, is no rewrite.
    What is known of that: Linux's buffered write path (ext4's and the generic one) updates the time
    before it copies and returns having written nothing when a fatal signal is pending, read from
    the kernel's source on Nov 29, 2026 and not measured on Linux; on macOS (APFS) a write that
    failed with EFAULT and wrote no byte moved the time too (measured Nov 29, 2026); other
    filesystems may differ. A rewrite of a gzip file's bytes after the offset (a member not yet
    complete) no longer reads it again from the start, as it did before; the records are the same
    either way. The cost: each move of the time without growth reads `[0, offset)` whole once (512
    MiB took 0.26 s from the page cache on an M1 Pro, Nov 29, 2026); where the time moves before
    every look (some network or FUSE filesystems, or a process that touches the file) that is every
    look, and a file of several GB on a network filesystem can take seconds a look. A gzip file whose
    offset is followed by nothing complete (a cut tail, a member still being written) costs a look
    nothing while it is the same file with the same size and the same modification and change
    times, and one look ahead through that tail, a block at a time, each time one of them changes
    (`_poll_gzip`).

    The limit: a rewrite in place that keeps the same file, at least the same length, the same
    first and last CHECKED_BYTES (4 KiB) of what was read, and the same modification time (or one
    that also grows the file) is not detected, and the watcher goes on reading from its offset. A
    file cut to empty is read again but holds no record, so the watcher still writes nothing for it
    and the last evidence file stays as it was.

    `records` holds the training records read; the scalar-only records are set apart as they are
    read, into `scalars` (WAVE_AL_CONTRACT.md section 4.6), so the watcher judges the training
    records alone. A store's `scalars-*` objects are not listed here.

    A record whose identity is not valid (`MalformedRecordError`) is raised by `poll` once the records
    read before it in that poll are in `records` (Dec 4, 2026; before, they were dropped with it), so
    the watcher can judge them and say that nothing from that line on is judged."""

    CHECKED_BYTES = 4096  # at the start of a `.jsonl` file, and before the end of what was read

    def __init__(self, source: Path, rank: int | None) -> None:
        self.source = source
        self.rank = rank
        self.records: list[dict[str, Any]] = []
        self.scalars: list[dict[str, Any]] = []  # the scalar-only records read, in their order
        self._offset = 0
        self._seen: set[Path] = set()
        self._stats: dict[Path, tuple[int, int, int]] = {}  # each part read: its size, time and file
        self._file: tuple[int, int] | None = None  # the `.jsonl` file read: its device and file
        # Its size and modification time at the last read, from the handle it was read through (EV-07).
        self._size_and_time: tuple[int, int] | None = None
        self._head = b""  # the first bytes read, and the last ones
        self._last = b""
        self.left_out = 0  # whole lines that were not a JSON object (lane U7, Nov 19, 2026)
        # A record whose identity is not valid met by this poll: the records before it are taken, and `poll` raises it.
        self._refusal: MalformedRecordError | None = None
        self.restarts = 0  # how often what was read was read again from the start
        self._lines = 0  # the lines of the `.jsonl` file read so far: a refusal names the next ones by number
        # A gzip file's bytes read so far, `[0, _offset)`, as one SHA-256 (`_poll_gzip`, `_rewritten_gzip`).
        self._digest: Any = hashlib.sha256()
        # A gzip file's device, inode, size, modification and change times and offset when nothing complete
        # followed the offset (`_poll_gzip`).
        self._stalled: tuple[int, ...] | None = None

    def _restart(self) -> None:
        self.records = []
        self.scalars = []
        self._offset = 0
        self._seen = set()
        self._stats = {}
        self._file = None
        self._size_and_time = None
        self._head = self._last = b""
        self.left_out = 0
        self._lines = 0
        self._refusal = None
        self._digest = hashlib.sha256()
        self._stalled = None
        self.restarts += 1

    @staticmethod
    def _stat(path: Path) -> tuple[int, int, int] | None:
        try:
            found = path.stat()
        except OSError:
            return None
        return found.st_size, found.st_mtime_ns, found.st_ino

    def _jsonl_changed(self) -> bool:
        """Whether the `.jsonl` file no longer holds what was read from it."""
        if not self._offset:
            return False
        try:
            found = self.source.stat()
            if (found.st_dev, found.st_ino) != self._file or found.st_size < self._offset:
                return True
            if self._size_and_time is not None:
                size, mtime = self._size_and_time
                if found.st_mtime_ns != mtime and found.st_size <= size:
                    # Written to since the last read without growing: rewritten in place (EV-07). The
                    # size compared is the file's at that read, not what was read of it, so a last
                    # line finished since is an append. A gzip file is only ever appended to, and a
                    # write the writer's death stopped before its first byte can move the time and
                    # add nothing (see the class's text): its bytes read are compared whole.
                    if is_gzip_records(self.source):
                        return self._rewritten_gzip()
                    return True
            with self.source.open("rb") as file:
                head = file.read(len(self._head))
                file.seek(self._offset - len(self._last))
                last = file.read(len(self._last))
        except OSError:
            return True
        return head != self._head or last != self._last

    def _rewritten_gzip(self) -> bool:
        """Whether a gzip file's bytes `[0, _offset)` are no longer the ones read: read again whole and
        hashed (`_digest`), only when its time moved and it did not grow (EV-07), so a time that moved
        with no byte changed (a killed write that wrote nothing, a `touch`) is no rewrite, and any byte
        read that changed is one. Raises OSError."""
        digest = hashlib.sha256()
        with self.source.open("rb") as file:
            left = self._offset
            while left:
                block = file.read(min(left, 1 << 20))
                if not block:
                    return True
                digest.update(block)
                left -= len(block)
        return digest.digest() != self._digest.digest()

    GZIP_CHUNK = 4 << 20  # the file's bytes read and decoded at a time by `_poll_gzip`

    def _poll_gzip(self) -> list[dict[str, Any]]:
        """The records of the gzip members written since the last read (`sink.read_members`): the
        offset counts the file's bytes and stays at a member's start, so a member still being written
        is read once it is complete. A cut member passed over is one line left out, as a torn line is.

        The bytes are read `GZIP_CHUNK` at a time, and each chunk's members are decoded and hashed from
        that one read, so the hash (`_digest`, of exactly `[0, offset)`) and the windows compared for a
        rewrite (`_jsonl_changed`; the first one grows across looks up to 4 KiB while the file is
        smaller) are of exactly the bytes decoded, and a rewrite between two reads cannot be hashed in
        their place. Bytes after a chunk's last whole member are read again with the next chunk. A
        member of the sink's longer than the chunk is read whole once, to the length its header
        declares (at most `sink.MEMBER_MOST_BYTES` and a MiB), and decoded and hashed from that read: when
        the chunk's own part of it inflates as good deflate data, once the file holds that length. If
        that read does not decode and the file ends there, nothing complete is taken to follow the
        offset (below), with no look ahead; with bytes past it, the look ahead below is made. Any other chunk with no whole member (a cut
        member before the next one, a member with no TQ field, one past `sink.MEMBER_MOST_BYTES`) is
        followed by a look ahead through the file, a block at a time (`read_members` to the end of the
        first complete member), and then that stretch alone is read once and decoded and hashed from
        that read, so such a member is inflated twice. When nothing complete follows the offset (a cut
        tail no session followed, a member past the bound, one still being written), that is
        remembered with the file's device, inode, size, modification and change times, and later looks
        read nothing until one of them changes (a file put in its place, an append, a rewrite in place,
        which moves the change time even when the modification time is set back; also a `chmod` or a
        `touch`, which cost one look and no restart). Each change costs one such look, which reads the
        tail a block of 1 MiB at a time and holds that block and, for a member that completes, about
        twice its text while its pieces are joined (`sink._inflate`), the text bounded by
        `sink.MEMBER_MOST_BYTES`; or, for a sink member longer than the chunk whose start inflates, its
        declared length read whole (bounded as above). The limit: on a filesystem that reports inode 0
        and a change time that does not move (and on Windows before Python 3.12, where `st_ctime` is
        the creation time), a same-size, same-time replacement or rewrite of a tail not yet read is not
        seen until the size or a time changes. The offset moves only past bytes hashed: a file cut short meanwhile
        is read as far as it holds."""
        new: list[dict[str, Any]] = []
        digest = self._digest.copy()
        head, last, pieces = self._head, self._last, []
        with self.source.open("rb") as file:
            found = os.fstat(file.fileno())
            at = self._offset
            stalled = None  # the file and the offset once nothing complete follows the offset
            key = (found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns, at)
            if self._stalled != key:
                while at < found.st_size:
                    file.seek(at)
                    chunk = file.read(min(self.GZIP_CHUNK, found.st_size - at))
                    if not chunk:
                        break
                    got = read_members(io.BytesIO(chunk), 0, len(chunk))
                    if got.end == 0 and at + len(chunk) < found.st_size:
                        # A member of the sink's longer than the chunk: its header gives its length, so it is
                        # read whole once and decoded from that read, with no look ahead.
                        length = _sink_member_length(chunk)
                        # Only for a member whose deflate data is good as far as the chunk holds it: zeros or junk
                        # after a header (as a crash can leave) fail at once, and are not read whole.
                        if (length is not None and at + length <= found.st_size
                                and _inflate(io.BytesIO(chunk), 20, len(chunk), MEMBER_MOST_BYTES)[0] == "short"):
                            file.seek(at)
                            whole = file.read(length)
                            whole_got = read_members(io.BytesIO(whole), 0, len(whole))
                            if whole_got.end:
                                chunk, got = whole, whole_got
                            elif at + length >= found.st_size:
                                # Not a member, and nothing past it: remembered as nothing complete, with no look
                                # ahead over the same bytes; the next change of the file looks again. With bytes
                                # past it (a new session's member after a cut one), the look ahead below finds them.
                                stalled = key[:-1] + (at,)
                                break
                    if got.end == 0:
                        ahead = 0
                        if at + len(chunk) < found.st_size:
                            # A member, or a cut one and the member after it, longer than the chunk: where
                            # the first complete member ends, found through the file a block at a time.
                            ahead = read_members(file, at, found.st_size, most_bytes=1).end - at
                        if ahead <= 0:
                            stalled = key[:-1] + (at,)  # the offset it stopped at, past what this look read
                            break
                        file.seek(at)
                        chunk = file.read(ahead)
                        got = read_members(io.BytesIO(chunk), 0, len(chunk))
                        if got.end == 0:
                            break  # the stretch changed since the look ahead: the next look reads it
                    used = chunk[: got.end]
                    digest.update(used)
                    if len(head) < self.CHECKED_BYTES and at < self.CHECKED_BYTES:
                        head += used[: self.CHECKED_BYTES - len(head)]
                    last = (last + used[-self.CHECKED_BYTES:])[-self.CHECKED_BYTES:]
                    pieces.append(got.data)
                    at += got.end
            else:
                stalled = self._stalled
        self._stalled = stalled
        self._size_and_time = (found.st_size, found.st_mtime_ns)
        whole = b"".join(pieces).splitlines()
        for number, line in enumerate(whole, self._lines + 1):
            if line.strip():
                try:
                    record = _json_loads(line)
                except ValueError:
                    record = None
                if isinstance(record, dict):
                    try:
                        check_identity(record, in_file(self.source, number))
                    except MalformedRecordError as error:
                        self._refusal = error  # the lines before it are taken (`poll`)
                        break
                    new.append(record)
                else:
                    self.left_out += 1  # a cut member, or a line torn inside one: counted, and said
        self._lines += len(whole)
        if at > self._offset:
            if not self._offset:
                self._file = (found.st_dev, found.st_ino)
            self._head, self._last, self._digest = head, last, digest
            self._offset = at
        return new

    def poll(self) -> bool:
        """Add newly written records; return whether there were any, or whether what was read was
        read again from the start."""
        new: list[dict[str, Any]] = []
        restarted = False
        if self.source.is_dir():
            parts = _parquet_parts(self.source, self.rank)
            if self._seen:
                listed = set(parts)
                # A part read without its stat kept (one a caller marked as read) is checked for being there only.
                if any(part not in listed or (part in self._stats and self._stat(part) != self._stats[part])
                       for part in self._seen):
                    self._restart()
                    restarted = True
            for part in parts:
                if part not in self._seen:  # a part is written once and never changed
                    stat = self._stat(part)
                    try:
                        new.extend(_checked_part(part))  # each row's identity (section 1)
                    except MalformedRecordError as error:
                        self._refusal = error  # the parts before it are taken (below)
                        break
                    self._seen.add(part)
                    self._stats[part] = stat if stat is not None else (-1, -1, -1)
        elif self.source.exists() and is_gzip_records(self.source):
            if self._jsonl_changed():
                self._restart()
                restarted = True
            new.extend(self._poll_gzip())
        elif self.source.exists():
            if self._jsonl_changed():
                self._restart()
                restarted = True
            with self.source.open("rb") as file:
                file.seek(self._offset)
                data = file.read()
                found = os.fstat(file.fileno())
            # What the file was when read, whole lines or none: what a later look compares with (EV-07).
            self._size_and_time = (found.st_size, found.st_mtime_ns)
            end = data.rfind(b"\n") + 1  # a last line with no newline is still being written
            whole = data[:end].splitlines()
            for number, line in enumerate(whole, self._lines + 1):
                if line.strip():
                    try:
                        record = _json_loads(line)
                    except ValueError:
                        record = None
                    if isinstance(record, dict):
                        # Checked as it is read, once (section 1): a record not valid refuses the file. The
                        # lines before it are taken and `poll` raises it, and the watcher says that nothing
                        # from it on is judged (`watch`).
                        try:
                            check_identity(record, in_file(self.source, number))
                        except MalformedRecordError as error:
                            self._refusal = error
                            break
                        new.append(record)
                    else:
                        self.left_out += 1  # a line torn by a killed process: counted, and said
            self._lines += len(whole)
            if end:
                if not self._offset:
                    self._file = (found.st_dev, found.st_ino)
                    self._head = data[:min(end, self.CHECKED_BYTES)]
                self._offset += end
                self._last = (self._last + data[max(0, end - self.CHECKED_BYTES):end])[-self.CHECKED_BYTES:]
        if self.rank is not None:
            new = [r for r in new if r.get("rank", 0) == self.rank]
        new, scalar_only = set_apart_scalars(new)
        self.records.extend(new)
        self.scalars.extend(scalar_only)
        refused, self._refusal = self._refusal, None
        if refused is not None:
            raise refused  # after the records before it were taken: the watcher judges those (`watch`)
        # A scalar-only line changes no evidence (the watcher judges the training records), so it
        # alone is not news to the watcher.
        return bool(new) or restarted


def _own_rank(source: Path) -> int | None:
    if not source.is_dir():
        return None
    return rank_number(source.resolve().name)


def _rank_dirs(source: Path) -> list[Path]:
    """All `rank=*` directories directly under `source`, unless `source` is itself one."""
    if not source.is_dir() or _own_rank(source) is not None:
        return []
    return [path for path in source.glob("rank=*") if path.is_dir()]


def _rank_folder(source: Path, rank: int | None, dirs: list[Path] | None = None) -> Path | None:
    """The `rank=<n>` folder that `source` and `rank` name in a server's store, if any."""
    if not source.is_dir():
        return None
    own = _own_rank(source)
    if own is not None:
        return source if rank is None or own == rank else None
    if rank is not None:
        folder = source / f"rank={rank}"
        return folder if folder.is_dir() else None
    folders = _rank_dirs(source) if dirs is None else dirs
    return folders[0] if len(folders) == 1 else None


def _newest_part(folder: Path) -> tuple[tuple[int, int] | None, Path | None, int]:
    """The newest attempt stored in a rank's folder and its last step, read from the part
    names alone, with that part's path and how many parts have a name the server did not give.
    The newest attempt is the last in the rank's stored order (`attempts.json`, contract 1), or
    the highest number in a store written before that file."""
    # A walk of names with `os.scandir`, which builds no `Path` per part: with 200 parts a rank
    # (10,000 steps) that was 94% of a look at 64 ranks, and it grows with the run. The parts
    # counted, and the ones left out, are those `folder.rglob("part-*.parquet")` gives.
    newest: tuple[int, int] | None = None
    newest_key: tuple[tuple[int, int], int] | None = None
    newest_path: str | None = None
    unknown = 0
    order = stored_attempt_order(folder)[0]  # the rank's attempts in their stored order (contract 1)
    pending = [(str(folder), 0, "")]
    while pending:
        directory, depth, directory_name = pending.pop()
        try:
            entries = os.scandir(directory)
        except OSError:
            continue
        with entries:
            for entry in entries:
                name = entry.name
                if name.startswith("part-") and name.endswith(".parquet"):
                    match = _PART_NAME.search(name)
                    key, _, attempt = directory_name.partition("=")
                    number = _attempt_number(attempt)
                    if match is None or depth != 1 or key != "attempt" or number is None:
                        unknown += 1
                    else:
                        at = (number, int(match.group(2)))
                        ranked = (_attempt_place(order, number), at[1])
                        if newest_key is None or ranked > newest_key:
                            newest, newest_key, newest_path = at, ranked, entry.path
                if entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, depth + 1, name))
    return newest, Path(newest_path) if newest_path is not None else None, unknown


def _whole_attempt(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def default_evidence_path(source: Path, records: list[dict[str, Any]]) -> Path:
    """`<file>.evidence.json` next to a `.jsonl` file (`<stem>.evidence.json` for either form of a
    records file, `sink.records_stem`); `<run_id>.evidence.json` in the current directory for a
    directory of Parquet parts."""
    if source.is_dir():
        run_id = str(records[0]["run_id"]) if records and records[0].get("run_id") else source.name
        if Path(run_id).name != run_id or run_id == "..":  # an ID that names another folder: this folder's name
            run_id = source.name
        return Path(f"{run_id}.evidence.json")
    if is_records_path(source):
        return beside_records(source, ".evidence.json")
    return source.with_suffix(".evidence.json")
