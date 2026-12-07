"""The upload proof as the sender builds it: the hash and place in the file of each row's record
(`PROOF_COLUMNS`, `sent_schema`), the batch made of a file's units with the units it does not send
(`prove_batch`, `BatchProof`), and the kinds of the server's verdicts (`VERDICTS`, `NOT_PROVEN`). Moved out of
`flight.py`, which still exports every name defined here.

Imports `flight_rows` and `flight_file`, never `flight_sender` or `flight`, which import it. `pyarrow` is
imported only inside the functions that need it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .flight_rows import flight_schema, rows_to_send
from .flight_file import Unit, parse_lines, record_sha256


# The proof's columns, after `flight_schema()`'s on every row sent: the SHA-256 of the record's line (its bytes
# without the final newline; for a `.jsonl.gz` file, the line of the member's text) and its place in the file.
PROOF_COLUMNS = ("record_sha256", "source_start", "source_end", "source_line", "source_lines")
# What a server of the proof says of each record its acknowledgement covers (`"verdicts"`, counts by kind), and
# the kinds that are neither stored nor proven the same as stored: any of them makes `close()` False.
# On the Flight route "replayed" means the server found, for a key it holds, the same hash and place and the same
# row, value by value (floats by their bits, JSON text as text; since Dec 5, 2026): the row sent equals the row stored.
# The hash and the place remain the sender's word (the server has no line of its own to hash there), so a row sent
# with the stored hash and place and another value is a conflict, and one it cannot compare (a value in a
# column only one side has, or a stored part it cannot read) is unproven. "dropped" is a row the server could not
# store (a null key, say). A server of the proof sends all seven counts on each acknowledgement, for the
# batches its offset covers (rows that replay rows still in its buffer are counted on the ack after that buffer is
# stored), with "ledger" (an entry's number, or null when the batch needed none) and "ledgers" ({attempt: number})
# when more than one attempt was touched.
VERDICTS = ("stored", "replayed", "conflict", "gap", "late", "unproven", "dropped")
NOT_PROVEN = ("conflict", "gap", "late", "unproven", "dropped")


def sent_schema() -> Any:
    """The Arrow schema of the rows this sender sends: `flight_schema()` and then the upload proof's five columns
    (`PROOF_COLUMNS`), each nullable: `record_sha256` (`FixedSizeBinary(32)`), `source_start` and `source_end`
    (Int64, the record's unit in the file: a plain line's byte range, newline included, or a gzip member's range in
    the file's compressed bytes) and `source_line` and `source_lines` (Int32: the line's index in its unit and the
    unit's count of lines, 0 of 1 for a plain line). A server stores them beside the record's columns; a reader of
    parts passes over them (`row_to_record` reads the record's columns only)."""
    import pyarrow as pa

    return pa.schema([
        *flight_schema(),
        pa.field("record_sha256", pa.binary(32)),
        pa.field("source_start", pa.int64()),
        pa.field("source_end", pa.int64()),
        pa.field("source_line", pa.int32()),
        pa.field("source_lines", pa.int32()),
    ])


class BatchProof(NamedTuple):
    """A batch as `prove_batch` builds it: `batch` (of `sent_schema()`), the training steps it holds, the lines that
    are not records of the run (`parse_lines`' count) and the records left out for a key (`rows_to_send`'s), the
    `skipped` entries of its metadata, and what the sender says of the batch: the records, the lines read, each
    record's index among them, the fields moved to `extra_json` and the records left out."""

    batch: Any
    steps: list[int]
    skipped: int
    unstorable: int
    skipped_units: list[list[int]]
    records: list[dict[str, Any]]
    lines: list[bytes]
    places: list[int]
    moved: list[tuple[int, str]]
    refused: list[tuple[int, str, Any]]


def prove_batch(units: list[Unit], run_id: str, schema: Any = None) -> BatchProof:
    """The batch the sender sends for `units` (`read_units`), with the upload proof: each row its record's hash
    and place (`sent_schema`), and `skipped_units` every unit or line of a unit not sent: a unit none of whose
    lines is sent as `[start, end]` (a blank, torn or foreign plain line, a line left out for a key, a cut member, a
    member with no line or none of the run), and a line not sent of a unit that has one sent as `[start, end, line]`
    (a row of that unit gives its count of lines). So the rows' places and `skipped_units` tile `[units[0].start,
    units[-1].end)` exactly, with no hole and no overlap. `schema` is the rows' schema before the proof's columns
    (`flight_schema()` when not given). Raises RuntimeError if a row could not be matched to its line, which no
    batch has done in the tests."""
    import pyarrow as pa

    lines: list[bytes] = []
    where: list[tuple[int, int]] = []  # each line's unit and index in it
    for unit_index, unit in enumerate(units):
        for line_index, line in enumerate(unit.lines):
            lines.append(line)
            where.append((unit_index, line_index))
    places: list[int] = []
    records, skipped = parse_lines(lines, run_id, places)
    moved: list[tuple[int, str]] = []
    refused: list[tuple[int, str, Any]] = []
    batch, steps, unstorable = rows_to_send(records, schema if schema is not None else flight_schema(), moved, refused)
    left = {index for index, _, _ in refused}
    sent = [places[index] for index in range(len(records)) if index not in left]
    if len(sent) != batch.num_rows:
        raise RuntimeError(f"{batch.num_rows} rows were made of {len(sent)} lines sent: the proof cannot place them")
    sent_in: dict[int, set[int]] = {}
    for line in sent:
        unit_index, line_index = where[line]
        sent_in.setdefault(unit_index, set()).add(line_index)
    skipped_units: list[list[int]] = []
    for unit_index, unit in enumerate(units):
        held = sent_in.get(unit_index)
        if not held:
            skipped_units.append([unit.start, unit.end])
        else:
            skipped_units.extend([unit.start, unit.end, index] for index in range(len(unit.lines)) if index not in held)
    placed = [units[where[line][0]] for line in sent]
    columns = [
        pa.array([record_sha256(lines[line]) for line in sent], type=pa.binary(32)),
        pa.array([unit.start for unit in placed], type=pa.int64()),
        pa.array([unit.end for unit in placed], type=pa.int64()),
        pa.array([where[line][1] for line in sent], type=pa.int32()),
        pa.array([len(unit.lines) for unit in placed], type=pa.int32()),
    ]
    proven = pa.RecordBatch.from_arrays([*batch.columns, *columns], schema=sent_schema())
    return BatchProof(proven, steps, skipped, unstorable, skipped_units, records, lines, places, moved, refused)
