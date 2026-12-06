"""Opt-in streaming of a rank's local `.jsonl` file to `tensorquill-server` over Arrow Flight.

The local file is always written first and stays the source of truth. A daemon thread
tails it from the byte offset saved in `<run_id>.rank<rank>.offset`, sends complete lines
as Arrow record batches on one long-lived `DoPut` stream, and advances the offset file
only when the server acknowledges that the bytes are stored. Nothing here runs on the
training thread, and a server that is down, slow or full only delays the stream: the
sender keeps no backlog in memory and re-reads the file from the saved offset.

`pyarrow` is imported only when an endpoint is set (`pip install pyarrow`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import re
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple

from .jsontext import loads as _json_loads
from .identity import (
    BOUNDS, MAX_EXPECTED_RANKS, SCALAR_VERSION, SCHEMA_VERSIONS, MalformedRecordError, _shown, check, is_scalar_record,
)
from .manifest import METADATA_KEY as MANIFEST_KEY, _say, manifest_to_send, thread_scratch_path
from .sink import _finite, beside_records, is_gzip_records, is_records_path, read_members, records_file_of

# The numbers of `WAVE_AL_CONTRACT.md` section 3, kept apart. `SCHEMA_VERSION` is the batch metadata's
# (`app_metadata`): 2 for protocol 5's layout. A server that reads only 1 refuses the stream with
# INVALID_ARGUMENT and acknowledges nothing (D6), which the sender says once (`OlderServer`).
# `ROW_VERSION` is a row's `schema_version` column in protocol 5's layout (D7), and the record's own
# version travels beside it in `record_version` (Q1 a). Readers tell a layout by its columns.
# The batch metadata is version 3 since Dec 4, 2026 (the upload proof, the wave-1 contract of that day, points
# 1 to 4): each row carries its record's hash and place
# (`PROOF_COLUMNS`, `sent_schema`) and each batch its file's `source_id` and the units it does not send
# (`skipped`). A server that reads only 1 and 2 refuses the stream, and this sender sends it no older version:
# a sender that needs the proof does not send to a server that cannot give it (`OlderServer`, said once).
# The row's own `schema_version` (`ROW_VERSION`) stays 2: the proof's columns are transport columns.
SCHEMA_VERSION = 3
ROW_VERSION = 2
# The proof's columns, after `flight_schema()`'s on every row sent: the SHA-256 of the record's line (its bytes
# without the final newline; for a `.jsonl.gz` file, the line of the member's text) and its place in the file.
PROOF_COLUMNS = ("record_sha256", "source_start", "source_end", "source_line", "source_lines")
# What a server of the proof says of each record its acknowledgement covers (`"verdicts"`, counts by kind), and
# the kinds that are neither stored nor proven the same as stored: any of them makes `close()` False.
# On the Flight route "replayed" means the server found, for a key it holds, the same hash and place and the same
# row, value by value (floats by their bits, JSON text as text; since Dec 5, 2026): the row sent equals the row stored.
# The hash and the place remain the sender's word (the server has no line of its own to hash there), so a row sent
# with the stored hash and place and another value is a conflict, and one it cannot compare (two layouts, a value in a
# column only one side has, or a stored part it cannot read) is unproven. "dropped" is a row the server could not
# store (a null key, say). A server of the proof sends all seven counts on each acknowledgement, for the
# batches its offset covers (rows that replay rows still in its buffer are counted on the ack after that buffer is
# stored), with "ledger" (an entry's number, or null when the batch needed none) and "ledgers" ({attempt: number})
# when more than one attempt was touched.
VERDICTS = ("stored", "replayed", "conflict", "gap", "late", "unproven", "dropped")
NOT_PROVEN = ("conflict", "gap", "late", "unproven", "dropped")
# The keep-alive (the contract's point 9): this long after the later of the server's last answer on the stream and the
# last keep-alive sent, the sender writes an empty batch with `"keepalive": k`, which a server answers; two in a row
# with no answer end the stream, which is opened again. Behind nginx a quiet stream was cut by the proxy's idle timers
# although gRPC PINGs it every 30 s, since only a frame the server answers counts there. A data write does not put it
# off (the coordinator's decision of Dec 5, 2026): behind nginx with every timer at 20 s, rows written after a quiet
# gap put the keep-alive off by 15 s while the server's answer to them waited for its 10 s flush, and the proxy cut
# the stream. 0 turns it off; `KEEPALIVE_ENV` sets it for every sender.
KEEPALIVE_SECONDS = 15.0
# The lowest interval taken: a positive one below it is raised to it, and said once (the coordinator's decision of
# Dec 5, 2026). A dead stream is let go three intervals after the server's last answer on it (or its start, before
# any): the first keep-alive goes one interval after that answer, the second one interval later, and one interval after
# that both are counted unanswered (45 s at the default). The next stream opens once the old call has ended, or after `CALL_END_SECONDS` when the server holds it:
# 5.05 to 5.07 s after the server's last answer at an interval of 1 s against a stand-in that holds the call (3
# intervals and 2 s), three runs on an Apple M1 Pro, Dec 5, 2026, with the keep-alive due from the last answer.
KEEPALIVE_FLOOR = 1.0
# How long a stream that ends waits for its writer to end (`FlightSender._end_call`) before the next stream opens.
CALL_END_SECONDS = 2.0
KEEPALIVE_ENV = "TENSORQUILL_KEEPALIVE_SECONDS"
KEEPALIVE_KEY = "keepalive"
KEEPALIVE_MISSED = 2
BATCH_STEPS = 50
BATCH_SECONDS = 2.0
BATCH_BYTES = 4 * 1024 * 1024
BACKOFF_BASE = 0.1
BACKOFF_CAP = 30.0
HEARTBEAT_SECONDS = 15.0
LAST_BEAT_SECONDS = 1.5  # the bound on `Heartbeat.close()`'s last beat, under the join's 2 s
# At most this long, a new process's first heartbeat waits for the session to name its attempt,
# and its stream waits for that beat, so the server knows a job started again before the stream
# opens (see `Heartbeat`). Background threads only: training never waits for it.
FIRST_BEAT_HOLD_SECONDS = 2.0
STACK_SECONDS = 60.0  # no work for this long: the heartbeat carries where each thread is
STACK_FRAMES = 40  # frames kept of the main thread, innermost first
STACK_OTHER_FRAMES = 4  # and of each other thread
STACK_THREADS = 8  # at most 68 frames in all: under 10 KB a rank in the server's status file
CLOSE_TIMEOUT = 5.0
# At most this long, a stream that failed waits for its ack reader to finish, so a last answer the
# server sent before the status that ended the stream (an ack, or a refusal's range, RS10) is taken
# before the next stream chooses where it starts.
ACK_DRAIN_SECONDS = 1.0
POLL_SECONDS = 0.2
# The end message (`WAVE_AS_CONTRACT.md` section 9, the owner's Q1 a and Q15 a, the sidecar contract's
# names): a sender that sends its rank's end says `"end_version": 1` on every batch, and at its own close
# sends the end as `rank_end` on the metadata of an empty last batch, after its last rows and before
# `done_writing()`. A server built before it ignores both keys (`BatchMetadata` takes unknown keys) and
# reads the clean close as `finished`, as lane AM-0 showed on its binary.
END_VERSION = 1
END_VERSION_KEY = "end_version"
RANK_END_KEY = "rank_end"
CLOSED_END: dict[str, Any] = {"state": "closed", "outcome": "closed"}
ENDPOINT_ENV = "TENSORQUILL_ENDPOINT"
TOKEN_ENV = "TENSORQUILL_TOKEN"
TLS_CA_ENV = "TENSORQUILL_TLS_CA"

_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


# --- Record <-> Arrow row conversion -------------------------------------------------


def _float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("bool is not a float")
    if isinstance(value, (int, float)):
        value = float(value)
        # One NaN for every NaN, so a line holding a bare `NaN` makes the same row as the sink's "nan"
        # (L20), now that a struct field holds the float and not JSON text.
        return _NON_FINITE["nan"] if math.isnan(value) else value
    if isinstance(value, str) and value in _NON_FINITE:
        return _NON_FINITE[value]  # JsonlSink writes non-finite numbers as these strings
    raise TypeError(f"not a number: {value!r}")


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"not an integer: {value!r}")
    return value


def _str(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"not a string: {value!r}")
    return value


def _bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"not a bool: {value!r}")
    return value


def _list(item: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    def convert(value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise TypeError(f"not a list: {value!r}")
        return [item(v) for v in value]

    return convert


def _map(item: Callable[[Any], Any]) -> Callable[[Any], list[tuple[str, Any]]]:
    def convert(value: Any) -> list[tuple[str, Any]]:
        if not isinstance(value, dict):
            raise TypeError(f"not an object: {value!r}")
        return [(_str(k), item(v)) for k, v in value.items()]

    return convert


def _json(value: Any) -> str:
    """`value` as standard JSON text. A non-finite float inside it (a line holding a bare `NaN` or
    `Infinity`, which a JSON reader accepts but `JsonlSink` never writes) is written as the string
    `JsonlSink` writes, "nan", "inf" or "-inf", which both engines read (L20): before, the whole
    record was refused and never sent."""
    try:
        return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    except ValueError:
        return json.dumps(_finite(value), separators=(",", ":"), sort_keys=True, allow_nan=False)


def _ordered_json(value: Any) -> str:
    """`_json` with the object's key order kept. For `layers` that order is the model's, which the
    detectors use to say which block showed a change first; sorted, `model.layers.10` would
    come before `model.layers.2`."""
    try:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite(value), separators=(",", ":"), allow_nan=False)


# JSONL key -> (Arrow column, converter). A value that does not fit its column's type, and
# any key not listed here, travels in `extra_json`, so no field is ever dropped. For the maps of
# `_SPLIT`, only the entries their column cannot hold do (wave AJ).
_FIELDS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "ts": ("ts", _float),
    "lr": ("lr", _list(_float)),
    "grad_norm": ("grad_norm", _float),
    "clip_grad_norm": ("clip_grad_norm", _float),
    "weight_norm": ("weight_norm", _float),
    "weights_unchanged": ("weights_unchanged", _list(_str)),
    "step_skipped": ("step_skipped", _bool),
    "grad_scale": ("grad_scale", _float),
    "scalars": ("scalars", _map(_float)),
    "grad_norms": ("grad_norms", _map(_float)),
    "weight_norms": ("weight_norms", _map(_float)),
    "update_rms": ("update_rms", _map(_float)),
    "moe_top_k": ("moe_top_k", _map(_int)),
    "moe": ("moe_counts", _map(_list(_int))),
    "replica_spread": ("replica_spread", _map(_list(_float))),
    # Protocol 5's typed columns (`WAVE_AL_CONTRACT.md` sections 1 and 2): converted by `_structs` and
    # `_split_probe`, never by the converter named here, and read back by `_structs_back` and `_probe_back`.
    "layers": ("layers", _ordered_json),
    "moe_stats": ("moe_stats", _json),
    "probe": ("probe_json", _ordered_json),  # its light part; the maps and histograms have columns of their own
    "data": ("data_json", _json),
    "checkpoint": ("checkpoint_json", _json),
    "data_wait": ("data_wait", _float),
    "step_time": ("step_time", _float),
    "system": ("system_json", _json),
}
_KEY_COLUMNS = ("schema_version", "run_id", "rank", "attempt", "step")
# Capture always writes these two, as null when there is no value, so a null column reads
# back as a present `None`. Every other null column reads back as an absent key.
_ALWAYS = ("ts", "grad_norm")
# A scalar-only record's keys that its row holds in the `seq` column alone (section 4.4).
_SCALAR_KEYS = ("record", "seq")
_COLUMNS = (*_KEY_COLUMNS, *(column for column, _ in _FIELDS.values()), "probe_maps", "probe_histograms",
            "seq", "record_version", "extra_json")

# The struct maps of section 1.2: their fields in the capture's order (`capture.py` `STATS`,
# `_router_stats`), and the fields that are Int64. Readers look a field up by name, so a field added
# later (a router's `token_entropy`) is absent in an older part and needs no row version (D3).
LAYER_FIELDS = ("mean", "std", "abs_max", "zero_frac")
MOE_FIELDS = ("routed_tokens", "entropy", "diversity", "dead_experts", "dead_frac")
_STRUCT_MAPS: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {
    "layers": (LAYER_FIELDS, frozenset()),
    "moe_stats": (MOE_FIELDS, frozenset({"routed_tokens", "dead_experts"})),
}
# Protocol 4's JSON columns for the same keys: never written now, still read (section 3).
_JSON_COLUMNS = {"layers": "layers_json", "moe_stats": "moe_stats_json"}
_HIST_KEYS = ("lo", "hi", "counts", "nonfinite")
_INT64 = (-(2**63), 2**63 - 1)


def flight_schema() -> Any:
    """The Arrow schema of one step per row, in protocol 5's layout (row `schema_version` 2,
    `WAVE_AL_CONTRACT.md` sections 1 to 3): `layers` and `moe_stats` as maps of structs,
    the probe's maps and histograms in `probe_maps` and `probe_histograms` beside `probe_json`, the
    scalar-only record's `seq` (null on a step row; section 4.4), and the record's own version in
    `record_version`. No map is marked `keys_sorted`: entries keep the record's order (D1)."""
    import pyarrow as pa

    f64, f32, i64 = pa.float64(), pa.float32(), pa.int64()
    layer = pa.struct([pa.field(name, f64) for name in LAYER_FIELDS])
    ints = _STRUCT_MAPS["moe_stats"][1]
    moe = pa.struct([pa.field(name, i64 if name in ints else f64) for name in MOE_FIELDS])
    histogram = pa.struct([pa.field("lo", f64), pa.field("hi", f64), pa.field("counts", pa.list_(i64)),
                           pa.field("nonfinite", i64)])
    return pa.schema(
        [
            pa.field("schema_version", pa.int32(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("rank", pa.int32(), nullable=False),
            pa.field("attempt", pa.int64(), nullable=False),  # 0: written before attempts
            pa.field("step", pa.int64(), nullable=False),
            pa.field("ts", f64),
            pa.field("lr", pa.list_(f64)),
            pa.field("grad_norm", f64),
            pa.field("clip_grad_norm", f64),
            pa.field("weight_norm", f64),
            pa.field("weights_unchanged", pa.list_(pa.string())),
            pa.field("step_skipped", pa.bool_()),
            pa.field("grad_scale", f64),
            pa.field("scalars", pa.map_(pa.string(), f64)),
            pa.field("grad_norms", pa.map_(pa.string(), f64)),
            pa.field("weight_norms", pa.map_(pa.string(), f64)),
            pa.field("update_rms", pa.map_(pa.string(), f64)),
            pa.field("moe_top_k", pa.map_(pa.string(), pa.int32())),
            pa.field("moe_counts", pa.map_(pa.string(), pa.list_(pa.int64()))),
            pa.field("replica_spread", pa.map_(pa.string(), pa.list_(f64))),
            pa.field("layers", pa.map_(pa.string(), layer)),
            pa.field("moe_stats", pa.map_(pa.string(), moe)),
            pa.field("probe_json", pa.string()),
            pa.field("probe_maps", pa.map_(pa.string(), pa.list_(pa.list_(f32)))),
            pa.field("probe_histograms", pa.map_(pa.string(), histogram)),
            pa.field("data_json", pa.string()),
            pa.field("checkpoint_json", pa.string()),
            pa.field("data_wait", f64),
            pa.field("step_time", f64),
            pa.field("system_json", pa.string()),
            pa.field("seq", pa.int64()),  # a scalar-only record's; a server stores such rows apart (section 4.5)
            pa.field("record_version", pa.int32()),
            pa.field("extra_json", pa.string()),
        ]
    )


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


def record_to_row(
    record: Mapping[str, Any], schema: Any = None, moved: list[str] | None = None, where: str | None = None,
) -> dict[str, Any]:
    """One JSONL step record as a row of `flight_schema()`.

    The record's identity fields are checked first (`identity.check`, `WAVE_AF_CONTRACT.md`
    section 1): a `schema_version`, `rank`, `attempt` or `step` that is not valid raises
    `identity.MalformedRecordError`, naming `where` when it is given, before `moved` is touched
    (SDK-06). A valid record's row is what it was before the check. The sender's own path
    (`rows_to_send`) makes its rows without this check, as before: a line the server refuses and
    counts stays the server's to refuse and count (live ingest is unchanged, RS10).

    A scalar-only record (`identity.is_scalar_record`) whose `seq` the column cannot hold raises the same error,
    naming `seq` (section 4.4).

    The rest is `_row`'s."""
    check(record, where)
    if is_scalar_record(record):
        _seq(record, where)
    return _row(record, schema, moved)


def _seq(record: Mapping[str, Any], where: str | None = None) -> int:
    """A scalar-only record's `seq`, which its row's `seq` column holds: an integer from 0 that Int64
    holds. Else `MalformedRecordError` naming `seq`: such a row would carry a null `seq`, which a server
    stores as a training row in a part, moving the step watermark (D8), so the line is refused instead,
    and on the sender's path skipped and counted like a line whose key column cannot be stored."""
    value = record.get("seq", MalformedRecordError.ABSENT)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _INT64[1]:
        raise MalformedRecordError("seq", value, where,
                                   'a scalar-only record ("record": "scalars") needs a seq, an integer of 0 or more '
                                   "that Int64 holds")
    return value


def _row(
    record: Mapping[str, Any], schema: Any = None, moved: list[str] | None = None,
) -> dict[str, Any]:
    """`record_to_row` without the identity check.

    A value that does not fit its column's type travels in `extra_json`, as always. So does one the
    column's converter or Arrow cannot hold (lane AD4): an integer too large for a float
    (`float(10**400)` raises `OverflowError`), past int32 or int64, or a string with a lone
    surrogate; Arrow's check runs only when `schema` is given, which `rows_to_send` does for a row
    Arrow refused. Before, any of these cost the whole step. Each such key is added to `moved`.

    A map of `_SPLIT` is held entry by entry when it is not held whole (wave AJ, A3,
    `WAVE_AJ_CONTRACT.md` section 1): the entries its column can hold stay in the column, and only
    the others travel in `extra_json`, under the map's own key. Under `grad_norms` (`_NULL_REFUSED`)
    a refused entry also stays in the column, as null. With no entry held the whole value travels
    there and the column is null, as before. A map held whole is converted as before, so its row is
    unchanged.

    `layers` and `moe_stats` are maps of structs and the probe is split by column (protocol 5,
    `WAVE_AL_CONTRACT.md` sections 1 and 2; `_structs`, `_split_probe`). The row's `schema_version`
    is `ROW_VERSION` and the record's own version is in `record_version` (section 3, Q1 a): null when
    the record has no `schema_version` key. A record of a version this package does not read keeps
    that version as its row's too, so a server drops and counts it as before (RS10) and never stores
    it as a row it reads.

    A scalar-only record (`identity.is_scalar_record`: version 2 and `"record": "scalars"`, the one rule
    every reader asks; section 4.4) converts like any line, with its `seq` in the
    `seq` column (null on every other row) and its `record` key in no column: `row_to_record` restores
    it from the non-null `seq`. Its `scalars` are held entry by entry (`_scalars`), as a step
    record's. A null travels in its row's columns only as an absent key: an explicit `null`, even for `ts` or `grad_norm`
    (`_ALWAYS`, which a step row reads back as present), travels in `extra_json`, so its row gives the
    record back exactly. A `seq` the column cannot hold raises `MalformedRecordError` (`_seq`)."""
    row: dict[str, Any] = dict.fromkeys(_COLUMNS)
    extra: dict[str, Any] = {}
    scalar = is_scalar_record(record)
    if scalar:
        row["seq"] = _seq(record)
    always = () if scalar else _ALWAYS
    for key, value in record.items():
        if key in _KEY_COLUMNS or (scalar and key in _SCALAR_KEYS):
            continue
        spec = _FIELDS.get(key)
        if spec is None or (value is None and key not in always):
            extra[key] = value
            continue
        if key in _STRUCT_MAPS:
            held, refused, counted = _structs(value, *_STRUCT_MAPS[key])
            row[spec[0]] = held
            if refused is not _UNHELD:
                extra[key] = refused
            if counted and moved is not None:
                moved.append(key)
            continue
        if key == "probe":
            row["probe_json"], row["probe_maps"], row["probe_histograms"] = _split_probe(value)
            continue
        if key == "scalars" and isinstance(value, dict):
            held, aside, counted = _scalars(value, None if schema is None else schema.field(spec[0]).type)
            if held is not _UNHELD:
                row[spec[0]] = held
            if aside:
                extra[key] = aside
            if counted and moved is not None:
                moved.append(key)
            continue
        counted = False  # refused by an overflow or by Arrow, not by its type: `moved` names the key
        try:
            converted = spec[1](value)
        except (TypeError, ValueError):
            converted = _UNHELD
        except Exception:  # noqa: BLE001  OverflowError and the like: the value's, not the step's
            converted, counted = _UNHELD, True
        if converted is not _UNHELD:
            if schema is None or _fits(converted, schema.field(spec[0]).type):
                row[spec[0]] = converted
                continue
            counted = True
        item = _SPLIT.get(key)
        if item is not None and isinstance(value, dict):
            # Wave AJ (A3, WAVE_AJ_CONTRACT.md section 1): an entry the column cannot hold leaves it
            # alone; the rest of the map stays in the column, where the store's readers read it.
            held, refused, counted = _split(value, item, None if schema is None else schema.field(spec[0]).type,
                                            key in _NULL_REFUSED)
            if held:
                row[spec[0]] = held
                if refused:
                    extra[key] = refused
            else:  # no entry held: the whole value, as before, and the column stays null
                extra[key] = value
        else:
            extra[key] = value
        if counted and moved is not None:
            moved.append(key)
    version = _int(record.get("schema_version", 0))
    row["schema_version"] = ROW_VERSION if version in SCHEMA_VERSIONS else version
    row["record_version"] = version if "schema_version" in record else None
    row["run_id"] = _str(record["run_id"])
    row["rank"] = _int(record.get("rank", 0))
    row["attempt"] = _int(record.get("attempt", 0))
    row["step"] = _int(record["step"])
    if extra:
        row["extra_json"] = _json(extra)
    return row


def _past_float(value: Any) -> bool:
    """Whether `value` is an integer (not a bool) that a float64 holds only rounded, such as
    `2**53 + 1`. An integer too large for any float is not: `float()` refuses it, and it travels in
    `extra_json` alone, as any refused entry of `scalars` does (`_scalars`)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    try:
        return float(value) != value  # Python compares an int with a float exactly
    except OverflowError:
        return False


def _scalars(value: Mapping[str, Any], map_type: Any) -> tuple[Any, dict[str, Any], bool]:
    """The `scalars` map as its column's pairs (`_UNHELD` for none), what travels in `extra_json`
    under `scalars`, and whether an entry was refused by an overflow or by Arrow (`map_type`, when
    given), not by a type.

    - A logged bool is not a number in either engine (lane W3, DET-16): that one value is left out of
      the column, and the rest of the map stays there for the store's readers. It travels in
      `extra_json` (wave AO, BUG-24 b; before, it was dropped from the row), so a record read back
      from the store holds it as the file does, after the column's entries.
    - An integer a float64 holds only rounded (`_past_float`; capture keeps a logged Python integer
      as it is, and the `.jsonl` holds it exactly; wave AO, BUG-24 a) stays in the column as the
      nearest float, which the Rust detectors judged, and travels exactly in `extra_json` too, so
      `row_to_record` gives the record back as the file holds it, in its order.
    - Any other entry the column refuses (a text other than the sink's "nan", "inf" and "-inf", an
      integer too large for a float, a list, a name Arrow cannot encode) is left out of the column
      alone and travels in `extra_json`, as a bool does; the rest of the map stays in the column
      (AQ5-D7, the author, Nov 26, 2026; `WAVE_AJ_CONTRACT.md` section 3). Before, one such entry
      moved the whole map to `extra_json` (lane W3), and the store's readers lost its siblings.
    - A map in which such an entry is refused and no entry is held travels whole in `extra_json`,
      its bools with it, and the column is null, as before. A map held whole (bools and integers past
      2**53 aside) is converted as before, so its row is unchanged."""
    held: list[tuple[str, Any]] = []
    aside: dict[str, Any] = {}
    refused, counted = False, False
    for name, entry in value.items():
        if isinstance(entry, bool):
            aside[name] = entry
            continue
        try:
            held.append((_str(name), _float(entry)))
        except (TypeError, ValueError):
            aside[name], refused = entry, True
            continue
        except Exception:  # noqa: BLE001  OverflowError and the like: the value's, not the step's
            aside[name], refused, counted = entry, True, True
            continue
        if _past_float(entry):
            aside[name] = entry
    if map_type is not None and not _fits(held, map_type):
        # Arrow refuses the map: find the entries it refuses alone (a name with a lone surrogate).
        kept = []
        for pair in held:
            if _fits([pair], map_type):
                kept.append(pair)
            else:
                aside[pair[0]], refused, counted = value[pair[0]], True, True
        if len(kept) == len(held):  # no one entry to blame: the whole map, as before
            return _UNHELD, dict(value), True
        held = kept
    if refused and not held:
        return _UNHELD, dict(value), counted
    return held, aside, counted


# The maps held entry by entry (wave AJ, A3), each with its entries' converter. `scalars` is held
# entry by entry too (AQ5-D7), by `_scalars`, which also keeps a bool and an integer past 2**53 aside.
_SPLIT: dict[str, Callable[[Any], Any]] = {
    "grad_norms": _float,
    "weight_norms": _float,
    "update_rms": _float,
    "moe_top_k": _int,
    "moe": _list(_int),
    "replica_spread": _list(_float),
}
# The maps whose refused entry stays in the column as null, not absent (WAVE_AJ_CONTRACT.md, section 1):
# a gradient that is listed with no value, as Python reads the raw `true` or string. So an update
# comparison takes the whole-total fallback in both engines (a non-finite norm ends the split), and
# a stalled weight's streak resets on it in both, where an unlisted gradient would leave both alone.
_NULL_REFUSED = frozenset({"grad_norms"})
_UNHELD = object()


def _split(
    value: Mapping[str, Any], item: Callable[[Any], Any], map_type: Any, null_refused: bool = False,
) -> tuple[list[tuple[str, Any]], dict[str, Any], bool]:
    """`value`'s entries as the column's pairs, those the column cannot hold, and whether any of
    those was refused by an overflow or by Arrow (`map_type`, when given: the name is checked with
    the value, as one entry of the map) and not by its type. With `null_refused`, a refused entry
    whose name the column can hold is also kept in the pairs, as null."""
    held: list[tuple[str, Any]] = []
    refused: dict[str, Any] = {}
    counted = False

    def fits(pair: tuple[str, Any]) -> bool:
        return map_type is None or _fits([pair], map_type)

    for name, entry in value.items():
        try:
            pair = (_str(name), item(entry))
        except (TypeError, ValueError):
            pair = None
        except Exception:  # noqa: BLE001  OverflowError and the like
            pair, counted = None, True
        if pair is not None and not fits(pair):
            pair, counted = None, True
        if pair is not None:
            held.append(pair)
            continue
        refused[name] = entry
        if null_refused and isinstance(name, str) and fits((name, None)):
            held.append((name, None))
    return held, refused, counted


def _fits(value: Any, arrow_type: Any) -> bool:
    """Whether Arrow can hold `value` in a column of `arrow_type`."""
    import pyarrow as pa

    try:
        pa.array([value], type=arrow_type)
    except Exception:  # noqa: BLE001  out of range, a lone surrogate, any refusal
        return False
    return True


def _encodable(name: Any) -> bool:
    """Whether `name` can be an Arrow map's key: text that UTF-8 can encode (not a lone surrogate)."""
    if not isinstance(name, str):
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _int64(value: Any) -> int:
    """An Int64 struct field's value: an integer that is not a bool (TypeError), within int64
    (OverflowError, counted as `moved`)."""
    value = _int(value)
    if not _INT64[0] <= value <= _INT64[1]:
        raise OverflowError(f"{value} is past int64")
    return value


def _structs(
    value: Any, fields: tuple[str, ...], ints: frozenset[str],
) -> tuple[list[tuple[str, Any]] | None, Any, bool]:
    """A struct map (`layers`, `moe_stats`) as the column's pairs, what travels in `extra_json` under
    its key (`_UNHELD` for nothing), and whether a field was refused by an overflow or by Arrow, which
    `moved` names once per row (`WAVE_AL_CONTRACT.md` section 1.4, wave AJ's rule extended field by field):

    - every field held: the struct;
    - a field refused (a bool, a string but the sink's three, an explicit null, a number its type
      cannot hold, a float in an Int64 field, a field the struct does not name): null in the struct,
      and only that field under the entry's name;
    - a field missing: null in the struct, nothing else, so it reads back absent;
    - an entry that is not an object: a null struct in its place, and the entry whole;
    - a name Arrow cannot encode: not in the map, and the entry whole (read after the column's entries);
    - a value that is not an object, or one no entry of which is held: no column, and the value whole;
    - `{}`: an empty map.

    Entries keep the record's order, and nothing sorts them. Decided here, in Python, so a row is the
    same with or without Arrow's check."""
    if not isinstance(value, dict):
        return None, value, False
    held: list[tuple[str, Any]] = []
    refused: dict[str, Any] = {}
    counted = False
    for name, entry in value.items():
        if not _encodable(name):
            refused[name] = entry
            counted = counted or isinstance(name, str)  # Arrow's refusal of the text, not a type's
            continue
        if not isinstance(entry, dict):
            held.append((name, None))
            refused[name] = entry
            continue
        struct_value: dict[str, Any] = {}
        bad: dict[str, Any] = {}
        for field, field_value in entry.items():
            if field not in fields or field_value is None:
                bad[field] = field_value
                continue
            try:
                struct_value[field] = _int64(field_value) if field in ints else _float(field_value)
            except (TypeError, ValueError):
                bad[field] = field_value
            except Exception:  # noqa: BLE001  OverflowError: a number its type cannot hold
                bad[field] = field_value
                counted = True
        held.append((name, struct_value))
        if bad:
            refused[name] = bad
    if value and not held:
        return None, value, counted
    return held, refused if refused else _UNHELD, counted


def _float32_exact(value: Any) -> bool:
    """Whether a map value is exactly a float32 (D10), or one of the sink's non-finite strings."""
    if isinstance(value, str):
        return value in _NON_FINITE
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        as_float = float(value)
        if not math.isfinite(as_float):
            return True
        return struct.unpack("f", struct.pack("f", as_float))[0] == value
    except (OverflowError, struct.error):
        return False


def _number(value: Any) -> bool:
    try:
        return _float(value) is not None
    except Exception:  # noqa: BLE001  a bool, other text, a number too large for a float
        return False


def _whole64(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and _INT64[0] <= value <= _INT64[1]


def _histogram_held(entry: Any) -> bool:
    """Whether `probe_histograms` holds a histogram as written: its four keys in the probe's order, `lo`
    and `hi` numbers, `counts` and `nonfinite` int64 integers."""
    if not isinstance(entry, dict) or tuple(entry) != _HIST_KEYS:
        return False
    counts = entry["counts"]
    return (_number(entry["lo"]) and _number(entry["hi"]) and isinstance(counts, list)
            and all(_whole64(c) for c in counts) and _whole64(entry["nonfinite"]))


def _split_probe(probe: Any) -> tuple[str, list[tuple[str, Any]] | None, list[tuple[str, Any]] | None]:
    """The probe as `probe_json`, `probe_maps` and `probe_histograms` (`WAVE_AL_CONTRACT.md` section 2.4).

    - `probe_maps`, by the module's label: a module's `map` when every value is exactly a float32 or one
      of the sink's non-finite strings, and the label can be a key. Any other map stays where it was.
    - `probe_histograms`: every histogram or none, so their order is never split. One that is not held
      as written keeps them all in `probe_json`, and so does an empty `histograms`.
    - `probe_json`: the rest, in the probe's order, with each moved `map` and a moved `histograms` left
      out. A probe that is not an object is all here."""
    if not isinstance(probe, dict):
        return _ordered_json(probe), None, None
    light = dict(probe)
    maps: list[tuple[str, Any]] | None = None
    attention = probe.get("attention")
    if isinstance(attention, dict):
        pairs: list[tuple[str, Any]] = []
        kept: dict[str, Any] = {}
        for label, entry in attention.items():
            grid = entry.get("map") if isinstance(entry, dict) else None
            if (isinstance(grid, list) and _encodable(label)
                    and all(isinstance(r, list) and all(_float32_exact(v) for v in r) for r in grid)):
                pairs.append((label, [[_float(v) for v in r] for r in grid]))
                kept[label] = {k: v for k, v in entry.items() if k != "map"}
            else:
                kept[label] = entry
        if pairs:
            maps, light["attention"] = pairs, kept
    histograms_held: list[tuple[str, Any]] | None = None
    histograms = probe.get("histograms")
    if (isinstance(histograms, dict) and histograms
            and all(_encodable(name) and _histogram_held(h) for name, h in histograms.items())):
        histograms_held = [(name, {"lo": _float(h["lo"]), "hi": _float(h["hi"]), "counts": list(h["counts"]),
                                   "nonfinite": h["nonfinite"]}) for name, h in histograms.items()]
        del light["histograms"]
    return _ordered_json(light), maps, histograms_held


def records_to_batch(records: Iterable[Mapping[str, Any]]) -> Any:
    records = list(records)
    return rows_batch(records, [record_to_row(r) for r in records], flight_schema())


def rows_batch(records: list[Mapping[str, Any]], rows: list[dict[str, Any]], schema: Any) -> Any:
    """`rows` (`_row`'s of `records`, made without Arrow's check) as one record batch of `schema`.
    When Arrow refuses the batch, each row it refuses alone is made again with the check, so a
    value only Arrow refuses (an integer past its column's type, a name with a lone surrogate)
    travels in `extra_json` as on the sender's path (wave AJ), and the rest of its row is kept. A
    key column Arrow refuses still raises, as before."""
    import pyarrow as pa

    try:
        return pa.RecordBatch.from_pylist(rows, schema=schema)
    except Exception:  # noqa: BLE001  find the rows Arrow refuses, one at a time
        pass
    remade = []
    for record, row in zip(records, rows):
        try:
            pa.RecordBatch.from_pylist([row], schema=schema)
        except Exception:  # noqa: BLE001
            row = _row(record, schema)
        remade.append(row)
    return pa.RecordBatch.from_pylist(remade, schema=schema)


def _plain(value: Any) -> Any:
    """Undo the Arrow representation: maps come back as key-value pairs and non-finite
    floats go back to the strings `JsonlSink` writes."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, list):
        if value and all(isinstance(v, tuple) and len(v) == 2 for v in value):
            return {k: _plain(v) for k, v in value}
        return [_plain(v) for v in value]
    return value


def row_to_record(row: Mapping[str, Any]) -> dict[str, Any]:
    """The inverse of `record_to_row`: a row read back from the server's Parquet parts
    (`table.to_pylist()`) as the dict that `evidence.py` reads from a `.jsonl` file.

    A row of either layout (`WAVE_AL_CONTRACT.md` section 3), told by its columns, not its number:
    protocol 5's (`record_version`, `layers` and `moe_stats` as maps, `probe_maps`, `probe_histograms`)
    or protocol 4's (`layers_json`, `moe_stats_json`, the whole probe in `probe_json`). So `load_records`
    reads a store of either layout, or a rank with parts of both. A struct's null field reads back
    absent, and the fields it could not hold come back from `extra_json` (section 1.4).

    A row with a non-null `seq` is a scalar-only record's (section 4.4): `record: "scalars"` comes back
    from it, with the keys in the capture's order, and a null column reads back absent. A row with no
    `seq` column (step 1's schema, protocol 4's) or a null one is a step row, read as before.

    The typed identity columns (`schema_version` or `record_version`, `run_id`, `rank`, `attempt`,
    `step`, and a non-null `seq` with its `record`) are the row's identity: the same key in
    `extra_json` is not read (Dec 2, 2026; before, `extra_json` replaced them)."""
    record: dict[str, Any] = {}
    seq = row.get("seq")
    if "record_version" in row:  # protocol 5's layout: the record's own version, null for none
        if row["record_version"] is not None:
            record["schema_version"] = row["record_version"]
    elif row["schema_version"]:
        record["schema_version"] = row["schema_version"]
    if seq is not None:
        record["record"] = "scalars"
    record.update(run_id=row["run_id"], rank=row["rank"])
    if row.get("attempt"):
        record["attempt"] = row["attempt"]
    record["step"] = row["step"]
    if seq is not None:
        record["seq"] = seq
    unread: dict[str, str] = {}
    extra = _text_back(row, "extra_json", unread) if row.get("extra_json") else {}
    if not isinstance(extra, dict):
        # The record's keys with no column of their own, which only an object can hold: any other value there is
        # read as text that does not parse is, as before Nov 30, 2026 (it cannot be merged into the record).
        if "extra_json" not in unread:
            unread["extra_json"] = f"extra_json holds {_json_kind(extra)}, not a JSON object"
        extra = {}
    for key, (column, convert) in _FIELDS.items():
        if key in _STRUCT_MAPS:
            pairs = row.get(column)
            if pairs is not None:
                refused = extra.pop(key) if isinstance(extra.get(key), dict) else None
                record[key] = _structs_back(pairs, refused)
            elif row.get(_JSON_COLUMNS[key]) is not None:
                value = _text_back(row, _JSON_COLUMNS[key], unread)
                if _JSON_COLUMNS[key] not in unread:
                    record[key] = value
            continue
        if key == "probe":
            if row.get(column) is not None:
                _text_back(row, column, unread)  # said here when its text is not JSON
                if column not in unread:
                    record[key] = _probe_back(row)
            continue
        value = row.get(column)
        if value is None:
            if key in _ALWAYS and seq is None:
                record[key] = None
        elif convert in (_json, _ordered_json):
            value = _text_back(row, column, unread)
            if column not in unread:
                record[key] = value
        elif column in _MAP_COLUMNS:
            record[key] = {k: _plain(v) for k, v in value}  # an empty map stays a dict
        else:
            record[key] = _plain(value)
    # The typed identity columns win: a key of theirs in `extra_json` (which `record_to_row` never puts
    # there) is dropped, where it replaced the row's step, rank, attempt or run ID, and a scalar-only
    # row's `seq` and `record` come from its `seq` column alone.
    for key in (*_KEY_COLUMNS, *(_SCALAR_KEYS if seq is not None else ())):
        extra.pop(key, None)
    if extra:
        for key in (*_SPLIT, "scalars"):
            # The entries the column could not hold, beside those it did (wave AJ, A3; `scalars`
            # too since AQ5-D7), and the scalars it holds only rounded, exactly (`_scalars`): an entry
            # of the column's own name is replaced where it stands, so the record keeps its order.
            if key in record and isinstance(extra.get(key), dict):
                record[key] = {**record[key], **extra.pop(key)}
        record.update(extra)
    if unread:
        # Set last: a `columns_not_read` key that came in `extra_json` (a record written with that key from
        # outside) is replaced by what this row says, and is otherwise left as the plain value it is.
        record[COLUMNS_NOT_READ] = ColumnsNotRead(unread)
    return record


# The key a record read back from a part carries when a JSON-text column of its row (`JSON_OBJECT_COLUMNS`)
# held text that could not be read: text that does not parse, or JSON nested deeper than `jsontext.DEPTH_LIMIT`
# (a sender other than this SDK's can write either), and in `extra_json` any value that is not an object. A
# column that holds another JSON value (a list, a number, a string, null), as the server's folder route and every
# older SDK store a record's non-object `checkpoint`, `data`, `system` or `probe`, is the record's value and is
# read back as it is, with no mark. Its value is a `ColumnsNotRead`, the column to why. The record's fields that column holds are then absent, as the server's
# Rust detectors read such a row (no checkpoint on that record, say), and the rest of the row is read. The
# detectors list the kinds that read that column as not checked on such records (`evidence.COLUMN_KINDS`,
# the `columns_not_read` entry of `not_checked`). Before Nov 30, 2026 the reader raised there, and a store
# holding such a row could not be read at all.
COLUMNS_NOT_READ = "columns_not_read"
# The columns that hold JSON text, in both row layouts (protocol 4's `layers_json` and
# `moe_stats_json` among them).
JSON_OBJECT_COLUMNS = ("extra_json", "layers_json", "moe_stats_json", "probe_json", "data_json", "checkpoint_json",
                       "system_json")


class ColumnsNotRead(dict):
    """The mark `row_to_record` puts on a record under `COLUMNS_NOT_READ`: column to why. Only this type is read as
    the mark: a record that carries a plain `columns_not_read` (a `.jsonl` line written with that key by hand)
    holds an unknown key like any other, which no rule reads."""


def _text_back(row: Mapping[str, Any], column: str, unread: dict[str, str]) -> Any:
    """`row[column]` parsed as JSON, whatever value it holds, or None with `unread[column]` saying why when it is
    text that does not parse or nests too deep (`jsontext.loads`)."""
    try:
        return _json_loads(row[column])
    except (TypeError, ValueError) as error:
        unread[column] = f"{column} is not JSON text ({type(error).__name__}: {str(error)[:120]})"
        return None


def _json_kind(value: Any) -> str:
    return {list: "a list", str: "a string", bool: "a boolean", type(None): "null"}.get(type(value), "a number")


def _structs_back(pairs: Iterable[tuple[str, Any]], refused: Mapping[str, Any] | None) -> dict[str, Any]:
    """A struct map read back in its stored order: each struct without its null fields, an entry's
    refused fields merged into it, a null struct replaced by the entry it held the place of, and a name
    the map does not hold appended (section 1.4)."""
    value: dict[str, Any] = {}
    for name, entry in pairs:
        value[name] = None if entry is None else {k: _plain(v) for k, v in entry.items() if v is not None}
    for name, more in (refused or {}).items():
        if isinstance(value.get(name), dict) and isinstance(more, dict):
            value[name] = {**value[name], **more}
        else:
            value[name] = more
    return value


def _probe_back(row: Mapping[str, Any]) -> Any:
    """The probe from `probe_json`, with `histograms` put back first, as the capture writes it, and each
    module's `map` back on its entry (section 2.4). A row of protocol 4's layout has the whole probe in
    `probe_json`."""
    probe = _json_loads(row["probe_json"])
    if not isinstance(probe, dict):
        return probe
    histograms = row.get("probe_histograms")
    if histograms is not None:
        probe = {"histograms": {name: {"lo": _plain(h["lo"]), "hi": _plain(h["hi"]), "counts": list(h["counts"]),
                                       "nonfinite": h["nonfinite"]} for name, h in histograms}, **probe}
    maps = row.get("probe_maps")
    if maps is not None:
        attention = probe.get("attention")
        if not isinstance(attention, dict):
            attention = probe["attention"] = {}
        for label, grid in maps:
            entry = attention.get(label)
            attention[label] = {**(entry if isinstance(entry, dict) else {}), "map": [[_plain(v) for v in r] for r in grid]}
    return probe


_MAP_COLUMNS = frozenset(
    {"scalars", "grad_norms", "weight_norms", "update_rms", "moe_top_k", "moe_counts", "replica_spread"}
)


# --- The local file and its offset ----------------------------------------------------


def offset_path(jsonl_path: str | Path) -> Path:
    """`<run_id>.rank<rank>.jsonl` -> `<run_id>.rank<rank>.offset`; the gzip form's
    `<run_id>.rank<rank>.jsonl.gz` -> the same `<run_id>.rank<rank>.offset` (one stem for both forms,
    `sink.records_stem`). Another name has its last suffix replaced, as before."""
    if is_records_path(jsonl_path):
        return beside_records(jsonl_path, ".offset")
    return Path(jsonl_path).with_suffix(".offset")


# The offset file says how many bytes of the local file the server stored, and also which
# server (its address, the run and the rank) and which file: a digest of the file's first bytes
# and of the bytes just before the offset. An append-only file never changes those bytes, so a
# sender resumes at the offset only when the server (its store, or for a server that names none its
# address; see below), the run, the rank and both digests match;
# anything else (another server, a file deleted and written again, a file rewritten in place,
# a file shorter than the offset, an offset file from before the binding) sends the file again
# from its start, which is safe because the server drops the steps it already has. The file's
# inode is not part of it: a copy of the same bytes resumes, which is right, and a new file under
# the same inode is told apart by its bytes.
#
# Which store it is (L3). A server that names its store returns `store_id` with each ack
# (`{"end_byte_offset": N, "store_id": "..."}`), and the offset file keeps it. The saved offset is
# then bound to the store, not to the address: before a stream reuses a saved offset its first
# message is an empty batch, and the answer to it names the store. The same store reached at
# another address resumes; another store (wiped or replaced behind the same address), or an offset
# saved before the server named its store, sends the file again from its start, said once per
# sender. A server whose ack has no `store_id` (built before it) is bound to the address, as before.
# W&B asks the server for its record of the run before it resumes a file stream
# (`wandb/core/internal/runbranch/resume.go`, `processAllOffsets`); the empty first batch is how
# this sender asks, with nothing but the ack the server already sends.
OFFSET_VERSION = 2
HEAD_BYTES = 64 * 1024
# The longest line of a plain records file the sender reads: no longer one fits the server's largest message
# (`MAX_MESSAGE_BYTES` in server/src/server.rs, 64 MiB), so the sender waits at it as at a line with no newline yet.
LINE_BYTES_CAP = 64 * 1024 * 1024
TAIL_BYTES = 4 * 1024


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _windows(path: Path, offset: int) -> tuple[bytes, bytes]:
    """`path`'s first `min(offset, HEAD_BYTES)` bytes and the `TAIL_BYTES` before `offset`.
    Raises OSError, or ValueError when the file is shorter than `offset`."""
    with open(path, "rb") as file:
        head = file.read(min(offset, HEAD_BYTES))
        start = max(0, offset - TAIL_BYTES)
        file.seek(start)
        tail = file.read(offset - start)
    if len(tail) != offset - start or len(head) != min(offset, HEAD_BYTES):
        raise ValueError(f"{path.name} is shorter than {offset} bytes")
    return head, tail


def file_identity(path: Path, offset: int) -> dict[str, str]:
    """What the offset file keeps of `path` at `offset`: the digests of its first bytes and of
    the bytes just before the offset."""
    head, tail = _windows(path, offset)
    return {"head": _digest(head), "tail": _digest(tail)}


def read_binding(path: Path) -> dict[str, Any]:
    """The offset file as written by `write_offset`: `{"offset": int, ...}`, with the
    destination and file identity when it has them. `{"offset": 0}` when there is none."""
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return {"offset": 0}
    try:
        document = _json_loads(text) if text else 0
    except ValueError:
        return {"offset": 0}
    if isinstance(document, dict):
        offset = document.get("offset")
        if isinstance(offset, int) and not isinstance(offset, bool) and offset >= 0:
            return document
        return {"offset": 0}
    if isinstance(document, int) and not isinstance(document, bool):
        return {"offset": max(0, document)}  # an offset file from before the binding
    return {"offset": 0}


def _store_of(document: Mapping[str, Any]) -> str | None:
    """The store ID that an ack or an offset file names: a non-empty string, else None."""
    store_id = document.get("store_id")
    return store_id if isinstance(store_id, str) and store_id else None


def _left_out_of(document: Mapping[str, Any]) -> int:
    """The lines of the run left out before the offset, as an offset file keeps them
    (`FlightSender.left_out_lines`): an integer of 0 or more, else 0 (a file written before the key)."""
    value = document.get("left_out", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _refused_of(document: Mapping[str, Any]) -> int:
    """The batches refused for good before the offset, as an offset file keeps them (`FlightSender.refused_in_file`):
    an integer of 0 or more, else 0 (a file written before the key)."""
    value = document.get("refused", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _verdicts_of(document: Mapping[str, Any]) -> dict[str, int]:
    """The records answered with a verdict other than stored or replayed before the offset, by kind, as an offset
    file keeps them (`FlightSender.verdicts_in_file`): the kinds with an integer above 0, else none (a file written
    before the key)."""
    value = document.get("verdicts")
    if not isinstance(value, dict):
        return {}
    return {kind: n for kind, n in value.items() if isinstance(kind, str) and kind not in ("stored", "replayed")
            and isinstance(n, int) and not isinstance(n, bool) and n > 0}


def _count_of(document: Mapping[str, Any], key: str) -> int:
    """An integer of 0 or more an offset file keeps under `key` (`rows`, `accounted`), else 0."""
    value = document.get(key, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _source_of(document: Mapping[str, Any]) -> str | None:
    """The source ID an offset file keeps: 64 lowercase hex digits, else None."""
    value = document.get("source_id")
    if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
        return value
    return None


def read_offset(path: Path) -> int:
    return read_binding(path)["offset"]


def write_offset(path: Path, offset: int, binding: Mapping[str, Any] | None = None) -> None:
    """Write and rename, so a crash leaves either the old offset or the new one. The scratch
    file is named for this process and thread, so two writers in one directory (a live sender
    and a `send_file` of the same file, say) never write into each other's scratch file.
    Without `binding` the offset names no server and no file, and a sender reading it starts
    again from the start of the file."""
    text = json.dumps({"version": OFFSET_VERSION, "offset": offset, **binding}) if binding else f"{offset}"
    tmp = thread_scratch_path(path)
    try:
        tmp.write_text(text + "\n", encoding="ascii")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_lines(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[bytes], int]:
    """Up to `max_lines` complete lines starting at byte `offset`, and the offset just after
    them. A trailing line with no newline yet is never returned: the writer may still be in
    the middle of it. One line longer than `max_bytes` is returned alone, and one longer than `LINE_BYTES_CAP` never.

    A `.jsonl.gz` file is read a whole member at a time (`read_batch`): the offset counts the file's
    bytes and is always a member's start, so `max_lines` and `max_bytes` are reached at the end of
    the member that reaches them, and a member still being written is no new line yet."""
    return read_batch(path, offset, max_lines, max_bytes)[:2]


def read_batch(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[bytes], int, bytes]:
    """`read_lines`, and the file's bytes those lines were read from, `[offset, end)`: the lines and
    their newlines for a plain file, the members' own (compressed) bytes for a `.jsonl.gz` file, which
    the offset file's identity windows are taken over (`FlightSender._sent`). A gzip member cut short
    is passed over once a member follows it, as one line that is not JSON (`sink.CUT_LINE`): the
    sender skips and counts it as it does a torn line (`skipped_lines`). `read_units`'s lines, joined."""
    units, end, raw = read_units(path, offset, max_lines, max_bytes)
    return [line for unit in units for line in unit.lines], end, raw


class Unit(NamedTuple):
    """One unit of a records file as the upload proof places it: a plain file's line (its byte range, newline
    included, and the line without it) or a gzip file's member (its range in the file's compressed bytes and the
    lines of its text, without their newlines). A cut member (`sink.CUT_LINE`'s bytes, from its start to the next
    complete member) is a unit of one line that is not JSON, `cut`."""

    start: int
    end: int
    lines: list[bytes]
    cut: bool = False


def read_units(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[Unit], int, bytes]:
    """`read_batch`'s read as units (`Unit`), in the file's order from `offset`, the offset after them and the
    file's bytes `[offset, end)`: the units tile that range. A plain file's units are its complete lines, a gzip
    file's its members as `sink.read_members` reads them (a member cut short and passed over is a unit of its own)."""
    if is_gzip_records(path):
        found: list[tuple[int, int, bytes, bool]] = []
        try:
            with open(path, "rb") as file:
                got = read_members(file, offset, os.fstat(file.fileno()).st_size, most_bytes=max_bytes,
                                   most_lines=max_lines, units=found)
                if got.end <= offset:
                    return [], offset, b""
                file.seek(offset)
                raw = file.read(got.end - offset)
        except OSError:
            return [], offset, b""
        if len(raw) != got.end - offset:
            return [], offset, b""
        return [Unit(start, end, text.split(b"\n")[:-1], cut) for start, end, text, cut in found], got.end, raw
    lines, end = _read_plain_lines(path, offset, max_lines, max_bytes)
    units, at = [], offset
    for line in lines:
        units.append(Unit(at, at + len(line) + 1, [line]))
        at += len(line) + 1
    return units, end, b"".join(line + b"\n" for line in lines)


def unit_places(units: Iterable[Unit]) -> list[tuple[int, int, int, int, bytes]]:
    """Each line of `units` with its place: `(start, end, line, lines, the line's bytes)`, `line` its index in its
    unit and `lines` the unit's count of lines."""
    return [(unit.start, unit.end, index, len(unit.lines), line)
            for unit in units for index, line in enumerate(unit.lines)]


def record_sha256(line: bytes) -> bytes:
    """A record's hash in the upload proof: SHA-256 over its line's bytes without the final newline."""
    return hashlib.sha256(line[:-1] if line.endswith(b"\n") else line).digest()


def first_unit_id(units: list[Unit], raw: bytes, start: int) -> str | None:
    """The source ID (hex SHA-256 of the file's first unit: its first line with the newline, or its first member's
    bytes) when `units` and their bytes `raw` begin at the file's start, else None."""
    if start != 0 or not units or units[0].start != 0 or len(raw) < units[0].end:
        return None
    return _digest(raw[:units[0].end])


def source_id_of(path: str | Path) -> str | None:
    """The source ID of the records file at `path` (see `first_unit_id`), read from the file: None while it has no
    complete first unit, or when it cannot be read."""
    path = Path(path)
    try:
        if is_gzip_records(path):
            found: list[tuple[int, int, bytes, bool]] = []
            with open(path, "rb") as file:
                read_members(file, 0, os.fstat(file.fileno()).st_size, most_bytes=1, most_lines=1, units=found)
                if not found:
                    return None
                file.seek(0)
                first = file.read(found[0][1])
            return _digest(first) if len(first) == found[0][1] else None
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            while True:
                block = file.read(1 << 20)
                if not block:
                    return None  # no complete first line yet
                cut = block.find(b"\n")
                if cut >= 0:
                    digest.update(block[: cut + 1])
                    return digest.hexdigest()
                digest.update(block)
    except OSError:
        return None


def _source_in(head: bytes, gzip: bool) -> str | None:
    """The source ID when the file's first bytes `head` (the identity window the offset file's `head` digest is
    taken over) hold the whole first unit, else None. For a gzip file only a first member that is complete there:
    where a cut member's end falls is decided by the members after it, which the window may not hold whole."""
    if not head:
        return None
    if not gzip:
        cut = head.find(b"\n")
        return _digest(head[: cut + 1]) if cut >= 0 else None
    import io

    found: list[tuple[int, int, bytes, bool]] = []
    try:
        read_members(io.BytesIO(head), 0, len(head), most_bytes=1, most_lines=1, units=found)
    except Exception:  # noqa: BLE001  the file is read instead
        return None
    if not found or found[0][3]:
        return None
    return _digest(head[: found[0][1]])


def _read_plain_lines(path: Path, offset: int, max_lines: int, max_bytes: int) -> tuple[list[bytes], int]:
    """`read_lines` of a plain `.jsonl` file."""
    try:
        with open(path, "rb") as file:
            file.seek(offset)
            data = file.read(max_bytes)
            if b"\n" not in data:
                if len(data) < max_bytes:
                    return [], offset
                more = file.read(max(0, LINE_BYTES_CAP - len(data)))  # a line past max_bytes: read through its newline
                cut = more.find(b"\n")
                if cut < 0:
                    return [], offset  # no newline yet, or a line too long to send: waited at, never read whole
                data += more[: cut + 1]
    except OSError:
        return [], offset
    lines = data.split(b"\n")[:-1][:max_lines]  # the last piece is the incomplete tail
    return lines, offset + sum(len(line) + 1 for line in lines)


def parse_lines(
    lines: Iterable[bytes], run_id: str, places: list[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """The step records among `lines`, and how many lines were skipped. A line is skipped
    when it is not a JSON object of this run: for example what a killed process left before the
    next process appended to the same file. `places`, when given, gets the index in `lines` of
    each record returned.

    Whether a record's `step` is valid is `rows_to_send`'s to decide, by `identity.check` (wave AG):
    before, a line of this run whose `step` was not an integer was skipped here, and nothing said."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = _json_loads(line)
            ok = isinstance(record, dict) and record.get("run_id") == run_id
        except ValueError:
            ok = False
        if ok:
            records.append(record)
            if places is not None:
                places.append(index)
        else:
            skipped += 1
    return records, skipped


# The identity fields the sender checks before it sends a line (`WAVE_AF_CONTRACT.md` section 10).
# Not `schema_version`: a version the server does not read is sent, for the server to count (RS10).
SENDER_FIELDS = ("rank", "attempt", "step")
# A line of record version 2, which this package reads as the scalar-only record alone, is checked
# with its `schema_version` too (wave AO, BUG-02): `identity.check` then refuses one with no
# `"record": "scalars"`, and one whose `seq` is not an integer of 0 or more that Int64 holds. Sent, such a line was a
# step row of `record_version` 2 with a null `seq`, which a server stored as a training step in a
# part every Python reader then refused.
_SCALAR_FIELDS = ("schema_version", *SENDER_FIELDS)


def _sender_fields(record: Mapping[str, Any]) -> tuple[str, ...]:
    """The identity fields `rows_to_send` checks on `record`: `SENDER_FIELDS`, and `schema_version`
    too when the record says it is of the scalar-only record's version."""
    version = record.get("schema_version") if isinstance(record, Mapping) else None
    return _SCALAR_FIELDS if type(version) is int and version == SCALAR_VERSION else SENDER_FIELDS
_KEY_DEFAULTS = {"schema_version": 0, "rank": 0, "attempt": 0}


def _unheld_key(record: Mapping[str, Any], schema: Any) -> tuple[str, Any]:
    """The key column whose value made Arrow refuse `record`'s row, and that value: a value that
    is not an integer (or not text for `run_id`), or one too large for its column."""
    for key in _KEY_COLUMNS:
        value = record.get(key, _KEY_DEFAULTS.get(key, MalformedRecordError.ABSENT))
        if key == "run_id":
            if not isinstance(value, str) or not _fits(value, schema.field(key).type):
                return key, value
        elif isinstance(value, bool) or not isinstance(value, int) or not _fits(value, schema.field(key).type):
            return key, value
    if is_scalar_record(record):
        try:
            _seq(record)
        except MalformedRecordError as error:
            return error.field, error.value
    return "a key column", None


def rows_to_send(
    records: Iterable[Mapping[str, Any]], schema: Any, moved: list[tuple[int, str]] | None = None,
    refused: list[tuple[int, str, Any]] | None = None,
) -> tuple[Any, list[int], int]:
    """`records` as one record batch of `schema`, the training steps it holds, and how many records were
    left out for a key: a `rank`, `attempt` or `step` that `identity.check` does not take (negative,
    not an integer, or a missing `step`; wave AG, `WAVE_AF_CONTRACT.md` section 10), a record of version 2
    that is not a whole scalar-only record (no `"record": "scalars"`, or no valid `seq`; wave AO), or a key
    column whose value cannot be stored (a null or a string where a key column needs an integer,
    an integer too large for its column). Such a line is skipped and counted like a line that is
    not JSON, and the lines after it are sent. Were it kept, every retry would start again at it
    and the sender would never get past it: the server refuses a whole batch holding a negative
    `attempt` or `rank`, with no range to move past. `refused`, when given, gets `(index in
    records, field, value)` for each record left out, so the sender can say which line it was. A
    `schema_version` the server does not read is sent, for the server to count (RS10).
    (A NaN inside a nested object is sent as "nan", L20.)

    Any other field whose value cannot be stored in its column goes in `extra_json` with the rest
    of the row sent (lane AD4; before, the whole step was left out), and `(step, key)` is added to
    `moved`: the server reads such a value as absent from its column, and the sender says so.

    The rows are `_row`'s, so a valid record's row is what `record_to_row` makes of it. The steps returned,
    the batch's `min_step` and `max_step`, are the training rows' alone: a scalar-only row (`seq` set) is in
    the batch but never one of its steps, so a batch of scalar-only rows alone has none and sends null for
    both, as a batch with no steps does (the owner, Nov 24, on lane AL-1's decision 6)."""
    import pyarrow as pa

    def strict(record: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]] | None:
        """The row with every field Arrow refuses moved to `extra_json`, and those fields' keys;
        None if a key column is refused."""
        keys: list[str] = []
        try:
            row = _row(record, schema, keys)
            pa.RecordBatch.from_pylist([row], schema=schema)
        except Exception:  # noqa: BLE001  a key column the schema cannot hold: the line is skipped
            return None
        return row, keys

    def leave_out(index: int, record: Mapping[str, Any], field: str | None = None, value: Any = None) -> None:
        if refused is not None:
            try:
                if field is None:
                    field, value = _unheld_key(record, schema)
                refused.append((index, field, value))
            except Exception:  # noqa: BLE001  naming the line never costs the batch
                refused.append((index, "a key column", None))

    kept: list[tuple[int, Mapping[str, Any], dict[str, Any], list[str]]] = []
    skipped = 0
    for index, record in enumerate(records):
        try:
            check(record, None, _sender_fields(record))
        except MalformedRecordError as error:
            skipped += 1
            leave_out(index, record, error.field, error.value)
            continue
        keys: list[str] = []
        try:
            kept.append((index, record, _row(record, None, keys), keys))
        except Exception:  # noqa: BLE001  any value that cannot be converted is the line's, not the stream's
            found = strict(record)
            if found is None:
                skipped += 1
                leave_out(index, record)
            else:
                kept.append((index, record, *found))
    try:
        batch = pa.RecordBatch.from_pylist([row for _, _, row, _ in kept], schema=schema)
    except Exception:  # noqa: BLE001  find the rows Arrow refuses, one at a time
        alone = []
        for index, record, row, keys in kept:
            try:
                pa.RecordBatch.from_pylist([row], schema=schema)
            except Exception:  # noqa: BLE001
                found = strict(record)
                if found is None:
                    skipped += 1
                    leave_out(index, record)
                    continue
                row, keys = found
            alone.append((index, record, row, keys))
        kept = alone
        batch = pa.RecordBatch.from_pylist([row for _, _, row, _ in kept], schema=schema)
    if refused is not None:
        refused.sort(key=lambda item: item[0])
    rows = [row for _, _, row, _ in kept]
    if moved is not None:
        moved.extend((row["step"], key) for _, _, row, keys in kept for key in keys)
    return batch, [row["step"] for row in rows if row["seq"] is None], skipped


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


def refusal_outcome(ack: Any, refused: Any, batches: Mapping[int, int], acked: int) -> tuple[int, bool]:
    """What a message that refuses a batch, `{"end_byte_offset": ack, "refused": {"start_byte_offset": S,
    "end_byte_offset": E}}`, does to a sender whose confirmed offset is `acked` and whose batches sent and not yet
    confirmed are `batches` (end -> start): the offset it confirms (one at or below `acked` moves nothing), and
    whether the refusal is counted, when the sender saves E and goes on past it. E is the end of the batch the server
    refused; `ack` is what the server has acknowledged to this stream, 0 when nothing (a server before protocol 8 gave
    what it held of the rank after every earlier stream, refused bytes included). The one
    rule, held by a table test (`test_rs10_sender.py`):

    - The ack confirms at most up to S.
    - A range that covers no byte of the batch the server refused confirms nothing of it: an empty range (S == E,
      the server's answer when its offset already reaches the batch's end, met on Dec 4, 2026 by a sender that
      started again from byte 0 with no offset file) holds the ack to that batch's start, and a range that ends at no
      batch of this sender's (wholly outside them) holds it to the start of the first batch it would reach into. Its
      bytes are then sent again at the backoff, which the outage line says once, and the close returns False.
    - A range that names bytes of one of this sender's batches, from S within the batch to its end E, is counted when
      S is the confirmed offset once the ack is taken: the whole batch, or its tail when the server holds the bytes
      before S (a sender with no offset file whose first batch reaches past what the server holds). The sender then
      goes on from E.
    - Anything that cannot be read confirms nothing and counts nothing."""
    try:
        start, end = refused["start_byte_offset"], refused["end_byte_offset"]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (ack, start, end)):
            return acked, False
    except Exception:  # noqa: BLE001  not a range
        return acked, False
    confirm = min(ack, start)
    began = batches.get(end)
    if began is None:  # the range names no batch of this sender: nothing of any batch is confirmed
        confirm = min([confirm, *(b for b in batches.values() if b < confirm)])
    elif end <= start:  # an empty range at the refused batch's end: nothing of that batch is confirmed
        confirm = min(confirm, began)
    counts = began is not None and began <= start < end and start == max(acked, confirm)
    return confirm, counts


class BatchRefused(ConnectionError):
    """The stream ended because the server refused a batch for good and named its byte range (RS10):
    the sender's `last_error` after such a stream. Its bytes are not sent again."""


class OlderServer(ConnectionError):
    """The server refused the stream's batch metadata version (`SCHEMA_VERSION`): it speaks an older
    protocol than this tensorquill (`WAVE_AL_CONTRACT.md` section 5; D6). The sender's `last_error` while
    it does, said once on stderr. Nothing is acknowledged, so every line stays in the local file and
    goes once the server is upgraded; the sender keeps trying."""


class KeepAliveUnanswered(ConnectionError):
    """The server answered none of `KEEPALIVE_MISSED` keep-alives in a row on a quiet stream (the contract's point 9):
    the stream is taken as dead (a proxy between may have cut it without a word) and the sender opens another
    through its usual path, from the confirmed offset. The sender's `last_error` then; said once per sender."""


def keepalive_seconds_from_env() -> float:
    """The keep-alive interval `KEEPALIVE_ENV` sets: a number of seconds of 0 or more (0 turns the keep-alive off), or
    `KEEPALIVE_SECONDS` when it is not set. A value that is not such a number is said once here and passed over."""
    text = os.environ.get(KEEPALIVE_ENV)
    if text is None or not text.strip():
        return KEEPALIVE_SECONDS
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        _say(f"tensorquill: {KEEPALIVE_ENV}={text!r} is not a number of seconds of 0 or more, so a quiet stream's "
             f"keep-alive is sent after {KEEPALIVE_SECONDS:g} s, as by default (0 turns it off).", stacklevel=3)
        return KEEPALIVE_SECONDS
    return _keepalive_floor(value, f"{KEEPALIVE_ENV}={text!r}", 4)


def _keepalive_floor(value: float, named: str, stacklevel: int) -> float:
    """`value` (a number of seconds of 0 or more), raised to `KEEPALIVE_FLOOR` when it is positive and below it,
    which is said."""
    if 0 < value < KEEPALIVE_FLOOR:
        _say(f"tensorquill: {named} is below the keep-alive's floor of {KEEPALIVE_FLOOR:g} s, so a quiet stream's "
             f"keep-alive is sent after {KEEPALIVE_FLOOR:g} s (0 turns it off).", stacklevel=stacklevel)
        return KEEPALIVE_FLOOR
    return value


class OverTheLimit(ConnectionError):
    """A sender whose rank or world size the server refuses (over `MAX_EXPECTED_RANKS`, the server's
    `watchdog::MAX_RANKS`): its `last_error` from the start. It opens no connection and starts no
    thread, and `close()` returns False at once (wave AR, lane AR-7)."""


class MalformedBatch(ConnectionError):
    """The server ended the stream because it could not decode a record batch this sender sent
    (`INVALID_ARGUMENT` with `MALFORMED_BATCH`; wave AR, lane AR-4's guard). The sender's `last_error`
    while it does, said once on stderr on a line of its own (lane AR-7). Not a refusal for good: the
    server could not read the rows, so the same bytes are sent again at the backoff, from the last
    confirmed offset, and the local file keeps every line."""


# The server's message for a record batch its Arrow IPC reader cannot decode: `MALFORMED_BATCH` in
# `server/src/ingest.rs`, held equal to it by `test_sender_malformed_batch.py`.
MALFORMED_BATCH = ("a malformed record batch, which the Arrow IPC reader cannot decode (its header names bytes or a "
                   "layout its body does not hold); nothing of it is stored and the stream ends here")


# A server's refusal of a batch metadata version it does not read, in either wording: a protocol 4
# server's singular "this server reads version 1", or a protocol 5 server's plural "this server reads
# versions 1 and 2" (both pinned in `tests/fixtures/wave_al/refusal.json`, which the server's own test
# reads too).
_REFUSED_VERSION = re.compile(r"schema_version (-?\d+) is not supported; this server reads versions? "
                              r"(\d+(?:(?:, | and )\d+)*)")


def _older_server_reads(text: str, sent: int = SCHEMA_VERSION) -> str | None:
    """The batch metadata versions a server reads, as its refusal lists them ("1", "1 and 2"), when
    `text` holds its refusal of version `sent` (`ingest.rs`: "schema_version N is not supported; this
    server reads versions 1 and 2", or a protocol 4 server's "... reads version 1", sent as
    INVALID_ARGUMENT); else None."""
    for found in _REFUSED_VERSION.finditer(text):
        if int(found.group(1)) == sent:
            return found.group(2)
    return None


# The start of the server's refusal of a stream's run ID (`parse_descriptor` in `server/src/ingest.rs`, sent as
# INVALID_ARGUMENT at the stream's first message): an ID that holds a character other than letters, digits, '-', '_'
# and '.', or more than the server's limit of bytes. Held equal to the server's text by `test_sender_refused_run_id.py`.
RUN_ID_REFUSED = "run_id may hold only letters, digits, '-', '_' and '.'"


class RunIdRefused(ConnectionError):
    """The server refused this stream's run ID (`RUN_ID_REFUSED`): a refusal for good, which no retry can change,
    since every stream of the sender names the same run. The sender's `last_error` once it has stopped: said once on
    stderr, nothing more is sent, the local file keeps every line, and `close()` returns False and adds no line.
    Other refusals of the same status (a batch the server cannot decode, a batch metadata version it does not read)
    are retried as before, and so is every transient failure (UNAVAILABLE, RESOURCE_EXHAUSTED, a wrong token)."""


class ProxyUnusable(ConnectionError):
    """The proxy variable gRPC would send this stream through holds a host that is not a plain host:port after its
    user part (`_grpc_proxy_unusable`): a refusal for good, as for a refused run ID. The sender opens no connection,
    says the sentence once (`proxy_unusable_words`, the variable's name only), stops, and `close()` returns False;
    the local file keeps every line. The heartbeat sends no beat. Its text is the sentence alone."""


class LocalFileUnreadable(OSError):
    """The local `.jsonl` file cannot be read: it was deleted or moved, or is not readable.
    This is not "nothing left to send": `close()` returns False and says so."""


class ConnectionClosedAtOnce(ConnectionError):
    """The server closed the connection as soon as it was accepted, before HTTP/2 began: what a tensorquill-server
    does with a Flight connection past its `--max-connections` cap, and says on its own stderr. Read from gRPC's text
    alone (`_closed_at_once`), so a peer that closes every connection at once for another reason (a proxy or tunnel
    whose server behind it is down, no Flight server behind that address, `grpc://` sent to a TLS port) reads the
    same, and the words say so. Not a refusal for good:
    the sender tries again at its backoff and says it in its outage's line (once an outage), the heartbeat tries again
    at its interval and says it once, and it is their `last_error` while it lasts. Training is not affected and the local file keeps every line."""


# How gRPC words a connection the peer closed before HTTP/2 began, when every address failed that way. Seen against a
# tensorquill-server at its cap with pyarrow 26.0.1 on macOS (Dec 4, 2026): "Socket closed" for the stream's put and
# "recvmsg:Connection reset by peer" for a heartbeat. Nothing listening at all, a server down, is "Connection refused".
_CLOSED_AT_ONCE_WORDS = ("Socket closed", "Connection reset by peer", "Broken pipe", "End of TCP stream")


def _closed_at_once(endpoint: str, *texts: str) -> ConnectionClosedAtOnce | None:
    """A `ConnectionClosedAtOnce` when one of `texts` (an error's text, and what the ack reader or a writer's close met)
    says every address of `endpoint` closed the connection at once, else None. Never raises."""
    try:
        if not any("failed to connect to all addresses" in text and any(words in text for words in _CLOSED_AT_ONCE_WORDS)
                   for text in texts):
            return None
        return ConnectionClosedAtOnce(
            f"the server at {endpoint} closed the connection as soon as it was accepted, as a tensorquill-server does "
            "past its --max-connections cap (a rank holds two connections, its stream and its heartbeat; the server's "
            "stderr says so), as a proxy or tunnel (ssh -L, kubectl port-forward, a load balancer) does when the server "
            "behind it is down, or as something there that is not a Flight server of this scheme does")
    except Exception:  # noqa: BLE001  explaining a failure must never be one
        return None


# --- The sender ------------------------------------------------------------------------


def _location(endpoint: str) -> str:
    if endpoint.startswith("grpc://"):
        return endpoint
    if endpoint.startswith("grpcs://"):
        return "grpc+tls://" + endpoint[len("grpcs://") :]
    raise ValueError(f"endpoint must be grpc://host:port or grpcs://host:port, got {endpoint!r}")


def _host_and_port(location: str) -> tuple[str, int | None]:
    """The host and port of a `grpc://` or `grpc+tls://` location as written (`[::1]` as `::1`), the port None
    when none is written or it is not a number."""
    rest = location.split("://", 1)[-1].split("/", 1)[0]
    if rest.startswith("["):
        host, _, after = rest[1:].partition("]")
        port_text = after[1:] if after.startswith(":") else ""
    else:
        host, _, port_text = rest.rpartition(":") if ":" in rest else (rest, "", "")
    return host, int(port_text) if port_text.isdigit() else None


def _is_loopback(host: str) -> bool:
    """Whether `host` is loopback as written, decided from its text alone and the same on every Python (the
    `ipaddress` module's answers changed between versions, for an IPv4-mapped address in 3.13): after one pair of
    brackets and one final dot are taken off and the text is lower-cased, the name `localhost`; an IPv4 address of
    127.0.0.0/8 written as four decimal numbers of 0 to 255 with no leading zero; `::1`; or an IPv4-mapped IPv6
    address (`::ffff:a.b.c.d` or `::ffff:7f00:1`) whose IPv4 part is in 127.0.0.0/8. Nothing is looked up: a name
    that merely starts with one (`localhost.example`, `127.0.0.1.example`), one with a user part (`127.0.0.1@evil`)
    or a zone (`::1%lo0`), the unspecified `0.0.0.0` and a name that resolves to loopback are not."""
    text = host.strip().lower() if isinstance(host, str) else ""
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text.endswith("."):
        text = text[:-1]
    if text == "localhost":
        return True
    four = _ipv4(text)
    if four is not None:
        return four[0] == 127
    if ":" not in text or "%" in text or not all(c in "0123456789abcdef:." for c in text):
        return False
    import ipaddress

    try:
        packed = ipaddress.IPv6Address(text).packed  # parsing only; the decision is made here, from the bytes
    except ValueError:
        return False
    if packed == bytes(15) + b"\x01":
        return True
    return packed[:12] == bytes(10) + b"\xff\xff" and packed[12] == 127


def _ipv4(text: str) -> tuple[int, ...] | None:
    """The four numbers of a dotted IPv4 address written in decimal (0 to 255, no leading zero), else None."""
    parts = text.split(".")
    if len(parts) != 4 or not all(p.isdigit() and p.isascii() and (p == "0" or not p.startswith("0")) and len(p) <= 3
                                  for p in parts):
        return None
    numbers = tuple(int(p) for p in parts)
    return numbers if all(n <= 255 for n in numbers) else None


# What gRPC's URI parser takes (src/core/util/uri.cc at grpc v1.81.1, the gRPC pyarrow 26.0.1 carries): a scheme of
# letters, digits, "+", "-" and "." that starts with a letter; a query or fragment of RFC 3986's unreserved and
# sub-delims characters, ":", "@", "/", "?" and "%".
_SCHEME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-.")
_QUERY_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~!$&'()*+,;=:@/?%")
# What absl::StripAsciiWhitespace and absl::SimpleAtoi take for blanks.
_ASCII_BLANKS = " \t\n\v\f\r"

PROXY_VARIABLES = ("grpc_proxy", "https_proxy", "http_proxy")
# gRPC's address proxy (`HttpProxyMapper::MapAddress`): an address and port, used for an endpoint whose resolved
# address is in the second variable's list; both read in upper case only.
ADDRESS_PROXY_VARIABLE = "GRPC_ADDRESS_HTTP_PROXY"
ADDRESS_PROXY_ENABLED_VARIABLE = "GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES"


class _ProxyValue(NamedTuple):
    """A proxy URL as gRPC's `URI::Parse` reads it (`_grpc_uri`): its scheme, lower-cased; the authority as written,
    from after "//" to the first "/", "?" or "#" (None without "//"); and the text after the authority."""
    scheme: str
    authority: str | None
    after: str


def _grpc_uri(text: str) -> _ProxyValue | None:
    """`text` as gRPC 1.81.1's `URI::Parse` reads it, or None when that parser refuses it, which is when gRPC writes
    "cannot parse value of 'http_proxy' env var ... from uri '<the whole value>'" to standard error for each
    connection: no ":" or one at the start (no scheme); a scheme with a character other than letters, digits, "+",
    "-" and ".", or that does not start with a letter; a "?" followed by nothing before the end or a "#" (an empty
    query); a query or a fragment with a character outside `_QUERY_CHARS` (a blank, "^", a second "#"). The authority
    and the path are not checked. Each rule is held by a run against gRPC (`tests/test_proxy_values_grpc_refuses.py`)."""
    colon = text.find(":")
    if colon <= 0:
        return None
    scheme = text[:colon]
    if any(c not in _SCHEME_CHARS for c in scheme) or not ("A" <= scheme[0] <= "Z" or "a" <= scheme[0] <= "z"):
        return None
    remaining = text[colon + 1:]
    authority = None
    if remaining.startswith("//"):
        remaining = remaining[2:]
        end = min([i for i in (remaining.find(c) for c in "/?#") if i >= 0] or [len(remaining)])
        authority, remaining = remaining[:end], remaining[end:]
    after = remaining
    end = min([i for i in (remaining.find(c) for c in "?#") if i >= 0] or [len(remaining)])
    remaining = remaining[end:]  # past the path, which is not checked
    if remaining.startswith("?"):
        query = remaining[1:].partition("#")[0]
        if not query or any(c not in _QUERY_CHARS for c in query):
            return None
        remaining = remaining[1 + len(query):]
    if remaining.startswith("#") and any(c not in _QUERY_CHARS for c in remaining[1:]):
        return None
    return _ProxyValue(scheme.lower(), authority, after)


def _percent_decoded(text: str) -> str:
    """`text` with each "%" and two hex digits decoded and the rest as it is, as gRPC's `URI::PercentDecode` does."""
    from urllib.parse import unquote

    return unquote(text, errors="replace")


def _grpc_proxy_variable(environ: Mapping[str, str]) -> str | None:
    """The proxy variable gRPC reads (`GetHttpProxyServer`): the first of `grpc_proxy`, `https_proxy`, `http_proxy`
    that is set, in lower case only, even when empty (an empty one means no proxy)."""
    return next((name for name in PROXY_VARIABLES if name in environ), None)


def _grpc_refuses_proxy(environ: Mapping[str, str]) -> bool:
    """Whether the proxy variable gRPC reads holds a value its URI parser refuses (`_grpc_uri`)."""
    variable = _grpc_proxy_variable(environ)
    return variable is not None and environ[variable] != "" and _grpc_uri(environ[variable]) is None


# A plain host and port, the only proxy host the SDK sends through when a proxy variable holds a user part: a DNS name
# of letters, digits, hyphens and dots (an IPv4 address among them), or an IPv6 address in brackets, and an optional
# ":" and port of digits.
_PLAIN_HOST = re.compile(r"(?:[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.?|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?")


def _plain_host(text: str) -> bool:
    """Whether `text` is a plain host and port (`_PLAIN_HOST`)."""
    return _PLAIN_HOST.fullmatch(text) is not None


def _decoded_twice(text: str) -> str:
    """`text` percent-decoded twice, as gRPC decodes the host it takes from a proxy variable: once parsing the
    variable (`URI::Parse`), again parsing that host as the channel's target (`ResolverRegistry`)."""
    return _percent_decoded(_percent_decoded(text))


def _grpc_proxy_unusable(location: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the proxy variable gRPC would send a channel to `location` through when the SDK refuses to use it,
    else None. The SDK then opens no channel (`ProxyUnusable`): with a host that is not a plain host:port gRPC can
    take part of the user and password for the proxy's host and print it, in its errors ("errors resolving
    alice:s3"), in a line of its own ("Error parsing URI(s). '...'") and in its trace, and no such value reached a
    proxy (`tests/test_proxy_gate.py` holds both against gRPC 1.81.1, pyarrow 26.0.1, Dec 5, 2026).

    Only when gRPC would use the variable: not for a loopback endpoint, an empty variable, a value gRPC's URI parser
    refuses (`_grpc_uri`; the channel turns the proxy off, `_proxy_channel_options`), a scheme other than `http`, no
    authority, or a host `no_grpc_proxy` or `no_proxy` keeps off; and only when the value, percent-decoded twice,
    holds an "@" (a user part, or a percent-encoded "@" gRPC decodes into its host). Refused then: an "@" after the
    authority as gRPC ends it (at the first "/", "?" or "#"), which a password with such a character not encoded
    makes and a proxy URL with an "@" in its path cannot be told from; or a host, after the authority's last "@",
    that is not a plain host:port as written (a plain one holds no "%", so it is the same decoded once or twice, as
    gRPC decodes it). Never raises."""
    try:
        env = os.environ if environ is None else environ
        host = _host_and_port(location)[0]
        variable = _grpc_proxy_variable(env)
        if not host or _is_loopback(host) or variable is None or not env[variable]:
            return None
        value = env[variable]
        parsed = _grpc_uri(value)
        if parsed is None or parsed.scheme != "http" or not parsed.authority or "@" not in _decoded_twice(value):
            return None
        name = host.lower().strip("[]")
        listed = env["no_grpc_proxy"] if "no_grpc_proxy" in env else env.get("no_proxy")
        if listed is not None and _address_included(_as_address(name), name, listed):
            return None
        where = parsed.authority.rpartition("@")[2]
        if "@" in parsed.after or not _plain_host(where):  # plain has no "%": decoding it once or twice changes nothing
            return variable
        return None
    except Exception:  # noqa: BLE001  a value that cannot be read is refused by gRPC's own rules
        return None


def _urllib_proxy_unusable(value: str) -> bool:
    """Whether the trigger refuses an http or https proxy URL urllib would use (`trigger.Trigger`): when urllib cannot
    read it (`urllib.request._parse_proxy` raises "proxy URL with no authority: '<the whole value>'", and urllib
    posts nothing then either); or when `value`, percent-decoded twice, holds an "@" and the host urllib takes,
    percent-decoded as `ProxyHandler` decodes it, is not a plain host:port (`_plain_host`; http.client then says
    "nonnumeric port: '<part of the password>'"). urllib ends the authority at the first "/" after the first "@", so
    a raw "/", "?" or "#" in a password is no refusal here. Never raises."""
    try:
        from urllib.request import _parse_proxy  # type: ignore[attr-defined]

        try:
            hostport = _parse_proxy(value)[3]
        except Exception:  # noqa: BLE001  urllib would raise with the whole value in its text, and post nothing
            return True
        if "@" not in _decoded_twice(value):
            return False
        return not hostport or not _plain_host(_percent_decoded(hostport))
    except Exception:  # noqa: BLE001
        return True


def proxy_unusable_words(variable: str) -> str:
    """The SDK's sentence for a proxy variable it refuses: its name only, never any part of its value."""
    return (f"{variable} does not name a proxy as host:port (after any user and password), so nothing is sent; "
            "correct the variable or unset it")


_SAID_UNUSABLE: set[str] = set()


def _say_proxy_unusable(variable: str) -> None:
    """Says once per process and variable, on stderr, that nothing is sent (the sender and the heartbeat both meet it).
    Never raises."""
    try:
        if variable in _SAID_UNUSABLE:
            return
        _SAID_UNUSABLE.add(variable)
        print(f"tensorquill: {proxy_unusable_words(variable)} (no stream and no heartbeat). The local records file "
              "keeps every line, and python -m tensorquill send sends it once the variable is right. Training "
              "continues; said once.", file=sys.stderr)
    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
        pass


def _socket_address(text: str) -> bool:
    """Whether `text` is an address and port as gRPC's `StringToSockaddr` takes one ("a.b.c.d:port", "[v6]:port", a
    port of 0 to 65535 as sscanf's "%d" reads it): what `GRPC_ADDRESS_HTTP_PROXY` must hold, else gRPC writes its
    whole value to standard error ("cannot parse value of 'GRPC_ADDRESS_HTTP_PROXY' env var ... Failed to parse
    address:<the value>") for each address it connects to, whatever `grpc.enable_http_proxy` says (seen on Dec 5,
    2026 with pyarrow 26.0.1)."""
    import ipaddress

    if text.startswith("["):
        host, close, rest = text[1:].partition("]")
        if not close or not rest.startswith(":") or ":" not in host:
            return False
        port = rest[1:]
        try:
            ipaddress.IPv6Address(host.split("%", 1)[0])
        except ValueError:
            return False
    else:
        if text.count(":") != 1:
            return False
        host, _, port = text.partition(":")
        if _ipv4(host) is None:
            return False
    found = re.match(r"([+-]?)([0-9]+)", port.lstrip(_ASCII_BLANKS))
    return found is not None and 0 <= int(found.group(2)) * (-1 if found.group(1) == "-" else 1) <= 65535


def _proxy_channel_options(location: str, environ: Mapping[str, str] | None = None) -> list[tuple[str, Any]]:
    """gRPC's channel options that keep a channel to `location` off a proxy, or keep a proxy variable's value out of
    gRPC's own lines on standard error; every Flight client the SDK opens (the sender's, which the `send` command
    uses too, and the heartbeat's) is given them.

    - For a host that is loopback as written (`_is_loopback`): `grpc.enable_http_proxy` 0, which turns off
      `grpc_proxy`, `https_proxy` and `http_proxy`, and an empty `grpc.address_http_proxy_enabled_addresses`, which
      turns off `GRPC_ADDRESS_HTTP_PROXY` (gRPC's `MapAddress` does not ask the first). gRPC makes no exception for
      loopback, so without them a stream to a local server, its token among its headers, went through the proxy
      (seen on Dec 4 and Dec 5, 2026, Apple M1 Pro, pyarrow 26.0.1).
    - For any other host, `grpc.enable_http_proxy` 0 when the variable gRPC reads holds a value its URI parser
      refuses (`_grpc_uri`): gRPC goes direct for such a value anyway, and would write the whole value, a user and
      password among it, to standard error for each connection.
    - When `GRPC_ADDRESS_HTTP_PROXY` is set to something that is not an address and port (`_socket_address`), a
      placeholder address for `grpc.address_http_proxy` with an empty list of addresses to send through it: gRPC
      uses no address proxy for such a value anyway, and would write it whole to standard error.

    A location that cannot be read gets none. Never raises."""
    try:
        env = os.environ if environ is None else environ
        try:
            host = _host_and_port(location)[0]
        except Exception:  # noqa: BLE001  a location that cannot be read: the channel is made as before
            return []
        options: dict[str, Any] = {}
        if _is_loopback(host):
            options["grpc.enable_http_proxy"] = 0
            options["grpc.address_http_proxy_enabled_addresses"] = ""
        elif _grpc_refuses_proxy(env):
            options["grpc.enable_http_proxy"] = 0
        address = env.get(ADDRESS_PROXY_VARIABLE)
        if address is not None and not _socket_address(address):
            options["grpc.address_http_proxy"] = "0.0.0.0:0"
            options["grpc.address_http_proxy_enabled_addresses"] = ""
        return list(options.items())
    except Exception:  # noqa: BLE001
        return []


def _simple_atoi(text: str) -> int | None:
    """`text` as absl's `SimpleAtoi` reads a uint32_t: blanks around it, an optional "+", decimal digits, at most
    4294967295; else None."""
    text = text.strip(_ASCII_BLANKS)
    if text.startswith("+"):
        text = text[1:]
    if not text or not all("0" <= c <= "9" for c in text):
        return None
    value = int(text)
    return value if value <= 0xFFFFFFFF else None


def _as_address(text: str) -> Any:
    """`text` as an `ipaddress` address when it is written as one, else None."""
    import ipaddress

    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def _address_included(address: Any, host: str, listed: str) -> bool:
    """gRPC's `AddressIncluded`: whether `host` (an endpoint's host as written, or an address as gRPC writes it) or
    `address` (an `ipaddress` address, or None) is in the comma-separated `listed`. Each piece that is not empty is
    stripped of blanks and matches as a suffix of `host` without regard to case (so a piece of blanks matches every
    host), or as a CIDR block "address/bits" against `address`, the bits as `_simple_atoi` reads them (" 8" and "+8"
    are 8; "-8", "8x" and more than 4294967295 match nothing), more bits than the address has meaning all of them,
    and an address with a blank before the "/" none ("*" is no wildcard)."""
    for piece in listed.split(","):
        if not piece:
            continue
        entry = piece.strip(_ASCII_BLANKS)
        if host.lower().endswith(entry.lower()):
            return True
        block, _, bits_text = entry.partition("/")
        bits = _simple_atoi(bits_text) if block and bits_text else None
        base = _as_address(block) if bits is not None and address is not None else None
        if base is None or base.version != address.version:
            continue
        shift = address.max_prefixlen - min(bits, address.max_prefixlen)
        if int(address) >> shift == int(base) >> shift:
            return True
    return False


def proxy_named(location: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the environment variable whose HTTP proxy gRPC will send a stream to `location` through, or None
    when it goes direct. Only the name: no part of the variable's value is returned or printed, since a proxy URL
    can hold a user and password in any part of it (shown on Dec 5, 2026 with a `/` in a password). It reads the
    environment as gRPC 1.81.1 does (http_proxy_mapper.cc and uri.cc; `tests/test_sender_behind_http_proxy.py`,
    `tests/test_review_proxy_named_against_grpc.py` and `tests/test_proxy_values_grpc_refuses.py` hold each rule by
    a run against a real proxy, pyarrow 26.0.1, Dec 2026):

    - the first of `grpc_proxy`, `https_proxy`, `http_proxy` that is set, in lower case only, an empty one meaning
      no proxy; a value gRPC's URI parser refuses (`_grpc_uri`) names nothing (the sender turns the proxy off for
      it, `_proxy_channel_options`); only an `http` URL with an authority is taken, its scheme in either case, the
      authority ending at the first `/`, `?` or `#` and its host after the authority's last `@`;
    - a URL with an `@` after its authority ended (a `/`, `?` or `#` in the password, not percent-encoded) names
      nothing: gRPC then takes part of the user and password for the proxy's address and never reaches the proxy, and
      the sender refuses such a value before any connection (`_grpc_proxy_unusable`);
    - the exceptions are `no_grpc_proxy` when set, else `no_proxy` (`_address_included`);
    - else, `GRPC_ADDRESS_HTTP_PROXY` when it holds an address and port (`_socket_address`) and an address of the
      endpoint is in `GRPC_ADDRESS_HTTP_PROXY_ENABLED_ADDRESSES` (`_address_included` on the address as gRPC writes
      it), for an endpoint whose host is written as an address; nothing is looked up for a name, which may go
      through it (`_address_proxy_may_take`), since a lookup could hold `close()` past its timeout;
    - a loopback host is never proxied (`_proxy_channel_options`).

    It only names the variable for a line a person reads: nothing is decided by it, and a location or variable it
    cannot read gives None."""
    try:
        env = os.environ if environ is None else environ
        host, port = _host_and_port(location)
        if not host or _is_loopback(host):
            return None
        name = host.lower().strip("[]")
        mine = _as_address(name)
        variable = _grpc_proxy_variable(env)
        if variable is not None and env[variable]:
            value = _grpc_uri(env[variable])
            if value is not None and value.scheme == "http" and value.authority:
                if "@" in value.after:
                    return None  # gRPC tries a proxy made of the user and password: it reaches no proxy
                listed = env["no_grpc_proxy"] if "no_grpc_proxy" in env else env.get("no_proxy")
                if value.authority.rpartition("@")[2] and (listed is None or not _address_included(mine, name, listed)):
                    return variable
        address = env.get(ADDRESS_PROXY_VARIABLE)
        enabled = env.get(ADDRESS_PROXY_ENABLED_VARIABLE)
        if address is None or enabled is None or not _socket_address(address):
            return None
        if mine is not None and _address_included(mine, mine.compressed, enabled):
            return ADDRESS_PROXY_VARIABLE
        return None
    except Exception:  # noqa: BLE001  it only words a line
        return None


def _address_proxy_may_take(location: str, environ: Mapping[str, str] | None = None) -> bool:
    """Whether `GRPC_ADDRESS_HTTP_PROXY` may take a stream to `location` whose host is a name: both address variables
    are set and the first is an address and port. gRPC matches the list against the addresses the name resolves to,
    which the SDK does not look up (a lookup could hold `close()` past its timeout). Never raises."""
    try:
        env = os.environ if environ is None else environ
        host = _host_and_port(location)[0]
        address = env.get(ADDRESS_PROXY_VARIABLE)
        return (bool(host) and not _is_loopback(host) and _as_address(host.strip("[]")) is None and address is not None
                and env.get(ADDRESS_PROXY_ENABLED_VARIABLE) is not None and _socket_address(address))
    except Exception:  # noqa: BLE001
        return False


# The token `python -m tensorquill serve` gives the server it starts and hands to the senders of the same user on
# the same host (`judge.serve_main`): a file of one line, `<state>/tensorquill/serve/serve-<port>.token`, with
# <state> `$XDG_STATE_HOME` or `~/.local/state` (where the server keeps its catalog). `serve/` is a folder of serve's
# own, mode 0700, apart from the catalog's folder, which the server makes with the process's umask. The file is made
# with mode 0600 from its first byte and put in place by a rename, never through a symlink, and removed when serve
# ends. A serve stopped by SIGKILL leaves it; the next serve on that port replaces it. Only on a platform with POSIX
# owners and modes and O_NOFOLLOW (not Windows): elsewhere serve makes no senders' token and no sender reads one.
SERVE_TOKEN_FOLDER = "serve"
SERVE_TOKEN_FILE = "serve-{port}.token"
HANDS_OVER_TOKENS = hasattr(os, "O_NOFOLLOW") and hasattr(os, "getuid") and hasattr(os, "O_DIRECTORY")
# The token files a sender would not read (not private, not this user's, a symlink), each said once a process.
_SAID_TOKEN_FILES: set[str] = set()


def serve_token_path(port: int) -> Path | None:
    """Where `serve` keeps the senders' token of its Flight listener on `port`, or None when no state folder can
    be named (neither an absolute `XDG_STATE_HOME` nor an absolute `HOME`)."""
    state = os.environ.get("XDG_STATE_HOME", "")
    if not os.path.isabs(state):
        home = os.environ.get("HOME", "")
        if not os.path.isabs(home):
            return None
        state = os.path.join(home, ".local", "state")
    return Path(state) / "tensorquill" / SERVE_TOKEN_FOLDER / SERVE_TOKEN_FILE.format(port=port)


def private_folder(folder: Path) -> int:
    """A descriptor of `folder`, opened without following a symlink, when it is a folder of this user's that no
    other user can enter, list or write (no group or other permission bit). Raises OSError (PermissionError naming
    why for a folder of another user's or one open to others; ELOOP or ENOTDIR for a symlink)."""
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        found = os.fstat(handle)
        if found.st_uid != os.getuid():
            raise PermissionError(f"{folder} belongs to another user")
        if found.st_mode & 0o077:
            raise PermissionError(f"{folder} is open to other users (mode {stat.S_IMODE(found.st_mode):o})")
    except BaseException:
        os.close(handle)
        raise
    return handle


def _say_token_file(path: Path, why: str) -> None:
    if str(path) in _SAID_TOKEN_FILES:
        return
    _SAID_TOKEN_FILES.add(str(path))
    try:
        print(f"tensorquill: the senders' token at {path} is not read ({why}), so this sender presents none. Said once.",
              file=sys.stderr)
    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
        pass


def served_token(location: str) -> str | None:
    """The token a `serve` on this host keeps for `location`'s port (`serve_token_path`), when `location` is
    loopback as written (`_is_loopback`), its folder is this user's and private (`private_folder`) and the file is
    a regular file of this user's with no group or other permission bit, opened without following a symlink; else
    None, and a file or folder that is there but fails a check is said once a process. Read at each connection, so a
    sender started before its serve, or kept across a serve started again, presents the token in force. Never
    raises."""
    try:
        if not HANDS_OVER_TOKENS:
            return None
        host, port = _host_and_port(location)
        if port is None or not _is_loopback(host):
            return None
        path = serve_token_path(port)
        if path is None:
            return None
        try:
            folder = private_folder(path.parent)
        except FileNotFoundError:
            return None
        except OSError as error:
            _say_token_file(path, f"its folder: {error.strerror or error}" if not isinstance(error, PermissionError)
                            else str(error))
            return None
        try:
            try:
                handle = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=folder)
            except FileNotFoundError:
                return None
            except OSError as error:
                _say_token_file(path, f"it cannot be opened without following a link: {error.strerror or error}")
                return None
            try:
                found = os.fstat(handle)
                if not stat.S_ISREG(found.st_mode):
                    _say_token_file(path, "it is not a regular file")
                    return None
                if found.st_uid != os.getuid() or found.st_mode & 0o077:
                    _say_token_file(path, "it belongs to another user or is open to other users "
                                          f"(mode {stat.S_IMODE(found.st_mode):o})")
                    return None
                token = os.read(handle, 4096).decode("utf-8").strip()
            finally:
                os.close(handle)
        finally:
            os.close(folder)
        return token or None
    except Exception:  # noqa: BLE001  a file that cannot be read: no token, as without serve
        return None


# The `grpc://` endpoints beyond loopback that a token was said to go to in cleartext (`_say_cleartext_token`).
_SAID_CLEARTEXT: set[str] = set()


_SAID_TRACE: set[str] = set()


def _proxy_with_credentials(location: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The name of the proxy variable gRPC reads when it sends a channel to `location` through that proxy with a
    user and password (gRPC's `MapName` sets the channel's `grpc.http_connect_headers` to "Proxy-Authorization:Basic"
    and their base64), else None. Never raises."""
    try:
        env = os.environ if environ is None else environ
        host = _host_and_port(location)[0]
        variable = _grpc_proxy_variable(env)
        if not host or _is_loopback(host) or variable is None or not env[variable]:
            return None
        value = _grpc_uri(env[variable])
        if value is None or value.scheme != "http" or not value.authority:
            return None
        user, at, where = value.authority.rpartition("@")
        listed = env["no_grpc_proxy"] if "no_grpc_proxy" in env else env.get("no_proxy")
        name = host.lower().strip("[]")
        if not at or not user or not where or (listed is not None and _address_included(_as_address(name), name,
                                                                                         listed)):
            return None
        return variable
    except Exception:  # noqa: BLE001
        return None


def _say_trace_with_proxy_credentials(location: str) -> None:
    """Says once per process (`_say`) that gRPC's trace lines will hold the proxy's user and password, when
    `GRPC_TRACE` is set and a channel to `location` goes through a proxy named with them (`_proxy_with_credentials`):
    gRPC's tracers that print a channel's settings (pick_first, subchannel, handshaker among them) print its
    "grpc.http_connect_headers=Proxy-Authorization:Basic <base64 of user:password>" to standard error, with
    `GRPC_TRACE=all` alone (`GRPC_VERBOSITY=debug` alone printed nothing of it; measured with pyarrow 26.0.1, gRPC
    1.81.1, on an Apple M1 Pro, Dec 5, 2026). The SDK cannot filter gRPC's standard error, and the trace is the
    user's own setting. Never raises."""
    try:
        if not os.environ.get("GRPC_TRACE", "").strip(_ASCII_BLANKS) or _SAID_TRACE:
            return
        variable = _proxy_with_credentials(location)
        if variable is None:
            return
        _SAID_TRACE.add(variable)
        _say(f"tensorquill: GRPC_TRACE is set and the HTTP proxy named by {variable} holds a user and password, so "
             "gRPC's trace lines on standard error hold them: the channel settings they print include its "
             "Proxy-Authorization header, that user and password in base64. Unset GRPC_TRACE to keep them out. "
             "Said once.", stacklevel=3)
    except Exception:  # noqa: BLE001
        pass


def _say_cleartext_token(location: str, token: str | None) -> None:
    """Says once per process and endpoint (`_say`: a RuntimeWarning, logged instead under `python -W error`) that
    `token` goes to a host beyond loopback over `grpc://`, where anyone on the network path can read it and then
    send rows as this job: the server takes `--tls-cert` and `--tls-key`, and the sender `grpcs://`. Loopback is
    read from the address as written (`localhost`, 127.0.0.0/8, `::1`), never by a lookup. Nothing is refused and
    nothing raises."""
    try:
        if not token or not location.startswith("grpc://") or location in _SAID_CLEARTEXT:
            return
        rest = location[len("grpc://"):].split("/", 1)[0]
        if _is_loopback(_host_and_port(location)[0]):
            return
        _SAID_CLEARTEXT.add(location)
        _say(f"tensorquill: the token goes to {location} in cleartext (grpc://): anyone on the network path can read "
             f"it and send rows as this job. Give the server --tls-cert and --tls-key and use grpcs://{rest}. "
             "Said once.", stacklevel=3)
    except Exception:  # noqa: BLE001  nothing here may stop a run
        pass


def _read_tls_root_certs(tls_root_certs: bytes | str | os.PathLike[str] | None) -> bytes | None:
    if tls_root_certs is None:
        env_path = os.environ.get(TLS_CA_ENV)
        if not env_path:
            return None
        tls_root_certs = env_path
    if isinstance(tls_root_certs, (bytes, bytearray, memoryview)):
        return bytes(tls_root_certs)
    if isinstance(tls_root_certs, (str, os.PathLike)):
        return Path(tls_root_certs).read_bytes()
    raise TypeError(f"tls_root_certs must be bytes or a file path, got {type(tls_root_certs).__name__}")


class FlightSender:
    """Tails one rank's `.jsonl` file and streams it to the ingest server.

    One `DoPut` stream stays open. Each batch carries `end_byte_offset`, the file position
    just after its last line; the server answers with the offset it has stored durably, and
    only then does the `.offset` file move. After any failure the sender sleeps (full-jitter
    exponential backoff) and starts again from the saved offset, so at most one batch is in
    memory at a time and the server's `(run_id, rank, attempt, step)` filter drops what it already has.
    """

    def __init__(
        self,
        path: str | Path,
        endpoint: str,
        run_id: str,
        rank: int = 0,
        *,
        token: str | None = None,
        tls_root_certs: bytes | str | os.PathLike[str] | None = None,
        world_size: int | None = None,
        manifest: Mapping[str, Any] | None = None,
        batch_steps: int = BATCH_STEPS,
        batch_seconds: float = BATCH_SECONDS,
        batch_bytes: int = BATCH_BYTES,
        poll_seconds: float = POLL_SECONDS,
        backoff_base: float = BACKOFF_BASE,
        backoff_cap: float = BACKOFF_CAP,
        hold: threading.Event | None = None,
        await_attempt: bool = False,
        sends_end: bool = False,
        end_unknown: bool = False,
        keepalive_seconds: float | None = None,
        _said_from: int = 1,
    ) -> None:
        import pyarrow.flight  # noqa: F401  fail here, at init, when pyarrow is missing

        self.path = Path(path)
        self.offset_path = offset_path(self.path)
        self.endpoint = endpoint
        self.run_id = run_id
        self.rank = rank
        self.world_size = world_size  # lets the server name ranks that never connect
        # The run manifest (`manifest.py`), given on rank 0 only. It rides on the first batch
        # of each stream, and the server writes `runs/<run_id>/run.json` from it.
        # A copy too large for a batch's metadata goes without its config, or not at all.
        self.manifest, left_out = manifest_to_send(manifest)
        if left_out:
            # Said, never raised (lane Y6, XC3): under `python -W error` it is logged instead.
            _say(f"tensorquill: {left_out}. The local file has all of it; the run streams as usual.", stacklevel=4)
        self.last_error: BaseException | None = None
        self.skipped_lines = 0
        # Lines of this run the sender left out (`rows_to_send`'s count: a key it cannot send) in the
        # part of the file the server confirmed, kept in the offset file (`left_out`) so a later
        # sender of the same file counts them too (wave AO, BUG-24 c). See `left_out_lines`.
        self._left_out_acked = 0
        # Fields sent in `extra_json` because their column cannot hold the value (`rows_to_send`):
        # the step is sent and the server reads that value as absent. Said once per sender.
        self.moved_fields = 0
        self._said_moved = False
        self._said_skipped = False
        # What explains the last stream that ended without this sender having closed it (lane AD4;
        # the plan's unexplained endings, "h2 protocol error", 3 of 22 synthetic runs): set beside
        # `last_error` when a stream fails before `done_writing`, and kept after later progress,
        # which clears `last_error`. See `_note_stream_end`. Holds no token and no header.
        self.last_stream_end: dict[str, Any] | None = None
        # RS10 (detector rules contract, part 8): batches the server refused for good, naming the
        # exact byte range this sender sent. Their bytes are passed over: the saved offset moves to
        # the refused range's end. `last_refused` is the last such range, with its column.
        self.refused_batches = 0
        self.last_refused: dict[str, Any] | None = None
        # Batches refused for good in the part of the file the confirmed offset covers, by this sender or an earlier one
        # of the same file and destination: kept in the offset file (`refused`) as `left_out` is, so every later
        # close and send_file of the file says False. See `refused_in_file`.
        self._refused_acked = 0
        self._said_cleared = False
        self._said_refused = False
        self._said_older = False  # a server of an older protocol (`OlderServer`) is said once per sender
        # The upload proof's acknowledgements (`VERDICTS`): this sender's counts of every kind, the last ledger entry
        # a server named, and the records of `NOT_PROVEN` kinds in the part of the file the confirmed offset covers,
        # kept in the offset file (`verdicts`) as `refused` is, so a later sender or `send_file` of the file says
        # False too. Each kind is said once per sender.
        self.verdicts: dict[str, int] = dict.fromkeys(VERDICTS, 0)
        self.last_ledger: int | None = None
        self._verdicts_acked: dict[str, int] = {}
        # Every row accounted for (the coordinator's decision of Dec 5, 2026): the rows in batches whose offset the
        # server acknowledged, and the sum of the counts received for them, both from byte 0 and kept in the offset
        # file (`rows`, `accounted`); compared at close, after the last answer. Counts that came with an offset this
        # sender could not take yet are held by that offset (`_held`) and counted once it is acknowledged; a new
        # stream drops them, so a resend is never counted twice.
        self._rows_acked = 0
        self._accounted = 0
        self._batch_rows: dict[int, int] = {}  # batch end offset -> its rows, until acknowledged
        self._held: dict[int, dict[str, int]] = {}
        # Each stream's number; an answer read for an earlier stream changes nothing (`_answers_lock`).
        self._stream_no = 0
        self._answers_lock = threading.Lock()
        self.parked_calls = 0  # calls whose writer did not end within `CALL_END_SECONDS` and were left
        self._verdicts_unsaved = False
        self._said_verdicts: set[str] = set()
        self._saved: tuple[int, dict[str, Any]] | None = None  # the offset and identity this stream last wrote
        # The source ID (`first_unit_id`) of the file this stream sends, stated on each batch and kept in the offset
        # file; worked out once a stream knows where it starts (`_source_at_start`).
        self._source_id: str | None = None
        # The keep-alive (`KEEPALIVE_SECONDS`): the interval, and the keep-alives this sender has written.
        if keepalive_seconds is None:
            self._keepalive = keepalive_seconds_from_env()
        elif (isinstance(keepalive_seconds, (int, float)) and not isinstance(keepalive_seconds, bool)
              and math.isfinite(keepalive_seconds) and keepalive_seconds >= 0):
            self._keepalive = _keepalive_floor(float(keepalive_seconds), f"keepalive_seconds={keepalive_seconds!r}",
                                               2 + _said_from)
        else:
            _say(f"tensorquill: keepalive_seconds={keepalive_seconds!r} is not a number of seconds of 0 or more, so "
                 f"a quiet stream's keep-alive is sent after {KEEPALIVE_SECONDS:g} s (0 turns it off).",
                 stacklevel=1 + _said_from)
            self._keepalive = KEEPALIVE_SECONDS
        self.keepalives_sent = 0
        self._said_keepalive = False
        self._said_malformed = False  # a batch the server could not decode (`MalformedBatch`), once per sender
        self._stopped_for_good: RunIdRefused | None = None  # the server refused the run ID: the sender has stopped
        self._life: dict[str, Any] | None = None  # the stream now open: when, and what it carried
        self._location = _location(endpoint)
        self._token = token if token is not None else os.environ.get(TOKEN_ENV)
        # No token given and none in the environment: on loopback, the one a `serve` of this user keeps for the port
        # (`served_token`), read again at each stream, so one written or replaced after this sender started is used.
        self._from_serve = token is None and not self._token
        _say_cleartext_token(self._location, self._token)
        self._tls_root_certs = (
            _read_tls_root_certs(tls_root_certs)
            if (tls_root_certs is not None or self._location.startswith("grpc+tls://"))
            else None
        )
        self._batch_steps = batch_steps
        self._batch_seconds = batch_seconds
        self._batch_bytes = batch_bytes
        self._poll_seconds = poll_seconds
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        # The jitter's own generator: drawing from the global `random` during an outage would
        # change what a training script's seeded sampler draws next.
        self._random = random.Random()
        # Where the offset file binds its offset: this server, run and rank (see `write_offset`).
        self._destination = {"endpoint": self._location, "run_id": run_id, "rank": rank}
        self.replayed: str | None = None  # why the last stream started again at byte 0, if it did
        self._binding: dict[str, Any] = {"offset": 0}  # the offset file as the stream started
        self._store_id: str | None = None  # the store this stream's server named, once it has
        self._said_store = False  # a replay for want of the same store is said once per sender
        # Set from the offset file once the server has named its store (`_stream`), never before:
        # an offset that store did not confirm is not counted as confirmed.
        self._acked = 0
        self._head = b""  # the file's first bytes and the bytes just before `sent`, to bind acks
        self._tail = b""
        self._pending: dict[int, dict[str, str]] = {}  # batch end offset -> the file's identity there
        self._starts: dict[int, int] = {}  # batch end offset -> its start, for a refusal's range (RS10)
        self._pending_lock = threading.Lock()
        self._progress = False
        self._reported = False
        self._pid = os.getpid()
        self._closing = threading.Event()
        self._deadline = math.inf
        self._hold = hold  # set once the heartbeat has named the attempt (or given up waiting)
        # The attempt of the session whose process sends this stream (contract 1): every batch names
        # it as `sender_attempt`, so the server can tell a claim from backlog rows of an earlier
        # attempt. Set by the session as it starts (`capture.Session`); `attach` makes the first
        # connection wait for it, `FIRST_BEAT_HOLD_SECONDS` at most, so the first batch names it too.
        self._attempt: int | None = None
        self._named = threading.Event()
        self._await_attempt = await_attempt
        # The end message (section 9 of the folder route's page): with `sends_end` (`attach`, for a
        # session) every batch says `end_version`, and the sender's own close sends `rank_end` on an empty
        # last batch: the one the session set (`rank_end`), or `CLOSED_END` when none was. Without it
        # (`send_file`, a sender made by hand) neither key is sent, as before: a stream that declared the
        # version and then closed cleanly with no end would read as a dropped one.
        self._sends_end = bool(sends_end or end_unknown)
        # A send made after the job (`end_unknown`): the end message is declared (`sends_end`), but a close given no
        # end sends none, so the server records the rank as closed without notice instead of finished.
        self._end_unknown = bool(end_unknown)
        self._rank_end: dict[str, Any] | None = None
        # A rank or world size the server refuses (lane AR-7): nothing is sent, so no thread is started
        # and no connection made, said once here, at the call that made the sender (`_said_from`
        # frames above this one). The attempt is on the file's lines, each checked as it is read.
        over = _over_the_servers_limits(rank, world_size, None)
        self._over: str | None = "; ".join(over) or None
        if self._over is not None:
            self.last_error = OverTheLimit(self._over)
            _say(f"tensorquill: {self._over}, so nothing of {self.path.name} is sent to {endpoint}: the server would "
                 "refuse it, so no connection is made. The file is kept as written.", stacklevel=1 + _said_from)
            return
        self._thread = threading.Thread(
            target=self._run, name=f"tensorquill-flight-rank{rank}", daemon=True
        )
        self._thread.start()

    @property
    def attempt(self) -> int | None:
        return self._attempt

    @attempt.setter
    def attempt(self, attempt: int | None) -> None:
        self._attempt = attempt
        if attempt is not None:
            self._named.set()

    @property
    def sends_end(self) -> bool:
        """Whether this sender declares `end_version` and sends its rank's end at its own close."""
        return self._sends_end

    @property
    def rank_end(self) -> dict[str, Any] | None:
        """The rank's end state the sender's own close sends (`sends_end`): `{"state": "closed", "outcome":
        "closed" | "raised", "exception"?}` or `{"state": "capture_stopped", "reason", "step"}`; None until
        the session sets it, when the close sends `CLOSED_END` (or, with `end_unknown`, no end)."""
        return None if self._rank_end is None else dict(self._rank_end)

    @rank_end.setter
    def rank_end(self, end: Mapping[str, Any] | None) -> None:
        self._rank_end = None if end is None else dict(end)

    @property
    def acked_offset(self) -> int:
        """Bytes of the local file that the server has stored."""
        return self._acked

    @property
    def left_out_lines(self) -> int:
        """Lines of this run in the part of the file the server confirmed (`acked_offset`) that were
        never sent: a line `rows_to_send` leaves out for a key it cannot send (a step past Int64, a
        negative rank, a record of version 2 that is not a whole scalar-only record). The confirmed
        offset moves past such a line, so its bytes count as acknowledged, but the server does not
        have it. Kept in the offset file, so a later sender of the same file starts from the same
        count; this sender's own skips are also in `skipped_lines`. A line that is not one of this
        run's records (not JSON, another run's) is counted in `skipped_lines` alone. While this is
        above 0, `close()` returns False."""
        return self._left_out_acked

    @property
    def refused_in_file(self) -> int:
        """Batches of this file the server refused for good before the confirmed offset (`acked_offset`), counted by
        every sender of the file to the same destination and kept in the offset file (`refused`), so a later sender
        or `send_file` of the file starts with the same count; this sender's own are also in `refused_batches`.
        While it is above 0, `close()` returns False: the server does not hold those steps. It goes back to 0 only
        when the file is sent again from its first byte, to another store, run or rank (or another address, for a
        server that names no store) or because the file is not the one the offset was saved for; that is said once."""
        return self._refused_acked

    @property
    def verdicts_in_file(self) -> dict[str, int]:
        """The records of the file before the confirmed offset (`acked_offset`) that a server of the upload proof
        answered with a verdict other than stored or replayed, by kind: the five of `NOT_PROVEN` (conflict, gap, late,
        unproven, dropped) and any kind this tensorquill does not know, which is read as not proven. Counted by every
        sender of the file to the same destination since the file was last sent from its first byte, and kept in the
        offset file (`verdicts`). While any is counted, `close()` returns False. This sender's own counts of every
        kind are in `verdicts`."""
        return dict(self._verdicts_acked)

    @property
    def unaccounted_records(self) -> int:
        """Records in batches the server acknowledged that its verdicts do not account for (the rows acknowledged less
        the seven counts received for them; below 0 when the counts add up to more). While it is not 0, `close()`
        returns False."""
        return self._rows_acked - self._accounted

    def _through_proxy(self) -> str:
        """A sentence for a line about a failing stream when gRPC sends it through an HTTP proxy (`proxy_named`),
        else nothing: behind a proxy that is down, gRPC's error names the proxy's address and not the endpoint's."""
        through = proxy_named(self.endpoint)
        if through is not None:
            return f" gRPC sends this stream through the HTTP proxy named by {through}, so the failure may be the proxy's."
        if _address_proxy_may_take(self.endpoint):
            return (f" gRPC may send this stream through the HTTP proxy named by {ADDRESS_PROXY_VARIABLE} (when an "
                    f"address the endpoint's name resolves to is in {ADDRESS_PROXY_ENABLED_VARIABLE}), so the failure "
                    "may be the proxy's.")
        return ""

    def unacked_bytes(self) -> int | None:
        """Bytes of the local file the server has not confirmed; None when the file cannot be
        read, which is not "nothing left to send"."""
        try:
            return max(0, self.path.stat().st_size - self._acked)
        except OSError:
            return None

    def close(self, timeout: float = CLOSE_TIMEOUT, *, end: Mapping[str, Any] | None = None) -> bool:
        """Send the complete lines that are left and wait up to `timeout` seconds for the
        server to store them. A sender that `sends_end` then sends the rank's end, `end` when given
        (it is kept as `rank_end`), on an empty last batch before it ends the stream; a stream that
        fails during the close and is opened again sends it again after its rows, and one that cannot
        be opened again before `timeout` sends none, so the server reads that rank as a dropped stream. Returns whether the whole file was acknowledged, no line of this
        run in it was left out (`left_out_lines`, counted across senders of the file; wave AO,
        BUG-24 c) and the server refused no batch of the file for good (`refused_in_file`, kept in the
        offset file, so a later sender or `send_file` of the same file returns False too, until the file is
        sent from its first byte to another store, run or rank, which is said); if not, says where the local
        file is. A refusal for good this sender met was said once when it came, so the close adds no line
        for it; one an earlier sender met is said here, once. Call after the local file's writer has been
        closed.

        In a forked child (a `DataLoader` worker, a `multiprocessing` process) this does
        nothing and returns False: a fork copies this object but not its thread, and the
        process that called `init` is the one that streams the file."""
        if os.getpid() != self._pid:
            return False
        if self._over is not None:
            return False  # nothing was sent, and that was said when the sender was made
        if end is not None:
            self.rank_end = end  # before the stream is told to close: the close reads it once its rows are sent
        self._deadline = time.monotonic() + timeout
        self._closing.set()
        self._thread.join(timeout)
        if self._stopped_for_good is not None:
            return False  # the server refused the run ID for good, said once when it did; the local file has it all
        try:
            shorter = self.path.stat().st_size < self._acked  # cut or replaced since the server confirmed its bytes
        except OSError:
            shorter = False  # said below as a file that cannot be read
        if shorter:
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(f"tensorquill: {self.path} is shorter than the {self._acked} bytes {self.endpoint} confirmed (cut or "
                      "replaced since they were sent), so whether it has all of the file is not known.", file=sys.stderr)
            return False
        left = self.unacked_bytes()
        if left is None:
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: {self.path} cannot be read, so whether {self.endpoint} has all of it is not "
                    f"known ({self.last_error or 'the file is missing'}).",
                    file=sys.stderr,
                )
            return False
        if left:
            reason = f" ({self.last_error})" if self.last_error is not None else ""
            through = self._through_proxy() if self.last_error is not None else ""
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: {left} bytes of {self.path} were not confirmed by "
                    f"{self.endpoint}{reason}. The local file is complete; streaming resumes from "
                    f"{self.offset_path.name} the next time this run ID streams.{through}",
                    file=sys.stderr,
                )
        left_out = self._left_out_acked
        if left_out:
            lines = "1 line" if left_out == 1 else f"{left_out} lines"
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: {lines} of run {self.run_id} in {self.path} {'was' if left_out == 1 else 'were'} "
                    f"not sent to {self.endpoint}, which does not have {'it' if left_out == 1 else 'them'}: "
                    f"{'its' if left_out == 1 else 'their'} identity fields cannot be sent (said when the sender skipped "
                    f"{'it' if left_out == 1 else 'the first'}). The local file keeps "
                    f"{'it' if left_out == 1 else 'them'} as written; sender.left_out_lines counts them.",
                    file=sys.stderr,
                )
        # A batch refused for good is not stored: the server does not hold the whole file, so this is no success
        # even though the saved offset moved past those bytes. Said once when the refusal came (`_refusal`).
        refused = self._refused_acked
        if refused and not self.refused_batches:
            # Refused by an earlier sender of this file, which said so then: said here too, since nothing else would.
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: {refused} batch(es) of {self.path} {'was' if refused == 1 else 'were'} refused for good by "
                    f"{self.endpoint} when an earlier send of this file reached it, and the server does not hold those "
                    "steps; the local file has them. sender.refused_in_file counts them.",
                    file=sys.stderr,
                )
        # Records the store does not hold as this file has them, or cannot show it does (the upload proof's verdicts):
        # said once per kind when this sender met them (`_count`); counted by an earlier sender, said here.
        unproven = {kind: n for kind, n in self._verdicts_acked.items() if n}
        if unproven and not self._said_verdicts:
            counts = ", ".join(f"{n} {kind}" for kind, n in unproven.items())
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: when an earlier send of {self.path} reached {self.endpoint}, it answered {counts} for "
                    "records of the file: the store does not hold them as this file has them, or cannot show it does. The "
                    "local file has them; sender.verdicts_in_file counts them.",
                    file=sys.stderr,
                )
        # Every row of the batches the server acknowledged accounted for by its counts (compared here, after the last
        # answer: counts for replays of rows in the server's buffer come with a later one).
        unaccounted = self._rows_acked - self._accounted
        if unaccounted > 0:
            records = "1 record" if unaccounted == 1 else f"{unaccounted} records"
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: {self.endpoint} acknowledged {records} without saying what it did with them (of "
                    f"{self._rows_acked} acknowledged records of {self.path}; its answers carried no verdicts, or counts "
                    "that cannot be read), so the file is not known to be whole there. The local file has them.",
                    file=sys.stderr,
                )
        elif unaccounted < 0:
            with contextlib.suppress(Exception):  # a closed stderr is not the close's failure
                print(
                    f"tensorquill: {self.endpoint}'s verdicts count {self._accounted} records where {self._rows_acked} "
                    f"were acknowledged of {self.path}, so the file is not known to be whole there. The local file has "
                    "them.",
                    file=sys.stderr,
                )
        return left == 0 and left_out == 0 and refused == 0 and not unproven and unaccounted == 0

    # Everything below runs on the sender thread.

    def _run(self) -> None:
        # The first connection waits for the heartbeat that names the attempt, and for the session to
        # name its attempt to this sender, a moment at most.
        deadline = time.monotonic() + FIRST_BEAT_HOLD_SECONDS + 1.0
        while (
            ((self._hold is not None and not self._hold.is_set())
             or (self._await_attempt and not self._named.is_set()))
            and not self._closing.is_set() and time.monotonic() < deadline
        ):
            (self._hold if self._hold is not None and not self._hold.is_set() else self._named).wait(0.05)
        ceiling = self._backoff_base  # the next delay's upper bound, doubled after each failure up to the cap
        retried_on_close = False
        while True:
            was_closing = self._closing.is_set()
            refused = self.refused_batches
            try:
                self._stream()
                return
            except BaseException as error:  # noqa: BLE001  the stream must never raise into training
                # What the failure is, worked out first and set once: a reader of `last_error` (a test, a close on
                # another thread) never sees the raw error that one of the readings below replaces.
                found: BaseException = _scrubbed(_without_traceback(error), self._token)
                if isinstance(found, ProxyUnusable):
                    # A refusal for good, made before any connection: said once (with the heartbeat's), nothing more
                    # is tried. Training is not told; the local file keeps every line.
                    self.last_error = self._stopped_for_good = found
                    _say_proxy_unusable(getattr(found, "variable", "the proxy variable"))
                    return
                if self.refused_batches != refused and self.last_refused is not None:
                    # RS10: the stream ended because the server refused a batch for good, and said so.
                    named = self.last_refused
                    column = f" (column {named['column']!r})" if named.get("column") else ""
                    found = BatchRefused(
                        f"the server refused bytes {named['start_byte_offset']} to {named['end_byte_offset']} for good"
                        f"{column}, {self.refused_batches} batch(es) so far; the stream goes on from byte "
                        f"{named['end_byte_offset']} ({self._scrub(str(error))[:200]})"
                    )
                older = self._older(error)
                malformed = self._malformed(error) if older is None else None
                refused_run = self._run_id_refused(error) if older is None and malformed is None else None
                # Closed at the cap (or by a peer that closes every connection): read so, and said with the outage's
                # line below, once per outage, instead of gRPC's text.
                closed = (self._closed(error) if older is None and malformed is None and refused_run is None
                          and self.refused_batches == refused else None)
                self.last_error = older or malformed or refused_run or closed or found
                self._note_stream_end(error)
                if refused_run is not None:
                    # A refusal for good: no stream of this sender can be taken, so it stops here, said once, and
                    # nothing more is tried. Training is not told; the local file keeps every line.
                    self._stopped_for_good = refused_run
                    try:
                        print(f"tensorquill: {refused_run}. This sender stops and sends nothing more; {self.path} "
                              "keeps every line. Training continues; said once.", file=sys.stderr)
                    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
                        pass
                    return
            if self._progress:
                self._progress = False
                ceiling = self._backoff_base
                self._reported = False
            elif isinstance(self.last_error, OlderServer):
                # Said once per sender, in place of the outage's line: retrying cannot help until the
                # server is upgraded, and the sender keeps trying for when it is.
                self._reported = True
                if not self._said_older:
                    self._said_older = True
                    try:
                        print(f"tensorquill: {self.last_error}. Training continues; said once.", file=sys.stderr)
                    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
                        pass
            elif isinstance(self.last_error, MalformedBatch):
                # Said once per sender, on a line of its own: the generic outage line would read as a
                # server that is down. `_reported` is left as it is, so a different outage later is
                # still said once with that line. The retry, the offset and the counts are as for it.
                if not self._said_malformed and not self._closing.is_set():
                    self._said_malformed = True
                    try:
                        print(f"tensorquill: {self.last_error}. It is sent again from byte {self.last_error.start} "
                              f"at the backoff, and {self.path} stays complete. If this repeats, this tensorquill is "
                              "encoding a record batch the server cannot read: please report it. Training "
                              "continues; said once.", file=sys.stderr)
                    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
                        pass
            elif not self._reported and not self._closing.is_set():
                # Say once per outage that nothing is arriving: a wrong token or address
                # would otherwise stay silent until close(). close() reports on its own.
                self._reported = True
                if isinstance(self.last_error, LocalFileUnreadable):
                    message = (f"tensorquill: {self.last_error}, so nothing more of it can be streamed to "
                               f"{self.endpoint}. Training continues; the sender tries the file again later.")
                else:
                    message = (f"tensorquill: streaming to {self.endpoint} is failing ({self.last_error}). Training "
                               f"continues and {self.path} stays complete; the sender keeps retrying.")
                    message += self._through_proxy()
                with contextlib.suppress(Exception):  # a closed stderr is not the stream's failure
                    print(message, file=sys.stderr)
            if self._closing.is_set():
                if time.monotonic() >= self._deadline or isinstance(self.last_error, LocalFileUnreadable):
                    return  # close() says the file cannot be read; waiting would not change that
                if not was_closing and not retried_on_close:
                    retried_on_close = True
                    ceiling = self._backoff_base
                    continue
                delay, ceiling = self._backoff(ceiling)
                remaining = self._deadline - time.monotonic()
                if remaining <= 0:
                    return
                time.sleep(min(delay, remaining))
                if time.monotonic() >= self._deadline:
                    return
                continue
            delay, ceiling = self._backoff(ceiling)
            if self._closing.wait(delay):
                if time.monotonic() >= self._deadline:
                    return
                retried_on_close = True
                ceiling = self._backoff_base

    def _backoff(self, ceiling: float) -> tuple[float, float]:
        """Full jitter: a delay drawn below `ceiling`, and the next ceiling, doubled and held at
        the cap, so a long outage keeps retrying every `backoff_cap` seconds at most."""
        ceiling = min(self._backoff_cap, max(0.0, ceiling))
        return self._random.uniform(0.0, ceiling), min(self._backoff_cap, ceiling * 2.0)

    def _resume(self) -> int:
        """Where this stream may start as far as this side can tell: the saved offset when the
        offset file names this run and rank and the file's bytes match its digests, else 0 (the
        server drops what it already has), with `replayed` saying why. A saved offset above 0 is
        used only once the server has named its store (`_bound`), so the address is checked here
        only for an offset saved without a store ID. Raises `LocalFileUnreadable` when the file
        cannot be read."""
        binding = read_binding(self.offset_path)
        self._binding = binding
        offset = binding["offset"]
        try:
            head, tail = _windows(self.path, 0)
            reason = None
            checked = ("run_id", "rank") if _store_of(binding) else ("endpoint", "run_id", "rank")
            if offset and any(binding.get(key) != self._destination[key] for key in checked):
                reason = "the offset file names another server, run or rank" if "endpoint" in binding else (
                    "the offset file names no server or file")
            elif offset:
                try:
                    found_head, found_tail = _windows(self.path, offset)
                except ValueError:
                    reason = f"the file is shorter than its saved offset {offset}"
                else:
                    if (_digest(found_head), _digest(found_tail)) != (binding.get("head"), binding.get("tail")):
                        reason = "the file's bytes are not the ones the offset was saved for"
                    else:
                        head, tail = found_head, found_tail
        except OSError as error:
            raise LocalFileUnreadable(f"{self.path} cannot be read ({error})") from None
        self.replayed = reason
        self._head, self._tail = head, tail
        with self._pending_lock:
            self._pending.clear()
            self._starts.clear()
        return 0 if reason else offset

    def _bound(self, store_id: str | None) -> str | None:
        """Why the saved offset that passed `_resume` must not be used with the store this stream's
        server named in its first ack (`store_id`, None from a server that names none), or None."""
        if store_id is None:  # a server built before the store ID: bound to its address, as before
            if self._binding.get("endpoint") != self._destination["endpoint"]:
                return "the offset file names another server, run or rank"
            return None
        saved = _store_of(self._binding)
        if saved is None:
            return "the offset was saved before the server named its store"
        if saved != store_id:
            return "the server's store is not the one the offset was saved for"
        return None  # the same store, at this address or another

    def _replay(self, reason: str) -> None:
        """Start this stream again at byte 0, for `reason`. A replay for want of the same store is
        said once per sender: the stream may be opened again before the first ack is stored."""
        self.replayed = reason
        self._head, self._tail = b"", b""
        with self._pending_lock:
            self._pending.clear()
            self._starts.clear()
        if "store" in reason and not self._said_store:
            self._said_store = True
            saved, named = _store_of(self._binding), self._store_id
            which = f" (store {named}; the offset was saved for store {saved})" if saved else f" (store {named})"
            with contextlib.suppress(Exception):  # a closed stderr is not the stream's failure
                print(
                    f"tensorquill: {reason}{which}, so {self.path} is sent to {self.endpoint} again from its start, "
                    f"once. The server keeps each step once; training is not affected.",
                    file=sys.stderr,
                )

    def _say_cleared(self, reason: str) -> None:
        """Once per sender: the file goes again from its first byte (`reason`) while its offset file counted batches
        refused for good (`refused_in_file`), so that count starts again from 0 with what this server takes."""
        self._say_verdicts_dropped(reason)
        refused = _refused_of(self._binding)
        if not refused or self._said_cleared:
            return
        self._said_cleared = True
        try:
            print(f"tensorquill: {reason}, so {self.path} is sent from its first byte, and the {refused} batch(es) "
                  f"refused for good where its offset was saved are sent to {self.endpoint} again: "
                  "sender.refused_in_file counts only what this one refuses.", file=sys.stderr)
        except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
            pass

    def _say_verdicts_dropped(self, reason: str) -> None:
        """Once per sender: the file goes again from its first byte (`reason`) while its offset file kept verdicts
        other than stored or replayed (`verdicts_in_file`), which are dropped: the counts start again from what this
        server answers. Never raises."""
        dropped = _verdicts_of(self._binding)
        if not dropped or getattr(self, "_said_verdicts_dropped", False):
            return
        self._said_verdicts_dropped = True
        try:
            counts = ", ".join(f"{n} {kind}" for kind, n in dropped.items())
            print(f"tensorquill: {reason}, so {self.path} is sent from its first byte, and the verdicts its offset file "
                  f"kept from the earlier send ({counts}) are dropped: sender.verdicts_in_file counts only what "
                  f"{self.endpoint} answers now.", file=sys.stderr)
        except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
            pass

    def _note_stream_end(self, error: BaseException) -> None:
        """Keep what would explain a stream that ended before this sender said it was done writing,
        as `last_stream_end`: the error and the gRPC status it names (code and name, from the text
        pyarrow gives, "gRPC client debug context: UNAVAILABLE:..."), its details, what the ack
        reader and `writer.close()` raised (one can hide the other), how long the stream had been
        open, the file bytes, batches and Arrow bytes it sent, the acks it got and the last offset
        acknowledged. Not for a file that cannot be read (that is not the stream's ending) or a
        stream the sender closed. The token is cut out of every text kept; no header is kept.
        Never raises, and changes nothing the sender does."""
        try:
            life = self._life
            self._life = None
            if isinstance(error, LocalFileUnreadable) or (life is not None and life.get("done_writing")):
                return
            text = self._scrub(f"{error}")
            name = _grpc_status_name(text, error)
            opened = life.get("opened") if life else None
            self.last_stream_end = {
                "at": time.time(),
                "error": type(error).__name__,
                "grpc_code": _GRPC_CODES.get(name) if name else None,
                "grpc_status": name,
                "details": text[:500],
                "ack_reader_error": life.get("ack_error") if life else None,
                "writer_close_error": life.get("close_error") if life else None,
                "stream_opened": opened is not None,
                "seconds_open": round(time.monotonic() - opened, 3) if opened is not None else None,
                "start_offset": life.get("start", 0) if life else 0,
                "bytes_sent": (life.get("sent", 0) - life.get("start", 0)) if life else 0,
                "batches_sent": life.get("batches", 0) if life else 0,
                "arrow_bytes_sent": life.get("arrow_bytes", 0) if life else 0,
                "acks": life.get("acks", 0) if life else 0,
                "last_acked_offset": self._acked,
                "sender_closing": self._closing.is_set(),
            }
        except Exception:  # noqa: BLE001  explaining a failure must never be one
            pass

    def _older(self, error: BaseException) -> OlderServer | None:
        """An `OlderServer` when the stream that ended with `error` was refused for its batch metadata
        version, else None. The refusal can be the error itself (the server's status, raised by a write
        or the close), or what the ack reader or `writer.close()` met, behind another error (a stream
        that asked for the store with an empty batch and got no answer). Never raises."""
        try:
            life = self._life or {}
            texts = [f"{error}", f"{life.get('ack_error') or ''}", f"{life.get('close_error') or ''}"]
            reads = next((found for found in map(_older_server_reads, texts) if found is not None), None)
            if reads is None:
                return None
            return OlderServer(
                f"the server at {self.endpoint} speaks an older protocol: upgrade tensorquill-server "
                f"(pip install -U tensorquill-server). It reads batch schema_version{'s' if ' ' in reads else ''} "
                f"{reads} and this tensorquill "
                f"sends version {SCHEMA_VERSION}, the upload proof's, and sends no older version to a server that cannot "
                f"check the proof, so it acknowledges nothing; {self.path} keeps every line, and "
                "they are sent once the server is upgraded")
        except Exception:  # noqa: BLE001  explaining a failure must never be one
            return None

    def _malformed(self, error: BaseException) -> MalformedBatch | None:
        """A `MalformedBatch` when the stream that ended with `error` was ended by the server because it
        could not decode a record batch (its `MALFORMED_BATCH`, in the error itself or behind another,
        as `_older` reads them), else None. It names the byte the bytes are sent again from: the offset
        the server last confirmed. Never raises."""
        try:
            life = self._life or {}
            texts = [f"{error}", f"{life.get('ack_error') or ''}", f"{life.get('close_error') or ''}"]
            if not any(MALFORMED_BATCH in text for text in texts):
                return None
            start = read_binding(self.offset_path)["offset"]
            found = MalformedBatch(f"the server at {self.endpoint} could not decode the record batch this sender sent "
                                   f"from byte {start} of {self.path}: {MALFORMED_BATCH}")
            found.start = start
            return found
        except Exception:  # noqa: BLE001  explaining a failure must never be one
            return None

    def _closed(self, error: BaseException) -> ConnectionClosedAtOnce | None:
        """A `ConnectionClosedAtOnce` when the stream that ended with `error` could not connect because the server
        closed each connection as soon as it was accepted (in the error itself or behind another, as `_older` reads
        them), else None. Never raises."""
        try:
            life = self._life or {}
            return _closed_at_once(self.endpoint, self._scrub(f"{error}"), f"{life.get('ack_error') or ''}",
                                   f"{life.get('close_error') or ''}")
        except Exception:  # noqa: BLE001  explaining a failure must never be one
            return None

    def _run_id_refused(self, error: BaseException) -> RunIdRefused | None:
        """A `RunIdRefused` when the stream that ended with `error` was refused for its run ID (`RUN_ID_REFUSED`, in
        the error itself or behind another, as `_older` reads them), else None. Never raises."""
        try:
            life = self._life or {}
            # The text and the status the server sends it with, INVALID_ARGUMENT: the same words under another status
            # (an UNAVAILABLE or INTERNAL that quotes them) are no refusal for good, and are retried.
            texts = [(f"{error}", error), (f"{life.get('ack_error') or ''}", None),
                     (f"{life.get('close_error') or ''}", None)]
            found = next((text for text, raised in texts if RUN_ID_REFUSED in text
                          and _grpc_status_name(text, raised if raised is not None else ValueError()) == "INVALID_ARGUMENT"),
                         None)
            if found is None:
                return None
            reason = found[found.index(RUN_ID_REFUSED):].splitlines()[0].split(". gRPC client debug context")[0]
            return RunIdRefused(f"the server at {self.endpoint} refused run ID {self.run_id!r} for good "
                                f"({self._scrub(reason)[:200]})")
        except Exception:  # noqa: BLE001  explaining a failure must never be one
            return None

    def _scrub(self, text: str) -> str:
        """`text` with the token cut out, should a server or library ever echo it."""
        if self._token:
            text = text.replace(self._token, "<token>")
        return text

    def _brief(self, error: BaseException | None) -> str | None:
        """`error` as short text, the token cut out. Only text is kept of an error here: its traceback
        holds the stream's frames, the cycle `_without_traceback` is there to avoid. Never raises."""
        if error is None:
            return None
        try:
            return self._scrub(f"{type(error).__name__}: {error}")[:300]
        except Exception:  # noqa: BLE001  an error whose str() raises
            return type(error).__name__

    def _refusal(self, refused: Any) -> None:
        """A batch the server refused for good (RS10, detector rules contract part 8), told on the
        acknowledgement channel before the status that ends the stream:
        `{"start_byte_offset": S, "end_byte_offset": E, "column": ...}`.

        The saved offset moves for two reasons only: the server stored the bytes (`_ack`), or it
        refused, naming exactly the range this sender sent, a batch: S is the last offset the server
        confirmed and E the end of a batch this stream sent that began at S. Then the batch is
        counted (`refused_batches`), E is saved as the offset, as an ack of E would be, and the next
        stream goes on from E without sending those bytes again. Anything else (no range, a start or
        an end that is not this sender's, an answer that cannot be read) moves nothing: the bytes go
        again from the last confirmed offset, as before. Runs on the ack thread."""
        try:
            start, end = refused["start_byte_offset"], refused["end_byte_offset"]
            column = refused.get("column")
        except Exception:  # noqa: BLE001  not a range: nothing moves
            return
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (start, end)) or end <= start:
            return
        with self._pending_lock:
            identity = self._pending.get(end)
            batches = dict(self._starts)
        if identity is None or not refusal_outcome(self._acked, refused, batches, self._acked)[1]:
            return
        refused_now = self._refused_acked + 1
        with self._pending_lock:
            for done in [done for done in self._pending if done <= end]:
                self._batch_rows.pop(done, None)  # a refused batch's rows are not acknowledged, so not accounted
        self._save(end, identity, refused_now)
        self._acked = end
        self._refused_acked = refused_now
        self._left_out_acked = identity.get("left_out", 0)
        with self._pending_lock:
            for done in [done for done in self._pending if done <= end]:
                del self._pending[done]
                self._starts.pop(done, None)
        self.refused_batches += 1
        self.last_refused = {"start_byte_offset": start, "end_byte_offset": end,
                             "column": column if isinstance(column, str) else None}
        self._progress = True  # the offset moved: the next stream goes at once, not after a backoff
        if not self._said_refused:
            self._said_refused = True
            try:
                print(
                    f"tensorquill: {self.endpoint} refused bytes {start} to {end} of {self.path} for good"
                    f"{f' (column {column!r})' if isinstance(column, str) else ''}, so those steps are not stored "
                    f"and are not sent again; the stream goes on from byte {end}. The local file has them. "
                    "Said once; sender.refused_batches counts them.",
                    file=sys.stderr,
                )
            except Exception:  # noqa: BLE001
                pass

    def _say_moved(self, moved: list[tuple[int, str]]) -> None:
        """Count fields sent in `extra_json` because their column cannot hold the value, and say the
        first once per sender. Never raises."""
        self.moved_fields += len(moved)
        if self._said_moved:
            return
        self._said_moved = True
        step, key = moved[0]
        try:
            print(
                f"tensorquill: step {step}'s {key!r} cannot be held by its column in the stream to {self.endpoint} "
                f"(a number out of range, or text Arrow cannot encode), so it is sent in extra_json with the rest of "
                f"the step, and the server reads it as absent. {self.path} has it as written. Said once; "
                "sender.moved_fields counts them.",
                file=sys.stderr,
            )
        except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
            pass

    def _say_skipped(
        self, start: int, lines: list[bytes], places: list[int], refused: list[tuple[int, str, Any]],
        steps: list[Any],
    ) -> None:
        """Say the first line left out for a key once per sender (wave AG): its byte offset in the
        file, its step, and the field. `start` is the byte offset of `lines[0]`; `places` maps each
        record's index to its line, and `steps` holds each record's `step` as written. Every such
        line is counted in `skipped_lines`. Never raises."""
        if self._said_skipped or not refused:
            return
        self._said_skipped = True
        try:
            index, field, value = refused[0]
            line_index = places[index]
            offset = start + sum(len(line) + 1 for line in lines[:line_index])
            where = f"byte {offset}"
            if is_gzip_records(self.path):  # the offset counts the file's own bytes: a member's, not a line's
                where = f"line {line_index + 1} of the gzip members from byte {start}"
            step = steps[index]
            found = "absent" if value is MalformedRecordError.ABSENT else _shown(value)
            if field == "schema_version":
                why = ('schema version 2 is the scalar-only record, which has "record": "scalars"; sent, it would '
                       "be stored as a step no reader takes")
            elif field in SENDER_FIELDS and isinstance(value, int) and not isinstance(value, bool) and value < 0:
                why = "tensorquill reads an integer of 0 or more; the server would refuse the whole batch holding it"
            else:
                why = "its column in the stream cannot hold it"
            shown_step = "" if step is MalformedRecordError.ABSENT else f" (step {_shown(step)})"
            print(
                f"tensorquill: the line at {where} of {self.path}{shown_step} is not sent to {self.endpoint}: "
                f"its {field} is {found}, and {why}. The lines after it are sent, and the file keeps it as written. "
                "Said once; sender.skipped_lines counts such lines.",
                file=sys.stderr,
            )
        except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
            pass

    def _sent(self, data: bytes, end: int, left_out: int = 0) -> int:
        """Move the identity windows past `data`, the bytes just sent, which end at `end`, and return
        where they begin: the start a refusal of them must name (RS10), which the batch's metadata
        states too (`start_byte_offset`). `left_out` is the count of lines of this run left out from
        byte 0 to `end` (`left_out_lines`), which the offset file keeps beside `end` once it is
        confirmed; 0 is not written."""
        start = end - len(data)
        if len(self._head) < HEAD_BYTES:
            self._head += data[: HEAD_BYTES - len(self._head)]
        self._tail = (self._tail + data[-TAIL_BYTES:])[-TAIL_BYTES:]
        with self._pending_lock:
            self._pending[end] = {"head": _digest(self._head), "tail": _digest(self._tail),
                                  **({"left_out": left_out} if left_out else {})}
            self._starts[end] = start  # where the batch that ends here began (RS10)
        return start

    def _ack(self, offset: int, store_id: str | None = None, counts: Mapping[str, int] | None = None) -> None:
        """Take the server's ack of `offset`, which names `store_id` when the server names its store, and the verdict
        `counts` it carries (`_counts_of`). An ack naming another store than this stream's first ack did ends the
        stream: its offset is not this store's to confirm. The counts are taken when the offset is acknowledged now or
        was before; counts with an offset this sender does not take (yet) are held by it, and taken once it is."""
        if self._take_offset(offset, store_id, counts):
            return  # the counts were written with the offset they came with
        if counts:
            if offset <= self._acked:
                self._count(counts)
            else:
                held = self._held.setdefault(offset, {})
                for kind, n in counts.items():
                    held[kind] = held.get(kind, 0) + n
        self._release_held()
        self._resave()

    def _release_held(self) -> None:
        """Count the held verdicts whose offset is now acknowledged."""
        for offset in sorted(o for o in self._held if o <= self._acked):
            self._count(self._held.pop(offset))

    def _take_offset(self, offset: int, store_id: str | None, counts: Mapping[str, int] | None = None) -> bool:
        """`_ack`'s offset and store, as before the verdicts. When it moves the offset, the rows it covers, `counts` and
        the counts held for offsets it reaches are taken before the offset file is written, in one write, so a crash
        between leaves no file whose rows outrun its counts; returns whether it did."""
        if store_id is not None:
            if self._store_id is None:
                self._store_id = store_id
            elif store_id != self._store_id:
                raise ConnectionError(
                    f"the server named store {store_id} after naming store {self._store_id} on the same stream")
        if offset > self._acked:
            with self._pending_lock:
                identity = self._pending.get(offset)
            if identity is None:
                # An offset this stream did not send: the server keeps the highest offset of a
                # stream that ended before it stored it, and acks it on the next stream. When this
                # stream started again at byte 0 because the file was replaced, that offset is the
                # old file's, so it is not taken. Otherwise it is this file's, if the file reaches it.
                if self.replayed is not None:
                    return False
                try:
                    identity = file_identity(self.path, offset)
                except (OSError, ValueError):
                    return False  # later acks name the batches this stream sends
            if "left_out" not in identity and self._left_out_acked:
                # An offset this stream did not send: the count confirmed so far, never more than is known.
                identity = {**identity, "left_out": self._left_out_acked}
            with self._pending_lock:
                done = [end for end in self._pending if end <= offset]
                rows = sum(self._batch_rows.pop(end, 0) for end in done)
            self._rows_acked += rows
            if counts:
                self._count(counts)
            for reached in sorted(o for o in self._held if o <= offset):
                self._count(self._held.pop(reached))
            self._save(offset, identity)
            self._acked = offset
            self._left_out_acked = identity.get("left_out", 0)
            with self._pending_lock:
                for end in done:
                    del self._pending[end]
                    self._starts.pop(end, None)
            self._progress = True
            self.last_error = None
            return True
        return False

    def _save(self, offset: int, identity: Mapping[str, Any], refused: int | None = None) -> None:
        """Write the offset file at `offset` with the file's `identity` there and what it keeps beside: the store, the
        batches refused for good (`refused` when given, else the count so far), the verdicts of `NOT_PROVEN` kinds
        and the source ID. Runs on the ack thread."""
        refused = self._refused_acked if refused is None else refused
        verdicts = {kind: n for kind, n in self._verdicts_acked.items() if n}
        write_offset(self.offset_path, offset, {
            **self._destination, **identity,
            **({"store_id": self._store_id} if self._store_id is not None else {}),
            **({"refused": refused} if refused else {}),
            **({"verdicts": verdicts} if verdicts else {}),
            **({"rows": self._rows_acked, "accounted": self._accounted}
               if self._rows_acked or self._accounted else {}),
            **({"source_id": self._source_id} if self._source_id is not None else {}),
        })
        self._saved = (offset, dict(identity))
        self._verdicts_unsaved = False

    def _counts_of(self, document: Mapping[str, Any]) -> dict[str, int] | None:
        """The verdict counts of an acknowledgement, by kind: each count that is an integer of 0 or more (a bool, a
        negative number, text or a float is passed over, so its rows stay unaccounted), a kind not in `VERDICTS` kept
        under its own name. None when the answer has no `verdicts` object. Its `ledger` is kept as `last_ledger`."""
        ledger = document.get("ledger")
        if isinstance(ledger, int) and not isinstance(ledger, bool):
            self.last_ledger = ledger
        verdicts = document.get("verdicts")
        if not isinstance(verdicts, dict):
            return None
        return {kind: n for kind, n in verdicts.items()
                if isinstance(kind, str) and isinstance(n, int) and not isinstance(n, bool) and n >= 0}

    def _count(self, counts: Mapping[str, int]) -> None:
        """Count verdicts whose offset is acknowledged: every kind into `verdicts` and the rows accounted for; the
        kinds other than stored and replayed (`NOT_PROVEN`'s five, and a kind this tensorquill does not know, read as
        not proven) into `verdicts_in_file`, each said the first time this sender meets it. Runs on the ack thread."""
        new: list[tuple[str, int]] = []
        for kind, n in counts.items():
            self.verdicts[kind] = self.verdicts.get(kind, 0) + n
            self._accounted += n
            self._verdicts_unsaved = True
            if kind in ("stored", "replayed") or n <= 0:
                continue
            self._verdicts_acked[kind] = self._verdicts_acked.get(kind, 0) + n
            if kind not in self._said_verdicts:
                self._said_verdicts.add(kind)
                new.append((kind, n))
        for kind, n in new:
            records = "1 record" if n == 1 else f"{n} records"
            what = {
                "conflict": f"already holds {records} of {self.path} at the same step with other bytes or another place "
                            "than this file's line (conflict): the store's copy is not this file's",
                "gap": f"has lost {records} of {self.path} that it had acknowledged before (gap)",
                "late": f"did not store {records} of {self.path} that came after it had stored later steps (late)",
                "unproven": f"cannot compare {records} of {self.path} with what it holds, stored without the proof "
                            "(unproven)",
                "dropped": f"could not store {records} of {self.path} (dropped)",
            }.get(kind, f"answered {records} of {self.path} with a verdict this tensorquill does not know ({kind!r}), "
                        "read as not proven")
            try:
                print(f"tensorquill: {self.endpoint} {what}. The stream goes on, the local file keeps every line, and "
                      "close() returns False. Said once; sender.verdicts counts them.", file=sys.stderr)
            except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
                pass

    def _resave(self) -> None:
        """Write the verdict counts an acknowledgement added when it did not move the offset: at the offset this
        stream last wrote, or the saved one it resumed from. Runs on the ack thread."""
        if not self._verdicts_unsaved or not self._acked:
            return
        if self._saved is not None and self._saved[0] == self._acked:
            self._save(*self._saved)
        elif self._binding.get("offset") == self._acked and "head" in self._binding and "tail" in self._binding:
            identity = {"head": self._binding["head"], "tail": self._binding["tail"],
                        **({"left_out": self._left_out_acked} if self._left_out_acked else {})}
            self._save(self._acked, identity)

    def _say_keepalive_unanswered(self) -> None:
        """Once per sender: a quiet stream's keep-alives went unanswered, so it is opened again. Never raises."""
        if self._said_keepalive:
            return
        self._said_keepalive = True
        try:
            print(f"tensorquill: {self.endpoint} answered none of the last {KEEPALIVE_MISSED} keep-alives on the quiet "
                  f"stream of {self.path} ({self._keepalive:g} s apart), so the stream is taken as dead (a proxy "
                  "between may have cut it) and opened again from the confirmed offset. Training continues; said once.",
                  file=sys.stderr)
        except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
            pass

    def _source_at_start(self, start: int) -> str | None:
        """The source ID of a stream that starts at `start`: None at 0 (the first batch's bytes give it); else from
        the identity window `_resume` read when it holds the first unit (so it agrees with the offset file's `head`
        digest, taken over the same bytes), else the one the offset file keeps, else read from the file."""
        if start == 0:
            return None
        found = _source_in(self._head, is_gzip_records(self.path))
        return found or _source_of(self._binding) or source_id_of(self.path)

    def _stream(self) -> None:
        import pyarrow as pa
        import pyarrow.flight as flight

        unusable = _grpc_proxy_unusable(self._location)
        if unusable is not None:  # before anything of a stream: no connection is made, no stream end is kept
            refused = ProxyUnusable(proxy_unusable_words(unusable))
            refused.variable = unusable
            raise refused
        life: dict[str, Any] = {"opened": None, "start": 0, "sent": 0, "batches": 0, "arrow_bytes": 0, "acks": 0}
        # A new stream: from here no answer read for an earlier one changes anything (its reader checks the number
        # under the same lock before it takes an answer).
        with self._answers_lock:
            self._stream_no += 1
            number = self._stream_no
            self._acked = 0
            self._left_out_acked = 0
            self._refused_acked = 0  # until the saved offset is taken: a stream from byte 0 is judged afresh
            self._verdicts_acked = {}  # the same for the upload proof's verdicts and its accounting
            self._rows_acked = self._accounted = 0
            self._batch_rows = {}
            self._held = {}
            self._verdicts_unsaved = False
            self._saved = None
            self._source_id = None
        self._life = life  # read by `_note_stream_end` if this stream fails
        saved = self._resume()  # 0 when the file is not the one the offset was saved for
        # A saved offset is used once the server has named its store, in answer to an empty first
        # batch (L3): until then nothing past byte 0 is sent and nothing is counted as confirmed.
        probing = saved > 0
        if self.replayed is not None:
            self._say_cleared(self.replayed)
        left_out = 0  # lines of this run left out from byte 0 to `sent` (`left_out_lines`)
        self._store_id = None
        sent = 0
        schema = flight_schema()  # the record's columns, which `prove_batch` follows with the proof's
        wire = sent_schema()
        if self._from_serve:
            self._token = served_token(self._location)
        headers = [(b"authorization", f"Bearer {self._token}".encode())] if self._token else []
        client_kwargs: dict[str, Any] = {
            "generic_options": [("grpc.keepalive_time_ms", 30_000), ("grpc.keepalive_timeout_ms", 10_000),
                                *_proxy_channel_options(self._location)],
        }
        if self._tls_root_certs is not None:
            client_kwargs["tls_root_certs"] = self._tls_root_certs
        _say_trace_with_proxy_credentials(self._location)
        client = flight.FlightClient(self._location, **client_kwargs)
        handed = False  # the client is ended with its call (`_end_call`), not here
        try:
            descriptor = flight.FlightDescriptor.for_path("runs", self.run_id, f"rank={self.rank}")
            writer, reader = client.do_put(descriptor, wire, flight.FlightCallOptions(headers=headers))
            life["opened"] = time.monotonic()
            failure: list[BaseException] = []
            ended = threading.Event()
            answered = threading.Event()  # the first ack has come: it names the store, or none
            decided = threading.Event()  # and this thread has chosen where the stream starts
            named: list[str | None] = []
            chose: list[bool] = []

            def read_acks() -> None:
                try:
                    while True:
                        buffer = reader.read()
                        if buffer is None:
                            return
                        with self._answers_lock:
                            if number != self._stream_no:
                                return  # an answer on a stream already let go: nothing of it is taken
                            if not take(buffer):
                                return
                except BaseException as error:  # noqa: BLE001
                    failure.append(error)
                    life["ack_error"] = self._brief(error)  # text only: an error's traceback holds this stream
                finally:
                    ended.set()

            def take(buffer: Any) -> bool:
                """One answer of this stream, taken under `_answers_lock`; False when the reader is to stop."""
                life["acks"] += 1
                life["answered_at"] = time.monotonic()  # the keep-alive is due from here (or from the last one sent)
                document = _json_loads(buffer.to_pybytes())
                if isinstance(document, dict) and KEEPALIVE_KEY in document and "end_byte_offset" not in document:
                    # A keep-alive's answer from a server of the proof: `{"keepalive": k, "store_id"}`, no offset (the
                    # store ID absent until the server has read it). Counted as alive above; its store is checked as
                    # an ack's is, and nothing moves.
                    self._ack(0, _store_of(document))
                    return True
                offset, store_id = int(document["end_byte_offset"]), _store_of(document)
                counts = self._counts_of(document)
                if probing and not answered.is_set():
                    named.append(store_id)
                    answered.set()
                    decided.wait()  # its offset is taken once the stream knows where it starts
                    if not chose:
                        return False  # the stream failed before it chose: nothing of this store is taken
                refused = document.get("refused")
                if refused is not None:
                    with self._pending_lock:
                        batches = dict(self._starts)
                    offset = refusal_outcome(offset, refused, batches, self._acked)[0]
                self._ack(offset, store_id, counts)
                if refused is not None:
                    self._refusal(refused)
                    self._release_held()
                    self._resave()
                return True

            acks = threading.Thread(target=read_acks, name="tensorquill-flight-acks", daemon=True)
            acks.start()
            waiting_since: float | None = None
            first_batch = True

            def metadata_for(end: int, steps: list[int], asking: bool = False, start: int | None = None,
                             ending: Mapping[str, Any] | None = None, skipped: list[list[int]] | None = None,
                             keepalive: int | None = None) -> bytes:
                """A batch's metadata. The empty batch that asks for the store (`asking`) carries no
                manifest: that rides on the stream's first batch of rows, as before the question.
                A batch of rows states where its bytes begin (`start`, RS10, wave AE): a server that
                has acknowledged nothing for the rank since it started names a refusal of the batch
                from there. It is the same number `_starts` holds, so a refusal that names it is one
                `_refusal` can confirm; the asking batch claims no bytes and states none. The end batch
                (`ending`, the rank's end) claims none either: it carries no start and no manifest, and
                `end_byte_offset` is where the rows sent end.

                The upload proof's keys come last: a batch of rows names its file (`source_id`) and the units of its
                bytes it does not send (`skipped`, `prove_batch`); a keep-alive is the store question's metadata with
                `keepalive`, its number on this stream from 1."""
                nonlocal first_batch
                asking = asking or ending is not None
                metadata = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": self.run_id,
                    "rank": self.rank,
                    "min_step": min(steps) if steps else None,
                    "max_step": max(steps) if steps else None,
                    "end_byte_offset": end,
                    # Where the batch's bytes begin (RS10, wave AE): on every batch since the upload proof's second round
                    # (Dec 5, 2026), an empty one claiming no bytes naming its end, since a server of the proof refuses
                    # an empty version-3 batch that names none as its stream's first. A server older than it ignores it.
                    "start_byte_offset": start if start is not None and not asking else end,
                    **({"world_size": self.world_size} if self.world_size else {}),
                    # Optional, and unknown to a server older than it, which ignores it.
                    **({"sender_attempt": self._attempt} if self._attempt is not None else {}),
                    # Optional, and unknown to a server older than it, which ignores it.
                    **({MANIFEST_KEY: self.manifest} if first_batch and self.manifest and not asking else {}),
                    # The end message (section 9): declared on every batch, the end on the last one only.
                    **({END_VERSION_KEY: END_VERSION} if self._sends_end else {}),
                    **({RANK_END_KEY: dict(ending)} if ending is not None else {}),
                    **({"source_id": self._source_id, "skipped": skipped or []}
                       if (start is not None and not asking) or self._source_id is not None else {}),
                    **({KEEPALIVE_KEY: keepalive} if keepalive is not None else {}),
                }
                first_batch = first_batch and asking
                return json.dumps(metadata).encode()

            try:
                if probing:
                    self._source_id = self._source_at_start(saved)  # the question names the file too
                    try:
                        # No rows and no bytes claimed: the server answers it at once with what it
                        # already holds (an offset of 0 on this stream) and, when it has one, its store ID.
                        empty = pa.RecordBatch.from_pylist([], schema=wire)
                        writer.write_with_metadata(empty, pa.py_buffer(metadata_for(0, [], asking=True)))
                        while not answered.is_set() and not ended.is_set():
                            if self._closing.is_set() and time.monotonic() >= self._deadline:
                                break
                            answered.wait(self._poll_seconds)
                        if not answered.is_set():
                            if failure:
                                raise failure[0]
                            raise ConnectionError(
                                "the server did not answer the stream's first batch, so the saved offset was not used")
                        self._store_id = named[0]
                        reason = self._bound(named[0])
                        if reason is None:
                            self._acked = sent = saved
                            self._left_out_acked = left_out = _left_out_of(self._binding)
                            self._refused_acked = _refused_of(self._binding)
                            self._verdicts_acked = _verdicts_of(self._binding)
                            self._rows_acked = _count_of(self._binding, "rows")
                            self._accounted = _count_of(self._binding, "accounted")
                            life["start"] = life["sent"] = saved
                        else:
                            self._replay(reason)
                            self._say_cleared(reason)
                        chose.append(True)
                    finally:
                        decided.set()
                if sent == 0 or self._source_id is None:
                    self._source_id = self._source_at_start(sent)
                # The keep-alive (`KEEPALIVE_SECONDS`): written by this thread alone, between the batches it writes, so
                # it never races a data batch on the writer. It is due an interval after the later of the server's last
                # answer on this stream (`life["answered_at"]`, set by the ack reader) and the last keep-alive sent
                # (`asked_since`), from the stream's start before either: a data write does not put it off, so neither
                # side of the stream is silent for longer than the interval (and a round trip) whatever the server's
                # flush time. `asked_at` is the count of answers when the last keep-alive went, so any answer after it
                # counts as alive.
                opened_at = asked_since = time.monotonic()
                keepalives = unanswered = 0
                asked_at: int | None = None
                # The ack reader returning is how a stream the server ended shows up here;
                # the server's status (such as "ingest buffer full") is raised by close().
                while not ended.is_set():
                    closing = self._closing.is_set()  # read before the file, so nothing is missed
                    units, end, raw = read_units(self.path, sent, self._batch_steps, self._batch_bytes)
                    lines = [line for unit in units for line in unit.lines]
                    now = time.monotonic()
                    if units and waiting_since is None:
                        waiting_since = now
                    # The lines' bytes, not the file's: a gzip file's offsets count its compressed bytes, and its
                    # batch is whole members (`read_batch`), so it may pass the step and byte caps by one member.
                    full = (len(lines) >= self._batch_steps
                            or sum(len(line) + 1 for line in lines) >= self._batch_bytes)
                    if units and (full or closing or now - waiting_since >= self._batch_seconds):
                        proof = prove_batch(units, self.run_id, schema)
                        self.skipped_lines += proof.skipped + proof.unstorable
                        left_out += proof.unstorable
                        if proof.moved:
                            self._say_moved(proof.moved)
                        if proof.refused:
                            self._say_skipped(sent, proof.lines, proof.places, proof.refused,
                                              [r.get("step", MalformedRecordError.ABSENT) for r in proof.records])
                        start = self._sent(raw, end, left_out)
                        with self._pending_lock:
                            self._batch_rows[end] = proof.batch.num_rows
                        if self._source_id is None:
                            self._source_id = first_unit_id(units, raw, start) or source_id_of(self.path)
                        metadata = metadata_for(end, proof.steps, start=start, skipped=proof.skipped_units)
                        writer.write_with_metadata(proof.batch, pa.py_buffer(metadata))
                        sent = life["sent"] = end
                        life["batches"] += 1
                        life["arrow_bytes"] += proof.batch.nbytes
                        waiting_since = None
                        continue
                    if closing and not units:
                        break
                    due_from = max(life.get("answered_at") or opened_at, asked_since)
                    if self._keepalive > 0 and not closing and now - due_from >= self._keepalive:
                        if asked_at is not None:
                            unanswered = unanswered + 1 if life["acks"] == asked_at else 0
                            if unanswered >= KEEPALIVE_MISSED:
                                self._say_keepalive_unanswered()
                                raise KeepAliveUnanswered(
                                    f"the server answered none of {KEEPALIVE_MISSED} keep-alives sent "
                                    f"{self._keepalive:g} s apart on a quiet stream, so the stream is taken as dead "
                                    "and opened again")
                        keepalives += 1
                        asked_at = life["acks"]
                        empty = pa.RecordBatch.from_pylist([], schema=wire)
                        writer.write_with_metadata(empty, pa.py_buffer(metadata_for(0, [], asking=True,
                                                                                    keepalive=keepalives)))
                        self.keepalives_sent += 1
                        life["keepalives"] = keepalives
                        asked_since = time.monotonic()
                        continue
                    ended.wait(self._poll_seconds) if closing else self._closing.wait(self._poll_seconds)
                if not ended.is_set() and self._sends_end and not (self._end_unknown and self._rank_end is None):
                    # The sender's own close, every row sent: the rank's end, on an empty last batch before
                    # `done_writing()` (section 9). Never on the error path, which raised before this line and
                    # opens the stream again; nor on a stream the server ended (`ended`).
                    life["end_sent"] = True
                    empty = pa.RecordBatch.from_pylist([], schema=wire)
                    ending = self._rank_end if self._rank_end is not None else CLOSED_END
                    writer.write_with_metadata(empty, pa.py_buffer(metadata_for(sent, [], ending=ending)))
                if not ended.is_set():
                    life["done_writing"] = True  # from here an ending is the sender's own close
                    writer.done_writing()  # the server stores what it holds and sends the last ack
                    # Until the server ends the call, or every batch is confirmed and every row of them accounted for: a
                    # server that holds the call open after its last answer is not waited on to the deadline.
                    while not ended.wait(self._poll_seconds):
                        if time.monotonic() >= self._deadline:
                            break
                        if (not life.get("end_sent") and self._acked >= sent and self._rows_acked == self._accounted
                                and not self._held and not self._batch_rows):
                            break  # after the rank's end the server's own end of the call is waited for, as before
            except BaseException:
                handed = True
                if self._end_call(writer, client, life, bool(life.get("done_writing")))[0]:
                    ended.wait(ACK_DRAIN_SECONDS)  # the answers sent before the status are taken first
                raise
            handed = True
            error = self._end_call(writer, client, life, bool(life.get("done_writing")))[1]
            if error is not None:
                ended.wait(ACK_DRAIN_SECONDS)
                raise error
            if failure:
                raise failure[0]
            if self._acked < sent or not self._closing.is_set():
                raise ConnectionError("the server ended the stream before confirming every batch")
        finally:
            if not handed:
                _close_quietly(client)

    def _end_call(self, writer: Any, client: Any, life: dict[str, Any], wrote_done: bool) -> tuple[bool, Any]:
        """End a stream's call: `done_writing()` unless `wrote_done`, `writer.close()` and `client.close()`, on a daemon
        thread of their own (`tensorquill-flight-closer`), waiting `CALL_END_SECONDS` at most (less at a close, to its
        deadline). Returns whether they ended in that time, and what `writer.close()` raised (the server's status).

        `writer.close()` waits for the server to end the call, and a server can hold a call open after the sender ends
        its side: the sender waited in it for as long as the server held it, one call in 65 s (the review of e6309675,
        Apple M1 Pro, Dec 5, 2026, pyarrow 26.0.1), and pyarrow has no way to cancel a call. Past the bound the call is
        abandoned: its closer stays parked in `writer.close()` and its ack reader in `reader.read()` until the server
        ends the call, both daemon threads: two threads for each such call (counted by name with `threading.enumerate`
        after three runs of a stream let go by its keep-alives and a close, two parked calls and four threads each run,
        Apple M1 Pro, Dec 5, 2026; `parked_calls` counts the calls), and the next stream opens. An answer read on it later changes
        nothing (`_stream_no`)."""
        finished = threading.Event()
        errors: list[BaseException] = []

        def end() -> None:
            try:
                if not wrote_done:
                    try:
                        writer.done_writing()
                    except BaseException:  # noqa: BLE001  the close below says what the call ended with
                        pass
                writer.close()
            except BaseException as error:  # noqa: BLE001  the server's status, read by the stream
                errors.append(_without_traceback(error))
            finally:
                _close_quietly(client)
                finished.set()

        threading.Thread(target=end, name="tensorquill-flight-closer", daemon=True).start()
        bound = CALL_END_SECONDS
        if self._closing.is_set():
            bound = min(bound, max(0.05, self._deadline - time.monotonic()))
        if not finished.wait(bound):
            life["parked"] = True
            self.parked_calls += 1
            return False, None
        if errors:
            life["close_error"] = self._brief(errors[0])
        return True, (errors[0] if errors else None)


# gRPC's status codes by name (`grpc/status.h`), for the name pyarrow puts in an error's text.
_GRPC_CODES = {
    "OK": 0, "CANCELLED": 1, "UNKNOWN": 2, "INVALID_ARGUMENT": 3, "DEADLINE_EXCEEDED": 4, "NOT_FOUND": 5,
    "ALREADY_EXISTS": 6, "PERMISSION_DENIED": 7, "RESOURCE_EXHAUSTED": 8, "FAILED_PRECONDITION": 9, "ABORTED": 10,
    "OUT_OF_RANGE": 11, "UNIMPLEMENTED": 12, "INTERNAL": 13, "UNAVAILABLE": 14, "DATA_LOSS": 15, "UNAUTHENTICATED": 16,
}
# pyarrow's Flight errors by the status they stand for, when the text names none.
_FLIGHT_ERRORS = {
    "FlightUnavailableError": "UNAVAILABLE", "FlightInternalError": "INTERNAL", "FlightTimedOutError": "DEADLINE_EXCEEDED",
    "FlightCancelledError": "CANCELLED", "FlightUnauthenticatedError": "UNAUTHENTICATED",
    "FlightUnauthorizedError": "PERMISSION_DENIED",
}


def _grpc_status_name(text: str, error: BaseException) -> str | None:
    """The gRPC status an error from pyarrow's Flight client stands for: from its class where pyarrow
    gives the status one, else "grpc_status:N" in its text, else the name that opens pyarrow's
    "gRPC client debug context: UNAVAILABLE:..." (a text can name another status further in, "last
    error: UNKNOWN: ..."); None for an error that is not gRPC's (a server that ended the stream with
    OK, a local error)."""
    name = _FLIGHT_ERRORS.get(type(error).__name__)
    if name is not None:
        return name
    at = text.find("grpc_status:")
    if at >= 0:
        digits = ""
        for c in text[at + len("grpc_status:"):].lstrip():
            if not c.isdigit():
                break
            digits += c
        for name, code in _GRPC_CODES.items():
            if digits and code == int(digits):
                return name
    marker = "gRPC client debug context: "
    at = text.find(marker)
    if at >= 0:
        name = text[at + len(marker):].split(":", 1)[0].strip()
        if name in _GRPC_CODES:
            return name
    return None


def _without_traceback(error: BaseException) -> BaseException:
    """`error` and the exceptions it was raised from, without their tracebacks. A kept
    traceback holds the sender thread's frames, and through them the sender and the gRPC
    stream: a reference cycle. Freed by the garbage collector inside a forked DataLoader
    worker, the stream's gRPC channel then waits forever for threads the fork did not copy."""
    seen: set[int] = set()
    item: BaseException | None = error
    while item is not None and id(item) not in seen:
        seen.add(id(item))
        item.__traceback__ = None
        item = item.__cause__ or item.__context__
    return error


def _scrubbed(error: BaseException, token: str | None) -> BaseException:
    """`error`, or when its text holds `token` (should a server or library ever echo it), a `ConnectionError` naming
    its type with the token cut out as the sender's `_scrub` cuts it, so a kept error never holds the token."""
    if not token:
        return error
    try:
        text, shown = f"{error}", repr(error)
    except Exception:  # noqa: BLE001  an error whose str() raises: its type alone
        return ConnectionError(type(error).__name__)
    if token not in text and token not in shown:
        return error
    return ConnectionError(f"{type(error).__name__}: {text.replace(token, '<token>')}")


def _close_quietly(client: Any) -> None:
    if client is None:
        return
    try:
        client.close()
    except BaseException:  # noqa: BLE001  a client that cannot close is dropped as before
        pass


def send_file(
    path: str | Path,
    endpoint: str,
    run_id: str,
    rank: int = 0,
    *,
    timeout: float = 60.0,
    token: str | None = None,
    tls_root_certs: bytes | str | os.PathLike[str] | None = None,
) -> bool:
    """Send what a finished run's `.jsonl` file still owes the server. Returns whether the
    server confirmed the whole file and holds every line of this run in it: False while a line of
    this run was left out (`FlightSender.left_out_lines`, which the offset file keeps, so sending the
    file again says the same), and False while the server refused a batch of the file for good
    (`FlightSender.refused_in_file`, which the offset file keeps too, so every later send of the file says False
    until it goes from its first byte to another store, run or rank, which is said). A rank the server refuses (100,000 or more, lane AR-7) is not sent:
    that is said once and False returned at once, with no connection made."""
    return FlightSender(
        path, endpoint, run_id, rank, token=token, tls_root_certs=tls_root_certs, _said_from=2
    ).close(timeout)


# --- The hook used by `tensorquill.init` ------------------------------------------------


_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def thread_stacks() -> list[dict[str, Any]]:
    """Where each Python thread of this process is now, the main thread first and the calling
    thread and TensorQuill's own left out: `{"name", "main", "frames"}` with frames innermost
    first as `{"file", "line", "function"}`, with `"own": True` on a frame of TensorQuill's
    own code. File names, line numbers and function names only:
    no source text is read (the file system may be what hangs) and no local values are taken."""
    main = threading.main_thread().ident
    names = {t.ident: t.name for t in threading.enumerate()}
    me = threading.get_ident()
    threads = []
    for ident, frame in sys._current_frames().items():
        name = names.get(ident, f"thread-{ident}")
        if ident == me or name.startswith("tensorquill-"):
            continue
        keep = STACK_FRAMES if ident == main else STACK_OTHER_FRAMES
        frames = []
        while frame is not None and len(frames) < keep:
            code = frame.f_code
            entry = {"file": code.co_filename[-200:], "line": frame.f_lineno, "function": code.co_name[:80]}
            if code.co_filename.startswith(_PACKAGE):
                entry["own"] = True
            frames.append(entry)
            frame = frame.f_back
        threads.append({"name": name[:80], "main": ident == main, "frames": frames})
    threads.sort(key=lambda t: (not t["main"], t["name"]))
    return threads[:STACK_THREADS]


class Heartbeat:
    """Tells the server, from a thread of its own, that this rank's process is alive and which
    phase it is in, whether or not it is stepping.

    That is what lets the server tell a rank that is evaluating or saving a checkpoint (its
    heartbeats go on, its phase is not `train`) from one that is stuck in training (its
    heartbeats go on, its phase is `train`, no step arrives) and from a frozen or vanished
    process (the heartbeats stop). The thread never raises into training. A failed beat is kept as
    `last_error` (None again once a beat is taken) and printed only when the server closed the connection
    as soon as it was accepted (`ConnectionClosedAtOnce`, its `--max-connections` cap), said once on stderr,
    since the stream may be taken while the heartbeat is not; any other failing connection is the sender's
    to report. A forked child does nothing.

    When the work counter has not moved for `stack_seconds`, each beat also carries where the
    process's threads are (`thread_stacks`) and for how long the main thread has been at that
    same place, so a silent rank is reported with the call it is stuck in. A main thread that
    hangs while holding the interpreter lock stops this thread too: that rank reads as
    `unresponsive` and has no stack.

    Each beat also carries the session's `attempt` (the one its records carry), from the moment
    the session hands over its work counter, and that beat goes at once. The first beat waits for
    it, `FIRST_BEAT_HOLD_SECONDS` at most, and the stream's first connection waits for the first
    beat (`first_sent`), so a new process names its attempt before its stream opens. So the server knows a
    job that was started again before the new attempt stores any step, and gives it a start
    window of its own (see `watchdog.rs`). It is read once, so a beat costs nothing more.

    After the session stops capture (`capture.Session._stop`; contract 3), every beat carries
    `"capture_stopped": <reason>`, a short word (`sink_error`, `writer_behind`, `close_timeout`, ...),
    and no `stack`: the work counter stands still while training goes on, so a stack would read as a
    stuck step that is not one. The stop sends a beat at once, and `close()` sends one last beat,
    bounded by `LAST_BEAT_SECONDS`, when no beat carrying the stop has been taken by the server yet.
    If every one of them is lost and the stream then closes cleanly, the server reads the rank as
    finished: the documented limit. A server built before this key ignores it.

    A beat the server refuses (a retryable UNAVAILABLE when it cannot write the attempt order,
    contract 1) is caught like any failed beat: the next beat, one interval later, names the same
    attempt. Nothing is printed or raised; it is `last_error` until a beat is taken."""

    def __init__(
        self,
        endpoint: str,
        run_id: str,
        rank: int,
        *,
        token: str | None = None,
        tls_root_certs: bytes | str | os.PathLike[str] | None = None,
        interval: float = HEARTBEAT_SECONDS,
        stack_seconds: float | None = STACK_SECONDS,
    ) -> None:
        import pyarrow.flight  # noqa: F401  fail at init, as the sender does, when pyarrow is missing

        self.interval = interval
        self.stack_seconds = stack_seconds
        self._work: int | None = None
        self._work_moved = time.monotonic()
        self._place: Any = None  # the main thread's frames at the last look, and since when
        self._place_since = 0.0
        self.phase = "train"
        self.capture_stopped: str | None = None  # the stop's reason, once the session stopped capture
        # The last step the session committed before it stopped, or None when it committed none
        # (detector rules contract, part 7). Set before `capture_stopped`, so a beat that reads the
        # reason reads the step that goes with it.
        self.capture_stopped_step: int | None = None
        self._stop_told = False  # a beat carrying the stop was taken by the server
        self._counter: Any = None  # a callable returning the work done so far (steps + ticks)
        self.attempt: int | None = None  # the session's attempt, once it has handed over its counter
        self._location = _location(endpoint)
        self._run_id = run_id
        self._rank = rank
        self._token = token if token is not None else os.environ.get(TOKEN_ENV)
        self._from_serve = token is None and not self._token  # as the sender: `served_token` at each connection
        _say_cleartext_token(self._location, self._token)
        self._tls_root_certs = (
            _read_tls_root_certs(tls_root_certs)
            if (tls_root_certs is not None or self._location.startswith("grpc+tls://"))
            else None
        )
        self._pid = os.getpid()
        self._changed = threading.Event()
        self._stopped = threading.Event()
        self.first_sent = threading.Event()  # the first beat was tried
        self.sent = 0
        # The last beat's failure, read as what it is (`ConnectionClosedAtOnce`) and set once per failed beat; None
        # once a beat is taken. A connection closed at once is said once per heartbeat (`_said_closed`).
        self.last_error: BaseException | None = None
        self._said_closed = False
        self._thread = threading.Thread(target=self._run, name=f"tensorquill-heartbeat-rank{rank}", daemon=True)
        self._thread.start()

    @property
    def counter(self) -> Any:
        return self._counter

    @counter.setter
    def counter(self, counter: Any) -> None:
        """Set by the session (`capture.py`) as it starts, just after it takes its attempt: the
        attempt is read here, and the next beat is sent now rather than after an interval."""
        self._counter = counter
        if counter is not None:
            self.attempt = self._take_attempt()
            self._changed.set()

    @staticmethod
    def _take_attempt() -> int | None:
        """The attempt of the session starting now: the one the session handing over its counter on
        this thread names as it does (`capture._attempt_handed_over`), so a session started at the
        same moment on another thread cannot lend its own. A counter set by other code gets the last
        attempt `capture` gave out in this process, as before."""
        try:
            from .capture import _attempt_handed_over, _last_attempt
        except Exception:  # noqa: BLE001  a beat without an attempt is a beat as before
            return None
        attempt = _attempt_handed_over()
        return attempt if attempt is not None else (_last_attempt or None)

    def set_phase(self, phase: str) -> None:
        """Name what the process is doing (`train`, `eval`, `checkpoint`, or any short word);
        the server is told at once, not at the next beat."""
        if os.getpid() != self._pid:
            return
        self.phase = str(phase)[:40] or "train"
        self._changed.set()

    def stop_capture(self, reason: str, step: int | None = None) -> None:
        """The session stopped capture (contract 3): from now on every beat says so, with `reason`,
        and the next beat goes at once. Each such beat also carries `capture_stopped_step`
        (detector rules contract, part 7): `step`, the last step the session committed before it
        stopped, or null when it committed none or the caller gives none. Step 0 is a step, not
        null. A value that is not a whole number of 0 or more (a bool among them) is sent as null."""
        if os.getpid() != self._pid or self.capture_stopped is not None:
            return
        ok = isinstance(step, int) and not isinstance(step, bool) and step >= 0
        self.capture_stopped_step = int(step) if ok else None
        self.capture_stopped = str(reason)[:40] or "unknown"
        self._changed.set()

    def close(self) -> None:
        if os.getpid() != self._pid:
            return
        self._stopped.set()
        self._changed.set()
        self._thread.join(2.0)

    def _run(self) -> None:
        import pyarrow.flight as flight

        headers = [(b"authorization", f"Bearer {self._token}".encode())] if self._token else []
        client = None
        if self._counter is None:
            self._changed.wait(FIRST_BEAT_HOLD_SECONDS)  # the session names its attempt in a moment
        while not self._stopped.is_set():
            # Clear first, so a phase change made while this beat is being sent wakes the next wait.
            self._changed.clear()
            client = self._beat(flight, client, headers, timeout=10.0)
            self.first_sent.set()
            self._changed.wait(self.interval)
        if self.capture_stopped is not None and not self._stop_told:
            # The stop was not delivered yet: one last beat, bounded, so a session closed right after
            # its capture stopped does not read as finished.
            client = self._beat(flight, client, headers, timeout=LAST_BEAT_SECONDS)
        _close_quietly(client)

    def _beat(self, flight: Any, client: Any, headers: list[Any], timeout: float) -> Any:
        """Send one beat; the client to use next (None after a failure, so the next beat reconnects)."""
        try:
            if self._from_serve and client is None:  # a new connection presents the token a serve keeps now
                self._token = served_token(self._location)
            if self._from_serve:
                headers = [(b"authorization", f"Bearer {self._token}".encode())] if self._token else []
            if client is None:
                unusable = _grpc_proxy_unusable(self._location)
                if unusable is not None:
                    # No beat is sent through a proxy the SDK refuses: the heartbeat stops, said once with the sender.
                    self.last_error = ProxyUnusable(proxy_unusable_words(unusable))
                    _say_proxy_unusable(unusable)
                    self._stopped.set()
                    return None
                kwargs: dict[str, Any] = {}
                if self._tls_root_certs is not None:
                    kwargs["tls_root_certs"] = self._tls_root_certs
                if _proxy_channel_options(self._location):
                    kwargs["generic_options"] = _proxy_channel_options(self._location)
                _say_trace_with_proxy_credentials(self._location)
                client = flight.FlightClient(self._location, **kwargs)
            stopped = self.capture_stopped  # read once: the same value is sent and marked told
            stopped_step = self.capture_stopped_step  # set before the reason (`stop_capture`)
            payload: dict[str, Any] = {"run_id": self._run_id, "rank": self._rank, "phase": self.phase,
                                       "interval_seconds": self.interval}
            if self.attempt is not None:
                payload["attempt"] = self.attempt
            if stopped is not None:
                payload["capture_stopped"] = stopped
                payload["capture_stopped_step"] = stopped_step  # null: no step committed (part 7)
            if self.counter is not None:
                payload["work"] = int(self.counter())
                stack = None if stopped is not None else self._stalled_stack(payload["work"])
                if stack is not None:
                    payload["stack"] = stack
            body = json.dumps(payload).encode()
            for _ in client.do_action(
                flight.Action("heartbeat", body), flight.FlightCallOptions(headers=headers, timeout=timeout)
            ):
                pass
            self.sent += 1
            self.last_error = None
            if stopped is not None:
                self._stop_told = True
            return client
        except BaseException as error:  # noqa: BLE001  a missed beat is the server's to notice
            _close_quietly(client)  # its channel is closed now, not when the collector gets to it
            self._failed(error)
            return None

    def _failed(self, error: BaseException) -> None:
        """Keep a failed beat's `error` as `last_error`, read as what it is, and say a connection the server closed
        at once (`ConnectionClosedAtOnce`) once: the stream's line names only the stream, and a stream that is taken
        says nothing, while the server cannot tell this rank alive from frozen. Never raises."""
        try:
            closed = _closed_at_once(self._location, f"{error}")  # its words name the endpoint, never the error's text
            self.last_error = closed or _scrubbed(_without_traceback(error), self._token)
            if closed is not None and not self._said_closed and not self._stopped.is_set():
                self._said_closed = True
                print(f"tensorquill: the heartbeat of rank {self._rank} of run {self._run_id!r} is not taken: {closed}. "
                      "Until a beat is taken the server cannot tell this rank alive from frozen. Training continues; "
                      f"a beat is tried again every {self.interval:g} s; said once.", file=sys.stderr)
        except Exception:  # noqa: BLE001  explaining a failure must never be one, and a closed stderr is not either
            pass


    def _stalled_stack(self, work: int) -> dict[str, Any] | None:
        """The threads' stacks once `work` has stood still for `stack_seconds`, else None."""
        now = time.monotonic()
        if work != self._work:
            self._work, self._work_moved, self._place = work, now, None
            return None
        still = now - self._work_moved
        if not self.stack_seconds or still < self.stack_seconds:
            return None
        try:
            threads = thread_stacks()
        except Exception:  # noqa: BLE001  a beat without a stack is still a beat
            return None
        place = next((t["frames"] for t in threads if t["main"]), None)
        if place != self._place:
            self._place, self._place_since = place, now
        return {
            "still_seconds": round(still, 1),
            "unchanged_seconds": round(now - self._place_since, 1),
            "threads": threads,
        }


class StreamingSink:
    """A sink that also stops the sender, after the local file is closed and complete."""

    def __init__(self, sink: Any, sender: FlightSender, heartbeat: Heartbeat | None = None) -> None:
        self._sink = sink
        self.sender = sender
        self.heartbeat = heartbeat
        self.path = sink.path
        # The step of the last training record written through this sink, or None when none was:
        # the step a stop at `close()` names (detector rules contract, part 7; wave AO, BUG-24 d).
        self.last_step: int | None = None

    def write(self, records: list[dict[str, Any]]) -> None:
        self._sink.write(records)
        for record in records:  # once the write returned: a record whose write raised is not counted
            if isinstance(record, Mapping) and not is_scalar_record(record):
                step = record.get("step")
                if isinstance(step, int) and not isinstance(step, bool) and step >= 0:
                    self.last_step = step

    def close(self) -> None:
        """The local file first, then the heartbeat and the sender. A local file whose close raises
        stops capture: the heartbeat is told (`sink_error`) before it ends, so its last beat carries
        the stop, and the error is raised after the stream is closed.

        The stop names `last_step`, the last training step written through this sink, as the
        session's own stop names the last step it committed: at a close, the session has handed
        every step it committed to the writer, so the two are the same step. Before, it named none,
        so a run that committed step 0 read as one that committed nothing, and the session's own
        stop after it does nothing once a stop is set. None when no training record was written
        (a scalar-only record is not a step).

        The stream's end (`FlightSender.rank_end`, section 9 of the folder route's page) is the one the
        session set before this close; a local file whose close raises makes it `capture_stopped` with
        `sink_error` and `last_step`, unless the session had set a stop of its own."""
        failure: BaseException | None = None
        try:
            self._sink.close()
        except BaseException as error:  # noqa: BLE001  raised again below, once the stream is closed
            failure = error
            if self.heartbeat is not None:
                self.heartbeat.stop_capture("sink_error", step=self.last_step)
            # The end the stream sends says so too (section 9), unless the session set a stop already:
            # the first stop is the one kept, as the heartbeat keeps it.
            set_end = getattr(self.sender, "rank_end", None)
            if not (isinstance(set_end, Mapping) and set_end.get("state") == "capture_stopped"):
                try:
                    self.sender.rank_end = {"state": "capture_stopped", "reason": "sink_error", "step": self.last_step}
                except Exception:  # noqa: BLE001  a sender of another kind: the stream ends as it did
                    pass
        if self.heartbeat is not None:
            self.heartbeat.close()
        self.sender.close()
        if failure is not None:
            raise failure


def _over_the_servers_limits(rank: Any, world_size: Any, attempt: Any) -> list[str]:
    """What of a session the server would refuse (`attach`): each number over its limit, in words."""
    def number(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    limit = MAX_EXPECTED_RANKS
    over = []
    if number(rank) and rank >= limit:
        over.append(f"rank {rank} is over the server's limit of {limit} ranks a run (ranks 0 to {limit - 1})")
    if number(world_size) and world_size > limit:
        over.append(f"world size {world_size} is over the server's limit of {limit} ranks a run")
    bound = BOUNDS["attempt"][0]
    if number(attempt) and attempt > bound:
        over.append(f"this session's attempt {attempt} is past Int64 ({bound}), the most the server's attempt "
                    "column holds")
    return over


def attach(
    sink: Any,
    run_id: str,
    rank: int,
    endpoint: str | None = None,
    *,
    token: str | None = None,
    tls_root_certs: bytes | str | os.PathLike[str] | None = None,
    world_size: int | None = None,
    heartbeat_seconds: float | None = HEARTBEAT_SECONDS,
    stack_seconds: float | None = STACK_SECONDS,
    manifest: Mapping[str, Any] | None = None,
    attempt: int | None = None,
) -> Any:
    """Start streaming `sink`'s file when `endpoint` or `TENSORQUILL_ENDPOINT` is set;
    otherwise return `sink` unchanged, with no socket opened and `pyarrow` not imported.

    A session the server would refuse is never streamed either (wave AR, lane AR-7): a `rank` of
    `MAX_EXPECTED_RANKS` (100,000) or more (which covers a rank no Int32 holds), a `world_size` over
    it, or the session's `attempt` past Int64. The server refuses such a stream, batch or heartbeat,
    and the sender would send the same bytes again at its backoff for the rest of the run. So the sink
    is returned unchanged, no sender and no heartbeat are started, and which number is over which
    limit is said once; the session then behaves as one with no endpoint. `world_size` and `attempt`
    are the ones `init` has at this point; the sender sends this `world_size` on every batch, never a
    later one.

    A second writer of the run's rank is never streamed (the author's answer, wave AR): a sink that
    found the rank's file held by another writer and writes a file of its own beside it
    (`sink.JsonlSink.other_writer`) is returned unchanged, with no sender and no heartbeat started,
    and that is said once. Its records carry the same run ID and rank as the first writer's, so a
    stream of them would put a second writer's rows into the first's rank on the server. The
    session then behaves as one with no endpoint. A sink that found the file held and could not open a
    file of its own writes the first writer's file unlocked (`sink.JsonlSink.shared_with_another`): it
    is not streamed either, said once, since a second sender of one file would send its rows twice. Where
    the lock is quiet (no `fcntl`, or a lock that fails) no second writer is found and the file is
    streamed as before."""
    endpoint = endpoint or os.environ.get(ENDPOINT_ENV)
    if not endpoint:
        return sink
    _location(endpoint)
    if getattr(sink, "shared_with_another", False) is True:
        name = Path(getattr(sink, "path", "")).name
        _say(f"tensorquill.init: another writer holds rank {rank} of run {run_id!r}, and this session writes its "
             f"file, {name}, beside it, unlocked, having found no file of its own: nothing of it is streamed to "
             f"{endpoint} from this session, no sender and no heartbeat are started, so the rank's rows are not "
             "sent twice. The file is written here as usual.", stacklevel=3)
        return sink
    other = getattr(sink, "other_writer", None)
    if other is not None:
        name = Path(getattr(sink, "path", "")).name
        _say(f"tensorquill.init: another writer holds rank {rank} of run {run_id!r} ({Path(other).name}), so "
             f"nothing of {name}, which this session writes instead, is streamed to {endpoint}: no sender and no "
             "heartbeat are started. The file is written here as usual. There is no supported way to send it to "
             "the server on its own later: tensorquill.flight.send_file would store its rows in the same run and "
             "rank as the first writer's, as another attempt of that rank.", stacklevel=3)
        return sink
    # The sink's file as the capture reads it (`sink.records_file_of`, wave AS): None also for a `path`
    # that is no file's (an int, bytes, an `__fspath__` that raises, no file name), which is refused by
    # name as a sink with no `path` is, where `pathlib` raised a TypeError out of `init` or a sender
    # was started on a path with no file name.
    path = records_file_of(sink)
    if path is None:
        raise ValueError(
            "endpoint= streams the local .jsonl file, so the sink must be a JsonlSink "
            f"(or left as the default), not {type(sink).__name__}"
        )
    over = _over_the_servers_limits(rank, world_size, attempt)
    if over:
        _say(f"tensorquill.init: {'; '.join(over)}, so nothing of {Path(path).name} is streamed to {endpoint}: no "
             "sender and no heartbeat are started, since the server would refuse every batch and every beat. The "
             "file is written here as usual.", stacklevel=3)
        return sink
    heartbeat = None
    try:
        # The heartbeat first: the stream's first connection waits for its first beat.
        if heartbeat_seconds:
            heartbeat = Heartbeat(
                endpoint, run_id, rank, token=token, tls_root_certs=tls_root_certs, interval=heartbeat_seconds,
                stack_seconds=stack_seconds,
            )
        sender = FlightSender(
            path, endpoint, run_id, rank, token=token, tls_root_certs=tls_root_certs,
            world_size=world_size, manifest=manifest, hold=heartbeat.first_sent if heartbeat else None,
            await_attempt=True, sends_end=True,
        )
    except ImportError as error:
        if heartbeat is not None:
            heartbeat.close()
        raise ImportError(_flight_import_words(error)) from error
    return StreamingSink(sink, sender, heartbeat)


def _flight_import_words(error: ImportError) -> str:
    """What `endpoint=` says when `import pyarrow.flight` failed. Two cases are told apart by the module
    the import could not find (`error.name`): pyarrow itself is not installed, which `pip install pyarrow`
    mends; or pyarrow is installed and its Flight part cannot be imported (a pyarrow built without Flight,
    or a Flight library that does not load), where `pip install pyarrow` finds pyarrow already there and
    changes nothing."""
    if getattr(error, "name", None) == "pyarrow":
        return "endpoint= needs pyarrow: pip install pyarrow"
    installed = sys.modules.get("pyarrow")
    version = getattr(installed, "__version__", None)
    which = f"pyarrow {version}" if isinstance(version, str) else "the pyarrow installed here"
    return (f"endpoint= needs pyarrow's Flight module (pyarrow.flight), which {which} cannot import ({error}): "
            "install a pyarrow that includes Flight, as the pyarrow wheels on PyPI do")
