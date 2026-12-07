"""The mapping between a JSONL step record and an Arrow row of the sender's schema, both ways.

`flight_schema()` is the row's columns. `record_to_row` and `rows_to_send` make rows of records (a value its
column cannot hold travels in `extra_json`; `rows_to_send` also leaves out a line whose key the server cannot take),
`records_to_batch` and `rows_batch` make a record batch of them, and `row_to_record` reads a stored row back as
the record it was (`COLUMNS_NOT_READ` marks a JSON-text column it could not read). `SCHEMA_VERSION` and
`ROW_VERSION` are the batch metadata's and the row's version numbers. Moved out of `flight.py`, which still
exports every name defined here.

Imports no other module of the sender (`flight.py` and the `flight_*.py` modules): they, and the readers
(`evidence.py`, `judge.py`), import it. `pyarrow` is imported only inside the functions that need it.
"""

from __future__ import annotations

import json
import math
import struct
from typing import Any, Callable, Iterable, Mapping

from .jsontext import loads as _json_loads
from .identity import SCALAR_VERSION, SCHEMA_VERSIONS, MalformedRecordError, check, is_scalar_record
from .sink import _finite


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

    A row of protocol 5's layout (`WAVE_AL_CONTRACT.md` section 3): `record_version`, `layers` and
    `moe_stats` as maps, `probe_maps` and `probe_histograms`. A struct's null field reads back absent, and
    the fields it could not hold come back from `extra_json` (section 1.4).

    A row with a non-null `seq` is a scalar-only record's (section 4.4): `record: "scalars"` comes back
    from it, with the keys in the capture's order, and a null column reads back absent. A row with no
    `seq` column (step 1's schema) or a null one is a step row, read as before.

    The typed identity columns (`record_version`, `run_id`, `rank`, `attempt`,
    `step`, and a non-null `seq` with its `record`) are the row's identity: the same key in
    `extra_json` is not read (Dec 2, 2026; before, `extra_json` replaced them)."""
    record: dict[str, Any] = {}
    seq = row.get("seq")
    if row.get("record_version") is not None:  # the record's own version, null for none
        record["schema_version"] = row["record_version"]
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
# The columns that hold JSON text.
JSON_OBJECT_COLUMNS = ("extra_json", "probe_json", "data_json", "checkpoint_json", "system_json")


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
    module's `map` back on its entry (section 2.4)."""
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
