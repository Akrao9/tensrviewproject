"""What a store's status (`watchdog.json`) says the server received and did not store, in all, by key and by rank,
with the note said beside each count: rows it dropped (`dropped_rows`), batches it refused whole
(`refused_batches`) and rows whose step was not above one it had kept (`rows_not_newer`); and their lines in the
printed listing. `evidence`, `compare` and the MCP server read these through `runs`.

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here.

Imports: the standard library only. It must not import `runs` or a `runs_*` module, which import it.
"""

from __future__ import annotations

from typing import Any, Mapping


DROPPED_ROWS_NOTE = (
    "rows the server dropped because a key of theirs was null, so they were never stored; a batch sent again after a "
    "lost acknowledgement is counted again, so this is an upper bound on the rows dropped"
)
# Since wave AA the server also drops a row whose `schema_version` it does not support (RS10), under
# the key `unsupported_schema_version`. Said only where a run has such a row, so a run that dropped
# rows for null keys alone reads as before.
UNSUPPORTED_VERSION_KEY = "unsupported_schema_version"
DROPPED_ROWS_NOTE_WITH_VERSIONS = (
    "rows the server dropped because a key of theirs was null or their schema version is one it does not support, so "
    "they were never stored; a batch sent again after a lost acknowledgement is counted again, so this is an upper "
    "bound on the rows dropped"
)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def dropped_rows(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The rows the server dropped (RS10), from its status (`watchdog.json`): on each rank's
    entry, `dropped_rows` (the rank's total) and `dropped_row_keys` (by the first null key of
    each row, and, since wave AA, `unsupported_schema_version` for a row whose schema version
    the server does not support). `{"rows", "by_key", "ranks", "upper_bound", "note"}`, or None
    when no rank dropped any (a rank that dropped none has neither key, and the row is as
    before). Batches refused whole are not here: `refused_batches`, never added to these.

    The count is an upper bound (L22, lane Z5, Nov 20, 2026): a batch whose acknowledgement was
    lost and that was sent again is counted again, since its rows were never stored and nothing
    dedupes them. Only the rank entries are read; `restart[]` carries the same counts for the
    server's next start and is not added. A value that is not a count above zero is left out;
    nothing here raises."""
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    if not isinstance(entries, list):
        return None
    ranks: list[dict[str, Any]] = []
    by_key: dict[str, int] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        rank, rows = entry.get("rank"), entry.get("dropped_rows")
        if not (isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0) or not _count(rows):
            continue
        keys = entry.get("dropped_row_keys")
        keys = {str(k): v for k, v in sorted(keys.items()) if isinstance(k, str) and _count(v)} if isinstance(keys, Mapping) else {}
        for key, count in keys.items():
            by_key[key] = by_key.get(key, 0) + count
        ranks.append({"rank": rank, "rows": rows, **({"by_key": keys} if keys else {})})
    if not ranks:
        return None
    ranks.sort(key=lambda item: item["rank"])
    return {"rows": sum(item["rows"] for item in ranks), **({"by_key": dict(sorted(by_key.items()))} if by_key else {}),
            "ranks": ranks, "upper_bound": True,
            "note": DROPPED_ROWS_NOTE_WITH_VERSIONS if UNSUPPORTED_VERSION_KEY in by_key else DROPPED_ROWS_NOTE}


REFUSED_BATCHES_NOTE = (
    "batches the server refused whole because a key column of theirs was missing or of another type, so no row of "
    "them was stored and the stream that sent each one ended; the same batch sent again is not counted again, so this "
    "counts batches, not rows, and is not added to the rows dropped"
)


def refused_batches(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The batches the server refused whole (RS10, wave AA), from its status (`watchdog.json`):
    on each rank's entry, `refused_batches` (the rank's total) and `refused_batch_keys` (by the
    key column that was missing or of another type). `{"batches", "by_key", "ranks", "note"}`,
    or None when no rank refused any, so such a row is as before.

    A sibling of `dropped_rows`, never added to it: a refused batch is a count of batches, of
    which no row was read, and a dropped row is a row. The server counts a batch sent again
    after its stream ended (the same column and end offset as the rank's last refusal) once,
    so this is not called an upper bound. Only the rank entries are read (`restart[]` carries
    the same counts); a value that is not a count above zero is left out; nothing here raises
    (lane AB5, Nov 20, 2026)."""
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    if not isinstance(entries, list):
        return None
    ranks: list[dict[str, Any]] = []
    by_key: dict[str, int] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        rank, batches = entry.get("rank"), entry.get("refused_batches")
        if not (isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0) or not _count(batches):
            continue
        keys = entry.get("refused_batch_keys")
        keys = {str(k): v for k, v in sorted(keys.items()) if isinstance(k, str) and _count(v)} if isinstance(keys, Mapping) else {}
        for key, count in keys.items():
            by_key[key] = by_key.get(key, 0) + count
        ranks.append({"rank": rank, "batches": batches, **({"by_key": keys} if keys else {})})
    if not ranks:
        return None
    ranks.sort(key=lambda item: item["rank"])
    return {"batches": sum(item["batches"] for item in ranks), **({"by_key": dict(sorted(by_key.items()))} if by_key else {}),
            "ranks": ranks, "note": REFUSED_BATCHES_NOTE}


def rows_not_newer_note(rows: int, late: int) -> str:
    """The page's words for the rows the server did not store because their step was not above
    one it had kept for their attempt (WAVE_AE_CONTRACT.md, section 6, L30), with `rows` the
    server's `rows_not_newer` and `late` its `late_steps_confirmed` (0 when the status has none),
    "(s)" kept as the page writes it. Every reader says these words: evidence.py imports them from
    here."""
    head = (f"The server received {rows} row(s) whose step was not above a step it had already kept for their"
            f" attempt, and did not store them. A row sent again after the server acknowledged it (or after a"
            f" restart) is counted again, so {rows} is not a number of steps lost.")
    if late:
        middle = (f" {late} distinct step(s) among them are confirmed to have arrived out of order inside one stored"
                  f" part, and are not stored. {late} is a lower bound: a late step that crosses a part boundary is"
                  f" not in it, so the same rows can give another {late} when the parts are cut elsewhere.")
    else:
        middle = " None is confirmed as a step that arrived out of order."
    # With every discarded row confirmed there are no other rows, and the sentence on them is left out.
    return head + middle + ("" if late >= rows else " The other rows are not told apart from rows sent again.")


def rows_not_newer(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The rows the server received and did not store because their step was not above the
    highest step it had kept for their attempt (L30, WAVE_AE_CONTRACT.md, section 6), from its
    status (`watchdog.json`): on each rank's entry, `rows_not_newer` and, beside it,
    `late_steps_confirmed`, each written only when above zero. `{"rows", "late_steps_confirmed"?,
    "ranks", "includes_replays", "note"}`, each rank as `{"rank", "rows", "late_steps_confirmed"?}`,
    or None when no rank has `rows_not_newer`, so a status without the keys gives every row as
    before.

    `rows` counts a row sent again after acknowledgement (or a restart) again, so it is not a number of
    steps lost; `late_steps_confirmed`
    is a lower bound of distinct steps that arrived out of order inside one stored part, and the
    rest of the rows are not classified. Summed over the ranks, a step number confirmed late on two
    ranks counts twice (each rank's step is its own). Neither is added to `dropped_rows`. Only the
    rank entries are read (`restart[]` carries the same counts); a value that is not a count above
    zero is left out, and a `late_steps_confirmed` on a rank without `rows_not_newer` is not read,
    since every confirmed step is among those rows (lane AE6 reads it the same way); nothing here
    raises."""
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    if not isinstance(entries, list):
        return None
    ranks: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        rank, rows = entry.get("rank"), entry.get("rows_not_newer")
        if not (isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0) or not _count(rows):
            continue
        late = entry.get("late_steps_confirmed")
        ranks.append({"rank": rank, "rows": rows, **({"late_steps_confirmed": late} if _count(late) else {})})
    if not ranks:
        return None
    ranks.sort(key=lambda item: item["rank"])
    rows = sum(item["rows"] for item in ranks)
    late = sum(item.get("late_steps_confirmed", 0) for item in ranks)
    return {"rows": rows, **({"late_steps_confirmed": late} if late else {}), "ranks": ranks,
            "includes_replays": True, "note": rows_not_newer_note(rows, late)}


def _not_newer_text(found: Mapping[str, Any]) -> str:
    """The listing's and `compare`'s note for `rows_not_newer`: the page's sentence, and the ranks."""
    ranks = found["ranks"]
    shown = ", ".join(f"rank {item['rank']}: {item['rows']:,}"
                      + (f", {item['late_steps_confirmed']:,} confirmed late" if item.get("late_steps_confirmed") else "")
                      for item in ranks[:8])
    shown += f" and {len(ranks) - 8} more ranks" if len(ranks) > 8 else ""
    return f"{rows_not_newer_note(found['rows'], found.get('late_steps_confirmed', 0))} ({shown})"


def _refused_text(refused: Mapping[str, Any]) -> str:
    """The listing's note for `refused_batches`, apart from the dropped rows'."""
    batches, ranks = refused["batches"], refused["ranks"]
    shown = ", ".join(f"rank {item['rank']}: {item['batches']:,}" for item in ranks[:8])
    shown += f" and {len(ranks) - 8} more ranks" if len(ranks) > 8 else ""
    keys = refused.get("by_key") or {}
    by_key = "; by key column: " + ", ".join(f"{key} {count:,}" for key, count in keys.items()) if keys else ""
    return (f"the server refused {batches:,} batch{'es' if batches != 1 else ''} whole because a key column was missing "
            f"or of another type, and stored no row of {'them' if batches != 1 else 'it'} ({shown}{by_key}); a batch "
            "sent again is not counted again, and these are batches, not rows, so they are not in any count of rows "
            "dropped")


def _dropped_text(dropped: Mapping[str, Any]) -> str:
    """The listing's note for `dropped_rows`."""
    rows, ranks = dropped["rows"], dropped["ranks"]
    shown = ", ".join(f"rank {item['rank']}: {item['rows']:,}" for item in ranks[:8])
    shown += f" and {len(ranks) - 8} more ranks" if len(ranks) > 8 else ""
    keys = dropped.get("by_key") or {}
    versions = UNSUPPORTED_VERSION_KEY in keys
    by_key = (f"; by {'reason' if versions else 'null key'}: " + ", ".join(f"{key} {count:,}" for key, count in keys.items())
              if keys else "")
    why = "with a null key or an unsupported schema version" if versions else "with a null key"
    return (f"the server dropped at most {rows:,} row{'s' if rows != 1 else ''} {why} and stored none of them "
            f"({shown}{by_key}); a batch sent again after a lost acknowledgement is counted again, so this is an upper "
            "bound")
