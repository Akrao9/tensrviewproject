"""What a call of the MCP server's tools reads: the run at PATH, read again at every call (`Source`), and the
call's whole-number arguments (`_integer`), with `ToolError`, the one way a tool refuses a call.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here. `Source` looks up `_stamp` and
`build_evidence` here, so a test that replaces either replaces it in this module.

Imports: the standard library and, of the package, `evidence`, `sink`, `identity`, `manifest` and `jsontext`. It
must not import `mcp_server` or another `mcp_*` module: every other module of the server imports this one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import manifest as _manifest
from .jsontext import loads as _json_loads
from .identity import MalformedRecordError, check as check_identity, in_file, is_scalar_record
from .sink import GZIP_SUFFIX, RECORDS_SUFFIX, is_records_path, read_end_marker, read_records, writers_block
from .evidence import (
    with_run_end,
    with_writers,
    ALL_RANKS_VIEW,
    _discover_rank_folders,
    _load_counted,  # a capture's records and its lines that are not a JSON object
    _parquet_parts,
    rank_number,  # the one reader of `rank=<n>`: ASCII digits (lane X5, DET-17: `isdecimal()` took `rank=٣`)
    all_ranks_evidence,
    attempts_first_seen,
    build_evidence,
    check_one_run,
    load_records,
    read_watchdog,
    resolve_attempts,
    scalar_points_in_order,
    set_apart_scalars,
)


SERIES_KINDS = ("layer", "parameter", "router", "scalar", "data", "head", "attention")


# Values a step record carries once for the whole model, readable as scalars.
RUN_LEVEL = ("grad_norm", "clip_grad_norm", "grad_scale", "lr", "data_wait", "step_time")
# Per-step token and loss-mask metrics under `record["data"]`, readable under `kind="data"`.
DATA_SCALARS = (
    "input_tokens", "pad_tokens", "non_pad_tokens", "loss_tokens", "loss_frac", "counted_loss_frac",
    "min_loss_tokens", "max_loss_tokens", "min_loss_frac", "max_loss_frac", "zero_loss_batches",
)


class ToolError(Exception):
    """A tool call that cannot be answered. Its text goes to the agent, and the server carries on."""


# --- Reading the path ---------------------------------------------------------------------


def _stamp(path: Path) -> tuple[int, int]:
    try:
        found = path.stat()
    except OSError as error:
        raise ToolError(f"{path} cannot be read ({error}).") from None
    return found.st_mtime_ns, found.st_size


def _parts_stamp(folder: Path, rank: int) -> tuple[tuple[str, int | None, int | None], ...]:
    """Every part `load_records(folder, rank=rank, scalars=True)` reads, with its time of change
    and size, the `scalars-*` objects among them (WAVE_AL_CONTRACT.md section 4.5). Not the newest
    part's `(attempt, last step)` alone: a late part of an older attempt, or a part written again,
    leaves that the same (CLI-22, lane V5, Nov 19, 2026)."""
    found = []
    for part in _parquet_parts(folder, rank, scalars=True):
        try:
            stat = part.stat()
        except OSError:  # removed since it was listed: the listing itself has changed
            found.append((str(part), None, None))
        else:
            found.append((str(part), stat.st_mtime_ns, stat.st_size))
    return tuple(found)


def _rank_of(record: Mapping[str, Any]) -> int:
    rank = record.get("rank", 0)
    return rank if isinstance(rank, int) and not isinstance(rank, bool) else 0


def _step_of(record: Mapping[str, Any]) -> int | None:
    step = record.get("step")
    return step if isinstance(step, int) and not isinstance(step, bool) else None


def _step_range(records: list[dict[str, Any]]) -> dict[str, int]:
    steps = [record["step"] for record in records]
    return {"first": min(steps), "last": max(steps), "records": len(steps)}


def _ranges(ranks: Iterable[Any]) -> str:
    """Ranks as ranges: `0-63`, `0-3, 5`."""
    spans: list[list[int]] = []
    for number in sorted({r for r in ranks if isinstance(r, int) and not isinstance(r, bool)}):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _complete_lines(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The records in a capture that a job may still be writing, and how many lines were left
    out: the last one while it has no newline yet, and any that is not a JSON object."""
    try:
        data, _ = read_records(path)  # a `.jsonl.gz` capture's complete members, a cut one as a torn line
    except OSError as error:
        raise ToolError(f"{path} cannot be read ({error}).") from None
    records: list[dict[str, Any]] = []
    skipped = 0
    for number, line in enumerate(data[: data.rfind(b"\n") + 1].splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = _json_loads(line)
        except ValueError:
            record = None
        if isinstance(record, dict):
            # A whole record whose identity is not valid, a step missing among them, refuses the
            # capture (WAVE_AF_CONTRACT.md, section 1); it is not a torn line.
            check_identity(record, in_file(path, number))
            records.append(record)
        else:
            skipped += 1
    return records, skipped + (0 if data.endswith(b"\n") or not data.strip() else 1)


def all_ranks_look(folder: str | Path) -> dict[str, Any]:
    """One look at every rank of a run folder: the evidence the all-ranks watcher
    (`python -m tensorquill <run folder> --rank all`) writes, returned and not written
    (`evidence.all_ranks_evidence`). No part is opened and no detector runs."""
    return all_ranks_evidence(folder)


class Source:
    """The path the server was started on. Every call looks at it again; what was read is kept
    only while the file's size and time of change stay the same."""

    def __init__(self, path: str | Path, records: str | Path | None = None, runs: str | Path | None = None) -> None:
        self.path = Path(path)
        self.records_path = Path(records) if records is not None else None
        self.runs_path = Path(runs) if runs is not None else None
        self._kept: dict[Any, tuple[Any, Any]] = {}

    def _keep(self, key: Any, stamp: Any, make: Callable[[], Any]) -> Any:
        held = self._kept.get(key)
        if held is not None and stamp is not None and held[0] == stamp:
            return held[1]
        value = make()
        if isinstance(key, tuple) and key[0] == "records":  # one rank's step records at a time
            for other in [k for k in self._kept if isinstance(k, tuple) and k[0] == "records"]:
                del self._kept[other]
        self._kept[key] = (stamp, value)
        return value

    def locate(self) -> tuple[str, Path, int | None]:
        """What the path is now: `("store", run folder, rank)`, where the rank is the one a
        `rank=<n>` folder names, `("capture", file, None)` or `("evidence", file, None)`."""
        path = self.path
        if not path.exists():
            raise ToolError(
                f"{path} does not exist. This server reads that one path: nothing has been written there yet,"
                " or the server was started on the wrong path."
            )
        if path.is_dir():
            own = rank_number(path.resolve().name)
            return ("store", path.resolve().parent, own) if own is not None else ("store", path, None)
        return ("capture" if is_records_path(path) else "evidence"), path, None

    def runs_folder(self) -> Path:
        """Where `list_runs` and `compare_runs` look: the folder given at start (`--runs`), or
        the one this run is kept in. For a run folder of a store that is the `runs/` folder
        beside it; for a capture or an evidence file it is the file's own folder."""
        if self.runs_path is not None:
            folder = self.runs_path
        else:
            path = self.path if self.path.exists() else self.path.absolute()
            if path.is_dir():
                path = path.resolve()
                folder = path.parent.parent if rank_number(path.name) is not None else path.parent
            else:
                folder = path.parent
        if not folder.is_dir():
            raise ToolError(f"{folder} is not a folder: there are no runs to list. Start the server with --runs FOLDER "
                            "to name the folder of local files or the store the runs are kept in.")
        return folder

    # Evidence files -----------------------------------------------------------------------

    def document(self, path: Path) -> dict[str, Any]:
        def read() -> dict[str, Any]:
            try:
                found = _json_loads(path.read_text(encoding="utf-8"))
            except OSError as error:
                raise ToolError(f"{path} cannot be read ({error}).") from None
            except ValueError:
                raise ToolError(
                    f"{path} is not a JSON document. An evidence file is one JSON object; a capture of step"
                    " records must be named *.jsonl (or *.jsonl.gz)."
                ) from None
            if not isinstance(found, dict) or not (
                found.get("view") == ALL_RANKS_VIEW or isinstance(found.get("incidents"), list)
            ):
                raise ToolError(
                    f"{path} is JSON but not a TensorQuill evidence file: it has no `incidents` list and is"
                    " not an all-ranks view."
                )
            return found

        return self._keep(("document", path), _stamp(path), read)

    # Captures -----------------------------------------------------------------------------

    def capture(self, path: Path) -> tuple[list[dict[str, Any]], int]:
        """Every record of a `.jsonl` capture, all ranks and attempts, and the lines left out. The
        scalar-only records are among them, in their place (WAVE_AL_CONTRACT.md section 4.6):
        whoever reads these sets them apart (`build_evidence` does), and only a series reads them."""

        def read() -> tuple[list[dict[str, Any]], int]:
            try:
                records, left_out = _load_counted(path, None, scalars=True)
                if not left_out:
                    return records, 0
                # A job that is still running may be in the middle of a line.
                records, skipped = _complete_lines(path)
                return load_records(records, all_attempts=True, scalars=True), skipped
            except MalformedRecordError as error:
                # The error's own text: the field, the value and the line (section 1).
                raise ToolError(str(error)) from None
            except OSError as error:
                raise ToolError(f"{path} cannot be read ({error}).") from None
            except (TypeError, KeyError) as error:
                raise ToolError(f"{path} does not hold TensorQuill step records ({error!r}).") from None

        return self._keep(("capture", path), _stamp(path), read)

    def _capture_stamp(self, path: Path) -> Any:
        """The stamp the capture's records now held were read under. What is built from them is
        kept under it, not under a stamp taken later: a line appended between the read and that
        stamp would have kept the shorter file's evidence as the longer one's (CLI-22, lane V5,
        Nov 19, 2026)."""
        return self._kept[("capture", path)][0]

    def capture_evidence(self, path: Path, rank: int) -> dict[str, Any]:
        records, _ = self.capture(path)
        return self._capture_evidence(path, rank, records)

    def _capture_evidence(self, path: Path, rank: int, records: list[dict[str, Any]]) -> dict[str, Any]:
        """One rank's evidence from `records`, the capture's records as last read: an answer that
        also says something of the records themselves reads them once and builds from those."""

        def build() -> dict[str, Any]:
            try:
                return build_evidence([r for r in records if _rank_of(r) == rank], run_manifest=path)
            # OverflowError: an integer too large for a float, which a detector converts (BUG-25).
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ToolError(f"the detectors could not read the records in {path} ({error!r}).") from None

        evidence = self._keep(("evidence", path, rank), self._capture_stamp(path), build)
        # The run block is read at every call, not kept: the run manifest beside the capture may be
        # written or replaced after the first query while the records stay the same (XC7, lane Y3,
        # Nov 20, 2026: the project stayed `uncategorized` until the server was started again). It
        # is the block `build_evidence` makes (`run_block` of the manifest `find_manifest` finds),
        # the one thing in the evidence the manifest decides, so the detectors do not run again.
        run_id = evidence.get("run_id")
        evidence = {**evidence, "run": _manifest.run_block(run_id, _manifest.find_manifest(path, run_id))}
        # Read at every call, not kept: the marker is written after the last record, so the file's
        # stamp does not move when it appears.
        if not is_records_path(path):
            return evidence
        # Another process's file of the same run ID and rank beside it (`sink.writers_block`), read at
        # every call as the marker is: this file is then one of the rank's writers, not its whole.
        # The stop notice is read the same way (`read_end_marker`), and gives the run state the reason
        # `build_evidence` of the file gives (`with_run_end`, WAVE_AS_CONTRACT.md 5.1), also when it was
        # written after this evidence was kept.
        return with_writers(with_run_end(evidence, read_end_marker(path)), writers_block(path))

    # One rank's step records, for series ------------------------------------------------

    def rank_records(self, rank: int | None) -> tuple[
            list[dict[str, Any]], dict[str, dict[str, None]], dict[str, Any], list[dict[str, Any]]] | None:
        """One rank's step records in step order, the names they carry by kind, where they came
        from, and the rank's scalar-only records (WAVE_AL_CONTRACT.md section 4.6), resolved with
        the step records' cutoffs and set apart from them; None when the path is an evidence file
        with no records beside it. The scalar names are the step records' and the scalar-only
        records'."""
        kind, where, own_rank = self.locate()
        default_rank = own_rank
        if kind == "evidence":
            document = self.document(where)
            where = self._records_beside(where, document)
            if where is None:
                return None
            kind = "store" if where.is_dir() else "capture"
            if kind == "store" and rank_number(where.resolve().name) is not None:
                default_rank, where = rank_number(where.resolve().name), where.resolve().parent
            if default_rank is None:
                default_rank = _judged_rank(document)
        if kind == "capture":
            every, _ = self.capture(where)
            ranks = sorted({_rank_of(r) for r in every})
            picked = _pick_rank(rank, default_rank, ranks, f"the capture {where}")
            stamp: Any = self._capture_stamp(where)

            def read() -> list[dict[str, Any]]:
                return load_records(every, rank=picked, all_attempts=True, scalars=True)
        else:
            ranks = sorted(_discover_rank_folders(where))
            if not ranks:
                raise ToolError(f"{where} holds no rank=<n> folder yet, so there are no step records to read.")
            picked = _pick_rank(rank, default_rank, ranks, f"the run folder {where}")
            stamp = _parts_stamp(where, picked)

            def read() -> list[dict[str, Any]]:
                try:
                    return load_records(where, rank=picked, all_attempts=True, scalars=True)
                except MalformedRecordError as error:
                    raise ToolError(str(error)) from None  # the field, the value, the part and row
                except ImportError:
                    raise ToolError(
                        "reading a store's step records needs pyarrow (the SDK's `flight` extra), which is not"
                        " installed here. The incidents and the all-ranks status do not need it."
                    ) from None
                except Exception as error:  # pyarrow's own errors are not built-in ones
                    raise ToolError(f"rank {picked}'s stored parts under {where} could not be read ({error}).") from None

        def index() -> tuple[list[dict[str, Any]], dict[str, dict[str, None]], list[dict[str, Any]]]:
            # Every attempt is read, so the attempts' order is the whole stream's, taken before any
            # record is resolved away (BUG-20: a rollback can leave out every training record of the
            # older attempt); then the attempts are resolved as `load_records` resolves them. The
            # scalar-only records are set apart and put in the order their points stand
            # (`scalar_points_in_order`), which `merged_scalar_points` keeps; the step records are put
            # in step order.
            every = read()
            order = attempts_first_seen(every)
            records, scalar_only = set_apart_scalars(resolve_attempts(every))
            scalar_only = scalar_points_in_order(scalar_only, order=order)
            try:
                records = sorted(records, key=lambda r: int(r["step"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ToolError(f"the records under {where} are not TensorQuill step records ({error!r}).") from None
            # A series is of one run: records of several run IDs are refused, as list_incidents and
            # get_incident refuse them through the detectors (lane AD5, Nov 21, 2026: the series held
            # both runs' rows, a step twice where both had it). The refusal is the readers' common
            # answer today, not a ruling on whether one run should be picked instead. The scalar-only
            # records are of the run too.
            try:
                check_one_run([*records, *scalar_only])
            except ValueError as error:
                raise ToolError(f"rank {picked}'s step records in {where} cannot give a series: {error}.") from None
            names = _names(records)
            for record in scalar_only:
                logged = record.get("scalars")
                if isinstance(logged, Mapping):
                    names["scalar"].update(dict.fromkeys(str(n) for n in logged))
            return records, names, scalar_only

        records, names, scalar_only = self._keep(("records", where, picked), stamp, index)
        origin = {"records": str(where), "rank": picked}
        if len(ranks) > 1:
            origin["ranks_here"] = _ranges(ranks)
        return records, names, origin, scalar_only

    def _records_beside(self, path: Path, document: Mapping[str, Any]) -> Path | None:
        """Where an evidence file's step records are: `--records`, the capture the command line
        writes it next to (`x.jsonl` for `x.evidence.json`, and for `x.evidence.compact.json`,
        the compact file `--compact` writes and a trigger hands an agent), or an all-ranks view's
        run folder."""
        if self.records_path is not None:
            if not self.records_path.exists():
                raise ToolError(f"{self.records_path}, given as --records, does not exist.")
            return self.records_path
        for ending in (".evidence.compact.json", ".evidence.json"):
            if path.name.endswith(ending):
                # The plain form first, as every reader of a folder takes it first (`sink.records_stem`).
                for suffix in (RECORDS_SUFFIX, GZIP_SUFFIX):
                    capture = path.with_name(path.name[: -len(ending)] + suffix)
                    if capture.is_file():
                        return capture
                break
        folder = document.get("run_folder")
        if document.get("view") == ALL_RANKS_VIEW and isinstance(folder, str) and Path(folder).is_dir():
            return Path(folder)
        return None

    # What every tool starts from ----------------------------------------------------------

    def open(self, rank: int | None) -> dict[str, Any]:
        """The evidence to answer from: `{"shape", "evidence", "source"}`. `shape` is `rank` for
        one rank's evidence and `all_ranks` for the view of a whole run folder."""
        kind, where, own_rank = self.locate()
        source: dict[str, Any] = {"path": str(self.path), "kind": kind}
        if kind == "capture":
            records, skipped = self.capture(where)
            ranks = sorted({_rank_of(r) for r in records})
            picked = _pick_rank(rank, None, ranks, f"the capture {where}")
            evidence = self._capture_evidence(where, picked, records)
            source["rank"] = picked
            # The run as it stands: what a resume rolled back is left out, as the detectors
            # leave it out (`resolve_attempts`; E2, lane V5, Nov 19, 2026: the last step was the
            # highest of every attempt). Every record written is counted apart, when that differs.
            # The training records: a scalar-only record is no step (WAVE_AL_CONTRACT.md section 4.6).
            written = [r for r in records if _rank_of(r) == picked and _step_of(r) is not None and not is_scalar_record(r)]
            current = resolve_attempts(written)
            if current:
                source["steps"] = _step_range(current)
            if len(current) != len(written):
                source["steps_all_attempts"] = _step_range(written)
                source["steps_note"] = (
                    "a later attempt resumed from an earlier step, so what earlier attempts wrote from that step on is"
                    " rolled back: `steps` is the run as it stands, `steps_all_attempts` every record written"
                )
            if len(ranks) > 1:
                source["ranks_here"] = _ranges(ranks)
                source["note"] = f"this file holds ranks {_ranges(ranks)}; this answer is rank {picked} (pass rank= for another)"
            if skipped:
                source["lines_left_out"] = skipped
            shape = "rank"
        elif kind == "evidence":
            evidence = self.document(where)
            shape = "all_ranks" if evidence.get("view") == ALL_RANKS_VIEW else "rank"
            if shape == "all_ranks":
                source["kind"] = "all_ranks_evidence"
                source["written_at_ms"] = evidence.get("written_at_ms")
            else:
                own = _judged_rank(evidence)
                if rank is not None and isinstance(own, int) and own != rank:
                    raise ToolError(f"{where} is rank {own}'s evidence; it says nothing about rank {rank}.")
                if isinstance(own, int):
                    source["rank"] = own
        else:
            if not _discover_rank_folders(where) and read_watchdog(where / "watchdog.json") is None:
                raise ToolError(
                    f"{where} holds no rank=<n> folder and no watchdog.json: it is not a run folder in a"
                    " tensorquill-server store (runs/<run_id>), or nothing has been stored for the run yet."
                )
            evidence = all_ranks_look(where)
            source["path"] = str(where)
            shape = "all_ranks"
        source["run_id"] = evidence.get("run_id")
        return {"shape": shape, "evidence": evidence, "source": source, "default_rank": own_rank}


def _judged_rank(document: Mapping[str, Any]) -> int | None:
    """The rank one rank's evidence file judged: its `rank` (lane U7, Nov 19, 2026), else the
    `detection` a watcher adds; None when it says neither (a file written before the key)."""
    detection = document.get("detection")
    for value in (document.get("rank"), detection.get("rank") if isinstance(detection, Mapping) else None):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _pick_rank(asked: int | None, default: int | None, ranks: list[int], what: str) -> int:
    """The rank to read: the one asked for, else the one the path names, else the lowest."""
    wanted = asked if asked is not None else default
    if wanted is None:
        return ranks[0] if ranks else 0
    if wanted not in ranks:
        held = f"it holds rank{'s' if len(ranks) != 1 else ''} {_ranges(ranks)}" if ranks else "it holds no step records yet"
        raise ToolError(f"rank {wanted} is not in {what}: {held}.")
    return wanted


def _names(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, None]]:
    """The names step records carry, by kind, in the order they first appear."""
    found: dict[str, dict[str, None]] = {kind: {} for kind in SERIES_KINDS}
    fields = (("layers", "layer"), ("grad_norms", "parameter"), ("weight_norms", "parameter"), ("update_rms", "parameter"),
              ("moe", "router"), ("scalars", "scalar"))
    for record in records:
        for field, kind in fields:
            value = record.get(field)
            if isinstance(value, dict):
                found[kind].update(dict.fromkeys(value))
        for field in RUN_LEVEL:
            if record.get(field) is not None:
                found["scalar"].setdefault(field)
        data = record.get("data")
        if isinstance(data, Mapping):
            for field in DATA_SCALARS:
                if data.get(field) is not None:
                    found["data"].setdefault(field)
        probe = record.get("probe")
        if isinstance(probe, Mapping) and "error" not in probe:
            head, attention = probe.get("head"), probe.get("attention")
            if isinstance(head, Mapping) and isinstance(head.get("module"), str):
                found["head"].setdefault(head["module"])
            if isinstance(attention, Mapping):
                found["attention"].update(dict.fromkeys(k for k, v in attention.items() if isinstance(v, Mapping)))
    return found


def _integer(arguments: Mapping[str, Any], name: str, *, minimum: int | None = None, maximum: int | None = None) -> int | None:
    value = arguments.get(name)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"`{name}` must be a whole number, not {value!r}.")
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if minimum is not None and maximum is not None else f"{minimum} or more"
        raise ToolError(f"`{name}` must be {bounds}, not {value}.")
    return value
