"""`python -m tensorquill send`: send a run's records files to a server after the run, from wherever the files are.

On a cluster whose compute nodes have no outbound network, on an air-gapped machine, or after a job was preempted,
the run's local files are complete and nothing reached a server. This command sends them later, from a login node or
any machine that holds the files and can reach the server: each records file (`<run_id>.rank<N>.jsonl` or
`.jsonl.gz`) is sent as its rank's live sender would have sent it (`flight.FlightSender`, as `flight.send_file`
does), from the offset saved beside it (`<run_id>.rank<N>.offset`), so a second send goes on where the first stopped
and a file the server already holds sends nothing.

What it prints: one line on standard output per file as it finishes (sent whole, already sent, or not confirmed and
why), then one summary line. The sender's own lines (a store that changed, an outage) go to standard error as they do
for a live run. Exit code 0 only when every file found was confirmed whole by the server; 1 when any was not; 2 for a
usage error (no endpoint, no records file found, a path that is not a records file) and when pyarrow cannot be
imported. Nothing in capture or in a training process changes.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import zlib
from pathlib import Path
from typing import Any, Callable

from .flight import ENDPOINT_ENV, TLS_CA_ENV, TOKEN_ENV
from .sink import is_records_path, read_end_marker, records_file_parts

DEFAULT_SOURCE = "tensorquill-out"  # where `tensorquill.init` writes without a sink (`runs.DEFAULT_SOURCE`)
# Seconds a file's send may take before it is given up as not confirmed; its progress is kept in its offset file, so
# the command run again goes on from there. Two minutes, by decision, not measured on a slow link: the sender moves
# on at each acknowledgement of a batch (at most 50 steps or 4 MiB), so a slow send loses nothing but time, and a
# server that cannot be reached costs this long once, not once per file (the files after a file of which the server
# took no byte are not tried; `send_one`'s `unreached`).
DEFAULT_TIMEOUT = 120.0
MOST_TIMEOUT = 86400.0  # a day: past it a wait is no longer one file's send (and Python's waits refuse a huge one)
# Files sent at once, at most: each is a thread and a connection of its own, and a server takes two connections a
# rank of a live run (its default cap is 8192); 64 is far below that and above any count of ranks one login node's
# link would gain from. A choice, not measured.
MOST_JOBS = 64
ERROR_CHARS = 240  # an error's text as a line shows it: gRPC's run to 600 characters and more


class _UsageError(Exception):
    """A usage error found before anything is sent: said by argparse, exit code 2."""


# --- Which files are sent ---------------------------------------------------------------------


class _File:
    """One records file found, with the run and rank it is sent as, and what is done with it: `send`; `second_writer`
    (`<run_id>.rank<N>.<pid>.jsonl`, a second process that wrote the rank at once: never sent, as a live session never
    streams it, since its rows would go into the first writer's rank); or `other_form` (the same file in the other
    form beside a plain one, `x.rank0.jsonl.gz` beside `x.rank0.jsonl`: passed over, as every reader reads the plain
    one, and the two share one offset file)."""

    __slots__ = ("path", "run_id", "rank", "kind", "others", "attempt", "unreadable")

    def __init__(self, path: Path, run_id: str, rank: int, kind: str) -> None:
        self.path, self.run_id, self.rank, self.kind = path, run_id, rank, kind
        self.others: dict[str, int] = {}  # records of another run than `run_id` (or of none), by run: never sent
        self.attempt: int | None = None  # the newest attempt among the file's records of `run_id`
        self.unreadable: str | None = None  # why the file cannot be read, when it cannot


def _scan(file: _File) -> None:
    """One pass over the file's lines with the readers' line reader (`sink.records_lines`, a member at a time for
    `.jsonl.gz`): the records that name another run than the one it is sent as (the sender sends a line only when its
    `run_id` is that run's, `flight.parse_lines`, so it passes over these and its offset still reaches the file's end),
    and the newest attempt of its own run. A line that is not a JSON object (torn, blank, a gzip member cut short) is
    neither, and a last line with no newline is not read: no sender sends it. A file that cannot be read is marked so."""
    from .evidence import run_of
    from .sink import records_lines
    from .jsontext import loads

    try:
        with open(file.path, "rb") as opened:
            opened.read(1)
        for line in records_lines(file.path):
            if not line.endswith(b"\n") or not line.strip():
                continue
            try:
                record = loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            if record.get("run_id") != file.run_id:
                run = run_of(record)
                file.others[run] = file.others.get(run, 0) + 1
                continue
            attempt = record.get("attempt")
            if isinstance(attempt, int) and not isinstance(attempt, bool) and (file.attempt is None
                                                                              or attempt > file.attempt):
                file.attempt = attempt
    except OSError as error:
        file.unreadable = _words(error)


def _files_at(path: Path) -> list[_File]:
    """The records files at `path` (a records file, or a folder that holds them), as the run listing finds them
    (`runs.discover_runs`: the run ID from the file's name, or from its first record for a file named otherwise; the
    rank likewise). A server's store in the folder is not read: this sends local files only."""
    from .runs import discover_runs

    if not path.exists():
        raise _UsageError(f"no records file at {path}: it does not exist")
    if path.is_file() and not is_records_path(path):
        raise _UsageError(f"{path} is not a records file (<run_id>.rank<N>.jsonl, or .jsonl.gz)")
    try:
        runs = discover_runs(path)
    except (OSError, ValueError) as error:
        raise _UsageError(f"no records file can be read at {path} ({error})") from None
    found: list[_File] = []
    if path.is_dir():
        # A folder named like a records file is no records file (the listing passes over it unsaid): said, passed over.
        try:
            entries = sorted(entry for entry in path.iterdir() if is_records_path(entry) and entry.is_dir())
        except OSError:
            entries = []
        for entry in entries:
            parts = records_file_parts(entry)
            found.append(_File(entry, parts[0] if parts else entry.name, parts[1] if parts else 0, "not_a_file"))
    for run in runs:
        if run.get("source") != "local":
            continue
        run_id = str(run["run_id"])
        for rank, file in sorted((run.get("files") or {}).items()):
            found.append(_File(Path(file), run_id, rank, "send"))
        for rank, files in sorted((run.get("more_files") or {}).items()):
            found += [_File(Path(file), run_id, rank, "send") for file in files]
        for rank, files in sorted((run.get("other_writers") or {}).items()):
            found += [_File(Path(file), run_id, rank, "second_writer") for file in files]
        for rank, files in sorted((run.get("other_forms") or {}).items()):
            found += [_File(Path(file), run_id, rank, "other_form") for file in files]
    return found


def find_files(paths: list[Path], run_ids: list[str] | None) -> list[_File]:
    """Every records file at `paths`, each once, in the order of run ID, rank and name; with `run_ids`, only those
    runs' files. Raises `_UsageError` when a path is neither a records file nor a folder, or nothing is found."""
    from .flight import offset_path
    from .sink import is_gzip_records

    seen: dict[str, _File] = {}
    for path in paths:
        for found in _files_at(path):
            seen.setdefault(os.path.realpath(found.path), found)
    # Two files that share one offset file (`x.rank0.jsonl` and `x.rank0.jsonl.gz`, both given by name) are one file
    # sent in two forms: each send would bind the offset to itself, so the plain one is sent and the other passed
    # over, as a folder's listing passes it over.
    sending: dict[str, _File] = {}
    for found in sorted(seen.values(), key=lambda f: (is_gzip_records(f.path), f.path.name)):
        if found.kind != "send":
            continue
        key = os.path.realpath(offset_path(found.path))
        if key in sending:
            found.kind = "other_form"
        else:
            sending[key] = found
    files = list(seen.values())
    where = ", ".join(str(p) for p in paths)
    if run_ids:
        files = [f for f in files if f.run_id in run_ids]
        if not files:
            runs = " or ".join(repr(r) for r in run_ids)
            raise _UsageError(f"no records file of run {runs} in {where}")
    if not any(f.kind != "not_a_file" for f in files):
        raise _UsageError(f"no records file (<run_id>.rank<N>.jsonl or .jsonl.gz) in {where}")
    for found in files:
        if found.kind == "send":
            _scan(found)
    # A rank's files in the order of their attempts, oldest first (a file of no attempt first), so the newest
    # attempt's rows and end go last, as they were written; then by name.
    return sorted(files, key=lambda f: (f.run_id, f.rank, f.kind != "send",
                                        -1 if f.attempt is None else f.attempt, f.path.name))


# --- One file sent --------------------------------------------------------------------------------


def _words(error: BaseException | None) -> str:
    """An error as one short line: whitespace run together, cut at `ERROR_CHARS`, and the token in the environment, if
    any, never shown (the sender keeps none in its errors; this holds whatever it is given)."""
    text = re.sub(r"\s+", " ", f"{error}").strip() or type(error).__name__
    token = os.environ.get(TOKEN_ENV)
    if token:
        text = text.replace(token, "<token>")
    return text if len(text) <= ERROR_CHARS else text[: ERROR_CHARS - 3] + "..."


def _plural(count: int, one: str, many: str | None = None) -> str:
    return f"{count:,} {one if count == 1 else (many or one + 's')}"


def _end_note(end: dict[str, Any]) -> str | None:
    """What the line adds of how the run ended, from its end marker and stop notice (`sink.read_end_marker`), or None
    for a session closed as usual."""
    state = end.get("state")
    if state == "closed":
        if end.get("outcome") == "raised":
            return f"its session was closed by an exception ({end.get('exception') or 'unknown'})"
        return None
    if state == "capture_stopped":
        step = end.get("step")
        at = f" after step {step}" if isinstance(step, int) else ""
        return f"capture stopped ({end.get('reason')}){at}: the steps after it were never captured"
    why = {
        "not_closed": "no end marker beside it (still being written, killed, or never closed)",
        "written_after_close": "it was written to after its session closed",
    }.get(str(state), "its end marker cannot be read")
    return f"the run does not look finished: {why}"


def _rank_end(end: dict[str, Any]) -> dict[str, Any] | None:
    """The rank's end the server is told (`FlightSender(sends_end=True)`, `close(end=...)`), as the session's own
    sender tells it at close: for a file whose end marker or stop notice holds. None for any other file, which is sent
    as `flight.send_file` sends one, with no end."""
    if end.get("state") == "closed":
        told = {"state": "closed", "outcome": end.get("outcome") or "closed"}
        if end.get("exception"):
            told["exception"] = end["exception"]
        return told
    if end.get("state") == "capture_stopped":
        told = {"state": "capture_stopped", "reason": end.get("reason") or "unknown"}
        if "step" in end:
            told["step"] = end["step"]
        return told
    return None


def _manifest_of(file: _File) -> dict[str, Any] | None:
    """The run's manifest beside the file (`<run_id>.run.json`, which rank 0's `init` writes), when it names this
    run; None when there is none."""
    from . import manifest as _manifest

    try:
        manifest_path = _manifest.local_manifest_path(file.path, file.run_id)
    except ValueError:
        return None
    return _manifest.find_manifest(manifest_path, file.run_id)


def _end_options(told: dict[str, Any] | None) -> dict[str, Any]:
    """The sender's keyword arguments for how the rank's end is told: with an end, the end message is declared
    (`sends_end`) and the first connection waits for the attempt the end is of (`await_attempt`, set right after the
    sender is made). Without one (no end marker, one that cannot be read, a file written after its session closed, or
    a marker of an earlier attempt than the rank's newest), the end message is declared and none is sent
    (`end_unknown`, since Dec 5, 2026), so the server records the rank as closed without notice instead of reading
    the clean close as finished, as it did for `flight.send_file`'s way of sending a file."""
    if told is not None:
        return {"sends_end": True, "await_attempt": True}
    return {"end_unknown": True}


def _not_let_through(error: BaseException | None) -> str | None:
    """`"token"` when `error` is the server refusing to let this command in (UNAUTHENTICATED, PERMISSION_DENIED),
    `"unreachable"` when the server could not be reached (UNAVAILABLE, a refused connection, a call timed out before
    any answer), and None for any other error: one the server gave for this file alone (a batch over its message limit,
    a refusal for good), which the files after it need not meet. Read by type, and by the type's name at the start of
    the text for an error the sender rewrote to keep a token out of it (`flight._scrubbed`)."""
    if error is None:
        return None
    try:
        import pyarrow.flight as flight
    except ImportError:
        return None
    token = (flight.FlightUnauthenticatedError, flight.FlightUnauthorizedError)
    unreachable = (flight.FlightUnavailableError, flight.FlightTimedOutError, ConnectionRefusedError)
    if isinstance(error, token):
        return "token"
    if isinstance(error, unreachable):
        return "unreachable"
    text = f"{error}"
    if any(text.startswith(kind.__name__ + ":") for kind in token):
        return "token"
    if any(text.startswith(kind.__name__ + ":") for kind in unreachable):
        return "unreachable"
    return None


def _token_words() -> str:
    if os.environ.get(TOKEN_ENV):
        return f"the server did not accept the token in {TOKEN_ENV}"
    return f"the server asks for a token: set {TOKEN_ENV} to the server's token"


def _cannot_read(path: Path, at: int) -> str | None:
    """Why `path` cannot be read from byte `at`, or None when it can."""
    try:
        with open(path, "rb") as opened:
            opened.seek(at)
            opened.read(1)
    except OSError as error:
        return _words(error)
    return None


def offset_place(path: Path, offsets: Path | None) -> Path:
    """Where the offset of the records file `path` is kept: beside it, as every sender keeps it
    (`flight.offset_path`), or with `--offsets DIR` in DIR as `<file name>.<12 hex digits>.offset`, the digits the
    start of the SHA-256 of the file's absolute path, so two files of one name in two folders keep two offsets."""
    from .flight import offset_path

    if offsets is None:
        return offset_path(path)
    digest = hashlib.sha256(os.path.abspath(path).encode("utf-8", "surrogateescape")).hexdigest()[:12]
    return offsets / f"{path.name}.{digest}.offset"


class _Flight:
    """One file's send under way: the offset file the sender writes (`scratch`, in a folder of its own under the
    temporary folder, so a records folder that cannot be written does not stop the send) and the one it is copied to
    as the server confirms more (`kept`, beside the file or under --offsets). `copied` holds what `kept` held when the
    send began, so `kept` is replaced only by what this send confirmed."""

    def __init__(self, kept: Path, from_start: bool) -> None:
        self.kept = kept
        self.folder = Path(tempfile.mkdtemp(prefix="tensorquill-send-"))
        self.scratch = self.folder / kept.name
        self.copied: bytes | None = None
        self.unsaved: str | None = None  # why the last copy to `kept` failed, None once one has succeeded
        self._lock = threading.Lock()
        if not from_start:
            try:
                self.copied = kept.read_bytes()
                self.scratch.write_bytes(self.copied)
            except OSError:  # none yet, or one that cannot be read: the file is sent from its first byte
                self.copied = None

    def keep(self) -> None:
        """Copy what the sender confirmed so far to `kept`, by a scratch file and a rename beside it; never raises."""
        with self._lock:
            try:
                now = self.scratch.read_bytes()
            except OSError:
                return  # nothing confirmed by this send yet
            if now == self.copied:
                return
            beside = self.kept.with_name(f"{self.kept.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                beside.write_bytes(now)
                os.replace(beside, self.kept)
                self.copied, self.unsaved = now, None
            except OSError as error:
                self.unsaved = _words(error)
                try:
                    beside.unlink()
                except OSError:
                    pass

    def done(self) -> None:
        self.keep()
        shutil.rmtree(self.folder, ignore_errors=True)


def _gzip_damage(path: Path, at: int) -> str | None:
    """Why the bytes of a `.jsonl.gz` file from `at` on, which hold no whole member a reader takes, are damaged
    rather than a last member cut short by a kill; None for a member that is only cut short (its data ends before its
    end). Read a megabyte at a time, inflating at most a megabyte at a time."""
    try:
        with open(path, "rb") as file:
            file.seek(at)
            head = file.read(3)
            if head[:2] != b"\x1f\x8b" and head:
                return f"the file is damaged: the bytes from byte {at:,} on are no gzip member"
            file.seek(at)
            inflate = zlib.decompressobj(31)
            while True:
                chunk = file.read(1024 * 1024)
                if not chunk:
                    return None  # the member's data ends before its end: cut short
                while chunk:
                    inflate.decompress(chunk, 1024 * 1024)
                    if inflate.eof:
                        return (f"the file is damaged: the gzip member at byte {at:,} ends, but not as a member the "
                                "readers take (its length or checksum does not match)")
                    chunk = inflate.unconsumed_tail
    except zlib.error as error:
        return f"the file is damaged: the gzip data from byte {at:,} on cannot be read ({error})"
    except OSError as error:
        return f"the file cannot be read ({_words(error)})"


def send_one(file: _File, endpoint: str, timeout: float, tls_root_certs: str | None,
             newest: int | None = None, *, offsets: Path | None = None, from_start: bool = False,
             stop: threading.Event | None = None, flights: dict[Path, _Flight] | None = None) -> dict[str, Any]:
    """Send what `file` still owes the server, and say how it went: `{"outcome": "sent" | "already" | "empty" |
    "not_confirmed", "words": ..., "unreached": None | "unreachable" | "silent" | "token", "end": ..., "notes": [...]}`.
    `unreached` is set when the server took nothing of the file and the sender's last error is a failure to reach it
    or to be let in (`_not_let_through`), or the server answered nothing at all within `timeout` ("silent"): every
    file after it would meet the same. `newest` is the newest attempt among the rank's files being sent: the file's
    end is told only when its marker is of that attempt. `stop`, once set, ends this send where it is (another file's
    verdict, above, or Ctrl-C); what the server confirmed until then is kept. `flights` gets this send's `_Flight`
    while it runs, for Ctrl-C to keep."""
    from .flight import (
        LINE_BYTES_CAP, NOT_PROVEN, FlightSender, OverTheLimit, ProxyUnusable, RunIdRefused, read_binding, read_lines,
    )
    from .sink import is_gzip_records

    path = file.path
    end = read_end_marker(path)
    notes: list[str] = []
    manifest = _manifest_of(file)
    if manifest is not None and file.rank == 0:
        # The server writes run.json from any manifest a stream carries and replaces one that differs, and offers no
        # way over its Flight endpoint to see the one it holds; a send made later must not replace it, so none is sent.
        notes.append("the run's manifest was not sent: the server offers no way to see whether it holds one, and a "
                     "send made later must not replace it")
    where = "beside it" if offsets is None else f"in {offsets}"

    def result(outcome: str, words: str, unreached: str | None = None) -> dict[str, Any]:
        return {"outcome": outcome, "words": words, "unreached": unreached, "end": end, "notes": notes}

    unreadable = file.unreadable or _cannot_read(path, 0)
    if unreadable is not None:
        return result("not_confirmed", f"not confirmed: the file cannot be read ({unreadable})")
    try:
        size = path.stat().st_size
    except OSError as error:
        return result("not_confirmed", f"not confirmed: the file cannot be read ({_words(error)})")
    flight = _Flight(offset_place(path, offsets), from_start)
    if flights is not None:
        flights[path] = flight
    try:
        before = read_binding(flight.scratch).get("offset", 0)
        world_size = manifest.get("world_size") if manifest else None
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            world_size = None
        attempt = end.get("attempt")
        of_newest = (isinstance(attempt, int) and not isinstance(attempt, bool) and newest is not None
                     and attempt == newest)
        told = _rank_end(end) if of_newest else None
        if told is None and _rank_end(end) is not None:
            # A marker that holds, of another attempt than the rank's newest or beside records that name none: the
            # line says its end is not told, or it would read as a finished run the server shows ended without notice.
            why = ("its records name no attempt" if newest is None
                   else f"the newest attempt among the rank's files sent is {newest}")
            of = f"attempt {attempt}" if isinstance(attempt, int) and not isinstance(attempt, bool) else "no attempt named"
            notes.append(f"its end marker's end ({of}) was not told to the server: {why}, and an end is "
                         "told only for that attempt, so the server shows this rank ended without notice unless "
                         "another file tells its end")
        # The sender's first connection waits for `hold`, so the offset file it reads is the scratch one, set here.
        hold = threading.Event()
        sender = FlightSender(path, endpoint, file.run_id, file.rank, tls_root_certs=tls_root_certs,
                              world_size=world_size, hold=hold, **_end_options(told))
        sender.offset_path = flight.scratch
        if told is not None:
            sender.attempt = attempt  # the end goes with the attempt it is of, never as another attempt's
        hold.set()
        box: dict[str, bool] = {}
        closed = threading.Event()

        def close() -> None:
            try:
                box["confirmed"] = sender.close(timeout, end=told) if told is not None else sender.close(timeout)
            finally:
                closed.set()

        threading.Thread(target=close, name="tensorquill-send-close", daemon=True).start()
        while not closed.wait(0.25):
            flight.keep()  # what is confirmed is kept as it comes, so an interrupt or a kill loses none of it
            if stop is not None and stop.is_set():
                return result("not_confirmed", "not confirmed: its send was ended when another file's showed the "
                              f"server would not take it (see the line that says not tried); what {endpoint} "
                              "confirmed until then is kept")
        flight.keep()
        confirmed = box.get("confirmed", False)
    finally:
        if flights is not None:
            flights.pop(path, None)
        flight.done()
    acked = sender.acked_offset
    others = file.others
    if others:
        # The sender passed over these lines as another run's and its offset reached the end all the same: the server
        # holds none of them, on this send and every later one, so the file is never confirmed and never "already sent".
        named = "; ".join(f"{_plural(count, 'record')} of {'no run (no run_id)' if run == '' else 'run ' + run} "
                          for run, count in sorted(others.items()))
        return result("not_confirmed", f"not confirmed: {named}are in this file and were not sent (it is sent as run "
                      f"{file.run_id}; the local file keeps them)")
    if confirmed:
        if size == 0:
            return result("empty", "nothing to send: the file is empty")
        if before == size == acked and sender.replayed is None:
            return result("already", f"not sent again: the offset saved {where} from an earlier send to this store "
                          f"says the server has all {_plural(size, 'byte')}; --from-start sends it from its first "
                          "byte, for the server to answer for every record")
        sent = acked - before if sender.replayed is None and before <= acked else acked
        counted = (f"{_plural(sent, 'byte')} confirmed" if sent == acked
                   else f"{_plural(sent, 'byte')} confirmed now, {_plural(acked, 'byte')} in all")
        if flight.unsaved is not None:
            option = "another --offsets folder" if offsets is not None else "--offsets DIR keeps them in another folder"
            return result("sent", f"confirmed whole by the server ({counted}), but the offset could not be saved "
                          f"{where} ({flight.unsaved}), so a later run sends it again; {option}")
        return result("sent", f"sent whole ({counted})")
    error = sender.last_error
    kind = _not_let_through(error)
    reasons: list[str] = []
    if isinstance(error, (OverTheLimit, RunIdRefused, ProxyUnusable)):
        reasons.append(_words(error))
    if sender.left_out_lines:
        reasons.append(f"{_plural(sender.left_out_lines, 'line')} of the run left out (fields the server cannot "
                       "take, such as a step past Int64; the local file keeps them)")
    if sender.refused_in_file:
        reasons.append(f"{_plural(sender.refused_in_file, 'batch', 'batches')} refused for good by the server")
    # The upload proof's verdicts (since Dec 5, 2026): records the server answered with a kind other than stored or
    # replayed, counted by every send of the file to this store since it was last sent from its first byte.
    verdicts = sender.verdicts_in_file
    unproven = [(kind, verdicts[kind]) for kind in (*NOT_PROVEN, *sorted(set(verdicts) - set(NOT_PROVEN)))
                if verdicts.get(kind)]
    if unproven:
        counts = ", ".join(f"{count:,} {kind}" for kind, count in unproven)
        reasons.append(f"the server answered {counts} for records of the file (the store does not hold them as this "
                       "file has them, or cannot show it does; the local file keeps them)")
    unaccounted = sender.unaccounted_records
    if unaccounted:
        reasons.append(f"{_plural(abs(unaccounted), 'record')} {'more' if unaccounted < 0 else 'fewer'} counted by the "
                       "server's verdicts than it acknowledged, so the file is not known to be whole there")
    left = sender.unacked_bytes()
    unreadable = _cannot_read(path, acked) if left is not None else None
    owed = left is not None and unreadable is None and bool(read_lines(path, acked, 1, LINE_BYTES_CAP)[0])
    if kind is None and error is None and acked == 0 and owed:
        kind = "silent"  # nothing went wrong and nothing came back: the server answered nothing in the time given
    if left is None or unreadable is not None:
        reasons.append(f"the file cannot be read ({unreadable or (_words(error) if error else 'it is gone')})")
    elif left and not isinstance(error, (OverTheLimit, RunIdRefused, ProxyUnusable)):
        if kind == "token":
            reasons.append(f"{_token_words()} ({_words(error)})")
        elif kind == "silent":
            reasons.append(f"{endpoint} answered nothing within {timeout:g} s (--timeout)")
        elif not owed:
            # Nothing after the confirmed offset is a whole line the sender reads: a last line with no newline, or a
            # gzip member cut short, which the writer can no longer finish once it has stopped; a line of more than
            # LINE_BYTES_CAP, which the sender never reads; or, in a .jsonl.gz file, damage.
            damage = _gzip_damage(path, acked) if is_gzip_records(path) else None
            if damage is None and not is_gzip_records(path) and left > LINE_BYTES_CAP:
                damage = (f"the line at byte {acked:,} is longer than {LINE_BYTES_CAP // (1024 * 1024)} MiB, the most "
                          "the sender reads of a line, so it is never sent")
            reasons.append(damage or f"the last {_plural(left, 'byte')} are a line with no newline (cut short when its "
                           "writer stopped), which is never sent")
        elif error is not None:
            reasons.append(f"{_plural(left, 'byte')} not confirmed ({_words(error)})")
        else:
            reasons.append(f"{_plural(left, 'byte')} not confirmed within {timeout:g} s (--timeout)")
    if not reasons:  # a reason this command does not know by name: the sender said it on standard error
        reasons.append("not confirmed by the server" + (f" ({_words(error)})" if error is not None else ""))
    # Nothing of the file taken: no confirmed offset at all (a sender that never reached the server, or one that
    # started again from the first byte for another store), or, for the store the offset file names, no progress.
    nothing_taken = acked == 0 or (sender.replayed is None and acked <= before)
    unreached = kind if (nothing_taken and not sender.left_out_lines and not sender.refused_in_file) else None
    return result("not_confirmed", "not confirmed: " + "; ".join(reasons), unreached)


# --- The command -----------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensorquill send",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Send a run's records files to a tensorquill-server after the run: from a cluster's login node once a job\n"
            "whose compute nodes had no network has ended, from an air-gapped machine's copy, or after a preempted job.\n"
            "Each file goes on from the offset saved beside it, so running this again sends only what is still owed.\n"
            "The token is read from TENSORQUILL_TOKEN only (never a flag: a command line is visible to other users);\n"
            "on loopback with no token set, the one a local `python -m tensorquill serve` keeps is used."
        ),
        epilog=(
            "One line per file as it finishes (sent whole, already sent, or not confirmed and why), then a summary.\n"
            "A file with no end marker beside it is sent with no end, which the server records as closed without\n"
            "notice, and its line says the run does not look finished.\n"
            "Exit code: 0 when every file was confirmed whole by the server, 1 when any was not, 2 for a usage error\n"
            "or when pyarrow (the SDK's flight extra) is not installed."
        ),
    )
    parser.add_argument("paths", nargs="*", type=Path, metavar="PATH",
                        help=f"a records file (<run_id>.rank<N>.jsonl or .jsonl.gz) or a folder that holds them "
                             f"(default: {DEFAULT_SOURCE})")
    parser.add_argument("--endpoint", metavar="URL",
                        help=f"the server, grpc://host:port or grpcs://host:port (default: {ENDPOINT_ENV})")
    parser.add_argument("--run-id", action="append", metavar="ID", dest="run_ids",
                        help="send only this run's files from the folders given (repeat for several runs)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                        help=f"the longest one file's send may take (default: {DEFAULT_TIMEOUT:g}, at most "
                             f"{MOST_TIMEOUT:g}); a file not "
                             "confirmed in time keeps its progress, and the command run again goes on from there")
    parser.add_argument("--tls-ca", metavar="FILE",
                        help=f"PEM file of the root certificates to trust for grpcs:// (default: {TLS_CA_ENV}, else "
                             "the system's)")
    parser.add_argument("--from-start", action="store_true",
                        help="send every file from its first byte, whatever offset was saved for it, so the server "
                             "answers for every record (it drops what it already holds); the offset file is then "
                             "replaced only by what this send confirms")
    parser.add_argument("--offsets", type=Path, metavar="DIR",
                        help="keep the offset files in DIR (made if missing) instead of beside the records files, "
                             "for a records folder that cannot be written; each is named by its file's name and a "
                             "short hash of the file's full path")
    parser.add_argument("--jobs", type=int, default=1, metavar="N",
                        help=f"send the files of N ranks at once, each on its own connection (default: 1, one file "
                             f"after another; at most {MOST_JOBS}); one rank's files always go one after another")
    return parser


def _pyarrow_missing() -> str | None:
    """None when pyarrow's Flight module imports; else why, in a few words."""
    try:
        import pyarrow.flight  # noqa: F401  imported here only: the command's one optional package
    except ImportError as error:
        if getattr(error, "name", None) == "pyarrow":
            return "pyarrow is not installed"
        return f"pyarrow.flight cannot be imported ({_words(error)})"
    return None


def main(argv: list[str], *, out: Callable[[str], None] | None = None) -> int:
    """`python -m tensorquill send ...`: returns the exit code (0, 1 or 2; argparse exits 2 itself on a usage
    error). Ctrl-C ends it with code 130 and one line, within about a second, by `os._exit` once any file is being
    sent: the senders are daemon threads in calls to the server that are not waited for."""
    parser = _parser()
    args = parser.parse_args(argv)
    endpoint = args.endpoint or os.environ.get(ENDPOINT_ENV)
    if not endpoint:
        parser.error(f"no endpoint: give --endpoint grpc://host:port or set {ENDPOINT_ENV}")
    if not endpoint.startswith(("grpc://", "grpcs://")):
        parser.error(f"the endpoint must be grpc://host:port or grpcs://host:port, not {endpoint!r}")
    if not (math.isfinite(args.timeout) and 0 < args.timeout <= MOST_TIMEOUT):
        parser.error(f"--timeout must be a number of seconds above 0 and at most {MOST_TIMEOUT:g} (a day), "
                     f"not {args.timeout:g}")
    if not 1 <= args.jobs <= MOST_JOBS:
        parser.error(f"--jobs must be from 1 to {MOST_JOBS}, not {args.jobs}")
    if args.tls_ca is not None and not Path(args.tls_ca).is_file():
        parser.error(f"--tls-ca {args.tls_ca}: no such file")
    if args.offsets is not None:
        try:
            args.offsets.mkdir(parents=True, exist_ok=True)
            probe = Path(tempfile.mkstemp(prefix=".tensorquill-send-", dir=args.offsets)[1])
            probe.unlink()
        except OSError as error:
            parser.error(f"--offsets {args.offsets}: no offset file can be written there ({_words(error)})")
        args.offsets = args.offsets.resolve()
    paths = list(args.paths) or [Path(DEFAULT_SOURCE)]
    try:
        files = find_files(paths, args.run_ids)
    except _UsageError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print("tensorquill send: interrupted before anything was sent; what was confirmed earlier is kept, and the "
              "command can be run again", file=sys.stderr, flush=True)
        return 130
    missing = _pyarrow_missing()
    if missing is not None:
        print(f"tensorquill send: error: sending needs pyarrow with its Flight module, the SDK's flight extra "
              f"(pip install 'pyarrow>=17'): {missing}", file=sys.stderr, flush=True)
        return 2
    say = out or (lambda line: print(line, flush=True))
    lock = threading.Lock()
    counts = {"sent": 0, "already": 0, "empty": 0, "not_confirmed": 0, "not_sent": 0, "passed_over": 0}
    unreached: list[tuple[_File, str]] = []
    stop = threading.Event()  # set at the first verdict that the server cannot be reached, is silent or refuses us
    flights: dict[Path, _Flight] = {}

    def outcome_of(file: _File) -> tuple[str, str, str | None]:
        if file.kind == "second_writer":
            return "not_sent", ("not sent: a second process wrote this rank at once, in a file of its own; its rows "
                                "would go into the first writer's rank, so it is never sent (a live session does not "
                                "stream it either)"), None
        if file.kind == "other_form":
            return "passed_over", ("passed over: the same rank's records in the other form, which shares its offset "
                                   "file; the plain file is the one sent"), None
        if file.kind == "not_a_file":
            return "passed_over", "passed over: a folder named like a records file, not a records file", None
        with lock:
            gone = unreached[0] if unreached else None
        if gone is not None:
            stopped, why = gone
            if why == "token":
                said = (f"not tried: {endpoint} did not let this command in for {stopped.path.name} (the token, see "
                        f"its line), so the files after it were not tried: they would be refused the same way")
            elif why == "silent":
                said = (f"not tried: {endpoint} answered nothing for {stopped.path.name} within --timeout (see its "
                        "line), so the files after it were not tried; run the command again once it answers")
            else:
                said = (f"not tried: {endpoint} could not be reached for {stopped.path.name} (see its line), so the "
                        "files after it were not tried; run the command again once it can be")
            return "not_confirmed", said, None
        try:
            result = send_one(file, endpoint, args.timeout, args.tls_ca, newest.get((file.run_id, file.rank)),
                              offsets=args.offsets, from_start=args.from_start, stop=stop, flights=flights)
        except Exception as error:  # noqa: BLE001  one file's failure is its line, never the end of the others
            return "not_confirmed", f"not confirmed: the send failed ({_words(error)})", None
        if result["unreached"]:
            with lock:
                unreached.append((file, result["unreached"]))
            stop.set()
        notes = [note for note in (_end_note(result["end"]), *result["notes"]) if note]
        return result["outcome"], result["words"], "; ".join(notes) or None

    def one(file: _File) -> None:
        key, words, note = outcome_of(file)
        with lock:
            counts[key] += 1
            say(f"{file.path}: run {file.run_id}, rank {file.rank}: {words}" + (f"; {note}" if note else ""))

    # The newest attempt among each rank's files being sent: only an end marker of that attempt is told.
    newest: dict[tuple[str, int], int] = {}
    for file in files:
        if file.kind == "send" and file.attempt is not None:
            key = (file.run_id, file.rank)
            newest[key] = max(newest.get(key, file.attempt), file.attempt)
    # One rank's files are sent one after another, in the order `find_files` gives (oldest attempt first), also with
    # --jobs, which sends that many ranks at once. The workers are daemon threads, so the main thread only waits and
    # takes Ctrl-C at once.
    groups: list[list[_File]] = []
    by_rank: dict[tuple[str, int], list[_File]] = {}
    for file in files:
        if (file.run_id, file.rank) not in by_rank:
            by_rank[(file.run_id, file.rank)] = []
            groups.append(by_rank[(file.run_id, file.rank)])
        by_rank[(file.run_id, file.rank)].append(file)
    if args.jobs == 1:
        groups = [files]
    queue = list(reversed(groups))

    def worker() -> None:
        while True:
            with lock:
                if not queue:
                    return
                group = queue.pop()
            for file in group:
                one(file)

    workers = [threading.Thread(target=worker, name="tensorquill-send", daemon=True)
               for _ in range(min(args.jobs, len(groups)))]
    try:
        for thread in workers:
            thread.start()
        for thread in workers:
            while thread.is_alive():
                thread.join(0.2)
    except KeyboardInterrupt:
        stop.set()
        for flight in list(flights.values()):
            flight.keep()
        print("tensorquill send: interrupted; what the server confirmed until now is kept in the offset files, and "
              "the command can be run again to send the rest", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(130)
    # The counts that are not 0 only, so the summary never holds the words of an outcome no file had.
    named = (("sent", "sent whole"), ("already", "resting on a saved offset"), ("empty", "empty"),
             ("not_confirmed", "not confirmed"), ("not_sent", "not sent"), ("passed_over", "passed over"))
    parts = [f"{counts[key]} {words}" for key, words in named if counts[key]]
    say(f"{_plural(len(files), 'file')} for {endpoint}: " + ", ".join(parts))
    code = 0 if counts["not_confirmed"] == 0 and counts["not_sent"] == 0 else 1
    if stop.is_set() and len(workers) > 1:
        # A send ended at another file's verdict leaves its sender's thread in a call to the server, which is not
        # waited for at the interpreter's exit.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
