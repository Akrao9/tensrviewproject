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
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from .flight import ENDPOINT_ENV, TLS_CA_ENV, TOKEN_ENV
from .sink import is_records_path, read_end_marker

DEFAULT_SOURCE = "tensorquill-out"  # where `tensorquill.init` writes without a sink (`runs.DEFAULT_SOURCE`)
# Seconds a file's send may take before it is given up as not confirmed; its progress is kept in its offset file, so
# the command run again goes on from there. Two minutes, by decision, not measured on a slow link: the sender moves
# on at each acknowledgement of a batch (at most 50 steps or 4 MiB), so a slow send loses nothing but time, and a
# server that cannot be reached costs this long once, not once per file (the files after a file of which the server
# took no byte are not tried; `send_one`'s `unreached`).
DEFAULT_TIMEOUT = 120.0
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

    __slots__ = ("path", "run_id", "rank", "kind")

    def __init__(self, path: Path, run_id: str, rank: int, kind: str) -> None:
        self.path, self.run_id, self.rank, self.kind = path, run_id, rank, kind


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
    seen: dict[str, _File] = {}
    for path in paths:
        for found in _files_at(path):
            seen.setdefault(os.path.realpath(found.path), found)
    files = sorted(seen.values(), key=lambda f: (f.run_id, f.rank, f.kind != "send", f.path.name))
    where = ", ".join(str(p) for p in paths)
    if run_ids:
        files = [f for f in files if f.run_id in run_ids]
        if not files:
            runs = " or ".join(repr(r) for r in run_ids)
            raise _UsageError(f"no records file of run {runs} in {where}")
    if not files:
        raise _UsageError(f"no records file (<run_id>.rank<N>.jsonl or .jsonl.gz) in {where}")
    return files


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

    return _manifest.find_manifest(_manifest.local_manifest_path(file.path, file.run_id), file.run_id)


def send_one(file: _File, endpoint: str, timeout: float, tls_root_certs: str | None) -> dict[str, Any]:
    """Send what `file` still owes the server, and say how it went: `{"outcome": "sent" | "already" | "not_confirmed",
    "words": ..., "unreached": bool}`. `unreached` is True when no byte of the file was confirmed and the sender's last
    error is a failure to reach or be let in by the server, which every file after it would meet as well."""
    from .flight import FlightSender, OverTheLimit, RunIdRefused, offset_path, read_binding, read_lines

    path = file.path
    end = read_end_marker(path)
    try:
        size = path.stat().st_size
    except OSError as error:
        return {"outcome": "not_confirmed", "words": f"not confirmed: the file cannot be read ({_words(error)})",
                "unreached": False, "end": end}
    before = read_binding(offset_path(path)).get("offset", 0)
    manifest = _manifest_of(file)
    world_size = manifest.get("world_size") if manifest else None
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        world_size = None
    told = _rank_end(end)
    sender = FlightSender(
        path, endpoint, file.run_id, file.rank, tls_root_certs=tls_root_certs, world_size=world_size,
        manifest=manifest if file.rank == 0 else None, sends_end=told is not None,
    )
    confirmed = sender.close(timeout, end=told) if told is not None else sender.close(timeout)
    acked = sender.acked_offset
    if confirmed:
        if size == 0:
            return {"outcome": "already", "words": "nothing to send: the file is empty", "unreached": False, "end": end}
        if before == size == acked and sender.replayed is None:
            words = f"already sent, nothing owed ({_plural(size, 'byte')} confirmed by an earlier send)"
            return {"outcome": "already", "words": words, "unreached": False, "end": end}
        sent = acked - before if sender.replayed is None and before <= acked else acked
        counted = (f"{_plural(sent, 'byte')} confirmed" if sent == acked
                   else f"{_plural(sent, 'byte')} confirmed now, {_plural(acked, 'byte')} in all")
        return {"outcome": "sent", "words": f"sent whole ({counted})", "unreached": False, "end": end}
    error = sender.last_error
    reasons: list[str] = []
    if isinstance(error, (OverTheLimit, RunIdRefused)):
        reasons.append(_words(error))
    if sender.left_out_lines:
        reasons.append(f"{_plural(sender.left_out_lines, 'line')} of the run left out (fields the server cannot "
                       "take, such as a step past Int64; the local file keeps them)")
    if sender.refused_in_file:
        reasons.append(f"{_plural(sender.refused_in_file, 'batch', 'batches')} refused for good by the server")
    left = sender.unacked_bytes()
    if left is None:
        reasons.append(f"the file cannot be read ({_words(error) if error is not None else 'it is gone'})")
    elif left and not isinstance(error, (OverTheLimit, RunIdRefused)):
        whole, _ = read_lines(path, acked, 1, 64 * 1024 * 1024)
        if not whole:
            # Nothing after the confirmed offset is a whole line: a last line with no newline, or a gzip member cut
            # short, which the writer can no longer finish once it has stopped. No sender sends it.
            reasons.append(f"the last {_plural(left, 'byte')} are a line with no newline (cut short when its writer "
                           "stopped), which is never sent")
        elif error is not None:
            reasons.append(f"{_plural(left, 'byte')} not confirmed ({_words(error)})")
        else:
            reasons.append(f"{_plural(left, 'byte')} not confirmed within {timeout:g} s (--timeout)")
    if not reasons:  # a reason this command does not know by name: the sender said it on standard error
        reasons.append("not confirmed by the server" + (f" ({_words(error)})" if error is not None else ""))
    unreached = (acked <= before and error is not None and not sender.left_out_lines and not sender.refused_in_file
                 and not isinstance(error, (OverTheLimit, RunIdRefused)) and left is not None
                 and bool(read_lines(path, acked, 1, 64 * 1024 * 1024)[0]))
    return {"outcome": "not_confirmed", "words": "not confirmed: " + "; ".join(reasons), "unreached": unreached,
            "end": end}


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
            "A file with no end marker beside it is sent as it is, and its line says the run does not look finished.\n"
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
                        help=f"the longest one file's send may take (default: {DEFAULT_TIMEOUT:g}); a file not "
                             "confirmed in time keeps its progress, and the command run again goes on from there")
    parser.add_argument("--tls-ca", metavar="FILE",
                        help=f"PEM file of the root certificates to trust for grpcs:// (default: {TLS_CA_ENV}, else "
                             "the system's)")
    parser.add_argument("--jobs", type=int, default=1, metavar="N",
                        help="send N files at once, each on its own connection (default: 1, one after another)")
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
    error)."""
    parser = _parser()
    args = parser.parse_args(argv)
    endpoint = args.endpoint or os.environ.get(ENDPOINT_ENV)
    if not endpoint:
        parser.error(f"no endpoint: give --endpoint grpc://host:port or set {ENDPOINT_ENV}")
    if not endpoint.startswith(("grpc://", "grpcs://")):
        parser.error(f"the endpoint must be grpc://host:port or grpcs://host:port, not {endpoint!r}")
    if not (math.isfinite(args.timeout) and args.timeout > 0):
        parser.error(f"--timeout must be a number of seconds above 0, not {args.timeout:g}")
    if args.jobs < 1:
        parser.error(f"--jobs must be 1 or more, not {args.jobs}")
    if args.tls_ca is not None and not Path(args.tls_ca).is_file():
        parser.error(f"--tls-ca {args.tls_ca}: no such file")
    paths = list(args.paths) or [Path(DEFAULT_SOURCE)]
    try:
        files = find_files(paths, args.run_ids)
    except _UsageError as error:
        parser.error(str(error))
    missing = _pyarrow_missing()
    if missing is not None:
        print(f"tensorquill send: error: sending needs pyarrow with its Flight module, the SDK's flight extra "
              f"(pip install 'pyarrow>=17'): {missing}", file=sys.stderr, flush=True)
        return 2
    say = out or (lambda line: print(line, flush=True))
    lock = threading.Lock()
    counts = {"sent": 0, "already": 0, "not_confirmed": 0, "not_sent": 0, "passed_over": 0}
    unreached: list[_File] = []

    def outcome_of(file: _File) -> tuple[str, str, str | None]:
        if file.kind == "second_writer":
            return "not_sent", ("not sent: a second process wrote this rank at once, in a file of its own; its rows "
                                "would go into the first writer's rank, so it is never sent (a live session does not "
                                "stream it either)"), None
        if file.kind == "other_form":
            return "passed_over", ("passed over: the same rank's records in the other form; the plain file beside it "
                                   "is the one sent"), None
        with lock:
            gone = unreached[0] if unreached else None
        if gone is not None:
            return "not_confirmed", (f"not tried: {endpoint} took no byte of {gone.path.name} (see its line), so the "
                                     "files after it were not tried; run the command again once the server can be "
                                     "reached"), None
        try:
            result = send_one(file, endpoint, args.timeout, args.tls_ca)
        except Exception as error:  # noqa: BLE001  one file's failure is its line, never the end of the others
            return "not_confirmed", f"not confirmed: the send failed ({_words(error)})", None
        if result["unreached"]:
            with lock:
                unreached.append(file)
        return result["outcome"], result["words"], _end_note(result["end"])

    def one(file: _File) -> None:
        key, words, note = outcome_of(file)
        with lock:
            counts[key] += 1
            say(f"{file.path}: run {file.run_id}, rank {file.rank}: {words}" + (f"; {note}" if note else ""))

    if args.jobs == 1 or sum(f.kind == "send" for f in files) < 2:
        for file in files:
            one(file)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs, thread_name_prefix="tensorquill-send") as pool:
            list(pool.map(one, files))
    parts = [f"{counts['sent']} sent whole", f"{counts['already']} already sent",
             f"{counts['not_confirmed']} not confirmed"]
    if counts["not_sent"]:
        parts.append(f"{counts['not_sent']} not sent")
    if counts["passed_over"]:
        parts.append(f"{counts['passed_over']} passed over")
    say(f"{_plural(len(files), 'file')} for {endpoint}: " + ", ".join(parts))
    return 0 if counts["not_confirmed"] == 0 and counts["not_sent"] == 0 else 1
