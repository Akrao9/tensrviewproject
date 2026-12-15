"""The sender: `FlightSender`, the daemon thread that tails a rank's records file and sends it on one `DoPut` stream,
advancing the offset file only when the server acknowledges the bytes, with its timings (batches, backoff,
keep-alive) and the end message it sends at its close. Moved out of `flight.py`, which still exports every name
defined here.

Imports the other `flight_*` modules and never `flight`, which imports it. `pyarrow` is imported only inside the
functions that need it.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from . import _flight_shutdown
from .jsontext import loads as _json_loads
from .identity import BOUNDS, MAX_EXPECTED_RANKS, MalformedRecordError, _shown
from .manifest import METADATA_KEY as MANIFEST_KEY, _say, manifest_to_send
from .sink import is_gzip_records
from .flight_rows import SCHEMA_VERSION, SENDER_FIELDS, flight_schema
from .flight_file import (
    HEAD_BYTES, TAIL_BYTES, _count_of, _digest, _left_out_of, _refused_of, _source_in, _source_of, _store_of,
    _verdicts_of, _windows, first_unit_id, offset_path, read_binding, read_units, source_id_of, write_offset,
)
from .flight_endpoint import _location
from .flight_errors import (
    BatchRefused, ConnectionClosedAtOnce, KeepAliveUnanswered, LocalFileUnreadable, MALFORMED_BATCH, MalformedBatch,
    OlderServer, OverTheLimit, ProxyUnusable, RUN_ID_REFUSED, RunIdRefused, _GRPC_CODES, _close_quietly,
    _closed_at_once, _answered_nothing_error, _grpc_status_name, _older_server_reads, _scrubbed, _without_traceback, refusal_outcome,
)
from .flight_proof import VERDICTS, prove_batch, sent_schema
from .flight_proxy import (
    ADDRESS_PROXY_ENABLED_VARIABLE, ADDRESS_PROXY_VARIABLE, _address_proxy_may_take, _grpc_proxy_unusable,
    _proxy_channel_options, _say_proxy_unusable, _say_trace_with_proxy_credentials, proxy_named, proxy_unusable_words,
)
from .flight_auth import TOKEN_ENV, _read_tls_root_certs, _say_cleartext_token, served_token
from .flight_heartbeat import FIRST_BEAT_HOLD_SECONDS


KEEPALIVE_SECONDS = 15.0
KEEPALIVE_FLOOR = 1.0
CALL_END_SECONDS = 2.0
KEEPALIVE_ENV = "TENSORQUILL_KEEPALIVE_SECONDS"
KEEPALIVE_KEY = "keepalive"
KEEPALIVE_MISSED = 2
BATCH_STEPS = 50
BATCH_SECONDS = 2.0
BATCH_BYTES = 4 * 1024 * 1024
BACKOFF_BASE = 0.1
BACKOFF_CAP = 30.0
CLOSE_TIMEOUT = 5.0
ACK_DRAIN_SECONDS = 1.0
POLL_SECONDS = 0.2
END_VERSION = 1
END_VERSION_KEY = "end_version"
RANK_END_KEY = "rank_end"
CLOSED_END: dict[str, Any] = {"state": "closed", "outcome": "closed"}


def _say_line(words: Callable[[], str]) -> None:
    """One line on standard error from the sender: `words()` made and printed inside one guard, so that neither making
    the text (an error's `str()`, an index into the lines read) nor writing it ever raises into the sender's thread or
    into training. A closed or broken standard error says nothing, and a warning filter set to error changes nothing,
    since nothing here warns. With `sys.stderr` None the line goes where `print` sends any `file=None`, to
    `sys.stdout`, and with that None too nothing is said."""
    with contextlib.suppress(Exception):
        print(words(), file=sys.stderr)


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
        self.world_size = world_size
        self.manifest, left_out = manifest_to_send(manifest)
        if left_out:
            _say(f"tensorquill: {left_out}. The local file has all of it; the run streams as usual.", stacklevel=4)
        self.last_error: BaseException | None = None
        self.skipped_lines = 0
        self._left_out_acked = 0
        self.moved_fields = 0
        self._said_moved = False
        self._said_skipped = False
        self.last_stream_end: dict[str, Any] | None = None
        self.refused_batches = 0
        self.last_refused: dict[str, Any] | None = None
        self._refused_acked = 0
        self._said_cleared = False
        self._said_refused = False
        self._said_older = False
        self.verdicts: dict[str, int] = dict.fromkeys(VERDICTS, 0)
        self.last_ledger: int | None = None
        self._verdicts_acked: dict[str, int] = {}
        self._rows_acked = 0
        self._accounted = 0
        self._batch_rows: dict[int, int] = {}
        self._held: dict[int, dict[str, int]] = {}
        self._stream_no = 0
        self._answers_lock = threading.Lock()
        self.parked_calls = 0
        self._verdicts_unsaved = False
        self._said_verdicts: set[str] = set()
        self._saved: tuple[int, dict[str, Any]] | None = None
        self._source_id: str | None = None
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
        self._said_malformed = False
        self._stopped_for_good: RunIdRefused | None = None
        self._ended_unsaid = False
        self._life: dict[str, Any] | None = None
        self._location = _location(endpoint)
        self._token = token if token is not None else os.environ.get(TOKEN_ENV)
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
        self._random = random.Random()
        self._destination = {"endpoint": self._location, "run_id": run_id, "rank": rank}
        self.replayed: str | None = None
        self._binding: dict[str, Any] = {"offset": 0}
        self._store_id: str | None = None
        self._said_store = False
        self._acked = 0
        self._head = b""
        self._tail = b""
        self._pending: dict[int, dict[str, str]] = {}
        self._starts: dict[int, int] = {}
        self._pending_lock = threading.Lock()
        self._progress = False
        self._ever_answered = False
        self._attempt_outcome: str | None = None
        self._reported = False
        self._pid = os.getpid()
        self._closing = threading.Event()
        self._stop = threading.Event()
        self._connect_seconds = float(_flight_shutdown.CONNECT_SECONDS)
        self._connecting: tuple[float, float] | None = None
        self._connect_deadline: float | None = None
        self._deadline = math.inf
        self._hold = hold
        self._attempt: int | None = None
        self._named = threading.Event()
        self._await_attempt = await_attempt
        self._sends_end = bool(sends_end or end_unknown)
        self._end_unknown = bool(end_unknown)
        self._rank_end: dict[str, Any] | None = None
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
        _flight_shutdown.track(self)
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

    def _stop_sending(self) -> None:
        """No further attempts or batches. An in-flight RPC can still require cleanup."""
        self._stop.set()
        self._deadline = 0.0
        self._closing.set()

    def _expired(self) -> bool:
        return self._closing.is_set() and time.monotonic() >= self._deadline

    def exit_thread(self) -> threading.Thread | None:
        """This sender's live worker thread in the owning process, or None."""
        thread = getattr(self, "_thread", None)
        if thread is None or self._pid != os.getpid() or not thread.is_alive():
            return None
        return thread

    def stop_for_exit(self) -> None:
        """Stop further attempts and batches when process exit begins."""
        self._stop_sending()

    def exit_wait(self, now: float) -> float | None:
        """Remaining seconds for an in-flight DNS lookup and connection handshake at `now`, or None."""
        deadline = self._connect_deadline
        if deadline is None:
            return None
        return max(0.0, deadline - now)

    @property
    def answered_nothing(self) -> bool:
        """Whether this sender's stream attempts never received an answer from the server and timed out or
        failed after connecting without an HTTP/2 SETTINGS frame (distinct from connection refused or DNS
        failure, which report unreachable)."""
        if self._ever_answered or self._acked > 0:
            return False
        if self._attempt_outcome == "answered_nothing":
            return True
        return (self._attempt_outcome is None and self._deadline < math.inf
                and self.last_error is None)

    def _classify_attempt(self, error: BaseException, specialized: BaseException | None = None) -> str:
        """Classify a failed stream attempt as `"acked"`, `"refused"`, `"answered_nothing"`, or `"unreachable"`."""
        import pyarrow.flight as flight

        item = specialized if specialized is not None else error
        if self._progress or (self._life or {}).get("acks"):
            self._ever_answered = True
            self._attempt_outcome = "acked"
            return "acked"
        if isinstance(item, (ProxyUnusable, LocalFileUnreadable, ConnectionClosedAtOnce, KeepAliveUnanswered)):
            self._attempt_outcome = "refused"
            return "refused"
        if (
            isinstance(item, (BatchRefused, OlderServer, MalformedBatch, OverTheLimit, RunIdRefused))
            or isinstance(error, (flight.FlightUnauthenticatedError, flight.FlightUnauthorizedError,
                                  flight.FlightServerError))
            or not isinstance(error, (flight.FlightUnavailableError, flight.FlightTimedOutError,
                                      ConnectionRefusedError, OSError))
        ):
            self._ever_answered = True
            self._attempt_outcome = "refused"
            return "refused"
        if _answered_nothing_error(error) or isinstance(error, flight.FlightTimedOutError):
            self._attempt_outcome = "answered_nothing"
            return "answered_nothing"
        if isinstance(error, ConnectionError) and self._closing.is_set() and time.monotonic() >= self._deadline:
            self._attempt_outcome = "answered_nothing"
            return "answered_nothing"
        self._attempt_outcome = "unreachable"
        return "unreachable"

    def _note_connect(self, error: BaseException, outcome: str | None = None) -> None:
        """After a stream ended with `error`: the time the next one gives name lookup and the connection handshake. It
        starts at `_flight_shutdown.CONNECT_SECONDS` (2 s), doubles after a stream that the server never answered (no
        acknowledgement, no keep-alive answer), that ended as unreachable or timed out, and that lasted at least its
        bound (a lookup or handshake that ran out of time, not one refused at once and not an error the server sent),
        up to `CONNECT_MAX_SECONDS` (8 s: progression 2, 4, 8 s so the exit wait can still cover DNS plus handshake
        within 17 s), and goes back to the start once the server answers. A sender that is closing always gives the
        starting bound. With the bound held at 2 seconds for every attempt, a real server behind a proxy that held
        each connection's first bytes for 2.5 seconds was never reached: 17 connections in 20 seconds, nothing stored
        (measured Dec 14, 2026, macOS, pyarrow 26.0.1); with this rule the second attempt connects, and a 5 second
        delay connects on the third."""
        import pyarrow.flight as flight

        began, self._connecting = self._connecting, None
        if outcome is None:
            outcome = self._classify_attempt(error)
        if outcome == "acked":
            self._connect_seconds = float(_flight_shutdown.CONNECT_SECONDS)
        elif (began is not None and not self._closing.is_set() and time.monotonic() - began[0] >= began[1]
              and outcome in ("answered_nothing", "unreachable")
              and isinstance(error, (flight.FlightUnavailableError, flight.FlightTimedOutError))):
            self._connect_seconds = min(float(_flight_shutdown.CONNECT_MAX_SECONDS), began[1] * 2.0)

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
        closed. Up to 50 ms of the timeout (at most five percent) is reserved for the worker
        to unwind. After the deadline no new batches or retries are started. The process exit hook
        gives outstanding calls one final bounded wait shared by all senders.

        In a forked child (a `DataLoader` worker, a `multiprocessing` process) this does
        nothing and returns False: a fork copies this object but not its thread, and the
        process that called `init` is the one that streams the file."""
        if os.getpid() != self._pid:
            return False
        if self._over is not None:
            return False
        if end is not None:
            self.rank_end = end
        cleanup = min(0.05, max(0.0, timeout) * 0.05)
        self._deadline = min(self._deadline, time.monotonic() + timeout - cleanup)
        self._closing.set()
        self._thread.join(timeout)
        self._stop_sending()
        if self._stopped_for_good is not None or self._ended_unsaid:
            return False
        try:
            shorter = self.path.stat().st_size < self._acked
        except OSError:
            shorter = False
        if shorter:
            _say_line(lambda: (
                f"tensorquill: {self.path} is shorter than the {self._acked} bytes {self.endpoint} confirmed (cut or "
                "replaced since they were sent), so whether it has all of the file is not known."
            ))
            return False
        left = self.unacked_bytes()
        if left is None:
            _say_line(lambda: (
                f"tensorquill: {self.path} cannot be read, so whether {self.endpoint} has all of it is not "
                f"known ({self.last_error or 'the file is missing'})."
            ))
            return False
        if left:
            reason = f" ({self.last_error})" if self.last_error is not None else ""
            through = self._through_proxy() if self.last_error is not None else ""
            _say_line(lambda: (
                f"tensorquill: {left} bytes of {self.path} were not confirmed by "
                f"{self.endpoint}{reason}. The local file is complete; streaming resumes from "
                f"{self.offset_path.name} the next time this run ID streams.{through}"
            ))
        left_out = self._left_out_acked
        if left_out:
            lines = "1 line" if left_out == 1 else f"{left_out} lines"
            _say_line(lambda: (
                f"tensorquill: {lines} of run {self.run_id} in {self.path} {'was' if left_out == 1 else 'were'} "
                f"not sent to {self.endpoint}, which does not have {'it' if left_out == 1 else 'them'}: "
                f"{'its' if left_out == 1 else 'their'} identity fields cannot be sent (said when the sender skipped "
                f"{'it' if left_out == 1 else 'the first'}). The local file keeps "
                f"{'it' if left_out == 1 else 'them'} as written; sender.left_out_lines counts them."
            ))
        refused = self._refused_acked
        if refused and not self.refused_batches:
            _say_line(lambda: (
                f"tensorquill: {refused} batch(es) of {self.path} {'was' if refused == 1 else 'were'} refused for good by "
                f"{self.endpoint} when an earlier send of this file reached it, and the server does not hold those "
                "steps; the local file has them. sender.refused_in_file counts them."
            ))
        unproven = {kind: n for kind, n in self._verdicts_acked.items() if n}
        if unproven and not self._said_verdicts:
            counts = ", ".join(f"{n} {kind}" for kind, n in unproven.items())
            _say_line(lambda: (
                f"tensorquill: when an earlier send of {self.path} reached {self.endpoint}, it answered {counts} for "
                "records of the file: the store does not hold them as this file has them, or cannot show it does. The "
                "local file has them; sender.verdicts_in_file counts them."
            ))
        unaccounted = self._rows_acked - self._accounted
        if unaccounted > 0:
            records = "1 record" if unaccounted == 1 else f"{unaccounted} records"
            _say_line(lambda: (
                f"tensorquill: {self.endpoint} acknowledged {records} without saying what it did with them (of "
                f"{self._rows_acked} acknowledged records of {self.path}; its answers carried no verdicts, or counts "
                "that cannot be read), so the file is not known to be whole there. The local file has them."
            ))
        elif unaccounted < 0:
            _say_line(lambda: (
                f"tensorquill: {self.endpoint}'s verdicts count {self._accounted} records where {self._rows_acked} "
                f"were acknowledged of {self.path}, so the file is not known to be whole there. The local file has "
                "them."
            ))
        return left == 0 and left_out == 0 and refused == 0 and not unproven and unaccounted == 0

    def _end_unsaid(self) -> None:
        """End this sender, a close under way included, with no line of its own: the deadline is now, so its thread
        stops at its next look at the clock, and `close()` returns False without saying what was not confirmed. A
        thread inside `do_put` looks at the clock only when gRPC gives up on the connection: about 19 s against a
        listener that takes the connection and never answers (measured Dec 10, 2026 on macOS with pyarrow 26.0.1), at
        once when that listener is closed; it says nothing then either. For a caller that says itself why the send
        ended (`send.send_one` when its `stop` is set)."""
        self._ended_unsaid = True
        self._stop_sending()

    def _run(self) -> None:
        deadline = time.monotonic() + FIRST_BEAT_HOLD_SECONDS + 1.0
        while (
            ((self._hold is not None and not self._hold.is_set())
             or (self._await_attempt and not self._named.is_set()))
            and not self._closing.is_set() and time.monotonic() < deadline
        ):
            (self._hold if self._hold is not None and not self._hold.is_set() else self._named).wait(0.05)
        ceiling = self._backoff_base
        retried_on_close = False
        while not self._expired():
            was_closing = self._closing.is_set()
            refused = self.refused_batches
            try:
                self._stream()
                return
            except BaseException as error:  # noqa: BLE001  the stream must never raise into training
                found: BaseException = _scrubbed(_without_traceback(error), self._token)
                if isinstance(found, ProxyUnusable):
                    self._note_connect(error, self._classify_attempt(error, found))
                    self.last_error = self._stopped_for_good = found
                    _say_proxy_unusable(getattr(found, "variable", "the proxy variable"))
                    return
                if self.refused_batches != refused and self.last_refused is not None:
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
                closed = (self._closed(error) if older is None and malformed is None and refused_run is None
                          and self.refused_batches == refused else None)
                specialized = older or malformed or refused_run or closed or found
                self._note_connect(error, self._classify_attempt(error, specialized))
                if (older or malformed or refused_run) is not None or not (
                        self._closing.is_set() and time.monotonic() >= self._deadline):
                    self.last_error = specialized
                self._note_stream_end(error)
                if refused_run is not None:
                    self._stopped_for_good = refused_run
                    _say_line(lambda: (
                        f"tensorquill: {refused_run}. This sender stops and sends nothing more; {self.path} "
                        "keeps every line. Training continues; said once."
                    ))
                    return
            if self._progress:
                self._progress = False
                ceiling = self._backoff_base
                self._reported = False
            elif isinstance(self.last_error, OlderServer):
                self._reported = True
                if not self._said_older:
                    self._said_older = True
                    _say_line(lambda: f"tensorquill: {self.last_error}. Training continues; said once.")
            elif isinstance(self.last_error, MalformedBatch):
                if not self._said_malformed and not self._closing.is_set():
                    self._said_malformed = True
                    _say_line(lambda: (
                        f"tensorquill: {self.last_error}. It is sent again from byte {self.last_error.start} "
                        f"at the backoff, and {self.path} stays complete. If this repeats, this tensorquill is "
                        "encoding a record batch the server cannot read: please report it. Training "
                        "continues; said once."
                    ))
            elif not self._reported and not self._closing.is_set():
                self._reported = True
                if isinstance(self.last_error, LocalFileUnreadable):
                    message = (f"tensorquill: {self.last_error}, so nothing more of it can be streamed to "
                               f"{self.endpoint}. Training continues; the sender tries the file again later.")
                else:
                    message = (f"tensorquill: streaming to {self.endpoint} is failing ({self.last_error}). Training "
                               f"continues and {self.path} stays complete; the sender keeps retrying.")
                    message += self._through_proxy()
                _say_line(lambda: message)
            if self._closing.is_set():
                if time.monotonic() >= self._deadline or isinstance(self.last_error, LocalFileUnreadable):
                    return
                if not was_closing and not retried_on_close:
                    retried_on_close = True
                    ceiling = self._backoff_base
                    continue
                delay, ceiling = self._backoff(ceiling)
                remaining = self._deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._stop.wait(min(delay, remaining))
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
        used only once the server has named its store and it is the one the offset was saved for (`_bound`), so
        the address is not checked. Raises `LocalFileUnreadable` when the file cannot be read."""
        binding = read_binding(self.offset_path)
        self._binding = binding
        offset = binding["offset"]
        try:
            head, tail = _windows(self.path, 0)
            reason = None
            if offset and any(binding.get(key) != self._destination[key] for key in ("run_id", "rank")):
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
        server named in its first ack (`store_id`; None when the ack names none, which is not the same store), or
        None."""
        saved = _store_of(self._binding)
        if saved is None:
            return "the offset was saved before the server named its store"
        if saved != store_id:
            return "the server's store is not the one the offset was saved for"
        return None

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
            _say_line(lambda: (
                f"tensorquill: {reason}{which}, so {self.path} is sent to {self.endpoint} again from its start, "
                f"once. The server keeps each step once; training is not affected."
            ))

    def _say_cleared(self, reason: str) -> None:
        """Once per sender: the file goes again from its first byte (`reason`) while its offset file counted batches
        refused for good (`refused_in_file`), so that count starts again from 0 with what this server takes."""
        self._say_verdicts_dropped(reason)
        refused = _refused_of(self._binding)
        if not refused or self._said_cleared:
            return
        self._said_cleared = True
        _say_line(lambda: (
            f"tensorquill: {reason}, so {self.path} is sent from its first byte, and the {refused} batch(es) "
            f"refused for good where its offset was saved are sent to {self.endpoint} again: "
            "sender.refused_in_file counts only what this one refuses."
        ))

    def _say_verdicts_dropped(self, reason: str) -> None:
        """Once per sender: the file goes again from its first byte (`reason`) while its offset file kept verdicts
        other than stored or replayed (`verdicts_in_file`), which are dropped: the counts start again from what this
        server answers. Never raises."""
        dropped = _verdicts_of(self._binding)
        if not dropped or getattr(self, "_said_verdicts_dropped", False):
            return
        self._said_verdicts_dropped = True

        def words() -> str:
            counts = ", ".join(f"{n} {kind}" for kind, n in dropped.items())
            return (f"tensorquill: {reason}, so {self.path} is sent from its first byte, and the verdicts its offset "
                    f"file kept from the earlier send ({counts}) are dropped: sender.verdicts_in_file counts only what "
                    f"{self.endpoint} answers now.")

        _say_line(words)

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
                self._batch_rows.pop(done, None)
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
        self._progress = True
        if not self._said_refused:
            self._said_refused = True
            _say_line(lambda: (
                f"tensorquill: {self.endpoint} refused bytes {start} to {end} of {self.path} for good"
                f"{f' (column {column!r})' if isinstance(column, str) else ''}, so those steps are not stored "
                f"and are not sent again; the stream goes on from byte {end}. The local file has them. "
                "Said once; sender.refused_batches counts them."
            ))

    def _say_moved(self, moved: list[tuple[int, str]]) -> None:
        """Count fields sent in `extra_json` because their column cannot hold the value, and say the
        first once per sender. Never raises."""
        self.moved_fields += len(moved)
        if self._said_moved:
            return
        self._said_moved = True
        step, key = moved[0]
        _say_line(lambda: (
            f"tensorquill: step {step}'s {key!r} cannot be held by its column in the stream to {self.endpoint} "
            f"(a number out of range, or text Arrow cannot encode), so it is sent in extra_json with the rest of "
            f"the step, and the server reads it as absent. {self.path} has it as written. Said once; "
            "sender.moved_fields counts them."
        ))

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

        def words() -> str:
            index, field, value = refused[0]
            line_index = places[index]
            offset = start + sum(len(line) + 1 for line in lines[:line_index])
            where = f"byte {offset}"
            if is_gzip_records(self.path):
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
            return (
                f"tensorquill: the line at {where} of {self.path}{shown_step} is not sent to {self.endpoint}: "
                f"its {field} is {found}, and {why}. The lines after it are sent, and the file keeps it as written. "
                "Said once; sender.skipped_lines counts such lines."
            )

        _say_line(words)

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
            self._starts[end] = start
        return start

    def _ack(self, offset: int, store_id: str | None = None, counts: Mapping[str, int] | None = None) -> None:
        """Take the server's ack of `offset`, which names `store_id` when the server names its store, and the verdict
        `counts` it carries (`_counts_of`). An ack naming another store than this stream's first ack did ends the
        stream: its offset is not this store's to confirm. The counts are taken when the offset is acknowledged now or
        was before; counts with an offset this sender does not take (yet) are held by it, and taken once it is."""
        if self._take_offset(offset, store_id, counts):
            return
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
                return False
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
            _say_line(lambda: (
                f"tensorquill: {self.endpoint} {what}. The stream goes on, the local file keeps every line, and "
                "close() returns False. Said once; sender.verdicts counts them."
            ))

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
        _say_line(lambda: (
            f"tensorquill: {self.endpoint} answered none of the last {KEEPALIVE_MISSED} keep-alives on the quiet "
            f"stream of {self.path} ({self._keepalive:g} s apart), so the stream is taken as dead (a proxy "
            "between may have cut it) and opened again from the confirmed offset. Training continues; said once."
        ))

    def _source_at_start(self, start: int) -> str | None:
        """The source ID of a stream that starts at `start`: None at 0 (the first batch's bytes give it); else from
        the identity window `_resume` read when it holds the first unit (so it agrees with the offset file's `head`
        digest, taken over the same bytes), else the one the offset file keeps, else read from the file."""
        if start == 0:
            return None
        found = _source_in(self._head, is_gzip_records(self.path))
        return found or _source_of(self._binding) or source_id_of(self.path)

    def _stream(self) -> None:
        """Bound DNS and the initial gRPC handshake separately. DoPut can block before returning a
        writer, then allocate Arrow's schema while unwinding. A closing retry also has an RPC deadline.
        A live stream can run for the entire training job, so only its connection setup is bounded.
        """
        import pyarrow as pa
        import pyarrow.flight as flight

        unusable = _grpc_proxy_unusable(self._location)
        if unusable is not None:
            refused = ProxyUnusable(proxy_unusable_words(unusable))
            refused.variable = unusable
            raise refused
        life: dict[str, Any] = {"opened": None, "start": 0, "sent": 0, "batches": 0, "arrow_bytes": 0, "acks": 0}
        with self._answers_lock:
            self._stream_no += 1
            number = self._stream_no
            self._acked = 0
            self._left_out_acked = 0
            self._refused_acked = 0
            self._verdicts_acked = {}
            self._rows_acked = self._accounted = 0
            self._batch_rows = {}
            self._held = {}
            self._verdicts_unsaved = False
            self._saved = None
            self._source_id = None
        self._life = life
        saved = self._resume()
        probing = saved > 0
        if self.replayed is not None:
            self._say_cleared(self.replayed)
        left_out = 0
        self._store_id = None
        sent = 0
        if self._expired():
            return
        schema = flight_schema()
        if self._expired():
            return
        wire = sent_schema()
        if self._from_serve:
            self._token = served_token(self._location)
        headers = [(b"authorization", f"Bearer {self._token}".encode())] if self._token else []
        bound = float(_flight_shutdown.CONNECT_SECONDS) if self._closing.is_set() else self._connect_seconds
        connect_ms = int(bound * 1000)
        client_kwargs: dict[str, Any] = {
            "generic_options": [("grpc.keepalive_time_ms", 30_000), ("grpc.keepalive_timeout_ms", 10_000),
                                ("grpc.dns_ares_query_timeout", connect_ms),
                                ("grpc.min_reconnect_backoff_ms", connect_ms),
                                *_proxy_channel_options(self._location)],
        }
        if self._tls_root_certs is not None:
            client_kwargs["tls_root_certs"] = self._tls_root_certs
        _say_trace_with_proxy_credentials(self._location)
        started = time.monotonic()
        self._connecting = (started, bound)
        self._connect_deadline = started + 2.0 * bound
        client: Any = None
        handed = False
        try:
            if self._expired():
                return
            client = flight.FlightClient(self._location, **client_kwargs)
            if self._expired():
                return
            descriptor = flight.FlightDescriptor.for_path("runs", self.run_id, f"rank={self.rank}")
            if self._expired():
                return
            timeout = max(0.0, self._deadline - time.monotonic()) if self._closing.is_set() else None
            options = flight.FlightCallOptions(headers=headers, timeout=timeout)
            if self._expired():
                return
            writer, reader = client.do_put(descriptor, wire, options)
            self._connect_deadline = None
            life["opened"] = time.monotonic()
            failure: list[BaseException] = []
            ended = threading.Event()
            answered = threading.Event()
            decided = threading.Event()
            named: list[str | None] = []
            chose: list[bool] = []

            def read_acks() -> None:
                try:
                    while not self._expired():
                        buffer = reader.read()
                        if buffer is None:
                            return
                        with self._answers_lock:
                            if number != self._stream_no or self._expired():
                                return
                            if not take(buffer):
                                return
                except BaseException as error:  # noqa: BLE001
                    failure.append(error)
                    life["ack_error"] = self._brief(error)
                finally:
                    ended.set()

            def take(buffer: Any) -> bool:
                """One answer of this stream, taken under `_answers_lock`; False when the reader is to stop."""
                life["acks"] += 1
                self._ever_answered = True
                self._attempt_outcome = "acked"
                life["answered_at"] = time.monotonic()
                document = _json_loads(buffer.to_pybytes())
                if isinstance(document, dict) and KEEPALIVE_KEY in document and "end_byte_offset" not in document:
                    self._ack(0, _store_of(document))
                    return True
                offset, store_id = int(document["end_byte_offset"]), _store_of(document)
                counts = self._counts_of(document)
                if probing and not answered.is_set():
                    named.append(store_id)
                    answered.set()
                    decided.wait()
                    if not chose:
                        return False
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
            if self._expired():
                handed = True
                self._end_call(writer, client, life, False)
                return
            _flight_shutdown.start_helper(acks)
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
                    "start_byte_offset": start if start is not None and not asking else end,
                    **({"world_size": self.world_size} if self.world_size else {}),
                    **({"sender_attempt": self._attempt} if self._attempt is not None else {}),
                    **({MANIFEST_KEY: self.manifest} if first_batch and self.manifest and not asking else {}),
                    **({END_VERSION_KEY: END_VERSION} if self._sends_end else {}),
                    **({RANK_END_KEY: dict(ending)} if ending is not None else {}),
                    **({"source_id": self._source_id, "skipped": skipped or []}
                       if (start is not None and not asking) or self._source_id is not None else {}),
                    **({KEEPALIVE_KEY: keepalive} if keepalive is not None else {}),
                }
                first_batch = first_batch and asking
                return json.dumps(metadata).encode()

            def write(metadata: bytes, batch: Any = None) -> None:
                """Check the deadline again after Arrow allocations, which can outlast close()."""
                if self._expired():
                    raise TimeoutError("Flight sender closed before preparing a batch")
                if batch is None:
                    batch = pa.RecordBatch.from_pylist([], schema=wire)
                    if self._expired():
                        raise TimeoutError("Flight sender closed while preparing a batch")
                buffer = pa.py_buffer(metadata)
                if self._expired():
                    raise TimeoutError("Flight sender closed before writing a batch")
                writer.write_with_metadata(batch, buffer)

            try:
                if probing:
                    self._source_id = self._source_at_start(saved)
                    try:
                        write(metadata_for(0, [], asking=True))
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
                opened_at = asked_since = time.monotonic()
                keepalives = unanswered = 0
                asked_at: int | None = None
                while not ended.is_set() and not self._expired():
                    closing = self._closing.is_set()
                    units, end, raw = read_units(self.path, sent, self._batch_steps, self._batch_bytes)
                    if self._expired():
                        break
                    lines = [line for unit in units for line in unit.lines]
                    now = time.monotonic()
                    if units and waiting_since is None:
                        waiting_since = now
                    full = (len(lines) >= self._batch_steps
                            or sum(len(line) + 1 for line in lines) >= self._batch_bytes)
                    if units and (full or closing or now - waiting_since >= self._batch_seconds):
                        if self._expired():
                            break
                        proof = prove_batch(units, self.run_id, schema)
                        if self._expired():
                            break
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
                        write(metadata, proof.batch)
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
                        write(metadata_for(0, [], asking=True, keepalive=keepalives))
                        self.keepalives_sent += 1
                        life["keepalives"] = keepalives
                        asked_since = time.monotonic()
                        continue
                    ended.wait(self._poll_seconds) if closing else self._closing.wait(self._poll_seconds)
                if (not self._expired() and not ended.is_set() and self._sends_end
                        and not (self._end_unknown and self._rank_end is None)):
                    ending = self._rank_end if self._rank_end is not None else CLOSED_END
                    write(metadata_for(sent, [], ending=ending))
                    life["end_sent"] = True
                if not self._expired() and not ended.is_set():
                    life["done_writing"] = True
                    writer.done_writing()
                    while not ended.wait(min(self._poll_seconds, max(0.0, self._deadline - time.monotonic()))):
                        if time.monotonic() >= self._deadline:
                            break
                        if (not life.get("end_sent") and self._acked >= sent and self._rows_acked == self._accounted
                                and not self._held and not self._batch_rows):
                            break
            except BaseException:
                handed = True
                if self._end_call(writer, client, life, bool(life.get("done_writing")))[0]:
                    ended.wait(ACK_DRAIN_SECONDS)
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
            self._connect_deadline = None
            if not handed and client is not None:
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
                if not wrote_done and not self._expired():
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

        _flight_shutdown.start_helper(threading.Thread(target=end, name="tensorquill-flight-closer", daemon=True))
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
