"""The sender's errors, and the server's refusals as the sender reads them.

The exceptions a sender or a heartbeat raises or keeps (`BatchRefused`, `OlderServer`, `KeepAliveUnanswered`,
`OverTheLimit`, `MalformedBatch`, `RunIdRefused`, `ProxyUnusable`, `LocalFileUnreadable`,
`ConnectionClosedAtOnce`); the server's words each is told by (`MALFORMED_BATCH`, `RUN_ID_REFUSED`,
`_older_server_reads`, `_closed_at_once`); what a message that refuses a batch confirms (`refusal_outcome`); the
gRPC status a Flight error stands for (`_grpc_status_name`); and how a kept error is held (`_without_traceback`,
`_scrubbed`) and a client let go (`_close_quietly`). Moved out of `flight.py`, which still exports every name
defined here.

Imports `flight_rows` (for `SCHEMA_VERSION`) and no other module of the sender; no optional package.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from .flight_rows import SCHEMA_VERSION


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


class OverTheLimit(ConnectionError):
    """A sender whose rank or world size the server refuses (over `MAX_EXPECTED_RANKS`, the server's
    `watchdog::MAX_RANKS`): its `last_error` from the start. It opens no connection and starts no
    thread, and `close()` returns False at once (wave AR, lane AR-7)."""


class MalformedBatch(ConnectionError):
    """The server ended the stream because it could not decode a record batch this sender sent
    (`INVALID_ARGUMENT` with `MALFORMED_BATCH`: Arrow's reader refused the batch). The sender's `last_error`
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
