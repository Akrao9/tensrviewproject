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
import ipaddress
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

# The sender's code is divided by what it holds into the modules below (Dec 6, 2026). They import one another in
# one direction, rows, the file, the endpoint and the errors first and the sender last, and never this module. Every
# name they define is imported here, and the imports above are kept as they were, so `from tensorquill.flight import`
# and `flight.<name>` read every name this module held before. A patch of a module's name reaches only the code of
# that module: a test patches a name in the module whose code reads it.
from .flight_rows import (
    SCHEMA_VERSION, ROW_VERSION, _NON_FINITE, _float, _int, _str, _bool, _list, _map, _json, _ordered_json, _FIELDS,
    _KEY_COLUMNS, _ALWAYS, _SCALAR_KEYS, _COLUMNS, LAYER_FIELDS, MOE_FIELDS, _STRUCT_MAPS, _HIST_KEYS, _INT64,
    flight_schema, record_to_row, _seq, _row, _past_float, _scalars, _SPLIT, _NULL_REFUSED, _UNHELD, _split, _fits,
    _encodable, _int64, _structs, _float32_exact, _number, _whole64, _histogram_held, _split_probe, records_to_batch,
    rows_batch, _plain, row_to_record, COLUMNS_NOT_READ, JSON_OBJECT_COLUMNS, ColumnsNotRead, _text_back, _json_kind,
    _structs_back, _probe_back, _MAP_COLUMNS, SENDER_FIELDS, _SCALAR_FIELDS, _sender_fields, _KEY_DEFAULTS, _unheld_key,
    rows_to_send,
)
from .flight_file import (
    offset_path, OFFSET_VERSION, HEAD_BYTES, LINE_BYTES_CAP, TAIL_BYTES, _digest, _windows, file_identity, read_binding,
    _store_of, _left_out_of, _refused_of, _verdicts_of, _count_of, _source_of, read_offset, write_offset, read_lines,
    read_batch, Unit, read_units, unit_places, record_sha256, first_unit_id, source_id_of, _source_in,
    _read_plain_lines, parse_lines,
)
from .flight_endpoint import _location, _host_and_port, _is_loopback, _ipv4
from .flight_errors import (
    refusal_outcome, BatchRefused, OlderServer, KeepAliveUnanswered, OverTheLimit, MalformedBatch, MALFORMED_BATCH,
    _REFUSED_VERSION, _older_server_reads, RUN_ID_REFUSED, RunIdRefused, ProxyUnusable, LocalFileUnreadable,
    ConnectionClosedAtOnce, _CLOSED_AT_ONCE_WORDS, _closed_at_once, _GRPC_CODES, _FLIGHT_ERRORS, _grpc_status_name,
    _without_traceback, _scrubbed, _close_quietly,
)
from .flight_proof import PROOF_COLUMNS, VERDICTS, NOT_PROVEN, sent_schema, BatchProof, prove_batch
from .flight_proxy import (
    _SCHEME_CHARS, _QUERY_CHARS, _ASCII_BLANKS, PROXY_VARIABLES, ADDRESS_PROXY_VARIABLE, ADDRESS_PROXY_ENABLED_VARIABLE,
    _ProxyValue, _grpc_uri, _percent_decoded, _grpc_proxy_variable, _grpc_refuses_proxy, _PLAIN_HOST, _plain_host,
    _decoded_twice, _grpc_proxy_unusable, _urllib_proxy_unusable, proxy_unusable_words, _SAID_UNUSABLE,
    _say_proxy_unusable, _socket_address, _proxy_channel_options, _simple_atoi, _as_address, _address_included,
    proxy_named, _address_proxy_may_take, _SAID_TRACE, _proxy_with_credentials, _say_trace_with_proxy_credentials,
)
from .flight_auth import (
    TOKEN_ENV, TLS_CA_ENV, SERVE_TOKEN_FOLDER, SERVE_TOKEN_FILE, HANDS_OVER_TOKENS, _SAID_TOKEN_FILES, serve_token_path,
    private_folder, _say_token_file, served_token, _SAID_CLEARTEXT, _say_cleartext_token, _read_tls_root_certs,
)
from .flight_heartbeat import (
    HEARTBEAT_SECONDS, LAST_BEAT_SECONDS, FIRST_BEAT_HOLD_SECONDS, STACK_SECONDS, STACK_FRAMES, STACK_OTHER_FRAMES,
    STACK_THREADS, _PACKAGE, thread_stacks, Heartbeat,
)
from .flight_sender import (
    KEEPALIVE_SECONDS, KEEPALIVE_FLOOR, CALL_END_SECONDS, KEEPALIVE_ENV, KEEPALIVE_KEY, KEEPALIVE_MISSED, BATCH_STEPS,
    BATCH_SECONDS, BATCH_BYTES, BACKOFF_BASE, BACKOFF_CAP, CLOSE_TIMEOUT, ACK_DRAIN_SECONDS, POLL_SECONDS, END_VERSION,
    END_VERSION_KEY, RANK_END_KEY, CLOSED_END, keepalive_seconds_from_env, _keepalive_floor, FlightSender,
    _over_the_servers_limits,
)


ENDPOINT_ENV = "TENSORQUILL_ENDPOINT"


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
