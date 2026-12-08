"""The run manifest: a run's project, name and setup, in one small file.

A run is still identified by its run ID, and every file and folder is still keyed by it. The
manifest adds the labels a person lists and compares runs by:

- beside local files it is `<run_id>.run.json`, next to `<run_id>.rank<N>.jsonl`, written by
  rank 0 at `tensorquill.init` (not by a second writer of rank 0, whose file another session holds);
- in a server's store it is `runs/<run_id>/run.json`, written by the server from the copy that
  rides on rank 0's first batch of each stream (`flight.py`).

Rank 0's numerical settings are in the manifest; each rank above 0 writes its own beside its
records, `<run_id>.rank<N>.settings.json` (`write_rank_settings`, local only).

A run recorded before the manifest existed has none. It reads as project `uncategorized` with
its run ID as its name (`run_block`).

This module imports nothing else of the package, so `capture`, `evidence`, `runs` and
`compare` can all use it.
"""

from __future__ import annotations

import hashlib
import json

from .jsontext import loads as _json_loads
import math
import os
import re
import secrets
import sys
import threading
import unicodedata
import warnings
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_PROJECT = "uncategorized"  # W&B's default project
PROJECT_ENV = "TENSORQUILL_PROJECT"
NAME_ENV = "TENSORQUILL_RUN_NAME"
# W&B's rule for a project name (`wandb/sdk/lib/...`: at most 128 characters, none of these),
# applied because the name becomes part of a path in listings.
PROJECT_MAX_LENGTH = 128
PROJECT_FORBIDDEN = "/\\#?%:"
# A run ID names the files of a run beside its records (`<run_id>.rank<N>.jsonl`, `<run_id>.run.json`),
# so it may hold no path separator, no drive mark (`C:x` is a path of its own on Windows) and no
# control character, and may not be `.` or `..` (BUG-06: `../../escaped` wrote outside the output
# folder, `sweep1/trial2` into a subfolder whose manifest landed in a doubled one). Narrower than the
# server's rule for the folder it makes of the ID (`possible_run_id` in `server/src/read.rs`: letters,
# digits, `-`, `_` and `.` only, at most 255 bytes): an ID such as `exp 1` stays in the folder and is still
# taken here. Its length is bounded too, more tightly than the server's 255 bytes (`RUN_ID_MAX_BYTES`).
RUN_ID_FORBIDDEN = "/\\:"
# The most bytes (UTF-8) a run ID may hold, so that every file name the SDK builds from it fits in 255
# bytes, the most a file name may hold on Linux's and macOS's file systems (before Dec 4, 2026 a run ID of
# 240 bytes started a run whose manifest, beat file and end marker could not be written, and one of 250
# raised `OSError: File name too long` out of `init`). The longest such name is a scratch file beside a
# second writer's records (`<id>.rank<N>.<pid>.jsonl`), with the rank, the pid and the thread at their
# widest: a rank to 2**31 - 1 (`identity.BOUNDS`, 10 digits; the server takes fewer), a pid to 2**31 - 1
# (10 digits; Linux's is at most 7), a thread ident to 2**64 - 1 (20 digits). Beside the ID:
#   `.rank<N>.<pid>` 5 + 10 + 1 + 10 = 26 bytes, the stem's part, then the longest of
#   - the compact copy a `Trigger(compact_window=...)` writes of the compact file `watch(compact_window=...)`
#     wrote (`compact.compact_path` of `<stem>.evidence.compact.json`, a name kept so that no state file
#     is renamed: `trigger.state_path_handed`), `<stem>.evidence.compact.compact.json`, and its
#     scratch file (`token_scratch_path`), `.<pid>.<12 hex>.tmp` after it: 30 + 1 + 10 + 1 + 12 + 4 = 58,
#     so 84 in all;
#   - the beat file's, the stop notice's or the offset file's scratch (`thread_scratch_path`),
#     `.<stem>.beat.json.<pid>.<thread>.tmp`: 1 + 10 + 1 + 10 + 1 + 20 + 4 = 47, so 73;
#   - the settings' and the end marker's (`process_scratch_path`), `.<stem>.settings.json.<pid>.tmp`:
#     1 + 14 + 1 + 10 + 4 = 30, so 56;
#   - the gzip records file, `<stem>.jsonl.gz`: 9; the run manifest's scratch, `.<id>.run.json.<pid>.tmp`: 25
#     in all; the all-ranks view's, `<id>.all-ranks.evidence.compact.compact.json` and its scratch: 68.
# So 255 - 84 = 171. `tests/test_run_id_length.py` builds each of these names through the functions that
# name the files and their scratch files, and holds this sum.
RUN_ID_MAX_BYTES = 171


# --- Scratch files ---------------------------------------------------------------------------------
#
# A file beside a run's records is replaced by writing a scratch file beside it and renaming that over
# it. The scratch names are the longest names made of a run ID (`RUN_ID_MAX_BYTES`), so every writer
# builds its scratch name through one of these, and the test of the bound calls them too. `pid`,
# `thread` and `token` default to this process's, this thread's and a fresh random one.


# Folders this process writes for one user alone (`init`'s fall back folder, `sink.fallback_folder`): a file
# written there beside the records (the run manifest, a rank's settings, the end marker, the stop notice, the
# beat file) is made 0600 whatever the umask (`keep_private`). Compared by the folder's path as written,
# since those files are named beside the records file's own path.
_private_folders: set[str] = set()


def mark_private(folder: Path) -> None:
    """Files written beside the records in `folder` from now on are 0600 (`keep_private`)."""
    _private_folders.add(str(folder))


def keep_private(path: Path) -> None:
    """`path` (a scratch file about to be renamed into place) made 0600 when its folder is one `mark_private`
    named; nothing otherwise. Never raises."""
    if not _private_folders:
        return
    try:
        if str(Path(path).parent) in _private_folders:
            os.chmod(path, 0o600)
    except Exception:  # noqa: BLE001  the folder itself is 0700: a mode left as the umask gave is no failure
        pass


def process_scratch_path(path: Path, pid: int | None = None) -> Path:
    """`.<name>.<pid>.tmp` beside `path`: for a file one thread of a process writes (the run manifest,
    a rank's settings, the end marker)."""
    return path.with_name(f".{path.name}.{os.getpid() if pid is None else pid}.tmp")


def thread_scratch_path(path: Path, pid: int | None = None, thread: int | None = None) -> Path:
    """`.<name>.<pid>.<thread>.tmp` beside `path`: for a file several threads of a process may write
    (the stop notice and the beat file, `sink._write_beside`; the offset file, `flight.write_offset`)."""
    thread = threading.get_ident() if thread is None else thread
    return path.with_name(f".{path.name}.{os.getpid() if pid is None else pid}.{thread}.tmp")


def token_scratch_path(path: Path, pid: int | None = None, token: str | None = None) -> Path:
    """`<name>.<pid>.<12 hex digits>.tmp` beside `path`: for a file two writers in one process may
    write at once (`evidence.replace_atomically`: an evidence file, its compact form, a trigger's state)."""
    token = secrets.token_hex(6) if token is None else token
    return path.with_name(f"{path.name}.{os.getpid() if pid is None else pid}.{token}.tmp")
MANIFEST_SUFFIX = ".run.json"  # local: <run_id>.run.json
STORE_MANIFEST = "run.json"  # a server's store: runs/<run_id>/run.json
METADATA_KEY = "run_manifest"  # the key in a Flight batch's app_metadata
# The largest manifest sent on a stream, as JSON text. The server stores none over 64 KiB
# (`MANIFEST_MAX_BYTES` in `server/src/ingest.rs`); this is below it, since the two write
# numbers a little differently.
MANIFEST_SEND_BYTES = 60_000
# A rank's records file, `<run_id>.rank<N>.jsonl`, or a second writer's of the same rank,
# `<run_id>.rank<N>.<pid>.jsonl` (`sink.JsonlSink`, lane AQ-2): read from the right, ASCII digits
# only, as `sink.records_file_parts` reads it (lane AR-6). The run ID may hold dots. Either form: the
# gzip one ends in `.jsonl.gz` (lane GZ).
_RANK_FILE = re.compile(r"^(?P<run_id>.+)\.rank[0-9]+(?:\.[0-9]+)?\.jsonl(?:\.gz)?$")


# The frame that called `tensorquill.init`, on this thread, while that call runs (`at_the_caller`), or
# None. Every warning `init` gives points there (lane AR-7): `init` runs under `torch.compiler.disable`,
# whose wrapper adds frames that a fixed `stacklevel` cannot count on every PyTorch version.
_caller = threading.local()


def at_the_caller(function: Any) -> Any:
    """`function` (`capture.init`), made to keep the frame that called it while it runs, for
    `_pointing`: the first frame above it that is not in PyTorch's own folder, so the wrapper of
    `torch.compiler.disable` around it, however many frames that is, is passed over. Kept per thread,
    and put back as it was when the call ends, so a warning given after `init` points where it did."""
    import functools

    @functools.wraps(function)
    def kept(*args: Any, **kwargs: Any) -> Any:
        before = getattr(_caller, "frame", None)
        frame = None
        try:
            frame = sys._getframe(1)
            torch = sys.modules.get("torch")
            folder = os.path.dirname(getattr(torch, "__file__", None) or "") if torch is not None else ""
            while folder and frame is not None and frame.f_code.co_filename.startswith(folder + os.sep):
                frame = frame.f_back
        except Exception:  # noqa: BLE001  a frame not found leaves each warning's own stacklevel
            frame = None
        _caller.frame = frame
        try:
            return function(*args, **kwargs)
        finally:
            _caller.frame = before
            del frame

    return kept


def _pointing(stacklevel: int) -> int:
    """The `stacklevel` for `warnings.warn`, called by the function that calls this one: one that
    names the caller of `tensorquill.init` while that call runs on this thread (`at_the_caller`),
    else `stacklevel`. Never raises."""
    try:
        target = getattr(_caller, "frame", None)
        if target is None:
            return stacklevel
        frame, level = sys._getframe(1), 1
        while frame is not None:
            if frame is target:
                return level
            frame, level = frame.f_back, level + 1
    except Exception:  # noqa: BLE001
        pass
    return stacklevel


def _say(message: str, stacklevel: int = 2) -> None:
    """`warnings.warn(message, RuntimeWarning)`, which never raises (lane Y6, XC3). Under
    `python -W error` (or a filter that makes a RuntimeWarning an error) the message is logged
    on the `tensorquill` logger instead (stderr, through logging's last-resort handler, when no
    handler is set): a project name that had to be made to fit, a manifest that could not be
    written or one too large for a stream is said, and the run goes on. A filter that ignores
    the warning still silences it. `stacklevel` counts from the caller, as `warnings.warn`'s
    does. The same as `tracker._say` and `capture._warn`, kept here since this module imports
    nothing else of the package; `flight.py` uses it too."""
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=_pointing(stacklevel + 1))
    except Exception:  # noqa: BLE001  nothing here may stop a run
        try:
            import logging

            logging.getLogger("tensorquill").warning("%s", message)
        except Exception:  # noqa: BLE001
            pass


def project_problem(project: str) -> str | None:
    """Why `project` is not a project name by W&B's rule, or None when it is one."""
    if not project:
        return "it is empty"
    if len(project) > PROJECT_MAX_LENGTH:
        return f"it is {len(project)} characters long and at most {PROJECT_MAX_LENGTH} are allowed"
    bad = sorted({c for c in project if c in PROJECT_FORBIDDEN})
    if bad:
        return "it holds " + ", ".join(repr(c) for c in bad) + f" (none of {' '.join(PROJECT_FORBIDDEN)} is allowed)"
    return None


def conform_project(project: str) -> str:
    """`project` with each forbidden character replaced by `-` and cut to the allowed length."""
    cleaned = "".join("-" if c in PROJECT_FORBIDDEN else c for c in project)[:PROJECT_MAX_LENGTH]
    return cleaned or DEFAULT_PROJECT


def _run_id_forbidden(c: str) -> bool:
    # `Cs`: a lone surrogate, which UTF-8 cannot encode and so names no file (`os.environ` gives one for
    # each byte of a variable that is not UTF-8: `MLFLOW_RUN_ID=x\xff` raised `OSError` out of `init`).
    return c in RUN_ID_FORBIDDEN or unicodedata.category(c) in ("Cc", "Cs")


def run_id_problem(run_id: str) -> str | None:
    """Why `run_id` cannot name a run's files in the output folder (`RUN_ID_FORBIDDEN`), or None."""
    if not run_id:
        return "it is empty"
    if run_id in (".", ".."):
        return f"it is {run_id!r}, which names a folder, not a run"
    problems = []
    bad = sorted({c for c in run_id if _run_id_forbidden(c)})
    if bad:
        problems.append("it holds " + ", ".join(repr(c) for c in bad) + " (it names files in the output folder, so "
                        "it may hold no '/', '\\', ':', control character or character UTF-8 cannot encode)")
    size = _run_id_bytes(run_id)
    if size > RUN_ID_MAX_BYTES:
        problems.append(f"it is {size} bytes long in UTF-8, over the {RUN_ID_MAX_BYTES} that leave room for the "
                        "longest file name TensorQuill makes of it within 255 bytes")
    return "; ".join(problems) or None


def _run_id_bytes(text: str) -> int:
    # `surrogatepass`: an ID from the environment can hold a lone surrogate (`os.environ` decodes with
    # `surrogateescape`), and counting it must not raise where a run ID is made to fit.
    return len(text.encode("utf-8", "surrogatepass"))


def conform_run_id(run_id: str) -> str:
    """`run_id` with each character `run_id_problem` refuses replaced by `-`, and `-` for `.` or `..`.
    One over `RUN_ID_MAX_BYTES` keeps its first whole characters and ends in `-` and 8 hex digits of the
    SHA-256 of the whole ID, `RUN_ID_MAX_BYTES` bytes at most, so two long IDs that share their start are
    still two runs. It depends on `run_id` alone, so every rank makes the same ID of the one rank 0 shared."""
    cleaned = "".join("-" if _run_id_forbidden(c) else c for c in run_id)
    if _run_id_bytes(cleaned) > RUN_ID_MAX_BYTES:
        mark = "-" + hashlib.sha256(run_id.encode("utf-8", "surrogatepass")).hexdigest()[:8]
        room, kept = RUN_ID_MAX_BYTES - len(mark), []
        for c in cleaned:
            room -= _run_id_bytes(c)
            if room < 0:
                break
            kept.append(c)
        cleaned = "".join(kept) + mark
    return "-" if cleaned in ("", ".", "..") else cleaned


# Whether `init` takes an `os.PathLike` run ID (a `Path`) by its text. False refuses it like an `int`.
RUN_ID_TAKES_PATHS = True


def check_run_id(run_id: Any) -> str | None:
    """`init`'s explicit `run_id`, normalised and checked before anything is opened, and the only form
    of it `init` goes on with: None as None, a string as itself (a subclass as a plain `str`), and,
    while `RUN_ID_TAKES_PATHS`, an `os.PathLike` (a `Path`) as its text, `os.fspath(run_id)`, judged
    as that string. Anything else raises `ValueError`, as a `group` or `name` that is not a string
    does. A string that could name a file outside the output folder (`run_id_problem`) raises
    `ValueError` too. The empty string is returned as it is and, as None, means "not given"."""
    if run_id is None:
        return None
    wanted = "a string or a path" if RUN_ID_TAKES_PATHS else "a string"
    if RUN_ID_TAKES_PATHS and not isinstance(run_id, str) and isinstance(run_id, os.PathLike):
        try:
            text = os.fspath(run_id)
        except Exception as error:  # noqa: BLE001  a path whose __fspath__ raises or gives neither str nor bytes
            raise ValueError(f"run_id must be {wanted}, and {type(run_id).__name__}'s path cannot be read: "
                             f"{type(error).__name__}: {error}") from error
        if not isinstance(text, str):
            raise ValueError(f"run_id must be {wanted}, not {type(run_id).__name__} of {type(text).__name__}")
        run_id = text
    if not isinstance(run_id, str):
        raise ValueError(f"run_id must be {wanted}, not {type(run_id).__name__}")
    run_id = str.__str__(run_id)
    if run_id:
        problem = run_id_problem(run_id)
        if problem:
            raise ValueError(f"run_id {run_id!r} cannot be used: {problem}")
    return run_id


_RUN_ID_SOURCES = {
    "explicit": "rank 0's run_id", "env": "MLFLOW_RUN_ID", "mlflow": "the MLflow run", "wandb": "the W&B run",
    "launcher": "the launcher's job ID", "generated": "the generated run ID",
}


def fit_run_id(run_id: Any, source: str) -> Any:
    """A run ID TensorQuill was not given (the environment's, a tracker's, a launcher's, or one rank 0
    shared from an older TensorQuill) made to fit (`conform_run_id`) when `run_id_problem` refuses it,
    with a warning, as `resolve_project` fits a project name from there: an ID TensorQuill was never
    given must not stop a run from starting, nor name a file outside the output folder.

    One that is not a string (a rank 0 on an older TensorQuill given `run_id=123` shares the integer,
    and a stand-in tracker may give any object) is taken by its text, with a warning, and then fitted
    the same way: what comes back is a string, unless `run_id` is None or empty."""
    if run_id is not None and not isinstance(run_id, str):
        # Strings by construction from every source this package reads, except a rank 0 on an older
        # TensorQuill given `run_id=123` (shared through the store as JSON) or a tracker object that is
        # not the real one: taken by its text, which is what such a rank named its files with.
        try:
            text = os.fspath(run_id) if isinstance(run_id, os.PathLike) else str(run_id)
        except Exception:  # noqa: BLE001  a value whose __str__ or __fspath__ raises
            text = type(run_id).__name__
        if not isinstance(text, str):
            text = type(run_id).__name__
        _say(f"{_RUN_ID_SOURCES.get(source, source)} gives a run ID that is not a string "
             f"({type(run_id).__name__}); the run is recorded under its text, {text!r}. Pass run_id= to choose "
             "the ID.", stacklevel=4)
        run_id = text or "-"
    if not isinstance(run_id, str) or not run_id:
        return run_id
    problem = run_id_problem(run_id)
    if problem is None:
        return run_id
    fitted = conform_run_id(run_id)
    _say(
        f"{_RUN_ID_SOURCES.get(source, source)} gives the run ID {run_id!r}, which cannot name TensorQuill's files "
        f"({problem}); the run is recorded under {fitted!r}. Pass run_id= to choose the ID.",
        stacklevel=4,
    )
    return fitted


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def resolve_project(argument: str | None, tracker: str | None = None) -> str:
    """The argument, then `TENSORQUILL_PROJECT`, then the tracker's, then `uncategorized`.

    An argument that breaks the rule raises `ValueError`, at `init`, like any other bad
    argument. A name from the environment or the tracker that breaks it (an MLflow experiment
    is often a path) is made to fit, with a warning: a name TensorQuill was never given must
    not stop a run from starting.
    """
    if argument is not None:
        if not isinstance(argument, str):
            raise ValueError(f"project must be a string, not {type(argument).__name__}")
        problem = project_problem(argument)
        if problem:
            raise ValueError(f"project {argument!r} cannot be used: {problem}")
        return argument
    for found, where in ((os.environ.get(PROJECT_ENV), PROJECT_ENV), (tracker, "the tracker's project")):
        if not _text(found):
            continue
        problem = project_problem(found)
        if problem is None:
            return found
        fitted = conform_project(found)
        _say(
            f"{where} is {found!r}, which cannot be a TensorQuill project name ({problem}); "
            f"the run is filed under {fitted!r}. Pass project= to choose the name.",
            stacklevel=4,
        )
        return fitted
    return DEFAULT_PROJECT


def resolve_name(argument: str | None, run_id: str | None, tracker: str | None = None) -> str | None:
    """The argument, then `TENSORQUILL_RUN_NAME`, then the tracker's run name, then the run ID.
    A label: it may repeat within a project."""
    if argument is not None and not isinstance(argument, str):
        raise ValueError(f"name must be a string, not {type(argument).__name__}")
    return _text(argument) or _text(os.environ.get(NAME_ENV)) or _text(tracker) or run_id


# How deep a config is kept, counting the config's own dictionary as the first level: a dictionary or list nested
# deeper is replaced by a short text that says so (`_plain`). Well under the 100 levels this package's readers take
# (`jsontext.DEPTH_LIMIT`), with the manifest's own levels around it, so that nothing this package writes is refused
# by its own readers: until Nov 30, 2026 `init(config=...)` with a value 99 dictionaries deep wrote a manifest that
# `read_manifest` then returned None for, and a dictionary that held itself raised RecursionError out of `init`.
CONFIG_DEPTH = 32


def _plain(value: Any, depth: int = 1, above: frozenset[int] = frozenset(), cut: list[str] | None = None) -> Any:
    """A config value as JSON can hold it: numbers, strings, booleans and None as they are (a
    number that is not finite as its text), lists and dictionaries of those, anything else
    as its text. `depth` is the level `value` sits at (the config's own dictionary is 1): a dictionary or list at a
    level past `CONFIG_DEPTH` is replaced by a text that says it was cut there, and one that holds a dictionary or
    list it is inside by a text that says so; each is noted in `cut`. What lies under a cut is not read at all, so a
    cut costs nothing however much it held (its depth is not measured: that would walk every value under it)."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in above:
            if cut is not None:
                cut.append("itself")
            return f"<cut: holds a {type(value).__name__} it is inside>"
        if depth > CONFIG_DEPTH:
            if cut is not None:
                cut.append("deep")
            return f"<cut: a {type(value).__name__} nested past the {CONFIG_DEPTH} levels kept>"
        inside = above | {id(value)}
        if isinstance(value, Mapping):
            return {str(k): _plain(v, depth + 1, inside, cut) for k, v in value.items()}
        return [_plain(v, depth + 1, inside, cut) for v in value]
    try:
        return str(value)
    except Exception:  # noqa: BLE001  a config value's own __str__
        return f"<{type(value).__name__}>"


def clean_config(config: Any) -> dict[str, Any]:
    """`config` as the manifest keeps it (`_plain`): nested at most `CONFIG_DEPTH` levels, with one warning, never an
    error, when something was cut."""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ValueError(f"config must be a dictionary of hyperparameters, not {type(config).__name__}")
    cut: list[str] = []
    cleaned = _plain(config, 1, frozenset(), cut)
    if cut:
        what = [words for kind, words in (("deep", f"is nested more than {CONFIG_DEPTH} levels deep"),
                                          ("itself", "holds a dictionary or list inside itself")) if kind in cut]
        _say(f"the config given to init {' and '.join(what)}: the run manifest keeps {CONFIG_DEPTH} levels and no"
             " dictionary or list inside itself, and each value cut is a text that says so", stacklevel=3)
    return cleaned


def clean_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        return [tags]
    try:
        return [str(tag) for tag in tags]
    except TypeError:
        raise ValueError(f"tags must be a list of strings, not {type(tags).__name__}") from None


def _versions() -> tuple[str | None, str | None]:
    package = sys.modules.get(__package__ or "tensorquill")
    torch = sys.modules.get("torch")
    return getattr(package, "__version__", None), getattr(torch, "__version__", None) and str(torch.__version__)


# --- The run's numerical settings (item OG1) -------------------------------------------------
#
# Whether healthy data-parallel replicas come out bit-identical depends on these settings, so a
# replica result is only read against them. They are read as `init` finds them, on the rank that
# writes the manifest (rank 0), and never set. OpGuard's `runtime_policy.py` records the first six
# before and after it sets them; `CUDA_DEVICE_MAX_CONNECTIONS` is the seventh, since its value hid
# two DeepSpeed races in their reproductions. Warn-only is its own read of the first setting, and
# two more TF32 controls are read beside `allow_tf32`: `cuda.matmul.fp32_precision` (newer
# PyTorch) and `cudnn.allow_tf32`.
#
# Each entry is named by what was read, and is `{"value": v}` (an environment variable that is not
# set is `{"value": None}`) or `{"not_read": why}`: a setting this PyTorch lacks, or whose read
# raised, is said, never left out or guessed. A warning given while reading is kept beside the
# value (`"warning"`) and never shown or raised, so `python -W error` does not stop `init`. None of
# these reads initialises CUDA: they are flags of the process and of the C++ context.

NUMERICAL_SETTINGS_KEY = "numerical_settings"
PINNED_FLUSH_KEY = "pinned_flush"  # `init(pinned_flush=...)` as it was given (lane AR-6)
NOT_RECORDED = "the run manifest was written before TensorQuill recorded the run's numerical settings"
SETTING_TEXT_MAX = 256  # an environment variable's value, or a value's text, kept to this many characters
_ERROR_TEXT_MAX = 200
_TORCH_SETTINGS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    # (name, attribute path below `torch`, whether it is called)
    ("torch.are_deterministic_algorithms_enabled()", ("are_deterministic_algorithms_enabled",), True),
    ("torch.is_deterministic_algorithms_warn_only_enabled()", ("is_deterministic_algorithms_warn_only_enabled",), True),
    ("torch.backends.cudnn.deterministic", ("backends", "cudnn", "deterministic"), False),
    ("torch.backends.cudnn.benchmark", ("backends", "cudnn", "benchmark"), False),
    ("torch.backends.cuda.matmul.allow_tf32", ("backends", "cuda", "matmul", "allow_tf32"), False),
    ("torch.utils.deterministic.fill_uninitialized_memory", ("utils", "deterministic", "fill_uninitialized_memory"), False),
    # The newer control of the same choice as `allow_tf32` (PyTorch 2.9 and later; "none", "ieee" or
    # "tf32"), and cuDNN's own TF32 switch for convolutions.
    ("torch.backends.cuda.matmul.fp32_precision", ("backends", "cuda", "matmul", "fp32_precision"), False),
    ("torch.backends.cudnn.allow_tf32", ("backends", "cudnn", "allow_tf32"), False),
)
_ENV_SETTINGS = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_MAX_CONNECTIONS")


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


def _setting_value(value: Any) -> dict[str, Any]:
    """A setting's value as the manifest keeps it: plain JSON as it is, anything else as its
    text, and a text longer than `SETTING_TEXT_MAX` cut, with its length."""
    if value is None or isinstance(value, (bool, int)):
        return {"value": value}
    if isinstance(value, float):
        return {"value": value if math.isfinite(value) else str(value)}
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:  # noqa: BLE001  a value's own __str__
            value = f"<{type(value).__name__}>"
    if len(value) > SETTING_TEXT_MAX:
        return {"value": value[:SETTING_TEXT_MAX], "cut_from_length": len(value)}
    return {"value": value}


class _Missing(Exception):
    """A setting this PyTorch does not have."""


def _read_one(read: Any, keep_warning: bool = True) -> dict[str, Any]:
    """`read()` as an entry: its value, or why it could not be read. Never raises. With `keep_warning` a warning
    the read gives is kept beside the value (`catch_warnings`, which swaps the process's warning filters while it
    reads); without it the filters are left alone, so a warning is shown as any other, or under `-W error` read
    as an error and recorded under `not_read`."""
    try:
        if not keep_warning:
            return _setting_value(read())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            entry = _setting_value(read())
        if caught:
            first = caught[0]
            entry["warning"] = _cut(f"{first.category.__name__}: {first.message}", _ERROR_TEXT_MAX)
        return entry
    except _Missing as missing:
        return {"not_read": str(missing)}
    except Exception as error:  # noqa: BLE001  a read that raises is recorded, never raised
        return {"not_read": _cut(f"reading it raised {type(error).__name__}: {error}", _ERROR_TEXT_MAX)}


def _tf32_from_fp32_precision(torch: Any, path: tuple[str, ...]) -> bool | None:
    """When PyTorch 2.9+ refuses a legacy `allow_tf32` read because the caller set TF32 through
    the new `fp32_precision` API (`torch.backends.fp32_precision = 'tf32'`, as `transformers`
    `TrainingArguments` does for `bf16`), read the equivalent boolean from `fp32_precision` without
    mutating any state. Returns None when no single unambiguous `fp32_precision` value applies."""
    if path == ("backends", "cuda", "matmul", "allow_tf32"):
        matmul = getattr(getattr(getattr(torch, "backends", None), "cuda", None), "matmul", None)
        mode = getattr(matmul, "fp32_precision", None)
        if mode in ("tf32", "ieee"):
            return mode == "tf32"
    elif path == ("backends", "cudnn", "allow_tf32"):
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        conv = getattr(getattr(cudnn, "conv", None), "fp32_precision", None)
        rnn = getattr(getattr(cudnn, "rnn", None), "fp32_precision", None)
        if conv == rnn and conv in ("tf32", "ieee"):
            return conv == "tf32"
    return None


def _torch_reader(torch: Any, path: tuple[str, ...], call: bool) -> Any:
    def read() -> Any:
        found = torch
        for depth, part in enumerate(path):
            try:
                found = getattr(found, part)
            except AttributeError:
                version = getattr(torch, "__version__", None)
                raise _Missing(f"this PyTorch{f' ({version})' if version else ''} has no "
                               f"torch.{'.'.join(path[: depth + 1])}") from None
            except RuntimeError:
                if not call and depth == len(path) - 1:
                    resolved = _tf32_from_fp32_precision(torch, path)
                    if resolved is not None:
                        return resolved
                raise
        return found() if call else found

    return read


def _read_numerical_settings(keep_warning: bool = True) -> dict[str, Any]:
    torch = sys.modules.get("torch")  # never imported here: `init` has imported it already
    settings: dict[str, Any] = {}
    for name, path, call in _TORCH_SETTINGS:
        settings[name] = ({"not_read": "torch is not imported"} if torch is None
                          else _read_one(_torch_reader(torch, path, call), keep_warning))
    for variable in _ENV_SETTINGS:
        settings[f"os.environ.get('{variable}')"] = _read_one(lambda variable=variable: os.environ.get(variable),
                                                              keep_warning)
    return {"read_at": "init", "settings": settings}


# The three entries a replica observation's settings carry besides the manifest's (`observation_settings`).
TORCH_VERSION_SETTING = "torch.__version__"
THREADS_SETTING = "torch.get_num_threads()"
DEVICE_NAME_SETTING = "device_name"


def observation_settings(device_name: Any = None) -> dict[str, Any]:
    """The numerical settings one replica observation carries (its `settings`), read on the training thread at the
    step's end by each rank: every setting the manifest's `numerical_settings` reads, as it writes them
    (`{"value": ...}` or `{"not_read": why}`), and `torch.__version__`, `torch.get_num_threads()` and
    `device_name` (the caller's, read once: an entry, or None for one not read). Whether healthy replicas come out
    bit-identical depends on them, and ranks above 0 write no manifest the store sees, so the judge can say which
    differed between the ranks it compares only from here.

    The warning filters are left alone (`_read_one` without `keep_warning`): `catch_warnings` swaps them for the
    whole process, so a warning the writer thread gave meanwhile would be lost. Cost: 10 attribute and environment
    reads and two calls: 8.0 microseconds a read, against 59 with the warnings kept (the median of 7 runs of 2,000
    reads, an Apple M1 Pro, PyTorch 2.15, Dec 1, 2026, load average 59 to 147 from other work), every `replica_every`
    steps. Never raises."""
    try:
        settings = dict(_read_numerical_settings(keep_warning=False)["settings"])
        torch = sys.modules.get("torch")
        settings[TORCH_VERSION_SETTING] = ({"not_read": "torch is not imported"} if torch is None
                                           else _read_one(lambda: str(torch.__version__), False))
        settings[THREADS_SETTING] = ({"not_read": "torch is not imported"} if torch is None
                                     else _read_one(lambda: torch.get_num_threads(), False))
        settings[DEVICE_NAME_SETTING] = (dict(device_name) if isinstance(device_name, Mapping)
                                         else {"not_read": "the device was not named"})
        return settings
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        return {"not_read": {"not_read": _cut(f"reading them raised {type(error).__name__}: {error}", _ERROR_TEXT_MAX)}}


def numerical_settings_block() -> dict[str, Any]:
    """The manifest's `numerical_settings`: each setting as this process has it now. Never raises."""
    try:
        return _read_numerical_settings()
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        return {"read_at": "init", "not_read": _cut(f"reading them raised {type(error).__name__}: {error}",
                                                     _ERROR_TEXT_MAX)}


def numerical_settings(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a run manifest says of the run's numerical settings, for every reader that shows them:
    the block with `recorded: True`, or `{"recorded": False, "why": ...}` for a run without a
    manifest or one written before they were recorded. A run whose settings were not recorded is
    never read as having the defaults."""
    if not isinstance(manifest, Mapping):
        return {"recorded": False, "why": "the run has no manifest"}
    block = manifest.get(NUMERICAL_SETTINGS_KEY)
    if not isinstance(block, Mapping):
        return {"recorded": False, "why": NOT_RECORDED}
    return {"recorded": True, **block}


# --- A run started again under its run ID ----------------------------------------------------
#
# The latest start's settings stay where a reader looks for them (`settings`, `read_at_utc`, and
# `starts`, the starts in a row that had them). An earlier start's are kept only when they differ
# from the start after it, as one entry of `earlier_starts`, oldest first, in the same shape: a run
# resumed many times with the same settings grows by a count, never by an entry. Settings are the
# same when every entry's value, reason for not being read and cut length are (`SETTING_COMPARED`;
# a warning given while reading is no difference).
#
# The cap: at most `EARLIER_STARTS_MAX` earlier starts, and the whole `numerical_settings` block at
# most `NUMERICAL_SETTINGS_MAX_BYTES` of compact JSON, a quarter of the server's 64 KiB limit for a
# whole manifest. Over either, the oldest earlier start after the first is dropped, and counted in
# `earlier_starts_left_out`: the first start (the one the replicas began under) and the latest
# are always kept. One start's block is at most about 6 KB (ten entries of a 256-character value and
# a 200-character warning), so the first and the latest always fit. A start whose manifest was
# written before the settings were recorded sets `earlier_starts_not_recorded`, which stays.

EARLIER_STARTS_MAX = 8
NUMERICAL_SETTINGS_MAX_BYTES = 16_384
SETTING_COMPARED = ("value", "not_read", "cut_from_length")  # what of an entry decides that two starts differ
_START_KEYS = ("read_at_utc", "starts", "settings", "not_read")  # what of a block one start is


def _comparable(block: Mapping[str, Any]) -> Any:
    settings = block.get("settings")
    settings = settings if isinstance(settings, Mapping) else {}
    return ({str(name): {k: entry[k] for k in SETTING_COMPARED if k in entry}
             for name, entry in settings.items() if isinstance(entry, Mapping)}, block.get("not_read"))


def _block_bytes(block: Mapping[str, Any]) -> int:
    return len(json.dumps(block, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8"))


def merge_numerical_settings(earlier: Mapping[str, Any], document: Mapping[str, Any]) -> dict[str, Any]:
    """`document`, the manifest of a start of the run whose manifest was `earlier`, with the earlier
    starts' numerical settings kept as the comment above says. Never raises: what cannot be merged
    is left as `document` has it."""
    document = dict(document)
    new = document.get(NUMERICAL_SETTINGS_KEY)
    if not isinstance(new, Mapping):
        return document
    try:
        before = earlier.get(NUMERICAL_SETTINGS_KEY)
        if not isinstance(before, Mapping):
            document[NUMERICAL_SETTINGS_KEY] = {**new, "earlier_starts_not_recorded": True}
            return document
        kept = [dict(e) for e in before.get("earlier_starts") or () if isinstance(e, Mapping)]
        left_out = before.get("earlier_starts_left_out")
        left_out = left_out if isinstance(left_out, int) and not isinstance(left_out, bool) and left_out > 0 else 0
        merged = dict(new)
        if _comparable(before) == _comparable(new):
            # The same settings again: one more start of the run of starts that had them.
            starts = before.get("starts")
            merged["starts"] = (starts if isinstance(starts, int) and not isinstance(starts, bool) else 1) + 1
            if "read_at_utc" in before:
                merged["read_at_utc"] = before["read_at_utc"]
        else:
            kept.append({k: before[k] for k in _START_KEYS if k in before})
        if before.get("earlier_starts_not_recorded"):
            merged["earlier_starts_not_recorded"] = True
        while kept:
            merged.pop("earlier_starts", None)
            merged.pop("earlier_starts_left_out", None)
            merged["earlier_starts"] = kept
            if left_out:
                merged["earlier_starts_left_out"] = left_out
            if len(kept) <= EARLIER_STARTS_MAX and _block_bytes(merged) <= NUMERICAL_SETTINGS_MAX_BYTES:
                break
            del kept[1 if len(kept) > 1 else 0]
            left_out += 1
        if not kept:
            merged.pop("earlier_starts", None)
            if left_out:
                merged["earlier_starts_left_out"] = left_out
        document[NUMERICAL_SETTINGS_KEY] = merged
    except Exception:  # noqa: BLE001  nothing here may stop a run: the latest start's settings stand
        pass
    return document


def build_manifest(
    *,
    run_id: str | None,
    run_id_source: str,
    project: str,
    name: str | None,
    group: str | None = None,
    tags: list[str] | None = None,
    config: dict[str, Any] | None = None,
    world_size: int | None = None,
    created_at: str | None = None,
    pinned_flush: bool | None = None,
) -> dict[str, Any]:
    """The run manifest. `pinned_flush` is `init`'s switch as it was given (lane AR-6): the path the
    flush then took may still have fallen back to the blocking copy (no CUDA, a failed copy), which
    the session says once. Left out (None), as by a caller that is not `init`, the manifest has no
    `pinned_flush` key, so it never claims the switch was off (`PINNED_FLUSH_KEY`)."""
    sdk_version, torch_version = _versions()
    created_at = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    document = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project": project,
        "name": name,
        "run_id": run_id,
        "group": group,
        "tags": list(tags or ()),
        "created_at": created_at,
        "world_size": world_size,
        "sdk_version": sdk_version,
        "torch_version": torch_version,
        # Where the run ID came from: explicit, env (MLFLOW_RUN_ID), mlflow, wandb, launcher or generated.
        "run_id_source": run_id_source,
        "config": dict(config or {}),
        # As `init` found them on this rank, read and never set (item OG1; `numerical_settings_block`).
        # This start's: when they were read, and one start so far (`write_manifest` counts the starts
        # with the same settings and keeps an earlier start's that differ, `merge_numerical_settings`).
        NUMERICAL_SETTINGS_KEY: {**numerical_settings_block(), "read_at_utc": created_at, "starts": 1},
    }
    if pinned_flush is not None:
        document[PINNED_FLUSH_KEY] = bool(pinned_flush)
    # A lone surrogate, which `os.environ` gives for each byte of a variable that is not UTF-8 (TENSORQUILL_RUN_NAME,
    # TENSORQUILL_PROJECT), becomes `-` wherever it is in the manifest, as in a run ID (`conform_run_id`): UTF-8
    # cannot encode one, so measuring the copy a stream carries raised out of `init` (AUDIT.md B-7), and the server
    # refuses a batch whose metadata holds one.
    try:
        text = json.dumps(document, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001  nothing here may stop a run (a config integer past Python's digit limit)
        return document
    kept = re.sub("[\ud800-\udfff]", "-", text)
    return document if kept == text else json.loads(kept)


def pinned_flush_of(manifest: Mapping[str, Any] | None) -> bool | None:
    """The `pinned_flush` switch a run manifest records, or None for a manifest that does not record
    it (one written before lane AR-6, or not by `init`): never read as off."""
    found = manifest.get(PINNED_FLUSH_KEY) if isinstance(manifest, Mapping) else None
    return found if isinstance(found, bool) else None


def manifest_to_send(manifest: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    """The copy of the manifest that rides on a stream, and what was left out of it, if anything.

    The manifest travels inside a batch's metadata, so it must stay small: a `config` holding a
    whole vocabulary would otherwise go with the first batch of every stream, and the server
    would drop it on arrival. Over `MANIFEST_SEND_BYTES` the copy goes without its `config`
    (marked `config_left_out`), so the store still has the project and the name; if it is
    still too large it is not sent. The local file always has everything.
    """
    if not manifest:
        return None, None

    def size(document: Mapping[str, Any]) -> int:
        return len(json.dumps(document, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8"))

    whole = dict(manifest)
    full = size(whole)
    if full <= MANIFEST_SEND_BYTES:
        return whole, None
    without = {**whole, "config": {}, "config_left_out": True}
    if size(without) <= MANIFEST_SEND_BYTES:
        return without, (f"the run manifest is {full:,} bytes with its config, more than the {MANIFEST_SEND_BYTES:,} a "
                         "stream carries, so the server's copy has the project and the name and no config")
    return None, (f"the run manifest is {size(without):,} bytes even without its config, more than the "
                  f"{MANIFEST_SEND_BYTES:,} a stream carries, so it is not sent and the server's store has no manifest "
                  "for this run")


def _safe_run_id_component(run_id: str) -> str:
    """Validate that `run_id` is a single path component that cannot escape a directory."""
    if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id or "\x00" in run_id or os.path.basename(run_id) != run_id or run_id in (".", ".."):
        raise ValueError(f"invalid run_id for local path: {run_id!r}")
    return run_id


def local_manifest_path(records_file: str | Path, run_id: str) -> Path:
    """`<run_id>.run.json` in the folder of a rank's `.jsonl` file, whatever that file is named."""
    return Path(records_file).parent / f"{_safe_run_id_component(run_id)}{MANIFEST_SUFFIX}"


def read_manifest(path: str | Path) -> dict[str, Any] | None:
    """The manifest at `path`, or None when there is no file or it is not a JSON object."""
    try:
        found = _json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> bool:
    """Write the manifest by a temporary file and a rename. A run that starts again under the
    same run ID keeps the first start's `created_at`. Never raises: a manifest that cannot be
    written is warned about and the run goes on without one. A scratch file that the failed
    write or rename left (`.<name>.<pid>.tmp`) is removed (lane Z6, L23), and a removal that
    fails is let be; the manifest already there is left as it was."""
    path = Path(path)
    scratch: Path | None = None
    try:
        earlier = read_manifest(path)
        document = dict(manifest)
        if earlier and _text(earlier.get("created_at")) and earlier.get("run_id") == document.get("run_id"):
            document["created_at"] = earlier["created_at"]
        if earlier and earlier.get("run_id") == document.get("run_id"):
            # A run started again keeps its earlier starts' numerical settings that differ.
            document = merge_numerical_settings(earlier, document)
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = process_scratch_path(path)
        scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        keep_private(scratch)
        os.replace(scratch, path)
        return True
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        if scratch is not None:
            try:
                scratch.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001  a scratch file that stays is untidy, never a failure
                pass
        # Four frames up is the caller of `tensorquill.init` (this function, `init`, the
        # `torch.compiler.disable` wrapper around it, the caller); three named the wrapper.
        _say(
            f"tensorquill could not write the run manifest {path} ({error}); the run goes on, and is listed "
            f"under {DEFAULT_PROJECT!r} with its run ID as its name.",
            stacklevel=4,
        )
        return False


def run_id_of_file(path: str | Path) -> str | None:
    """The run ID a file named `<run_id>.rank<N>.jsonl` or `<run_id>.rank<N>.<pid>.jsonl` (a second
    writer's) carries. The match is anchored at the end, since a run ID may hold dots
    (`run-slurm1234.0`)."""
    found = _RANK_FILE.fullmatch(Path(path).name)
    return found.group("run_id") if found else None


def manifest_candidates(source: str | Path, run_id: str | None = None) -> list[Path]:
    """Where the manifest of the run at `source` would be: `source` is a manifest itself, a
    run folder of a server's store or a `rank=<n>` folder in it, or a rank's `.jsonl` file."""
    source = Path(source)
    if source.name == STORE_MANIFEST or source.name.endswith(MANIFEST_SUFFIX):
        return [source]
    if source.is_dir():
        # Imported here: `evidence` imports this module. The one reader of `rank=<n>` (ASCII
        # digits, as the server writes it), so every module reads a store's folders alike
        # (lane X5, DET-17: `isdecimal()` here took `rank=٣` for rank 3).
        from .evidence import rank_number

        folder = source.resolve()
        if rank_number(folder.name) is not None:
            folder = folder.parent
        return [folder / STORE_MANIFEST]
    ids = [i for i in (run_id, run_id_of_file(source)) if i]
    paths: list[Path] = []
    for candidate in dict.fromkeys(str(i) for i in ids):
        try:
            paths.append(local_manifest_path(source, candidate))
        except ValueError:
            continue
    return paths


def find_manifest(source: Any, run_id: Any = None) -> dict[str, Any] | None:
    """The manifest of the run at `source` (see `manifest_candidates`), a manifest given as a
    dictionary, or None. A manifest that names another run ID than `run_id` is not this run's."""
    if isinstance(source, Mapping):
        found: dict[str, Any] | None = dict(source)
    elif isinstance(source, (str, Path)):
        if run_id is not None and os.path.basename(str(run_id)) != str(run_id):
            return None  # a run ID with a path in it, read from a record, would name a file outside the folder
        found = next((m for m in map(read_manifest, manifest_candidates(source, _text(run_id))) if m is not None), None)
    else:
        return None
    if found is not None and run_id is not None and found.get("run_id") not in (None, run_id):
        return None
    return found


def run_block(run_id: Any, manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """The `run` block of an evidence file: the project, the name and the run ID. Without a
    manifest (a run recorded before there was one) the project is `uncategorized` and the name
    is the run ID."""
    manifest = manifest if isinstance(manifest, Mapping) else {}
    project = _text(manifest.get("project"))
    return {
        "project": project if project and project_problem(project) is None else DEFAULT_PROJECT,
        "name": _text(manifest.get("name")) or (str(run_id) if run_id is not None else None),
        "run_id": run_id,
    }


# --- The other ranks' numerical settings (lane AR-6, item 9's option A) ----------------------
#
# Rank 0's settings are in the run manifest. Each rank above 0 writes its own, the same block, to
# `<run_id>.rank<N>.settings.json` beside its records at `init` (`write_rank_settings`, one line
# of `capture.init`). The file follows the sink's file as the end marker does: a second writer of
# the rank (`<run_id>.rank<N>.<pid>.jsonl`, `sink.JsonlSink`) writes
# `<run_id>.rank<N>.<pid>.settings.json` and never replaces the first writer's; so does a second
# writer of rank 0, which writes no run manifest (lane AR-7). A rank started
# again under its run ID keeps an earlier start's settings that differ, as the manifest does
# (`merge_numerical_settings`). The file is local only: a server's store never sees it.
# It ends in neither `.jsonl` nor `.run.json`, so no folder scan takes it for records or a manifest.

RANK_SETTINGS_SUFFIX = ".settings.json"
RANK_SETTINGS_SCHEMA_VERSION = 1


def rank_settings_path(records_file: str | Path, run_id: str, rank: int) -> Path:
    """Where rank `rank` of run `run_id` keeps its numerical settings: the records file's own name
    with `.settings.json` for `.jsonl` when it is that rank's file of the run (`<run_id>.rank<N>.jsonl`
    or a second writer's `<run_id>.rank<N>.<pid>.jsonl`), and `<run_id>.rank<N>.settings.json` in its
    folder for a file of another name."""
    run_id = _safe_run_id_component(run_id)
    records_file = Path(records_file)
    found = _RANK_FILE.fullmatch(records_file.name)
    name = records_file.name
    stem = name[: -len(".jsonl.gz")] if name.endswith(".jsonl.gz") else name[: -len(".jsonl")]
    if found is not None and found.group("run_id") == run_id:
        rest = stem[len(run_id):]  # `.rank<N>` or `.rank<N>.<pid>`
        if rest.split(".")[1] == f"rank{rank}":
            return records_file.with_name(stem + RANK_SETTINGS_SUFFIX)
    return records_file.parent / f"{run_id}.rank{rank}{RANK_SETTINGS_SUFFIX}"


def _put_back(path: Path) -> Any:
    """An undo step that puts `path` back as it is now: its bytes, or no file. Never raises."""
    try:
        before: bytes | None = path.read_bytes()
    except OSError:
        before = None

    def restore() -> None:
        try:
            if before is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(before)
        except OSError:
            pass

    return restore


def write_rank_settings(records_file: str | Path | None, run_id: Any, rank: Any, undo: list[Any], *,
                        second_writer: bool = False) -> bool:
    """Write rank `rank`'s numerical settings beside `records_file` (`rank_settings_path`), by a
    temporary file and a rename, and add to `undo` what puts the file back as it was. Nothing is
    written for rank 0 (its settings are in the run manifest) unless the session is a second writer
    of it (`second_writer`: its sink writes `<run_id>.rank0.<pid>.jsonl` and it writes no manifest,
    lane AR-7), for a sink with no file, or with no run ID. Never raises: a file that cannot be
    written is said once and the run goes on."""
    if records_file is None or not run_id or not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        return False
    if rank == 0 and not second_writer:
        return False
    path: Any = records_file  # what the warning names if the path itself cannot be made
    scratch: Path | None = None
    try:
        path = rank_settings_path(records_file, str(run_id), rank)
        undo.append(_put_back(path))
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        document: dict[str, Any] = {
            "schema_version": RANK_SETTINGS_SCHEMA_VERSION, "run_id": str(run_id), "rank": rank,
            NUMERICAL_SETTINGS_KEY: {**numerical_settings_block(), "read_at_utc": now, "starts": 1},
        }
        earlier = read_manifest(path)
        if earlier and earlier.get("run_id") == document["run_id"] and earlier.get("rank") == rank:
            # A rank started again keeps its earlier starts' settings that differ (item 8).
            document = merge_numerical_settings(earlier, document)
        scratch = process_scratch_path(path)
        scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        keep_private(scratch)
        os.replace(scratch, path)
        return True
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        if scratch is not None:
            try:
                scratch.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
        # Four frames up is the caller of `tensorquill.init`, as for `write_manifest`.
        _say(f"tensorquill could not write rank {rank}'s numerical settings to {path} ({error}); the run goes on, "
             "and only rank 0's settings are recorded for it.", stacklevel=4)
        return False


def read_rank_settings(path: str | Path) -> dict[str, Any] | None:
    """The settings file at `path` (`write_rank_settings`), or None when there is no such file, it is
    not a JSON object, or it does not name a run ID and a rank. `numerical_settings` reads its block
    as it reads a manifest's."""
    found = read_manifest(path)
    if found is None or not isinstance(found.get("run_id"), str):
        return None
    rank = found.get("rank")
    return found if isinstance(rank, int) and not isinstance(rank, bool) else None


def rank_settings(folder: str | Path, run_id: str) -> dict[int, dict[str, Any]]:
    """Every rank's settings file of run `run_id` in `folder`, by rank: the first writer's
    `<run_id>.rank<N>.settings.json` of each rank whose document names that run ID and rank. A second
    writer's file (with a pid) is not one of them; `rank_settings_path` of its records file names it.
    Never raises."""
    folder = Path(folder)
    pattern = re.compile(re.escape(run_id) + r"\.rank([0-9]+)" + re.escape(RANK_SETTINGS_SUFFIX))
    found: dict[int, dict[str, Any]] = {}
    try:
        names = sorted(entry.name for entry in os.scandir(folder))
    except OSError:
        return {}
    for name in names:
        matched = pattern.fullmatch(name)
        if matched is None:
            continue
        document = read_rank_settings(folder / name)
        if document is not None and document["run_id"] == run_id and document["rank"] == int(matched.group(1)):
            found[document["rank"]] = document
    return dict(sorted(found.items()))
