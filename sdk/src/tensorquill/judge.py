"""The judge: the Python detectors over a server's store, and `python -m tensorquill serve`.

From 0.1.0's one-engine work the detectors run in Python only. A server stores what it receives and judges
nothing; with `TENSORQUILL_JUDGE_TOKEN` in its environment it takes reports over its judge intake. The judge
(`Judge`) reads the parts it stored, judges each rank with a `RankJudge`, and hands every rank's report and
the run's cross-rank object back over the server's judge intake (`PUT /v1/judge/...`, server/README.md, "The
judge's intake"). The server stays the store's one writer: the judge never writes into the store.

`python -m tensorquill serve <the server's own flags>` (`serve_main`) is the one command: it starts the
server as a child, once it reports protocol `PROTOCOL`, with an HTTP listener and a fresh token in the
child's environment only, passes the server's own lines through unchanged, and runs the judge beside it in
this process.

What a report holds (`report_from_evidence`) is what the retired Rust detectors' report held, made from
`RankJudge.evidence()`, with `"engine": "python"` more, and each incident's `sentence` and `proven`, which readers
of the evidence leave out. Read back through `read_server_report` and `_report_evidence` it gives the evidence `build_evidence` gives on the same
records, but for the keys a report never carried (the per-step samples, the weight trends, the router names
and sizes and `top_k`, `superseded_rows`, one rank's own `replica`, `memory` in one rank's view,
`compute_at_risk`) and three
values a report cannot carry as they are: a NaN or an infinity is `null` (as in the Rust report), a string
with a lone surrogate has U+FFFD in its place, and an integer too large for a double is `null`.

This module imports only the standard library and the package's core at its top; pyarrow is imported where
a part is read, and `serve` says which extra to install when it is missing.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

from . import activation_compare as _ac
from . import evidence_all_ranks as _ev_all_ranks
from . import evidence_checks as _ev_checks
from . import evidence_common as _ev_common
from . import evidence_kinds as _ev_kinds
from . import evidence_rank as _ev_rank
from . import evidence_records as _ev_records
from . import evidence_replica as _ev_replica
from . import evidence_status as _ev_status
from . import evidence_steps as _ev_steps
from . import evidence_summary as _ev_summary
from . import evidence_thresholds as _ev_thresholds
from . import evidence_trends as _ev_trends
from . import evidence_whole as _ev_whole
from . import identity as _identity
from . import kind_support as _kind_support
from .jsontext import loads as _json_loads
from .data_checks import (
    DATA_STALL_STEPS,
    DUPLICATE_WINDOW,
    ORDER_COMPARE,
    ORDER_MIN_BATCHES,
    SCHEDULER_SLACK,
    _hashed_steps,
    _ranks_compared,
    detect_duplicate_batches,
)
from .evidence_system import (
    INPUT_RISE,
    INPUT_SHARE,
    INPUT_WINDOW,
    MEMORY_GROWTH_BYTES,
    MEMORY_GROWTH_FRACTION,
    MEMORY_GROWTH_READINGS,
    MEMORY_RESERVED_FRACTION,
    THROTTLE_REPORTED,
)
from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from .flight_auth import TOKEN_ENV as SENDER_TOKEN_ENV
from .flight_auth import HANDS_OVER_TOKENS, serve_token_path
from .identity import is_scalar_record

ENGINE = "python"
TOKEN_ENV = "TENSORQUILL_JUDGE_TOKEN"
DEFAULT_INTERVAL = 2.0
DEFAULT_HTTP = "127.0.0.1:50052"
FLIGHT_EXTRA = "pip install 'tensorquill[flight]'"

BINARY_ENV = "TENSORQUILL_SERVER_BIN"
BINARY_NAME = "tensorquill-server"
INSTALL_HINT = "pip install --force-reinstall tensorquill"
BUILD_HINT = (f"cargo build --release --manifest-path server/Cargo.toml and set {BINARY_ENV} to its "
              "server/target/release/tensorquill-server")
PROTOCOL = 8
_PROTOCOL_TIMEOUT = 10.0
_answers: dict[tuple[str, int, int, str], tuple[int, str] | str] = {}


def _interpreter_folders() -> list[str]:
    """The folders where an install for this interpreter puts its scripts, whether or not they are on `PATH` (a
    virtual environment that was never activated, `uvx`, `pip install --user`)."""
    import sysconfig

    folders: list[str] = []
    try:
        folders.append(sysconfig.get_path("scripts"))
    except (KeyError, OSError):
        pass
    if sys.executable:
        folders.append(os.path.dirname(os.path.abspath(sys.executable)))
    try:
        folders.append(sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user")))
    except (KeyError, OSError, AttributeError, ValueError):
        pass
    return folders


def _beside_interpreter() -> str | None:
    """The program the tensorquill wheel put with this interpreter's scripts (`_interpreter_folders`)."""
    name = BINARY_NAME + (".exe" if os.name == "nt" else "")
    for folder in _interpreter_folders():
        if folder and os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None


def find_binary(binary: str | os.PathLike[str] | None = None) -> str | None:
    """Where `tensorquill-server` is, or None: `binary`, else `TENSORQUILL_SERVER_BIN`, else the one beside
    this interpreter (where the tensorquill wheel installs it), else the one on `PATH`. The first of
    these that is named is the answer, whether or not a file is there: a wrong `TENSORQUILL_SERVER_BIN` is said,
    not passed over."""
    import shutil

    chosen = binary or os.environ.get(BINARY_ENV) or _beside_interpreter() or shutil.which(BINARY_NAME)
    return str(chosen) if chosen else None


def _ask(path: str, argument: str) -> tuple[int, str] | str:
    """What `path argument` exits with and prints (exit status, standard output), or why it gave no answer (no answer
    within 10 s, or it cannot be run); asked once per file (path, modification time and size), argument and process.
    Raises `OSError` when the file cannot be read."""
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, argument)
    if key not in _answers:
        try:
            done = subprocess.run([path, argument], stdin=subprocess.DEVNULL, capture_output=True,
                                  timeout=_PROTOCOL_TIMEOUT)
            _answers[key] = (done.returncode, done.stdout.decode("ascii", "replace"))
        except subprocess.TimeoutExpired:
            _answers[key] = f"no answer in {_PROTOCOL_TIMEOUT:g} s"
        except OSError as error:
            _answers[key] = f"it cannot be run: {error}"
    return _answers[key]


def binary_protocol(binary: str | os.PathLike[str]) -> int:
    """The protocol number `binary` reports (`tensorquill-server protocol`), asked once per file (path,
    modification time and size) and process. Raises `RuntimeError` when it reports none: a binary from before
    the number, another program, or one that gives no answer within 10 s."""
    path = str(binary)
    try:
        answer = _ask(path, "protocol")
    except OSError as error:
        raise RuntimeError(f"{path} cannot be read: {error}") from error
    if not isinstance(answer, str):
        code, printed = answer[0], answer[1].strip()
        if code == 0 and printed.isdigit():
            return int(printed)
        answer = f"exit status {code}" if code else f"it printed {printed[:40]!r}"
    raise RuntimeError(
        f"{path} does not report a protocol number (`tensorquill-server protocol`: {answer}), so it is older "
        f"than this tensorquill, which needs protocol {PROTOCOL}: {INSTALL_HINT}, or rebuild it"
    )


def protocol_problem(binary: str | os.PathLike[str]) -> str | None:
    """Why `serve` will not start `binary`, or None: it reports no protocol number, or another one than
    `PROTOCOL` (the line names both numbers)."""
    try:
        spoken = binary_protocol(binary)
    except RuntimeError as error:
        return str(error)
    if spoken != PROTOCOL:
        return (f"{binary} speaks protocol {spoken} and this tensorquill needs protocol {PROTOCOL}: reinstall "
                f"tensorquill, whose wheel carries the program that matches it ({INSTALL_HINT}), or rebuild the "
                "binary from this source")
    return None


def binary_version(binary: str | os.PathLike[str]) -> str | None:
    """The version `binary` reports (`tensorquill-server --version` prints `tensorquill-server <version>`), or None
    when it reports none in that form; asked once per file (path, modification time and size) and process."""
    try:
        answer = _ask(str(binary), "--version")
    except OSError:
        return None
    found = None if isinstance(answer, str) or answer[0] else re.fullmatch(rf"{BINARY_NAME} (\S+)\s*", answer[1])
    return found.group(1) if found else None


def version_note(binary: str | os.PathLike[str]) -> str | None:
    """`serve`'s line when `binary`, of this protocol, reports another version than this tensorquill (an environment
    upgraded part-way, a program built from another tree), or None. The protocol check is the refusal; this is
    said and the program is started."""
    from . import __version__

    spoken = binary_version(binary)
    if spoken is None or spoken == __version__:
        return None
    return (f"{binary} is {BINARY_NAME} {spoken} and this tensorquill is {__version__}; both speak protocol "
            f"{PROTOCOL}, so it is started")


def _installed_program() -> tuple[str, str, str | None, bool] | None:
    """Where the installed tensorquill wheel's RECORD puts `tensorquill-server`, the same name in the package folder's
    bin, the file that is at one of the two (the RECORD's first) or None, and whether the RECORD's line is of the
    --target form below; None when the package was installed without it (the `py3-none-any` wheel, an install for
    editing) or is not installed at all. `pip install --target DIR` writes its RECORD before it moves the files, so
    the line points above DIR and the program is in DIR/bin (DIR\\Scripts on Windows), which is looked at too. A line
    of the form `../../bin/tensorquill-server` is the one such an install writes (pip installs it through the home
    scheme, whose scripts folder is two above its library folder; no other scheme of sysconfig on Python 3.9 or 3.12
    gives that form), and its path, above DIR, holds nothing of this install, so only DIR/bin is looked at then. `uv pip
    install --target DIR` (uv 0.14.0) writes the line as `bin/tensorquill-server`, which is DIR/bin; a line without ".."
    is the program only in that form, never a file of the same name inside the package."""
    import csv
    from importlib import metadata

    try:
        dist = metadata.distribution("tensorquill")
    except metadata.PackageNotFoundError:
        return None
    # RECORD itself, not `files`: Python 3.12 leaves out of `files` every file that is not there.
    for row in csv.reader((dist.read_text("RECORD") or "").splitlines()):
        entry = metadata.PackagePath(row[0]) if row else None
        if (entry is not None and entry.name in (BINARY_NAME, BINARY_NAME + ".exe")
                and (".." in entry.parts or entry.parts[:-1] == ("bin",))):
            recorded = os.path.normpath(str(dist.locate_file(entry)))
            moved = os.path.join(str(dist.locate_file("")), "Scripts" if os.name == "nt" else "bin", entry.name)
            target = entry.parts[:-1] == ("..", "..", "bin")
            places = (moved,) if target else (recorded, moved)
            return recorded, moved, next((path for path in places if os.path.isfile(path)), None), target
    return None


def missing_program(binary: str | None) -> str:
    """`serve`'s one line when no program is found: `TENSORQUILL_SERVER_BIN` names no file; the wheel installed the
    program where `serve` does not look (`pip install --prefix` or `--target`), named with the variable to set; the
    wheel was installed with --target, the program is not in its folder's bin and a file at the RECORD's path, above
    that folder, is another install's; the wheel installed it with this interpreter and no file is there (uninstalling
    a `tensorquill-server` distribution built before the one package removes the script both wrote), which an install
    with --target never is, even when its RECORD's path is in this interpreter's scripts folder; the wheel was
    installed elsewhere (`--prefix`, `--target`) and no file is at either place looked in, which a reinstall here
    would not fill and `--target DIR --upgrade` would fill only by replacing DIR/bin and every other script in it, so
    it says to install the program into a new folder and set the variable; the wheel was installed with `uv pip install
    --target`, whose RECORD's path is DIR/bin, and no file is there (uv fills a DIR/bin that was there before, so it
    was removed), which is never answered with a reinstall here either; or this tensorquill came without one."""
    head = f"{BINARY_NAME} was not found: "
    if binary:
        return f"{head}{BINARY_ENV} names {binary}, which is no file"
    installed = _installed_program()
    if installed and installed[2]:
        return (f"{head}the tensorquill wheel installed it at {installed[2]}, where serve does not look (beside this "
                f"interpreter or on PATH, as an install with --prefix or --target leaves it); set {BINARY_ENV} to "
                f"{installed[2]}")
    if installed and os.path.isfile(installed[0]):
        from . import __version__

        recorded, moved = installed[0], installed[1]
        folder = os.path.dirname(os.path.dirname(moved))
        return (f"{head}the tensorquill wheel installed in {folder} lists it, and no file is at {moved}, where an "
                f"install with --target moves it unless {os.path.dirname(moved)} was there before; the file at "
                f"{recorded}, where its RECORD points, is above {folder}, where an install with --target puts nothing, "
                f"so it is another install's; install it into a new folder NEW with pip install --no-deps --target NEW "
                f"tensorquill=={__version__} and set {BINARY_ENV} to NEW/bin/{BINARY_NAME}")
    if installed and installed[0] == os.path.normpath(installed[1]):
        from . import __version__

        folder = os.path.dirname(os.path.dirname(installed[1]))
        return (f"{head}the tensorquill wheel installed in {folder} lists it at {installed[0]}, where its RECORD points, "
                f"and no file is there; install it into a new folder NEW with pip install --no-deps --target NEW "
                f"tensorquill=={__version__} and set {BINARY_ENV} to NEW/bin/{BINARY_NAME}")
    if (installed and not installed[3]
            and os.path.dirname(installed[0]) in map(os.path.normpath, _interpreter_folders())):
        return (f"{head}the tensorquill wheel's RECORD puts it at {installed[0]} and no file is there (uninstalling a "
                f"{BINARY_NAME} package of an earlier build removes it too), so reinstall it: {INSTALL_HINT}")
    if installed:
        from . import __version__

        recorded, moved = installed[0], installed[1]
        return (f"{head}the tensorquill wheel installed in {os.path.dirname(os.path.dirname(moved))} lists it, and no "
                f"file is at {recorded}, where its RECORD points, or at {moved}, where an install with --target moves "
                f"it unless {os.path.dirname(moved)} was there before; install it into a new folder NEW with pip "
                f"install --no-deps --target NEW tensorquill=={__version__} and set {BINARY_ENV} to "
                f"NEW/bin/{BINARY_NAME}")
    return (f"{head}this platform's tensorquill wheel has no built {BINARY_NAME} (only the wheels for Linux x86-64 and "
            f"arm64 and for macOS arm64 carry one, and an install for editing has none); build one from the "
            f"repository with {BUILD_HINT}")

PART_READS: list[dict[str, Any]] | None = None
PART_READS_ENV = "TENSORQUILL_JUDGE_READS"



def report_thresholds(options: Mapping[str, Any]) -> dict[str, Any]:
    """The thresholds a report lists as applied: the detector options (`THRESHOLD_NAMES`, `below_precision` among
    them) and every fixed constant the retired Rust detectors' report listed, by the same names.
    `read_server_report` reads `spike_sustain`."""
    six = {**_ev_thresholds.THRESHOLD_DEFAULTS,
           **{k: v for k, v in options.items() if k in _ev_thresholds.THRESHOLD_NAMES}}
    fixed = {
        "activation_dead_rise": _ev_common.ACT_DEAD_RISE, "activation_drift_factor": _ev_common.ACT_DRIFT_FACTOR,
        "activation_spike_factor": _ev_common.ACT_SPIKE_FACTOR,
        "attention_collapse_ratio": _ev_common.ATTN_COLLAPSE_RATIO,
        "attention_logit_factor": _ev_common.ATTN_LOGIT_FACTOR, "attention_min_history": _ev_common.ATTN_MIN_HISTORY,
        "attention_sustain": _ev_common.ATTN_SUSTAIN, "attention_uniform": _ev_common.ATTN_UNIFORM,
        "attention_uniform_rise": _ev_common.ATTN_UNIFORM_RISE, "attention_window": _ev_common.ATTN_WINDOW,
        "data_stall_steps": DATA_STALL_STEPS, "diversity_drop": _ev_common.DIVERSITY_DROP,
        "duplicate_window": DUPLICATE_WINDOW, "entropy_collapse_ratio": _ev_common.ENTROPY_COLLAPSE_RATIO,
        "entropy_gap": _ev_common.ENTROPY_GAP,
        "entropy_min_history": _ev_common.ENTROPY_MIN_HISTORY, "entropy_sustain": _ev_common.ENTROPY_SUSTAIN,
        "entropy_window": _ev_common.ENTROPY_WINDOW, "input_rise": INPUT_RISE, "input_share": INPUT_SHARE,
        "input_window": INPUT_WINDOW, "memory_growth_bytes": MEMORY_GROWTH_BYTES,
        "memory_growth_fraction": MEMORY_GROWTH_FRACTION, "memory_growth_readings": MEMORY_GROWTH_READINGS,
        "memory_reserved_fraction": MEMORY_RESERVED_FRACTION, "order_compare": ORDER_COMPARE,
        "order_min_batches": ORDER_MIN_BATCHES, "overload_jump": _ev_common.OVERLOAD_JUMP,
        "resume_lr_tolerance": _ev_steps.RESUME_LR_TOLERANCE, "scale_floor": _ev_common.SCALE_FLOOR,
        "scale_skip_run": _ev_common.SCALE_SKIP_RUN, "scheduler_slack": SCHEDULER_SLACK,
        "spike_factor": _ev_common.SPIKE_FACTOR,
        "spike_sustain": _ev_common.SPIKE_SUSTAIN, "spike_window": _ev_common.SPIKE_WINDOW,
        "stall_steps": _ev_common.STALL_STEPS,
        "throttle_reported": list(THROTTLE_REPORTED), "update_alpha": _ev_common.UPDATE_ALPHA,
    }
    return dict(sorted({**fixed, **six}.items()))


_SPELLED = ("nan", "inf", "-inf")


def _context_nulls(incident: dict[str, Any]) -> dict[str, Any]:
    """An incident whose scalar context (`scalars`) gives a value that is not finite as null, as the Rust report did:
    a rank's parts give the capture's spelling of one ("nan"), and its file a float, which a report carries as null
    either way."""
    context = incident.get("scalars")
    if isinstance(context, Mapping):
        incident["scalars"] = {
            name: ({key: (None if isinstance(value, str) and value in _SPELLED else value) for key, value in entry.items()}
                   if isinstance(entry, Mapping) else entry)
            for name, entry in context.items()}
    return incident


SENTENCE_CAP = 1000


def incident_sentence(incident: Mapping[str, Any]) -> str | None:
    """The words a summary gives `incident` (`evidence.incident_line`), at most `SENTENCE_CAP` characters, or None
    when they cannot be made from it (an incident the describing function cannot read): the report then carries the
    incident without a sentence, as a report from before the key did, and the rank's report is still made."""
    try:
        text = _ev_summary.incident_line(incident)
    except Exception:
        return None
    if not isinstance(text, str):
        return None
    return text if len(text) <= SENTENCE_CAP else text[:SENTENCE_CAP - 1] + "…"


def _with_sentence(incident: Mapping[str, Any]) -> dict[str, Any]:
    """The incident as a report carries it: its scalar context made safe (`_context_nulls`), its `sentence`, made
    from the evidence's own incident, before any value is made safe for the wire, and its `proven`: how its kind's
    rule has been proven (`kind_support.proven`: "gpu", "cpu" or "untested"), left out for a kind the table does
    not hold."""
    out = _context_nulls(dict(incident))
    sentence = incident_sentence(incident)
    if sentence is not None:
        out["sentence"] = sentence
    proven = _kind_support.proven(incident.get("kind"))
    if proven is not None:
        out["proven"] = proven
    return out


def report_from_evidence(
    evidence: Mapping[str, Any],
    *,
    attempt: int,
    last_step: int | None,
    steps: int,
    rebuilds: int = 0,
    moe_flagged: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One rank's report, as the server stores it as `rank=<rank>/incidents.json`, from the evidence of a
    `RankJudge` fed that rank's records (one-engine contract J5: the inverse of what `read_server_report`
    and `_report_evidence` read).

    `attempt` and `last_step` are those of the newest part the judge was fed, as its name gives them: what
    `read_server_report` calls current, and what the intake compares with the store (I5, I5b). `steps` is
    how many records were judged (readers ask only whether it is 0), `rebuilds` how often the rank was
    judged again from its first part. `moe_flagged` is `{"samples", "last_step"}` of the MoE samples with
    an overloaded or dead expert (`RankJudge.moe_flagged`).

    The incidents are the evidence's own (with `class`, and `scalars` where a step had them), less any read
    from a status, which a report never holds. Each carries `sentence`: the line a summary prints for it
    (`incident_sentence`), for a reader of the server, which serves the report as it is stored, and `proven`, how
    its kind's rule has been proven (`kind_support`), which readers of the evidence leave out too. A reader of the
    evidence leaves it out (`evidence.read_server_report`): it is made from the incident, so the evidence read back
    is what `build_evidence` gives and a summary of it makes its lines from the incident (the same words, but for
    `moe_imbalance` and `starved_experts`, which one rank's summary tells over several lines). `kind_checks` is the evidence's entry for each kind the report
    covers (`SERVER_KINDS`, listed under `checked`), `replica_drift`'s as `build_evidence` gives it for one
    rank; the other kinds are the reader's to work out from the status (`other_kind_checks`). The value is not
    made safe for the wire here: `report_body` does that."""
    incidents = [_with_sentence(i) for i in evidence.get("incidents") or ()
                 if isinstance(i, Mapping) and i.get("kind") not in _ev_all_ranks._STATUS_INCIDENT_KINDS]
    checks = evidence.get("kind_checks") or {}
    options: dict[str, Any] = {name: evidence[name] for name in ("overload_threshold", "starve_window", "starve_ratio")
                               if name in evidence}
    if isinstance(evidence.get("thresholds"), Mapping):
        options.update(evidence["thresholds"])
    report: dict[str, Any] = {
        "schema_version": 1,
        "source": "tensorquill-server",
        "engine": ENGINE,
        "run_id": evidence.get("run_id"),
        "rank": evidence.get("rank"),
        "attempt": attempt,
        "last_step": last_step,
        "steps": steps,
        "rebuilds": rebuilds,
        "checked": list(_ev_kinds.SERVER_KINDS),
        "not_checked": [dict(item) for item in evidence.get("not_checked") or ()],
        "kind_checks": {kind: dict(checks[kind]) for kind in _ev_kinds.SERVER_KINDS
                        if isinstance(checks.get(kind), Mapping)},
        "thresholds": report_thresholds(options),
        "moe_flagged": dict(moe_flagged) if moe_flagged is not None else {"samples": 0, "last_step": None},
        "memory": evidence.get("memory"),
        "head_trends": dict(evidence["head_trends"]) if evidence.get("head_trends") else None,
        "incidents": incidents,
    }
    for key in ("moe_source", "slices", *_ev_trends.MEASUREMENT_BLOCKS, "skipped_updates", "checkpoint_tensors",
                "resume_config", "microbatches"):
        if isinstance(evidence.get(key), Mapping) and evidence[key]:
            report[key] = dict(evidence[key])
    return report


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def wire_safe(value: Any) -> Any:
    """`value` as every reader of the server reads it back (I3b; serde_json's rules): a float that is not
    finite, and an integer a double cannot hold, as null (the Rust report wrote null for both); a string or a
    key with a lone surrogate (Python's `json` reads the escape of one into a string) with U+FFFD in its
    place, since the intake refuses the escape `json.dumps` would write for it. A tuple is a list, and a key
    that is not text is its `str`, as `json.dumps` writes it."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        try:
            float(value)
        except OverflowError:
            return None
        return value
    if isinstance(value, str):
        return _LONE_SURROGATE.sub("\ufffd", value)
    if isinstance(value, Mapping):
        return {wire_safe(key if isinstance(key, str) else json.dumps(key)): wire_safe(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire_safe(item) for item in value]
    return wire_safe(str(value))


def _bounded_report(made: Mapping[str, Any], cap: int) -> tuple[dict[str, Any], bytes, int]:
    """`made`, trimmed so its JSON body fits inside `cap` bytes: keeps at least one incident per `(kind, class)`
    (preserving every fired failure kind and severity class), then as many earliest incidents as fit, recording
    the omitted count in `not_checked` so readers never read healthier than the data. When trimming must drop
    every incident of a kind to fit `cap`, that kind is named on the `report_size` `not_checked` entry and its
    `kind_checks` entry is marked `unavailable` so no reader lists a dropped kind as checked."""
    incidents = made.get("incidents")
    if not isinstance(incidents, list) or not incidents:
        return dict(made), report_body(made), 0
    total = len(incidents)
    seen: set[tuple[Any, Any]] = set()
    essential_idx: list[int] = []
    extra_idx: list[int] = []
    for idx, item in enumerate(incidents):
        key = (item.get("kind"), item.get("class")) if isinstance(item, Mapping) else (None, None)
        if key not in seen:
            seen.add(key)
            essential_idx.append(idx)
        else:
            extra_idx.append(idx)
    original_kinds = list(dict.fromkeys(
        item["kind"] for item in incidents
        if isinstance(item, Mapping) and isinstance(item.get("kind"), str)
    ))
    base_not_checked = [dict(item) for item in (made.get("not_checked") or ()) if isinstance(item, Mapping)]
    base_kind_checks = made.get("kind_checks")

    def build(keep_indices: list[int]) -> tuple[dict[str, Any], bytes]:
        kept_set = set(keep_indices)
        kept = [incidents[i] for i in range(total) if i in kept_set]
        omitted = total - len(kept)
        kept_kinds = {
            item["kind"] for item in kept
            if isinstance(item, Mapping) and isinstance(item.get("kind"), str)
        }
        dropped_kinds = [kind for kind in original_kinds if kind not in kept_kinds]
        not_checked = [*base_not_checked]
        if omitted > 0:
            entry: dict[str, Any] = {
                "check": "report_size",
                "reason": "report_over_cap",
                "detail": f"{omitted} of {total} incidents omitted to fit the intake's {cap} byte limit",
            }
            if dropped_kinds:
                entry["kinds"] = dropped_kinds
            not_checked.append(entry)
        doc = {**made, "incidents": kept, "not_checked": not_checked}
        if dropped_kinds and isinstance(base_kind_checks, Mapping):
            kind_checks = dict(base_kind_checks)
            for kind in dropped_kinds:
                check = kind_checks.get(kind)
                if isinstance(check, Mapping) and check.get("value") != "unavailable":
                    kept_fields = {
                        k: v for k, v in check.items()
                        if k not in ("value", "note", "check", "reason")
                    }
                    kind_checks[kind] = {
                        "value": "unavailable",
                        **kept_fields,
                        "check": "report_size",
                        "reason": "report_over_cap",
                    }
            doc["kind_checks"] = kind_checks
        if omitted > 0:
            doc["incidents_omitted"] = omitted
        return doc, report_body(doc)

    lo, hi = 0, len(extra_idx)
    best_doc, best_body = build(essential_idx)
    if len(best_body) > cap:
        elo, ehi = 1, len(essential_idx) - 1
        best_doc, best_body = build([])
        while elo <= ehi:
            mid = (elo + ehi) // 2
            doc, body = build(essential_idx[:mid])
            if len(body) <= cap:
                best_doc, best_body = doc, body
                elo = mid + 1
            else:
                ehi = mid - 1
        return best_doc, best_body, total - len(best_doc["incidents"])
    while lo <= hi:
        mid = (lo + hi) // 2
        doc, body = build(essential_idx + extra_idx[:mid])
        if len(body) <= cap:
            best_doc, best_body = doc, body
            lo = mid + 1
        else:
            hi = mid - 1
    return best_doc, best_body, total - len(best_doc["incidents"])


def report_body(document: Mapping[str, Any]) -> bytes:
    """A report or a cross-rank object as the bytes of one PUT: strict JSON in UTF-8, made safe by `wire_safe`."""
    return json.dumps(wire_safe(document), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


_OBSERVATION_KEYS = ("v", "launch", "group", "device", "projection", "signature", "params", "unread", "settings")
_PARAMETER_KEYS = ("fp", "sig", "shape", "dtype")
_IDENTITY = ("schema_version", "run_id", "rank", "attempt", "step")


def _replica_part(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the replica comparison reads of a record: its identity, its gathered spread (`replica_spread*`) and its
    observation with only the keys the comparison reads."""
    part = {key: value for key, value in record.items()
            if key in _IDENTITY or (key.startswith("replica") and key != "replica")}
    mark = record.get(COLUMNS_NOT_READ)
    if isinstance(mark, ColumnsNotRead) and "extra_json" in mark:
        part[COLUMNS_NOT_READ] = ColumnsNotRead(extra_json=mark["extra_json"])
    observation = record.get("replica")
    if isinstance(observation, Mapping):
        kept = {key: observation[key] for key in _OBSERVATION_KEYS if key in observation}
        if isinstance(kept.get("params"), Mapping):
            kept["params"] = {name: ({key: row[key] for key in _PARAMETER_KEYS if key in row}
                                     if isinstance(row, Mapping) else row) for name, row in kept["params"].items()}
        part["replica"] = kept
    elif "replica" in record:
        part["replica"] = observation
    return part


def _observed(record: Mapping[str, Any]) -> bool:
    return _ev_replica._observation(record) is not None or _ev_common._held_spread_table(record) is not None


def _hashed(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """A record's batch, as `_hashed_steps` reads it, with nothing else: None when it drew no hashed batch."""
    data = record.get("data")
    if not isinstance(data, Mapping) or not isinstance(data.get("batch_hash"), str) or not data.get("batch_hash"):
        return None
    return {"run_id": record.get("run_id"), "rank": record.get("rank", 0), "attempt": record.get("attempt", 0),
            "step": record["step"],
            "data": {key: data[key] for key in ("batches", "batch_hash", "data_rank") if key in data}}


_GENERATIONS = iter(range(1, 2**62))


class RankCross:
    """What one rank gives its run's cross-rank object (contract J6), kept between looks: its last
    `DUPLICATE_WINDOW` steps with a batch hash, as `detect_duplicate_batches` reads them (the effective run's, in
    step order), and the records holding a replica observation or a gathered spread that its run's comparison
    has not taken yet (`pending`), each with only what the comparison reads (`_replica_part`). The comparison
    (`RunReplica`) keeps the observations it was given, so a rank keeps none.

    `feed` takes the records of the rank's next part, as its `RankJudge` takes them forward (a feed the judge took
    forward never replaces a step, so the window is appended to). `whole` makes one from every part of the rank,
    the attempts resolved over all of them as `resolve_attempts` resolves them, one part's records alive at a
    time. A new one has a new `generation`, which tells the run's comparison to forget the rank's earlier
    observations first. `names` are the parts it was fed, `newest` the attempt and last step of the newest of
    them (what its share of the object covers), `attempts` each attempt's steps and launches (`progress`)."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.generation = next(_GENERATIONS)
        self.hashed: deque[tuple[int, int, str]] = deque(maxlen=DUPLICATE_WINDOW)
        self.pending: list[dict[str, Any]] = []
        self.names: set[str] = set()
        self.attempts: dict[Any, list[Any]] = {}
        self.unread: dict[str, list[int]] = {}
        self.unread_low: dict[Any, int] = {}
        self.unread_steps: set[int] = set()
        self.probe_pending: list[dict[str, Any]] = []
        self.slices = _ev_whole.RankSlices(rank)

    def reached(self, record: Mapping[str, Any]) -> None:
        step = record["step"]
        if not isinstance(step, int):
            return
        self.note_unread([record], "extra_json")
        held = self.attempts.setdefault(record.get("attempt", 0), [step, step, set()])
        held[0], held[1] = min(held[0], step), max(held[1], step)
        observation = _ev_replica._observation(record)
        if observation is not None and isinstance(observation.get("launch"), str):
            held[2].add(observation["launch"])

    def note_unread(self, records: Iterable[Mapping[str, Any]], column: str) -> None:
        """Counts the records of `records` whose `column` the store's reader could not read (`unread`), and keeps
        what `_hold_back` reads of each such extra_json row (`unread_low`, `unread_steps`)."""
        for record in records:
            mark, step = record.get(COLUMNS_NOT_READ), record.get("step")
            if isinstance(mark, ColumnsNotRead) and column in mark and isinstance(step, int):
                seen = self.unread.setdefault(column, [0, step, step])
                seen[0], seen[1], seen[2] = seen[0] + 1, min(seen[1], step), max(seen[2], step)
                if column == "extra_json":
                    attempt = record.get("attempt", 0)
                    low = self.unread_low.get(attempt)
                    if low is None or step < low:
                        self.unread_low[attempt] = step
                    self.unread_steps.add(step)

    def progress(self) -> list[tuple[int, int, frozenset[str]]]:
        """Each attempt's first step, newest step and launches, in the order the attempts came."""
        return [(first, newest, frozenset(launches)) for first, newest, launches in self.attempts.values()]

    def feed(self, records: Iterable[Mapping[str, Any]], name: str | None = None) -> None:
        training = [r for r in records if not is_scalar_record(r) and r.get("rank", 0) == self.rank]
        for record in training:
            self.reached(record)
        resolved = _ev_records.resolve_attempts(training)
        self.hashed.extend(_hashed_steps(resolved).get(self.rank, []))
        self.note_unread(resolved, "data_json")
        self.pending.extend(_replica_part(r) for r in training if _observed(r))
        self.probe_pending.extend(_ac.probe_part(r) for r in training if _ac.wanted(r))
        self.slices.feed(training)
        if name is not None:
            self.names.add(name)

    @classmethod
    def whole(cls, rank: int, chunks: Iterable[tuple[str, Iterable[Mapping[str, Any]]]]) -> "RankCross":
        """Every part of a rank, as `(name, records)` in the store's order: the batches are kept (each with only its
        hash, share and identity) and each attempt's first step, so that the attempts are resolved over the whole
        rank once every part was read; the observations go to `pending` as they come."""
        built = _Whole(rank)
        for name, records in chunks:
            built.add(name, records)
        return built.finish()


class RunReplica(_ev_replica._ReplicaObservations):
    """One run's replica comparison kept between looks (`compare_replicas`'s rules, `_ReplicaObservations`), given
    each rank's observations as they come (`take`), and able to forget a rank (`forget`) that is judged again.

    What a look costs is what is new: each launch and step's share of the result (`_cell`) is kept, and made again
    only when an observation or a gathered spread of that launch and step came; the result is then put together
    from the kept shares (a sort of every step entry).

    **A final step.** A launch and step none of whose entries is `not_established` is final once every rank that
    could still give it an observation cannot: each rank that observed under its launch or is missing from one of
    its groups and has not given it is past that step within that launch (`_past`: judged from the rank's attempts,
    `progress`, as `compare_replicas` keys a step by its launch, never from another attempt's newest step) or has
    ended (`ended`: its state in the run's status is `finished` or `capture_stopped`). Its observations are then let go: each is kept as a 16-byte digest, and of
    the step only what its share is made from: each complete group's comparison of fingerprints (`facts` and the
    spreads of the parameters that drifted), each insufficient group's entry and the attribution entries. A
    gathered spread that changes what such a step's groups cover (one that arrives late, or one a rank gave
    before it was judged again) makes its share again from what is kept. A step missing a rank that may still
    come keeps its observations (all of them, for a rank that sends no record at all until the run ends).

    A rank judged again (`forget`, then `take` of all its records, then `settle`) that gives a final step the same
    observation leaves it final; an observation that differs, or one for a final step that a missing rank was
    thought past, or a final step a rank no longer gives, sets `spoiled`: the comparison must then be made again
    from every rank's records (`Judge` limits how often).

    Measured on an M1 Pro, Nov 30, 2026: see the README's section on serving a store."""

    def __init__(self, tolerance: float) -> None:
        super().__init__(tolerance)
        self.probes = _ac.ProbeCompare()
        self.shares: dict[tuple[Any, int], Any] = {}
        self.touched: set[tuple[Any, int]] = set()
        self.final: set[tuple[Any, int]] = set()
        self.parts: dict[tuple[Any, int], tuple[list[tuple[Any, ...]], list[dict[str, Any]]]] = {}
        self.observing: dict[Any, set[int]] = {}
        self.rank_covers: dict[int, dict[Any, dict[str, set[str]]]] = {}
        self.forgotten: dict[int, set[tuple[Any, int]]] = {}
        self.covers_before: dict[Any, Any] = {}
        self.progress: dict[int, list[tuple[int, int, frozenset[str]]]] = {}
        self.after: dict[Any, set[Any]] = {}
        self.ended: set[int] = set()
        self.spoiled = False

    def _observed_again(self, key: tuple[Any, int]) -> None:
        """An observation of the step changed: its share is made again, which a final step cannot be."""
        if key in self.final:
            self.spoiled = True
        self.touched.add(key)

    def _covered_again(self, scope_key: Any) -> None:
        """What a gathered spread covers at a launch, group and step changed: that step's share is made again (a
        final step's from what is kept)."""
        if scope_key[0] is not None:
            self.touched.add((scope_key[0][0], scope_key[1]))

    def take(self, rank: int, records: Iterable[Mapping[str, Any]]) -> None:
        """One rank's next records (`_replica_part` of each, in the rank's order)."""
        given = _ev_replica._ReplicaObservations(self.tolerance)
        given.keeps = self.keeps
        given.feed(records)
        for key, seen in given.cells.items():
            for number, observation in seen.items():
                self.observing.setdefault(key[0], set()).add(number)
                if key in self.final:
                    if self.cells[key].get(number) == _digest(observation):
                        self.forgotten.get(number, set()).discard(key)
                    else:
                        self.spoiled = True
                    continue
                self._observed_again(key)
                self.cells.setdefault(key, {})[number] = observation
        for key, held in given.covers.items():
            mine = self.rank_covers.setdefault(rank, {}).setdefault(key, {"covered": set(), "over": set()})
            total = self.covers.setdefault(key, {"covered": set(), "over": set()})
            before = {part: set(total[part]) for part in ("covered", "over")}
            for part in ("covered", "over"):
                mine[part] |= held[part]
                total[part] |= held[part]
            if total != before and key not in self.covers_before:
                self._covered_again(key)
        for key, ranks in given.aside.items():
            self.aside.setdefault(key, set()).update(ranks)
        for number, held in given.unread_over.items():
            _ev_replica._note_unread_over(self.unread_over, number, held["steps"], held["rows"], held["count"],
                                          held["first"], held["last"])
        self.legacy.extend(given.legacy)
        self.made = None

    def forget(self, rank: int) -> None:
        """Everything the rank gave, as if it had given nothing; its final steps wait for it to give them again
        (`settle`)."""
        for key in [key for key, seen in self.cells.items() if rank in seen]:
            if key in self.final:
                self.forgotten.setdefault(rank, set()).add(key)
                continue
            self._observed_again(key)
            del self.cells[key][rank]
            if not self.cells[key]:
                del self.cells[key]
                self.shares.pop(key, None)
        for ranks in self.observing.values():
            ranks.discard(rank)
        for key in [key for key in self.keeps if key[1] == rank]:
            del self.keeps[key]
        for key in list(self.aside):
            self.aside[key].discard(rank)
            if not self.aside[key]:
                del self.aside[key]
        self.legacy = [entry for entry in self.legacy if entry.get("rank") != rank]
        self.unread_over.pop(rank, None)
        for key in self.rank_covers.pop(rank, {}):
            if key not in self.covers_before:
                self.covers_before[key] = copy.deepcopy(self.covers.get(key))
            others = [mine[key] for mine in self.rank_covers.values() if key in mine]
            if others:
                self.covers[key] = {part: set().union(*(o[part] for o in others)) for part in ("covered", "over")}
            else:
                self.covers.pop(key, None)
        self.made = None

    def settle(self) -> None:
        """After the ranks forgotten were given their records again: a final step one of them did not give again
        spoils the comparison; a gathered spread that now covers otherwise makes its step's share again."""
        for keys in self.forgotten.values():
            for key in keys:
                self.spoiled = True
                self.touched.add(key)
        self.forgotten = {}
        for key, before in self.covers_before.items():
            if self.covers.get(key) != before:
                self._covered_again(key)
        self.covers_before = {}

    def look_at(self, progress: Mapping[int, list[tuple[int, int, frozenset[str]]]], ended: Iterable[int]) -> None:
        """How far each rank's attempts reached (`RankCross.progress`), and the ranks that ended: what makes a step
        final. The order of launches is read from the attempts too (`_launch_order`)."""
        if dict(progress) != self.progress or set(ended) != self.ended:
            self.progress, self.ended = dict(progress), set(ended)
            self.after = _launch_order(self.progress)
            self.made = None

    def _past(self, rank: int, launch: Any, step: int) -> bool:
        """Whether the rank can no longer give an observation for this launch and step, as `compare_replicas` keys
        them: a step's observations are compared by launch, and only the rank's first attempt that observed under a
        launch keeps it (the rows of a later attempt under it are set aside). So: the rank ended; or its attempt that
        keeps the launch reached past the step (an attempt's rows come in step order); or, for a rank none of whose
        attempts named the launch, it observed under a launch known to come after it (`_launch_order`). Nothing else
        counts: not another attempt's newest step, not an attempt that named no launch however far it went (it may
        still be under this launch), and not the order in which launches reached the comparison."""
        if rank in self.ended:
            return True
        attempts = self.progress.get(rank) or []
        for first, newest, launches in attempts:
            if launch in launches:
                return newest > step
        later = self.after.get(launch, set())
        return any(other in later for _, _, launches in attempts for other in launches)

    def _cell(self, launch: Any, step: int, seen: Mapping[int, Mapping[str, Any]]) -> Any:
        key = (launch, step)
        if key in self.final:
            if key in self.touched:
                self.shares[key] = self._from_parts(key)
                self.touched.discard(key)
            return self.shares[key]
        if key not in self.shares or key in self.touched:
            self.shares[key] = super()._cell(launch, step, seen)
            self.touched.discard(key)
        share = self.shares[key]
        entries = share[0]
        if entries and all(e.get("coverage") in ("complete", "insufficient") for e in entries):
            waiting = set(self.observing.get(launch, ())) | {rank for e in entries for rank in e.get("missing", ())}
            if all(self._past(rank, launch, step) for rank in waiting - set(seen)):
                self._finalize(key, seen, share)
        return share

    def _finalize(self, key: tuple[Any, int], seen: Mapping[int, Mapping[str, Any]], share: Any) -> None:
        launch, step = key
        parts: list[tuple[Any, ...]] = []
        for entry in share[0]:
            if entry.get("coverage") == "insufficient":
                parts.append(("insufficient", entry))
                continue
            group = tuple(entry["group"])
            members = {rank: o for rank, o in seen.items() if tuple(o.get("group") or ()) == group}
            facts, drifted = _ev_replica._compare_one_group(members, self.tolerance)
            parts.append(("complete", group, facts, drifted))
        self.parts[key] = (parts, list(share[2]))
        self.final.add(key)
        self.cells[key] = {number: _digest(observation) for number, observation in seen.items()}

    def _from_parts(self, key: tuple[Any, int]) -> Any:
        """A final step's share made again from what was kept of it, with what the gathered spreads cover now: as
        `_ReplicaObservations._cell` makes it."""
        launch, step = key
        parts, attribution = self.parts[key]
        steps: list[dict[str, Any]] = []
        raised: list[dict[str, Any]] = []
        details: dict[tuple[Any, ...], dict[str, Any]] = {}
        for part in parts:
            if part[0] == "insufficient":
                steps.append(part[1])
                continue
            _, group, facts, drifted = part
            decided = self.covers.get(((launch, group), step), {}).get("covered", set())
            entry: dict[str, Any] = {"launch": launch, "group": list(group), "step": step}
            steps.append({**entry, "coverage": "complete", **({"gathered": sorted(decided)} if decided else {}), **facts})
            mine = [name for name in facts.get("drift_parameters", ()) if name not in decided]
            if mine:
                raised.append({"step": step, "parameters": mine, "source": "replica", "launch": launch, "group": list(group)})
                details[(step, launch, group)] = {name: drifted[name] for name in mine}
        return steps, raised, list(attribution), details

    def current(self) -> dict[str, Any]:
        """The result, not copied: a caller only reads it."""
        if self.made is None:
            self.made = self._compare()
        return self.made[0]


def _launch_order(progress: Mapping[int, list[tuple[int, int, frozenset[str]]]]) -> dict[Any, set[Any]]:
    """Which launches are known to come after which: a launch id is a random nonce (`tracker.new_launch`) and carries
    no time, so the order is read from the ranks' attempts, in the order each rank's attempts came (the store's
    attempt order): a launch named by a later attempt of a rank comes after one named by an earlier attempt of the
    same rank, and so on through the ranks (each launch's set holds every launch reached that way). Launches no
    rank names in two attempts are not ordered."""
    after: dict[Any, set[Any]] = {}
    for attempts in progress.values():
        named = [launches for _, _, launches in attempts if launches]
        for index, earlier in enumerate(named):
            for later in named[index + 1:]:
                for one in earlier:
                    after.setdefault(one, set()).update(other for other in later if other not in earlier)
    changed = True
    while changed:
        changed = False
        for one, laters in after.items():
            more = set().union(*(after.get(other, set()) for other in laters)) - laters - {one}
            if more:
                laters |= more
                changed = True
    return after


def _digest(observation: Any) -> bytes:
    """An observation as 16 bytes that tell it from another, kept for a final step in its place."""
    return hashlib.blake2b(json.dumps(observation, sort_keys=True, default=repr, allow_nan=True).encode("utf-8", "surrogatepass"),
                           digest_size=16).digest()


def _duplicates(ranks: Mapping[int, RankCross]) -> tuple[dict[str, Any] | None, list[int]]:
    records = [{"rank": rank, "step": step, "data": {"batches": 1, "batch_hash": digest, "data_rank": share}}
               for rank, cross in sorted(ranks.items()) for step, share, digest in cross.hashed]
    found = detect_duplicate_batches(records)
    return ({k: v for k, v in found.items() if k != "kind"} if found else None), _ranks_compared(_hashed_steps(records))


def _object(ranks: Mapping[int, RankCross], replica: RunReplica, tolerance: float) -> dict[str, Any]:
    duplicates, compared = _duplicates(ranks)
    result = dict(replica.current())
    if "legacy" in result:
        result["legacy"] = sorted(result["legacy"], key=lambda entry: (entry["step"], entry["rank"]))
    replica_object = _ev_replica._replica_object(result, tolerance)
    unread = {str(rank): {column: {"records": count, "first_step": first, "last_step": last,
                                   "kinds": [_ev_checks.CROSS_RANK_COLUMNS[column]]}
                          for column, (count, first, last) in sorted(cross.unread.items())}
              for rank, cross in sorted(ranks.items()) if cross.unread}
    if unread:
        replica_object["columns_not_read"] = unread
        _hold_back(replica_object, ranks)
    probes = getattr(replica, "probes", None)
    if probes is not None and probes.asked():
        replica_object["probe"] = _probe_object(probes, replica, ranks)
    return {"duplicate_batches": duplicates, "ranks_compared": compared, "replica": replica_object}


def _with_whole(made: dict[str, Any], ranks: Mapping[int, RankCross], *, stops: Mapping[int, int] | None = None,
                ended: Iterable[int] = ()) -> dict[str, Any]:
    """`made` with the newest whole values of the ranks' slices under `replica.whole_norms`
    (`evidence_whole.newest_whole`, given the steps at which ranks' captures stopped and the ranks that ended), or as
    it is when no rank labels a slice."""
    whole = _ev_whole.newest_whole({rank: cross.slices for rank, cross in ranks.items()}, stops=stops, ended=ended)
    if whole is not None:
        made["replica"][_ev_whole.WHOLE_CHECK] = whole
    return made


def _probe_object(probes: _ac.ProbeCompare, replica: RunReplica, ranks: Mapping[int, RankCross]) -> dict[str, Any]:
    """The activation compare's result for the cross-rank object. The steps that are final now (as the replica
    comparison tells a rank past a step, `RunReplica._past`; for a record that names no launch, any attempt of the
    rank past the step) are folded and let go first. A difference whose comparison needed a row the store's reader
    could not read (extra_json, where `replica_probe` travels) is withheld by `_hold_back`'s rule (`_Gaps.rows`): the
    comparison at launch L, group G and step S reads every rank's rows at S and, for each rank of G, the rows of its
    attempts before the one keeping L. The result is bounded (`activation_compare.bounded`), and carries, for the
    server's run state, the `not_checked` entry the kind's check gives where it is unavailable."""
    gaps = _Gaps(ranks)

    def rows(incident: Mapping[str, Any]) -> list[dict[str, Any]]:
        group = incident.get("group")
        return gaps.rows(incident.get("launch"), list(group) if isinstance(group, list) else None,
                         incident.get("step")) if gaps.ranks else []

    def past(rank: int, launch: Any, step: int) -> bool:
        if launch is not None:
            return replica._past(rank, launch, step)
        return rank in replica.ended or any(newest > step for _, newest, _ in replica.progress.get(rank) or ())

    probes.finalize(past, rows)
    return _ac.status_section(probes.result(rows))


class _Gaps:
    """For `_hold_back`: each rank's rows whose extra_json was not read, as the comparison of one launch, group and
    step would have read them (`_ReplicaObservations.feed`). Made once a look from what each `RankCross` kept as its
    rows were noted, so that each entry's check costs a constant per rank with such rows, however many rows."""

    def __init__(self, ranks: Mapping[int, RankCross]) -> None:
        self.ranks: dict[int, tuple[RankCross, list[Any], dict[Any, int]]] = {}
        for rank, cross in ranks.items():
            if not cross.unread_steps:
                continue
            order = list(cross.attempts)
            lowest: list[Any] = [None]
            for attempt in order:
                low, held = cross.unread_low.get(attempt), lowest[-1]
                lowest.append(low if held is None or (low is not None and low < held) else held)
            keeper: dict[Any, int] = {}
            for at, attempt in enumerate(order):
                for launch in cross.attempts[attempt][2]:
                    keeper.setdefault(launch, at)
            self.ranks[rank] = (cross, lowest, keeper)

    def rows(self, launch: Any, group: list[int] | None, step: Any) -> list[dict[str, Any]]:
        """The rows not read that the comparison of `launch`, `group` (None: not known, so every rank may be in it)
        and `step` reads: a row at `step`, of any rank, of any attempt (with its extra_json not read, it may have held
        a gathered spread covering the step, which a reader takes from extra_json too, so none is known to be set
        aside); and, of a rank of the group, the lowest row of an attempt before the one keeping `launch` for it (it
        may have named the launch first)."""
        found: list[dict[str, Any]] = []
        for rank, (cross, lowest, keeper) in sorted(self.ranks.items()):
            kept = keeper.get(launch)
            if step in cross.unread_steps:
                found.append({"rank": rank, "column": "extra_json", "step": step})
            elif kept is not None and (group is None or rank in group) and lowest[kept] is not None:
                found.append({"rank": rank, "column": "extra_json", "step": lowest[kept]})
        return found


def _hold_back(replica_object: dict[str, Any], ranks: Mapping[int, RankCross]) -> None:
    """Raises no drift from the ranks' observations at a launch, group and step whose comparison needed a row the
    store's reader could not read (extra_json), and lists the steps that row left not compared. What the comparison
    at launch L, group G and step S reads (`_ReplicaObservations.feed`, `_Gaps.rows`): every rank's rows at step S,
    which hold the observations and any gathered spread that covers the step (a row whose extra_json was not read may
    hold one, since a reader takes `replica_spread` and its scope from extra_json too, so it always counts); and, for
    each rank of G, the rows of attempts that came before the one keeping L for it (one of them may have named L first:
    `fixtures/replica/no_incident_cases.json`, `launch_read_from_an_earlier_start`). A row not read anywhere else
    never counts. Each drift withheld moves from `replica_drift` to `not_raised` (its `attribution` with it), and
    each step entry left insufficient or not established by such a row is listed under `not_compared_unread`, each
    with `not_read`: the rank, the column and the step of each row."""
    gaps = _Gaps(ranks)
    if not gaps.ranks:
        return
    kept, held = [], []
    for entry in replica_object.get("replica_drift") or ():
        if isinstance(entry, Mapping) and entry.get("source") == "replica":
            group = entry.get("group")
            rows = gaps.rows(entry.get("launch"), list(group) if isinstance(group, list) else None, entry.get("step"))
            (held if rows else kept).append({**entry, "not_read": rows} if rows else entry)
        else:
            kept.append(entry)
    if held:
        replica_object["replica_drift"] = kept
        replica_object["not_raised"] = held + list(replica_object.get("not_raised") or ())
        gone = {(e.get("step"), e.get("launch"), tuple(e.get("group") or ())) for e in held}
        if isinstance(replica_object.get("attribution"), list):
            replica_object["attribution"] = [
                e for e in replica_object["attribution"] if not isinstance(e, Mapping)
                or (e.get("step"), e.get("launch"), tuple(e.get("group") or ())) not in gone]
    open_steps = []
    for entry in replica_object.get("steps") or ():
        if not isinstance(entry, Mapping) or entry.get("coverage") not in ("insufficient", "not_established"):
            continue
        group = entry.get("group")
        rows = gaps.rows(entry.get("launch"), list(group) if isinstance(group, list) else None, entry.get("step"))
        if rows:
            open_steps.append({**entry, "not_read": rows})
    if open_steps:
        replica_object["not_compared_unread"] = open_steps


def cross_rank_object(ranks: Mapping[int, RankCross], tolerance: float) -> dict[str, Any]:
    """The run's cross-rank object as the intake takes it (I6) and a status carries it, from each rank's
    `RankCross` (whose pending observations it takes): `duplicate_batches` without its `kind` (None when nothing
    is duplicated), `ranks_compared` always, and `replica`, every rank's observations compared (`compare_replicas`)
    as the server's status object (`v`, `tolerance`; empty lists for a run without observations, as the Rust
    server wrote it), with `legacy` in step order. The judge keeps a `RunReplica` a run instead, and adds
    `covers` (`Judge`)."""
    replica = RunReplica(tolerance)
    for rank, cross in sorted(ranks.items()):
        replica.take(rank, cross.pending)
        replica.probes.take(rank, cross.probe_pending)
        cross.pending, cross.probe_pending = [], []
    return _with_whole(_object(ranks, replica, tolerance), ranks)


def _within_cap(made: dict[str, Any]) -> tuple[dict[str, Any], bytes, bool]:
    """The object and its body, and whether it is within the intake's cap. Over it, the whole values are cut first to the
    line that says they were not sent (`evidence_whole.not_sent`), then the activation compare is cut to
    a stub (`PROBE_STUB` bytes: its counts, spans and first incident); where the stub does not fit either, to
    the line that says it was not sent (`activation_compare.not_sent`, at most about 170 bytes: the kind unavailable,
    the run degraded, and the first incident's kind and step if one was raised); and where not even that fits, it is
    left out (the judge says so in its log; a reader then reads the kind as not configured). So it is never what costs
    the run its replica comparison. Only if the object is over the cap without it is the comparison left out
    (`Judge._not_made`), and the object returned then is the one with the stub, which fits beside what is kept."""
    body = _object_body(made)
    whole = made["replica"].get(_ev_whole.WHOLE_CHECK)
    if len(body) > INTAKE_CAP and isinstance(whole, dict):
        made = {**made, "replica": {**made["replica"], _ev_whole.WHOLE_CHECK: _ev_whole.not_sent(whole)}}
        body = _object_body(made)
    probe = made["replica"].get("probe")
    if len(body) <= INTAKE_CAP or not isinstance(probe, dict):
        return made, body, len(body) <= INTAKE_CAP
    stub = {**made, "replica": {**made["replica"], "probe": _ac.bounded(probe, PROBE_STUB)}}
    body = _object_body(stub)
    if len(body) <= INTAKE_CAP:
        return stub, body, True
    for smaller in (_ac.not_sent(probe), None):
        replica = {**made["replica"], "probe": smaller} if smaller is not None else {
            k: v for k, v in made["replica"].items() if k != "probe"}
        if len(_object_body({**made, "replica": replica})) <= INTAKE_CAP:
            out = {**made, "replica": replica}
            return out, _object_body(out), True
    return stub, body, False


def _object_body(document: Mapping[str, Any]) -> bytes:
    """`report_body`, without its walk over every value when the object holds nothing it changes (a large replica
    object is mostly plain numbers)."""
    try:
        return json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeEncodeError):
        return report_body(document)


_SERVER_NOT_CHECKED = (
    {"check": "flight_recorder", "kinds": ["collective_hang", "collective_desync"],
     "reason": "PyTorch's Flight Recorder dumps stay on the training nodes; python -m tensorquill reads them"},
    {"check": "traincheck", "kinds": ["traincheck_violation"],
     "reason": "TrainCheck's results are not sent to the server; python -m tensorquill reads them"},
)


INTAKE_CAP = 64 * 1024 * 1024
PROBE_STUB = 64 * 1024


class _Rank:
    """What the judge keeps of one rank between looks: its `RankJudge` and `RankCross` (None until it is judged, and
    again once dropped), the names of the parts they were fed (relative to the rank's folder; a part is immutable,
    so a name read is never read again), how often the rank was judged again from its first part for a
    `"start_over"`, whether a report is still to be handed over, and the parts its judge raised on (`bad`, with
    each one's size and time then: tried again once either changes)."""

    __slots__ = ("judge", "cross", "read", "rebuilds", "pending", "skipped", "skipped_at", "bad", "waits_at")

    def __init__(self) -> None:
        self.judge: _ev_rank.RankJudge | None = None
        self.cross: RankCross | None = None
        self.read: set[str] = set()
        self.rebuilds = 0
        self.pending = False
        self.skipped: set[str] | None = None
        self.skipped_at: tuple[int, int] | None = None
        self.bad: dict[str, tuple[int, int] | None] = {}
        self.waits_at: str | None = None

    def drop(self) -> None:
        """Forget what was judged: the rank is judged again from its first part at the next look."""
        self.judge, self.cross, self.read = None, None, set()


class _Run:
    """What the judge keeps of one run between looks: its replica comparison, the generation of each rank's
    `RankCross` it was given, and when its cross-rank object may be made next (`Judge`)."""

    __slots__ = ("replica", "given", "next_at", "took", "remakes", "remake_look", "last_remake", "last_made",
                 "pending_sent")

    def __init__(self, tolerance: float) -> None:
        self.replica = RunReplica(tolerance)
        self.given: dict[int, int] = {}
        self.next_at = 0.0
        self.took = 0.0
        self.remakes = 0
        self.remake_look = 0
        self.last_remake = -(10**9)
        self.last_made: dict[str, Any] | None = None
        self.pending_sent = False


class _Stopped(Exception):
    """A stop asked while a look reads a rank: the look ends at the next part."""


def _checked_thresholds(given: Mapping[str, Any]) -> dict[str, Any]:
    """The detector options given, refused as the server's `--thresholds` refuses them: a key that is not one of
    the six, or a value the detectors refuse (`check_thresholds`)."""
    unknown = sorted(set(given) - set(_ev_thresholds.THRESHOLD_NAMES))
    if unknown:
        raise ValueError(f"unknown thresholds: {', '.join(map(str, unknown))}")
    _ev_thresholds.check_thresholds(**given)
    return dict(given)


def _address_parts(address: str) -> tuple[str, int]:
    host, _, port = address.rpartition(":")
    return host.strip("[]"), int(port)


def _stat(path: Path) -> tuple[int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_size, found.st_mtime_ns


def _regular(part: Path) -> None:
    """Raise `OSError` unless the part is a regular file, looked at without opening it (`stat`): a folder of a
    part's name reads as no record, and a FIFO's open waits for a writer with no limit. `_open_part` asks this
    first, and every part is opened through it: by `Judge._read` (each part fed, the first look's, a rebuild's, and
    a rank left alone that is read for its run's object, `_read_records`) and by a rebuild's footer read
    (`_read_footer`); the first through `_part_buffer`."""
    found = os.stat(part)
    if not stat.S_ISREG(found.st_mode):
        raise OSError(f"{part.name} is not a regular file")


def _open_part(part: Path) -> Any:
    """A part opened for reading after `_regular`, and opened so that it cannot wait (`O_NONBLOCK`, which a regular
    file ignores), its own kind checked again on what was opened: the file `_part_buffer` and `_read_footer` read."""
    _regular(part)
    descriptor = os.open(part, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(f"{part.name} is not a regular file")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _part_buffer(part: Path) -> Any:
    """The whole of a part, read from the file `_open_part` opened into memory pyarrow allocated, as a
    `pyarrow.BufferReader`: pyarrow is handed no Python object when a part is read.

    Handed a Python file object, pyarrow reads it from its own I/O threads, and one of them often lets go of the file
    only after `read_table` has returned: in 71 of 300 reads in Linux (arm64) and 99 of 300 on macOS (pyarrow
    26.0.1, Python 3.12, Dec 4, 2026). Letting go takes the GIL, and a thread that asks for the GIL while the
    interpreter is finalizing is ended by CPython before 3.14 with pthread_exit, which glibc carries out by unwinding
    the thread's stack; the unwinding meets a C++ destructor and the process aborts ("terminate called without an
    active exception", SIGABRT). A Python 3.12 process in a Linux container that exited right after a
    `read_table` of a file object aborted in 156 of 300 runs; the same read from this buffer aborted in none of
    200. A `pyarrow.py_buffer` over the bytes read is not enough (17 of 200): pyarrow lets go of the bytes object
    from its threads too. On macOS the same exit hung instead (13 of 30 runs still there after 15 s; none of 30
    from this buffer). `python -m tensorquill serve` ends that way when a stop signal lands while the judge reads a
    part."""
    import pyarrow as pa

    with _open_part(part) as opened:
        size = os.fstat(opened.fileno()).st_size
        buffer = pa.allocate_buffer(size)
        got = 0
        with memoryview(buffer) as view:
            while got < size:
                with view[got:] as rest:
                    read = opened.readinto(rest)
                if not read:
                    break
                got += read
    return pa.BufferReader(buffer if got == size else buffer.slice(0, got))


def _read_footer(part: Path) -> None:
    """Raise unless the part's footer can be read: what a rebuild asks of each part before it judges any. Read from the
    open file itself, not through `_part_buffer`: `read_metadata` reads the file in the calling thread and holds
    nothing of it once it returns (no abort in 200 processes that exited right after it, in a Linux container on
    Dec 4, 2026, where a `read_table` of the file aborted 77 of 200), and only the footer is read."""
    import pyarrow.parquet as pq

    with _open_part(part) as opened:
        pq.read_metadata(opened)


def _read_records(part: Path) -> list[dict[str, Any]]:
    """A part's records, read as `evidence._checked_part` reads them (each row's identity checked, named by the part
    and its row), from the file object `_open_part` opened, through `_part_buffer`: no reading of a part opens it
    by its path, so a part put in place as a FIFO between the check and the open cannot make the read wait, whatever
    pyarrow does."""
    import pyarrow.parquet as pq

    from .flight_rows import row_to_record

    table = pq.read_table(_part_buffer(part))
    rows = [row_to_record(row) for row in table.to_pylist()]
    for index, record in enumerate(rows):
        _identity.check(record, _identity.in_part(part, index))
    return rows


def _part_listing(folder: Path, rank: int) -> set[str]:
    """The names, relative to the rank's folder and joined by `/`, of the parts `evidence._parquet_parts(folder, rank)`
    lists, unordered: every entry named `part-*.parquet` in the folder and in every folder under it, not entering a
    link to a folder, nor a `rank=<n>` folder of another rank directly under it. Each folder is listed once with
    `os.scandir`, and no name is made a path: a look compares these names with those it has read, and orders only
    the new ones (`_in_part_order`). A folder under the rank's that cannot be listed is passed over, as pathlib's
    walk passes it over; the rank's own folder raises.

    Before Dec 11, 2026 each look ordered every part of every rank, finished or not, reading each rank's
    `attempts.json`: an idle look over 200 finished runs of 2 ranks and 3 parts each took 140 ms, and over 20 runs of
    2 ranks and 1,000 parts each 2.6 s, over the 2 s between looks (Apple M1 Pro, Python 3.12.3)."""
    found: set[str] = set()
    stack: list[tuple[str, str]] = [(os.fspath(folder), "")]
    while stack:
        directory, prefix = stack.pop()
        try:
            with os.scandir(directory) as entries:
                listed = list(entries)
        except OSError:
            if not prefix:
                raise
            continue
        for entry in listed:
            if fnmatch.fnmatch(entry.name, "part-*.parquet"):
                found.add(prefix + entry.name)
            try:
                inside = entry.is_dir(follow_symlinks=False)
            except OSError:
                inside = False
            if inside and (prefix or _ev_records.rank_number(entry.name) in (None, rank)):
                stack.append((entry.path, prefix + entry.name + "/"))
    return found


def _in_part_order(folder: Path, found: list[tuple[Path, str]]) -> list[tuple[Path, str]]:
    """These parts of the rank at `folder` (each with its name relative to it) in the order
    `evidence._parquet_parts` gives them among all its parts: by the rank a `rank=<n>` folder on the way names, the
    attempt's place in that rank folder's stored order (`attempts.json`, read once a call), and the first step and
    name the part's name gives. Parts of one name in two folders of one attempt, which no server writes, are in
    their listing's order there and in the order given here."""
    if not found:
        return []
    orders: dict[Path, list[int] | None] = {}

    def place(item: tuple[Path, str]) -> tuple[int, tuple[int, int], int, int, str]:
        part, name = item
        components = [folder.name, *name.split("/")[:-1]]
        number, attempt, depth_of_rank = 0, 0, None
        for depth, component in enumerate(components):
            key, _, value = component.partition("=")
            if key == "rank" and _ev_records.rank_number(component) is not None:
                number, depth_of_rank = int(value), depth
            elif key == "attempt" and (given := _ev_records._attempt_number(value)) is not None:
                attempt = given
        if depth_of_rank is None:
            rank_folder = part.parent.parent if part.parent.name.startswith("attempt=") else part.parent
        else:
            rank_folder = folder.parent.joinpath(*components[: depth_of_rank + 1])
        if rank_folder not in orders:
            orders[rank_folder] = _ev_records.stored_attempt_order(rank_folder)[0]
        match = _ev_records._PART_NAME.search(part.name)
        return (number, _ev_records._attempt_place(orders[rank_folder], attempt), 0,
                int(match.group(1)) if match else 0, part.name)

    return sorted(found, key=place)


def _newest_of(folder: Path, names: Iterable[str]) -> tuple[int, int] | None:
    """The attempt and last step of the newest of these parts of a rank, by their names and the rank's stored order."""
    order = _ev_records.stored_attempt_order(folder)[0]
    best: tuple[Any, ...] | None = None
    for name in names:
        directory, _, file_name = name.rpartition("/")
        key, _, value = directory.partition("=")
        match = _ev_records._PART_NAME.search(file_name)
        number = _ev_records._attempt_number(value) if key == "attempt" else None
        if match is None or number is None:
            continue
        ranked = (_ev_records._attempt_place(order, number), int(match.group(2)), number)
        if best is None or ranked > best:
            best = ranked
    return (best[2], best[1]) if best is not None else None


class Judge:
    """The judge worker (one-engine contract J2 to J7): the Python detectors over a server's store on local disk,
    handing each rank's report and each run's cross-rank object to the server's intake at `address` with `token`.

    **A look** lists the runs and their ranks, feeds each rank's `RankJudge` (`samples=False`) the parts it has
    not read, a part at a time, and PUTs a report for each rank that got rows; then, for each run one of whose
    ranks got rows, the cross-rank object. A part the judge refuses (`"start_over"`) means the rank is judged again
    from its first part (`rebuild`, through `RankJudge.feed_all`, one part's records alive at a time), and only
    that raises the report's `rebuilds`. No part's records are kept after they are fed.

    **A part that cannot be read or judged** (cut short, empty, gone between the listing and the reading, or one
    the judge raises on) is waited at: the rank keeps what it judged, its report and its share of the run's
    object stay at the part before, and only that part is tried again, at each look. One line is said for it, and
    said again only for another problem; the memory of it goes when the rank reads past it. A part the judge
    raised on stops that judge (R8), so the rank is judged again up to the part before, at once, not counted as a
    rebuild, and that part is tried again only once its size or time changes. An error while a report's evidence
    is built is said once and tried at the next look.

    **The cross-rank object** carries, in its `replica` object, `covers`: each rank's attempt and last step its
    share was made from. It follows the reports, never ahead of them, and reports never wait for it: when making
    it took longer than the interval, it is made no more often than every ten times that long. The rule that
    keeps it from being lost: at the first look, a run whose status holds no object, or one whose `covers` is not
    exactly the attempt and last step of each rank's current stored report, is a run whose object is made once
    more (its ranks left alone at the start have their parts read for it). So a stop at any point (before the
    object, between it and a report, or the server's own stop before it wrote a status with the object) leaves
    a status that either covers every report or is made again at the next start. An object over the intake's
    64 MiB is sent without the replica comparison, its `replica` saying under `not_made` that it was not made.

    At the first look a rank whose stored report is current (`read_server_report`, with this judge's thresholds)
    is left alone (J4); once a part is added it is judged from its first part, once.

    A PUT that fails is tried again at the next look; `409 report_before_held` drops the rank's state, so it is
    judged again from its first part; `409 report_ahead_of_store` (the listing raced the store) is tried again
    at the next look. One rank's error is one line (said again only when it changes) and the others go on.
    """

    def __init__(
        self,
        store: str | os.PathLike[str],
        address: str,
        token: str,
        *,
        thresholds: Mapping[str, Any] | None = None,
        log: Any = None,
        timeout: float = 20.0,
        interval: float = DEFAULT_INTERVAL,
        statuses: bool = True,
    ) -> None:
        given = _checked_thresholds(thresholds or {})
        self.store = Path(store)
        self.address = address
        self.host, self.port = _address_parts(address)
        self.token = token
        self.given = {k: v for k, v in given.items() if v is not None}
        self.options = {**_ev_thresholds.THRESHOLD_DEFAULTS, **self.given}
        self.timeout = timeout
        self.interval = interval
        self.statuses = statuses
        self.log = log if log is not None else (lambda line: print(f"tensorquill judge: {line}", file=sys.stderr, flush=True))
        self.ranks: dict[tuple[str, int], _Rank] = {}
        self.runs: dict[str, _Run] = {}
        self.dirty: set[str] = set()
        self.remake: set[str] = set()
        self.looks = 0
        self._said: dict[Any, str] = {}
        self._stop: threading.Event | None = None

    @property
    def tolerance(self) -> float:
        return float(self.options["drift_tolerance"])

    def look(self, stop: threading.Event | None = None) -> None:
        """One pass over the store: every rank fed its new parts and reported, then the cross-rank objects."""
        self._stop = stop
        runs_folder = self.store / "runs"
        try:
            with os.scandir(runs_folder) as entries:
                runs = [entry for entry in entries if entry.is_dir(follow_symlinks=False)]
        except FileNotFoundError:
            runs = []
        except OSError as error:
            self._say("store", f"the store's runs cannot be listed ({error})")
            runs = []
        for run_entry in sorted(runs, key=lambda e: e.name):
            run, run_folder = run_entry.name, Path(run_entry.path)
            try:
                with os.scandir(run_folder) as entries:
                    rank_entries = sorted((e for e in entries if e.is_dir(follow_symlinks=False)), key=lambda e: e.name)
            except OSError as error:
                self._say(("run", run), f"run {run}: its ranks cannot be listed ({error})")
                continue
            for entry in rank_entries:
                if stop is not None and stop.is_set():
                    return
                rank = _ev_records.rank_number(entry.name)
                if rank is None:
                    continue
                try:
                    if self._rank(run, rank, Path(entry.path)):
                        self.dirty.add(run)
                except _Stopped:
                    return
                except Exception as error:
                    state = self.ranks.get((run, rank))
                    if state is not None:
                        state.drop()
                    self._say(("rank", run, rank), f"run {run} rank {rank}: {type(error).__name__}: {error}; judged"
                              " again from its first part at the next look")
            if self.looks == 0 and run not in self.dirty and not self._object_covers_reports(run, run_folder):
                self.dirty.add(run)
            ended = run in self.runs and self._all_ended(run, run_folder)
            if ended and run in self.dirty:
                self.runs[run].next_at = 0.0
            if run in self.dirty and not (stop is not None and stop.is_set()):
                try:
                    self._cross_rank(run, run_folder)
                except _Stopped:
                    return
                except Exception as error:
                    self.remake.add(run)
                    self._say(("cross", run), f"run {run}: its cross-rank object was not made ({type(error).__name__}:"
                              f" {error}); tried again at the next look")
            if ended and run not in self.dirty:
                self._let_go(run)
        self.looks += 1

    def _all_ended(self, run: str, run_folder: Path) -> bool:
        """Whether the run's status says every rank the judge holds for it ended (`_ended`)."""
        ranks = {rank for (named, rank), state in self.ranks.items() if named == run and state.cross is not None}
        return bool(ranks) and ranks <= self._ended(run_folder)

    def _let_go(self, run: str) -> None:
        """A run whose every rank ended, its last object handed over: its comparison and the ranks' batch windows are
        let go, since nothing can come for them. Should a rank of it come back after all (a later attempt), its object
        is made again from every rank's parts (`remake`).

        Each rank's judge and `RankCross` are let go too, so that a long `serve` does not hold every finished run's
        rules: the rank keeps only the names of the parts it was fed, as a rank left alone at the start does (J4), so
        the run is not read again while its parts stay as they are, and a part added later has the rank judged again
        from its first part. That look reads each part of the run twice: once to judge the rank or to give a rank's
        share, and once for the remake. A rank with a report still to hand over or a part it waits at keeps
        everything, so that both are tried again as before. The lines said for the run and those ranks are forgotten
        with them."""
        del self.runs[run]
        released: set[int] = set()
        for (named, rank), state in self.ranks.items():
            if named != run:
                continue
            if state.cross is not None:
                state.cross.hashed.clear()
                state.cross.pending = []
            if state.judge is not None and not state.pending and state.waits_at is None and not state.bad:
                state.skipped, state.skipped_at = set(state.read), None
                state.judge, state.cross, state.read = None, None, set()
                released.add(rank)
            elif state.judge is None and not state.pending and state.waits_at is None and not state.bad:
                state.cross = None
                released.add(rank)
        for key in [key for key in self._said if isinstance(key, tuple) and len(key) >= 2 and key[1] == run
                    and (len(key) == 2 or key[2] in released)]:
            del self._said[key]
        self.remake.add(run)

    def _rank(self, run: str, rank: int, folder: Path) -> bool:
        """Feed one rank its new parts and hand over its report. True when the rank got rows. The rank's parts are
        listed by name (`_part_listing`) and only those it has not read are ordered (`_in_part_order`), so a rank
        with no new part, finished or not, has no part ordered, no `attempts.json` read and no part opened."""
        state = self.ranks.get((run, rank))
        names = _part_listing(folder, rank)
        if state is None:
            state = self.ranks[(run, rank)] = _Rank()
            asked = {name: value for name, value in self.options.items() if value is not None}
            look = _ev_status.read_server_report(folder, **asked) if self.looks == 0 and names else None
            if look is not None and look["state"] == "current":
                state.skipped, state.skipped_at = set(names), tuple(look["stored"])
                return False
        for name in [name for name in state.bad if name not in names]:
            del state.bad[name]
        if state.waits_at is not None and state.waits_at not in names:
            state.waits_at = None
        if not names and state.judge is None:
            state.cross = state.cross or RankCross(rank)
            return False
        if state.skipped is not None:
            if names <= state.skipped:
                return False
            state.skipped = state.skipped_at = None
            state.cross, state.read = None, set()
        new = _in_part_order(folder, [(folder / name, name) for name in names if name not in state.read])
        fed = False
        if new:
            if state.judge is None:
                state.judge, state.cross, state.read = _ev_rank.RankJudge(rank=rank, samples=False, **self.options), \
                    RankCross(rank), set()
            fed = self._forward(run, rank, folder, state, new)
            if fed:
                state.pending = True
        if state.pending and state.judge is not None:
            self._report(run, rank, folder, state)
        return fed

    def _waits(self, state: _Rank, part: Path, name: str) -> bool:
        """Whether the rank waits at this part without trying it: one its judge raised on, unchanged since (tried
        again, it would stop the judge again). A part that could not be read is tried again at each look."""
        if name not in state.bad:
            return False
        if state.bad[name] is not None and _stat(part) == state.bad[name]:
            return True
        del state.bad[name]
        return False

    def _wait_at(self, run: str, rank: int, state: _Rank, part: Path, name: str, error: BaseException, what: str) -> None:
        if what == "judged":
            state.bad[name] = _stat(part)
        state.waits_at = name
        self._say(("part", run, rank), f"run {run} rank {rank}: its part {name} cannot be {what} ({type(error).__name__}:"
                  f" {error}); the rank waits at it, and its report and its share of the run's cross-rank object stay"
                  " at the part before it, until the part changes or goes")

    def _forward(self, run: str, rank: int, folder: Path, state: _Rank, new: list[tuple[Path, str]]) -> bool:
        """Feed the rank its new parts in order, up to a part it waits at. True when any was fed."""
        fed = False
        for part, name in new:
            if self._waits(state, part, name):
                break
            try:
                records = self._read(run, rank, part)
            except _Stopped:
                raise
            except Exception as error:
                self._wait_at(run, rank, state, part, name, error, "read")
                break
            assert state.judge is not None and state.cross is not None
            try:
                answer = state.judge.feed(records)
            except Exception as error:
                self._wait_at(run, rank, state, part, name, error, "judged")
                del records
                self._judge_parts(run, rank, folder, state, [p for p, n in self._listed(folder, rank) if n in state.read])
                return True
            if answer == _ev_rank.START_OVER:
                del records
                self.rebuild(run, rank, folder, state)
                return True
            state.cross.feed(records, name)
            state.read.add(name)
            fed = True
            state.waits_at = None
            self._said.pop(("part", run, rank), None)
        return fed

    def _listed(self, folder: Path, rank: int) -> list[tuple[Path, str]]:
        return [(part, part.relative_to(folder).as_posix()) for part in _ev_records._parquet_parts(folder, rank)]

    def rebuild(self, run: str, rank: int, folder: Path, state: _Rank) -> None:
        """Judge the rank again from its first part, after a `"start_over"`, and count it. The parts are listed once,
        before the first reading, up to the first one the rank waits at or whose footer cannot be read (`feed_all`
        reads them twice or more, and a part that comes between two readings must not be in the second)."""
        state.rebuilds += 1
        usable: list[Path] = []
        for part, name in self._listed(folder, rank):
            if self._waits(state, part, name):
                break
            try:
                _read_footer(part)
            except Exception as error:
                self._wait_at(run, rank, state, part, name, error, "read")
                break
            usable.append(part)
        self._judge_parts(run, rank, folder, state, usable)

    def _judge_parts(self, run: str, rank: int, folder: Path, state: _Rank, parts: list[Path]) -> None:
        """A new judge and `RankCross` for the rank, fed these parts through `RankJudge.feed_all`: `chunks` reads them
        again at each call, one part's records alive at a time, and the first reading also makes the `RankCross`
        (`RankCross.whole`). A part that cannot be read on the way is waited at, and the rank is judged at the next
        look from its first part, a part at a time."""
        judge = _ev_rank.RankJudge(rank=rank, samples=False, **self.options)
        made: list[RankCross] = []
        at: list[tuple[Path, str]] = []
        calls = [0]

        def chunks() -> Iterator[list[dict[str, Any]]]:
            calls[0] += 1
            built = _Whole(rank) if calls[0] == 1 else None
            for part in parts:
                name = part.relative_to(folder).as_posix()
                at[:] = [(part, name)]
                records = self._read(run, rank, part)
                if built is not None:
                    built.add(name, records)
                yield records
                del records
            if built is not None:
                made.append(built.finish())

        state.judge, state.cross, state.read = None, None, set()
        try:
            judge.feed_all(chunks)
        except _Stopped:
            raise
        except Exception as error:
            if at:
                self._wait_at(run, rank, state, at[0][0], at[0][1], error, "read")
            return
        state.judge, state.cross = judge, made[0] if made else _Whole(rank).finish()
        state.read = {part.relative_to(folder).as_posix() for part in parts}

    def _read(self, run: str, rank: int, part: Path) -> list[dict[str, Any]]:
        if self._stop is not None and self._stop.is_set():
            raise _Stopped
        records = _read_records(part)
        said = {"run": run, "rank": rank, "part": part.name, "records": len(records)}
        if PART_READS is not None:
            PART_READS.append(said)
        where = os.environ.get(PART_READS_ENV)
        if where:
            with open(where, "a", encoding="utf-8") as out:
                out.write(json.dumps(said) + "\n")
        return records

    def report(self, folder: Path, state: _Rank) -> dict[str, Any] | None:
        """The rank's report now, or None when nothing was judged."""
        judge = state.judge
        newest = _newest_of(folder, state.read)
        if judge is None or newest is None or not getattr(judge, "count", 0):
            return None
        made = report_from_evidence(judge.evidence(), attempt=newest[0], last_step=newest[1], steps=judge.count,
                                    rebuilds=state.rebuilds, moe_flagged=judge.moe_flagged())
        checks = {item.get("check") for item in made["not_checked"]}
        made["not_checked"].extend(dict(item) for item in _SERVER_NOT_CHECKED if item["check"] not in checks)
        return made

    def _report(self, run: str, rank: int, folder: Path, state: _Rank) -> None:
        where = f"run {run} rank {rank}"
        try:
            made = self.report(folder, state)
        except _Stopped:
            raise
        except Exception as error:
            self._say(("evidence", run, rank), f"{where}: its evidence could not be built ({type(error).__name__}:"
                      f" {error}); tried again at the next look")
            return
        self._said.pop(("evidence", run, rank), None)
        if made is None:
            state.pending = False
            return
        path = f"/v1/judge/runs/{_quote(run)}/ranks/{rank}/report"
        body = report_body(made)
        omitted = 0
        if len(body) > INTAKE_CAP:
            made, body, omitted = _bounded_report(made, INTAKE_CAP)
            if omitted:
                self._say(("report_cap", run, rank), f"{where}: its report exceeded {INTAKE_CAP} bytes; "
                          f"omitted {omitted} incidents so the server can store it")
        status, code, message = self.put(path, body)
        if status == 413:
            if omitted == 0 and isinstance(made.get("incidents"), list) and made["incidents"]:
                target_cap = max(len(body) // 2, 4096)
                made, body, omitted = _bounded_report(made, target_cap)
                status, code, message = self.put(path, body)
            if status == 413:
                state.pending = False
                self._say(("put", run, rank), f"{where}: the report was refused as too large ({status} {code}: "
                          f"{message}); not retried until new records arrive")
                return
        if status == 204:
            state.pending = False
            self._said.pop(("put", run, rank), None)
        elif status == 409 and code == "report_before_held":
            state.drop()
            self._say(("put", run, rank), f"{where}: the server holds a later report ({message}); judged again"
                      " from its first part")
        else:
            self._say(("put", run, rank), f"{where}: the report was not taken ({status or 'no answer'} {code}:"
                      f" {message}); tried again at the next look")

    def made_with(self) -> dict[str, Any]:
        """What the cross-rank functions read besides the records (`compare_replicas`'s `tolerance`, the judge's
        `drift_tolerance`; `detect_duplicate_batches`'s window, a constant): part of the object's mark."""
        return {"drift_tolerance": self.tolerance, "duplicate_window": DUPLICATE_WINDOW, "columns_not_read": 8,
                "numerical_settings": 2, "activation_compare": 1, "whole_norms": _ev_whole.WHOLE_VERSION}

    def _object_covers_reports(self, run: str, run_folder: Path) -> bool:
        """At the first look: whether the run's status holds a cross-rank object whose mark is what this judge would
        make: `covers` the attempt and last step of each rank's current stored report (its ranks left alone, J4), and
        `made_with` what it would make it with. A run with no such rank holds nothing to cover."""
        expected = {str(rank): list(state.skipped_at) for (named, rank), state in self.ranks.items()
                    if named == run and state.skipped is not None and state.skipped_at is not None}
        if not expected or not self.statuses:
            return True
        status = _ev_status.read_watchdog(run_folder / "watchdog.json")
        replica = (status or {}).get("replica")
        if not isinstance(replica, Mapping) or not isinstance(replica.get("covers"), Mapping):
            return False
        made_with = replica.get("made_with")
        if not isinstance(made_with, Mapping) or set(made_with) != set(self.made_with()) or not all(
                _ev_thresholds._same_threshold(value, made_with[name]) for name, value in self.made_with().items()):
            return False
        return {str(k): list(v) if isinstance(v, list) else v for k, v in replica["covers"].items()} == expected

    def _cross_rank(self, run: str, run_folder: Path) -> None:
        now = time.monotonic()
        held = self.runs.get(run)
        if held is not None and now < held.next_at:
            return
        crosses: dict[int, RankCross] = {}
        covers: dict[str, list[int]] = {}
        waiting: dict[str, str] = {}
        for (named, rank), state in sorted(self.ranks.items()):
            if named != run:
                continue
            if state.cross is None and state.skipped is not None:
                state.cross = self._whole(run, rank, run_folder / f"rank={rank}", state)
            if state.waits_at is not None:
                waiting[str(rank)] = state.waits_at
            if state.cross is None:
                continue
            crosses[rank] = state.cross
            newest = _newest_of(run_folder / f"rank={rank}", state.cross.names)
            if newest is not None:
                covers[str(rank)] = list(newest)
        started = time.perf_counter()
        if held is None or run in self.remake:
            held = self.runs[run] = _Run(self.tolerance)
            if run in self.remake:
                crosses = self._remade(run, run_folder, crosses)
        self._give(held, crosses)
        if held.replica.spoiled or held.replica.probes.spoiled:
            if self.looks < held.remake_look:
                self._say(("remake", run), f"run {run}: its cross-rank comparison is to be made again from every"
                          f" rank's parts, which waits until look {held.remake_look}")
                self._pending(run, held)
                return
            remakes = held.remakes + 1 if self.looks - held.last_remake <= 64 else 1
            last_made = held.last_made
            held = self.runs[run] = _Run(self.tolerance)
            held.remakes, held.remake_look, held.last_remake = remakes, self.looks + min(2 ** (remakes - 1), 64), self.looks
            held.last_made = last_made
            self._give(held, self._remade(run, run_folder, crosses))
        self.remake.discard(run)
        ended = self._ended(run_folder)
        held.replica.look_at({rank: cross.progress() for rank, cross in crosses.items()}, ended)
        status = _ev_status.read_watchdog(run_folder / "watchdog.json") if self.statuses else None
        made = _with_whole(_object(crosses, held.replica, self.tolerance), crosses,
                           stops=_ev_whole.stops_from_status(status), ended=ended)
        made["replica"]["covers"] = covers
        made["replica"]["made_with"] = self.made_with()
        if waiting:
            made["replica"]["waiting"] = waiting
        made, body, whole = _within_cap(made)
        probe = made["replica"].get("probe")
        if whole and (isinstance(probe, dict) and "not_sent" in probe or probe is None and held.replica.probes.asked()):
            self._say(("probe_not_sent", run), f"run {run}: the activation compare's result is not sent:"
                      f" {_ac.NOT_SENT_WORDS['over_cap']}; "
                      + ("the status says so" if probe is not None else "not even that line fits, and the status has none"))
        if not whole:
            body = self._not_made(run, made, f"its object is {len(body)} bytes, over the intake's {INTAKE_CAP} bytes")
        took = time.perf_counter() - started
        held.took = took
        held.next_at = time.monotonic() + 10 * took if took > self.interval else 0.0
        status, code, message = self.put(f"/v1/judge/runs/{_quote(run)}/cross-rank", body)
        if status == 413:
            whole = False
            body = self._not_made(run, made, f"the intake refused its size ({message})")
            status, code, message = self.put(f"/v1/judge/runs/{_quote(run)}/cross-rank", body)
        if status == 204:
            self.dirty.discard(run)
            self._said.pop(("cross", run), None)
            self._said.pop(("remake", run), None)
            held.last_made, held.pending_sent = (made if whole else None), False
        else:
            self._say(("cross", run), f"run {run}: the cross-rank object was not taken ({status or 'no answer'} {code}:"
                      f" {message}); tried again at the next look")

    def _pending(self, run: str, held: _Run) -> None:
        """While a remake waits: the last object taken whole is sent again, once, with `remake_pending: true` beside
        its `covers`, which still say honestly what it covers, so that a reader of the status sees that a newer one
        is to come. With none taken whole yet, the status keeps what it has."""
        if held.pending_sent or held.last_made is None:
            return
        made = held.last_made
        status, code, message = self.put(f"/v1/judge/runs/{_quote(run)}/cross-rank",
                                         _object_body({**made, "replica": {**made["replica"], "remake_pending": True}}))
        if status == 204:
            held.pending_sent = True

    def _ended(self, run_folder: Path) -> set[int]:
        """The ranks the run's status says have ended (`finished` or `capture_stopped`): none of them sends a record
        again under its launch."""
        status = _ev_status.read_watchdog(run_folder / "watchdog.json") if self.statuses else None
        return {entry["rank"] for entry in (status or {}).get("ranks") or ()
                if isinstance(entry, Mapping) and _ev_records._whole_attempt(entry.get("rank")) is not None
                and entry.get("state") in ("finished", "capture_stopped")}

    def _give(self, held: _Run, crosses: Mapping[int, RankCross]) -> None:
        """Each rank's pending observations to the run's comparison, which first forgets a rank whose §RankCross§ is
        new (judged again) or gone."""
        for rank, cross in crosses.items():
            if held.given.get(rank) != cross.generation:
                held.replica.forget(rank)
                held.replica.probes.forget(rank)
                held.given[rank] = cross.generation
            held.replica.take(rank, cross.pending)
            held.replica.probes.take(rank, cross.probe_pending)
            cross.pending, cross.probe_pending = [], []
        for rank in [rank for rank in held.given if rank not in crosses]:
            held.replica.forget(rank)
            held.replica.probes.forget(rank)
            del held.given[rank]
        held.replica.settle()
        held.replica.probes.settle()

    def _remade(self, run: str, run_folder: Path, crosses: Mapping[int, RankCross]) -> dict[int, RankCross]:
        """Each rank's §RankCross§ made again from the parts its current one was made from."""
        out = {}
        for rank, cross in crosses.items():
            state = self.ranks[(run, rank)]
            state.cross = out[rank] = self._whole(run, rank, run_folder / f"rank={rank}", state, names=cross.names)
        return out

    def _not_made(self, run: str, made: Mapping[str, Any], why: str) -> bytes:
        """The object without the replica comparison, which says it was not made and why."""
        replica = made["replica"]
        self._say(("not_made", run), f"run {run}: the ranks' replica comparison is not sent: {why}; the status says it"
                  " was not made")
        kept = {"v": replica.get("v"), "tolerance": replica.get("tolerance"), "steps": [], "replica_drift": [],
                "covers": replica.get("covers"), "made_with": replica.get("made_with"), "not_made": why,
                **({"waiting": replica["waiting"]} if "waiting" in replica else {}),
                **({"columns_not_read": replica["columns_not_read"]} if "columns_not_read" in replica else {}),
                **({_ev_whole.WHOLE_CHECK: replica[_ev_whole.WHOLE_CHECK]} if _ev_whole.WHOLE_CHECK in replica else {}),
                **({"probe": _ac.bounded(replica["probe"], PROBE_STUB)} if isinstance(replica.get("probe"), dict) else {})}
        return report_body({**made, "replica": kept})

    def _whole(self, run: str, rank: int, folder: Path, state: _Rank, names: Iterable[str] | None = None) -> RankCross:
        """A rank's `RankCross` from its parts (those `names`, or every part listed up to one it waits at)."""
        wanted = set(names) if names is not None else None
        chosen: list[tuple[Path, str]] = []
        for part, name in self._listed(folder, rank):
            if wanted is not None:
                if name in wanted:
                    chosen.append((part, name))
                continue
            if self._waits(state, part, name):
                break
            chosen.append((part, name))
        built = _Whole(rank)
        for part, name in chosen:
            try:
                records = self._read(run, rank, part)
            except _Stopped:
                raise
            except Exception as error:
                self._wait_at(run, rank, state, part, name, error, "read")
                break
            built.add(name, records)
        return built.finish()

    def put(self, path: str, body: bytes) -> tuple[int, str, str]:
        """One PUT on a connection of its own (every intake answer closes it): the status, the error's code and
        message (empty for 204), or `(0, "unreachable", why)`. `http.client`, not `urllib`, so that no proxy
        setting of the environment ever sees the token."""
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.putrequest("PUT", path, skip_host=True, skip_accept_encoding=True)
            connection.putheader("Host", self.address)
            connection.putheader("Authorization", f"Bearer {self.token}")
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(len(body)))
            connection.endheaders(body)
            response = connection.getresponse()
            data = response.read()
            status = response.status
        except (OSError, http.client.HTTPException) as error:
            return 0, "unreachable", str(error) or type(error).__name__
        finally:
            connection.close()
        if status == 204:
            return status, "", ""
        try:
            error = _json_loads(data)["error"]
            return status, str(error.get("code", "")), str(error.get("message", ""))
        except (ValueError, KeyError, TypeError, AttributeError):
            return status, "", data[:200].decode("utf-8", "replace")

    def _say(self, key: Any, line: str) -> None:
        """Log `line` unless it is what was said last for `key`: a rank whose PUT fails the same way at every
        look is one line, not one a look."""
        if self._said.get(key) != line:
            self._said[key] = line
            self.log(line)


class _Whole:
    """`RankCross.whole` fed a part at a time: the parts' batches and attempts kept slim until `finish` resolves them."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.slim: list[dict[str, Any]] = []
        self.firsts: dict[Any, dict[str, Any]] = {}
        self.cross = RankCross(rank)

    def add(self, name: str, records: Iterable[Mapping[str, Any]]) -> None:
        rank = self.rank
        for record in records:
            if is_scalar_record(record) or record.get("rank", 0) != rank:
                continue
            key, step = (_ev_records.run_of(record), record.get("attempt", 0)), int(record["step"])
            first = self.firsts.get(key)
            if first is None:
                first = self.firsts[key] = {"run_id": record.get("run_id"), "rank": rank, "attempt": key[1], "step": step}
                self.slim.append(first)
            elif step < first["step"]:
                first["step"] = step
            batch = _hashed(record)
            if batch is not None:
                self.slim.append(batch)
            mark = record.get(COLUMNS_NOT_READ)
            if isinstance(mark, ColumnsNotRead) and "data_json" in mark:
                self.slim.append({"run_id": record.get("run_id"), "rank": rank, "attempt": key[1], "step": step,
                                  COLUMNS_NOT_READ: ColumnsNotRead(data_json=mark["data_json"])})
            if _observed(record):
                self.cross.pending.append(_replica_part(record))
            if _ac.wanted(record):
                self.cross.probe_pending.append(_ac.probe_part(record))
            self.cross.slices.feed((record,))
            self.cross.reached(record)
        self.cross.names.add(name)

    def finish(self) -> RankCross:
        resolved = _ev_records.resolve_attempts(self.slim)
        self.cross.hashed.extend(_hashed_steps(resolved).get(self.rank, []))
        self.cross.note_unread(resolved, "data_json")
        self.slim, self.firsts = [], {}
        return self.cross


def _quote(text: str) -> str:
    from urllib.parse import quote

    return quote(text, safe="")


USAGE = """usage: python -m tensorquill serve [--judge-interval SECONDS] <tensorquill-server's own flags>

Starts tensorquill-server as a child with an HTTP listener (--http-listen 127.0.0.1:50052 unless you
give --http-listen), a fresh token for its judge intake and, for a Flight listener on loopback with
no TENSORQUILL_TOKEN or --allow-unauthenticated given, a fresh token for its senders, which
senders of this user on this host read from a file of mode 0600 named on a line at start (a sender
on another host needs TENSORQUILL_TOKEN set to it; not on Windows),
passes its lines through as they are,
and judges the store it writes with the Python detectors in this process, handing every rank's
report and each run's cross-rank object to it. The store must be on local disk, and the binary must
report protocol """ + str(PROTOCOL) + """ (tensorquill-server protocol). Stop it with Ctrl-C or SIGTERM: the
server is stopped and its exit status is this command's. Needs pyarrow (""" + FLIGHT_EXTRA + """).

  --judge-interval SECONDS  how often the judge looks at the store (default 2)
  --ui                      the server's flag, passed on: it serves the read-only web page as well, at the
                            read API's address, which this command prints once the judge runs
  --thresholds JSON         the detector thresholds the judge applies, one JSON object (keys
                            overload_threshold, drift_tolerance, starve_window, starve_ratio,
                            update_window, below_precision); not passed to the server

The server's own flags follow (tensorquill-server --help):
"""

_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]+)://")
_START_HTTP = "tensorquill-server http on "
_START_FLIGHT = "tensorquill-server listening on "
_STORE_LINE = re.compile(r"^tensorquill-server: records .*, store (.+)$")


def _say(line: str) -> None:
    print(f"python -m tensorquill serve: {line}", file=sys.stderr, flush=True)


def _flag_value(args: list[str], name: str) -> tuple[bool, str | None]:
    """Whether `name` is among `args` (as `--name`, `--name VALUE` or `--name=VALUE`) and its last value."""
    found, value = False, None
    for index, arg in enumerate(args):
        if arg == name:
            found = True
            value = args[index + 1] if index + 1 < len(args) else None
        elif arg.startswith(name + "="):
            found, value = True, arg[len(name) + 1:]
    return found, value


def local_store(store: str) -> Path | None:
    """The folder of a store the server names `store` (`--store` or its start line), or None when it is not on
    local disk: `file://` is a folder, any other scheme (`s3://`, `gs://`) is not, and a plain path is one."""
    matched = _SCHEME.match(store)
    if matched is None:
        return Path(store)
    if matched.group(1).lower() != "file":
        return None
    from urllib.parse import unquote, urlparse

    return Path(unquote(urlparse(store).path))


def _server_args(argv: list[str]) -> tuple[list[str], float]:
    """`argv` without `--judge-interval`, and its value."""
    out: list[str] = []
    interval = DEFAULT_INTERVAL
    skip = False
    for index, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg == "--judge-interval":
            if index + 1 >= len(argv):
                raise ValueError("--judge-interval needs a number of seconds")
            interval, skip = float(argv[index + 1]), True
        elif arg.startswith("--judge-interval="):
            interval = float(arg.split("=", 1)[1])
        else:
            out.append(arg)
    if not (math.isfinite(interval) and interval > 0):
        raise ValueError(f"--judge-interval must be a number of seconds above 0, got {interval}")
    return out, interval


def _status(address: str) -> dict[str, Any] | None:
    host, port = _address_parts(address)
    connection = http.client.HTTPConnection(host, port, timeout=5)
    try:
        connection.putrequest("GET", "/v1/status", skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", address)
        connection.endheaders()
        response = connection.getresponse()
        body = response.read()
        return _json_loads(body) if response.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        connection.close()


class _Child:
    """The server as a child: its two streams passed through line by line, as they are, and what its start
    lines say (the read API's address, and the store a --records server chose)."""

    def __init__(self, command: list[str], env: Mapping[str, str],
                 on_listening: Callable[[str], None] | None = None) -> None:
        self.address: str | None = None
        self._on_listening = on_listening
        self.store: str | None = None
        self.started = threading.Event()
        self.exited = threading.Event()
        self.ended = threading.Event()
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, env=dict(env), start_new_session=True)
        self._threads = [
            threading.Thread(target=self._pass, args=(self.process.stdout, sys.stdout, True), daemon=True),
            threading.Thread(target=self._pass, args=(self.process.stderr, sys.stderr, False), daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        threading.Thread(target=self._wait, daemon=True).start()

    def _pass(self, stream: Any, out: Any, is_stdout: bool) -> None:
        target = getattr(out, "buffer", None)
        for line in iter(stream.readline, b""):
            if is_stdout and self._on_listening is not None and line.startswith(_START_FLIGHT.encode()):
                on_listening, self._on_listening = self._on_listening, None
                try:
                    on_listening(line.decode("utf-8", "replace")[len(_START_FLIGHT):].strip())
                except Exception as error:  # noqa: BLE001  the server's lines are passed on whatever this does
                    _say(f"what the Flight listener's start line asks failed ({type(error).__name__}: {error})")
            try:
                if target is not None:
                    target.write(line)
                else:
                    out.write(line.decode("utf-8", "replace"))
                out.flush()
            except (OSError, ValueError):
                pass
            text = line.decode("utf-8", "replace").rstrip("\r\n")
            if is_stdout and text.startswith(_START_HTTP) and self.address is None:
                self.address = text[len(_START_HTTP):].strip()
                self.started.set()
            elif not is_stdout and self.store is None:
                found = _STORE_LINE.match(text)
                if found:
                    self.store = found.group(1)
        stream.close()

    def _wait(self) -> None:
        self.process.wait()
        self.exited.set()
        for thread in self._threads:
            thread.join(2)
        self.ended.set()
        self.started.set()

    def stop(self, timeout: float = 45.0) -> int:
        """SIGTERM, a wait of `timeout` seconds, then SIGKILL; the exit status as a shell gives it. Every wait has a
        limit: at most `timeout` + 2 s + 4 s (the lines still to pass on)."""
        if self.process.poll() is None:
            try:
                self.process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            _say(f"tensorquill-server did not stop within {timeout:g} s of SIGTERM; killing it")
            self.process.kill()
            self.process.wait(2)
        self.ended.wait(4)
        return _exit_status(self.process.returncode)


def _exit_status(code: int | None) -> int:
    if code is None:
        return 1
    return 128 - code if code < 0 else code


def _without_flag(args: list[str], name: str) -> list[str]:
    """`args` without `name` and its value (`--name VALUE` or `--name=VALUE`)."""
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg == name:
            skip = True
        elif not arg.startswith(name + "="):
            out.append(arg)
    return out


def server_command(binary: str, args: list[str], parent: int) -> list[str]:
    """The child's command line: `binary` with the server flags given, less `--thresholds`, which the judge
    applies itself and the server no longer takes; `--exit-with-parent=<parent>` unless given; `--listen 127.0.0.1:50051`
    unless `--listen` or `--records` is given; and an HTTP
    listener on `DEFAULT_HTTP` unless `--http-listen` or `--ui` is given."""
    command = [binary, *_without_flag(args, "--thresholds")]
    if not any(arg == "--exit-with-parent" or arg.startswith("--exit-with-parent=") for arg in args):
        command.append(f"--exit-with-parent={parent}")
    if not _flag_value(args, "--listen")[0] and not _flag_value(args, "--records")[0]:
        command += ["--listen", "127.0.0.1:50051"]
    if not _flag_value(args, "--http-listen")[0] and "--ui" not in args:
        command += ["--http-listen", DEFAULT_HTTP]
    return command


def _write_sender_token(path: Path, token: str) -> None:
    """`token` as the one line of `path`, in serve's own folder (`flight.SERVE_TOKEN_FOLDER`): the folder is made
    with mode 0700 when it is not there, tightened to 0700 when it is this user's and open to others, and refused when
    it is a symlink or another user's (the catalog's folder above it is made when missing and never changed). The file
    is made through a descriptor of that folder with O_EXCL, O_NOFOLLOW and mode 0600, so it is private from its first
    byte whatever the umask, and put in place by a rename within the folder, which replaces a stale file (or a symlink
    planted there) without following it. A sender never reads half of it."""
    folder = path.parent
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(folder, 0o700)
    except FileExistsError:
        pass
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = f".serve-{secrets.token_hex(8)}.tmp"
    try:
        found = os.fstat(handle)
        if found.st_uid != os.getuid():
            raise PermissionError(f"{folder} belongs to another user")
        if found.st_mode & 0o077:
            os.fchmod(handle, 0o700)
        written = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=handle)
        try:
            data = (token + "\n").encode("utf-8")
            while data:
                data = data[os.write(written, data):]
        finally:
            os.close(written)
        os.replace(temporary, path.name, src_dir_fd=handle, dst_dir_fd=handle)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=handle)
        except OSError:
            pass
        raise
    finally:
        os.close(handle)


def _remove_sender_token(path: Path, token: str) -> None:
    """Removes `path` when it still holds `token`: a file another serve wrote since is left to it. Read and removed
    through a descriptor of its folder, never through a symlink."""
    try:
        handle = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return
    try:
        held = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=handle)
        try:
            same = os.read(held, 4096).decode("utf-8", "replace").strip() == token
        finally:
            os.close(held)
        if same:
            os.unlink(path.name, dir_fd=handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def sender_token_wanted(args: list[str], env: Mapping[str, str]) -> str | None:
    """Why `serve` makes no senders' token for the server flags `args` and the environment `env`, or None when it
    makes one. It makes one for a Flight listener on loopback (`--listen` as written, 127.0.0.1:50051 when not
    given) when no non-empty `TENSORQUILL_TOKEN` is given (an empty one is no token, as the server reads it), `--allow-unauthenticated` is not given and the platform can keep the file private
    (`flight.HANDS_OVER_TOKENS`). A listener beyond loopback with no token of the user's is left to the server's own
    rule, which refuses it unless `--allow-unauthenticated` is given."""
    import ipaddress

    if _flag_value(args, "--records")[0]:
        return "no Flight listener"
    if env.get(SENDER_TOKEN_ENV):
        return "a token is given"
    if "--allow-unauthenticated" in args:
        return "--allow-unauthenticated is given"
    listen = _flag_value(args, "--listen")[1] or "127.0.0.1:50051"
    host = listen.rsplit(":", 1)[0].strip("[]")
    try:
        if not ipaddress.ip_address(host).is_loopback:
            return "the listener is beyond loopback"
    except ValueError:
        return "the listener's address is not an IP address"
    if not HANDS_OVER_TOKENS:
        return "this platform cannot keep a token file private"
    return None


def _stop_on_signal(signalled: list[int], stop: threading.Event, every: float = 0.05) -> None:
    """Sets `stop` within `every` seconds of a signal noted in `signalled`, from a thread of its own: the signal
    handler cannot set it (`serve_main`'s `on_signal`). Ends when `stop` is set, by this or by the server's end."""
    while not stop.wait(every):
        if signalled:
            stop.set()


def serve_main(argv: list[str]) -> int:
    """`python -m tensorquill serve [--judge-interval S] <server flags>` (one-engine contract J1): the server as a
    child and the judge in this process. Returns the exit status.

    Decisions, with why: a `TENSORQUILL_JUDGE_TOKEN` in the environment is not used, and said so: the child
    gets a fresh token, so no other process holds the intake's token unless it reads this process's child's
    environment; for a Flight listener on loopback with no token given (`sender_token_wanted`), the server also gets a
    fresh senders' token, another secret, handed to this user's senders on this host in a file of mode 0600 (`flight.serve_token_path`) that this
    command names in one line and removes when it ends; `--thresholds` is this command's own: the judge applies it
    and it is not passed to the server. A
    binary that does not report protocol `PROTOCOL` is refused with a line naming both numbers, and a store that
    is not on local disk is refused, before anything starts.
    The server's lines are passed through unchanged; this command's own lines start with
    `python -m tensorquill serve:` and the judge's with `tensorquill judge:`."""
    if any(arg in ("-h", "--help") for arg in argv):
        print(USAGE, flush=True)
        binary = find_binary()
        if binary and os.path.isfile(binary):
            return subprocess.call([binary, "--help"])
        return 0
    try:
        args, interval = _server_args(argv)
    except ValueError as error:
        _say(str(error))
        return 2
    thresholds: dict[str, Any] = {}
    given, text = _flag_value(args, "--thresholds")
    if given:
        try:
            thresholds = _json_loads(text or "")
            if not isinstance(thresholds, dict):
                raise ValueError("not a JSON object")
            _checked_thresholds(thresholds)
        except ValueError as error:
            _say(f"--thresholds: {error}")
            return 2
    store_given, store_text = _flag_value(args, "--store")
    store: Path | None = None
    if store_given and store_text:
        store = local_store(store_text)
        if store is None:
            _say(f"the judge reads a store on local disk in this version, and {store_text} is not one (cloud stores are"
                 " judged from 0.2.0)")
            return 2
    binary = find_binary()
    if not binary or not os.path.isfile(binary):
        _say(missing_program(binary))
        return 2
    problem = protocol_problem(binary)
    if problem is not None:
        _say(problem)
        return 2
    try:
        import pyarrow.parquet  # noqa: F401  # the judge reads the server's Parquet parts
    except ImportError:
        _say(f"the judge reads the server's Parquet parts with pyarrow, which is not installed: {FLIGHT_EXTRA}")
        return 2
    note = version_note(binary)
    if note is not None:
        _say(note)
    command = server_command(binary, args, os.getpid())
    env = dict(os.environ)
    if env.get(TOKEN_ENV):
        _say(f"{TOKEN_ENV} is set in this environment and is not used: the server gets a fresh token of its own")
    token = secrets.token_urlsafe(32)
    env[TOKEN_ENV] = token
    sender_token: str | None = None
    token_file: list[Path] = []
    if sender_token_wanted(args, env) is None:
        sender_token = secrets.token_urlsafe(32)
        env[SENDER_TOKEN_ENV] = sender_token
    elif not HANDS_OVER_TOKENS and not env.get(SENDER_TOKEN_ENV):
        _say(f"no senders' token is made on this platform: any process on this host can send to the server; set "
             f"{SENDER_TOKEN_ENV} for this command and its senders")

    def hand_over(address: str) -> None:
        """Writes the senders' token for the listener at `address`, and says where in one line."""
        port = address.rsplit(":", 1)[-1]
        path = serve_token_path(int(port)) if port.isdigit() else None
        if sender_token is None:
            return
        if path is None:
            _say(f"the senders' token cannot be handed over: no state folder can be named (neither XDG_STATE_HOME nor "
                 f"HOME is set), so senders are refused; set {SENDER_TOKEN_ENV} for this command and its senders")
            return
        try:
            _write_sender_token(path, sender_token)
        except OSError as error:
            _say(f"the senders' token cannot be written to {path} ({error}), so senders are refused; set "
                 f"{SENDER_TOKEN_ENV} for this command and its senders")
            return
        token_file.append(path)
        _say(f"the senders' token is in {path} (mode 0600, removed when this command ends): a sender of this user on "
             f"this host reads it when no {SENDER_TOKEN_ENV} is set; a sender on another host needs "
             f"{SENDER_TOKEN_ENV} set to it")

    stop = threading.Event()
    signalled: list[int] = []
    child: _Child | None = None

    def on_signal(number: int, _frame: Any) -> None:
        signalled.append(number)
        if child is not None and child.process.poll() is None:
            try:
                child.process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    previous = {number: signal.signal(number, on_signal) for number in (signal.SIGINT, signal.SIGTERM)}
    threading.Thread(target=_stop_on_signal, args=(signalled, stop), daemon=True).start()
    try:
        child = _Child(command, env, on_listening=hand_over if sender_token is not None else None)
        while not child.started.wait(0.2):
            if signalled or stop.is_set():
                break
        if child.ended.is_set() or child.address is None:
            code = child.stop()
            if not signalled and code != 0:
                _say(f"tensorquill-server stopped at its start (exit status {code})")
            return code
        deadline = time.monotonic() + 60
        status = None
        while not stop.is_set() and not child.ended.is_set() and time.monotonic() < deadline:
            status = _status(child.address)
            if status is not None and status.get("judge_intake") is True:
                break
            status = None
            stop.wait(0.1)
        if signalled:
            return child.stop()
        if child.ended.is_set():
            code = child.stop()
            _say(f"tensorquill-server stopped at its start (exit status {code})")
            return code or 1
        if status is None:
            _say("the server's judge intake did not come on within 60 s (/v1/status judge_intake): stopping it")
            child.stop()
            return 1
        if store is None:
            for _ in range(50):
                if child.store is not None:
                    break
                time.sleep(0.1)
            store = local_store(child.store) if child.store is not None else None
            if store is None:
                _say(f"the server's store ({child.store or 'not named on its start lines'}) is not a folder on local"
                     " disk: stopping it")
                child.stop()
                return 2
        watchdog = _flag_value(args, "--watchdog-seconds")[1]
        try:
            statuses = watchdog is None or float(watchdog) != 0
        except ValueError:
            statuses = True
        judge = Judge(store, child.address, token, thresholds=thresholds, interval=interval, statuses=statuses)
        if "--ui" in args:
            _say(f"the page: http://{child.address}/")
        threading.Thread(target=lambda: (child.exited.wait(), stop.set()), daemon=True).start()
        failed = ""
        while not stop.is_set():
            try:
                judge.look(stop)
                failed = ""
            except Exception as error:
                said = f"a look at the store failed ({type(error).__name__}: {error}); tried again at each look"
                if said != failed:
                    _say(said)
                failed = said
            stop.wait(interval)
        if signalled:
            return child.stop()
        code = child.stop()
        _say(f"tensorquill-server stopped while the judge ran (exit status {code}): the judge stops with it")
        return code or 1
    finally:
        if child is not None and child.process.poll() is None:
            child.stop()
        for path in token_file:
            _remove_sender_token(path, sender_token or "")
        stop.set()
        for number, handler in previous.items():
            signal.signal(number, handler)
