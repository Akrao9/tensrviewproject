"""TensorQuill's own environment variables: the names any part of the project reads, reading one that holds
true or false, and the one warning for a `TENSORQUILL_*` name nothing reads.

A true-or-false variable is read as wandb reads its own (`wandb.env.strtobool`): `1`, `true`, `yes`,
`on`, `y` and `t` are true, `0`, `false`, `no`, `off`, `n` and `f` false, in any case and with
spaces around them left out. A variable that is not set, or set to an empty value, is not given, as an
empty `TENSORQUILL_COMPRESS` is not. Any other value is said once a process for each variable and
value, through the warning that never raises into training (`manifest._say`), and read as not given.
`init` warns once a process for each `TENSORQUILL_*` variable in its environment that is not in `KNOWN`
(`say_unknown`), naming the known name closest to it (`difflib`), so a misspelt name for `TENSORQUILL_DISABLED` is
not silently a run that captures. `KNOWN` holds every name the SDK, the server, the tests, the examples, the
experiments and CI read or set (`test_environment_variables.py` fails when a name in the SDK's or the
server's code is missing from it). The standard library only, and nothing of the package but `manifest`.
"""

from __future__ import annotations

import difflib
import os
import threading

from . import manifest as _manifest

#: `init(enabled=...)` when it is not given: a true value turns capture off (`DisabledSession`).
DISABLED_ENV = "TENSORQUILL_DISABLED"
#: `init(quiet=...)` when it is not given: a true value leaves out the lines that say where the records go.
QUIET_ENV = "TENSORQUILL_QUIET"
#: `init(capture=...)` when it is not given: `"routers"` or `"full"`.
CAPTURE_ENV = "TENSORQUILL_CAPTURE"
#: `init`'s default records folder when `sink=` is not given (instead of `tensorquill-out/` under cwd).
DIR_ENV = "TENSORQUILL_DIR"

#: Every `TENSORQUILL_*` name a part of the project reads or sets, with what does.
KNOWN: dict[str, str] = {
    # The SDK's capture and sender (`init`, `flight.py`, `sink.py`, `manifest.py`).
    DISABLED_ENV: "init: capture off",
    QUIET_ENV: "init: no lines on standard error",
    CAPTURE_ENV: "init: capture mode (routers or full)",
    DIR_ENV: "init: the records folder",
    "TENSORQUILL_ENDPOINT": "init: the server to stream to",
    "TENSORQUILL_TOKEN": "the sender's and the server's token",
    "TENSORQUILL_TLS_CA": "the sender: the CA of a grpcs:// server",
    "TENSORQUILL_KEEPALIVE_SECONDS": ("the sender: seconds without a write before a quiet stream's keep-alive; 15 by "
                                      "default, 1 at least (a lower positive value is raised to 1), 0 for none"),
    "TENSORQUILL_COMPRESS": "init: the records file's form",
    "TENSORQUILL_PROJECT": "init: the run's project",
    "TENSORQUILL_RUN_NAME": "init: the run's name",
    # The judge and `python -m tensorquill serve` (`judge.py`), and the server.
    "TENSORQUILL_JUDGE_TOKEN": "the server's judge intake",
    "TENSORQUILL_JUDGE_READS": "the judge: parts read at once",
    "TENSORQUILL_SERVER_BIN": "serve and the tests: the server binary",
    "TENSORQUILL_TEST_STORE_FS_KIND": "the server's debug build: the store's filesystem",
    "TENSORQUILL_TEST_STORE_NO_LOCKS": "the server: no store locks",
    "TENSORQUILL_DECODE_TRACE": "the server's decode tests",
    "TENSORQUILL_DECODE_ITERATIONS": "the server's decode tests",
    # Set by the trigger (`trigger.py`) for the command it runs, which may itself start a run.
    "TENSORQUILL_EVIDENCE": "the trigger's command",
    "TENSORQUILL_RUN_ID": "the trigger's command",
    "TENSORQUILL_INCIDENT_ID": "the trigger's command",
    "TENSORQUILL_INCIDENT_MCP_ID": "the trigger's command",
    "TENSORQUILL_INCIDENT_KIND": "the trigger's command",
    "TENSORQUILL_INCIDENT_CLASS": "the trigger's command",
    "TENSORQUILL_INCIDENT_STEP": "the trigger's command",
    "TENSORQUILL_INCIDENT_RANKS": "the trigger's command",
    "TENSORQUILL_INCIDENT_SUMMARY": "the trigger's command",
    "TENSORQUILL_INCIDENT_ASSESSMENT": "the trigger's command",
    # The tests, the examples and the experiments. Three names in the SDK's tests are left out on purpose, since
    # nothing reads them and a warning for one is right for a user: TENSORQUILL_PINNED (an overhead arm's setting
    # quoted as data in tests/test_overhead_harness.py), TENSORQUILL_SERVER (cleared from a child's environment in
    # tests/test_example_scripts.py) and TENSORQUILL_NAME (cleared in tests/test_docs_pages.py).
    "TENSORQUILL_S3_ENDPOINT": "the tests: an S3 emulator",
    "TENSORQUILL_LM_RESILIENCY": "the tests: an lm-resiliency checkout",
    "TENSORQUILL_GENERATED_SEEDS": "the tests: the generated runs' seeds",
    "TENSORQUILL_REPLICA_READER": "examples/replica_proof.py",
    "TENSORQUILL_MAIN_CHECKOUT": "experiments/rule-selection",
}

PREFIX = "TENSORQUILL_"

# Unknown names already said, so each is said once a process.
_said_unknown: set[str] = set()

_TRUE = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE = frozenset({"0", "false", "no", "off", "n", "f"})

# (name, value) pairs already said not to be true or false, so each is said once a process.
_said_values: set[tuple[str, str]] = set()
_said_lock = threading.Lock()


def flag(name: str, *, stacklevel: int = 2) -> bool | None:
    """The variable `name` read as true or false, or None when it is not given (not set, empty, or a
    value of neither kind, which is said once). Never raises."""
    try:
        value = os.environ.get(name)
        if value is None or not value.strip():
            return None
        word = value.strip().lower()
        if word in _TRUE:
            return True
        if word in _FALSE:
            return False
        with _said_lock:
            first = (name, value) not in _said_values
            _said_values.add((name, value))
        if first:
            _manifest._say(f"{name} is {value!r}, which is neither true (1, true, yes, on) nor false (0, false, no, "
                           "off), so it is read as not set.", stacklevel=stacklevel + 1)
    except Exception:  # noqa: BLE001  reading the environment never stops a run
        pass
    return None


def say_unknown(*, stacklevel: int = 2) -> None:
    """One warning for the `TENSORQUILL_*` variables in the environment that are not in `KNOWN` and were not
    said before in this process, each with the known name closest to it when one is close: the part after
    `TENSORQUILL_`, compared with the known names' (`difflib`, ratio 0.6 or more), since the prefix they share
    would make every name close to every other. A name in another case than a known one (`tensorquill_disabled`)
    is unknown too, since every name is read in upper case; the closest name is then the upper-case one. Through
    `manifest._say`: a `RuntimeWarning` at the line that called `init`, logged instead under `python -W error`.
    Never raises."""
    try:
        names = sorted(name for name in os.environ if name.upper().startswith(PREFIX) and name not in KNOWN)
        with _said_lock:
            new = [name for name in names if name not in _said_unknown]
            _said_unknown.update(new)
        if not new:
            return
        parts = []
        for name in new:
            close = difflib.get_close_matches(name.upper()[len(PREFIX):], [known[len(PREFIX):] for known in KNOWN],
                                              n=1, cutoff=0.6)
            parts.append(f"{name} (did you mean {PREFIX}{close[0]}?)" if close else name)
        many = len(parts) > 1
        _manifest._say(f"TensorQuill reads no environment variable{'s' if many else ''} named {', '.join(parts)}: "
                       f"{'they are' if many else 'it is'} ignored.", stacklevel=stacklevel + 1)
    except Exception:  # noqa: BLE001  reading the environment never stops a run
        pass


def quiet(given: bool | None, *, stacklevel: int = 2) -> bool:
    """Whether `init` leaves out its lines on standard error: `given` when it is True or False, else
    whether `TENSORQUILL_QUIET` is true."""
    if given is not None:
        return given
    return flag(QUIET_ENV, stacklevel=stacklevel + 1) is True


def capture_on(enabled: bool | None, *, stacklevel: int = 2) -> bool:
    """Whether `init` captures: `enabled` when it is given (True or False wins over the environment, as
    every other `init` argument does over its variable), else not when `TENSORQUILL_DISABLED` is true."""
    if enabled is not None:
        return enabled
    return flag(DISABLED_ENV, stacklevel=stacklevel + 1) is not True


def capture_mode(given: str | None, *, stacklevel: int = 2) -> str | None:
    """`TENSORQUILL_CAPTURE` (`"routers"` or `"full"`) when `capture=` is left unset (`None`); an
    explicit `given` wins as-is. An unrecognized env value is warned once and read as not set, never
    stopping training."""
    if given is not None:
        return given
    try:
        value = os.environ.get(CAPTURE_ENV)
        if value is None or not value.strip():
            return None
        word = value.strip().lower()
        if word in ("routers", "full"):
            return word
        with _said_lock:
            first = (CAPTURE_ENV, value) not in _said_values
            _said_values.add((CAPTURE_ENV, value))
        if first:
            _manifest._say(
                f"{CAPTURE_ENV} is {value!r}, which is neither 'routers' nor 'full', so it is read as not set.",
                stacklevel=stacklevel + 1,
            )
    except Exception:  # noqa: BLE001  reading the environment never stops a run
        pass
    return None


def records_dir() -> str | None:
    """`TENSORQUILL_DIR` when set and non-empty, else None (the default `tensorquill-out` under cwd)."""
    try:
        value = os.environ.get(DIR_ENV)
        if value is None or not value.strip():
            return None
        return os.path.expanduser(value.strip())
    except Exception:  # noqa: BLE001  reading the environment never stops a run
        return None
