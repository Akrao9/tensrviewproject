"""TensorQuill's own environment variables: reading one that holds true or false.

A true-or-false variable is read as wandb reads its own (`wandb.env.strtobool`): `1`, `true`, `yes`,
`on`, `y` and `t` are true, `0`, `false`, `no`, `off`, `n` and `f` false, in any case and with
spaces around them left out. A variable that is not set, or set to an empty value, is not given, as an
empty `TENSORQUILL_COMPRESS` is not. Any other value is said once a process for each variable and
value, through the warning that never raises into training (`manifest._say`), and read as not given.
The standard library only, and nothing of the package but `manifest`.
"""

from __future__ import annotations

import os
import threading

from . import manifest as _manifest

#: `init(enabled=...)` when it is not given: a true value turns capture off (`DisabledSession`).
DISABLED_ENV = "TENSORQUILL_DISABLED"
#: `init(quiet=...)` when it is not given: a true value leaves out the lines that say where the records go.
QUIET_ENV = "TENSORQUILL_QUIET"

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
