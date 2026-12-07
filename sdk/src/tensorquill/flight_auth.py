"""What a sender presents to the server: its token (`TOKEN_ENV`, or the one `python -m tensorquill serve` hands
to the senders of the same user on the same host in a private file, `serve_token_path` and `served_token`), the
line said once when a token would go in cleartext beyond loopback (`_say_cleartext_token`), and the TLS roots of a
`grpcs://` server (`TLS_CA_ENV`, `_read_tls_root_certs`). `judge.serve_main` writes the token file read here.
Moved out of `flight.py`, which still exports every name defined here.

Imports `flight_endpoint` and no other module of the sender; no optional package.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

from .manifest import _say
from .flight_endpoint import _host_and_port, _is_loopback


TOKEN_ENV = "TENSORQUILL_TOKEN"
TLS_CA_ENV = "TENSORQUILL_TLS_CA"


# The token `python -m tensorquill serve` gives the server it starts and hands to the senders of the same user on
# the same host (`judge.serve_main`): a file of one line, `<state>/tensorquill/serve/serve-<port>.token`, with
# <state> `$XDG_STATE_HOME` or `~/.local/state` (where the server keeps its catalog). `serve/` is a folder of serve's
# own, mode 0700, apart from the catalog's folder, which the server makes with the process's umask. The file is made
# with mode 0600 from its first byte and put in place by a rename, never through a symlink, and removed when serve
# ends. A serve stopped by SIGKILL leaves it; the next serve on that port replaces it. Only on a platform with POSIX
# owners and modes and O_NOFOLLOW (not Windows): elsewhere serve makes no senders' token and no sender reads one.
SERVE_TOKEN_FOLDER = "serve"
SERVE_TOKEN_FILE = "serve-{port}.token"
HANDS_OVER_TOKENS = hasattr(os, "O_NOFOLLOW") and hasattr(os, "getuid") and hasattr(os, "O_DIRECTORY")
# The token files a sender would not read (not private, not this user's, a symlink), each said once a process.
_SAID_TOKEN_FILES: set[str] = set()


def serve_token_path(port: int) -> Path | None:
    """Where `serve` keeps the senders' token of its Flight listener on `port`, or None when no state folder can
    be named (neither an absolute `XDG_STATE_HOME` nor an absolute `HOME`)."""
    state = os.environ.get("XDG_STATE_HOME", "")
    if not os.path.isabs(state):
        home = os.environ.get("HOME", "")
        if not os.path.isabs(home):
            return None
        state = os.path.join(home, ".local", "state")
    return Path(state) / "tensorquill" / SERVE_TOKEN_FOLDER / SERVE_TOKEN_FILE.format(port=port)


def private_folder(folder: Path) -> int:
    """A descriptor of `folder`, opened without following a symlink, when it is a folder of this user's that no
    other user can enter, list or write (no group or other permission bit). Raises OSError (PermissionError naming
    why for a folder of another user's or one open to others; ELOOP or ENOTDIR for a symlink)."""
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        found = os.fstat(handle)
        if found.st_uid != os.getuid():
            raise PermissionError(f"{folder} belongs to another user")
        if found.st_mode & 0o077:
            raise PermissionError(f"{folder} is open to other users (mode {stat.S_IMODE(found.st_mode):o})")
    except BaseException:
        os.close(handle)
        raise
    return handle


def _say_token_file(path: Path, why: str) -> None:
    if str(path) in _SAID_TOKEN_FILES:
        return
    _SAID_TOKEN_FILES.add(str(path))
    try:
        print(f"tensorquill: the senders' token at {path} is not read ({why}), so this sender presents none. Said once.",
              file=sys.stderr)
    except Exception:  # noqa: BLE001  a closed stderr is not the stream's failure
        pass


def served_token(location: str) -> str | None:
    """The token a `serve` on this host keeps for `location`'s port (`serve_token_path`), when `location` is
    loopback as written (`_is_loopback`), its folder is this user's and private (`private_folder`) and the file is
    a regular file of this user's with no group or other permission bit, opened without following a symlink; else
    None, and a file or folder that is there but fails a check is said once a process. Read at each connection, so a
    sender started before its serve, or kept across a serve started again, presents the token in force. Never
    raises."""
    try:
        if not HANDS_OVER_TOKENS:
            return None
        host, port = _host_and_port(location)
        if port is None or not _is_loopback(host):
            return None
        path = serve_token_path(port)
        if path is None:
            return None
        try:
            folder = private_folder(path.parent)
        except FileNotFoundError:
            return None
        except OSError as error:
            _say_token_file(path, f"its folder: {error.strerror or error}" if not isinstance(error, PermissionError)
                            else str(error))
            return None
        try:
            try:
                handle = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=folder)
            except FileNotFoundError:
                return None
            except OSError as error:
                _say_token_file(path, f"it cannot be opened without following a link: {error.strerror or error}")
                return None
            try:
                found = os.fstat(handle)
                if not stat.S_ISREG(found.st_mode):
                    _say_token_file(path, "it is not a regular file")
                    return None
                if found.st_uid != os.getuid() or found.st_mode & 0o077:
                    _say_token_file(path, "it belongs to another user or is open to other users "
                                          f"(mode {stat.S_IMODE(found.st_mode):o})")
                    return None
                token = os.read(handle, 4096).decode("utf-8").strip()
            finally:
                os.close(handle)
        finally:
            os.close(folder)
        return token or None
    except Exception:  # noqa: BLE001  a file that cannot be read: no token, as without serve
        return None


# The `grpc://` endpoints beyond loopback that a token was said to go to in cleartext (`_say_cleartext_token`).
_SAID_CLEARTEXT: set[str] = set()


def _say_cleartext_token(location: str, token: str | None) -> None:
    """Says once per process and endpoint (`_say`: a RuntimeWarning, logged instead under `python -W error`) that
    `token` goes to a host beyond loopback over `grpc://`, where anyone on the network path can read it and then
    send rows as this job: the server takes `--tls-cert` and `--tls-key`, and the sender `grpcs://`. Loopback is
    read from the address as written (`localhost`, 127.0.0.0/8, `::1`), never by a lookup. Nothing is refused and
    nothing raises."""
    try:
        if not token or not location.startswith("grpc://") or location in _SAID_CLEARTEXT:
            return
        rest = location[len("grpc://"):].split("/", 1)[0]
        if _is_loopback(_host_and_port(location)[0]):
            return
        _SAID_CLEARTEXT.add(location)
        _say(f"tensorquill: the token goes to {location} in cleartext (grpc://): anyone on the network path can read "
             f"it and send rows as this job. Give the server --tls-cert and --tls-key and use grpcs://{rest}. "
             "Said once.", stacklevel=3)
    except Exception:  # noqa: BLE001  nothing here may stop a run
        pass


def _read_tls_root_certs(tls_root_certs: bytes | str | os.PathLike[str] | None) -> bytes | None:
    if tls_root_certs is None:
        env_path = os.environ.get(TLS_CA_ENV)
        if not env_path:
            return None
        tls_root_certs = env_path
    if isinstance(tls_root_certs, (bytes, bytearray, memoryview)):
        return bytes(tls_root_certs)
    if isinstance(tls_root_certs, (str, os.PathLike)):
        return Path(tls_root_certs).read_bytes()
    raise TypeError(f"tls_root_certs must be bytes or a file path, got {type(tls_root_certs).__name__}")
