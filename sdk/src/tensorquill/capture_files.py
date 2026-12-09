"""Opening `init`'s default records file, below `Session`: `<TENSORQUILL_DIR>/<run_id>.rank<N>.jsonl`
(or `tensorquill-out/<run_id>.rank<N>.jsonl` under the working folder when `TENSORQUILL_DIR` is unset),
or a folder of the user's own under the temporary folder when that cannot be written, with
the steps that undo the open if `init` fails later. Moved out of `capture.py` as it stood, which re-exports
every name here, so `tensorquill.capture.<name>` still resolves.

- `_open_records_file` and `_open_default_sink`, and what they say in a warning (`_shown`, `_brief_error`).
- The undo steps `init` registers as it goes: `_undo` runs them, newest first; `_restore_file` makes one.

`_open_records_file` looks `fallback_folder` up here, where its test replaces it.

Imports the standard library and the package's `sink.py`, `manifest.py` and `tracker.py` only. It must not
import `capture.py`: `capture.py` imports it.
"""

from __future__ import annotations

import errno
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from .sink import (
    OUTPUT_FOLDER,
    JsonlSink,
    fallback_folder,
    fallback_folder_unchanged,
    fallen_back_files,
    falls_back,
    records_file_name,
    resolve_records_path,
)
from . import environment as _environment
from . import manifest as _manifest
from .tracker import RunInfo


def _undo(undo: list[Callable[[], Any]]) -> None:
    """Run the undo steps registered so far, newest first. Each is tried on its own, so one that
    fails leaves the others to run; the error that started the undoing is the one raised."""
    while undo:
        try:
            undo.pop()()
        except Exception:  # noqa: BLE001
            pass


def _open_default_sink(path: Path, undo: list[Callable[[], Any]]) -> JsonlSink:
    """`init`'s default `JsonlSink`, locked (`sink.JsonlSink`: a second writer of `path` writes a file
    of its own, `sink.path`), with what undoes it: closed, and the file and the folders made for it
    removed when they did not exist before and are still empty."""
    made = [folder for folder in (path.parent, *path.parent.parents) if not folder.exists()]
    try:
        sink = JsonlSink(path)
    except BaseException:
        for folder in made:  # a folder made before the file failed to open is not left behind
            try:
                folder.rmdir()
            except OSError:
                break
        raise

    def remove() -> None:
        sink.close()
        if sink.created and sink.path.exists() and sink.path.stat().st_size == 0:
            sink.path.unlink()
        for folder in made:  # innermost first
            try:
                folder.rmdir()
            except OSError:
                break

    undo.append(remove)
    return sink


def _open_records_file(run: RunInfo, compress: str | None,
                       undo: list[Callable[[], Any]]) -> tuple[JsonlSink | None, str | None, BaseException | None]:
    """`init`'s default records file, `<TENSORQUILL_DIR or tensorquill-out>/<run_id>.rank<N>.jsonl`, opened
    (`_open_default_sink`): `(sink, None, None)`, with one warning when a file of the same run and rank is under a
    fall back folder from an earlier start (`sink.fallen_back_files`). When that file or its folder cannot be made or
    opened for a permission, a read-only file system, or a place that is not there or not a folder
    (`sink.falls_back`: also a working folder deleted under the job), the same file name under `sink.fallback_folder()`,
    said in one warning that names the place that could not be written, the reason, the file now written and
    that a temporary folder is usually not kept after the job. When the fall back cannot be opened either:
    `(None, message, error)`, the one warning `init` gives as it stops capture, and the fall back's error.
    Any other error opening the first file (a full disk, ENOSPC) is raised, as before."""
    name = records_file_name(run.run_id, run.rank)
    configured_dir = _environment.records_dir()
    base_folder = Path(configured_dir) if configured_dir is not None else Path(OUTPUT_FOLDER)
    path, said = resolve_records_path(base_folder / name, compress)
    try:
        sink = _open_default_sink(path, undo)
    except OSError as error:
        if not falls_back(error):
            raise
        first = error
    else:
        if said:  # said once the file is open, so it is said of the file written
            _manifest._say(said, stacklevel=3)
        earlier = fallen_back_files(name)
        if earlier:
            _manifest._say(
                f"tensorquill.init can write {_shown(sink.path)}, but an earlier start of run {run.run_id!r} (rank "
                f"{run.rank}) fell back to {', '.join(_shown(p) for p in earlier)} when it could not write the working "
                "folder, so this run's records are now in two files in two places. Nothing is moved or merged: read "
                "each file, or copy the earlier one out of the temporary folder before it is removed.", stacklevel=3)
        return sink, None, None
    where = _shown(path.parent)
    try:
        base: str | None = tempfile.gettempdir()
    except Exception:  # noqa: BLE001  no temporary folder: said below as the fall back's error
        base = None
    try:
        # The fall back folder is never removed, not even when `init` is undone (`sink.fallback_folder`).
        folder, identity = fallback_folder()
        path, said = resolve_records_path(folder / name, compress)
        sink = _open_default_sink(path, undo)
        if not fallback_folder_unchanged(folder, identity):
            # Removed and made again between the check and the open (the open's mkdir uses the umask's mode),
            # or replaced: not written into. The sink's undo closes it and removes what the open made.
            _undo([undo.pop()])
            raise PermissionError(errno.EACCES, f"{folder} changed between its check and the open of {name} (it "
                                                "was removed and made again, or replaced), so it is not written into")
        if sink.created:  # this user's alone whatever the umask, as its folder is (0700)
            try:
                os.chmod(sink.path, 0o600)
            except OSError:
                pass
        _manifest.mark_private(folder)  # the files written beside the records there are 0600 too
    except Exception as error:  # noqa: BLE001  capture stops; nothing is raised into training
        temporary = f"under the temporary folder {base}" if base else "under a temporary folder (none was found)"
        return None, (
            f"TensorQuill stopped capturing for this session: tensorquill.init could not write {name} in {where} "
            f"({_brief_error(first)}), nor in its fall back folder {temporary} ({_brief_error(error)}). Nothing of this "
            "session is recorded or sent, and training goes on and does not wait. To record it, give it a folder it "
            "can write: set TENSORQUILL_DIR, start the job in a writable working folder, pass "
            "sink=tensorquill.JsonlSink(path) to tensorquill.init, or set TMPDIR to a writable folder. The cause is "
            "session.writer_error."), error
    if said:
        _manifest._say(said, stacklevel=3)
    _manifest._say(
        f"tensorquill.init could not write {name} in {where} ({_brief_error(first)}), so this session writes its "
        f"records to {_shown(sink.path)} instead, and capture goes on. That folder is under the temporary "
        f"folder {base}, which is usually not kept after the job (a container's /tmp, a Kubernetes emptyDir and a "
        "Slurm job's private /tmp go with the job): copy the file out before the job ends, or choose a folder that "
        "is kept by setting TENSORQUILL_DIR, starting the job in a writable working folder, or passing "
        "sink=tensorquill.JsonlSink(path) to tensorquill.init. TMPDIR moves this fall back.", stacklevel=3)
    return sink, None, None


def _shown(path: Path) -> str:
    """`path` made absolute for a warning, or as given when that fails: `os.path.abspath` of a relative path
    calls `os.getcwd()`, which raises where a folder above the working folder cannot be read (macOS). Never
    raises."""
    try:
        return os.path.abspath(path)
    except Exception:  # noqa: BLE001
        try:
            return os.fspath(path)
        except Exception:  # noqa: BLE001
            return str(path)


def _brief_error(error: BaseException) -> str:
    """`error` in one bounded line, for a warning. Never raises."""
    try:
        return " ".join(f"{type(error).__name__}: {error}".split())[:300]
    except Exception:  # noqa: BLE001  an error whose str() raises
        return type(error).__name__


def _restore_file(path: Path) -> Callable[[], None]:
    """An undo step that puts `path` back as it is now: its bytes, or no file."""
    try:
        before: bytes | None = path.read_bytes()
    except OSError:
        before = None

    def restore() -> None:
        if before is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(before)

    return restore
