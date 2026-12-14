"""Where the records file goes when the output folder cannot be written (lane F, Dec 2026).

The records file is the source of truth, and in containers and on managed services the working folder
is often read-only. Read on the base of this lane (4bad9d3), on an Apple M1 Pro, macOS, Dec 4, 2026:
with the default sink, an output folder that cannot be made (its parent read-only), a folder that
exists and is read-only, and a records file that exists and is not writable each made
`tensorquill.init` raise `PermissionError` into the training script, with no records file written
anywhere. A disk that is full at the first write (a
write raising ENOSPC, simulated: no disk was filled) was already handled: `init` returned, capture
stopped at the next step with one warning, the file stayed without its end marker and a stop notice
was written beside it.

What these tests hold: for a permission or read-only reason (EACCES, EPERM, EROFS) at the start of a
run, `init`'s default sink writes the same file name under `<tempfile.gettempdir()>/tensorquill-out`
(or `tensorquill-out-<uid>` beside it when that folder is not this user's own), says so in one warning,
and everything that names the records file names the one really written. When that cannot be written
either, nothing is raised: one warning, and capture is stopped from the start.

Every test points the temporary folder into pytest's own (`tempfile.tempdir`, which `gettempdir`
returns when set; `TMPDIR` for a child process), so nothing is written outside it. Modes are denied
with chmod; a test skips where chmod does not deny (root).
"""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture, capture_files
from tensorquill import sink as _sink

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX modes and owners only")

RUN = "fb"
NAME = f"{RUN}.rank0.jsonl"


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A working folder and a temporary folder of the test's own: (work, temp)."""
    work, temp = tmp_path / "work", tmp_path / "temp"
    work.mkdir()
    temp.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    for name in ("TENSORQUILL_ENDPOINT", "TENSORQUILL_COMPRESS", "TENSORQUILL_QUIET", "TENSORQUILL_DISABLED",
                 "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    yield work, temp
    for folder in (work, temp):  # a test that failed half way leaves no folder pytest cannot clean
        for path in [folder, *folder.rglob("*")]:
            try:
                if not path.is_symlink():
                    path.chmod(0o700 if path.is_dir() else 0o600)
            except OSError:
                pass


@contextmanager
def denied(path: Path, mode: int):
    """`path` at `mode` while the block runs; skips where the mode does not deny writing."""
    before = stat.S_IMODE(path.stat().st_mode)
    path.chmod(mode)
    try:
        if os.access(path, os.W_OK):
            pytest.skip(f"this user can write a path of mode {oct(mode)} (root, or a file system without modes)")
        yield
    finally:
        path.chmod(before)


def _model():
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def _train(model, opt, steps=3):
    for _ in range(steps):
        opt.zero_grad()
        model(torch.randn(2, 4)).sum().backward()
        opt.step()


def _ours(said):
    return [str(w.message) for w in said if "tensorquill" in str(w.message).lower()]


def _run(**init):
    """`init`, three steps and `close`, the warnings recorded: (session, warnings, error raised by init)."""
    model, opt = _model()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            session = tensorquill.init(model, run_id=RUN, every=1, quiet=True, **init)
        except Exception as error:  # noqa: BLE001  today's behaviour, read by the test
            return None, _ours(said), error
        _train(model, opt)
        session.close()
    return session, _ours(said), None


def _steps(path: Path):
    out = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and "step" in record and record.get("seq") is None:
            out.append(record["step"])
    return out


def _files(folder: Path):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def _check_fell_back(work, temp, session, said, error, denied_folder):
    assert error is None, f"init raised {error!r}"
    written = temp / "tensorquill-out" / NAME
    assert Path(session._sink.path) == written
    assert _steps(written) == [0, 1, 2]
    assert (temp / "tensorquill-out" / f"{RUN}.rank0.end.json").exists()
    assert len(said) == 1, said
    message = said[0]
    assert str(denied_folder) in message  # the folder that could not be written
    assert "PermissionError" in message  # the reason
    assert str(written) in message  # the file now written, in full
    assert "not kept" in message and "sink=tensorquill.JsonlSink" in message  # kept or not, and what to set
    assert not any(p.is_file() for p in work.rglob("*")), _files(work)


# ==== Step 1: the three cases that raised, and the full disk ======================================


def test_an_output_folder_that_cannot_be_made_falls_back_to_the_temporary_folder(place):
    """The parent of `tensorquill-out` is read-only, so the folder cannot be made. Before: PermissionError
    out of `init`, nothing written."""
    work, temp = place
    with denied(work, 0o555):
        session, said, error = _run()
    _check_fell_back(work, temp, session, said, error, work / "tensorquill-out")


def test_a_read_only_output_folder_falls_back_to_the_temporary_folder(place):
    """`tensorquill-out` exists and is read-only. Before: PermissionError out of `init`."""
    work, temp = place
    (work / "tensorquill-out").mkdir()
    with denied(work / "tensorquill-out", 0o555):
        session, said, error = _run()
    _check_fell_back(work, temp, session, said, error, work / "tensorquill-out")


def test_a_records_file_that_cannot_be_written_falls_back_to_the_temporary_folder(place):
    """The folder is writable, the rank's records file exists and is not. Before: PermissionError out of
    `init`. The file in the working folder is left as it was."""
    work, temp = place
    (work / "tensorquill-out").mkdir()
    old = work / "tensorquill-out" / NAME
    old.write_text('{"step": 0}\n')
    with denied(old, 0o444):
        session, said, error = _run()
        assert old.read_text() == '{"step": 0}\n'
    assert error is None, f"init raised {error!r}"
    written = temp / "tensorquill-out" / NAME
    assert Path(session._sink.path) == written and _steps(written) == [0, 1, 2]
    assert len(said) == 1 and str(work / "tensorquill-out") in said[0] and str(written) in said[0], said


def test_a_read_only_file_system_falls_back_as_a_permission_does(place, monkeypatch):
    """EROFS is a plain OSError, not a PermissionError (as transformers' hub utilities note,
    `utils/hub.py`): a read-only root file system, which chmod cannot make, is simulated at `mkdir`."""
    work, temp = place
    real = Path.mkdir

    def read_only(self, *args, **kwargs):
        if os.path.abspath(self).startswith(str(work)):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", read_only)
    session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    written = temp / "tensorquill-out" / NAME
    assert Path(session._sink.path) == written and _steps(written) == [0, 1, 2]
    assert len(said) == 1 and "Errno 30" in said[0], said


def test_a_full_disk_at_the_first_write_stops_capture_as_before(place, monkeypatch):
    """Simulated: the sink's write raises ENOSPC (no disk was filled). Passed before this lane: `init`
    returns, capture stops at the next step with one warning, the file is left without its end marker and
    the stop notice is written beside it. No fall back: a failure once the file is open is not one."""
    work, temp = place

    def full(self, records):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(_sink.JsonlSink, "write", full)
    session, said, error = _run(min_free_bytes=0)
    assert error is None
    path = work / "tensorquill-out" / NAME
    assert Path(session._sink.path) == Path("tensorquill-out") / NAME and path.exists() and _steps(path) == []
    assert session._stopped and isinstance(session.writer_error, OSError)
    assert len(said) == 1 and "stopped capturing" in said[0], said
    assert not (work / "tensorquill-out" / f"{RUN}.rank0.end.json").exists()
    assert (work / "tensorquill-out" / f"{RUN}.rank0.stop.json").exists()
    assert not (temp / "tensorquill-out").exists()


def test_a_disk_under_the_reserve_stops_capture_as_before(place, monkeypatch):
    """The free-space reserve (`min_free_bytes`, 1 GiB by default) sees a full disk before the first write:
    passed before this lane, unchanged by it."""
    work, temp = place
    monkeypatch.setattr(capture, "_free_bytes", lambda folder: 0)
    session, said, error = _run()
    assert error is None and session._stopped and session._stop_reason == "disk_reserve"
    assert len(said) == 1 and "stopped capturing" in said[0], said
    assert not (temp / "tensorquill-out").exists()


# ==== Step 2: the fall back ======================================================================


def test_a_folder_made_before_the_file_failed_to_open_is_removed(place, monkeypatch):
    """The output folder could be made but the file in it not opened (simulated: the open raises EACCES
    for a path under the working folder): the folder made for it is not left behind, empty."""
    work, temp = place
    real = _sink.JsonlSink._open

    def refused(self, path):
        if os.path.abspath(path).startswith(str(work)):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real(self, path)

    monkeypatch.setattr(_sink.JsonlSink, "_open", refused)
    session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert not (work / "tensorquill-out").exists()
    assert Path(session._sink.path) == temp / "tensorquill-out" / NAME and len(said) == 1, said


def test_a_rejected_init_after_a_fall_back_keeps_the_folder_and_removes_its_empty_file(place, monkeypatch):
    """`init` undoes what it opened when a later step raises (here the stream's attach, made to raise): the
    empty records file it made goes, and the fall back folder stays, at 0700 and empty. The folder is never
    removed: another rank may have checked it and be about to open its own file in it, and a removal there
    would let that open make the folder again at the umask's mode (the review of 80221cfa)."""
    work, temp = place
    import tensorquill.flight as flight

    def refused(*args, **kwargs):
        raise ValueError("refused for the test")

    monkeypatch.setattr(flight, "attach", refused)
    with denied(work, 0o555):
        session, said, error = _run()
    assert isinstance(error, ValueError) and session is None
    assert (temp / "tensorquill-out").is_dir() and _files(temp) == [], _files(temp)
    assert stat.S_IMODE((temp / "tensorquill-out").stat().st_mode) == 0o700


def test_the_warnings_point_at_the_line_that_called_init(place):
    """As every warning `init` gives (`test_init_warning_location.py`): the fall back's, and the stop's when the
    fall back cannot be written either."""
    work, temp = place
    model, _ = _model()
    with denied(work, 0o555):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            tensorquill.init(model, run_id=RUN, every=1, quiet=True).close()
            with denied(temp / "tensorquill-out", 0o500):
                tensorquill.init(model, run_id="fb2", every=1, quiet=True).close()
    ours = [w for w in said if "tensorquill" in str(w.message).lower()]
    assert len(ours) == 2, [str(w.message) for w in ours]
    assert [w.filename for w in ours] == [__file__, __file__], [(w.filename, str(w.message)) for w in ours]
    assert "stopped capturing" in str(ours[1].message), str(ours[1].message)


def test_an_error_at_opening_that_is_not_a_permission_raises_as_before(place, monkeypatch):
    """Only a permission or a read-only file system falls back: another error opening the first file (here
    ENOSPC, simulated at the open) is raised out of `init`, as before this lane, and nothing goes to the
    temporary folder."""
    work, temp = place
    real = _sink.JsonlSink._open

    def full(self, path):
        if os.path.abspath(path).startswith(str(work)):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
        return real(self, path)

    monkeypatch.setattr(_sink.JsonlSink, "_open", full)
    session, said, error = _run()
    assert isinstance(error, OSError) and error.errno == errno.ENOSPC, error
    assert not (temp / "tensorquill-out").exists()


def test_with_an_endpoint_and_both_folders_unwritable_init_attaches_nothing(place, monkeypatch):
    """With TENSORQUILL_ENDPOINT set there is no records file to stream once both places fail: `init` returns a
    stopped session, starts no sender and raises nothing (`flight.attach` refuses a sink with no file)."""
    work, temp = place
    monkeypatch.setenv("TENSORQUILL_ENDPOINT", "grpc://127.0.0.1:9")
    (temp / "tensorquill-out").mkdir(mode=0o700)
    with denied(work, 0o555), denied(temp / "tensorquill-out", 0o500):
        session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert session._stopped and type(session._sink) is tensorquill.MemorySink
    assert len(said) == 1 and "stopped capturing" in said[0], said


def test_the_records_file_under_the_fall_back_is_for_this_user_alone(place):
    """Whatever the umask, the records file made under the fall back is 0600 (the folder is 0700 too)."""
    work, temp = place
    old = os.umask(0o022)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        os.umask(old)
    assert error is None
    assert stat.S_IMODE(Path(session._sink.path).stat().st_mode) == 0o600


def test_a_fall_back_folder_made_again_between_its_check_and_the_open_is_not_written_into(place, monkeypatch):
    """The race the review of 80221cfa read: the folder is checked, then removed (by another process's undo, as
    80221cfa did) before the open, whose mkdir makes it again at the umask's mode (0755 here). Simulated by
    removing the folder right after the check. The folder is checked again once the file is open; one that is
    no longer this user's alone is not written into: capture stops with one warning, the empty file goes."""
    work, temp = place
    real = capture.fallback_folder

    def removed_after_the_check():
        folder, made = real()
        folder.rmdir()
        return folder, made

    monkeypatch.setattr(capture_files, "fallback_folder", removed_after_the_check)
    old = os.umask(0o022)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        os.umask(old)
    assert error is None, f"init raised {error!r}"
    assert session._stopped and type(session._sink) is tensorquill.MemorySink
    assert len(said) == 1 and "stopped capturing" in said[0], said
    assert _files(temp) == [], _files(temp)


def test_a_temporary_folder_every_user_can_write_without_the_sticky_bit_is_not_used(place):
    """In a folder every user can write and that has no sticky bit, any user can rename or remove another's
    folder: no fall back is made there. One warning that says so, capture stopped, nothing raised."""
    work, temp = place
    temp.chmod(0o777)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        temp.chmod(0o700)
    assert error is None, f"init raised {error!r}"
    assert session._stopped and len(said) == 1 and "sticky" in said[0], said
    assert _files(temp) == [] and not (temp / "tensorquill-out").exists()


def test_a_temporary_folder_with_the_sticky_bit_is_used(place):
    """/tmp's usual mode, 1777: the fall back is made there."""
    work, temp = place
    temp.chmod(0o1777)
    if not stat.S_IMODE(temp.stat().st_mode) & stat.S_ISVTX:
        pytest.skip("the sticky bit could not be set on a folder here")
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        temp.chmod(0o700)
    assert error is None and Path(session._sink.path) == temp / "tensorquill-out" / NAME
    assert len(said) == 1, said


def test_a_file_named_like_the_output_folder_falls_back(place):
    """A file named tensorquill-out in the working folder: making the folder fails with EEXIST, and the records
    go to the fall back (before Dec 5, 2026, FileExistsError out of init)."""
    work, temp = place
    (work / "tensorquill-out").write_text("not a folder\n")
    session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert Path(session._sink.path) == temp / "tensorquill-out" / NAME and _steps(Path(session._sink.path)) == [0, 1, 2]
    assert len(said) == 1 and "FileExistsError" in said[0], said
    assert (work / "tensorquill-out").read_text() == "not a folder\n"


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ENOTDIR])
def test_a_missing_or_not_a_folder_place_falls_back(place, monkeypatch, code):
    """ENOENT (a working folder deleted under the job, a missing parent) and ENOTDIR at the open, simulated for a
    path under the working folder: the records go to the fall back."""
    work, temp = place
    real = _sink.JsonlSink._open

    def gone(self, path):
        if os.path.abspath(path).startswith(str(work)):
            raise OSError(code, os.strerror(code), str(path))
        return real(self, path)

    monkeypatch.setattr(_sink.JsonlSink, "_open", gone)
    session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert Path(session._sink.path) == temp / "tensorquill-out" / NAME and len(said) == 1, said


def test_a_temporary_folder_its_group_can_write_without_the_sticky_bit_is_not_used(place):
    """As for one every user can write: any user of the group could rename or remove another's folder there."""
    work, temp = place
    temp.chmod(0o770)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        temp.chmod(0o700)
    assert error is None, f"init raised {error!r}"
    assert session._stopped and len(said) == 1 and "sticky" in said[0], said
    assert not (temp / "tensorquill-out").exists()


def test_a_umask_that_takes_the_owners_bits_still_gives_a_usable_folder(place):
    """Under umask 0277, mkdir(mode=0o700) gives 0500, which its owner cannot write: the folder is set to 0700
    once made, and the run is recorded there."""
    work, temp = place
    old = os.umask(0o277)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        os.umask(old)
    assert error is None and not session._stopped, said
    folder = temp / "tensorquill-out"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert _steps(folder / NAME) == [0, 1, 2]


def test_the_files_beside_the_records_under_the_fall_back_are_for_this_user_alone(place):
    """The run manifest, the end marker and the beat file in a fall back folder are 0600 whatever the umask, as
    the records file is."""
    work, temp = place
    model, opt = _model()
    old = os.umask(0o022)
    try:
        with denied(work, 0o555):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                session = tensorquill.init(model, run_id=RUN, every=1, quiet=True, heartbeat_seconds=0.05)
                _train(model, opt)
                session.close()
    finally:
        os.umask(old)
    folder = temp / "tensorquill-out"
    names = [f"{RUN}.run.json", f"{RUN}.rank0.end.json", f"{RUN}.rank0.beat.json", NAME]
    modes = {name: oct(stat.S_IMODE((folder / name).stat().st_mode)) for name in names}
    assert set(modes.values()) == {"0o600"}, modes


def test_a_ranks_settings_and_stop_notice_under_the_fall_back_are_for_this_user_alone(place, monkeypatch):
    """Rank 1 writes its settings file beside its records; a write that fails (ENOSPC, simulated) leaves a stop
    notice there. Both are 0600 in a fall back folder whatever the umask."""
    work, temp = place
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")

    def full(self, records):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(_sink.JsonlSink, "write", full)
    old = os.umask(0o022)
    try:
        with denied(work, 0o555):
            session, said, error = _run(min_free_bytes=0)
    finally:
        os.umask(old)
    assert error is None and session._stopped
    folder = temp / "tensorquill-out"
    modes = {name: oct(stat.S_IMODE((folder / name).stat().st_mode))
             for name in (f"{RUN}.rank1.settings.json", f"{RUN}.rank1.stop.json", f"{RUN}.rank1.jsonl")}
    assert set(modes.values()) == {"0o600"}, modes


def test_a_start_in_a_writable_folder_names_the_file_an_earlier_start_fell_back_to(place):
    """A run that fell back once and can write the working folder at its next start writes a second file there:
    one warning names both, and nothing is moved or merged."""
    work, temp = place
    with denied(work, 0o555):
        _run()
    earlier = temp / "tensorquill-out" / NAME
    before = earlier.read_bytes()
    session, said, error = _run()
    assert error is None and Path(session._sink.path) == Path("tensorquill-out") / NAME
    assert len(said) == 1, said
    assert str(earlier) in said[0] and str(work / "tensorquill-out" / NAME) in said[0], said
    assert earlier.read_bytes() == before and _steps(work / "tensorquill-out" / NAME) == [0, 1, 2]


def test_a_writable_output_folder_is_used_as_before(place):
    work, temp = place
    session, said, error = _run()
    assert error is None and said == []
    assert Path(session._sink.path) == Path("tensorquill-out") / NAME
    assert _steps(work / "tensorquill-out" / NAME) == [0, 1, 2]
    assert not (temp / "tensorquill-out").exists()


def test_the_fall_back_folder_is_made_for_this_user_alone(place):
    work, temp = place
    with denied(work, 0o555):
        _run()
    assert stat.S_IMODE((temp / "tensorquill-out").stat().st_mode) == 0o700


def test_a_fall_back_folder_of_another_user_is_passed_over_for_one_of_this_users(place, monkeypatch):
    """A shared temporary folder is writable by everyone: a `tensorquill-out` there that belongs to another user
    is not written into. Another owner is simulated by giving `os.getuid` another number."""
    work, temp = place
    (temp / "tensorquill-out").mkdir(mode=0o700)
    other = os.getuid() + 4242
    monkeypatch.setattr(os, "getuid", lambda: other)
    with denied(work, 0o555):
        session, said, error = _run()
    assert error is None
    written = temp / f"tensorquill-out-{other}" / NAME
    assert Path(session._sink.path) == written and _steps(written) == [0, 1, 2]
    assert _files(temp / "tensorquill-out") == []
    assert len(said) == 1 and str(written) in said[0], said


def test_a_fall_back_folder_others_can_write_or_a_link_is_passed_over(place):
    """`tensorquill-out` is this user's but writable by others, and `tensorquill-out-<uid>` is a link: neither
    is used, nothing is written anywhere, and capture stops with one warning."""
    work, temp = place
    (temp / "tensorquill-out").mkdir()
    (temp / "tensorquill-out").chmod(0o777)
    elsewhere = temp / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    (temp / f"tensorquill-out-{os.getuid()}").symlink_to(elsewhere)
    with denied(work, 0o555):
        session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert session._stopped and session.writer_error is not None
    assert _files(temp) == [], _files(temp)
    assert len(said) == 1, said


def test_everything_that_names_the_records_file_names_the_one_written(place, monkeypatch, capsys):
    """The start and close lines on standard error, the run manifest, the end marker, the beat file and the
    file the stream sender is given all name the file under the temporary folder."""
    work, temp = place
    given = []

    def attach(sink, *args, **kwargs):
        given.append(_sink.records_file_of(sink))
        return sink

    import tensorquill.flight as flight

    monkeypatch.setattr(flight, "attach", attach)
    model, opt = _model()
    with denied(work, 0o555):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            session = tensorquill.init(model, run_id=RUN, every=1, heartbeat_seconds=0.05)
            _train(model, opt)
            session.close()
    folder = temp / "tensorquill-out"
    written = folder / NAME
    assert given == [written]
    err = capsys.readouterr().err
    assert f"to {written}." in err and f"are in {written}" in err, err
    assert (folder / f"{RUN}.run.json").exists() and (folder / f"{RUN}.rank0.end.json").exists()
    assert any(name.endswith(".beat.json") for name in _files(folder)), _files(folder)
    assert not any(p.is_file() for p in work.rglob("*"))


def test_a_second_writer_of_the_run_writes_beside_the_first_in_the_fall_back_folder(place):
    """As in the working folder: the second writer finds the file held and writes `<name>.<pid>.jsonl` beside it,
    saying so once, beside the fall back's own warning."""
    work, temp = place
    one_model, one_opt = _model()
    two_model, two_opt = _model()
    with denied(work, 0o555):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            one = tensorquill.init(one_model, run_id=RUN, every=1, quiet=True)
            first = len(_ours(said))
            two = tensorquill.init(two_model, run_id=RUN, every=1, quiet=True)
            _train(one_model, one_opt)
            _train(two_model, two_opt)
            two.close()
            one.close()
    folder = temp / "tensorquill-out"
    assert Path(one._sink.path) == folder / NAME
    assert Path(two._sink.path) == folder / f"{RUN}.rank0.{os.getpid()}.jsonl"
    assert Path(two._sink.other_writer) == folder / NAME
    messages = _ours(said)[first:]
    assert len(messages) == 2, messages
    assert any(str(two._sink.path) in m and "not kept" in m for m in messages), messages
    assert any("held by another writer" in m for m in messages), messages


def test_a_run_started_again_appends_to_the_file_it_fell_back_to(place):
    work, temp = place
    with denied(work, 0o555):
        _run()
        written = temp / "tensorquill-out" / NAME
        before = written.read_bytes()
        session, said, error = _run()
    assert error is None and Path(session._sink.path) == written
    after = written.read_bytes()
    assert after.startswith(before) and len(_steps(written)) == 6
    restarted = [m for m in said if "numbers its steps from 0 again" in m]
    assert len(restarted) == 1 and str(written) in restarted[0] and "the last written being step 2" in restarted[0]
    said = [m for m in said if m not in restarted]
    assert len(said) == 1, said


def test_a_start_that_could_write_and_one_that_could_not_write_two_files(place):
    """One attempt in the working folder, the next (its file now not writable) under the temporary folder:
    two files of the same run and rank, each with its own attempt's steps. Nothing joins them: a reader
    given one file reads that attempt alone."""
    work, temp = place
    _run()
    kept = work / "tensorquill-out" / NAME
    before = kept.read_bytes()
    with denied(kept, 0o444):
        session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert kept.read_bytes() == before
    assert _steps(temp / "tensorquill-out" / NAME) == [0, 1, 2]
    assert len(said) == 1 and str(work / "tensorquill-out") in said[0], said


def test_a_read_only_folder_whose_records_file_is_writable_is_not_left(place):
    """The rank's file is there from an earlier attempt and can still be appended to, though its folder is
    read-only: the file opens, so the records go on into it, as before this lane (the file is where it was,
    so the attempts stay in one file). What cannot be written beside it (the beat file, the end marker) is
    said as before; nothing goes to the temporary folder."""
    work, temp = place
    _run()
    kept = work / "tensorquill-out" / NAME
    with denied(work / "tensorquill-out", 0o555):  # the folder only: the file stays writable
        session, said, error = _run()
    assert error is None and Path(session._sink.path) == Path("tensorquill-out") / NAME
    assert len(_steps(kept)) == 6
    assert not (temp / "tensorquill-out").exists()
    # What the user sees, as before this lane: the run manifest and the end marker could not be written (one
    # warning each), the beat file neither (a line on the tensorquill logger). The first attempt's end
    # marker could not be removed either: it stays, for a file that has grown past it since.
    restarted = [m for m in said if "numbers its steps from 0 again" in m]
    assert len(restarted) == 1, said
    said = [m for m in said if m not in restarted]
    assert len(said) == 2, said
    assert any("run manifest" in m for m in said) and any("end marker" in m and "not closed" in m for m in said)
    assert (work / "tensorquill-out" / f"{RUN}.rank0.end.json").exists()


def test_the_gzip_form_falls_back_in_its_own_form(place):
    work, temp = place
    with denied(work, 0o555):
        session, said, error = _run(compress="gzip")
    assert error is None, f"init raised {error!r}"
    assert Path(session._sink.path) == temp / "tensorquill-out" / f"{RUN}.rank0.jsonl.gz"


def test_with_the_fall_back_unwritable_too_capture_stops_with_one_warning(place):
    work, temp = place
    with denied(work, 0o555), denied(temp, 0o555):
        session, said, error = _run()
    assert error is None, f"init raised {error!r}"
    assert session._stopped and isinstance(session.writer_error, OSError)
    assert len(said) == 1, said
    assert str(work / "tensorquill-out") in said[0] and str(temp) in said[0], said
    assert _files(work) == [] and _files(temp) == []


def test_capture_never_raises_under_warnings_as_errors(place):
    """Under a filter that makes a RuntimeWarning an error (as `python -W error`), the fall back's warning is
    logged instead and capture goes on; with the fall back unwritable too, capture stops and nothing raises."""
    work, temp = place
    model, opt = _model()
    with denied(work, 0o555):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session = tensorquill.init(model, run_id=RUN, every=1, quiet=True)
            _train(model, opt)
            session.close()
        assert _steps(temp / "tensorquill-out" / NAME) == [0, 1, 2]
        with denied(temp / "tensorquill-out", 0o500):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                session = tensorquill.init(model, run_id="fb2", every=1, quiet=True)
                _train(model, opt)
                session.close()
    assert session._stopped


SCRIPT = """
import torch, tensorquill
from torch import nn
model = nn.Linear(4, 4)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
session = tensorquill.init(model, run_id="fb", every=1)
for _ in range(3):
    opt.zero_grad(); model(torch.randn(2, 4)).sum().backward(); opt.step()
session.close()
print("TRAINED")
"""


def test_a_job_under_python_w_error_falls_back_and_trains(place):
    work, temp = place
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL_")}
    env.update(TMPDIR=str(temp), PYTHONPATH=os.pathsep.join([str(Path(tensorquill.__file__).parents[1]),
                                                             env.get("PYTHONPATH", "")]))
    with denied(work, 0o555):
        # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which -W error would make
        # an import error before the code under test runs: that one warning is let through (as in
        # test_cleartext_token.py).
        done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", SCRIPT],
                              cwd=work, env=env,
                              capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "TRAINED" in done.stdout, done.stderr
    written = temp / "tensorquill-out" / NAME
    assert _steps(written) == [0, 1, 2]
    assert "not kept" in done.stderr and NAME in done.stderr, done.stderr


# ==== Faults found by the review of 80221cfa (Dec 4, 2026), each failing there ===================


def test_a_fall_back_folder_of_this_users_that_others_can_read_is_not_written_into(place):
    """From the review of 80221cfa. The fall back folder is made 0700, for this user alone. A tensorquill-out under the temporary
    folder that this user made earlier at 0755 (mkdir with the usual umask) passes the check, which reads only the
    write bits (0o022): at 80221cfa the records file, the run manifest (with its config), the end marker and the
    beat file are written there at 0644, readable by every user of a shared /tmp."""
    work, temp = place
    (temp / "tensorquill-out").mkdir()
    (temp / "tensorquill-out").chmod(0o755)
    old = os.umask(0o022)
    try:
        with denied(work, 0o555):
            session, said, error = _run()
    finally:
        os.umask(old)
    assert error is None
    written = Path(session._sink.path)
    folder_mode = stat.S_IMODE(written.parent.stat().st_mode)
    assert not folder_mode & 0o077, (str(written), oct(folder_mode))


CWD_UNREADABLE = """
import os, sys, tempfile
import torch, tensorquill
from torch import nn
work, parent, temp = sys.argv[1], sys.argv[2], sys.argv[3]
tempfile.tempdir = temp
sys.path = [p for p in sys.path if p]
os.chdir(work)
os.chmod(work, 0o555)
os.chmod(parent, 0)
try:
    try:
        os.getcwd()
    except OSError:
        print("GETCWD_FAILS")
    else:
        print("GETCWD_WORKS")
    model = nn.Linear(4, 4)
    try:
        session = tensorquill.init(model, run_id="cw", every=1, quiet=True)
    except BaseException as error:
        print("RAISED", type(error).__name__, error)
    else:
        session.close()
        print("RETURNED")
finally:
    os.chmod(parent, 0o755)
    os.chmod(work, 0o755)
"""


def test_a_working_folder_whose_path_cannot_be_read_still_falls_back(tmp_path):
    """From the review of 80221cfa. The working folder is read-only and os.getcwd() fails (an ancestor of mode 000: EACCES on macOS; Linux's
    getcwd needs no permission, so there this skips). The first open fails with EACCES, a permission reason, and
    at 80221cfa _open_records_file's os.path.abspath(path.parent) (capture.py, before any try) raises
    PermissionError out of init into the training script."""
    temp = tmp_path / "temp"
    temp.mkdir()
    parent = tmp_path / "parent"
    work = parent / "work"
    work.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL_")}
    env["PYTHONPATH"] = os.pathsep.join([str(Path(tensorquill.__file__).parents[1]), env.get("PYTHONPATH", "")])
    try:
        done = subprocess.run([sys.executable, "-c", CWD_UNREADABLE, str(work), str(parent), str(temp)],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    finally:
        parent.chmod(0o755)
        work.chmod(0o755)
    if "GETCWD_WORKS" in done.stdout:
        pytest.skip("os.getcwd() needs no permission here")
    assert "RETURNED" in done.stdout, done.stdout + done.stderr


# ==== Faults found by the second review, at 8118db3b (Dec 5, 2026) ==================================


def test_a_deleted_working_folder_does_not_raise_into_training(tmp_path):
    """From the second review (8118db3b): the working folder is deleted under the job, so os.getcwd() fails and
    making tensorquill-out fails with ENOENT; init raised FileNotFoundError into training there. It falls back."""
    script = """
import os, sys, torch, tensorquill
os.rmdir(os.getcwd())
model = torch.nn.Linear(4, 1)
session = tensorquill.init(model, run_id="gone", every=2, endpoint=None)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(4):
    optimizer.zero_grad()
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
session.close()
print("TRAINED")
"""
    work = tmp_path / "work"
    work.mkdir()
    temporary = tmp_path / "tmp"
    temporary.mkdir(mode=0o700)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TENSORQUILL_")}
    env["PYTHONPATH"] = os.pathsep.join([str(Path(tensorquill.__file__).parents[1]),
                                         *filter(None, [os.environ.get("PYTHONPATH")])])
    env["TMPDIR"] = str(temporary)
    done = subprocess.run([sys.executable, "-c", script], cwd=work, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0 and "TRAINED" in done.stdout, done.stderr[-2000:]
    written = temporary / "tensorquill-out" / "gone.rank0.jsonl"
    assert written.exists() and "could not write gone.rank0.jsonl" in done.stderr, done.stderr[-2000:]
