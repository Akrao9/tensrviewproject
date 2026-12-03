"""A caller's sink: one whose `path` is not path-like (lane AS-7), and a sink written again after a
write that failed partway (lane AD4, item 3).
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import manifest as mf
from tensorquill import sink as _sink
from tensorquill.sink import JsonlSink, MemorySink


# ==== Lane AS-7 ===================================================================================
# Lane AS-7: a caller's sink whose `path` is not path-like.
#
# A sink passed to `tensorquill.init` may carry any `path` attribute. Before this lane one that
# `pathlib.Path` cannot take (None excepted: an int, bytes, any other object, a `__fspath__` that
# raises) or that names no file (`""`, `"."`) failed `init` on every rank: at rank 0 in
# `manifest.local_manifest_path`, at the other ranks in `sink.clear_end_marker`. The capture path's
# rule is that capture never raises into training, also under `python -W error`.
#
# Such a sink is now taken as the code already takes a sink with no `path` (a `MemorySink`): no
# end marker, no rank settings file and no run manifest is written for it, and its records still
# reach its `write`. Unlike a sink with no `path`, whose having no file is what it is, a `path`
# that is set and cannot be read is said once at `init`, by its type and why, on every rank. A
# sink with no `path` or a `path` of None stays silent, and one with a real path is unchanged.


class _PathSink(MemorySink):
    """A caller's sink that keeps its records in memory and carries a `path` of any kind."""

    def __init__(self, path):
        super().__init__()
        self.path = path


class _Opaque:
    """An object that is not path-like."""


class _BadFspath:
    """An `os.PathLike` whose `__fspath__` raises."""

    def __fspath__(self):
        raise RuntimeError("no path here")


NOT_PATHS = [
    pytest.param(42, "int", id="int"),
    pytest.param(_Opaque(), "_Opaque", id="object"),
    pytest.param(b"r.rank0.jsonl", "bytes", id="bytes"),
    pytest.param(_BadFspath(), "_BadFspath", id="fspath-raises"),
    pytest.param("", "str", id="empty-str"),
    pytest.param(".", "str", id="dot"),
]


@pytest.fixture
def here(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MLFLOW_EXPERIMENT_NAME", mf.PROJECT_ENV, mf.NAME_ENV) \
                or name.startswith(("SLURM_", "OMPI_", "PMI_", "TORCHELASTIC_", "TENSORQUILL_", "MLFLOW_", "WANDB_")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def _as_rank(monkeypatch, rank: int) -> None:
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "2")


def _train(sink, steps: int = 2):
    """`init` with `sink`, `steps` optimizer steps and `close`; what TensorQuill said on the way."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=sink, run_id="as7", every=1, heartbeat_seconds=None,
                                   stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(steps):
            model(torch.randn(2, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
        session.close()
    return session, [str(w.message) for w in caught if "tensorquill" in str(w.message).lower()]


def _files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


# --- The fault: init failed on such a sink --------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("path, type_name", NOT_PATHS)
def test_init_and_close_do_not_raise_on_a_sink_whose_path_is_not_path_like(here, monkeypatch, rank, path,
                                                                           type_name):
    _as_rank(monkeypatch, rank)
    sink = _PathSink(path)
    session, said = _train(sink)
    assert [r["step"] for r in sink.records if "step" in r and r.get("record") != "scalars"] == [0, 1]
    assert session.writer_error is None
    # Nothing is written for a sink with no records file: no end marker, settings file or manifest.
    assert _files(here) == []


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("path, type_name", NOT_PATHS)
def test_such_a_sink_is_said_once_at_init_by_its_type_and_nothing_at_close(here, monkeypatch, rank, path, type_name):
    _as_rank(monkeypatch, rank)
    _, said = _train(_PathSink(path))
    assert len(said) == 1, said
    assert "_PathSink" in said[0] and f"({type_name}" in said[0], said[0]
    assert "no records file" in said[0] and "end marker" in said[0], said[0]


@pytest.mark.parametrize("path", [p.values[0] for p in NOT_PATHS], ids=[p.id for p in NOT_PATHS])
def test_clear_end_marker_never_raises(path):
    assert _sink.clear_end_marker(path) is None


# --- The one rule: `sink.records_file_of` ---------------------------------------------------------


class _RaisingPath(MemorySink):
    @property
    def path(self):
        raise OSError("gone")


class _StrFspath:
    def __fspath__(self):
        return "out/r.rank0.jsonl"


def test_records_file_of_reads_a_path_and_takes_anything_else_as_no_file(tmp_path):
    assert _sink.records_file_of(MemorySink()) is None
    assert _sink.records_file_of(_PathSink(None)) is None
    assert _sink.records_file_of(_PathSink("out/r.rank0.jsonl")) == Path("out/r.rank0.jsonl")
    assert _sink.records_file_of(_PathSink(_StrFspath())) == Path("out/r.rank0.jsonl")
    sink = JsonlSink(tmp_path / "r.rank0.jsonl")
    try:
        assert _sink.records_file_of(sink) == tmp_path / "r.rank0.jsonl"
    finally:
        sink.close()
    for param in NOT_PATHS:
        assert _sink.records_file_of(_PathSink(param.values[0])) is None, param.id
    assert _sink.records_file_of(_RaisingPath()) is None


def test_records_file_of_says_only_a_path_that_is_set_and_is_no_files():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _sink.records_file_of(MemorySink(), say=True)
        _sink.records_file_of(_PathSink(None), say=True)
        _sink.records_file_of(_PathSink("out/r.rank0.jsonl"), say=True)
        _sink.records_file_of(_PathSink(42))  # not asked to say
    assert caught == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _sink.records_file_of(_RaisingPath(), say=True)
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and "reading it raised OSError: gone" in said[0] and "_RaisingPath" in said[0], said


def test_records_file_of_never_raises_when_warnings_are_errors(caplog):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _sink.records_file_of(_PathSink(42), say=True) is None
    assert "is not a records file" in caplog.text


def test_write_end_marker_given_no_files_path_says_so_and_returns_false():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _sink.write_end_marker(42, run_id="as7", rank=0, attempt=1) is False
    said = [str(w.message) for w in caught]
    assert len(said) == 1 and "could not write the end marker 42" in said[0], said


# --- The controls ---------------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("kind", ["no-path", "none"])
def test_a_sink_with_no_path_or_a_path_of_none_writes_nothing_and_says_nothing(here, monkeypatch, rank, kind):
    _as_rank(monkeypatch, rank)
    sink = MemorySink() if kind == "no-path" else _PathSink(None)
    session, said = _train(sink)
    assert said == []
    assert len([r for r in sink.records if "step" in r]) == 2
    assert _files(here) == []


@pytest.mark.parametrize("rank", [0, 1])
def test_a_jsonl_sink_with_a_real_path_keeps_its_marker_settings_and_manifest(here, monkeypatch, rank):
    _as_rank(monkeypatch, rank)
    records = here / "out" / f"as7.rank{rank}.jsonl"
    session, said = _train(JsonlSink(records))
    assert said == []
    names = _files(here / "out")
    assert f"as7.rank{rank}.jsonl" in names and f"as7.rank{rank}.end.json" in names
    assert ("as7.run.json" if rank == 0 else f"as7.rank{rank}.settings.json") in names
    assert _sink.read_end_marker(records)["state"] == "closed"


# --- Under python -W error --------------------------------------------------------------------------

_W_ERROR_SCRIPT = r"""
import os, sys, tempfile
import torch
from torch import nn
import tensorquill
from tensorquill.sink import MemorySink

class PathSink(MemorySink):
    def __init__(self, path):
        super().__init__()
        self.path = path

os.chdir(tempfile.mkdtemp())
os.environ["WORLD_SIZE"] = "2"
for rank in ("0", "1"):
    os.environ["RANK"] = rank
    for path in (42, object(), b"x.jsonl", ""):
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        sink = PathSink(path)
        session = tensorquill.init(model, sink=sink, run_id="as7w", every=1, heartbeat_seconds=None,
                                   stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        session.close()
        assert len([r for r in sink.records if "step" in r]) == 1, sink.records
print("trained", sorted(os.listdir(".")))
"""


def test_under_python_w_error_init_and_close_do_not_raise():
    src = os.path.join(os.path.dirname(tensorquill.__file__), os.pardir)
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("TENSORQUILL_", "RANK", "LOCAL_RANK", "WORLD_SIZE", "WANDB_", "MLFLOW_"))}
    env["PYTHONPATH"] = os.path.abspath(src)
    # Without NumPy, importing PyTorch itself warns ("Failed to initialize NumPy"), which `-W error` would turn
    # into a failed import before TensorQuill runs. Only that message is let through; every other warning is an error.
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c",
                           _W_ERROR_SCRIPT], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "trained []" in done.stdout, done.stdout
    # Said once a session, on the logger's stderr: two ranks, four sinks.
    assert done.stderr.count("is not a records file") == 8, done.stderr[-3000:]


# ==== Lane AD4 (wave AD), item 3 ==================================================================
# A sink written again after a failed write (`sink.py`).


def _src() -> str:
    """The `src` folder of the `tensorquill` this test imported, for a script run in a fresh process."""
    import tensorquill

    return str(Path(tensorquill.__file__).resolve().parents[1])


# --- Item 3: a sink written again after a write that failed partway --------------------------

_SINK_SCRIPT = """
import json, resource, signal, sys
from pathlib import Path
sys.path.insert(0, {src!r})
from tensorquill.evidence import read_jsonl
from tensorquill.flight import parse_lines, read_lines
from tensorquill.sink import JsonlSink

path, pad = Path({path!r}), {pad}
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)  # write(2) then writes what fits and fails with EFBIG
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)

def rec(step):
    return {{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": 1.0,
            "grad_norm": 1.0, "pad": "x" * pad}}

sink = JsonlSink(path)
sink.write([rec(0), rec(1)])
resource.setrlimit(resource.RLIMIT_FSIZE, (path.stat().st_size + pad // 2, hard))
try:
    sink.write([rec(2)])
    failed = False
except OSError:
    failed = True
torn = not path.read_bytes().endswith(b"\\n")
resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
sink.write([rec(3), rec(4)])  # the same sink again, the limit gone: this write returns
sink.close()
records, left_out = read_jsonl(path)
lines, _ = read_lines(path, 0, 1000, path.stat().st_size + 1)  # one look takes the whole file, however long the lines
sent, skipped = parse_lines(lines, "r")
print(json.dumps({{"failed": failed, "torn": torn, "read": [r["step"] for r in records], "left_out": left_out,
                  "sent": [r["step"] for r in sent], "skipped": skipped}}))
"""


# Python's file buffer: 8 KiB up to Python 3.13, larger from 3.14 (where a 20,000-byte line still fitted and was
# completed, so the "over it" case lost nothing). The long line is sized from the running interpreter's buffer.
_BUFFER = __import__("io").DEFAULT_BUFFER_SIZE


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGXFSZ"), reason="needs RLIMIT_FSIZE and SIGXFSZ")
@pytest.mark.parametrize("pad", [150, 8 * _BUFFER], ids=["a line under Python's buffer", "a line over it"])
def test_sink_the_next_write_after_one_that_failed_partway_is_read(tmp_path, pad):
    """A real partial write: a file-size limit lets the third step's line in part, then fails it.
    With the limit raised, the same sink's next write returns, and its two steps must be read by the
    evidence reader and the stream sender alike. Under the buffer, Python keeps the rest of the
    failed line and completes it, so nothing is lost. Over it, the rest is dropped at the failure:
    before, the next step was appended onto the fragment and read by neither (steps 0, 1, 4)."""
    script = _SINK_SCRIPT.format(src=_src(), path=str(tmp_path / "r.rank0.jsonl"), pad=pad)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    found = __import__("json").loads(done.stdout)
    assert found["failed"] and found["torn"]  # the write did fail partway, and left part of a line
    expected = [0, 1, 2, 3, 4] if pad < _BUFFER else [0, 1, 3, 4]  # only the failed write's step can be lost
    assert found["read"] == expected and found["sent"] == expected
    assert found["left_out"] == found["skipped"] == (0 if pad < _BUFFER else 1)



# ==== A value JSON has no form for, inside a tuple =================================================


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
def test_a_non_finite_float_inside_a_tuple_is_written_as_text_as_in_a_list(tmp_path, compress):
    """The sink writes NaN and the infinities as `"nan"`, `"inf"` and `"-inf"`, since JSON has none; inside a tuple
    they raised ValueError out of `write`, which stops capture, because only dicts and lists were looked into. A tuple
    is written as the list `json.dumps` makes of it."""
    import gzip
    import json

    path = tmp_path / ("t.jsonl.gz" if compress else "t.jsonl")
    sink = JsonlSink(path)
    sink.write([{"step": 0, "t": (float("nan"), float("inf"), 1.0), "d": {"u": [(-float("inf"),)]}}])
    sink.close()
    text = gzip.decompress(path.read_bytes()).decode() if compress else path.read_text()
    assert [json.loads(line) for line in text.splitlines()] == [
        {"step": 0, "t": ["nan", "inf", 1.0], "d": {"u": [["-inf"]]}}
    ]



# ==== A sink that cannot be written to is refused at init ==========================================


class _WriteOnly:
    def write(self, records):
        pass


class _NotCallable:
    write = close = None


@pytest.mark.parametrize("sink", [Path("records.jsonl"), "records.jsonl", _WriteOnly(), _NotCallable(), object()],
                         ids=["path", "text", "write-only", "not-callable", "object"])
def test_a_sink_without_write_and_close_methods_is_refused_at_init(here, sink):
    """`init` refuses a `sink=` without callable `write` and `close` with a one-line ValueError, before anything is
    made, as it refuses any other option. A path given as `sink=` was taken, and capture then stopped on the writer
    thread at the first write."""
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError) as raised:
        tensorquill.init(model, sink=sink, run_id="bad-sink")
    assert str(raised.value) == (
        f"sink must have write(records) and close() methods, as tensorquill.JsonlSink and MemorySink have, not "
        f"{type(sink).__name__}; to write to a file, pass sink=tensorquill.JsonlSink(path)"
    )
    assert not any(m._forward_hooks for m in model.modules()) and not list(here.iterdir())
