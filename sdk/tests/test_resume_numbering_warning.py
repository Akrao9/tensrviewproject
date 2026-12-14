"""A session that numbers its steps from 0 over a rank's records file that already holds training steps of its run
ID is warned of once, at the start, with the last step written there (`init`'s `start_step`,
`capture_files._numbering_found`).

The case behind it, of Dec 13, 2026: a nanochat job was killed at step 745 and started again from its step-500
checkpoint under the same run ID and with no `start_step=`; its attempt was numbered from 0 again, and only the
reader said so afterwards (749 repeated steps). The first attempt here is the toy model's, recorded through step
749. No server binary.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_files
from tensorquill.sink import JsonlSink

RUN = "nanochat"
SAID = "numbers its steps from 0 again"
SRC = str(Path(tensorquill.__file__).resolve().parents[1])


def _clean_environment(monkeypatch) -> None:
    for name in list(os.environ):
        if name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MLFLOW_EXPERIMENT_NAME") \
                or name.startswith(("SLURM_", "OMPI_", "PMI_", "TORCHELASTIC_", "TENSORQUILL_", "MLFLOW_", "WANDB_")):
            if name != "TENSORQUILL_SERVER_BIN":
                monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)


@pytest.fixture
def here(monkeypatch, tmp_path):
    _clean_environment(monkeypatch)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _train(session, model: nn.Module, steps: int) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(steps):
        model(torch.randn(4, 2)).pow(2).mean().backward()
        if session.auto_step:
            optimizer.step()
        else:
            optimizer.step()
            session.step()
        optimizer.zero_grad()


def _start(**options):
    """`init` on a new toy model, with every warning said during it: the model, the session and the warnings that
    say the numbering starts again."""
    model = nn.Linear(2, 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, every=50, heartbeat_seconds=None, stack_seconds=None, quiet=True,
                                   **options)
    return model, session, [str(w.message) for w in caught if SAID in str(w.message)]


@pytest.fixture(scope="module")
def first_attempt(tmp_path_factory, request):
    """The bytes of a records file of run `RUN`, rank 0, written by one session through step 749."""
    folder = tmp_path_factory.mktemp("first")
    monkeypatch = pytest.MonkeyPatch()
    try:
        _clean_environment(monkeypatch)
        monkeypatch.chdir(folder)
        model, session, said = _start(run_id=RUN)
        assert said == []
        _train(session, model, 750)
        session.close()
    finally:
        monkeypatch.undo()
    data = (folder / "tensorquill-out" / f"{RUN}.rank0.jsonl").read_bytes()
    assert [json.loads(line)["step"] for line in data.splitlines()] == list(range(750))
    return data


@pytest.fixture
def reads(monkeypatch):
    """The files `init` read for the warning, by `capture_files._last_training_step`."""
    read: list[Path] = []
    original = capture_files._last_training_step

    def kept(path, *args, **kwargs):
        read.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(capture_files, "_last_training_step", kept)
    return read


def _place(folder: Path, data: bytes, rank: int = 0) -> Path:
    path = folder / "tensorquill-out" / f"{RUN}.rank{rank}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _steps_of_last_attempt(path: Path) -> list[int]:
    records = tensorquill.load_records(path, all_attempts=True)
    last = max(r["attempt"] for r in records)
    return [r["step"] for r in records if r["attempt"] == last]


def _kinds(path: Path) -> set[str]:
    return {incident["kind"] for incident in tensorquill.build_evidence(path)["incidents"]}


def test_a_new_run_id_is_silent_and_its_new_file_is_not_read(here, reads):
    model, session, said = _start(run_id="fresh")
    _train(session, model, 3)
    session.close()
    assert said == [] and reads == []


def test_the_nanochat_case_warns_once_at_start_and_training_goes_on(here, first_attempt):
    path = _place(here, first_attempt)
    model, session, said = _start(run_id=RUN)
    assert len(said) == 1, said
    assert "the last written being step 749" in said[0] and f"run {RUN!r} (rank 0)" in said[0]
    assert "pass the next optimizer step as start_step=" in said[0] and "give it a new run_id=" in said[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _train(session, model, 10)
        session.close()
    assert [w for w in caught if SAID in str(w.message)] == []
    assert _steps_of_last_attempt(path) == list(range(10))
    assert "repeated_steps" in _kinds(path)


def test_the_nanochat_case_resumed_at_500_is_silent_and_repeats_nothing(here, first_attempt):
    path = _place(here, first_attempt)
    model, session, said = _start(run_id=RUN, start_step=500)
    assert said == []
    _train(session, model, 300)
    session.close()
    assert _steps_of_last_attempt(path) == list(range(500, 800))
    assert "repeated_steps" not in _kinds(path)


def test_a_start_step_above_zero_is_silent(here, first_attempt):
    _place(here, first_attempt)
    _, session, said = _start(run_id=RUN, start_step=1)
    session.close()
    assert said == []


def test_an_explicit_start_step_of_zero_warns(here, first_attempt):
    _place(here, first_attempt)
    _, session, said = _start(run_id=RUN, start_step=0)
    session.close()
    assert len(said) == 1


def test_under_python_w_error_it_is_said_once_and_training_goes_on(here, first_attempt):
    path = _place(here, first_attempt)
    script = (
        "import torch, tensorquill\n"
        "from torch import nn\n"
        "model = nn.Linear(2, 1)\n"
        f"session = tensorquill.init(model, run_id={RUN!r}, every=5, heartbeat_seconds=None, stack_seconds=None,"
        " quiet=True)\n"
        "optimizer = torch.optim.SGD(model.parameters(), lr=0.01)\n"
        "for _ in range(7):\n"
        "    model(torch.randn(4, 2)).pow(2).mean().backward()\n"
        "    optimizer.step()\n"
        "    optimizer.zero_grad()\n"
        "session.close()\n"
        "print('trained')\n"
    )
    env = {**os.environ, "PYTHONPATH": SRC}
    for name in list(env):
        if name.startswith(("TENSORQUILL_", "RANK", "WORLD_SIZE", "LOCAL_RANK")) and name != "TENSORQUILL_SERVER_BIN":
            del env[name]
    done = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", script],
                          cwd=here, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "trained"
    assert done.stderr.count(SAID) == 1, done.stderr
    assert "the last written being step 749" in done.stderr
    assert _steps_of_last_attempt(path) == list(range(7))


def test_a_rank_other_than_zero_reads_nothing_and_says_nothing(here, first_attempt, monkeypatch, reads):
    lines = [json.loads(line) for line in first_attempt.splitlines()]
    data = "".join(json.dumps({**record, "rank": 1}) + "\n" for record in lines).encode()
    _place(here, data, rank=1)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    _, session, said = _start(run_id=RUN)
    session.close()
    assert said == [] and reads == []


def test_a_file_of_scalar_rows_only_is_silent(here):
    rows = [{"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": 1, "step": 749,
             "seq": seq, "ts": 0.0, "scalars": {"eval/loss": 1.0}} for seq in range(3)]
    _place(here, "".join(json.dumps(row) + "\n" for row in rows).encode())
    _, session, said = _start(run_id=RUN)
    session.close()
    assert said == []


def test_scalar_rows_after_the_last_step_are_passed_over(here, first_attempt):
    rows = [{"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": 1, "step": 900 + seq,
             "seq": seq, "ts": 0.0, "scalars": {"eval/loss": 1.0}} for seq in range(3)]
    _place(here, first_attempt + "".join(json.dumps(row) + "\n" for row in rows).encode())
    _, session, said = _start(run_id=RUN)
    session.close()
    assert len(said) == 1 and "the last written being step 749" in said[0]


def test_a_gzip_records_file_is_not_read(here, reads):
    model, session, said = _start(run_id=RUN, compress="gzip")
    _train(session, model, 4)
    session.close()
    assert (here / "tensorquill-out" / f"{RUN}.rank0.jsonl.gz").stat().st_size > 0
    _, session, said = _start(run_id=RUN, compress="gzip")
    session.close()
    assert said == [] and reads == []


def test_a_sink_of_the_callers_own_is_not_read(here, first_attempt, reads):
    path = _place(here, first_attempt)

    class Own:
        compress = other_writer = None
        created = shared_with_another = False

        def __init__(self) -> None:
            self.path = path
            self.records: list = []

        def write(self, records) -> None:
            self.records.extend(records)

        def close(self) -> None:
            pass

    _, session, said = _start(run_id=RUN, sink=Own())
    session.close()
    assert said == [] and reads == []


def test_a_jsonl_sink_given_by_the_caller_is_read(here, first_attempt):
    path = _place(here, first_attempt)
    _, session, said = _start(run_id=RUN, sink=JsonlSink(path))
    session.close()
    assert len(said) == 1 and "the last written being step 749" in said[0]


def test_a_half_written_last_line_is_passed_over_for_the_whole_one_before(here, first_attempt):
    path = _place(here, first_attempt + b'{"schema_version":1,"run_id":"nanochat","rank":0,"step":750,"gr')
    model, session, said = _start(run_id=RUN)
    assert len(said) == 1 and "the last written being step 749" in said[0]
    _train(session, model, 2)
    session.close()
    assert _steps_of_last_attempt(path) == [0, 1]


def test_a_file_of_lines_no_reader_takes_is_silent_and_raises_nothing(here):
    _place(here, b"not json\n{\n[1, 2]\n\x80\xff\n")
    model, session, said = _start(run_id=RUN)
    _train(session, model, 2)
    session.close()
    assert said == []


def test_with_auto_step_false_a_first_step_numbered_by_the_caller_is_silent(here, first_attempt):
    _place(here, first_attempt)
    model, session, said = _start(run_id=RUN, auto_step=False)
    assert said == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.step(step=500)
        session.step()
        session.close()
    assert [w for w in caught if SAID in str(w.message)] == []


def test_with_auto_step_false_a_first_step_numbered_0_warns_there_once(here, first_attempt):
    _place(here, first_attempt)
    model, session, said = _start(run_id=RUN, auto_step=False)
    assert said == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.step()
        session.step(step=0)
        session.close()
    said = [str(w.message) for w in caught if SAID in str(w.message)]
    assert len(said) == 1 and "the last written being step 749" in said[0]
    assert [Path(w.filename).name for w in caught if SAID in str(w.message)] == [Path(__file__).name]


def test_only_the_tail_is_read(tmp_path):
    step = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": 5}
    rows = [{"schema_version": 2, "record": "scalars", "run_id": RUN, "rank": 0, "attempt": 1, "step": 5,
             "seq": seq, "ts": 0.0, "scalars": {"eval/loss": 1.0}} for seq in range(40)]
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(step) + "\n" + "".join(json.dumps(row) + "\n" for row in rows))
    assert capture_files._last_training_step(path, RUN, 0) == 5
    assert capture_files._last_training_step(path, RUN, 0, most=1000) is None


def test_the_windows_first_line_is_passed_over_when_the_window_starts_inside_the_file(tmp_path):
    whole = json.dumps({"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": 900})
    path = tmp_path / "run.jsonl"
    path.write_text('{"step":3,"ru' + whole + "\n")
    assert capture_files._last_training_step(path, RUN, 0, most=len(whole) + 1) is None


def test_another_runs_records_are_not_this_runs(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "other", "rank": 0, "attempt": 1, "step": 9}) + "\n")
    assert capture_files._last_training_step(path, RUN, 0) is None
    assert capture_files._last_training_step(path, "other", 0) == 9


def test_with_auto_step_false_a_first_record_step_numbered_0_warns_there_once(here, first_attempt):
    _place(here, first_attempt)
    _, session, said = _start(run_id=RUN, auto_step=False)
    assert said == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.record_step(loss=1.0)
        session.record_step(loss=1.0, step=0)
        session.close()
    said = [w for w in caught if SAID in str(w.message)]
    assert len(said) == 1 and "the last written being step 749" in str(said[0].message)
    assert Path(said[0].filename) == Path(__file__)


def test_a_second_writer_of_the_rank_reads_nothing(here, first_attempt, reads):
    path = _place(here, first_attempt)
    second = path.with_name(f"{RUN}.rank0.{os.getpid()}.jsonl")
    second.write_bytes(first_attempt)
    holder = JsonlSink(path)
    try:
        _, session, said = _start(run_id=RUN)
        written = Path(session._sink.path).resolve()
        session.close()
        assert written == second.resolve()
    finally:
        holder.close()
    assert said == [] and reads == []


def test_a_subclass_of_jsonl_sink_is_not_read(here, first_attempt, reads):
    path = _place(here, first_attempt)

    class Sub(JsonlSink):
        pass

    _, session, said = _start(run_id=RUN, sink=Sub(path))
    session.close()
    assert said == [] and reads == []


def test_a_file_shared_unlocked_with_another_writer_is_not_read(here, first_attempt, reads):
    path = _place(here, first_attempt)
    sink = JsonlSink(path)
    sink.shared_with_another = True
    _, session, said = _start(run_id=RUN, sink=sink)
    session.close()
    assert said == [] and reads == []


def test_another_ranks_records_are_not_this_ranks(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "run_id": RUN, "rank": 1, "attempt": 1, "step": 9}) + "\n")
    assert capture_files._last_training_step(path, RUN, 0) is None
    assert capture_files._last_training_step(path, RUN, 1) == 9


@pytest.mark.parametrize("auto_step", [True, False])
def test_a_compiled_model_over_the_runs_records_has_no_graph_break_or_recompile(here, first_attempt, auto_step):
    _place(here, first_attempt)
    torch._dynamo.reset()
    model, session, said = _start(run_id=RUN, auto_step=auto_step)
    compiled = torch.compile(model, backend="eager")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    torch._dynamo.utils.counters.clear()
    with warnings.catch_warnings(record=True) as caught, torch._dynamo.config.patch(error_on_recompile=True):
        warnings.simplefilter("always")
        for _ in range(5):
            optimizer.zero_grad()
            compiled(torch.randn(4, 2)).pow(2).mean().backward()
            optimizer.step()
            if not auto_step:
                session.step()
        session.close()
    assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
    assert torch._dynamo.utils.counters["frames"]["ok"] >= 1
    assert len(said) + len([w for w in caught if SAID in str(w.message)]) == 1
