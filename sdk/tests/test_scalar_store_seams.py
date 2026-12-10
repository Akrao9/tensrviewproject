"""Wave AL, step 2's seam (`WAVE_AL_CONTRACT.md` sections 4 and 9): what no lane of step 2 owned.

1. The code the README's passages on the scalar-only record describe: the capture's warning, the Hugging Face
   callback, the server's scalar-only rows, the readers' defaults, and the identity check's refusal, which the
   identity rules quote.
2. The joined paths no lane could test alone, with a real server of this tree: a real session that calls
   `session.log({...}, step=N)` between training steps, streamed; the store; `load_records`, `scalar_series`,
   MCP `get_series` and `build_evidence`; a resend from byte 0.

Tests skip one by one without pyarrow, NumPy, Transformers or the server binary; none needs git history."""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path

import pytest

from tensorquill import evidence, identity

SDK = Path(__file__).resolve().parents[1]
SERVER_SRC = SDK.parent / "server" / "src"
README = (SDK / "README.md").read_text(encoding="utf-8")


def flat(text: str) -> str:
    return " ".join(text.split())


def section(start: str, end: str) -> str:
    return flat(README[README.index(start):README.index(end)])


def server_source(name: str) -> str:
    path = SERVER_SRC / name
    if not path.exists():
        pytest.skip(f"no server/src/{name} in this checkout")
    return path.read_text(encoding="utf-8")


# --- 1. The code the README describes ------------------------------------------------------------


def test_the_warning_the_page_describes_is_the_capture_s():
    """The page's call and its two numbers are what `Session._no_step_for` says."""
    capture = (SDK / "src" / "tensorquill" / "capture.py").read_text(encoding="utf-8")
    for words in ("which writes a scalar-only record: \"\n            f\"session.log({{", "the step training starts at",
                  "the last step training finished", "step={self._suggested_step()}"):
        assert words in capture, words


def test_the_hugging_face_callback_logs_with_the_suggested_step():
    hf = (SDK / "src" / "tensorquill" / "huggingface.py").read_text(encoding="utf-8")
    assert "step=" in hf and "_suggested_step" in hf


def test_the_server_s_scalar_only_rows_as_the_server_stores_them():
    # Code, not comments: the create-only write is in storage/create.rs since storage.rs was divided (Dec 7, 2026).
    storage, create, watchdog = server_source("storage.rs"), server_source("storage/create.rs"), server_source("watchdog.rs")
    assert 'pub const SCALARS_PREFIX: &str = "scalars-";' in storage and "mode: PutMode::Create," in create
    assert "pub fn scalars_not_newer(" in watchdog


def test_load_records_leaves_scalar_only_records_out_by_default_and_scalar_series_exists():
    assert inspect.signature(evidence.load_records).parameters["scalars"].default is False
    assert callable(evidence.scalar_series)


def test_the_identity_rules_quote_the_check_s_refusals():
    rules = section("**A record's identity fields.**", "**Offline, a record that is not valid")
    unknown = {"schema_version": 3, "run_id": "r", "step": 0}
    with pytest.raises(identity.MalformedRecordError) as raised:
        identity.check(unknown)
    assert raised.value.reason == "this tensorquill reads schema versions 0, 1 and 2"
    assert f'"{raised.value.reason}"' in rules
    unmarked = {"schema_version": 2, "run_id": "r", "step": 0, "seq": 0}
    with pytest.raises(identity.MalformedRecordError) as raised:
        identity.check(unmarked)
    assert raised.value.field == "schema_version"


# --- 2. The joined paths, with a real server of this tree ------------------------------------------


def _binary() -> str | None:
    path = os.environ.get("TENSORQUILL_SERVER_BIN")
    return path if path and Path(path).is_file() else None


def _have(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


needs_server = pytest.mark.skipif(_binary() is None or not _have("pyarrow"),
                                  reason="needs the server binary (TENSORQUILL_SERVER_BIN) and pyarrow")


class _Server:
    """A server of this tree on a free port it picks itself (`--listen 127.0.0.1:0`), stopped with SIGTERM."""

    def __init__(self, store: Path) -> None:
        import subprocess

        env = {k: v for k, v in os.environ.items() if k != "TENSORQUILL_TOKEN"}
        self.process = subprocess.Popen([_binary(), "--listen", "127.0.0.1:0", "--store", str(store),
                                         "--watchdog-seconds", "0.5", "--flush-seconds", "0.2"],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        line = self.process.stdout.readline()
        assert "listening on" in line, line
        self.endpoint = f"grpc://127.0.0.1:{int(line.rsplit(':', 1)[1])}"

    def close(self) -> None:
        import signal

        self.process.send_signal(signal.SIGTERM)
        self.process.wait(30)
        self.process.stdout.close()
        self.process.stderr.close()


def _lines(path: Path) -> list[dict]:
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _entry(run: Path) -> dict:
    import json

    status = json.loads((run / "watchdog.json").read_text(encoding="utf-8"))
    [entry] = status["ranks"] if isinstance(status["ranks"], list) else status["ranks"].values()
    return entry


EXPECTED_EVAL = [[0, 2.5], [5, 1.5], [8, 1.25], [11, 1.0]]


@pytest.fixture
def streamed(tmp_path, monkeypatch):
    """A real session of 12 steps that calls `session.log({...}, step=N)` before training (a baseline), between
    steps (one with a tensor value) and after the last step, streamed to a server of this tree, which then
    stops. The rank's `.jsonl`, the store's run folder, and the run ID."""
    torch = pytest.importorskip("torch")
    import tensorquill

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    store = tmp_path / "store"
    server = _Server(store)
    try:
        session = tensorquill.init(model, run_id="s2", every=5, endpoint=server.endpoint)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        session.log({"eval/loss": 2.5}, step=0)  # a baseline, before the first step
        for step in range(12):
            optimizer.zero_grad()
            loss = model(torch.randn(16, 8)).pow(2).mean()
            loss.backward()
            session.log({"train/loss": loss})
            optimizer.step()
            if step == 5:
                session.log({"eval/loss": 1.5, "eval/acc": 0.25}, step=5)
            if step == 8:
                session.log({"eval/loss": torch.tensor(1.25)}, step=8)  # read with the next block, no sync
        session.log({"eval/loss": 1.0}, step=11)
        session.close()
        import time

        time.sleep(1.5)  # a watchdog pass writes the rank's status
    finally:
        server.close()
    return tmp_path / "tensorquill-out" / "s2.rank0.jsonl", store / "runs" / "s2", "s2"


@needs_server
def test_a_real_session_s_scalar_only_records_are_written_streamed_and_stored_apart(streamed):
    import pyarrow.parquet as pq

    path, run, _ = streamed
    written = _lines(path)
    scalar = [r for r in written if identity.is_scalar_record(r)]
    assert [(r["seq"], r["step"]) for r in scalar] == [(0, 0), (1, 5), (2, 8), (3, 11)]
    assert all(list(r) == ["schema_version", "record", "run_id", "rank", "attempt", "step", "seq", "ts", "scalars"]
               for r in scalar)
    assert [r["step"] for r in written if not identity.is_scalar_record(r)] == list(range(12))
    parts = sorted(run.rglob("part-*.parquet"))
    objects = sorted(run.rglob("scalars-*.parquet"))
    assert parts and objects
    steps = [s for p in parts for s in pq.read_table(p, partitioning=None).column("step").to_pylist()]
    assert steps == list(range(12))  # the parts hold the training steps alone (D8)
    assert {v for p in parts for v in pq.read_table(p, partitioning=None).column("seq").to_pylist()} == {None}
    seqs = []
    for obj in objects:
        found = re.fullmatch(r"scalars-(\d{8})-(\d{8})\.parquet", obj.name)
        column = pq.read_table(obj, partitioning=None).column("seq").to_pylist()
        assert found and (int(found.group(1)), int(found.group(2))) == (column[0], column[-1]), obj.name
        seqs += column
    assert seqs == [0, 1, 2, 3]
    entry = _entry(run)
    assert not {"dropped_rows", "dropped_row_keys", "scalars_not_newer"} & set(entry), entry


@needs_server
def test_load_records_gives_the_capture_s_records_back_from_the_store(streamed):
    path, run, _ = streamed
    from_store = evidence.load_records(run, scalars=True, all_attempts=True)
    from_file = evidence.load_records(path, scalars=True, all_attempts=True)
    training, scalar = evidence.set_apart_scalars(from_store)
    file_training, file_scalar = evidence.set_apart_scalars(from_file)
    assert training == file_training
    assert sorted(scalar, key=lambda r: r["seq"]) == file_scalar  # each record exactly as written
    assert evidence.load_records(run) == evidence.load_records(path) == file_training  # the default, as before


@needs_server
def test_the_merged_series_from_the_store_the_file_and_mcp(streamed):
    import json

    from tensorquill import mcp_server

    path, run, _ = streamed
    series = evidence.scalar_series(run)
    assert series == evidence.scalar_series(path)
    assert series["eval/loss"] == EXPECTED_EVAL and series["eval/acc"] == [[5, 0.25]]
    assert [s for s, _ in series["train/loss"]] == list(range(12))
    for source in (path, run):
        reply = mcp_server.call_tool(mcp_server.Source(source), 1,
                                     {"name": "get_series", "arguments": {"name": "eval/loss", "kind": "scalar"}})
        reply = reply["result"]
        assert not reply["isError"], reply
        got = json.loads(reply["content"][0]["text"])
        assert [[s, v] for s, v in zip(got["steps"], got["values"]["value"])] == EXPECTED_EVAL, source


def _judged(document: dict) -> dict:
    """The evidence without what says where and when it was made."""
    return {k: v for k, v in document.items() if k not in ("generated_at", "source", "sources")}


@needs_server
def test_build_evidence_on_the_store_gives_what_the_training_records_alone_give(streamed):
    path, run, _ = streamed
    mixed = evidence.load_records(run, scalars=True, all_attempts=True)
    training, scalar = evidence.set_apart_scalars(mixed)
    assert scalar
    with_scalars = evidence.build_evidence(mixed)
    alone = evidence.build_evidence(training)
    assert _judged(with_scalars) == _judged(alone)
    assert "repeated_steps" not in [i["kind"] for i in with_scalars["incidents"]]


@needs_server
def test_a_resend_from_byte_0_stores_nothing_twice(streamed):
    import pyarrow.parquet as pq

    from tensorquill import flight

    path, run, run_id = streamed
    parts, objects = sorted(run.rglob("part-*.parquet")), sorted(run.rglob("scalars-*.parquet"))
    flight.offset_path(path).unlink()  # the offset is lost: the whole file is sent again
    server = _Server(run.parent.parent)
    try:
        assert flight.send_file(path, server.endpoint, run_id, 0, timeout=60) is True
        import time

        time.sleep(1.5)
    finally:
        server.close()
    assert sorted(run.rglob("part-*.parquet")) == parts and sorted(run.rglob("scalars-*.parquet")) == objects
    seqs = [s for obj in objects for s in pq.read_table(obj, partitioning=None).column("seq").to_pylist()]
    assert seqs == [0, 1, 2, 3]
    entry = _entry(run)
    assert entry.get("scalars_not_newer") == 4, entry


@needs_server
def test_hugging_face_s_eval_on_start_baseline_reaches_the_store_as_a_scalar_only_record(tmp_path, monkeypatch):
    """No download: a tiny model and a real `Trainer` on CPU, its callback streaming to a server of this tree."""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    import sys

    import torch
    import transformers
    from torch import nn

    from tensorquill.huggingface import TensorQuillCallback

    for name in ("wandb", "mlflow", "mlflow.tracking", "mlflow.tracking.fluent", "wandb.sdk", "wandb.sdk.wandb_run"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))

        def forward(self, x, labels=None):
            return {"loss": (self.net(x).squeeze(-1) - labels).pow(2).mean()}

    def data(n, seed):
        torch.manual_seed(seed)
        return [{"x": torch.randn(4), "labels": torch.randn(())} for _ in range(n)]

    store = tmp_path / "store"
    server = _Server(store)
    try:
        callback = TensorQuillCallback(run_id="hf", every=4, endpoint=server.endpoint)
        args = transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"), max_steps=4, per_device_train_batch_size=8, per_device_eval_batch_size=16,
            report_to="none", save_strategy="no", disable_tqdm=True, use_cpu=True, learning_rate=0.01,
            logging_steps=2, eval_strategy="steps", eval_steps=2, eval_on_start=True)
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=data(64, 0), eval_dataset=data(32, 1),
                                       callbacks=[callback])
        trainer.train()
        import time

        time.sleep(1.5)
    finally:
        server.close()
    run = store / "runs" / "hf"
    read = evidence.load_records(run, scalars=True, all_attempts=True)
    training, scalar = evidence.set_apart_scalars(read)
    assert [r["step"] for r in training] == [0, 1, 2, 3]
    [baseline] = scalar
    assert (baseline["step"], baseline["seq"]) == (0, 0)
    first = next(e for e in trainer.state.log_history if "eval_loss" in e and e["step"] == 0)
    assert baseline["scalars"]["eval/loss"] == pytest.approx(first["eval_loss"])
    assert evidence.scalar_series(run)["eval/loss"][0] == [0, pytest.approx(first["eval_loss"])]


def test_the_server_stores_row_versions_0_1_and_2_and_counts_any_other_as_unsupported():
    """The server stores row versions 0, 1 and 2, and drops and counts any other under `unsupported_schema_version`
    with a line on its stderr (the owner, Nov 25). (Until Dec 6, 2026 a batch of metadata version 1 took row versions
    0 and 1 only; the server takes metadata version 3 alone since.)"""
    assert "pub const SUPPORTED_ROW_VERSIONS: [i32; 3] = [0, 1, 2];" in server_source("ingest.rs")
    ingest = server_source("ingest.rs")
    assert 'UNSUPPORTED_SCHEMA_VERSION: &str = "unsupported_schema_version"' in ingest
    assert "dropped rows that cannot be stored" in ingest
