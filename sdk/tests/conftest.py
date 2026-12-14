import functools
import gc
import hashlib
import json
import os
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

SERVER_BIN_ENV = "TENSORQUILL_SERVER_BIN"
_ROOT = Path(__file__).resolve().parents[2]
_TARGET = _ROOT / "server" / "target"


def built_server_binary(target: Path = _TARGET) -> Path | None:
    """The newer of `debug/` and `release/` `tensorquill-server` under `target`, or None. The choice
    `_server_binary()` in test_flight_e2e.py makes when the variable is not set."""
    built = [p for p in (target / "debug" / "tensorquill-server", target / "release" / "tensorquill-server")
             if p.exists()]
    return max(built, key=lambda p: p.stat().st_mtime) if built else None


def name_built_server(environ=os.environ, target: Path = _TARGET) -> Path | None:
    """Make the SDK's own lookup (`judge.find_binary`, which `python -m tensorquill serve` uses: the variable,
    then beside the interpreter, then PATH) find the binary the tests find under `server/target`. A variable that is set, even to a
    wrong path, is left exactly as it is, and when nothing is built nothing is set. Returns what it set."""
    if environ.get(SERVER_BIN_ENV):
        return None
    chosen = built_server_binary(target)
    if chosen is not None:
        environ[SERVER_BIN_ENV] = str(chosen)
    return chosen


def closes_its_files(test):
    """A test that fails when a file or pipe it opened (its processes' pipes among them) is left to the collector.
    Garbage left by earlier tests is collected before the test starts, then every ResourceWarning raised while it
    runs, and in a collection right after it, is recorded and must be none. Only this test's own body is judged,
    whatever ran before it in the process."""

    @functools.wraps(test)
    def judged(*args, **kwargs):
        gc.collect()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            try:
                result = test(*args, **kwargs)
            finally:
                gc.collect()
        left = [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]
        assert not left, "left open: " + "; ".join(left)
        return result

    return judged


class ProofSource:
    """A made-up records source of one run and rank, as a test sender places hand-made rows under batch metadata
    version 3 (the upload proof; `server/tests/ingest/proof/support.rs`, `Source`, is the Rust model). Each batch
    is one gzip-style member `[start, end)` whose N lines are the batch's rows in order: every row has the place
    `(start, end, line, N)` and as its `record_sha256` the SHA-256 (`flight.record_sha256`) of its line, the row
    written as JSON unless `lines` gives them, so the same row sent again at the same place is the same line.
    `start` is the previous batch's end (0 first) unless given; `source_id` is fixed for the run and rank. A test
    that sends rows again under another cut gives each row its own unit (`places`, one `(start, end)` a row, as
    a plain file's lines are), so a row keeps its place in every cut. A batch of no rows over `[start, end)` skips
    that range whole; one of no rows at `start == end` claims no bytes. It works on a batch, not on lines through
    `flight.prove_batch`, because the tests' rows are often no record (a column of text that is not JSON, a key
    of another type, another layout)."""

    def __init__(self, run_id: str, rank: int = 0) -> None:
        self.source_id = hashlib.sha256(f"{run_id}.rank{rank}.jsonl\n".encode()).hexdigest()
        self.end = 0

    def prove(self, batch, end: int, start: int | None = None, places: list[tuple[int, int]] | None = None,
              lines: list[bytes] | None = None):
        """`batch` with the proof's five columns after its own (`flight.PROOF_COLUMNS`, of `flight.sent_schema()`'s
        types), and the metadata keys version 3 adds (`start_byte_offset`, `source_id`, `skipped`)."""
        import pyarrow as pa

        from tensorquill import flight

        count = batch.num_rows
        if start is None:
            start = places[0][0] if places else self.end
        self.end = end
        if lines is None:
            lines = [json.dumps(row, sort_keys=True, default=str).encode() for row in batch.to_pylist()]
        if places is None:
            units, line, of = [(start, end)] * count, list(range(count)), [count] * count
        else:
            units, line, of = places, [0] * count, [1] * count
        proof = [
            pa.array([flight.record_sha256(text) for text in lines], pa.binary(32)),
            pa.array([unit[0] for unit in units], pa.int64()),
            pa.array([unit[1] for unit in units], pa.int64()),
            pa.array(line, pa.int32()),
            pa.array(of, pa.int32()),
        ]
        fields = [flight.sent_schema().field(name) for name in flight.PROOF_COLUMNS]
        proven = pa.RecordBatch.from_arrays([*batch.columns, *proof], schema=pa.schema([*batch.schema, *fields]))
        skipped = [] if count or start == end else [[start, end]]
        return proven, {"start_byte_offset": start, "source_id": self.source_id, "skipped": skipped}


# Before any test module is imported, so the tests' skip decision and the binary `serve` starts agree for the run.
name_built_server()

STATE_HOME_ENV = "XDG_STATE_HOME"
CACHE_HOME_ENV = "XDG_CACHE_HOME"
_PROXY_ENVS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")


@pytest.fixture(scope="session", autouse=True)
def _state_home_of_the_session(tmp_path_factory):
    """A state folder and a cache folder of the session's own, in the environment every child process inherits:
    a server a test starts without `--catalog` keeps its catalog under `$XDG_STATE_HOME/tensorquill`, and one
    started with `--records` and no `--store` its default store under `$XDG_CACHE_HOME/tensorquill/stores` (on
    macOS too); without this they would be the user's own. Also clears ambient proxy variables so loopback test
    servers are never routed through an external proxy (explicit proxy tests set them via monkeypatch). Set before
    any test runs, restored after."""
    before = {name: os.environ.get(name) for name in (STATE_HOME_ENV, CACHE_HOME_ENV, *_PROXY_ENVS)}
    os.environ[STATE_HOME_ENV] = str(tmp_path_factory.mktemp("state-home"))
    os.environ[CACHE_HOME_ENV] = str(tmp_path_factory.mktemp("cache-home"))
    for name in _PROXY_ENVS:
        os.environ.pop(name, None)
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


class ToyMoE(nn.Module):
    """A router that picks one of `n_experts` linear experts per token."""

    def __init__(self, dim: int = 8, n_experts: int = 4) -> None:
        super().__init__()
        self.inp = nn.Linear(dim, dim)
        self.router = Router(dim, n_experts)
        self.experts = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_experts))
        self.out = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.inp(x))
        _, choice = self.router(h)
        stacked = torch.stack([expert(h) for expert in self.experts], dim=1)  # [B, E, D]
        picked = stacked.gather(1, choice[:, None, None].expand(-1, 1, h.shape[-1])).squeeze(1)
        return self.out(picked)


class Router(nn.Module):
    def __init__(self, dim: int, n_experts: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, n_experts)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.proj(h)
        return logits, logits.argmax(dim=-1)


@pytest.fixture(params=["cpu", "cuda"])
def optimizer_device(request):
    """Run the optimizer regression cases on CPU and, on the release VM, CUDA."""
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA optimizer check requires a GPU")
    return request.param


@pytest.fixture
def toy_moe() -> ToyMoE:
    torch.manual_seed(0)
    return ToyMoE()


@pytest.fixture(autouse=True)
def _reset_dynamo():
    yield
    torch._dynamo.reset()


def pytest_addoption(parser):
    parser.addoption(
        "--write-golden", action="store_true",
        help="rewrite tests/golden/ from the Python detectors before test_golden.py checks it",
    )
