import functools
import gc
import os
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

SERVER_BIN_ENV = "TENSORQUILL_SERVER_BIN"
_ROOT = Path(__file__).resolve().parents[2]
_TARGET = _ROOT / "server" / "target"
CONTRACT_PAGES_ENV = "TENSORQUILL_CONTRACT_PAGES"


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


# Before any test module is imported, so the tests' skip decision and the binary `serve` starts agree for the run.
name_built_server()

STATE_HOME_ENV = "XDG_STATE_HOME"
CACHE_HOME_ENV = "XDG_CACHE_HOME"


@pytest.fixture(scope="session", autouse=True)
def _state_home_of_the_session(tmp_path_factory):
    """A state folder and a cache folder of the session's own, in the environment every child process inherits:
    a server a test starts without `--catalog` keeps its catalog under `$XDG_STATE_HOME/tensorquill`, and one
    started with `--records` and no `--store` its default store under `$XDG_CACHE_HOME/tensorquill/stores` (on
    macOS too); without this they would be the user's own. Set before any test runs, restored after."""
    before = {name: os.environ.get(name) for name in (STATE_HOME_ENV, CACHE_HOME_ENV)}
    os.environ[STATE_HOME_ENV] = str(tmp_path_factory.mktemp("state-home"))
    os.environ[CACHE_HOME_ENV] = str(tmp_path_factory.mktemp("cache-home"))
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def contract_page(name: str) -> str:
    """The text of the contract page `name` (a `*_CONTRACT.md`), for a test that holds the page to the code.

    The contract pages are kept outside this repository since Nov 27, 2026, so a checkout holds none of
    them. When the variable TENSORQUILL_CONTRACT_PAGES names a folder, the page is read from it, and a page
    missing there is an error, never a skip: a run that was told where the pages are must read them. With
    the variable unset, a page at the repository's root is read, and with none there the calling test is
    skipped. Call it inside the test, after the checks that need no page, so that those still run."""
    folder = os.environ.get(CONTRACT_PAGES_ENV)
    if folder:
        return (Path(folder) / name).read_text(encoding="utf-8")
    page = _ROOT / name
    if page.is_file():
        return page.read_text(encoding="utf-8")
    pytest.skip(f"the contract page {name} is kept outside this repository; {CONTRACT_PAGES_ENV} names its folder")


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
