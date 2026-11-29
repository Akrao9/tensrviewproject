"""`flight.attach` and `init(endpoint=...)` with a sink that has no records file: refused by name with a
`ValueError`, never a `TypeError`, and the next `init` works.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import flight
from tensorquill.sink import MemorySink


# --------------------------------------------------------------------------------------------------
# Wave AS, the merge's seams: what the lanes left for the merge, each outside the lane that made
# it untrue or incomplete.
#
# - Lane AS-7 made `init` take a sink whose `path` is not path-like as a sink with no records file
#   (`sink.records_file_of`). `flight.attach` still read the sink's `path` itself, so with
#   `endpoint=` such a sink raised a `TypeError` out of `init`, where a sink with no file is refused
#   by name with a `ValueError`. `attach` now reads the file through `records_file_of` too.
#
# The `attach` tests need no `pyarrow`: the refusal comes before anything imports it.
# --------------------------------------------------------------------------------------------------


NOWHERE = "grpc://127.0.0.1:9"


class _PathSink(MemorySink):
    """A caller's sink that keeps its records in memory and carries a `path` of any kind."""

    def __init__(self, path):
        super().__init__()
        self.path = path


class _BadFspath:
    def __fspath__(self):
        raise RuntimeError("no path here")


NOT_PATHS = [pytest.param(42, id="int"), pytest.param(object(), id="object"), pytest.param(b"r.rank0.jsonl", id="bytes"),
             pytest.param(_BadFspath(), id="fspath-raises"), pytest.param("", id="empty-str")]


# --- Lane AS-7's seam: the sender's side of a sink with no records file ------------------------------


@pytest.mark.parametrize("path", NOT_PATHS)
def test_attach_refuses_a_sink_whose_path_is_not_path_like_by_name(path):
    """As a sink with no `path` is refused: a `ValueError` that names the sink's type, never a
    `TypeError` from `pathlib` and never a sender started on such a path."""
    with pytest.raises(ValueError, match="the sink must be a JsonlSink .*not _PathSink"):
        flight.attach(_PathSink(path), "as-seams", 0, NOWHERE, heartbeat_seconds=None)


def test_attach_still_refuses_a_sink_with_no_path_and_passes_one_with_no_endpoint(monkeypatch):
    monkeypatch.delenv(flight.ENDPOINT_ENV, raising=False)
    with pytest.raises(ValueError, match="the sink must be a JsonlSink .*not MemorySink"):
        flight.attach(MemorySink(), "as-seams", 0, NOWHERE, heartbeat_seconds=None)
    sink = _PathSink(42)
    assert flight.attach(sink, "as-seams", 0, None) is sink  # no endpoint: returned unchanged, as before


def test_init_with_an_endpoint_refuses_such_a_sink_by_name_and_the_next_init_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(flight.ENDPOINT_ENV, raising=False)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="the sink must be a JsonlSink .*not _PathSink"):
            tensorquill.init(model, sink=_PathSink(42), endpoint=NOWHERE, run_id="as-seams", every=1,
                             heartbeat_seconds=None, stack_seconds=None)
        kept = _PathSink(42)
        session = tensorquill.init(model, sink=kept, run_id="as-seams", every=1, heartbeat_seconds=None,
                                   stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        session.close()
    assert [record["step"] for record in kept.records] == [0]
