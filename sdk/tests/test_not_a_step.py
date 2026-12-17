"""A stretch of forwards and backwards that is no step (`session.not_a_step()`), such as the warm-up batch a
trainer runs before its first step to compile the model: the hooks run in it, so a compiled model is traced with
them, and nothing it gathers reaches any step's record.
"""

from __future__ import annotations

import contextlib
import json
import time
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from conftest import Router
from test_per_block_compile import HOOK_ENTRIES, MEASURED, WIDTH, Block as PerBlock, Stack, _DynamoLog, _entries, \
    _hook_function

DIM, EXPERTS, BATCH, STEPS, MICRO = 8, 4, 4, 4, 2
WALL_CLOCK = ("ts", "data_wait", "step_time", "system", "attempt")
CAPTURE = {
    "default": {},
    "full": {"capture": "full"},
    "routers": {"routers": {"router": EXPERTS}},
}


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(DIM, DIM)
        self.norm = nn.LayerNorm(DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.norm(torch.relu(self.lin(x)))


class Model(nn.Module):
    """Two blocks, then a router choosing one of four experts per row."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(2))
        self.router = Router(DIM, EXPERTS)
        self.experts = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(EXPERTS))
        self.out = nn.Linear(DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        logits, choice = self.router(x)
        stacked = torch.stack([expert(x) for expert in self.experts], dim=1)
        picked = stacked.gather(1, choice[:, None, None].expand(-1, 1, x.shape[-1])).squeeze(1)
        return self.out(picked) + 0.01 * logits.logsumexp(dim=-1, keepdim=True)


def _batches(seed: int, n: int, scale: float = 1.0) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(BATCH, DIM, generator=generator) * scale for _ in range(n)]


def train(capture: dict, *, warm_up: bool, marker: bool = True, steps_by: str = "manual", steps: int = STEPS,
          session_options: dict | None = None, inside=None, mid_step=None, end_marker: bool = True, catch=None,
          with_block: bool = False, before=None, between=None):
    """Train `steps` updates of `MICRO` microbatches each from one seed, noting each microbatch's tokens with
    `session.data`. With `warm_up`, a forward and backward on other, larger data (and its own `data` note) runs
    before the first step, inside `session.not_a_step()` when `marker`, and its gradients are cleared, as
    OLMo-core clears its dry run's. `inside(session, model)` runs at the warm-up's end, inside the marker; `with_block`
    opens the marker as a `with` block, and `catch` is an exception the warm-up may raise, caught after it; without
    `end_marker` the marker is never ended. `mid_step(session, model)` runs between the first two microbatches of
    the first step; `before(session, model)` before the warm-up, and `between(session, model)` after the first step.
    Returns the step records and the model."""
    torch.manual_seed(0)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sink = tensorquill.MemorySink()
    options = {"every": 2, "sink": sink, "heartbeat_seconds": None, **(session_options or {})}
    session = tensorquill.init(model, run_id="warm-up", quiet=True, auto_step=steps_by == "auto", **capture,
                               **options)
    if before is not None:
        before(session, model)
    if warm_up:
        stretch = session.not_a_step() if marker else None
        try:
            with stretch if with_block and stretch is not None else contextlib.nullcontext():
                (big,) = _batches(99, 1, scale=40.0)
                session.data(input_tokens=BATCH * 3, loss_tokens=BATCH)
                model(big).pow(2).mean().backward()
                if inside is not None:
                    inside(session, model)
        except Exception as error:  # noqa: BLE001
            if catch is None or not isinstance(error, catch):
                raise
        if stretch is not None and end_marker:
            stretch.end()
        optimizer.zero_grad(set_to_none=True)
    data = _batches(0, steps * MICRO)
    for step in range(steps):
        for micro in range(MICRO):
            session.data(input_tokens=BATCH, loss_tokens=BATCH)
            (model(data[step * MICRO + micro]).pow(2).mean() / MICRO).backward()
            if mid_step is not None and step == 0 and micro == 0:
                mid_step(session, model)
        if steps_by == "manual":
            session.record_grads()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if steps_by == "manual":
            session.step()
        if between is not None and step == 0:
            between(session, model)
    session.close()
    return [r for r in sink.records if "step" in r and r.get("seq") is None], model


def without_wall_clock(records):
    return [{k: v for k, v in r.items() if k not in WALL_CLOCK} for r in records]


@pytest.mark.parametrize("steps_by", ["manual", "auto"])
@pytest.mark.parametrize("capture", list(CAPTURE))
def test_a_warm_up_inside_the_marker_leaves_every_record_as_a_run_without_it(capture, steps_by):
    with_warm_up, _ = train(CAPTURE[capture], warm_up=True, steps_by=steps_by)
    without, _ = train(CAPTURE[capture], warm_up=False, steps_by=steps_by)
    assert [r["step"] for r in with_warm_up] == list(range(STEPS))
    assert without_wall_clock(with_warm_up) == without_wall_clock(without)


LEAKS = {"default": {"data", "layers", "microbatches"}, "full": {"data", "layers", "microbatches"},
         "routers": {"data", "microbatches", "moe", "moe_stats"}}
"""What the warm-up puts on the first record without the marker: its `data` note always, and with it one more
microbatch counted, and the layer statistics (the largest magnitude, kept over the step's forwards) or the router
counts the capture reads."""


@pytest.mark.parametrize("steps_by", ["manual", "auto"])
@pytest.mark.parametrize("capture", list(CAPTURE))
def test_without_the_marker_the_warm_up_reaches_the_first_record(capture, steps_by):
    """The plant is visible: the equality above can fail, on each field the capture reads."""
    leaked, _ = train(CAPTURE[capture], warm_up=True, marker=False, steps_by=steps_by)
    without, _ = train(CAPTURE[capture], warm_up=False, steps_by=steps_by)
    first, reference = without_wall_clock(leaked)[0], without_wall_clock(without)[0]
    assert {k for k in first.keys() | reference.keys() if first.get(k) != reference.get(k)} == LEAKS[capture]
    assert without_wall_clock(leaked)[1:] == without_wall_clock(without)[1:]


class Planted(RuntimeError):
    pass


def _said(caught, caplog, word):
    return [str(w.message) for w in caught if word in str(w.message)] + [
        r.getMessage() for r in caplog.records if r.name == "tensorquill" and word in r.getMessage()]


def test_gradients_read_and_a_total_given_inside_the_marker_reach_no_record():
    """No gradient of the warm-up is read: a `record_grads()` and a `record_grad_norm()` made inside the marker, on
    the warm-up's own gradients, are dropped at its end."""

    def inside(session, model):
        session.record_grads()
        session.record_grad_norm(torch.tensor(1e6))

    with_warm_up, _ = train(CAPTURE["full"], warm_up=True, inside=inside)
    without, _ = train(CAPTURE["full"], warm_up=False)
    assert without_wall_clock(with_warm_up) == without_wall_clock(without)
    assert all("clip_grad_norm" not in r for r in with_warm_up)
    leaked, _ = train(CAPTURE["full"], warm_up=True, marker=False, inside=inside)
    assert leaked[0]["clip_grad_norm"] == pytest.approx(1e6, rel=1e-6)


def _steps_with_totals(warm_up_total):
    """Two updates of a plain loop with manual steps, each giving its total with `whole=True`; before them, with
    `warm_up_total`, a warm-up inside the marker that gives its own total, not said to be the job's."""
    model = nn.Linear(4, 4)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, auto_step=False, heartbeat_seconds=None, quiet=True, every=2)
    if warm_up_total:
        with session.not_a_step():
            model(torch.randn(2, 4)).sum().backward()
            session.record_grad_norm(torch.tensor(5.0))
        model.zero_grad()
    for total in (3.0, 4.0):
        model(torch.randn(2, 4)).sum().backward()
        session.record_grad_norm(torch.tensor(total), whole=True)
        session.step()
        model.zero_grad()
    session.close()
    return [(r["step"], r.get("clip_grad_norm"), r.get("clip_grad_norm_whole"))
            for r in sink.records if "step" in r and r.get("seq") is None]


def test_a_total_given_inside_the_marker_leaves_the_first_steps_whole_mark_as_it_was():
    """A warm-up's own total, given inside the marker without `whole`, is dropped at its end with every other mark of
    it: the first update's total, given with `whole=True` alone, is marked the job's, as in a run without the
    warm-up."""
    assert _steps_with_totals(True) == _steps_with_totals(False) == [(0, 3.0, True), (1, 4.0, True)]


def test_every_host_field_a_step_resets_at_its_end_is_kept_by_the_marker():
    """The fields of a session that hold what the step in progress gathered, found as those that differ in the middle
    of a step from their value after the step before ended, and are back to that value after the step ends: each is
    one the marker keeps and puts back (`capture_step._KEPT_FLAGS`, `_KEPT_BUFFERS`, the data note and the
    gradients read now), so one added later and not kept fails here."""
    from tensorquill import capture_step

    model = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters())
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), auto_step=False, heartbeat_seconds=None,
                               quiet=True, updates=True, data_wait=True, every=50)

    def host(s):
        return {name: (set(value) if isinstance(value, set) else value) for name, value in vars(s).items()
                if isinstance(value, (bool, int, float, str, set, type(None)))}

    def update(mid=None):
        session.data(input_tokens=8, loss_tokens=8)
        model(torch.randn(2, 4)).sum().backward()
        session.record_grads()
        session.record_grad_norm(torch.tensor(1.0), whole=True)
        optimizer.step()
        session.record_updates(optimizer)
        if mid is not None:
            mid.update(host(session))
        session.step()
        optimizer.zero_grad()

    update()
    before, mid = host(session), {}
    update(mid)
    after = host(session)
    session.close()
    per_step = {name for name in before if name in mid and mid[name] != before[name] and after.get(name) == before[name]}
    assert {"_grads_recorded", "_clip_recorded", "_clip_whole", "_update_recorded"} <= per_step
    kept = set(capture_step._KEPT_FLAGS) | set(capture_step._KEPT_BUFFERS) | {"_data_step", "_read_now"}
    assert per_step - kept == set()


def test_record_step_inside_an_open_marker_keeps_the_norm_and_the_loss_it_is_given():
    """`record_step` ends the step: the norm and the loss given to it are the step's own, recorded after the marker
    that was still open is ended there, with the one warning, which names the caller's line."""
    model = nn.Linear(4, 4)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, auto_step=False, heartbeat_seconds=None, quiet=True, every=2)
    session.not_a_step()
    model(torch.randn(2, 4)).sum().backward()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.record_step(loss=1.0, grad_norm=7.0)
    session.close()
    [record] = [r for r in sink.records if "step" in r and r.get("seq") is None]
    assert record["clip_grad_norm"] == 7.0 and record["scalars"] == {"train/loss": 1.0}
    said = [w for w in caught if "not_a_step" in str(w.message)]
    assert len(said) == 1 and said[0].filename == __file__


@pytest.mark.parametrize("call", ["step", "record_step"])
def test_a_backward_inside_an_open_marker_is_not_on_the_record_of_the_step_that_ends_it(call):
    """A backward runs inside a marker still open when the step ends, by `step()` or by `record_step()`: the gradients
    it left are read at the step's end and are not on the record (no total, no parameter's norm), as the warning says;
    what `record_step` is given, the norm and the loss, is."""
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", auto_step=False, heartbeat_seconds=None, quiet=True,
                               every=2)
    session.not_a_step()
    model(torch.ones(2, 4)).sum().backward()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if call == "step":
            session.step()
        else:
            session.record_step(loss=1.0, grad_norm=2.0)
    session.close()
    [record] = [r for r in sink.records if "step" in r and r.get("seq") is None]
    assert record.get("grad_norm") is None and not record.get("grad_norms")
    given = {"clip_grad_norm": 2.0, "scalars": {"train/loss": 1.0}} if call == "record_step" else {}
    assert {key: record.get(key) for key in ("clip_grad_norm", "scalars") if key in record} == given
    assert len([w for w in caught if "not_a_step" in str(w.message)]) == 1


def test_a_marker_opened_between_two_microbatches_keeps_the_first():
    """The step in progress holds again at the marker's end what it held at its start: a forward inside it, made
    without gradients in training mode (which capture reads as training), between the first and the second
    microbatch of step 1, leaves that step's record as it is without the forward."""

    def mid_step(session, model, marker):
        (big,) = _batches(98, 1, scale=40.0)
        stretch = session.not_a_step() if marker else None
        with torch.no_grad():
            model(big)
        session.data(input_tokens=1, loss_tokens=1)
        if stretch is not None:
            stretch.end()

    marked, _ = train(CAPTURE["default"], warm_up=False, mid_step=lambda s, m: mid_step(s, m, True))
    without, _ = train(CAPTURE["default"], warm_up=False)
    assert without_wall_clock(marked) == without_wall_clock(without)
    leaked, _ = train(CAPTURE["default"], warm_up=False, mid_step=lambda s, m: mid_step(s, m, False))
    assert leaked[0]["layers"] != without[0]["layers"] and leaked[0]["data"] != without[0]["data"]


class _Slow:
    """Batches whose fetch takes `SLOW` seconds at the positions in `slow`."""

    def __init__(self, batches, slow) -> None:
        self.batches, self.slow = batches, set(slow)

    def __iter__(self):
        for i, batch in enumerate(self.batches):
            if i in self.slow:
                time.sleep(SLOW)
            yield batch


SLOW = 0.4


@pytest.mark.parametrize("marker", [True, False], ids=["marked", "not-marked"])
def test_the_warm_ups_fetch_is_no_data_wait_and_its_time_is_no_step_time(marker):
    """The warm-up batch is fetched inside the marker (slow), and a second stretch between the first two steps sleeps;
    with the markers neither is in a record's `data_wait` or `step_time`, and the steps are numbered from
    `start_step` as without them."""
    torch.manual_seed(0)
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="warm-up", sink=sink, every=1, heartbeat_seconds=None, quiet=True,
                               auto_step=False, start_step=7)
    batches = iter(session.time_data(_Slow(_batches(0, 4), slow={0})))
    stretch = session.not_a_step() if marker else None
    model(next(batches)).pow(2).mean().backward()
    if stretch is not None:
        stretch.end()
    optimizer.zero_grad(set_to_none=True)
    for step in range(3):
        model(next(batches)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        session.step()
        if step == 0:
            with session.not_a_step() if marker else contextlib.nullcontext():
                time.sleep(SLOW)
    session.close()
    records = [r for r in sink.records if "step" in r and r.get("seq") is None]
    assert [r["step"] for r in records] == [7, 8, 9]
    if marker:
        assert records[0]["data_wait"] < SLOW / 2 and records[1]["step_time"] < SLOW / 2
    else:
        assert records[0]["data_wait"] >= SLOW and records[1]["step_time"] >= SLOW


@pytest.mark.parametrize("steps_by", ["manual", "auto"])
def test_a_step_that_ends_inside_an_open_marker_ends_it_with_one_warning(steps_by, caplog):
    """A marker never ended cannot take training steps without saying so: the first step that ends under it ends it,
    says so once, and its record holds nothing that ran inside it (here, nothing at all of the step's own forwards);
    every later step is recorded as without the marker."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        left_open, _ = train(CAPTURE["full"], warm_up=True, steps_by=steps_by, end_marker=False)
    without, _ = train(CAPTURE["full"], warm_up=False, steps_by=steps_by)
    said = _said(caught, caplog, "not_a_step")
    assert len(said) == 1 and "step 0 ended inside session.not_a_step()" in said[0], said
    first = left_open[0]
    assert first["step"] == 0 and first["layers"] == {} and first["grad_norms"] == {} and "data" not in first
    assert without_wall_clock(left_open)[1:] == without_wall_clock(without)[1:]


def test_an_error_inside_the_marker_ends_it_and_nothing_of_the_warm_up_is_recorded():
    def inside(session, model):
        raise Planted("warm-up raised")

    with_warm_up, _ = train(CAPTURE["default"], warm_up=True, inside=inside, catch=Planted, with_block=True)
    without, _ = train(CAPTURE["default"], warm_up=False)
    assert without_wall_clock(with_warm_up) == without_wall_clock(without)


def test_a_warm_up_that_is_the_only_forward_of_the_run_writes_no_record_and_the_session_closes(tmp_path):
    torch.manual_seed(0)
    model = Model()
    sink = tensorquill.JsonlSink(str(tmp_path / "warm-up.rank0.jsonl"))
    with pytest.raises(Planted):
        with tensorquill.init(model, run_id="warm-up", sink=sink, heartbeat_seconds=None, quiet=True,
                              auto_step=False) as session:
            with session.not_a_step():
                model(_batches(99, 1, scale=40.0)[0]).pow(2).mean().backward()
            raise Planted("training failed right after the warm-up")
    rows = [json.loads(line) for line in (tmp_path / "warm-up.rank0.jsonl").read_text().splitlines()]
    assert [r for r in rows if "step" in r and r.get("seq") is None] == []
    end = json.loads((tmp_path / "warm-up.rank0.end.json").read_text())
    assert (end["outcome"], end["exception"]) == ("raised", "Planted")


def test_a_marker_inside_another_on_a_closed_or_stopped_session_or_ended_twice_does_nothing():
    model = Model()
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True,
                               auto_step=False)
    outer = session.not_a_step()
    inner = session.not_a_step()
    inner.end()
    assert session._phase == "not_a_step"
    outer.end()
    outer.end()
    assert session._phase == "train" and session._not_a_step is None
    with session.phase("eval"):
        with session.not_a_step():
            assert session._phase == "eval"
        assert session._phase == "eval"
    session.stop(Planted("stopped"))
    with session.not_a_step() as stopped:
        assert stopped._session is None
    session.close()
    with session.not_a_step() as closed:
        assert closed._session is None
    with tensorquill.init(model, enabled=False).not_a_step() as disabled:
        disabled.end()


@pytest.mark.parametrize("where", ["_begin", "_put_back"])
def test_an_error_of_the_markers_own_stops_capture_with_one_warning_and_training_goes_on(where, monkeypatch,
                                                                                         caplog):
    from tensorquill.capture_step import NotAStep

    def raises(*args, **kwargs):
        raise Planted(f"{where} planted")

    monkeypatch.setattr(NotAStep, where, raises)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records, model = train(CAPTURE["default"], warm_up=True, session_options={"every": 1})
    said = _said(caught, caplog, "TensorQuill stopped capturing")
    assert len(said) == 1 and f"{where} planted" in said[0], said
    assert records == []
    _, reference = train(CAPTURE["default"], warm_up=True, marker=False)
    for (name, value), mine in zip(reference.state_dict().items(), model.state_dict().values()):
        assert torch.equal(value, mine), name


def _compiled_run(how: str, layers: str | None, *, marker: bool = True, warm_up: bool = True, n: int = 12,
                  steps: int = 3):
    """`n` blocks of `test_per_block_compile`'s stack, compiled `how` (`"whole"`: `torch.compile(model)` made after
    `init`; `"in_place"`: `model.compile()` before it; `"blocks"`: each block's own `compile()` before it), with
    the backend step 1's tests use; a warm-up forward and backward on other data, the first compiled call, inside the
    marker (none without `warm_up`); then `steps` steps. `layers` None runs without capture. Returns the compiled entries and graphs after
    the warm-up and at the end, PyTorch's limit hits and graph breaks, the hook's entries and the records."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    torch.manual_seed(0)
    model = Stack([PerBlock() for _ in range(n)])
    if how == "blocks":
        for block in model.blocks:
            block.compile(backend="aot_eager")
    elif how == "in_place":
        model.compile(backend="aot_eager")
    sink = tensorquill.MemorySink()
    session = None if layers is None else tensorquill.init(
        model, run_id="compiled", sink=sink, every=1, heartbeat_seconds=None, quiet=True, capture="full", layers=layers)
    runner = torch.compile(model, backend="aot_eager") if how == "whole" else model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    forward = PerBlock.forward if how == "blocks" else Stack.forward
    generator = torch.Generator().manual_seed(5)
    with _DynamoLog() as log:
        stretch = session.not_a_step() if session is not None and marker else None
        if warm_up:
            runner(torch.randn(4, WIDTH, generator=generator) * 40).sum().backward()
        if stretch is not None:
            stretch.end()
        optimizer.zero_grad(set_to_none=True)
        warm = (_entries(forward), torch._dynamo.utils.counters["stats"]["unique_graphs"])
        for _ in range(steps):
            runner(torch.randn(4, WIDTH)).sum().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    hook = None
    if session is not None and how == "blocks" and layers == "blocks":
        hook = _entries(_hook_function(model.blocks[0]))
    if session is not None:
        session.close()
    return {
        "after_warm_up": warm,
        "end": (_entries(forward), torch._dynamo.utils.counters["stats"]["unique_graphs"]),
        "limit_hits": log.limit_hits(),
        "graph_breaks": dict(torch._dynamo.utils.counters["graph_break"]),
        "hook": hook,
        "records": [r for r in sink.records if "step" in r and r.get("seq") is None],
        "model": model,
    }


@pytest.mark.parametrize("layers", ["blocks", "all"])
@pytest.mark.parametrize("how", ["whole", "in_place", "blocks"])
def test_on_a_compiled_model_the_warm_up_traces_the_hooks_and_the_first_step_recompiles_nothing(how, layers):
    """The forward has as many compiled entries under capture with the marker as without capture, all of them made
    by the warm-up call; the first real step and those after it compile nothing more; and every watched block or
    layer has statistics on every record from the first step on. With the model compiled in place as a whole, and
    with every layer watched in blocks compiled one by one, those hooks run only inside compiled code, so their
    statistics show they were traced in the warm-up call."""
    plain = _compiled_run(how, None)
    marked = _compiled_run(how, layers)
    assert marked["after_warm_up"][0] == plain["after_warm_up"][0] == plain["end"][0]
    assert marked["end"] == marked["after_warm_up"]
    assert marked["limit_hits"] == [] and marked["graph_breaks"] == {}
    watched = {f"blocks.{i}" for i in range(12)} if layers == "blocks" else {
        name for name, module in marked["model"].named_modules() if isinstance(module, nn.Linear)}
    assert len(watched) == (12 if layers == "blocks" else 25)
    for record in marked["records"]:
        assert set(record["layers"]) == watched, record["step"]
    assert [r["step"] for r in marked["records"]] == [0, 1, 2]
    if marked["hook"] is not None and MEASURED:
        assert marked["hook"] == HOOK_ENTRIES["steps"]


@pytest.mark.parametrize("how", ["whole", "in_place", "blocks"])
def test_on_a_compiled_model_the_marker_leaves_the_records_of_a_run_without_the_warm_up(how):
    marked = _compiled_run(how, "blocks")
    without = _compiled_run(how, "blocks", warm_up=False)
    leaked = _compiled_run(how, "blocks", marker=False)
    assert without_wall_clock(marked["records"]) == without_wall_clock(without["records"])
    assert leaked["records"][0]["layers"] != without["records"][0]["layers"]
    assert without_wall_clock(leaked["records"][1:]) == without_wall_clock(without["records"][1:])


def test_an_evaluation_before_or_inside_the_warm_up_is_left_out_as_before():
    """An evaluation at start-up (the model in eval mode, without gradients) before the marker is left out by eval
    mode alone, as before; one inside it (an OLMo-core evaluator's `eval_on_startup` runs after the callback opened
    it) is left out too."""

    def evaluate(session, model):
        model.eval()
        with torch.no_grad():
            model(_batches(97, 1, scale=40.0)[0])
        model.train()

    for capture in ("default", "routers"):
        evaluated, _ = train(CAPTURE[capture], warm_up=True, before=evaluate, inside=evaluate)
        only_before, _ = train(CAPTURE[capture], warm_up=False, before=evaluate)
        without, _ = train(CAPTURE[capture], warm_up=False)
        assert without_wall_clock(evaluated) == without_wall_clock(without) == without_wall_clock(only_before)


def test_a_flush_inside_the_marker_writes_nothing_of_it():
    """A `flush()` inside a marker opened between two steps hands the ring to the writer: the steps before it are
    written as they were, and nothing gathered inside it reaches the next step."""

    def flushed(session, model):
        with session.not_a_step():
            model(_batches(96, 1, scale=40.0)[0]).pow(2).mean().backward()
            session.data(input_tokens=1, loss_tokens=1)
            session.flush()
        model.zero_grad(set_to_none=True)

    marked, _ = train(CAPTURE["routers"] | {"capture": "full"}, warm_up=False, between=flushed)
    without, _ = train(CAPTURE["routers"] | {"capture": "full"}, warm_up=False)
    assert without_wall_clock(marked) == without_wall_clock(without)


def test_the_heartbeat_and_the_system_readings_go_on_during_the_warm_up(tmp_path):
    """The beat file's thread writes beats through a warm-up that takes a while, saying `not_a_step`, and `train`
    after it; the system readings and the records are those of the run without it."""
    import json as _json

    beat = tmp_path / "warm-up.rank0.beat.json"

    def slow(session, model):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (beat.exists() and _json.loads(beat.read_text())["phase"] == "not_a_step"):
            time.sleep(0.02)
        first = _json.loads(beat.read_text())["beat"]
        time.sleep(0.3)
        assert _json.loads(beat.read_text())["beat"] > first

    options = {"system": True, "heartbeat_seconds": 0.02, "sink": tensorquill.JsonlSink(str(tmp_path / "warm-up.rank0.jsonl"))}
    train(CAPTURE["default"], warm_up=True, inside=slow, session_options=options)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _json.loads(beat.read_text())["phase"] != "train":
        time.sleep(0.02)
    assert _json.loads(beat.read_text())["phase"] == "train"
    rows = [_json.loads(line) for line in (tmp_path / "warm-up.rank0.jsonl").read_text().splitlines()]
    marked = [r for r in rows if "step" in r and r.get("seq") is None]
    without, _ = train(CAPTURE["default"], warm_up=False, session_options={"system": True})
    assert without_wall_clock(marked) == without_wall_clock(without)
    assert [("system" in r) for r in marked] == [("system" in r) for r in without]


def test_a_record_updates_call_inside_the_marker_does_not_count_for_the_next_step():
    """With `auto_step=False` and update sizes on, a warm-up update inside `not_a_step()` handed to
    `record_updates` is the marker's: the first step after it, ended without the call, is still told to make it
    (`update_not_read` under `auto_step=False`), beside the SGD's own reason, which holds for the run."""
    model = nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", auto_step=False, updates=True, every=2,
                               heartbeat_seconds=None)
    with session.not_a_step():
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        session.record_updates(optimizer)
    optimizer.zero_grad()
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    session.step()
    session.close()
    assert [sorted(r.get("update_not_read", {})) for r in sink.records] == [["SGD", "auto_step=False"]]
