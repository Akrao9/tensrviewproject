"""What `init(replica_probe=True)` writes: on each probe step, `replica_probe` with each watched block's whole output
signed (`fold64-v1`) and its two numbers, the probe batch's signature, the device and the seed, beside that step's
replica observation, made whether or not it is due. Off by default; said once and written nowhere without
`probe=` or a readable replica group; not run on a sharded model, which the first record says. One process here,
in a Gloo group of one; the two- and three-rank runs are in `test_replica_probe_ranks.py` and
`test_replica_probe_ddp.py`.
"""

from __future__ import annotations

import random
import warnings
from datetime import timedelta

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture as capture_mod, capture_options
from tensorquill.distributed import dtype_name, fold64_finish, fold64_sum


@pytest.fixture
def world1(tmp_path):
    dist = torch.distributed
    if not dist.is_available():
        pytest.skip("needs torch.distributed")
    if dist.is_initialized():
        pytest.skip("a process group is already initialized in this process")
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store1"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


class Block(nn.Module):
    def __init__(self, width: int = 8, noisy: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.noisy = noisy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(self.linear(x))
        return y + torch.rand_like(y) if self.noisy else y


class Net(nn.Module):
    def __init__(self, noisy: bool = False) -> None:
        super().__init__()
        self.inp = nn.Linear(4, 8)
        self.blocks = nn.ModuleList([Block(noisy=noisy), Block()])
        self.out = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def _train(model: nn.Module, steps: int, *, data: torch.Generator | None = None) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    data = data or torch.Generator().manual_seed(5)
    for _ in range(steps):
        model(torch.randn(6, 4, generator=data)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()


def _session(model: nn.Module, group, **options):  # noqa: ANN001, ANN202
    sink = tensorquill.MemorySink()
    defaults = dict(sink=sink, every=4, probe=torch.randn(3, 4, generator=torch.Generator().manual_seed(1)),
                    probe_every=3, replica_group=group, replica_probe=True, heartbeat_seconds=None, stack_seconds=None)
    defaults.update(options)
    return tensorquill.init(model, **defaults), sink


def test_off_by_default_nothing_is_written(world1) -> None:
    torch.manual_seed(0)
    model = Net()
    session, sink = _session(model, world1, replica_probe=False)
    _train(model, 6)
    session.close()
    assert [r["step"] for r in sink.records if "probe" in r] == [2, 5]
    assert not any("replica_probe" in r or "replica_probe" in r.get("probe", {}) for r in sink.records)
    # Nor is an observation made on the probe steps: the schedule is replica_every's (50).
    assert not any("replica" in r for r in sink.records)


@pytest.mark.parametrize("value", [1, "yes", None])
def test_only_true_or_false_is_taken(value, world1) -> None:
    with pytest.raises(ValueError, match="replica_probe must be True or False"):
        _session(Net(), world1, replica_probe=value)


@pytest.mark.parametrize("lacking", ["probe", "replica_group"])
def test_without_a_probe_or_a_group_it_is_said_once_and_nothing_is_written(lacking, world1) -> None:
    torch.manual_seed(0)
    model = Net()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session, sink = _session(model, world1, **{lacking: None})
        _train(model, 6)
        session.close()
    lines = [str(w.message) for w in said if "replica_probe=True" in str(w.message)]
    assert len(lines) == 1 and ("probe=" if lacking == "probe" else "replica_group=") in lines[0], lines
    assert not any("replica_probe" in r for r in sink.records)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # what is said never raises out of init or a step
        session, _ = _session(Net(), world1, **{lacking: None})
        _train(session._model, 3)
        session.close()


def _reference(model: nn.Module, batch: torch.Tensor) -> dict:
    """Each block's output on `batch`, read here with hooks of the test's own, in eval mode without gradients."""
    found = {}
    handles = [module.register_forward_hook(lambda m, a, out, name=name: found.__setitem__(name, out.detach().clone()))
               for name, module in model.named_modules() if name in ("blocks.0", "blocks.1")]
    training = model.training
    model.eval()
    with torch.no_grad():
        model(batch)
    model.train(training)
    for handle in handles:
        handle.remove()
    return found


def test_the_record_holds_each_block_signed_and_its_numbers(world1) -> None:
    torch.manual_seed(0)
    model = Net()
    batch = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    session, sink = _session(model, world1, probe=batch, probe_every=3)
    seen = {}
    real = capture_mod.Session._probe

    def probe_and_reference(self):  # noqa: ANN001, ANN202
        seen[self._steps[-1]] = _reference(model, batch)
        return real(self)

    capture_mod.Session._probe = probe_and_reference
    try:
        _train(model, 3)
    finally:
        capture_mod.Session._probe = real
    session.close()
    record = next(r for r in sink.records if "replica_probe" in r)
    got = record["replica_probe"]
    assert list(got) == ["v", "launch", "group", "device", "device_name", "threads", "signature", "seed", "input",
                         "parameters", "buffers", "blocks", "unread"]
    assert got["parameters"] == {"count": 8, "not_observed": 0} and len(record["replica"]["params"]) == 8
    assert got["buffers"] == {"sig": _buffers_reference([]), "count": 0}  # this model has none
    assert got["v"] == 1 and got["launch"] == record["replica"]["launch"] and isinstance(got["launch"], str)
    assert got["group"] == [0] and got["device"] == "cpu" and got["device_name"] is None
    assert got["threads"] == torch.get_num_threads() and got["signature"] == "fold64-v1" and got["seed"] == 0
    assert got["input"] == {"sig": str(fold64_finish(int(fold64_sum(batch)), "float32", [3, 4])), "shape": [3, 4],
                            "dtype": "float32"}
    assert got["unread"] == {} and set(got["blocks"]) == {"blocks.0", "blocks.1"} == set(record["probe"]["histograms"])
    for name, out in seen[record["step"]].items():
        wide = out.double()
        assert got["blocks"][name] == {
            "shape": list(out.shape), "dtype": dtype_name(out.dtype),
            "sig": str(fold64_finish(int(fold64_sum(out)), dtype_name(out.dtype), list(out.shape))),
            "std": wide.std(correction=0).item(), "abs_max": wide.abs().max().item(), "nonfinite": 0}
    assert "replica_probe" not in record["probe"]


def test_a_probe_step_is_observed_whether_or_not_the_observation_is_due(world1) -> None:
    torch.manual_seed(0)
    model = Net()
    session, sink = _session(model, world1, probe_every=3, replica_every=7)
    _train(model, 9)
    session.close()
    assert [r["step"] for r in sink.records if "replica_probe" in r] == [2, 5, 8]
    assert [r["step"] for r in sink.records if "replica" in r] == [2, 5, 6, 8]


def test_the_probe_batch_is_signed_whatever_its_form() -> None:
    from tensorquill.probe import input_signature

    a, b = torch.arange(6.0).reshape(2, 3), torch.tensor([1, 2, 3])
    one = input_signature({"a": a, "b": b})
    assert set(one) == {"sig", "keys"} and one["keys"]["a"] == input_signature(a) and one["keys"]["b"] == input_signature(b)
    assert input_signature({"b": b, "a": a}) == one  # keys in sorted order, whatever the mapping's
    assert input_signature({"a": a, "b": b + 1})["sig"] != one["sig"]
    assert input_signature({"a": a, "c": b})["sig"] != one["sig"]  # the key is in it
    assert input_signature(lambda m: m(a)) == {"not_read": "probe= is a callable"}
    assert input_signature({"a": a, "flag": True})["not_read"].startswith("the probe batch's 'flag' is a bool")
    assert input_signature(a)["sig"] != input_signature(a.double())["sig"]  # the dtype is in it
    assert input_signature(a)["sig"] != input_signature(a.reshape(3, 2))["sig"]  # and the shape


def test_a_callable_probe_is_compared_without_its_input(world1) -> None:
    torch.manual_seed(0)
    model = Net()
    batch = torch.randn(3, 4)
    session, sink = _session(model, world1, probe=lambda m: m(batch))
    _train(model, 3)
    session.close()
    got = next(r for r in sink.records if "replica_probe" in r)["replica_probe"]
    assert got["input"] == {"not_read": "probe= is a callable"} and set(got["blocks"]) == {"blocks.0", "blocks.1"}


def test_a_probe_that_raises_part_way_leaves_only_its_error(world1) -> None:
    """The blocks the forward reached before the probe raised are not written: `replica_probe` holds the error and no
    block, so the rank reads as missing at that step, with why, never as equal on the blocks it reached. The next
    probe is whole."""
    torch.manual_seed(0)
    model = Net()
    batch = torch.randn(3, 4)
    calls = []

    def probe(m: nn.Module) -> torch.Tensor:
        calls.append(1)
        if len(calls) == 1:
            m.blocks[0](m.inp(batch))
            raise RuntimeError("planted part-way")
        return m(batch)

    session, sink = _session(model, world1, probe=probe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _train(model, 6)
    session.close()
    by_step = {r["step"]: r for r in sink.records}
    assert by_step[2]["probe"] == {"error": "RuntimeError: planted part-way"}
    assert by_step[2]["replica_probe"] == {"v": 1, "launch": by_step[2]["replica"]["launch"], "group": [0],
                                           "error": "RuntimeError: planted part-way"}
    assert set(by_step[5]["replica_probe"]["blocks"]) == {"blocks.0", "blocks.1"}


def test_a_block_output_that_is_not_finite_is_counted_and_its_numbers_written_as_text(world1) -> None:
    torch.manual_seed(0)
    model = Net()
    with torch.no_grad():
        model.blocks[1].linear.bias[0] = float("nan")
    session, _ = _session(model, world1)
    got = session._probe()["replica_probe"]["blocks"]  # the probe alone: a training step would spread the NaN
    session.close()
    assert got["blocks.0"]["nonfinite"] == 0 and got["blocks.1"]["nonfinite"] == 3
    assert got["blocks.1"]["std"] == "nan" and got["blocks.1"]["abs_max"] == "nan"


def test_randomness_in_the_forward_is_seeded_and_training_draws_are_untouched(world1) -> None:
    """Every rank's probe draws the same numbers (the generators are seeded inside the probe's fork), and the
    training thread's generators are as they were afterwards."""
    outputs = []
    for seed in (1, 2):
        torch.manual_seed(0)
        model = Net(noisy=True)
        torch.manual_seed(seed)  # another state in each run, as two ranks' generators may be
        random.seed(seed)
        session, sink = _session(model, world1, probe_every=1)
        before = (torch.get_rng_state(), random.getstate())
        result = session._probe()
        assert torch.equal(torch.get_rng_state(), before[0]) and random.getstate() == before[1]
        outputs.append(result["replica_probe"]["blocks"]["blocks.0"]["sig"])
        session.close()
    assert outputs[0] == outputs[1]


class _NumpyNoise(nn.Module):
    """A block whose forward adds noise drawn from NumPy's global generator (imported by the training script)."""

    def __init__(self, numpy) -> None:  # noqa: ANN001
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.numpy = numpy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(self.linear(x))
        noise = self.numpy.random.rand(*y.shape).tolist()  # through a list: no NumPy bridge in PyTorch needed
        return y + torch.tensor(noise, dtype=y.dtype)


def test_numpy_draws_in_the_forward_are_seeded_when_numpy_is_imported_and_training_draws_are_untouched(world1) -> None:
    """Two models with the same weights, one after the other, each from another NumPy global state (as two ranks'
    may be), give the same block outputs: NumPy's global generator, imported by the training script, is seeded inside
    the probe's fork, and afterwards it is as it was."""
    np = pytest.importorskip("numpy")
    outputs = []
    for seed in (1, 2):
        torch.manual_seed(0)
        model = Net()
        model.blocks[0] = _NumpyNoise(np)
        np.random.seed(seed)
        np.random.rand(seed)  # another place in another stream
        session, sink = _session(model, world1, probe_every=1)
        before = np.random.get_state()
        result = session._probe()
        after = np.random.get_state()
        assert before[0] == after[0] and (before[1] == after[1]).all() and before[2:] == after[2:]
        assert result["replica_probe"]["seed"] == 0
        outputs.append(result["replica_probe"]["blocks"]["blocks.0"]["sig"])
        session.close()
    assert outputs[0] == outputs[1]


def test_a_sharded_model_runs_no_probe_and_the_first_record_says_why(world1, monkeypatch) -> None:
    monkeypatch.setattr(capture_options, "_sharded", lambda model: "FSDP2, fully_shard")
    torch.manual_seed(0)
    model = Net()
    entered = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session, sink = _session(model, world1, probe=lambda m: entered.append(1))
        _train(model, 6)
    session.close()
    assert entered == []
    notes = [r for r in sink.records if "replica_probe" in r]
    assert [r["step"] for r in notes] == [0]
    assert notes[0]["replica_probe"]["v"] == 1 and notes[0]["replica_probe"]["group"] == [0]
    assert "FSDP2, fully_shard" in notes[0]["replica_probe"]["not_run"]
    assert notes[0]["probe"] == {"not_run": notes[0]["replica_probe"]["not_run"]}


def _hook_counts(model: nn.Module) -> tuple[int, int]:
    return (sum(len(m._forward_hooks) for m in model.modules()), sum(len(m._forward_pre_hooks) for m in model.modules()))


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_with_the_compare_on_a_compiled_model_has_no_graph_break_or_recompile(backend, world1) -> None:
    counts = {}
    for on in (False, True):
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        torch.manual_seed(0)
        model = Net()
        session, sink = _session(model, world1, replica_probe=on, probe_every=2)
        counts[on] = _hook_counts(model)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        with torch._dynamo.config.patch(error_on_recompile=True):
            _train(compiled, 6)
        session.close()
        assert dict(torch._dynamo.utils.counters["graph_break"]) == {}
        assert [r["step"] for r in sink.records if "replica_probe" in r] == ([1, 3, 5] if on else [])
    assert counts[True] == counts[False]  # no hook added for the compare


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_on_mps_the_device_is_the_forward_s_and_float64_work_is_on_the_cpu(world1) -> None:
    torch.manual_seed(0)
    model = Net().to("mps")
    session, sink = _session(model, world1, probe=torch.randn(3, 4).to("mps"))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(3):
        model(torch.randn(6, 4).to("mps")).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
    session.close()
    record = next(r for r in sink.records if "replica_probe" in r)
    assert record["replica_probe"]["device"] == "mps" and record["replica"]["device"] == "cpu"
    assert set(record["replica_probe"]["blocks"]) == {"blocks.0", "blocks.1"}


def test_a_cuda_generator_that_cannot_be_seeded_leaves_the_probe_whole_and_the_seed_null(world1, monkeypatch) -> None:
    """The CUDA branch of the seeding has not run on a GPU: here a forked CUDA device whose generator cannot be read
    stands in for one that fails. The probe and its blocks are written; `seed` is null, so that rank is not a peer of
    one that seeded (the compare's `device` reason)."""
    from tensorquill import probe as probe_mod

    torch.manual_seed(0)
    session, _ = _session(Net(), world1)
    real = probe_mod._seed_generators
    monkeypatch.setattr(probe_mod, "_seed_generators", lambda cuda, numpy=None: real([torch.device("cuda", 99)], numpy))
    result = session._probe()
    session.close()
    assert "error" not in result and result["replica_probe"]["seed"] is None
    assert set(result["replica_probe"]["blocks"]) == {"blocks.0", "blocks.1"} and "histograms" in result


def test_a_numpy_generator_that_cannot_be_seeded_leaves_the_seed_null() -> None:
    """NumPy's global generator is seeded only when the fork saved its state; one that cannot be seeded makes the
    seeding say so (the record's `seed` null), never raises."""
    from types import SimpleNamespace

    from tensorquill import probe as probe_mod

    def refuse(seed: int) -> None:
        raise RuntimeError("cannot seed")

    assert probe_mod._seed_generators([], SimpleNamespace(random=SimpleNamespace(seed=refuse))) is False
    assert probe_mod._seed_generators([], None) is True


def test_with_two_optimizers_the_probe_waits_for_both_and_its_step_is_observed(world1) -> None:
    """With a second optimizer stepping after the lead, the probe of a step waits until both have stepped (it runs at
    the next step's end, or at close): the compare's record is still written on that step, beside the step's replica
    observation, which is made when the lead's step ends (a limit the README states)."""
    torch.manual_seed(0)
    model = Net()
    session, sink = _session(model, world1, probe_every=3)
    first = torch.optim.SGD([*model.inp.parameters(), *model.blocks.parameters()], lr=0.05)
    second = torch.optim.SGD(model.out.parameters(), lr=0.05)
    data = torch.Generator().manual_seed(5)
    for _ in range(6):
        model(torch.randn(6, 4, generator=data)).pow(2).mean().backward()
        first.step()
        second.step()
        first.zero_grad()
        second.zero_grad()
    assert session._step_account.followers, "the second optimizer was not taken as one stepping after the lead: the test would not bite"
    session.close()
    written = {r["step"]: r for r in sink.records if "replica_probe" in r}
    assert sorted(written) == [2, 5], sorted(written)
    assert all("replica" in r and set(r["replica_probe"]["blocks"]) == {"blocks.0", "blocks.1"} for r in written.values())



def _buffers_reference(buffers: list[tuple[str, torch.Tensor]]) -> str:
    """The buffers' signature worked out here from its definition: the count, then for each buffer in name order its
    name's word and its own `fold64-v1` signature, mixed in by turn (SplitMix64's finaliser, as `fold64-v1` mixes)."""
    import hashlib

    m64 = (1 << 64) - 1

    def mix(z: int) -> int:
        z &= m64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
        return z ^ (z >> 31)

    h = mix(len(buffers))
    for name, tensor in sorted(buffers, key=lambda item: item[0]):
        word = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")
        h = mix(h ^ word)
        h = mix(h ^ (fold64_finish(int(fold64_sum(tensor)), dtype_name(tensor.dtype), list(tensor.shape)) & m64))
    return str(h - (1 << 64) if h >> 63 else h)


class Counted(nn.Module):
    """Adds 1 to a buffer at every forward: the probe's own forward included."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x


def test_the_buffers_are_signed_as_they_were_when_the_probe_forward_started(world1) -> None:
    """Every buffer, floating and integer (BatchNorm's running statistics and its `num_batches_tracked`), in one
    signature, read before the probe's forward: a buffer the forward changes is signed as it was."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), Counted(), nn.Linear(8, 2))
    session, sink = _session(model, world1, probe_every=3)
    seen = {}
    real = capture_mod.Session._probe

    def probe_and_reference(self):  # noqa: ANN001, ANN202
        seen[self._steps[-1]] = [(name, buffer.clone()) for name, buffer in model.named_buffers()]
        return real(self)

    capture_mod.Session._probe = probe_and_reference
    try:
        _train(model, 3)
    finally:
        capture_mod.Session._probe = real
    session.close()
    record = next(r for r in sink.records if "replica_probe" in r)
    names = [name for name, _ in seen[record["step"]]]
    assert names == ["1.running_mean", "1.running_var", "1.num_batches_tracked", "2.calls"]
    assert record["replica_probe"]["buffers"] == {"sig": _buffers_reference(seen[record["step"]]), "count": 4}
    assert int(model[2].calls) == 4  # three training forwards and the probe's, which the signature came before


def test_a_buffer_that_cannot_be_read_leaves_the_signature_unread(world1) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Linear(8, 2))
    model[1].register_buffer("odd", torch.empty(3, device="meta"))
    session, _ = _session(model, world1)
    got = session._probe()["replica_probe"]
    session.close()
    assert set(got["buffers"]) == {"not_read"} and "reading a buffer raised" in got["buffers"]["not_read"]
    assert set(got["blocks"]) == {"0", "1", "2"}  # the probe and its blocks are whole



class _MetaBlock(nn.Module):
    """A watched block whose output (the first item) is on `meta`, as an unmaterialized layer leaves it; the model
    goes on with the second item."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.linear(x).to("meta"), x


class _WithMetaBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(4, 8)
        self.blocks = nn.ModuleList([Block(), _MetaBlock()])
        self.out = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks[0](self.inp(x))
        _, x = self.blocks[1](x)
        return self.out(x)


def test_a_block_output_that_holds_no_values_is_listed_unread_and_the_others_are_signed(world1) -> None:
    """A watched block whose output is on `meta` is listed under `unread` with why, and every other block is signed:
    before, its histogram raised out of the probe's forward, and once that was passed, its sums on `meta` failed the
    host read of every block, so the whole probe was lost. It has no histogram."""
    torch.manual_seed(0)
    model = _WithMetaBlock()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session, _ = _session(model, world1)
        got = session._probe()
        session.close()
    assert not [str(w.message) for w in said if "probe failed" in str(w.message)]
    compare = got["replica_probe"]
    assert set(compare["blocks"]) == {"blocks.0"}
    assert compare["unread"] == {"blocks.1": "its output is on meta, which holds no values"}
    assert set(got["histograms"]) == {"blocks.0"}


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda: torch.ones(2, 2, device="meta"), "its output is on meta, which holds no values"),
        (lambda: torch.ones(2, 2).to_sparse(), "its output is a sparse_coo tensor, not a dense one"),
        (lambda: torch.ones(2, 2).to_sparse_csr(), "its output is a sparse_csr tensor, not a dense one"),
        (lambda: torch.nested.nested_tensor([torch.ones(2), torch.ones(3)]), "its output is a nested tensor"),
    ],
    ids=["meta", "sparse-coo", "sparse-csr", "nested"],
)
def test_a_block_output_the_compare_cannot_read_leaves_the_other_blocks_whole(make, why) -> None:
    from tensorquill import probe as probe_mod

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PyTorch's notes that sparse CSR and nested tensors are in beta
        bad = make()
    state = probe_mod.ProbeState()
    probe_mod._note_block(state, "good", torch.ones(2, 2))
    probe_mod._note_block(state, "bad", torch.ones(2, 2))  # called twice: the last call is the one kept
    probe_mod._note_block(state, "bad", bad)
    got = probe_mod._replica_probe_result(state, [torch.device("cpu")])
    assert set(got["blocks"]) == {"good"} and got["unread"] == {"bad": why}


@pytest.mark.parametrize("left_out", ["frozen", "replica_params"])
def test_the_record_says_how_many_parameters_the_observation_leaves_out(left_out, world1) -> None:
    torch.manual_seed(0)
    model = Net()
    options = {}
    if left_out == "frozen":
        model.inp.weight.requires_grad_(False)
    else:
        options["replica_params"] = lambda name, p: name.startswith("blocks")
    session, sink = _session(model, world1, **options)
    _train(model, 3)
    session.close()
    record = next(r for r in sink.records if "replica_probe" in r)
    expected = ({"count": 8, "not_observed": 1, "first_not_observed": ["inp.weight"]} if left_out == "frozen"
                else {"count": 8, "not_observed": 4, "first_not_observed": ["inp.weight", "inp.bias", "out.weight", "out.bias"]})
    assert record["replica_probe"]["parameters"] == expected
    assert len(record["replica"]["params"]) == 8 - expected["not_observed"]
