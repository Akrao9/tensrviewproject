"""The probe on a model sharded with FSDP2 in a job of one rank.

Across ranks the probe stays off (`test_fsdp_probe_guard.py`, `test_fsdp_check.py` and
`test_fsdp_sink_failure_check.py` hold that, unchanged): there a rank that skipped its probe or left it part-way would
leave its peers' collectives waiting. With one rank there is no peer, so on a model FSDP2 shards over a mesh of one
(a mesh of one, and a hybrid mesh of one by one) the probe runs. What decides, at `init`, with no collective and no
import: the model is sharded by FSDP2 alone (`capture_options._sharding`, which reads every module and parameter, so
any FSDP1 part keeps the probe off); the model's own mesh reads one rank (`capture_options._sharded_ranks`: the size
of each DTensor parameter's device mesh); and, where a default process group is initialised, its world size is one
(`capture_options._group_is_one_rank`). The environment is never read. FSDP1 keeps the probe off on one rank too, with
the words used across ranks.

Held here, each in a process group of one over Gloo on the CPU unless said:

- the probe runs, its histograms, attention numbers and head numbers equal those of the same model unsharded within
  a relative 1e-6 (the histograms' counts exactly), and the probe's kinds are checked; the head is read whole,
  whether it sits in the root unit or is a unit of its own, because FSDP2 has gathered its weight before the probe's
  hook reads it;
- after a probe that returned every unit sharded before it is sharded again, so the model holds its own sharded
  parameters, and the steps after it are bit for bit those of a run without the probe;
- a probe that raises inside a block is reported and training goes on as without the probe; the root unit keeps its
  gathered parameters until the next backward, as FSDP2 leaves any forward that raised (no call of FSDP2's public
  interface on PyTorch 2.7 shards it again without changing its settings or running the model's `state_dict`
  hooks), or until a `state_dict()`, whose FSDP2 hook shards it first; the scan of new parameters holds its
  judgement of them until then, so nothing is said of them, neither by the scan due on that step nor at a close
  right after it, while a parameter truly added is still named;
- a unit whose `reshard()` raises is named under the record's `reshard_failed` and said once, beside the probe's
  results or its own error, which it never replaces, and every unit after it is still tried;
- the mesh and the group decide: a process whose environment and process group say one rank, holding parameters on a
  mesh of two, keeps the probe off; in a job of two Gloo ranks, each rank's model sharded over its own one-rank slice of
  a two-by-one mesh runs it as every rank of a model sharded across ranks does, as the group reads two; a model on a mesh of one whose process group was destroyed
  before `init` keeps it on, and `init` starts no group; a model sharded after `init` is not seen;
- an FSDP1 part under an FSDP2 unit on a mesh of one keeps the probe off, with today's words, which name FSDP1;
- a unit the caller gathered before the probe is left gathered;
- the probe's streams, as on an unsharded model, and the writer and the heartbeat while a probe runs.

Every test runs twice (`reader_on`): with the blocks calling `scaled_dot_product_attention`, and with a kernel of their
own that an attention reader switches to it for the probe (`_attention_kernels.py`).

FSDP2 on the CPU needs PyTorch 2.7 or later, so those rows skip on 2.6; the FSDP1, FSDP1-part, mesh-of-two and two-rank
slice rows run no forward and run there (Python 3.11.18 and PyTorch 2.6.0 in a Linux container, Dec 16, 2026).
The probe on blocks compiled one by one is in `test_per_block_compile.py`, and both cases have their rows in
`test_capture_leaves_the_run_unchanged.py`.

Deliberate breaks, each taken out again (Dec 16, 2026, macOS, CPU, PyTorch 2.15.0, Python 3.12), each run on this
file; the first and third also on the two-rank guards, and the ones of no unit's reshard, of every unit sharded
again, of the training flags and of the fork also on `test_capture_leaves_the_run_unchanged.py`:

- the mesh's rank count ignored (the group still read): the mesh-of-two test here fails, 1 in all; the two-rank guards
  pass, as the group reads two there;
- the group ignored (the mesh still read): the two-rank slice test here fails, 1 in all;
- both ignored (every FSDP2 model taken as one rank): the two-rank FSDP2 guards fail (`test_fsdp_probe_guard.py`'s
  two fsdp2 rows, `test_fsdp_check.py`'s FSDP2 test and `test_fsdp_sink_failure_check.py`'s fsdp2 row) and so do
  the mesh-of-two and two-rank slice tests here: 6 in all;
- the probe left on wherever FSDP2 is found, beside FSDP1 or not: the FSDP1-part test fails;
- no unit's `reshard()` called after the probe: 7 here (the two rows of the training-after-a-probe test, the
  raised-probe unit test, the scan test, the two reshard-failure tests and the checkpoint test);
- every unit sharded again, also one the caller had gathered before the probe: the gathered-unit test fails;
- a unit taken only when every parameter it holds is sharded, as before Dec 16, 2026: both rows of the test of a root
  that also holds a parameter FSDP2 does not manage fail;
- each unit's `reshard()` called without its own guard: the two reshard-failure tests fail;
- the scan's hold on the gathered parameters taken out: the raised-probe unit test, the scan test and the
  reshard-failure test of a probe that returned fail;
- the training flags not put back after the probe: 4 rows here and the 4 probe rows of the run-unchanged set;
- the probe's fork of torch's stream taken out (`torch.random.fork_rng` in `run_probe`): the streams test here and
  the 4 probe rows of the run-unchanged set.
"""

from __future__ import annotations

import json
import random
import sys
from datetime import timedelta
import threading
import time
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tensorquill
from tensorquill.evidence import ATTN_KINDS, detect_attention_anomalies

from _attention_kernels import KernelReader, OwnKernel, SdpaKernel

WIDTH, VOCAB, HEADS, STEPS, PROBE_EVERY = 16, 32, 2, 4, 2
SAID = "the probe is off"


def _version() -> tuple[int, int]:
    return tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])  # type: ignore[return-value]


needs_cpu_fsdp2 = pytest.mark.skipif(_version() < (2, 7), reason="FSDP2 on the CPU needs PyTorch 2.7 or later")


@pytest.fixture
def one_rank():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group yet")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


KERNEL = [SdpaKernel]
"""The kernel each block's attention goes through: PyTorch's call, or, with the attention reader on (`reader_on`),
`OwnKernel`, which never calls it, switched to PyTorch's call for the probe by `KernelReader`."""


@pytest.fixture(autouse=True, params=["sdpa", "reader"])
def reader_on(request, monkeypatch):
    """Every test of this file twice: with the blocks calling PyTorch's call, and with a kernel of their own and an
    attention reader given to every `init` that has `probe=`. The two-rank slice test starts processes of its own,
    whose blocks call PyTorch's call either way."""
    if request.param == "reader":
        monkeypatch.setattr(sys.modules[__name__], "KERNEL", [OwnKernel])
        init = tensorquill.init

        def with_reader(model, **options):
            if options.get("probe") is not None:
                options.setdefault("attention_readers", [KernelReader()])
            return init(model, **options)

        monkeypatch.setattr(tensorquill, "init", with_reader)
    return request.param


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.kernel = KERNEL[0]()

    fail = False
    noisy = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fail:
            raise RuntimeError("planted inside the block")
        if self.noisy:
            x = x + torch.rand_like(x)
        batch, tokens, _ = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        y = self.kernel(q, k, v)
        return x + self.out(y.transpose(1, 2).reshape(batch, tokens, WIDTH))


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.blocks = nn.ModuleList(Attention() for _ in range(2))
        self.lm_head = nn.Linear(WIDTH, VOCAB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(x)


def _mesh(shape: str):
    from torch.distributed.device_mesh import init_device_mesh

    if shape == "one":
        return init_device_mesh("cpu", (1,))
    return init_device_mesh("cpu", (1, 1), mesh_dim_names=("replicate", "shard"))


def _shard(model: Model, shape: str, head: str = "root") -> Model:
    """FSDP2 on a mesh of one (`one`) or a hybrid mesh of one by one (`hybrid`), a unit per block and the root;
    with `head="own"` the head is a unit of its own too."""
    from torch.distributed.fsdp import fully_shard

    mesh = _mesh(shape)
    for block in model.blocks:
        fully_shard(block, mesh=mesh)
    if head == "own":
        fully_shard(model.lm_head, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _local(tensor: torch.Tensor) -> torch.Tensor:
    local = getattr(tensor, "to_local", None)
    return (local() if callable(local) else tensor).detach().clone()


PROBE = torch.randint(0, VOCAB, (2, 8), generator=torch.Generator().manual_seed(1))


def _train(model: nn.Module, *, probe=PROBE, steps: int = STEPS, **init):
    """Train `model` from one seed for `steps` steps under capture, with `probe=` every `PROBE_EVERY` steps
    unless `probe` is None. Returns the records, what `init` said, each step's gradients and the final
    parameters, all as local tensors."""
    options = dict(sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None, stack_seconds=None,
                   probe_head="lm_head")
    if probe is not None:
        options.update(probe=probe, probe_every=PROBE_EVERY)
    options.update(init)
    held = dict(model.named_parameters())
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, **options)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        grads: list[dict[str, torch.Tensor]] = []
        optimizer.register_step_pre_hook(
            lambda *_: grads.append({name: _local(p.grad) for name, p in model.named_parameters()}))
        data = torch.Generator().manual_seed(2)
        for _ in range(steps):
            optimizer.zero_grad()
            ids = torch.randint(0, VOCAB, (2, 8), generator=data)
            F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
            optimizer.step()
        records = getattr(session._sink, "records", None)
        session.close()
    own = all(p is held[name] for name, p in model.named_parameters())
    params = {name: _local(p) for name, p in model.named_parameters()}
    return {"records": records, "said": [str(w.message) for w in said], "grads": grads, "params": params,
            "own_parameters": own, "training": all(m.training for m in model.modules())}


def _model() -> Model:
    torch.manual_seed(0)
    return Model()


@needs_cpu_fsdp2
@pytest.mark.parametrize("head", ["root", "own"])
@pytest.mark.parametrize("shape", ["one", "hybrid"])
def test_on_one_rank_the_probe_runs_on_a_sharded_model_and_reads_as_the_unsharded_model(one_rank, shape, head):
    plain = _train(_model())
    sharded = _train(_shard(_model(), shape, head))
    assert not any(SAID in line for line in sharded["said"]), sharded["said"]
    probes = [(r["step"], r["probe"]) for r in sharded["records"] if "probe" in r]
    assert [step for step, _ in probes] == list(range(PROBE_EVERY - 1, STEPS, PROBE_EVERY)), probes
    reference = [r["probe"] for r in plain["records"] if "probe" in r]
    for (_, got), want in zip(probes, reference):
        assert "error" not in got and "not_run" not in got, got
        assert set(got["histograms"]) == set(want["histograms"]) == {"blocks.0", "blocks.1"}
        for name, hist in want["histograms"].items():
            assert got["histograms"][name]["counts"] == hist["counts"], name
            assert got["histograms"][name]["lo"] == pytest.approx(hist["lo"], rel=1e-6, abs=1e-6)
            assert got["histograms"][name]["hi"] == pytest.approx(hist["hi"], rel=1e-6, abs=1e-6)
        assert set(got["attention"]) == set(want["attention"]) == {"blocks.0", "blocks.1"}
        for name, att in want["attention"].items():
            assert got["attention"][name]["entropy"] == pytest.approx(att["entropy"], rel=1e-6, abs=1e-6)
            assert got["attention"][name]["max_logit"] == pytest.approx(att["max_logit"], rel=1e-6, abs=1e-6)
        assert "not_read" not in got["head"], got["head"]
        for key in ("norm", "mean", "log_z", "gap"):
            assert got["head"][key] == pytest.approx(want["head"][key], rel=1e-6, abs=1e-6), key
    not_checked: list[dict] = []
    detect_attention_anomalies(sharded["records"], not_checked=not_checked)
    assert not_checked == []


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> list[str]:
    return [name for name in b if not torch.equal(a[name], b[name])]


@needs_cpu_fsdp2
@pytest.mark.parametrize("shape", ["one", "hybrid"])
def test_after_a_probe_on_a_sharded_model_training_goes_on_as_without_the_probe(one_rank, shape):
    """The probe's forward is FSDP2's too: it gathers each unit's parameters, and FSDP2 leaves the root unit's
    gathered after a forward, expecting a backward. After the probe every unit is sharded again, so the model holds
    its own sharded parameters as a step without a probe leaves them, and the next steps' gradients and the
    parameters at the end are bit for bit those of a run without the probe."""
    without = _train(_shard(_model(), shape), probe=None)
    probed = _train(_shard(_model(), shape))
    assert [r["step"] for r in probed["records"] if "histograms" in r.get("probe", {})] == [1, 3]
    assert len(probed["grads"]) == len(without["grads"]) == STEPS
    for step, (got, want) in enumerate(zip(probed["grads"], without["grads"])):
        assert _same(got, want) == [], step
    assert _same(probed["params"], without["params"]) == []
    assert probed["own_parameters"] and without["own_parameters"]
    assert probed["training"]
    assert probed["said"] == without["said"] == []


def _raising_probe(model: nn.Module) -> torch.Tensor:
    """A probe that raises inside the second block's forward, after FSDP2 has gathered that block's parameters."""
    block = model.blocks[1]
    block.fail = True
    try:
        return model(PROBE)
    finally:
        block.fail = False


@needs_cpu_fsdp2
def test_a_probe_that_raises_inside_a_sharded_model_is_reported_and_training_goes_on(one_rank):
    """The probe's error is on its step's record and said once a probe, training goes on, the model is in training
    mode again, and the steps after it are bit for bit those of a run without the probe. The unit the forward raised
    in is sharded again; the root unit keeps its gathered parameters until the next backward (or a `state_dict()`),
    as FSDP2 leaves any forward that raised (its own state still reads as inside a forward, and its `reshard()`
    then keeps them)."""
    without = _train(_shard(_model(), "one"), probe=None, steps=STEPS + 1)
    failed = _train(_shard(_model(), "one"), probe=_raising_probe, steps=STEPS + 1)
    probes = [(r["step"], r["probe"]) for r in failed["records"] if "probe" in r]
    assert probes == [(1, {"error": "RuntimeError: planted inside the block"}),
                      (3, {"error": "RuntimeError: planted inside the block"})]
    assert failed["said"] == ["TensorQuill probe failed and was skipped: RuntimeError('planted inside the block')"] * 2
    assert failed["own_parameters"] and failed["training"]
    for step, (got, want) in enumerate(zip(failed["grads"], without["grads"])):
        assert _same(got, want) == [], step
    assert _same(failed["params"], without["params"]) == []


@needs_cpu_fsdp2
def test_right_after_a_probe_that_raised_the_unit_it_raised_in_is_sharded_again(one_rank):
    model = _shard(_model(), "one")
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               stack_seconds=None, probe=_raising_probe, probe_every=1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = session._probe()
        assert result == {"error": "RuntimeError: planted inside the block"}
        kinds = {name: type(p).__name__ for name, p in model.named_parameters()}
        assert {name for name, kind in kinds.items() if kind != "DTensor"} == {
            "embed.weight", "lm_head.weight", "lm_head.bias"}
        assert all(module.training for module in model.modules())
    finally:
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            session.close()
    # Closed right after the raised probe, with no backward between: the root's gathered parameters are held from the
    # scan of new parameters, and nothing is said of them.
    assert [str(w.message) for w in said] == []


NEW = "TensorQuill is not recording the parameter"


@needs_cpu_fsdp2
def test_the_scan_due_on_the_step_a_probe_raised_holds_the_gathered_root_and_still_names_what_is_new(one_rank):
    """With `every=50` and `probe_every=50` the probe at step 49 raises and the scan of new parameters runs in the
    flush right after it, while the root unit still holds its gathered parameters and backwards are still to come.
    The scan holds its judgement of those until they read sharded again, so nothing is said of them, then or at
    close; a parameter added under another unit before the probe is still named at that scan, and one added under the
    root after it is named at close, when the root reads sharded again."""
    model = _shard(_model(), "one")
    gathered: list[str] = []
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=50, heartbeat_seconds=None,
                                   stack_seconds=None, probe=_raising_probe, probe_every=50, probe_head="lm_head")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        data = torch.Generator().manual_seed(2)
        for step in range(52):
            if step == 10:
                model.blocks[0].extra = nn.Parameter(torch.zeros(3))
            if step == 50:
                model.extra = nn.Parameter(torch.zeros(3))
            optimizer.zero_grad()
            ids = torch.randint(0, VOCAB, (2, 8), generator=data)
            F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
            optimizer.step()
            if step == 49:
                gathered = sorted(n for n, p in model.named_parameters() if type(p).__name__ != "DTensor")
                at_the_scan = [str(w.message) for w in said]
        records = session._sink.records
        session.close()
    assert [(r["step"], r["probe"]) for r in records if "probe" in r] == [
        (49, {"error": "RuntimeError: planted inside the block"})]
    assert gathered == ["blocks.0.extra", "embed.weight", "lm_head.bias", "lm_head.weight"]
    named = [line for line in (str(w.message) for w in said) if line.startswith(NEW)]
    assert [line for line in at_the_scan if line.startswith(NEW)] == named[:1]
    assert [line.split(":")[0] for line in named] == [f"{NEW} 'blocks.0.extra'", f"{NEW} 'extra'"]


@needs_cpu_fsdp2
@pytest.mark.parametrize("raises", [False, True])
def test_a_root_that_also_holds_a_parameter_fsdp2_does_not_manage_is_held_as_any_root(one_rank, raises):
    """A root unit holding a plain parameter that FSDP2 does not manage (registered after `fully_shard`, before
    `init`) is sharded again after a probe that returned, as any root, and after one that raised its gathered
    parameters are held from the scan of new parameters; that parameter is recorded from `init` and never named."""
    model = _shard(_model(), "one")
    model.scale = nn.Parameter(torch.ones(1))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                                   stack_seconds=None, probe=_raising_probe if raises else PROBE, probe_every=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        data = torch.Generator().manual_seed(2)
        for step in range(2):
            optimizer.zero_grad()
            ids = torch.randint(0, VOCAB, (2, 8), generator=data)
            F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
            optimizer.step()
            if step == 0:
                gathered = sorted(n for n, p in model.named_parameters() if type(p).__name__ != "DTensor")
        session.close()
    assert gathered == (["embed.weight", "lm_head.bias", "lm_head.weight", "scale"] if raises else ["scale"])
    assert not any(str(w.message).startswith(NEW) for w in said), [str(w.message) for w in said]


def _reshard_raises(unit: nn.Module) -> None:
    def reshard() -> None:
        raise RuntimeError("planted in reshard")

    unit.reshard = reshard


def _tried(unit: nn.Module, calls: list[str], name: str) -> None:
    reshard = unit.reshard

    def tried() -> None:
        calls.append(name)
        reshard()

    unit.reshard = tried


@needs_cpu_fsdp2
def test_a_reshard_that_raises_after_a_probe_that_returned_keeps_its_results_and_is_on_the_record(one_rank):
    """The root unit's `reshard()` raises after a probe that returned: the probe's results stay on the record, the
    failure is beside them under `reshard_failed` (the unit's module name, the root as `(root)`, with the error) and
    said once, every unit after it is still tried, and the root's gathered parameters are held from the scan of new
    parameters, so closing then says nothing of them."""
    model = _shard(_model(), "one")
    calls: list[str] = []
    _reshard_raises(model)
    _tried(model.blocks[1], calls, "blocks.1")
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               stack_seconds=None, probe=PROBE, probe_every=1, probe_head="lm_head")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            result = session._probe()
        finally:
            session.close()
    assert set(result["histograms"]) == {"blocks.0", "blocks.1"} and "error" not in result, result
    assert result["reshard_failed"] == {"(root)": "RuntimeError: planted in reshard"}
    assert calls == ["blocks.1"]
    assert [str(w.message) for w in said] == [
        "TensorQuill could not shard again after the probe the FSDP2 unit (root) (RuntimeError: planted in reshard):"
        " it holds its gathered parameters until FSDP2 shards it again."]


@needs_cpu_fsdp2
def test_a_reshard_that_raises_after_a_probe_that_raised_leaves_the_probes_error_on_the_record(one_rank):
    model = _shard(_model(), "one")
    _reshard_raises(model.blocks[1])
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               stack_seconds=None, probe=_raising_probe, probe_every=1)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        try:
            result = session._probe()
        finally:
            session.close()
    assert result == {"error": "RuntimeError: planted inside the block",
                      "reshard_failed": {"blocks.1": "RuntimeError: planted in reshard"}}


@needs_cpu_fsdp2
def test_a_checkpoint_or_a_state_dict_on_the_step_a_probe_raised(one_rank):
    """What a TensorQuill checkpoint call and a `state_dict()` see on the step a probe raised, with the root unit
    still gathered. `session.checkpoint` reads only the dict it is given, and at a load compares it by name and shape
    with the modules' own parameter tables, where the root's gathered parameters have the names and the shapes of the
    sharded ones on a mesh of one: all 11 match. A `state_dict()` runs FSDP2's state-dict hook, which shards the root
    again first, so the dict holds the sharded parameters (a save made from it records what a save on any other step
    records) and the model reads sharded from then on, with nothing left for the scan of new parameters to hold."""
    model = _shard(_model(), "one")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                                   stack_seconds=None, probe=_raising_probe, probe_every=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        data = torch.Generator().manual_seed(2)
        saved = {"model": model.state_dict()}
        for step in range(3):
            optimizer.zero_grad()
            ids = torch.randint(0, VOCAB, (2, 8), generator=data)
            F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
            optimizer.step()
            if step == 1:
                gathered = sorted(n for n, p in model.named_parameters() if type(p).__name__ != "DTensor")
                session.checkpoint(saved, event="load", model_state=saved["model"])
                state = model.state_dict()
                kinds = {name: type(p).__name__ for name, p in model.named_parameters()}
        records = session._sink.records
        session.close()
    assert gathered == ["embed.weight", "lm_head.bias", "lm_head.weight"]
    loaded = [r["checkpoint"]["load"]["tensors"] for r in records if "load" in r.get("checkpoint", {})]
    assert [(t["state"], t["model"], t["matched"]) for t in loaded] == [("compared", 11, 11)]
    assert {type(value).__name__ for value in state.values()} == {"DTensor"}
    assert set(kinds.values()) == {"DTensor"}
    assert not any(str(w.message).startswith(NEW) for w in said)

def _probe_said(model: nn.Module, **init) -> tuple[list[str], list[dict]]:
    """What `init` says and the probes recorded over `STEPS` steps of `model` with `probe=` set."""
    run = _train(model, **init)
    return [line for line in run["said"] if SAID in line], [r["probe"] for r in run["records"] if "probe" in r]


def test_fsdp1_on_one_rank_keeps_the_probe_off_with_todays_words(one_rank):
    """FSDP1 is not part of this change: its flattened parameters hold no DTensor and no mesh to count ranks from,
    so on one rank as on several the probe is off, said once with the words used across ranks."""
    from torch.distributed.fsdp import FullyShardedDataParallel

    model = FullyShardedDataParallel(_model(), device_id=torch.device("cpu"), use_orig_params=True)
    said, probes = _probe_said(model, probe_head=None)
    assert len(said) == 1 and "FSDP1" in said[0], said
    assert probes == [{"not_run": "the model is sharded across ranks (FSDP1, FullyShardedDataParallel), so a probe's"
                                  " forward would be a collective that every rank must enter"}]


def test_a_model_whose_mesh_lists_two_ranks_keeps_the_probe_off_in_a_process_that_reports_one(one_rank, monkeypatch):
    """The rank count is the model's mesh's, not the process group's or the environment's: a process whose
    environment and default group say one rank (a wrong environment), holding parameters on a mesh of two, keeps
    the probe off. The mesh is made without its process groups and the DTensors without a check, so nothing here
    talks to a second rank, which does not exist."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    monkeypatch.setenv("WORLD_SIZE", "1")
    assert dist.get_world_size() == 1
    mesh = DeviceMesh("cpu", torch.arange(2), _init_backend=False)
    model = nn.Linear(4, 4)
    model.weight = nn.Parameter(DTensor.from_local(model.weight.detach()[:2].clone(), mesh, [Shard(0)],
                                                   run_check=False))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, stack_seconds=None,
                                   probe=lambda m: pytest.fail("the probe was entered"))
    session.close()
    lines = [str(w.message) for w in said if SAID in str(w.message)]
    assert len(lines) == 1 and "(FSDP2, sharded DTensor parameters)" in lines[0], lines


def _off_words(model: nn.Module) -> list[str]:
    """What `init` says of the probe on `model`, with a probe that fails the test if it is entered."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, stack_seconds=None,
                                   probe=lambda m: pytest.fail("the probe was entered"))
    session.close()
    return [str(w.message) for w in said if SAID in str(w.message)]


def test_an_fsdp1_part_under_an_fsdp2_unit_on_a_mesh_of_one_keeps_the_probe_off(one_rank):
    """The decision is made from the kinds of sharding found anywhere in the model, not from the first module found:
    a model FSDP2 shards over a mesh of one whose first block FSDP1 wraps keeps the probe off, said once with today's
    words, which name FSDP1. No forward is run, so this runs on PyTorch 2.6 too."""
    from torch.distributed.fsdp import FullyShardedDataParallel, fully_shard

    model = _model()
    model.blocks[0] = FullyShardedDataParallel(model.blocks[0], device_id=torch.device("cpu"), use_orig_params=True)
    fully_shard(model, mesh=_mesh("one"))
    assert _off_words(model) == [
        "TensorQuill: the probe is off for this session: the model is sharded across ranks (FSDP1,"
        " FullyShardedDataParallel), so a probe's forward would be a collective that every rank must enter. A rank"
        " that skipped it or left it part-way would leave the ranks' collectives mismatched. Everything else is"
        " captured as usual; the record of the first step says so under `probe`, and the checks that read the probe"
        " are reported as unavailable."]


def _one_rank_slice(out: str) -> None:
    """One of two Gloo ranks: its model FSDP2 shards over the one-rank `shard` slice of a two-by-one mesh, so the
    model's mesh reads one rank while the job has two. Writes what `init` said of the probe."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        mesh = init_device_mesh("cpu", (2, 1), mesh_dim_names=("replicate", "shard"))
        model = _model()
        fully_shard(model, mesh=mesh["shard"])
        sizes = {p.device_mesh.size() for p in model.parameters()}
        said = _off_words(model)
        with open(f"{out}/{dist.get_rank()}.json", "w") as handle:
            json.dump({"mesh_sizes": sorted(sizes), "said": said}, handle)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _slice_entry(index: int, out: str) -> None:
    import os

    os.environ["RANK"] = str(index)
    _one_rank_slice(out)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_in_a_job_of_two_ranks_a_model_on_a_one_rank_slice_of_the_mesh_runs_the_probe_as_every_rank_does(
    tmp_path, monkeypatch
):
    """Two Gloo ranks, each holding a model FSDP2 shards over its own one-rank slice of a two-by-one mesh: the
    model's mesh reads one rank, and the default process group's world size, read where one is initialised (no
    collective, no import), reads two, so the probe is the one every rank runs at the same steps, and with the same
    options on both ranks nothing is said. No forward is run, so this runs on PyTorch 2.6 too."""
    import os
    import sys

    import torch.multiprocessing as mp

    from _ports import free_port

    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    for name, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", str(free_port())), ("WORLD_SIZE", "2")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("RANK", raising=False)
    mp.start_processes(_slice_entry, args=(str(tmp_path),), nprocs=2, start_method="spawn")
    for rank in (0, 1):
        found = json.loads((tmp_path / f"{rank}.json").read_text())
        assert found["mesh_sizes"] == [1], found
        assert found["said"] == [], found


@needs_cpu_fsdp2
def test_a_model_sharded_after_init_is_not_seen(one_rank):
    """Asked at `init` alone, as before: a model sharded after it keeps the probe `init` decided on, here on."""
    model = _model()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                                   stack_seconds=None, probe=PROBE, probe_every=1)
        try:
            _shard(model, "one")
            result = session._probe()
        finally:
            session.close()
    assert set(result["histograms"]) == {"blocks.0", "blocks.1"} and "error" not in result, result
    assert not any(SAID in str(w.message) for w in said)


def _numpy():
    try:  # the core SDK does not need NumPy, and CI's CPU jobs do not install it
        import numpy
    except ImportError:
        return None
    return numpy


def _streams():
    numpy = _numpy()
    return torch.get_rng_state(), random.getstate(), numpy.random.get_state() if numpy else None


def _same_streams(a, b) -> bool:
    return (torch.equal(a[0], b[0]) and a[1] == b[1]
            and (a[2] is None or (a[2][0] == b[2][0] and (a[2][1] == b[2][1]).all() and a[2][2:] == b[2][2:])))


def _drawing_probe(model: nn.Module) -> torch.Tensor:
    """Draws from torch's, Python's and NumPy's global streams, then runs the forward, whose blocks draw too."""
    numpy = _numpy()
    torch.rand(5)
    random.random()
    if numpy:
        numpy.random.rand(3)
    return model(PROBE)


@needs_cpu_fsdp2
def test_the_probes_streams_on_a_sharded_model_of_one_rank(one_rank):
    """As on a model that is not sharded (`test_probe.py`, `test_probe_and_loader_leave_training_alone.py` and the
    seeded tests of `test_replica_probe_capture.py`): the draws the probe makes, its callable's and its forward's,
    leave torch's, Python's and NumPy's streams as they were, and with the activation compare on its forward draws
    the same numbers from any state of the training streams."""
    import torch.distributed as dist

    signatures = []
    for seed in (1, 2):
        model = _shard(_model(), "one")
        for block in model.blocks:
            block.noisy = True
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                                   stack_seconds=None, probe=_drawing_probe, probe_every=1,
                                   replica_group=dist.group.WORLD, replica_probe=True)
        try:
            ids = torch.randint(0, VOCAB, (2, 8), generator=torch.Generator().manual_seed(3))
            F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
            torch.manual_seed(seed)
            random.seed(seed)
            if _numpy():
                _numpy().random.seed(seed)
            before = _streams()
            result = session._probe()
            assert _same_streams(_streams(), before)
            assert "error" not in result and set(result["histograms"]) == {"blocks.0", "blocks.1"}, result
            compared = result["replica_probe"]
            assert compared["unread"] == {} and set(compared["blocks"]) == {"blocks.0", "blocks.1"}, compared
            signatures.append({name: block["sig"] for name, block in compared["blocks"].items()})
        finally:
            session.close()
    assert signatures[0] == signatures[1]


@needs_cpu_fsdp2
def test_the_writer_writes_while_a_probe_runs_on_a_sharded_model(one_rank):
    """The writer thread hands the sink the records queued before the probe while the probe runs: here the sink
    holds its first write until the probe has started, and the probe waits for that write."""
    go, wrote = threading.Event(), threading.Event()
    seen: list[bool] = []

    class Sink:
        def __init__(self) -> None:
            self.records: list[dict] = []

        def write(self, records: list[dict]) -> None:
            go.wait(10)
            self.records.extend(records)
            wrote.set()

        def close(self) -> None:
            pass

    def probe(model: nn.Module) -> torch.Tensor:
        if not seen:
            go.set()
            seen.append(wrote.wait(10))
        return model(PROBE)

    run = _train(_shard(_model(), "one"), probe=probe, sink=Sink())
    assert seen == [True]
    assert [r["step"] for r in run["records"]] == list(range(STEPS))
    assert [r["step"] for r in run["records"] if "histograms" in r.get("probe", {})] == [1, 3]


@needs_cpu_fsdp2
def test_the_heartbeat_goes_on_during_a_long_probe_with_the_probed_step_counted(one_rank, tmp_path):
    """During a probe on a sharded model of one rank the beat file is still written every interval, in the training
    phase, and its work counter already counts the step the probe belongs to: the step is committed before its probe
    runs, so the time the probe takes is time after that step, not a step that has not ended. A server reads the
    pause between steps as it reads any (`server/src/watchdog.rs`): a probe longer than a rank's stall threshold
    would read as a stall there, on any model, as before this change."""
    beats: list[dict] = []
    path = tmp_path / "records.jsonl"
    beat = path.with_name("records.beat.json")

    def probe(model: nn.Module) -> torch.Tensor:
        if not beats:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and len({b["beat"] for b in beats}) < 3:
                try:
                    beats.append(json.loads(beat.read_text()))
                except (OSError, ValueError):
                    pass
                time.sleep(0.02)
        return model(PROBE)

    _train(_shard(_model(), "one"), probe=probe, sink=tensorquill.JsonlSink(path), heartbeat_seconds=0.05)
    written = [b for b in beats if b["beat"] > beats[0]["beat"]]  # the first read may be of a beat from before
    assert len({b["beat"] for b in written}) >= 2, beats
    assert {b["phase"] for b in written} == {"train"}
    assert {b["work"] for b in written} == {PROBE_EVERY}


@needs_cpu_fsdp2
def test_a_unit_gathered_before_the_probe_is_left_gathered(one_rank):
    """Only the units sharded before the probe are sharded again after it: the root unit, which the caller gathered
    and which FSDP2 does not shard after a forward, stays gathered. (A unit inside it FSDP2 shards again after its
    own forward, gathered before or not.)"""
    model = _shard(_model(), "one")
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                               stack_seconds=None, probe=PROBE, probe_every=1)
    try:
        ids = torch.randint(0, VOCAB, (2, 8), generator=torch.Generator().manual_seed(3))
        F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
        model.unshard()
        result = session._probe()
        kinds = {name: type(p).__name__ for name, p in model.named_parameters()}
        assert "error" not in result, result
        assert {name for name, kind in kinds.items() if kind != "DTensor"} == {
            "embed.weight", "lm_head.weight", "lm_head.bias"}
        model.reshard()
    finally:
        session.close()


@needs_cpu_fsdp2
def test_with_no_process_group_left_the_mesh_still_decides(one_rank):
    """A model sharded on a mesh of one whose process group was destroyed before `init`: the mesh still reads one
    rank, the probe runs (FSDP2 on a mesh of one gathers nothing from another rank), and `init` starts no group."""
    import torch.distributed as dist

    model = _shard(_model(), "one")
    ids = torch.randint(0, VOCAB, (2, 8), generator=torch.Generator().manual_seed(3))
    F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
    dist.destroy_process_group()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None,
                                   stack_seconds=None, probe=PROBE, probe_every=1)
        try:
            assert not dist.is_initialized()
            result = session._probe()
        finally:
            session.close()
    assert not dist.is_initialized()
    assert not any(SAID in str(w.message) for w in said)
    assert set(result["histograms"]) == {"blocks.0", "blocks.1"} and "error" not in result, result
