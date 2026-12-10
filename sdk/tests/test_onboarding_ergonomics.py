"""Tests for the six first-session onboarding improvements:
1. `routers="auto"` keeps router-only capture when it finds no router (records refusal, warns with
   class name and that a hand-written map is required, starts no activation/grad/weight checks).
2. Hugging Face and Lightning `TensorQuillCallback()` enable `routers="auto"` automatically for
   exact registered MoE classes unless `routers=` was passed, leaving unregistered classes untouched.
3. `TENSORQUILL_CAPTURE` (`routers`/`full`) and `TENSORQUILL_DIR` configure mode and output folder
   from the job script when the matching argument is left unset.
4. `RUN_ON_YOUR_JOB.md` opens section 4 with the three recipes and section 5 with the CLI + UI page
   commands (with Rerun as an optional extra).
5. `session.record_step(...)` keeps `record_grad_norm` / `log` / `step(skipped=...)` in one place
   for Megatron-LM and DeepSpeed, and the 10-unseen-steps warning names it.
6. The closing line on stderr includes `python -m tensorquill serve --records <folder> --ui`.
"""

from __future__ import annotations

import shlex
import types
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture, environment


def _named(cls: type, qualified: str) -> type:
    module, _, name = qualified.rpartition(".")
    cls.__module__, cls.__qualname__, cls.__name__ = module, name, name
    return cls


class _TinyMixtralRouter(nn.Module):
    def __init__(self, hidden: int = 8, experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_experts = experts
        self.weight = nn.Parameter(torch.randn(experts, hidden))

    def forward(self, x: torch.Tensor):
        logits = nn.functional.linear(x.reshape(-1, x.shape[-1]), self.weight)
        weights, indices = torch.topk(torch.softmax(logits.float(), dim=-1), self.top_k, dim=-1)
        return logits, weights, indices


_named(_TinyMixtralRouter, "transformers.models.mixtral.modeling_mixtral.MixtralTopKRouter")


def _make_registered_mixtral() -> nn.Module:
    class _Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _TinyMixtralRouter()
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, w, idx = self.gate(x)
            return x + self.proj(x) * (w.sum(-1, keepdim=True).reshape(*x.shape[:-1], 1) + idx.float().mean() * 0.0)

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _Mlp()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x)

    class _Base(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Layer(), _Layer()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(num_local_experts=4, num_experts_per_tok=2, num_hidden_layers=2)
            self.model = _Base()
            self.head = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.model(x)).pow(2).mean()

    _named(_Model, "transformers.models.mixtral.modeling_mixtral.MixtralForCausalLM")
    torch.manual_seed(0)
    return _Model()


# --- 1. routers="auto" stays cheap when nothing matches ---------------------------------------


def test_auto_refused_registered_layout_keeps_router_only_and_warns_with_class_name():
    model = _make_registered_mixtral()
    # Break the layout so none of the registered routers fit.
    del model.model.layers[0].mlp.gate
    del model.model.layers[1].mlp.gate
    model.model.layers[0].mlp.gate = nn.Identity()
    model.model.layers[1].mlp.gate = nn.Identity()

    sink = tensorquill.MemorySink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="unfit", sink=sink, routers="auto", every=1)
        try:
            assert session.layer_names == []
            assert session.grad_every == 0
            assert session.weight_every == 0
        finally:
            session.close()
    msgs = [str(w.message) for w in caught]
    assert any("MixtralForCausalLM" in m and "router-only" in m and "hand-written routers= map is required" in m for m in msgs)


# --- 2. Callbacks turn on routers="auto" for exact registered MoE classes ---------------------


def test_hf_callback_enables_auto_routers_only_for_registered_classes():
    pytest.importorskip("transformers")
    from tensorquill.huggingface import TensorQuillCallback

    state = types.SimpleNamespace(global_step=0)
    args = types.SimpleNamespace(eval_on_start=False)
    control = types.SimpleNamespace()

    # Registered Mixtral class -> callback passes routers="auto" automatically (router-only mode).
    mixtral = _make_registered_mixtral()
    cb_moe = TensorQuillCallback(sink=tensorquill.MemorySink(), run_id="hf-moe", every=1,
                                 heartbeat_seconds=None, stack_seconds=None)
    cb_moe.on_train_begin(args, state, control, model=mixtral)
    try:
        assert cb_moe.session is not None
        assert set(cb_moe.session._routers) == {"model.layers.0.mlp.gate", "model.layers.1.mlp.gate"}
        assert cb_moe.session.layer_names == []
        assert cb_moe.session.grad_every == 0
    finally:
        cb_moe.close()

    # Explicit routers=None overrides callback auto-enable.
    cb_explicit = TensorQuillCallback(routers=None, sink=tensorquill.MemorySink(), run_id="hf-explicit", every=1,
                                      heartbeat_seconds=None, stack_seconds=None)
    cb_explicit.on_train_begin(args, state, control, model=mixtral)
    try:
        assert cb_explicit.session is not None
        assert cb_explicit.session._routers == {}
        assert cb_explicit.session.grad_every == 1
    finally:
        cb_explicit.close()

    # Unregistered dense model stays as it was (full capture, no moe_refused).
    dense = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 1))
    cb_dense = TensorQuillCallback(sink=tensorquill.MemorySink(), run_id="hf-dense", every=1,
                                   heartbeat_seconds=None, stack_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cb_dense.on_train_begin(args, state, control, model=dense)
        try:
            assert cb_dense.session is not None
            assert cb_dense.session._routers == {}
            assert cb_dense.session.grad_every == 1
            assert cb_dense.session.layer_names != []
        finally:
            cb_dense.close()
    assert not any("router registry" in str(w.message) for w in caught)


def test_lightning_callback_enables_auto_routers_for_real_lightning_module_wrapping_registered_model(tmp_path):
    """Real `L.Trainer` + `L.LightningModule` subclass storing a registered transformers MoE model
    on `self.model`: `TensorQuillCallback()` must locate `self.model`, turn on `routers="auto"`
    in cheap router-only mode, count every step, and record every router's expert counts."""
    L = pytest.importorskip("lightning.pytorch")
    from tensorquill.lightning import TensorQuillCallback

    class _LitMixtral(L.LightningModule):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.model = inner

        def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
            return self.model(batch)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    loader = torch.utils.data.DataLoader(torch.randn(6, 3, 8), batch_size=2)  # 3 steps, 2*3=6 tokens/step

    # 1. Default TensorQuillCallback() on a real LightningModule wrapping MixtralForCausalLM.
    sink = tensorquill.MemorySink()
    cb = TensorQuillCallback(sink=sink, run_id="pl-lit-moe", every=1, heartbeat_seconds=None, stack_seconds=None)
    lit = _LitMixtral(_make_registered_mixtral())
    L.Trainer(
        max_epochs=1, accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=str(tmp_path),
        callbacks=[cb],
    ).fit(lit, train_dataloaders=loader)

    records = [r for r in sink.records if "step" in r]
    assert len(records) == 3
    for rec in records:
        assert set(rec["moe"]) == {"model.layers.0.mlp.gate", "model.layers.1.mlp.gate"}
        assert all(sum(counts) == 2 * 3 * 2 for counts in rec["moe"].values())
        assert "moe_refused" not in rec
        assert not rec.get("layers") and not rec.get("grad_norms")
        assert "train/loss" in rec["scalars"]

    # 2. Explicit routers="auto" on a LightningModule also resolves to `self.model` and counts experts.
    sink_auto = tensorquill.MemorySink()
    cb_auto = TensorQuillCallback(routers="auto", sink=sink_auto, run_id="pl-lit-auto", every=1,
                                  heartbeat_seconds=None, stack_seconds=None)
    L.Trainer(
        max_epochs=1, accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=str(tmp_path),
        callbacks=[cb_auto],
    ).fit(_LitMixtral(_make_registered_mixtral()), train_dataloaders=loader)
    assert len(sink_auto.records) == 3
    assert all(set(r["moe"]) == {"model.layers.0.mlp.gate", "model.layers.1.mlp.gate"} for r in sink_auto.records)

    # 3. Explicit routers=None keeps full capture on `pl_module`.
    trainer_stub = types.SimpleNamespace(
        is_global_zero=True, loggers=[], precision_plugin=types.SimpleNamespace(scaler=None), global_step=0,
    )
    cb_none = TensorQuillCallback(routers=None, sink=tensorquill.MemorySink(), run_id="pl-none", every=1,
                                  heartbeat_seconds=None, stack_seconds=None)
    lit_none = _LitMixtral(_make_registered_mixtral())
    cb_none.on_fit_start(trainer_stub, lit_none)
    try:
        assert cb_none.session is not None
        assert cb_none.session._routers == {}
        assert cb_none.session.grad_every == 1
    finally:
        cb_none.on_fit_end(trainer_stub, lit_none)

    # 4. Unregistered dense LightningModule stays in full capture with zero warnings.
    class _LitDense(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 1))

    cb_d = TensorQuillCallback(sink=tensorquill.MemorySink(), run_id="pl-dense", every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    lit_d = _LitDense()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cb_d.on_fit_start(trainer_stub, lit_d)
        try:
            assert cb_d.session is not None
            assert cb_d.session._routers == {}
            assert cb_d.session.grad_every == 1
            assert cb_d.session.layer_names != []
        finally:
            cb_d.on_fit_end(trainer_stub, lit_d)
    assert not any("router" in str(w.message).lower() for w in caught)

    # 5. Ambiguous LightningModule holding two distinct registered models does not guess.
    class _LitTwo(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.a = _make_registered_mixtral()
            self.b = _make_registered_mixtral()

    cb_two = TensorQuillCallback(sink=tensorquill.MemorySink(), run_id="pl-two", every=1,
                                 heartbeat_seconds=None, stack_seconds=None)
    lit_two = _LitTwo()
    cb_two.on_fit_start(trainer_stub, lit_two)
    try:
        assert cb_two.session is not None
        assert cb_two.session._routers == {}
        assert cb_two.session.grad_every == 1
    finally:
        cb_two.on_fit_end(trainer_stub, lit_two)


def test_hf_callback_enables_auto_routers_under_real_fsdp2_and_fsdp1_wrapper():
    """Under FSDP, Trainer replaces `self.model` with the wrapped model before `on_train_begin`.
    Verify both real PyTorch FSDP2 (`fully_shard`) and FSDP1 (`FullyShardedDataParallel` wrapping
    both root and decoder layers) are recognized and count expert loads in router-only mode."""
    pytest.importorskip("transformers")
    import torch.distributed as dist
    from torch.distributed.fsdp import fully_shard
    from tensorquill.huggingface import TensorQuillCallback

    state = types.SimpleNamespace(global_step=0)
    args = types.SimpleNamespace(eval_on_start=False)
    control = types.SimpleNamespace()

    # --- Real FSDP2 (`fully_shard` mutates `__class__` to `(FSDPModule, MixtralForCausalLM)`) ---
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        # The model and its inputs live on the CPU, so the mesh is the CPU's. Left to its default,
        # fully_shard builds a mesh on torch._C._get_accelerator(), which is "mps" on an Apple
        # silicon Mac: PyTorch 2.15.0's DeviceMesh._setup_world_group_and_device then calls
        # torch.mps.is_initialized(), which torch.mps does not define, and raises AttributeError.
        from torch.distributed.device_mesh import init_device_mesh

        cpu_mesh = init_device_mesh("cpu", (dist.get_world_size(),))
        m_fsdp2 = _make_registered_mixtral()
        for layer in m_fsdp2.model.layers:
            fully_shard(layer, mesh=cpu_mesh)
        fully_shard(m_fsdp2, mesh=cpu_mesh)
        assert type(m_fsdp2).__name__ == "FSDPMixtralForCausalLM"

        sink2 = tensorquill.MemorySink()
        cb2 = TensorQuillCallback(sink=sink2, run_id="hf-fsdp2", every=1, heartbeat_seconds=None, stack_seconds=None)
        cb2.on_train_begin(args, state, control, model=m_fsdp2)
        try:
            assert cb2.session is not None
            assert set(cb2.session._routers) == {"model.layers.0.mlp.gate", "model.layers.1.mlp.gate"}
            assert cb2.session.layer_names == []
            assert cb2.session.grad_every == 0
            opt2 = torch.optim.SGD(m_fsdp2.parameters(), lr=0.01)
            for _ in range(2):
                opt2.zero_grad()
                m_fsdp2(torch.randn(2, 3, 8)).backward()
                opt2.step()
        finally:
            cb2.close()
        assert len(sink2.records) == 2
        assert all(
            set(r["moe"]) == {"model.layers.0.mlp.gate", "model.layers.1.mlp.gate"}
            and all(sum(c) == 2 * 3 * 2 for c in r["moe"].values())
            for r in sink2.records
        )
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()

    # --- FSDP1 wrapper (root + per-layer `FullyShardedDataParallel` with `_fsdp_wrapped_module`) ---
    class _FSDP1StandIn(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self._fsdp_wrapped_module = inner

        def forward(self, *a, **kw):
            return self._fsdp_wrapped_module(*a, **kw)

    _named(_FSDP1StandIn, "torch.distributed.fsdp.fully_sharded_data_parallel.FullyShardedDataParallel")

    inner = _make_registered_mixtral()
    # Wrap each decoder layer and the root model, and mark gates as FSDP1-managed.
    for i in range(len(inner.model.layers)):
        inner.model.layers[i].mlp.gate._is_fsdp_managed_module = True
        inner.model.layers[i] = _FSDP1StandIn(inner.model.layers[i])
    wrapped = _FSDP1StandIn(inner)

    sink1 = tensorquill.MemorySink()
    cb1 = TensorQuillCallback(sink=sink1, run_id="hf-fsdp1", every=1, heartbeat_seconds=None, stack_seconds=None)
    cb1.on_train_begin(args, state, control, model=wrapped)
    expected_names = {
        "_fsdp_wrapped_module.model.layers.0._fsdp_wrapped_module.mlp.gate",
        "_fsdp_wrapped_module.model.layers.1._fsdp_wrapped_module.mlp.gate",
    }
    try:
        assert cb1.session is not None
        assert set(cb1.session._routers) == expected_names
        assert cb1.session.layer_names == []
        assert cb1.session.grad_every == 0
        opt1 = torch.optim.SGD(wrapped.parameters(), lr=0.01)
        for _ in range(2):
            opt1.zero_grad()
            wrapped(torch.randn(2, 3, 8)).backward()
            opt1.step()
    finally:
        cb1.close()
    assert len(sink1.records) == 2
    assert all(
        set(r["moe"]) == expected_names and all(sum(c) == 2 * 3 * 2 for c in r["moe"].values())
        for r in sink1.records
    )


# --- 3. TENSORQUILL_CAPTURE and TENSORQUILL_DIR -----------------------------------------------


def test_env_tensorquill_capture_sets_mode_when_unset_and_argument_wins(monkeypatch):
    monkeypatch.setattr(environment, "_said_values", set())
    model = _make_registered_mixtral()

    # TENSORQUILL_CAPTURE=full upgrades a routers="auto" run to full mode without code changes.
    monkeypatch.setenv("TENSORQUILL_CAPTURE", "full")
    s_full = tensorquill.init(model, routers="auto", sink=tensorquill.MemorySink(), every=1)
    try:
        assert s_full.grad_every == 1 and s_full.weight_every > 0 and s_full.layer_names != []
    finally:
        s_full.close()

    # Explicit capture="routers" wins over TENSORQUILL_CAPTURE=full.
    s_override = tensorquill.init(model, routers="auto", capture="routers", sink=tensorquill.MemorySink(), every=1)
    try:
        assert s_override.grad_every == 0 and s_override.layer_names == []
    finally:
        s_override.close()

    # TENSORQUILL_CAPTURE=routers on a dense model warns and falls back to full without crashing.
    monkeypatch.setenv("TENSORQUILL_CAPTURE", "routers")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s_dense = tensorquill.init(nn.Linear(4, 2), sink=tensorquill.MemorySink(), every=1)
        try:
            assert s_dense.grad_every == 1
        finally:
            s_dense.close()
    assert any("TENSORQUILL_CAPTURE=routers" in str(w.message) for w in caught)

    # Invalid value warns once and uses default without crashing.
    monkeypatch.setenv("TENSORQUILL_CAPTURE", "bogus")
    with warnings.catch_warnings(record=True) as caught_bad:
        warnings.simplefilter("always")
        s_bad = tensorquill.init(model, routers="auto", sink=tensorquill.MemorySink(), every=1)
        try:
            assert s_bad.grad_every == 0  # default for routers="auto"
        finally:
            s_bad.close()
    assert any("TENSORQUILL_CAPTURE" in str(w.message) and "bogus" in str(w.message) for w in caught_bad)


def test_env_tensorquill_dir_sets_records_folder_and_closing_page_command(tmp_path, monkeypatch, capsys):
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK",
                 environment.QUIET_ENV, environment.DISABLED_ENV, environment.CAPTURE_ENV):
        monkeypatch.delenv(name, raising=False)
    work = tmp_path / "work"
    custom = tmp_path / "cluster scratch" / "tq runs"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("TENSORQUILL_DIR", str(custom))

    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = tensorquill.init(model, run_id="slurm42", every=1)
    model(torch.randn(2, 4)).sum().backward()
    opt.step()
    session.close()

    expected_file = (custom / "slurm42.rank0.jsonl").resolve()
    assert expected_file.is_file()
    assert (custom / "slurm42.run.json").is_file()
    assert not (work / "tensorquill-out").exists()

    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("TensorQuill:")]
    assert len(lines) == 2
    assert f"python -m tensorquill {shlex.quote(str(expected_file))}" in lines[0]
    assert f"python -m tensorquill serve --records {shlex.quote(str(custom.resolve()))} --ui" in lines[1]

    # Explicit sink= wins over TENSORQUILL_DIR.
    explicit_path = work / "explicit.jsonl"
    s2 = tensorquill.init(model, run_id="exp", sink=tensorquill.JsonlSink(explicit_path), quiet=True)
    s2.close()
    assert explicit_path.is_file()


# --- 5. session.record_step helper and unseen-steps warning -----------------------------------


def test_record_step_helper_megatron_and_deepspeed_order_and_validation():
    model = nn.Linear(4, 2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, auto_step=False, every=1, heartbeat_seconds=None, stack_seconds=None)

    # Applied step with tensor loss (auto-detached), grad_norm, lr, and extra scalar.
    loss = model(torch.randn(2, 4)).pow(2).mean()
    loss.backward()
    session.record_step(
        step=10,
        loss=loss,
        grad_norm=torch.tensor(2.5),
        lr=1e-4,
        update_successful=True,
        scalars={"megatron/update_successful": 1},
    )

    # Skipped step with grad_norm=None (safely omitted).
    session.record_step(step=11, loss=3.0, grad_norm=None, lr=1e-4, update_successful=False)

    # Invalid update_successful / skipped raise before recording anything.
    with pytest.raises(ValueError, match="not both"):
        session.record_step(step=12, update_successful=True, skipped=False)
    with pytest.raises(TypeError, match="update_successful"):
        session.record_step(step=12, update_successful=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="skipped"):
        session.record_step(step=12, skipped=1)  # type: ignore[arg-type]
    session.close()

    assert len(sink.records) == 2
    r0, r1 = sink.records
    assert r0["step"] == 10
    assert r0["clip_grad_norm"] == pytest.approx(2.5)
    assert r0["lr"] == [pytest.approx(1e-4)]
    assert r0["step_skipped"] is False
    assert r0["scalars"]["train/loss"] == pytest.approx(float(loss.detach().item()))
    assert r0["scalars"]["megatron/update_successful"] == 1

    assert r1["step"] == 11
    assert "clip_grad_norm" not in r1
    assert r1["step_skipped"] is True and r1["step_skipped_by"] == "caller"
    assert r1["scalars"]["train/loss"] == pytest.approx(3.0)

    # Calling record_step on an auto_step=True session raises RuntimeError.
    auto_sess = tensorquill.init(model, sink=tensorquill.MemorySink(), auto_step=True, every=1)
    try:
        with pytest.raises(RuntimeError, match="auto_step=False"):
            auto_sess.record_step(step=0, loss=1.0)
    finally:
        auto_sess.close()


def test_record_step_failed_call_leaves_no_norm_or_scalars_behind():
    """A failed record_step() call leaves no clip norm, clip-call count, pending scalars,
    pending lr, or once-per-session warning state behind for the next step."""
    # Case 1: bad loss shape fails before grad_norm is recorded.
    sink1 = tensorquill.MemorySink()
    s1 = tensorquill.init(nn.Linear(2, 2), sink=sink1, auto_step=False, every=1, quiet=True,
                          heartbeat_seconds=None, stack_seconds=None)
    try:
        with pytest.raises(ValueError, match="expected one value"):
            s1.record_step(step=1, loss=torch.tensor([1.0, 2.0]), grad_norm=2.5)
        s1.record_step(step=2, loss=1.0, grad_norm=3.0)
    finally:
        s1.close()
    assert len(sink1.records) == 1
    r = sink1.records[0]
    assert r["step"] == 2
    assert r["clip_grad_norm"] == pytest.approx(3.0)
    assert "clip_calls" not in r
    assert r["scalars"]["train/loss"] == pytest.approx(1.0)

    # Case 2: bad lr fails before grad_norm or loss is recorded.
    sink2 = tensorquill.MemorySink()
    s2 = tensorquill.init(nn.Linear(2, 2), sink=sink2, auto_step=False, every=1, quiet=True,
                          heartbeat_seconds=None, stack_seconds=None)
    try:
        with pytest.raises(ValueError):
            s2.record_step(step=1, loss=4.0, grad_norm=2.5, lr="nope")  # type: ignore[arg-type]
        s2.record_step(step=2, grad_norm=3.0, lr=1e-3)
    finally:
        s2.close()
    assert len(sink2.records) == 1
    r = sink2.records[0]
    assert r["step"] == 2
    assert r["clip_grad_norm"] == pytest.approx(3.0)
    assert "clip_calls" not in r
    assert "train/loss" not in r.get("scalars", {})
    assert r["lr"] == [pytest.approx(1e-3)]

    # Other invalid argument combinations leave zero state behind (including unread grad_norm
    # and on-device lr paired with a bad loss).
    sink3 = tensorquill.MemorySink()
    s3 = tensorquill.init(nn.Linear(2, 2), sink=sink3, auto_step=False, every=1, quiet=True,
                          heartbeat_seconds=None, stack_seconds=None)
    try:
        with pytest.raises(TypeError):
            s3.record_step(step=1, grad_norm=2.5, loss=4.0, scalars=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="non-empty strings"):
            s3.record_step(step=1, grad_norm=2.5, scalars={"": 1.0})
        with pytest.raises(TypeError, match="non-empty strings"):
            s3.record_step(step=1, grad_norm=2.5, scalars={123: 1.0})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="expected a number"):
            s3.record_step(step=1, grad_norm=2.5, loss=4.0, scalars={"ok": "nope"})
        with pytest.raises(TypeError, match="non-empty strings"):
            s3.record_step(step=1, grad_norm=2.5, loss=4.0, loss_name=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            s3.record_step(step=1, grad_norm="nope", loss=4.0)
        with pytest.raises(ValueError):
            s3.record_step(step=-1, grad_norm=2.5, loss=4.0)
        with pytest.raises(TypeError):
            s3.record_step(step=True, grad_norm=2.5, loss=4.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="expected one value"):
            s3.record_step(step=1, loss=torch.tensor([1.0, 2.0]),
                           grad_norm=torch.tensor(1.0, device="meta"))
        assert s3._clip_unread is None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="expected one value"):
                s3.record_step(step=1, loss=torch.tensor([1.0, 2.0]),
                               lr=torch.tensor(1e-3, device="meta"))
        assert not caught
        assert s3._lr_on_device_said is False

        s3.record_step(step=2, grad_norm=3.0, lr=1e-3)
    finally:
        s3.close()
    assert len(sink3.records) == 1
    r = sink3.records[0]
    assert r["step"] == 2
    assert r["clip_grad_norm"] == pytest.approx(3.0)
    assert "clip_calls" not in r
    assert "scalars" not in r
    assert r["lr"] == [pytest.approx(1e-3)]


def test_record_step_argument_error_preserves_prior_logged_state():
    """Values logged via log() or record_grad_norm() before a failing record_step() stay intact
    when record_step() raises on bad arguments."""
    sink = tensorquill.MemorySink()
    s = tensorquill.init(nn.Linear(2, 2), sink=sink, auto_step=False, every=1, quiet=True,
                         heartbeat_seconds=None, stack_seconds=None)
    try:
        s.log(prior=7.0)
        s.record_grad_norm(1.5)
        with pytest.raises(ValueError, match="expected one value"):
            s.record_step(step=1, loss=torch.tensor([1.0, 2.0]), grad_norm=2.5)
        with pytest.raises(ValueError):
            s.record_step(step=1, loss=4.0, grad_norm=2.5, lr="nope")  # type: ignore[arg-type]
        s.record_step(step=1, loss=1.0, lr=1e-3)
    finally:
        s.close()
    assert len(sink.records) == 1
    r = sink.records[0]
    assert r["step"] == 1
    assert r["clip_grad_norm"] == pytest.approx(1.5)
    assert "clip_calls" not in r
    assert r["scalars"] == {"prior": pytest.approx(7.0), "train/loss": pytest.approx(1.0)}
    assert r["lr"] == [pytest.approx(1e-3)]


def test_record_step_consumes_generator_lr_once():
    """A single-use iterator passed as lr= is validated and recorded without exhausting it."""
    sink = tensorquill.MemorySink()
    s = tensorquill.init(nn.Linear(2, 2), sink=sink, auto_step=False, every=1, quiet=True,
                         heartbeat_seconds=None, stack_seconds=None)
    try:
        s.record_step(step=1, loss=1.0, lr=(x for x in (1e-3, 2e-3)))  # type: ignore[arg-type]
    finally:
        s.close()
    assert len(sink.records) == 1
    assert sink.records[0]["lr"] == [pytest.approx(1e-3), pytest.approx(2e-3)]


def test_record_step_mid_commit_exception_takes_step_back(monkeypatch):
    """An exception raised while committing after validation takes the step back so the next
    record_step() holds only its own norm, scalars and lr."""
    sink = tensorquill.MemorySink()
    s = tensorquill.init(nn.Linear(2, 2), sink=sink, auto_step=False, every=1, quiet=True,
                         heartbeat_seconds=None, stack_seconds=None)
    try:
        real_step = s.step

        def boom(*args, **kwargs):
            raise RuntimeError("injected mid-commit failure")

        monkeypatch.setattr(s, "step", boom)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(RuntimeError, match="injected mid-commit failure"):
                s.record_step(step=1, loss=4.0, grad_norm=2.5, lr=1e-3)
        monkeypatch.setattr(s, "step", real_step)
        s.record_step(step=2, grad_norm=3.0, lr=2e-3)
    finally:
        s.close()
    assert len(sink.records) == 1
    r = sink.records[0]
    assert r["step"] == 2
    assert r["clip_grad_norm"] == pytest.approx(3.0)
    assert "clip_calls" not in r
    assert "train/loss" not in r.get("scalars", {})
    assert r["lr"] == [pytest.approx(2e-3)]


def test_ten_unseen_steps_warning_names_record_step():
    model = nn.Linear(4, 2)
    other = nn.Parameter(torch.randn(2))
    foreign_opt = torch.optim.SGD([other], lr=0.1)
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(capture.FOREIGN_STEPS_WARNING):
                other.grad = torch.ones_like(other)
                foreign_opt.step()
        msgs = [str(w.message) for w in caught]
        assert any("session.record_step" in m and "auto_step=False" in m for m in msgs)
    finally:
        session.close()


# --- 4. RUN_ON_YOUR_JOB.md layout check -------------------------------------------------------


def test_run_on_your_job_section4_opens_with_three_recipes_and_section5_with_cli_and_ui():
    guide = (Path(__file__).resolve().parents[1] / "RUN_ON_YOUR_JOB.md").read_text(encoding="utf-8")
    sec4 = guide.split("## 4. Add TensorQuill to the training loop\n", 1)[1].split("\n## 5. ", 1)[0]
    first_headings = [line for line in sec4.splitlines() if line.startswith("### ")][:4]
    assert first_headings == [
        "### Hugging Face Trainer (and TRL)",
        "### PyTorch Lightning",
        "### Plain PyTorch",
        "### More setups and edge cases",
    ]
    sec5 = guide.split("## 5. After the run\n", 1)[1].split("\n## 6. ", 1)[0]
    first_screen_5 = sec5.split("### Optional: Rerun viewer", 1)[0]
    assert "python -m tensorquill tensorquill-out/<run_id>.rank0.jsonl" in first_screen_5
    assert "python -m tensorquill serve --records tensorquill-out --ui" in first_screen_5
    assert "--rerun" not in first_screen_5
