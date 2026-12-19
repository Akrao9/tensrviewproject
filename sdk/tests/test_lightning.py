import sys

import pytest
import torch
from torch import nn

L = pytest.importorskip("lightning.pytorch")

import tensorquill  # noqa: E402
from tensorquill.integrations.lightning import TensorQuillCallback  # noqa: E402


class Module(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
        self.losses = []

    def training_step(self, batch, batch_idx):
        loss = self.net(batch).pow(2).mean()
        self.losses.append(loss.item())
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)

    def train_dataloader(self):
        torch.manual_seed(0)
        return torch.utils.data.DataLoader(torch.randn(64, 4), batch_size=8)


class RunLogger(L.loggers.Logger):
    """Stands in for MLFlowLogger: a `run_id` on rank 0."""

    name, version = "run-logger", "0"

    @property
    def run_id(self):
        # Only rank 0 knows the run, as with MLFlowLogger; other ranks must get it by broadcast.
        dist = torch.distributed
        on_rank_zero = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        return "mlflow-run-7" if on_rank_zero else None

    def log_metrics(self, metrics, step=None):
        pass

    def log_hyperparams(self, params, *args, **kwargs):
        pass


class GivenOnRankZero(TensorQuillCallback):
    """A `run_id=` on rank 0 only, as `run_id=wandb.run.id if wandb.run else None` gives."""

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.init_kwargs = {**self.init_kwargs, "run_id": "given-0"}
        super().on_fit_start(trainer, pl_module)


def _trainer(tmp_path, callback, **kwargs):
    return L.Trainer(
        default_root_dir=tmp_path, max_steps=4, callbacks=[callback], enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1, **kwargs,
    )


def test_callback_records_steps_clipping_and_loss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sink = tensorquill.MemorySink()
    module = Module()
    trainer = _trainer(
        tmp_path, TensorQuillCallback(sink=sink, capture="full"), logger=RunLogger(),
        gradient_clip_val=1.0, accumulate_grad_batches=2,
    )
    trainer.fit(module)
    records = sink.records
    assert [r["step"] for r in records] == list(range(trainer.global_step)) == [0, 1, 2, 3]
    assert all(r["run_id"] == "mlflow-run-7" for r in records)
    assert all(r["clip_grad_norm"] > 0 and r["grad_norm"] > 0 for r in records)
    # Each step's loss is the mean over its two accumulated microbatches.
    expected = [(a + b) / 2 for a, b in zip(module.losses[::2], module.losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in records] == pytest.approx(expected, rel=1e-5)


def test_callback_without_a_tracker_writes_a_generated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    trainer = _trainer(tmp_path, TensorQuillCallback(), logger=False)
    trainer.fit(Module())
    files = list((tmp_path / "tensorquill-out").glob("run-*.rank0.jsonl"))
    assert len(files) == 1 and len(tensorquill.load_records(files[0])) == 4


def test_callback_closes_the_session_when_fitting_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Broken(Module):
        def training_step(self, batch, batch_idx):
            if batch_idx == 2:
                raise RuntimeError("boom")
            return super().training_step(batch, batch_idx)

    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path, callback, logger=False).fit(Broken())
    assert callback.session is None
    # With a file, the end marker says the fit raised, not that it closed normally (row S4).
    from tensorquill.sink import read_end_marker

    path = tmp_path / "broken.rank0.jsonl"
    callback = TensorQuillCallback(sink=tensorquill.JsonlSink(path))
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path, callback, logger=False).fit(Broken())
    end = read_end_marker(path)
    assert (end["state"], end["outcome"], end["exception"]) == ("closed", "raised", "RuntimeError")


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_rank_zero_run_id_reaches_every_rank_under_ddp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    trainer = L.Trainer(
        default_root_dir=tmp_path, max_steps=3, callbacks=[TensorQuillCallback()], logger=RunLogger(),
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        accelerator="cpu", devices=2, strategy="ddp_spawn",
    )
    trainer.fit(Module())
    out = tmp_path / "tensorquill-out"
    assert sorted(p.name for p in out.glob("*.jsonl")) == ["mlflow-run-7.rank0.jsonl", "mlflow-run-7.rank1.jsonl"]
    for path in out.glob("*.jsonl"):
        assert [r["step"] for r in tensorquill.load_records(path)] == [0, 1, 2]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_a_run_id_given_on_rank_zero_only_reaches_every_rank(tmp_path, monkeypatch):
    # Every rank takes the same path whatever it was given: before lane T1 the callback
    # broadcast only on ranks with no run_id, so rank 1 waited in a broadcast rank 0 skipped.
    from datetime import timedelta

    from lightning.pytorch.strategies import DDPStrategy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    trainer = L.Trainer(
        default_root_dir=tmp_path, max_steps=3, callbacks=[GivenOnRankZero()], logger=RunLogger(),
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        accelerator="cpu", devices=2, strategy=DDPStrategy(start_method="spawn", timeout=timedelta(seconds=20)),
    )
    trainer.fit(Module())
    out = tmp_path / "tensorquill-out"
    assert sorted(p.name for p in out.glob("*.jsonl")) == ["given-0.rank0.jsonl", "given-0.rank1.jsonl"]
    for path in out.glob("*.jsonl"):
        assert [r["step"] for r in tensorquill.load_records(path)] == [0, 1, 2]


# ---- Capture off: the callback takes a DisabledSession --------------------------------------------------


def test_callback_with_capture_off_fits_and_records_nothing(tmp_path, monkeypatch):
    """`TensorQuillCallback(enabled=False)`: the fit runs, validation and a checkpoint included, and no hook,
    file or loss is kept."""
    from tensorquill.disabled import DisabledSession

    monkeypatch.chdir(tmp_path)
    module = Module()
    module.val_dataloader = module.train_dataloader
    module.validation_step = lambda batch, batch_idx: None
    callback = TensorQuillCallback(enabled=False)
    trainer = L.Trainer(
        default_root_dir=tmp_path / "fit", max_steps=4, callbacks=[callback], enable_checkpointing=True,
        enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1, logger=False,
        val_check_interval=2, limit_val_batches=1,
    )
    seen = []
    original = TensorQuillCallback.on_fit_start

    def keep(self, trainer, pl_module):
        original(self, trainer, pl_module)
        seen.append(self.session)

    monkeypatch.setattr(TensorQuillCallback, "on_fit_start", keep)
    trainer.fit(module)
    assert trainer.global_step == 4 and isinstance(seen[0], DisabledSession)
    assert callback.session is None and callback._loss is None
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in module.modules())
    assert not (tmp_path / "tensorquill-out").exists()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device: MPS (CUDA was not tried)")
def test_losses_on_two_devices_before_one_optimizer_step_are_summed_without_raising():
    """AUDIT B-10: `on_before_backward` added the losses back-propagated for one optimizer step as given, so a
    one-element (not 0-dim) loss on the CPU and one on another device raised out of the fit's backward. Driven at the
    hook, not through a `Trainer`."""
    model = nn.Linear(4, 1)
    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    callback.session = tensorquill.init(model, sink=tensorquill.MemorySink())
    trainer = type("Trainer", (), {"precision_plugin": object()})()
    callback.on_before_backward(trainer, None, torch.ones(1))
    callback.on_before_backward(trainer, None, torch.full((1,), 2.0, device="mps"))
    assert float(callback._loss) == 3.0
    callback.session.close()


class LateRestore(L.strategies.SingleDeviceStrategy):
    """Use the checkpoint hook order of FSDP, DeepSpeed and model parallel on one CPU."""

    @property
    def restore_checkpoint_after_setup(self):
        return True


@pytest.mark.parametrize("late, start_step", [(False, None), (True, None), (True, 20)])
def test_a_resumed_fit_over_the_runs_records_is_not_warned_of(tmp_path, monkeypatch, late, start_step):
    """Both restoration orders must attach the load to the first resumed step, even with an override."""
    import warnings

    monkeypatch.chdir(tmp_path)
    for name in ("TENSORQUILL_DIR", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    def fit(max_steps, ckpt_path=None, **options):
        trainer = L.Trainer(
            default_root_dir=tmp_path, max_steps=max_steps, logger=False, enable_checkpointing=False,
            enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1,
            strategy=LateRestore("cpu") if late else "auto",
            callbacks=[TensorQuillCallback(run_id="pl-resume", quiet=True, **options)],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.fit(Module(), ckpt_path=ckpt_path)
        return trainer, [str(w.message) for w in caught if "numbers its steps from 0 again" in str(w.message)]

    trainer, said = fit(4)
    assert said == []
    trainer.save_checkpoint(tmp_path / "four.ckpt")
    options = {} if start_step is None else {"start_step": start_step}
    resumed, said = fit(6, tmp_path / "four.ckpt", **options)
    assert resumed.global_step == 6
    assert said == []
    path = tmp_path / "tensorquill-out" / "pl-resume.rank0.jsonl"
    rows = tensorquill.load_records(path, all_attempts=True)
    first = 4 if start_step is None else start_step
    assert [r["step"] for r in rows] == [0, 1, 2, 3, first, first + 1]
    assert [r["step"] for r in rows if "load" in r.get("checkpoint", {})] == [first]
    assert rows[4]["checkpoint"]["load"]["counters"]["global_step"] == 4


@pytest.mark.parametrize("abort", [False, True])
def test_pending_load_does_not_leak_into_a_new_fit_if_training_never_starts(tmp_path, abort):
    class RestoreCallback(TensorQuillCallback):
        def on_load_checkpoint(self, trainer, pl_module, checkpoint):
            super().on_load_checkpoint(trainer, pl_module, checkpoint)
            if abort:
                raise RuntimeError("restore failed")

    first = _trainer(tmp_path, TensorQuillCallback(enabled=False), logger=False)
    first.fit(Module())
    path = tmp_path / "complete.ckpt"
    first.save_checkpoint(path)
    sink = tensorquill.MemorySink()
    callback = RestoreCallback(sink=sink)
    trainer = _trainer(tmp_path, callback, logger=False, strategy=LateRestore("cpu"))
    if abort:
        with pytest.raises(RuntimeError, match="restore failed"):
            trainer.fit(Module(), ckpt_path=path)
    else:
        trainer.fit(Module(), ckpt_path=path)
    assert callback.session is None and not sink.records
    _trainer(tmp_path, callback, logger=False).fit(Module())
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert not any("load" in r.get("checkpoint", {}) for r in sink.records)


def test_the_old_name_update_adapters_fails_the_fit_as_an_invented_option_does(tmp_path, monkeypatch):
    """The callback hands its keywords to `init` when capture starts, so `update_adapters=` fails the fit there with the
    exception an option name `init` does not have gives, the message the same up to the name, and nothing recorded."""
    monkeypatch.chdir(tmp_path)
    said = {}
    for name in ("update_adapters", "made_up_option"):
        callback = TensorQuillCallback(updates=True, **{name: {torch.optim.SGD: lambda optimizer: {}}})
        with pytest.raises(TypeError) as raised:
            _trainer(tmp_path / name, callback, logger=False).fit(Module())
        assert f"'{name}'" in str(raised.value) and callback.session is None
        said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    assert said["update_adapters"] == said["made_up_option"]
    assert not (tmp_path / "tensorquill-out").exists()
