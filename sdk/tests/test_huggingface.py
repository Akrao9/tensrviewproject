import sys

import pytest
import torch
from torch import nn

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

import tensorquill  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from tensorquill.integrations.huggingface import TensorQuillCallback  # noqa: E402


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
        self.losses = []

    def forward(self, x, labels=None):
        loss = (self.net(x).squeeze(-1) - labels).pow(2).mean()
        if not torch.compiler.is_compiling():
            self.losses.append(loss.item())
        return {"loss": loss}


def _data(n=64):
    torch.manual_seed(0)
    return [{"x": torch.randn(4), "labels": torch.randn(())} for _ in range(n)]


def _trainer(tmp_path, model, callback, **kwargs):
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=4, per_device_train_batch_size=8, report_to="none",
        save_strategy="no", disable_tqdm=True, use_cpu=True, learning_rate=0.01, logging_steps=2, **kwargs,
    )
    return transformers.Trainer(model=model, args=args, train_dataset=_data(), callbacks=[callback])


def test_callback_records_steps_clipping_and_loss(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_RUN_ID", "mlflow-run-9")
    sink = tensorquill.MemorySink()
    model = Model()
    callback = TensorQuillCallback(sink=sink, capture="full")
    trainer = _trainer(tmp_path, model, callback, max_grad_norm=0.05, gradient_accumulation_steps=2)
    originals = (Accelerator.clip_grad_norm_, Accelerator.backward)
    trainer.train()
    assert (Accelerator.clip_grad_norm_, Accelerator.backward) == originals and callback.session is None
    records = sink.records
    assert [r["step"] for r in records] == list(range(trainer.state.global_step)) == [0, 1, 2, 3]
    assert all(r["run_id"] == "mlflow-run-9" for r in records)
    # The norm before clipping, recorded once: it is the norm Trainer logs (every 2 steps),
    # while the captured gradients are read after clipping.
    logged = [entry["grad_norm"] for entry in trainer.state.log_history if "grad_norm" in entry]
    assert [records[1]["clip_grad_norm"], records[3]["clip_grad_norm"]] == pytest.approx(logged, rel=1e-4)
    assert all(r["grad_norm"] == pytest.approx(0.05, rel=1e-3) for r in records)
    # Each step's loss is the mean over its two accumulated microbatches.
    expected = [(a + b) / 2 for a, b in zip(model.losses[::2], model.losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in records] == pytest.approx(expected, rel=1e-5)


def test_trainer_records_shuffled_batches_as_shuffled(tmp_path):
    """A Trainer with seed 42 and batch size 2 draws [6, 3], [0, 7], [2, 1], [4, 5]. Accelerate's
    prepared loader also exposes a SequentialSampler, which is not the sampler that draws those
    batches. They are recorded with shuffle true, so a later pass in the same order is compared."""
    import copy

    class Indexed(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, index):
            return {"x": torch.tensor([float(index), 0.0, 0.0, 0.0]), "labels": torch.tensor(0.0)}

    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), num_train_epochs=1, per_device_train_batch_size=2,
        report_to="none", save_strategy="no", disable_tqdm=True, use_cpu=True, seed=42,
    )
    trainer = transformers.Trainer(
        model=Model(), args=args, train_dataset=Indexed(),
        callbacks=[TensorQuillCallback(sink=sink, batch_refs=True)],
    )
    trainer.train()
    data = [record["data"] for record in sink.records]
    assert len(data) == 4 and all(batch["shuffle"] is True for batch in data)
    indices = [mb["ref"]["indices"] for batch in data for mb in batch["microbatches"]]
    assert indices == [[6, 3], [0, 7], [2, 1], [4, 5]]

    repeated = []
    for record in sink.records:
        copy_record = copy.deepcopy(record)
        copy_record["step"] += 4
        copy_record["data"]["epoch"] = 1
        repeated.append(copy_record)
    incidents = tensorquill.build_evidence([*sink.records, *repeated])["incidents"]
    assert any(incident["kind"] == "epoch_order_repeated" for incident in incidents)


def test_a_sequential_trainer_is_not_recorded_as_shuffled(tmp_path):
    class Indexed(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, index):
            return {"x": torch.tensor([float(index), 0.0, 0.0, 0.0]), "labels": torch.tensor(0.0)}

    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=4, per_device_train_batch_size=2,
        report_to="none", save_strategy="no", disable_tqdm=True, use_cpu=True, seed=42,
        train_sampling_strategy="sequential",
    )
    trainer = transformers.Trainer(
        model=Model(), args=args, train_dataset=Indexed(),
        callbacks=[TensorQuillCallback(sink=sink, batch_refs=True)],
    )
    trainer.train()
    data = [record["data"] for record in sink.records]
    assert len(data) == 4 and all(batch["shuffle"] is False for batch in data)
    indices = [mb["ref"]["indices"] for batch in data for mb in batch["microbatches"]]
    assert indices == [[0, 1], [2, 3], [4, 5], [6, 7]]


@pytest.mark.parametrize("shuffle", [True, False])
def test_sampler_metadata_through_sharded_and_skipped_batches(shuffle):
    from accelerate.data_loader import prepare_data_loader, skip_first_batches
    from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler

    from tensorquill.data import _sampler_info

    dataset = torch.arange(32)
    sampler = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=shuffle)
    sampler.set_epoch(5)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)
    loader = prepare_data_loader(loader, num_processes=2, process_index=1)
    loader = skip_first_batches(loader, num_batches=1)

    actual_sampler, actual_shuffle, rank = _sampler_info(loader)
    assert actual_sampler is sampler and actual_sampler.epoch == 5
    assert actual_shuffle is shuffle and rank == 1

    sequential = prepare_data_loader(DataLoader(list(range(8)), batch_size=2, shuffle=False))
    found, found_shuffle, _ = _sampler_info(skip_first_batches(sequential, num_batches=1))
    assert isinstance(found, SequentialSampler) and found_shuffle is False


def test_callback_under_trainer_torch_compile(tmp_path):
    sink = tensorquill.MemorySink()
    model = Model()
    trainer = _trainer(
        tmp_path, model, TensorQuillCallback(sink=sink, capture="full"),
        torch_compile=True, torch_compile_backend="aot_eager",
    )
    trainer.train()
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert all(r["layers"] and r["grad_norm"] > 0 and "train/loss" in r["scalars"] for r in sink.records)


def test_second_train_call_and_resumed_step_numbers(tmp_path):
    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, Model(), TensorQuillCallback(sink=sink))
    trainer.train()
    trainer.state.global_step = 0  # train() again from scratch: a second session
    trainer.train()
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3] * 2

    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    state = transformers.TrainerState(global_step=40)
    callback.on_train_begin(None, state, None, model=Model(), optimizer=None)
    assert callback.session._next_step == 40
    callback.close()


def test_a_failed_train_can_be_closed_and_the_next_one_starts_clean(tmp_path):
    class Broken(Model):
        def forward(self, x, labels=None):
            if len(self.losses) == 2:
                raise RuntimeError("boom")
            return super().forward(x, labels)

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path, Broken(), callback).train()
    assert callback.session is not None
    callback.close()
    callback.close()
    assert callback.session is None and [r["step"] for r in sink.records] == [0, 1]


def test_the_callback_leaves_the_run_id_to_init(tmp_path, monkeypatch):
    # `init` resolves the run ID and shares rank 0's with every rank through the process
    # group's store, so the callback no longer shares it itself (that was a collective, and it
    # was called as "explicit"): the run's source is the tracker's.
    import types

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    run = types.SimpleNamespace(id="wandb-run-3", project="proj-3", name="name-3", group=None)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=run))
    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    callback.on_train_begin(types.SimpleNamespace(output_dir=str(tmp_path)), types.SimpleNamespace(global_step=0),
                            None, model=Model())
    try:
        assert (callback.session.run.run_id, callback.session.run.source) == ("wandb-run-3", "wandb")
    finally:
        callback.close()


# ---- Capture off: the callback takes a DisabledSession --------------------------------------------------


def test_callback_with_capture_off_trains_evaluates_and_records_nothing(tmp_path, monkeypatch):
    """`TensorQuillCallback(enabled=False)`: training and evaluation run, `Accelerator` is left as it is, and
    no hook or file is made."""
    from tensorquill.disabled import DisabledSession

    monkeypatch.chdir(tmp_path)
    model = Model()
    callback = TensorQuillCallback(enabled=False)
    originals = (Accelerator.clip_grad_norm_, Accelerator.backward)
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"), max_steps=4, per_device_train_batch_size=8, report_to="none",
        save_strategy="no", disable_tqdm=True, use_cpu=True, learning_rate=0.01, eval_strategy="steps",
        eval_steps=2, eval_on_start=True,
    )
    trainer = transformers.Trainer(model=model, args=args, train_dataset=_data(), eval_dataset=_data(8),
                                   callbacks=[callback])
    seen = []
    original = TensorQuillCallback.on_train_begin

    def keep(self, *args, **kwargs):
        original(self, *args, **kwargs)
        seen.append((self.session, (Accelerator.clip_grad_norm_, Accelerator.backward), self._watch, self._pid))

    monkeypatch.setattr(TensorQuillCallback, "on_train_begin", keep)
    trainer.train()
    assert trainer.state.global_step == 4
    assert isinstance(seen[0][0], DisabledSession) and seen[0][1] == originals
    assert seen[0][2:] == (None, None)  # no watch and no exit hook while capture is off
    assert callback.session is None and callback._watch is None
    assert (Accelerator.clip_grad_norm_, Accelerator.backward) == originals
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert not (tmp_path / "tensorquill-out").exists()


def test_a_resumed_train_over_the_runs_records_is_not_warned_of_and_a_fresh_one_is(tmp_path, monkeypatch):
    """`Trainer` loads its state before `on_train_begin`, so the callback passes the restored global step as
    `start_step` and `init`'s warning of a numbering started again from 0 stays silent on a resume. A `train()`
    from scratch under the same run ID numbers from 0 again over the run's records, and is warned of once."""
    import warnings

    monkeypatch.chdir(tmp_path)
    for name in ("TENSORQUILL_DIR", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    def train(max_steps, resume=None):
        args = transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"), max_steps=max_steps, per_device_train_batch_size=8, report_to="none",
            save_strategy="steps", save_steps=2, disable_tqdm=True, use_cpu=True, learning_rate=0.01,
        )
        callback = TensorQuillCallback(run_id="hf-resume", quiet=True)
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(), callbacks=[callback])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.train(resume_from_checkpoint=resume)
        return [str(w.message) for w in caught if "numbers its steps from 0 again" in str(w.message)]

    assert train(4) == []
    assert train(6, resume=str(tmp_path / "out" / "checkpoint-4")) == []
    path = tmp_path / "tensorquill-out" / "hf-resume.rank0.jsonl"
    assert [r["step"] for r in tensorquill.load_records(path, all_attempts=True)] == [0, 1, 2, 3, 4, 5]
    fresh = train(2)
    assert len(fresh) == 1 and "the last written being step 5" in fresh[0]


def test_the_old_name_update_adapters_fails_the_train_as_an_invented_option_does(tmp_path, monkeypatch):
    """The callback hands its keywords to `init` at the start of training, so `update_adapters=` fails `train()` there
    with the exception an option name `init` does not have gives, the message the same up to the name, and nothing
    recorded."""
    monkeypatch.chdir(tmp_path)
    said = {}
    for name in ("update_adapters", "made_up_option"):
        callback = TensorQuillCallback(updates=True, **{name: {torch.optim.AdamW: lambda optimizer: {}}})
        with pytest.raises(TypeError) as raised:
            _trainer(tmp_path / name, Model(), callback).train()
        assert f"'{name}'" in str(raised.value) and callback.session is None
        said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    assert said["update_adapters"] == said["made_up_option"]
    assert not (tmp_path / "tensorquill-out").exists()
