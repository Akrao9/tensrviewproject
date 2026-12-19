import time
from pathlib import Path

import pytest
import torch
from torch import nn

pytest.importorskip("accelerate")

import tensorquill  # noqa: E402
from tensorquill import evidence as ev  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from tensorquill.integrations.accelerator import watch_accelerator  # noqa: E402


def _patched():
    return Accelerator.clip_grad_norm_, Accelerator.backward


def _loop(accelerator, model, optimizer, batches, max_norm=0.05):
    """An Accelerate loop as its documentation writes it. Returns each microbatch's loss
    and each update's gradient norm before clipping."""
    losses, norms = [], []
    for batch in batches:
        with accelerator.accumulate(model):
            loss = model(batch).pow(2).mean()
            losses.append(loss.item())
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grads = [p.grad for p in model.parameters()]
                norms.append(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item())
                accelerator.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            optimizer.zero_grad()
    return losses, norms


def _setup(accumulate=1):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=accumulate)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # A scheduler replaces `step` on the optimizer instance, as in most real loops.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    return accelerator, model, optimizer


def test_loop_records_loss_and_the_norm_before_clipping_once():
    originals = _patched()
    accelerator, model, optimizer = _setup(accumulate=2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full")
    watch_accelerator(session)
    assert _patched() != originals
    losses, norms = _loop(accelerator, model, optimizer, torch.randn(8, 8, 4))
    session.close()
    records = sink.records
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    # Once, not twice: older Accelerate also goes through torch's clip_grad_norm_.
    assert [r["clip_grad_norm"] for r in records] == pytest.approx(norms, rel=1e-5)
    assert all(r["grad_norm"] == pytest.approx(0.05, rel=1e-3) for r in records)
    expected = [(a + b) / 2 for a, b in zip(losses[::2], losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in records] == pytest.approx(expected, rel=1e-5)


def test_closing_the_session_or_the_watch_restores_accelerate():
    originals = _patched()
    accelerator, model, optimizer = _setup()
    session = tensorquill.init(model, sink=tensorquill.MemorySink())
    watch = watch_accelerator(session, loss_name=None)
    watch.close()
    assert _patched() == originals

    sink = tensorquill.MemorySink()
    session2 = tensorquill.init(model, sink=sink)
    watch_accelerator(session2, loss_name=None)
    _loop(accelerator, model, optimizer, torch.randn(2, 8, 4))
    session.close()
    session2.close()
    assert "scalars" not in sink.records[0] or "train/loss" not in sink.records[0]["scalars"]
    assert _patched() == originals


def test_cached_methods_still_work_after_the_watch_closes():
    accelerator, model, optimizer = _setup()
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, clip_norm=False) as session:
        watch = watch_accelerator(session)
        backward = accelerator.backward
        clip = accelerator.clip_grad_norm_
        watch.close()
        backward(model(torch.ones(2, 4)).square().mean())
        assert clip(model.parameters(), 0.05).item() > 0
        optimizer.step()
    [record] = sink.records
    assert "train/loss" not in record.get("scalars", {})
    assert record.get("clip_grad_norm") is None


def test_another_models_accelerator_calls_are_not_recorded():
    accelerator, model, optimizer = _setup()
    other = nn.Linear(4, 1)
    other_optimizer = accelerator.prepare(torch.optim.SGD(other.parameters(), lr=0.01))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full")
    watch_accelerator(session)
    _loop(accelerator, other, other_optimizer, torch.randn(3, 8, 4))
    _loop(accelerator, model, optimizer, torch.randn(1, 8, 4))
    session.close()
    assert len(sink.records) == 1
    assert sink.records[0]["clip_grad_norm"] > 0


def test_a_single_tensor_is_clipped_as_accelerate_does_but_not_recorded():
    # Accelerate iterates a bare tensor into rows and returns 0, where torch returns the
    # real norm. TensorQuill must neither fail nor record that 0 as the step's norm.
    accelerator, model, optimizer = _setup()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full")
    watch_accelerator(session, loss_name=None)
    param = next(model.parameters())
    loss = model(torch.randn(4, 4)).pow(2).mean()
    accelerator.backward(loss)
    watched = accelerator.clip_grad_norm_(param, 1e9)
    optimizer.step()
    session.close()  # restores Accelerate's own method
    assert watched == accelerator.clip_grad_norm_(param, 1e9)  # what Accelerate itself returns
    optimizer.zero_grad()
    assert len(sink.records) == 1
    assert sink.records[0].get("clip_grad_norm") is None


def test_a_disabled_session_is_watched_without_touching_accelerate():
    """With capture off (`init(enabled=False)`), `watch_accelerator` wraps nothing, and the loop and the
    watch's and session's closes run as with a real session."""
    originals = _patched()
    accelerator, model, optimizer = _setup(accumulate=2)
    session = tensorquill.init(model, enabled=False)
    watch = watch_accelerator(session)
    assert _patched() == originals
    _loop(accelerator, model, optimizer, torch.randn(4, 8, 4))
    watch.close()
    session.close()
    assert _patched() == originals


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device: MPS (CUDA was not tried)")
def test_losses_on_two_devices_in_one_step_are_summed_without_raising():
    """AUDIT B-10: `Watch._add_loss` added a step's microbatch losses as given, so a one-element (not 0-dim) loss on
    the CPU and one on another device raised out of `Accelerator.backward`. The losses are made 0-dim first, which
    PyTorch adds across the CPU and a device, with no sync."""
    accelerator, model, optimizer = _setup(accumulate=2)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink)
    watch_accelerator(session)
    losses = []
    for device in ("cpu", "mps", "mps", "cpu"):
        with accelerator.accumulate(model):
            loss = model(torch.ones(2, 4)).sum()
            losses.append(loss.item())
            accelerator.backward(loss.to(device).reshape(1))
            optimizer.step()
            optimizer.zero_grad()
    session.close()
    assert [r["step"] for r in sink.records] == [0, 1]
    expected = [(a + b) / 2 for a, b in zip(losses[::2], losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in sink.records] == pytest.approx(expected, rel=1e-5)


def test_load_state_with_no_folder_records_the_folder_accelerate_picks(tmp_path):
    """With automatic checkpoint naming, `load_state()` with no folder loads the newest `checkpoint_<n>` under the
    project folder, and the watch records that folder as Accelerate's own load-state pre-hook hands it over
    (`register_load_state_pre_hook`, read in Accelerate 1.0.0 and 1.16.0): before Dec 10, 2026 nothing was recorded,
    so the resume checks and the tensor comparison never ran for such a load. The first attempt saves twice; the
    older checkpoint then loses its optimizer file, so a manifest of that folder would read the optimizer as not
    restored; the second attempt resumes with `load_state()` before its first step."""
    from accelerate.utils import ProjectConfiguration

    def attempt(start, steps, *, resume):
        torch.manual_seed(start)
        accelerator = Accelerator(cpu=True, project_config=ProjectConfiguration(
            project_dir=str(tmp_path), automatic_checkpoint_naming=True))
        model = nn.Linear(4, 1)
        optimizer = torch.optim.Adam(model.parameters(), 1e-2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.9)
        model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, run_id="accelerate-automatic-naming", sink=sink, heartbeat_seconds=None,
                                   start_step=start)
        watch = watch_accelerator(session, loss_name=None, data_wait=False)
        saved = []
        if resume:
            accelerator.load_state()
        for step in range(start, start + steps):
            optimizer.zero_grad()
            accelerator.backward(((model(torch.randn(8, 4)) - 1) ** 2).mean())
            optimizer.step()
            scheduler.step()
            if not resume and step in (3, 6):
                saved.append(accelerator.save_state())
        watch.close()
        session.close()
        return sink.records, saved

    first, saved = attempt(0, 8, resume=False)
    assert [Path(folder).name for folder in saved] == ["checkpoint_0", "checkpoint_1"]
    (tmp_path / "checkpoints" / "checkpoint_0" / "optimizer.bin").unlink()
    time.sleep(0.01)
    second, _ = attempt(7, 4, resume=True)
    loads = [(r["step"], r["checkpoint"]["load"]) for r in second if "load" in (r.get("checkpoint") or {})]
    assert [step for step, _ in loads] == [7]
    manifest = loads[0][1]
    assert set(manifest["components"]) == {"model", "optimizer", "scheduler", "rng"}
    assert manifest["tensors"]["state"] == "compared" and manifest["tensors"]["matched"] == 2
    evidence = ev.build_evidence(first + second)
    assert evidence["kind_checks"]["resume_incomplete"]["value"] == "checked"
    assert evidence["kind_checks"]["resume_incomplete"]["records"] == 3
    assert [i["kind"] for i in evidence["incidents"]] == []


def test_watch_accelerator_refuses_the_old_name_update_adapters_as_an_invented_keyword():
    """`watch_accelerator` takes a session and its own three keywords, none of `init`'s options: `update_adapters=`
    is refused there as a name it does not have, and nothing is wrapped."""
    originals = _patched()
    accelerator, model, optimizer = _setup()
    session = tensorquill.init(model, sink=tensorquill.MemorySink())
    said = {}
    try:
        for name in ("update_adapters", "made_up_option"):
            with pytest.raises(TypeError) as raised:
                watch_accelerator(session, **{name: {}})
            assert f"'{name}'" in str(raised.value)
            said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    finally:
        session.close()
    assert said["update_adapters"] == said["made_up_option"] and _patched() == originals
