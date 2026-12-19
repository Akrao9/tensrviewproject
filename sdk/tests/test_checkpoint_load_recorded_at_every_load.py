"""What the capture records of a checkpoint load, at any load (lane H1, round 2, Dec 5, 2026).

1. The optimizer snapshot (`checkpoint.optimizer`: entries before and after the step that follows, and the step
   counter after it) was taken once a process: at its first step when it started past step 0, else at its first load.
   A second load in one attempt was judged without it. It is now taken at the step after every load.
2. A load made after the last step, with no step to follow it (the Hugging Face `Trainer`'s
   `load_best_model_at_end`, which loads the best checkpoint after the last step and before `on_train_end`), was
   dropped at `close()`. It now goes on the newest step in memory, as a save after the last step does, with
   `after_step` naming that step.
3. A checkpoint folder's load reads `global_step` from its `trainer_state.json` (the Trainer's own count of optimizer
   steps done, the step it resumes at) as the manifest's counter, so a load inside an attempt has its position.
4. The Hugging Face callback records the `load_best_model_at_end` load, a load inside the attempt, and the evidence
   names a tensor the best checkpoint's weights lack.
"""

from __future__ import annotations

import copy
import json
import time

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.sink import MemorySink


def _session(model, **kwargs):
    sink = MemorySink()
    return sink, tensorquill.init(model, run_id="h1", sink=sink, heartbeat_seconds=None, **kwargs)


def _train(model, optimizer, session, steps, loads=()):
    for step in range(steps):
        if step in loads:
            state = {"model": {k: v.clone() for k, v in model.state_dict().items()}}
            session.checkpoint(state, event="load", model_state=state["model"])
        model(torch.randn(3, 4)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()


def test_every_load_in_one_attempt_records_the_optimizer_snapshot():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    sink, session = _session(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    _train(model, optimizer, session, 30, loads=(10, 20))
    session.close()
    loads = [r for r in sink.records if "load" in (r.get("checkpoint") or {})]
    assert [r["step"] for r in loads] == [10, 20]
    assert [r["checkpoint"].get("optimizer") for r in loads] == [
        {"entries_before": 2, "entries_after": 2, "step_after": 11.0},
        {"entries_before": 2, "entries_after": 2, "step_after": 21.0}]


def test_a_session_started_past_step_0_records_the_snapshot_at_its_first_step_and_at_each_load():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    sink, session = _session(model, start_step=100)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    _train(model, optimizer, session, 10, loads=(5,))
    session.close()
    snapshots = {r["step"]: r["checkpoint"]["optimizer"] for r in sink.records if "optimizer" in (r.get("checkpoint") or {})}
    assert sorted(snapshots) == [100, 105] and snapshots[105]["step_after"] == 6.0


def test_a_load_after_the_last_step_goes_on_that_step_with_after_step():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    sink, session = _session(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    _train(model, optimizer, session, 5)
    state = {"model": {k: v.clone() for k, v in model.state_dict().items() if k != "bias"}}
    session.checkpoint(state, event="save")
    session.checkpoint(state, event="load", model_state=state["model"])
    session.close()
    last = sink.records[-1]
    assert last["step"] == 4
    assert last["checkpoint"]["save"]["after_step"] == 4
    load = last["checkpoint"]["load"]
    assert load["after_step"] == 4 and load["tensors"]["missing"] == {"count": 1, "names": ["bias"]}
    assert "optimizer" not in last["checkpoint"]  # no step follows the load: no snapshot


def test_a_folder_load_reads_the_trainers_global_step(tmp_path):
    folder = tmp_path / "checkpoint-7"
    folder.mkdir()
    (folder / "trainer_state.json").write_text(json.dumps({"global_step": 7, "epoch": 0.5}))
    (folder / "optimizer.pt").write_bytes(b"")
    sink, session = _session(nn.Linear(4, 2), auto_step=False)
    session.checkpoint_files(folder, event="load")
    session.step()
    session.checkpoint_files(folder, event="save")
    session.step()
    session.close()
    load = sink.records[0]["checkpoint"]["load"]
    assert load["counters"] == {"global_step": 7}
    assert "counters" not in sink.records[0]["checkpoint"]["save"]  # a save (on the step it follows) opens no file


@pytest.mark.parametrize("state", ['{"global_step": true}', '{"global_step": -1}', "[1]", "not json", '{"epoch": 1}'])
def test_a_trainer_state_that_gives_no_whole_step_gives_no_counter(tmp_path, state):
    folder = tmp_path / "checkpoint-7"
    folder.mkdir()
    (folder / "trainer_state.json").write_text(state)
    sink, session = _session(nn.Linear(4, 2), auto_step=False)
    session.checkpoint_files(folder, event="load")
    session.step()
    session.close()
    assert "counters" not in sink.records[0]["checkpoint"]["load"]


@pytest.mark.parametrize("kind", ["deep", "large", "fifo"])
def test_a_trainer_state_that_cannot_be_read_never_raises_into_training(tmp_path, kind):
    """A `trainer_state.json` nested past the parser's depth, one past the 1 MiB read, and a FIFO in its place: the load
    is recorded with no counter, nothing is raised and nothing waits, with every warning an error."""
    import os
    import warnings

    folder = tmp_path / "checkpoint-7"
    folder.mkdir()
    state = folder / "trainer_state.json"
    if kind == "deep":
        state.write_text("[" * 200_000 + "]" * 200_000)
    elif kind == "large":
        state.write_text(json.dumps({"global_step": 7, "log_history": ["x" * 1024] * 2048}))
    else:
        os.mkfifo(state)
    sink, session = _session(nn.Linear(4, 2), auto_step=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session.checkpoint_files(folder, event="load")
        session.step()
        session.close()
    assert "counters" not in sink.records[0]["checkpoint"]["load"]


@pytest.mark.parametrize("where, why", [("missing", "missing"), ("a-file", "unreadable"), ("s3://bucket/step3", "remote"),
                                        ("other", "layout")])
def test_a_folder_whose_contents_are_not_read_is_recorded_with_why_also_without_its_text(tmp_path, where, why):
    """Without `record_folder` a folder that is not there, cannot be listed, is named by a URL or holds none of the
    names a checkpoint folder is read from is still recorded, as with it, with no component and `contents` saying
    why; only the folder's text is left off. Before, a folder that could not be listed recorded nothing."""
    (tmp_path / "a-file").write_text("not a folder")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("")
    folder = where if "://" in where else str(tmp_path / where)
    model = nn.Linear(4, 2)
    sink, session = _session(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    _train(model, optimizer, session, 2)
    session.checkpoint_files(folder, event="save")
    _train(model, optimizer, session, 1)
    session.close()
    (save,) = [r["checkpoint"]["save"] for r in sink.records if "save" in (r.get("checkpoint") or {})]
    assert save["components"] == {} and save["contents"] == {"state": "unavailable", "why": why}
    assert "folder" not in save


@pytest.mark.parametrize("given, kept, removed, hidden", [
    ("s3://key:secret@bucket/run/step3", "s3://bucket/run/step3", ["userinfo"], ["secret"]),
    ("https://user@host:8443/ckpt?sig=abc#x", "https://host:8443/ckpt", ["userinfo", "query", "fragment"], ["sig="]),
    ("gs://bucket/run/step2", "gs://bucket/run/step2", None, []),
    ("s3://us@er:p@ss:w@bucket/run", "s3://bucket/run", ["userinfo"], ["us@er", "p@ss"]),
    ("s3://user%40x:p%2Fsecret%3A@bucket/run", "s3://bucket/run", ["userinfo"], ["secret", "user%40x"]),
    ("s3://AKIAKEY:wJal/secret/K7MD@bucket/run/step0", "s3://bucket/run/step0", ["userinfo_or_path"],
     ["AKIAKEY", "wJal", "secret", "K7MD"]),
    ("s3://user:se?cret@bucket/run", "s3://", ["unsplit"], ["user:se", "cret"]),
    ("s3://user:se#cret@bucket/run", "s3://", ["unsplit"], ["user:se", "cret"]),
    ("s3://bucket/run@v2/step0", "s3://v2/step0", ["userinfo_or_path"], ["bucket/run"]),
    ("https://storage.googleapis.com/b/step3?GoogleAccessId=svc@proj.iam.gserviceaccount.com&Expires=1&Signature=S1G",
     "https://", ["unsplit"], ["svc@", "proj.iam", "Signature", "S1G"]),
    ("https://host/p#u5er@T0KEN", "https://", ["unsplit"], ["u5er", "T0KEN"]),
    (" s3://key:secret@bucket/run", "s3://bucket/run", ["userinfo"], ["key", "secret"]),
    ("\ns3://key:secret@bucket/run", "s3://bucket/run", ["userinfo"], ["key", "secret"]),
    ("\t\x1f s3://key:secret@bucket/run", "s3://bucket/run", ["userinfo"], ["key", "secret"]),
    ("s\n3://key:secret@bucket/run", "s3://bucket/run", ["userinfo"], ["key", "secret"]),
    ("\ufeffs3://key:secret@bucket/run", "\ufeffs3://bucket/run", ["userinfo_or_path"], ["key", "secret"]),
    ("'s3://key:secret@bucket/run'", "'s3://bucket/run'", ["userinfo_or_path"], ["key", "secret"]),
    ("s3:\n//key:secret@bucket/run", "s3://bucket/run", ["userinfo"], ["key", "secret"]),
    ("s3:/\t/key:secret@bucket/run", "s3://bucket/run", ["userinfo"], ["key", "secret"]),
], ids=["userinfo", "all-three", "none", "at-and-colon-in-the-secret", "percent-encoded", "slash-in-the-secret",
        "question-mark-in-the-secret", "hash-in-the-secret", "at-in-the-path", "at-in-the-query", "at-in-the-fragment",
        "a-space-first", "a-newline-first", "a-tab-and-a-control-character-first", "a-newline-in-the-scheme",
        "a-byte-order-mark-first", "in-quotes", "a-newline-in-the-separator", "a-tab-in-the-separator"])
def test_a_urls_userinfo_query_and_fragment_are_taken_out_of_the_folder_on_the_record(given, kept, removed, hidden):
    """`record_folder=True` writes a URL folder without its userinfo, query and fragment, which can hold a key, a
    password or a signed token, and names what was taken out (`folder_removed`); a URL without them is written as
    given. A secret may hold any character, `@`, `:`, `/`, `?`, `#` and percent-encoding included. Where the last `@`
    is past the URL's authority and before its query and fragment, the text cannot be told from a path that holds
    one, so all of it up to that `@` is taken out and named `userinfo_or_path`; where it is in the query or the fragment,
    neither what comes before it nor what follows is safe, and the scheme alone is kept (`unsplit`)."""
    model = nn.Linear(4, 2)
    sink, session = _session(model, auto_step=False)
    session.checkpoint_files(given, event="save", record_folder=True)
    session.step()
    session.close()
    save = sink.records[0]["checkpoint"]["save"]
    assert (save["folder"], save.get("folder_removed")) == (kept, removed)
    assert [piece for piece in hidden if piece in json.dumps(sink.records)] == []


def test_a_load_after_the_last_step_that_cannot_be_kept_is_said_once():
    """No step in memory to carry it (none since an explicit flush), or a load already on that step: it is left out, as
    a save with no step is, and said once, never silently."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    sink, session = _session(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    _train(model, optimizer, session, 3, loads=(2,))
    state = {"model": {k: v.clone() for k, v in model.state_dict().items()}}
    session.checkpoint(state, event="load", model_state=state["model"])
    with pytest.warns(RuntimeWarning, match="checkpoint load"):
        session.close()


def test_a_manifest_holds_the_rates_the_sizes_and_each_optimizer():
    """Round 3: the scheduler's `_last_lr` and each optimizer group's `lr` (two lists of floats already in the dict, no
    tensor read), each optimizer's parameter count and state sizes, and with more than one optimizer each one's
    identity in order (`optimizers`). A ChainedScheduler, whose state holds `_last_lr` alone, is a scheduler."""
    from tensorquill.data import checkpoint_manifest

    torch.manual_seed(0)
    g, d = nn.Linear(4, 4), nn.Linear(4, 1)
    opt_g, opt_d = torch.optim.Adam(g.parameters(), 1e-3), torch.optim.SGD(d.parameters(), 0.1)
    chained = torch.optim.lr_scheduler.ChainedScheduler([torch.optim.lr_scheduler.ConstantLR(opt_g, 0.5, 5)])
    d(g(torch.randn(2, 4))).sum().backward()
    opt_g.step()
    opt_d.step()
    chained.step()
    manifest = checkpoint_manifest({"g": g.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                                    "sched": chained.state_dict()})
    assert manifest["components"]["scheduler"]["last_lr"] == [pytest.approx(5e-4)]
    assert [(o["key"], o["lr"], o["params"], o.get("sizes")) for o in manifest["optimizers"]] == [
        ("opt_g", [pytest.approx(5e-4)], 2, [16, 4]), ("opt_d", [0.1], 2, None)]


def test_every_optimizer_is_snapshot_at_the_step_after_a_load_of_a_checkpoint_holding_several():
    torch.manual_seed(0)

    class Gan(nn.Module):
        def __init__(self):
            super().__init__()
            self.g, self.d = nn.Linear(4, 4), nn.Linear(4, 1)

    model = Gan()
    sink, session = _session(model)
    opt_g, opt_d = torch.optim.Adam(model.g.parameters(), 1e-3), torch.optim.Adam(model.d.parameters(), 1e-3)
    for step in range(6):
        if step == 4:
            state = {"model": model.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()}
            session.checkpoint(copy.deepcopy(state), event="load", model_state=state["model"])
        z = torch.randn(8, 4)
        opt_d.zero_grad()
        model.d(model.g(z).detach()).mean().backward()
        opt_d.step()
        opt_g.zero_grad()
        (-model.d(model.g(z)).mean()).backward()
        opt_g.step()
    session.close()
    [record] = [r for r in sink.records if "load" in (r.get("checkpoint") or {})]
    taken = record["checkpoint"]["optimizers"]
    assert sorted((t["sizes"], t["step_after"], t["entries_before"]) for t in taken) == [
        ([4, 1], 5.0, 2), ([16, 4], 5.0, 2)]


@pytest.mark.parametrize("taken", ["copied", "live"])
def test_a_checkpoint_dict_that_is_the_trainings_own_is_said_at_the_call(taken):
    """`shares_live`: optimizer-state tensors that ARE the live optimizer's and model tensors on a live parameter's
    storage, counted at `checkpoint()` (a save or a load) with no value read."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    sink, session = _session(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(3):
        model(torch.randn(3, 4)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        if step == 1:
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            session.checkpoint(copy.deepcopy(state) if taken == "copied" else state, event="save")
    session.close()
    [save] = [r["checkpoint"]["save"] for r in sink.records if "save" in (r.get("checkpoint") or {})]
    if taken == "copied":
        assert "shares_live" not in save
    else:
        assert save["shares_live"] == {"optimizer": 6}  # the model's tensors are not counted (round 3, second look)


def test_the_saves_a_rank_keeps_are_bounded_and_slim():
    """Round 3: 10,000 saves cost 15.6 MB of state at 9b6897bc (each manifest kept whole); the state keeps the newest
    `SAVES_KEPT` (4,096), each its components' identities, counters and optimizers, no key lists or names."""
    from tensorquill.data_checks import SAVES_KEPT, ResumeState

    state = ResumeState(0)
    for step in range(10_000):
        save = {"components": {"model": {"tensors": 4, "keys_hash": "x" * 16, "keys": ["model"] * 50},
                               "optimizer": {"entries": 2, "step": float(step + 1), "keys": ["optimizer"]}},
                "after_step": step}
        state.row(1, step, {"step": step, "checkpoint": {"save": save}})
    assert len(state.saves) == SAVES_KEPT == 4096
    assert state.saves[-1] == (9999, {"components": {"model": {}, "optimizer": {"entries": 2, "step": 10000.0}}})


def test_the_trainers_load_of_the_best_model_at_the_end_is_recorded_and_judged(tmp_path):
    """`load_best_model_at_end`: the Trainer loads the best checkpoint's weights after the last step
    (`_load_best_model`, before `on_train_end`). Each saved `model.safetensors` here lost a tensor, as an
    adapter-only or a partly written save can: the load is recorded on the last step and named."""
    transformers = pytest.importorskip("transformers")
    from safetensors import safe_open
    from safetensors import torch as safetensors_torch

    from tensorquill.integrations.huggingface import TensorQuillCallback

    config = transformers.LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                      num_attention_heads=2, num_key_value_heads=2, vocab_size=32)
    dropped = "model.layers.0.mlp.down_proj.weight"

    class Data(torch.utils.data.Dataset):
        def __len__(self):
            return 16

        def __getitem__(self, i):
            ids = torch.randint(0, 32, (8,), generator=torch.Generator().manual_seed(i))
            return {"input_ids": ids, "labels": ids}

    class Drop(transformers.TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            weights = tmp_path / "out" / f"checkpoint-{state.global_step}" / "model.safetensors"
            with safe_open(str(weights), framework="pt") as f:
                kept = {k: f.get_tensor(k) for k in f.keys() if k != dropped}
            safetensors_torch.save_file(kept, str(weights), metadata={"format": "pt"})

    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"), max_steps=4, save_steps=2, eval_steps=2, eval_strategy="steps",
        load_best_model_at_end=True, metric_for_best_model="loss", per_device_train_batch_size=8,
        per_device_eval_batch_size=8, report_to=[], use_cpu=True, logging_steps=1, disable_tqdm=True)
    torch.manual_seed(0)
    trainer = transformers.Trainer(model=transformers.LlamaForCausalLM(config), args=args, train_dataset=Data(),
                                   eval_dataset=Data(), callbacks=[TensorQuillCallback(sink=sink, run_id="h1-best"),
                                                                   Drop()])
    trainer.train()
    best = trainer.state.best_model_checkpoint
    assert best is not None
    last = [r for r in sink.records if r.get("seq") is None][-1]  # a scalar-only record (`seq`) is no step
    assert "load" in (last.get("checkpoint") or {}), [(r.get("step"), r.get("seq"), sorted(r)) for r in sink.records[-3:]]
    load = last["checkpoint"]["load"]
    assert load["after_step"] == last["step"] and load["counters"] == {"global_step": int(best.rsplit("-", 1)[1])}
    assert load["tensors"]["missing"] == {"count": 1, "names": [dropped]}
    evidence = ev.build_evidence(sink.records)
    [hit] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    assert hit["changes"][-1]["step"] == last["step"]
    assert {"component": "model", "finding": "missing_tensors", "count": 1, "tensors": [dropped]} in hit["changes"][-1]["findings"]


@pytest.mark.parametrize("params", [5, torch.tensor([1, 2]), None, [torch.zeros(1)] * 3, (0, 1)],
                         ids=["int", "tensor", "none", "list", "tuple"])
def test_an_optimizers_parameters_are_counted_only_from_a_list_or_a_tuple(params):
    """Round 5 (the fourth review): `len` of a group's params that is no list or tuple may raise, and `checkpoint()`
    must not; such a group counts no parameter, and the manifest is still written."""
    from tensorquill.data import checkpoint_manifest

    manifest = checkpoint_manifest({"optimizer": {"state": {}, "param_groups": [{"params": params, "lr": 0.1}]}})
    expected = len(params) if isinstance(params, (list, tuple)) else 0
    assert manifest["components"]["optimizer"]["params"] == expected


@pytest.mark.parametrize("event", ["save", "load"])
def test_a_manifest_that_raises_does_not_raise_out_of_checkpoint(monkeypatch, event):
    """Round 5: the manifest is made inside the same guard as the identity code, so nothing in it can raise into the
    training; the checkpoint is then not recorded."""
    import tensorquill.capture as capture
    from tensorquill.sink import MemorySink

    def raises(*args, **kwargs):
        raise RuntimeError("a manifest that fails")

    monkeypatch.setattr(capture, "checkpoint_manifest", raises)
    monkeypatch.setattr(capture, "load_manifest", raises)
    model = torch.nn.Linear(2, 2)
    session = tensorquill.init(model, run_id="h1-r5", sink=MemorySink(), heartbeat_seconds=None)
    try:
        session.checkpoint({"model": model.state_dict()}, event=event)
    finally:
        session.close()


def test_a_tensors_number_is_dropped_when_it_is_freed():
    """The optimizer state's tensors are numbered while they live (a finalizer drops the entry), so a new tensor at a
    freed one's address is a new number and the map does not grow with every copy (round 5)."""
    import gc
    import itertools

    from tensorquill.data import optimizer_state_id

    serials = ({}, itertools.count(1))
    state = {"optimizer": {"state": {0: {"step": torch.zeros(()), "exp_avg": torch.zeros(2)}}, "param_groups": []}}
    first = optimizer_state_id(state, serials)
    assert len(serials[0]) == 2 and optimizer_state_id(state, serials) == first
    del state
    gc.collect()
    assert serials[0] == {}


def test_a_learning_rate_on_a_device_is_never_read():
    """A rate held as a tensor is read only on the CPU and of one element (no device sync at a save, round 5)."""
    from tensorquill.data import _rates

    assert _rates([torch.tensor(0.1), 0.2]) == [pytest.approx(0.1), 0.2]
    assert _rates([torch.tensor(0.1, device="meta")]) is None
    assert _rates([torch.tensor([0.1, 0.2])]) is None


def test_an_optimizer_that_first_steps_after_the_window_closes_is_not_snapshot():
    """After a load of a checkpoint holding several optimizers each one's first step is snapshot until the lead's second
    step (lane H1, round 3); one that first steps later is no part of the load, and no row carries a snapshot of it."""
    torch.manual_seed(0)
    model = torch.nn.ModuleDict({"g": torch.nn.Linear(2, 2), "d": torch.nn.Linear(2, 1)})
    sink = MemorySink()
    session = tensorquill.init(model, run_id="h1-r5-window", sink=sink, heartbeat_seconds=None)
    lead = torch.optim.Adam(model["g"].parameters(), 1e-3)
    late = torch.optim.Adam(model["d"].parameters(), 1e-3)
    for step in range(8):
        if step == 3:
            state = copy.deepcopy({"model": model.state_dict(), "g": lead.state_dict(), "d": late.state_dict()})
            session.checkpoint(state, event="load", model_state=state["model"])
        lead.zero_grad()
        model["g"](torch.ones(1, 2)).sum().backward()
        lead.step()
        if step == 6:  # the lead stepped at 3 and 4 since the load: the window closed at its second step
            late.zero_grad()
            model["d"](torch.ones(1, 2)).sum().backward()
            late.step()
    session.close()
    carried = {r["step"]: len(r["checkpoint"]["optimizers"]) for r in sink.records
               if isinstance(r.get("checkpoint"), dict) and "optimizers" in r["checkpoint"]}
    assert carried == {3: 1}


def test_the_checkpoint_helpers_are_read_from_captures_own_namespace(tmp_path, monkeypatch):
    """`checkpoint()` and `checkpoint_files()` read `shares_live`, `optimizer_state_id`, `trainer_global_step` and
    `folder_tensor_coverage` from `tensorquill.capture`'s namespace, where the module's import block puts them with
    its other names from `.data` (Dec 10, 2026; before, each call imported them inside the method, which hid the
    dependency and left nothing in capture's namespace to replace). A replacement there is what a save and a folder
    load record."""
    from tensorquill import capture, data

    names = ("shares_live", "optimizer_state_id", "trainer_global_step", "folder_tensor_coverage")
    assert all(getattr(capture, name) is getattr(data, name) for name in names)
    monkeypatch.setattr(capture, "shares_live", lambda state, model, optimizers: {"optimizer": 99})
    monkeypatch.setattr(capture, "optimizer_state_id", lambda state, serials: "replaced")
    monkeypatch.setattr(capture, "trainer_global_step", lambda folder, names: 1234)
    monkeypatch.setattr(capture, "folder_tensor_coverage", lambda folder, model, names: {"state": "replaced"})
    folder = tmp_path / "checkpoint-7"
    folder.mkdir()
    (folder / "optimizer.pt").write_bytes(b"")
    model = nn.Linear(4, 2)
    sink, session = _session(model, auto_step=False)
    session.checkpoint({"model": model.state_dict()}, event="save")
    session.checkpoint_files(folder, event="load")
    session.step()
    session.close()
    checkpoint = sink.records[0]["checkpoint"]
    assert checkpoint["save"]["shares_live"] == {"optimizer": 99} and checkpoint["save"]["state_id"] == "replaced"
    assert checkpoint["load"]["counters"] == {"global_step": 1234}
    assert checkpoint["load"]["tensors"] == {"state": "replaced"}
