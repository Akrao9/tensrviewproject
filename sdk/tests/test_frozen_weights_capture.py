"""The frozen-parameter check (`frozen_check=`, row 126 of the 0.1.0 detector work, Dec 12, 2026): a parameter
expected to stay frozen whose value changed between two weight checks is `frozen_weights_changed`, dated to the window
between the last check that compared it and the first that saw it changed.

These tests run real capture on CPU: a frozen backbone with a trainable head, silent in-place writes under no_grad at a
sampled position, writes of the same values, equal-norm changes, tied and aliased parameters, a partial scope, the
declared transitions (unfreeze and refreeze, load_state_dict, a frozen_change block, a dtype change), a restart, a
BatchNorm's buffers, a refusal of sharded parameters, the cost bounds, the default left as it was, a compiled model and
python -W error. The reference for a change is an exact clone of every parameter, made in the test only (TRL's
before-and-after equality assertions, tests/test_grpo_trainer.py, test_train_vllm_and_peft)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture_options

KIND = "frozen_weights_changed"


class Backbone(nn.Module):
    """A frozen two-layer backbone and a trainable head."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32))
        self.head = nn.Linear(32, 1)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.backbone(x)).pow(2).mean()


def train(tmp_path: Path, model: nn.Module, steps: int = 12, at=None, name: str = "r", run_id: str = "frozen",
          **options):
    """Train `steps` steps with weight checks every 2 steps (on steps 1, 3, 5, ...), calling `at(step, session)`
    after each optimizer step; returns the records and the closed session."""
    path = tmp_path / f"{name}.jsonl"
    options.setdefault("frozen_check", True)
    options.setdefault("weights", 2)
    session = tensorquill.init(model, run_id=run_id, capture="full", every=4, sink=tensorquill.JsonlSink(path),
                               **options)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    g = torch.Generator().manual_seed(0)
    for step in range(steps):
        optimizer.zero_grad()
        model(torch.randn(8, 16, generator=g)).backward()
        optimizer.step()
        if at is not None:
            at(step, session)
    session.close()
    return tensorquill.load_records(path), session


def frozen_rows(records):
    return [r for r in records if "frozen_weights" in r]


def incident_of(evidence):
    return next((i for i in evidence["incidents"] if i["kind"] == KIND), None)


def model_and_clone(seed: int = 0):
    torch.manual_seed(seed)
    model = Backbone()
    return model, {n: p.detach().clone() for n, p in model.named_parameters()}


def test_a_healthy_frozen_backbone_with_a_trainable_head_is_checked_and_clean(tmp_path):
    model, before = model_and_clone()
    records, session = train(tmp_path, model)
    rows = frozen_rows(records)
    assert [r["step"] for r in rows] == [1, 3, 5, 7, 9, 11]
    first, later = rows[0]["frozen_weights"], [r["frozen_weights"] for r in rows[1:]]
    assert first["baselined"] == 4 and first["compared"] == 0 and first["baselined_why"] == {"first baseline": 4}
    assert all(f["compared"] == 4 and f["changed"] == 0 and "parameters" not in f for f in later)
    assert all(f["method"] == "sampled_positions_and_norm" and f["samples"] == 64 and f["watched"] == 4 for f in later)
    assert later[0]["positions"] == 64 * 2 + 32 * 2 and later[0]["elements"] == 16 * 32 + 32 + 32 * 32 + 32
    assert "sampled positions" in later[0]["limits"]
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]) != p.requires_grad, n
    evidence = tensorquill.build_evidence(records)
    assert incident_of(evidence) is None
    check = evidence["kind_checks"][KIND]
    assert check["value"] == "checked" and check["enough_history"] is True
    assert check["coverage"]["watched"] == 4 and check["coverage"]["compared_checks"] == 5
    assert evidence["run_state"]["state"] == "healthy"
    grads = [r for r in records if r.get("grad_norms")]
    assert grads and all(set(r["grad_norms"]) == {"head.weight", "head.bias"} for r in grads)


def test_a_silent_in_place_write_under_no_grad_at_a_sampled_position_is_found_in_its_window(tmp_path):
    model, before = model_and_clone()
    holder = {}

    def mutate(step, session):
        if step == 4:
            position = session._frozen_watch.positions_of("backbone.0.weight")[5]
            holder["position"] = position
            with torch.no_grad():
                model.backbone[0].weight.view(-1)[position] += 0.25

    records, _ = train(tmp_path, model, at=mutate)
    evidence = tensorquill.build_evidence(records)
    incident = incident_of(evidence)
    assert incident is not None
    assert (incident["step"], incident["since_step"]) == (5, 3)
    assert incident["parameters"] == ["backbone.0.weight"] and incident["rank"] == 0
    shown = incident["evidence"]["backbone.0.weight"]
    assert shown["positions_changed"] == 1 and shown["first_position"] == holder["position"]
    assert shown["max_abs_diff"] == pytest.approx(0.25, rel=1e-6) and shown["norm_changed"] is True
    assert incident["class"] == "invariant"
    later = [r["frozen_weights"] for r in frozen_rows(records) if r["step"] > 5]
    assert all(f["changed"] == 1 for f in later)
    for n, p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, before[n]) == (n != "backbone.0.weight")
    assert evidence["run_state"]["state"] == "unhealthy"
    assert "frozen" in tensorquill.evidence.incident_summary(evidence).lower()


def test_writing_the_same_values_moves_the_version_counter_and_finds_nothing(tmp_path):
    model, _ = model_and_clone()
    versions = {}

    def rewrite(step, session):
        if step == 4:
            weight = model.backbone[0].weight
            versions["before"] = weight._version
            with torch.no_grad():
                weight.copy_(weight.clone())
                weight.data[:] = weight.data.clone()
            versions["after"] = weight._version

    records, _ = train(tmp_path, model, at=rewrite)
    assert versions["after"] > versions["before"]
    assert incident_of(tensorquill.build_evidence(records)) is None


def test_an_equal_norm_change_at_sampled_positions_is_found_and_one_outside_them_is_a_stated_blind_spot(tmp_path):
    model, _ = model_and_clone()
    state = {}

    def swap(step, session):
        if step == 4:
            positions = session._frozen_watch.positions_of("backbone.2.weight")
            flat = model.backbone[2].weight.view(-1)
            a, b = positions[1], positions[7]
            with torch.no_grad():
                if flat[a] == flat[b]:
                    flat[b] += 1.0
                flat[a], flat[b] = flat[b].clone(), flat[a].clone()
            state["norm"] = torch.linalg.vector_norm(flat.double())
        if step == 8:
            positions = set(session._frozen_watch.positions_of("backbone.0.weight"))
            outside = next(i for i in range(16 * 32) if i not in positions)
            with torch.no_grad():
                model.backbone[0].weight.view(-1)[outside] *= -1.0

    records, _ = train(tmp_path, model, at=swap)
    evidence = tensorquill.build_evidence(records)
    incident = incident_of(evidence)
    assert incident is not None and incident["parameters"] == ["backbone.2.weight"]
    assert incident["evidence"]["backbone.2.weight"]["positions_changed"] == 2
    assert "backbone.0.weight" not in json.dumps(evidence["incidents"])
    assert "sign flip" in incident["limits"]


def test_a_change_outside_the_samples_that_moves_the_norm_is_found_without_a_position(tmp_path):
    model, _ = model_and_clone()

    def scale(step, session):
        if step == 6:
            positions = set(session._frozen_watch.positions_of("backbone.0.weight"))
            outside = next(i for i in range(16 * 32) if i not in positions)
            with torch.no_grad():
                model.backbone[0].weight.view(-1)[outside] += 3.0

    records, _ = train(tmp_path, model, at=scale)
    incident = incident_of(tensorquill.build_evidence(records))
    assert incident is not None and (incident["step"], incident["since_step"]) == (7, 5)
    shown = incident["evidence"]["backbone.0.weight"]
    assert shown["positions_changed"] == 0 and shown["norm_changed"] is True and "first_position" not in shown


def test_the_monitor_agrees_with_an_exact_clone_at_the_sampled_positions(tmp_path):
    """Every frozen tensor is cloned before training; after a change at one sampled position of two tensors and a
    same-value write to a third, the monitor names exactly the tensors whose sampled values differ from the clone."""
    model, before = model_and_clone(3)

    def change(step, session):
        if step == 2:
            watch = session._frozen_watch
            with torch.no_grad():
                model.backbone[0].bias.view(-1)[watch.positions_of("backbone.0.bias")[0]] -= 1.0
                model.backbone[2].weight.view(-1)[watch.positions_of("backbone.2.weight")[60]] *= 2.0
                model.backbone[2].bias.copy_(model.backbone[2].bias.clone())

    records, session = train(tmp_path, model, at=change)
    watch = session._frozen_watch
    reference = set()
    for n, p in model.named_parameters():
        if p.requires_grad:
            continue
        index = torch.tensor(watch.positions_of(n))
        if not torch.equal(p.detach().reshape(-1)[index], before[n].reshape(-1)[index]):
            reference.add(n)
    incident = incident_of(tensorquill.build_evidence(records))
    assert reference == {"backbone.0.bias", "backbone.2.weight"}
    assert set(incident["parameters"]) == reference and incident["step"] == 3


class Tied(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(20, 8)
        self.out = nn.Linear(8, 20, bias=False)
        self.out.weight = self.embed.weight
        self.embed.weight.requires_grad_(False)
        self.view = nn.Parameter(self.embed.weight.detach()[:4], requires_grad=False)
        self.mid = nn.Linear(8, 8)

    def forward(self, x):
        return self.out(self.mid(self.embed(x))).logsumexp(-1).mean()


def test_tied_and_aliased_frozen_parameters_are_one_tensor_and_one_sharing_trainable_storage_is_refused(tmp_path):
    model = Tied()
    model.mid_shadow = nn.Parameter(model.mid.weight.detach(), requires_grad=False)
    path = tmp_path / "tied.jsonl"
    session = tensorquill.init(model, run_id="tied", capture="full", weights=1, every=4, frozen_check=True,
                               sink=tensorquill.JsonlSink(path))
    watch = session._frozen_watch
    names = {e.name: e.aliases for e in watch.entries}
    assert names == {"embed.weight": ["out.weight"], "view": []}
    assert "trainable parameter 'mid.weight'" in watch.refused["mid_shadow"]
    optimizer = torch.optim.SGD(model.mid.parameters(), lr=0.1)
    for step in range(6):
        optimizer.zero_grad()
        model(torch.arange(4).reshape(2, 2)).backward()
        optimizer.step()
        if step == 2:
            with torch.no_grad():
                model.out.weight.view(-1)[watch.positions_of("out.weight")[0]] += 1.0
    session.close()
    records = tensorquill.load_records(path)
    first = frozen_rows(records)[0]["frozen_weights"]
    assert first["refused"] == {"mid_shadow": watch.refused["mid_shadow"]} and first["refused_count"] == 1
    evidence = tensorquill.build_evidence(records)
    incident = incident_of(evidence)
    assert incident is not None and incident["step"] == 3
    assert set(incident["parameters"]) == {"embed.weight", "view"}, "view overlaps the rows of embed.weight it holds"
    assert evidence["kind_checks"][KIND]["coverage"]["refused_count"] == 1


def test_a_partial_scope_watches_only_its_names_and_names_a_pattern_that_matched_nothing(tmp_path):
    model, _ = model_and_clone()

    def mutate(step, session):
        if step == 4:
            with torch.no_grad():
                model.backbone[2].weight.add_(1.0)

    records, session = train(tmp_path, model, at=mutate, frozen_check=["backbone.0.*", "decoder.*", "head.weight"])
    watch = session._frozen_watch
    assert [e.name for e in watch.entries] == ["backbone.0.weight", "backbone.0.bias"]
    assert watch.refused == {"head.weight": "trainable at init: the check watches frozen parameters only"}
    first = frozen_rows(records)[0]["frozen_weights"]
    assert first["unmatched"] == ["decoder.*"] and first["watched"] == 2
    assert incident_of(tensorquill.build_evidence(records)) is None


def test_unfreezing_training_and_freezing_again_between_checks_takes_a_new_baseline(tmp_path):
    model, _ = model_and_clone()

    def cycle(step, session):
        if step == 3:
            model.backbone[2].weight.requires_grad_(True)
        if step == 4:
            with torch.no_grad():
                model.backbone[2].weight.add_(0.1)
            model.backbone[2].weight.requires_grad_(False)
            model.backbone[2].weight.grad = None

    records, _ = train(tmp_path, model, at=cycle)
    rows = {r["step"]: r["frozen_weights"] for r in frozen_rows(records)}
    assert rows[5]["baselined_why"] == {"frozen again after being trainable": 1}
    assert incident_of(tensorquill.build_evidence(records)) is None


def test_a_parameter_trainable_at_a_check_is_left_out_until_it_is_frozen_again(tmp_path):
    model, _ = model_and_clone()

    def cycle(step, session):
        if step == 2:
            model.backbone[0].bias.requires_grad_(True)
        if step == 6:
            model.backbone[0].bias.requires_grad_(False)

    records, _ = train(tmp_path, model, at=cycle)
    rows = {r["step"]: r["frozen_weights"] for r in frozen_rows(records)}
    assert rows[3]["left_out"] == {"backbone.0.bias": "trainable"} and rows[3]["compared"] == 3
    assert rows[7]["baselined_why"] == {"frozen again after being trainable": 1}
    assert incident_of(tensorquill.build_evidence(records)) is None


def test_load_state_dict_a_dtype_change_and_the_declared_transitions_take_new_baselines(tmp_path):
    model, _ = model_and_clone()
    other = Backbone()

    def lifecycle(step, session):
        if step == 2:
            model.load_state_dict(other.state_dict())
        if step == 4:
            with session.frozen_change("adapter merge"):
                with torch.no_grad():
                    model.backbone[0].weight.add_(0.5)
            with torch.no_grad():
                model.backbone[0].weight.sub_(0.25)
            session.rebaseline_frozen("restored by hand")
        if step == 6:
            model.backbone[2].bias.data = model.backbone[2].bias.data.double().float().clone()
        if step == 8:
            with session.frozen_change("generation with merged weights"):
                with torch.no_grad():
                    model.backbone[2].weight.add_(1.0)
                state = session._frozen_watch.declared
                assert state == "generation with merged weights"

    records, _ = train(tmp_path, model, at=lifecycle)
    rows = {r["step"]: r["frozen_weights"] for r in frozen_rows(records)}
    assert rows[3]["baselined_why"] == {"load_state_dict": 4}
    assert rows[5]["baselined_why"] == {"declared: adapter merge": 4} or rows[5]["baselined_why"] == {
        "declared: restored by hand": 4}
    assert rows[7]["baselined_why"] == {"its storage changed": 1}
    assert rows[9]["baselined_why"] == {"declared: generation with merged weights": 4}
    assert incident_of(tensorquill.build_evidence(records)) is None


def test_a_check_inside_a_declared_block_compares_nothing_and_says_so(tmp_path):
    model, _ = model_and_clone()
    holder = {}

    def open_block(step, session):
        if step == 2:
            holder["block"] = session.frozen_change("long merge")
            holder["block"].__enter__()
        if step == 4:
            holder["block"].__exit__(None, None, None)

    records, _ = train(tmp_path, model, at=open_block)
    rows = {r["step"]: r["frozen_weights"] for r in frozen_rows(records)}
    assert rows[3]["declared"] == "long merge" and rows[3]["compared"] == 0
    assert rows[5]["baselined_why"] == {"declared: long merge": 4}


def test_a_restart_takes_a_new_baseline_and_a_change_after_it_is_dated_in_the_new_attempt(tmp_path):
    torch.manual_seed(0)
    model = Backbone()
    path = tmp_path / "restart.jsonl"
    for attempt, (start, change_at) in enumerate(((0, None), (12, 15))):
        if attempt == 1:
            resumed = Backbone()
            resumed.load_state_dict(model.state_dict())
            with torch.no_grad():
                resumed.backbone[2].bias.add_(1.0)
            model = resumed
        session = tensorquill.init(model, run_id="restart", capture="full", weights=2, every=4, frozen_check=True,
                                   start_step=start, sink=tensorquill.JsonlSink(path))
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-2)
        for step in range(start, start + 8):
            optimizer.zero_grad()
            model(torch.randn(8, 16)).backward()
            optimizer.step()
            if step == change_at:
                with torch.no_grad():
                    model.backbone[0].bias.add_(1.0)
        session.close()
    records = tensorquill.load_records(path)
    attempts = sorted({r["attempt"] for r in records})
    assert len(attempts) == 2
    second = [r for r in frozen_rows(records) if r["attempt"] == attempts[1]]
    assert second[0]["frozen_weights"]["baselined"] == 4 and second[0]["frozen_weights"]["compared"] == 0
    incident = incident_of(tensorquill.build_evidence(records))
    assert incident is not None and incident["parameters"] == ["backbone.0.bias"]
    assert (incident["step"], incident["since_step"], incident["attempt"]) == (17, 15, attempts[1])


class Normed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(16)
        self.frozen = nn.Linear(16, 16)
        self.head = nn.Linear(16, 1)
        self.frozen.requires_grad_(False)
        self.bn.requires_grad_(False)

    def forward(self, x):
        return self.head(self.frozen(self.bn(x))).pow(2).mean()


def test_a_batchnorms_running_statistics_are_buffers_and_never_watched(tmp_path):
    torch.manual_seed(0)
    model = Normed()
    running = model.bn.running_mean.clone()
    records, session = train(tmp_path, model)
    assert not torch.equal(running, model.bn.running_mean)
    assert {e.name for e in session._frozen_watch.entries} == {"bn.weight", "bn.bias", "frozen.weight", "frozen.bias"}
    assert incident_of(tensorquill.build_evidence(records)) is None


def test_a_model_sharded_across_ranks_is_refused_and_the_kind_reads_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_options, "_sharded", lambda model: "FSDP2, fully_shard")
    model, _ = model_and_clone()
    with pytest.warns(RuntimeWarning, match="frozen-parameter check"):
        records, session = train(tmp_path, model)
    assert session._frozen_watch.entries == []
    unavailable = [r["frozen_weights"] for r in frozen_rows(records)]
    assert len(unavailable) == 1 and "sharded across ranks (FSDP2, fully_shard)" in unavailable[0]["unavailable"]
    assert unavailable[0]["refused_count"] == 4
    evidence = tensorquill.build_evidence(records)
    check = evidence["kind_checks"][KIND]
    assert check["value"] == "unavailable" and check["check"] == "frozen_weights"
    assert evidence["run_state"]["state"] == "degraded"


def test_a_flattened_fsdp1_parameter_makes_the_model_sharded_and_nothing_is_gathered(tmp_path):
    model, _ = model_and_clone()
    model.backbone[2].bias._fsdp_flattened = True
    with pytest.warns(RuntimeWarning, match="FSDP1"):
        records, session = train(tmp_path, model)
    assert session._frozen_watch.entries == [] and len(session._frozen_watch.refused) == 4
    assert "FSDP1" in frozen_rows(records)[0]["frozen_weights"]["unavailable"]
    assert tensorquill.build_evidence(records)["kind_checks"][KIND]["value"] == "unavailable"


def test_a_parameter_the_check_cannot_read_is_refused_by_name_and_the_rest_are_watched(tmp_path):
    model, _ = model_and_clone()
    model.empty = nn.Parameter(torch.zeros(0), requires_grad=False)
    model.wide = nn.Parameter(torch.zeros(3, dtype=torch.complex128), requires_grad=False)
    records, session = train(tmp_path, model)
    refused = session._frozen_watch.refused
    assert refused == {"empty": "it holds no elements",
                       "wide": "its element type (torch.complex128) is 16 bytes, which has no integer view"}
    assert frozen_rows(records)[-1]["frozen_weights"]["compared"] == 4
    check = tensorquill.build_evidence(records)["kind_checks"][KIND]
    assert check["value"] == "checked" and check["coverage"]["refused_count"] == 2
    assert check["coverage"]["refused"] == refused


def test_a_check_that_raises_turns_itself_off_and_training_goes_on(tmp_path, monkeypatch):
    from tensorquill import capture_frozen

    def broken(self, group):
        raise RuntimeError("planted")

    monkeypatch.setattr(capture_frozen.FrozenWatch, "_compare", broken)
    model, _ = model_and_clone()
    with pytest.warns(RuntimeWarning, match="turned the frozen-parameter check off at step 3"):
        records, _ = train(tmp_path, model)
    assert max(r["step"] for r in records) == 11
    rows = frozen_rows(records)
    assert [r["step"] for r in rows] == [1, 3] and "planted" in rows[1]["frozen_weights"]["unavailable"]
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"


def test_the_default_capture_is_unchanged_and_runs_nothing_new(tmp_path):
    def run(name, **options):
        torch.manual_seed(0)
        model = Backbone()
        path = tmp_path / f"{name}.jsonl"
        session = tensorquill.init(model, run_id="same", capture="full", weights=2, every=4,
                                   sink=tensorquill.JsonlSink(path), **options)
        optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
        g = torch.Generator().manual_seed(1)
        for _ in range(9):
            optimizer.zero_grad()
            model(torch.randn(8, 16, generator=g)).backward()
            optimizer.step()
        watch = session._frozen_watch
        session.close()
        return [json.loads(line) for line in path.read_text().splitlines()], watch, model

    plain, watch, model = run("plain")
    off, _, _ = run("off", frozen_check=False)
    assert watch is None and not any(m._load_state_dict_post_hooks for m in model.modules())
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("ts", "attempt", "step_time")} for r in rows]
    assert strip(plain) == strip(off) and not any("frozen_weights" in r for r in plain)


def test_the_options_are_checked_before_anything_changes(tmp_path):
    model = Backbone()
    for bad, error in ((1, TypeError), ("", ValueError), ([""], TypeError), (["a", 2], TypeError)):
        with pytest.raises(error):
            tensorquill.init(model, run_id="bad", frozen_check=bad, sink=tensorquill.MemorySink())
    for samples, error in ((0, ValueError), (5000, ValueError), (True, TypeError), (2.0, TypeError)):
        with pytest.raises(error):
            tensorquill.init(model, run_id="bad", frozen_check=True, frozen_samples=samples,
                             sink=tensorquill.MemorySink())
    assert not any(m._load_state_dict_post_hooks for m in model.modules())


class Wide(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(256, 256) for _ in range(n))
        self.head = nn.Linear(256, 1)
        self.layers.requires_grad_(False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x).mean()


@pytest.mark.parametrize("samples", [1, 64, 300])
def test_the_device_state_is_bounded_and_holds_no_copy_of_the_weights(tmp_path, samples):
    model = Wide(6)
    path = tmp_path / "wide.jsonl"
    session = tensorquill.init(model, run_id="wide", capture="full", weights=1, every=4, frozen_check=True,
                               frozen_samples=samples, sink=tensorquill.JsonlSink(path))
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(2, 256)).backward()
        optimizer.step()
    watch = session._frozen_watch
    session.close()
    tensors = len(watch.entries)
    assert tensors == 12
    held = watch.device_bytes()
    assert 0 < held <= tensors * (24 * samples + 24)
    frozen_bytes = sum(p.numel() * p.element_size() for p in model.layers.parameters())
    assert held < frozen_bytes / 10


def test_a_compiled_model_is_checked_and_a_change_is_found(tmp_path):
    torch._dynamo.reset()
    model, _ = model_and_clone()
    path = tmp_path / "compiled.jsonl"
    session = tensorquill.init(model, run_id="compiled", capture="full", weights=2, every=4, frozen_check=True,
                               sink=tensorquill.JsonlSink(path))
    compiled = torch.compile(model, backend="aot_eager")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-2)
    for step in range(10):
        optimizer.zero_grad()
        compiled(torch.randn(8, 16)).backward()
        optimizer.step()
        if step == 4:
            with torch.no_grad():
                model.backbone[0].weight.view(-1)[session._frozen_watch.positions_of("backbone.0.weight")[0]] += 1
    session.close()
    incident = incident_of(tensorquill.build_evidence(tensorquill.load_records(path)))
    assert incident is not None and incident["step"] == 5


def test_under_W_error_a_check_that_fails_leaves_training_running(tmp_path):
    script = tmp_path / "train.py"
    script.write_text(
        "import sys, torch\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from pathlib import Path\n"
        "from tensorquill import capture_frozen\n"
        "import test_frozen_weights_capture as t\n"
        "def broken(self, group):\n"
        "    raise RuntimeError('planted')\n"
        "capture_frozen.FrozenWatch._compare = broken\n"
        "torch.manual_seed(0)\n"
        f"records, _ = t.train(Path({str(tmp_path)!r}), t.Backbone())\n"
        "print(max(r['step'] for r in records), [r['frozen_weights'].get('unavailable', 'ok')[:40] "
        "for r in records if 'frozen_weights' in r])\n"
    )
    out = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", str(script)],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("11 ['ok', 'the check raised RuntimeError: planted'")
    assert "turned the frozen-parameter check off" in out.stderr


def test_the_example_passes_its_healthy_detected_and_unavailable_cases_on_the_cpu(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "frozen_weights_check.py"
    done = subprocess.run([sys.executable, str(script), "--out", str(tmp_path)], capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert [(c["case"], c["kind"], c["run_state"]) for c in verdict["cases"]] == [
        ("healthy", "checked", "healthy"), ("detected", "checked", "unhealthy"), ("unavailable", "unavailable", "degraded")]


VARYING = ("ts", "attempt", "step_time")


def _scaled_run(tmp_path, name, frozen, steps=12, inf_at=6, at=None):
    """Steps through a `GradScaler` on the CPU, the loss made infinite at `inf_at` so that step is skipped."""
    torch.manual_seed(0)
    model = Backbone()
    scaler = torch.amp.GradScaler("cpu")
    path = tmp_path / f"{name}.jsonl"
    session = tensorquill.init(model, run_id="scaled", capture="full", every=4, weights=2, scaler=scaler,
                               sink=tensorquill.JsonlSink(path), **({"frozen_check": True} if frozen else {}))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    g = torch.Generator().manual_seed(0)
    for step in range(steps):
        optimizer.zero_grad()
        loss = model(torch.randn(8, 16, generator=g))
        if step == inf_at:
            loss = loss * float("inf")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if at is not None:
            at(step, session)
    session.close()
    return tensorquill.load_records(path)


def test_with_the_option_on_a_record_gains_only_frozen_weights_and_no_scaler_field(tmp_path):
    on, _ = train(tmp_path, model_and_clone()[0], name="on")
    off, _ = train(tmp_path, model_and_clone()[0], name="off", frozen_check=False)
    strip = lambda rows, drop: [{k: v for k, v in r.items() if k not in VARYING + drop} for r in rows]
    assert strip(on, ("frozen_weights",)) == strip(off, ())
    assert not any(key in r for r in on for key in ("scaler_applied", "step_skipped", "grad_scale"))
    assert tensorquill.build_evidence(on)["kind_checks"]["loss_scale_trouble"]["value"] == "not_configured"


def test_beside_a_grad_scaler_the_scaler_fields_are_unchanged_and_a_change_is_still_found(tmp_path):
    on = _scaled_run(tmp_path, "on", True)
    off = _scaled_run(tmp_path, "off", False)
    strip = lambda rows, drop: [{k: v for k, v in r.items() if k not in VARYING + drop} for r in rows]
    assert strip(on, ("frozen_weights",)) == strip(off, ())
    assert [r["step"] for r in on if r.get("step_skipped")] == [6]
    assert [r["step"] for r in frozen_rows(on)] == [1, 3, 5, 7, 9, 11]
    assert all(r["frozen_weights"]["changed"] == 0 for r in frozen_rows(on)[1:])

    from tensorquill.capture_frozen import sample_positions

    def silent(step, session):
        if step == 4:
            weight = session._frozen_watch._model().backbone[0].weight
            with torch.no_grad():
                weight.view(-1)[sample_positions("backbone.0.weight", weight.numel(), 64)[0]] += 0.5

    found = incident_of(tensorquill.build_evidence(_scaled_run(tmp_path, "hit", True, at=silent)))
    assert found is not None and (found["since_step"], found["step"]) == (3, 5)
    assert found["evidence"]["backbone.0.weight"]["max_abs_diff"] == pytest.approx(0.5, rel=1e-6)


def test_a_position_past_two_to_the_24_is_named_exactly(tmp_path):
    """Positions travel as sample numbers and are mapped back on the host, so a tensor larger than a float32 can
    count is still named at the exact element."""
    from tensorquill.capture_frozen import sample_positions

    model, _ = model_and_clone()
    numel = 2 ** 25 + 1031
    model.big = nn.Parameter(torch.zeros(numel, dtype=torch.bfloat16), requires_grad=False)
    last = next(p for p in reversed(sample_positions("big", numel, 64)) if p > 2 ** 24 and p % 2)
    assert float(torch.tensor(last, dtype=torch.float32)) != last

    def write(step, session):
        if step == 4:
            with torch.no_grad():
                model.big[last] = 1.0

    records, _ = train(tmp_path, model, at=write)
    found = incident_of(tensorquill.build_evidence(records))
    assert found["parameters"] == ["big"] and found["evidence"]["big"]["first_position"] == last


def test_a_records_file_cut_inside_a_line_is_judged_as_the_lines_before_the_cut(tmp_path):
    def silent(step, session):
        if step == 4:
            with torch.no_grad():
                session._frozen_watch._model().backbone[0].weight.view(-1)[0] += 0.5

    records, _ = train(tmp_path, model_and_clone()[0], at=silent, name="whole")
    text = (tmp_path / "whole.jsonl").read_text()
    lines = text.splitlines(keepends=True)
    view = lambda e: ([i for i in e["incidents"] if i["kind"] == KIND], e["kind_checks"][KIND])
    for keep in range(1, len(lines)):
        cut = tmp_path / f"cut{keep}.jsonl"
        cut.write_text("".join(lines[:keep]) + lines[keep][: len(lines[keep]) // 2])
        read = tensorquill.load_records(cut)
        assert read == records[:keep]
        assert view(tensorquill.build_evidence(read)) == view(tensorquill.build_evidence(records[:keep]))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device on this machine")
def test_a_tensor_moved_to_another_device_takes_a_new_baseline_and_mps_compares_in_float32(tmp_path):
    model, _ = model_and_clone()

    def move(step, session):
        if step == 4:
            model.backbone.to("mps")
            model.head.to("mps")

    path = tmp_path / "mps.jsonl"
    session = tensorquill.init(model, run_id="mps", capture="full", every=4, weights=2, frozen_check=True,
                               sink=tensorquill.JsonlSink(path))
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(0)
    for step in range(12):
        device = next(model.parameters()).device
        optimizer.zero_grad()
        model(torch.randn(8, 16, generator=g).to(device)).backward()
        optimizer.step()
        move(step, session)
        if step == 8:
            with torch.no_grad():
                model.backbone[0].weight.view(-1)[0] += 0.5
    session.close()
    rows = frozen_rows(tensorquill.load_records(path))
    assert any("its device changed" in str(r["frozen_weights"].get("baselined_why")) or
               "device" in str(r["frozen_weights"].get("baselined_why")) for r in rows)
    found = incident_of(tensorquill.build_evidence(tensorquill.load_records(path)))
    assert found is not None and found["parameters"] == ["backbone.0.weight"] and found["step"] == 9


def test_the_example_counts_only_synchronizing_calls_and_says_why_a_case_failed():
    """The first `set_sync_debug_mode` of a process warns that the mode is a prototype; on a GPU (Dec 12, 2026) the
    example counted that notice as a synchronizing call of the training thread and failed its first case."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "frozen_weights_check", Path(__file__).resolve().parents[1] / "examples" / "frozen_weights_check.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    assert not example.is_sync_warning("Synchronization debug mode is a prototype feature and does not yet detect "
                                       "all synchronizing operations (Triggered internally at Module.cpp:1081.)")
    assert example.is_sync_warning("called a synchronizing CUDA operation")
    assert example.why_failed("healthy", "checked", "healthy", [], ["called a synchronizing CUDA operation"]) == [
        "1 synchronizing call on the training thread"]
    assert example.why_failed("healthy", "unavailable", "degraded", [], []) == ["the kind reads unavailable, not checked"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this machine")
@pytest.mark.parametrize("more", [[], ["--dtype", "bfloat16", "--compile", "inductor"]], ids=["eager", "bf16-inductor"])
def test_on_cuda_the_check_adds_no_synchronizing_call_to_the_training_thread(tmp_path, more):
    """The example's three cases on a GPU with the pinned flush, under `set_sync_debug_mode("warn")`: every
    synchronizing call the training thread makes is a failure, apart from the compiling step of a compiled model."""
    script = Path(__file__).resolve().parents[1] / "examples" / "frozen_weights_check.py"
    done = subprocess.run([sys.executable, str(script), "--out", str(tmp_path), "--device", "cuda", "--pinned-flush",
                           "--sync-debug", *more], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert all(c["ok"] and c["training_thread_syncs"] == [] for c in verdict["cases"])


class RealSize(nn.Module):
    """Frozen matrices of a language model's sizes (2.4 million and 0.9 million values) and a trainable head."""

    def __init__(self) -> None:
        super().__init__()
        self.wide = nn.ModuleList([nn.Linear(960, 2560, bias=False) for _ in range(6)])
        self.square = nn.ModuleList([nn.Linear(960, 960, bias=False) for _ in range(6)])
        self.head = nn.Linear(16, 1)
        for group in (self.wide, self.square):
            for p in group.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        return self.head(x).pow(2).mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this machine")
def test_on_cuda_unchanged_frozen_matrices_of_real_size_keep_their_norms_bits(tmp_path):
    """A frozen tensor nobody wrote to is never reported: the baseline's norm and each check's are taken by the same
    routine. Found on an RTX PRO 6000 Blackwell on Dec 13, 2026 (PyTorch 2.15.0): SmolLM2-360M with half its blocks
    frozen raised frozen_weights_changed at the second check on 18 of 144 tensors, no sampled position changed, because
    the baseline came from torch.linalg.vector_norm and the checks from torch._foreach_norm, which sum a tensor of
    millions of values in another order on CUDA and so differ in the last bits. The lane's tensors of a few thousand
    values agreed in both."""
    torch.manual_seed(0)
    model = RealSize().cuda()
    path = tmp_path / "wide.jsonl"
    session = tensorquill.init(model, run_id="wide", capture="full", every=4, weights=2, frozen_check=True,
                               sink=tensorquill.JsonlSink(path))
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-2)
    for _ in range(12):
        optimizer.zero_grad()
        model(torch.randn(8, 16, device="cuda")).backward()
        optimizer.step()
    session.close()
    records = tensorquill.load_records(path)
    rows = [r["frozen_weights"] for r in frozen_rows(records)]
    assert len(rows) == 6 and all(f["compared"] == 12 for f in rows[1:])
    assert [f["changed"] for f in rows[1:]] == [0] * 5
    evidence = tensorquill.build_evidence(records)
    assert incident_of(evidence) is None and evidence["kind_checks"][KIND]["value"] == "checked"
