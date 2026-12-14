"""Lane AI-2: the framework harnesses `lightning_check.py`, `trainer_ddp_check.py` and
`megatron_routing_check.py`, run on their CPU paths, and the comparisons they judge with.

A CPU run only shows that a harness starts, makes its comparisons and writes its files: the claims
are the GPU run's (Lightning's FSDP and Megatron's own `TopKRouter` cannot run here at all).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SDK = Path(__file__).resolve().parents[1]
EXAMPLES = SDK / "examples"
sys.path.insert(0, str(EXAMPLES))

import megatron_routing_check as mrc  # noqa: E402
from _ports import run_with_a_port  # noqa: E402

CLONE = mrc.DEFAULT_CLONE
needs_distributed = pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SDK / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    return env


def _run(args: list[str], cwd: Path, timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=cwd, env=_env(), capture_output=True, text=True, timeout=timeout)


@pytest.mark.parametrize("case,packages", [
    ("accelerate", ("accelerate",)),
    ("lightning", ("lightning",)),
    ("trainer", ("transformers", "accelerate")),
    ("trl", ("trl", "peft", "datasets", "transformers", "accelerate")),
])
def test_framework_resume_and_capture_parity(tmp_path, case, packages):
    for package in packages:
        pytest.importorskip(package)
    out = tmp_path / case
    done = _run([str(EXAMPLES / "framework_check.py"), "--case", case, "--device", "cpu",
                 "--out", str(out)], cwd=tmp_path)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    rank = out / "rank-0"
    result = json.loads((rank / "result.json").read_text())
    assert result["case"] == case and result["passed"] and result["device"] == "cpu"
    records = [json.loads(line) for line in (rank / "records.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(6))
    assert [r["step"] for r in records if "load" in r.get("checkpoint", {})] == [4]
    assert json.loads((rank / "evidence.json").read_text())["incidents"] == []
    if case == "lightning":
        offset = [json.loads(line) for line in (rank / "records-offset.jsonl").read_text().splitlines()]
        assert [r["step"] for r in offset] == result["offset_steps"] == list(range(100, 106))
        assert [r["step"] for r in offset if "load" in r.get("checkpoint", {})] == [104]


@needs_distributed
def test_deepspeed_zero2_records_the_engines_learning_rates(tmp_path):
    """The ZeRO-2 case on two CPU ranks, its warmup rates recorded as the ZeRO optimizer applied
    them across the resume. Runs only where DeepSpeed imports."""
    pytest.importorskip("deepspeed")
    import framework_check as fc

    out = tmp_path / "zero2"
    env = dict(_env(), DS_ACCELERATOR="cpu")
    done = run_with_a_port(
        lambda port: [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-addr",
                      "127.0.0.1", "--master-port", str(port), str(EXAMPLES / "framework_check.py"), "--case",
                      "deepspeed", "--device", "cpu", "--out", str(out)],
        cwd=tmp_path, env=env, timeout=300, folders=[tmp_path])
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    for rank in (0, 1):
        records = [json.loads(line) for line in (out / f"rank-{rank}" / "records.jsonl").read_text().splitlines()]
        assert [r["step"] for r in records] == list(range(6))
        assert [r["lr"] for r in records] == [[pytest.approx(fc.zero_rate(s), rel=1e-6)] for s in range(6)]
        assert len({r["lr"][0] for r in records}) == 5


# ---- Megatron's routing map ---------------------------------------------------------------------


def test_megatron_routing_cpu_compares_every_arm(tmp_path):
    out = tmp_path / "routing"
    assert mrc.main(["--cpu", "--out", str(out)]) == mrc.EXIT_PASS
    result = json.loads((out / "result.json").read_text())
    assert result["passed"] and result["megatron_router"] is False
    assert [a["arm"] for a in result["arms"]] == ["off", "on", "on-pad"]
    off, on, pad = result["arms"]
    assert off["totals"]["dropped"] == 0 and on["totals"]["dropped"] > 0 and pad["totals"]["padding"] > 0
    assert all((out / f"{arm}.jsonl").exists() for arm in ("off", "on", "on-pad"))
    expected = "executed from" if CLONE is not None else "inline copy"
    assert expected in result["router"]


def test_megatron_routing_cpu_position_policy(tmp_path):
    assert mrc.main(["--cpu", "--out", str(tmp_path / "r"), "--drop-policy", "position", "--steps", "3"]) == 0


@pytest.mark.skipif(CLONE is None, reason="no Megatron-LM clone beside the project")
def test_megatron_dropping_from_the_clone_equals_the_inline_copy():
    executed, origin = mrc.megatron_dropping(CLONE)
    assert origin.startswith("executed from")
    inline = mrc._inline_dropping()
    g = torch.Generator().manual_seed(0)
    for policy in ("probs", "position"):
        for pad in (False, True):
            logits = torch.randn(40, 8, generator=g)
            top = logits.topk(2, dim=1)
            probs = torch.zeros_like(logits).scatter(1, top.indices, top.values.softmax(-1))
            routing_map = torch.zeros_like(logits).int().scatter(1, top.indices, 1).bool()
            a = executed["apply_router_token_dropping"](probs, routing_map, 2, 0.75, policy, pad)
            b = inline["apply_router_token_dropping"](probs, routing_map, 2, 0.75, policy, pad)
            assert torch.equal(a[1], b[1]) and torch.equal(a[0], b[0])


def _judge_args(steps=1, seq=4, batch=1, experts=4, topk=1):
    return type("A", (), {"steps": steps, "seq": seq, "batch": batch, "experts": experts, "topk": topk})()


def test_megatron_judge_fails_when_the_record_disagrees_with_the_router():
    before = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    after = before.clone()
    after[3, 0] = False  # the router dropped token 3's assignment to expert 0
    probs = after.float()
    good = [{"step": 0, "moe": {"router": [2, 1, 0, 0]}, "moe_left_out": {"router": [0, 0, 0, 0]}}]
    assert mrc.judge("on", _judge_args(), good, [(probs, after)], [before], 1.0)["passed"]
    # Counting the dropped assignment, as a router hooked before its dropping would, is caught.
    bad = [{"step": 0, "moe": {"router": [3, 1, 0, 0]}, "moe_left_out": {"router": [0, 0, 0, 0]}}]
    result = mrc.judge("on", _judge_args(), bad, [(probs, after)], [before], 1.0)
    assert not result["passed"] and any("moe [3, 1, 0, 0] != kept [2, 1, 0, 0]" in f for f in result["failures"])


def test_megatron_judge_fails_when_dropping_on_drops_nothing():
    chosen = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool)
    records = [{"step": 0, "moe": {"router": [1, 1]}, "moe_left_out": {"router": [0, 0]}}]
    result = mrc.judge("on", _judge_args(seq=2, experts=2), records, [(chosen.float(), chosen)], [chosen], 1.0)
    assert not result["passed"] and any("dropping on" in f for f in result["failures"])


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the path taken without CUDA")
def test_megatron_router_path_without_cuda_says_what_is_missing(tmp_path, capsys):
    assert mrc.main(["--out", str(tmp_path / "r")]) == mrc.EXIT_MISSING
    assert "needs CUDA" in capsys.readouterr().out
    assert not (tmp_path / "r").exists()


# ---- Lightning ----------------------------------------------------------------------------------


@needs_distributed
def test_lightning_ddp_on_two_cpu_ranks(tmp_path):
    pytest.importorskip("lightning")
    pytest.importorskip("transformers")
    out = tmp_path / "lightning"
    done = _run([str(EXAMPLES / "lightning_check.py"), "--toy", "--devices", "2", "--steps", "120",
                 "--seed-step", "60", "--out", str(out)], cwd=tmp_path)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    result = json.loads((out / "result.json").read_text())
    assert result["passed"] and result["strategy"] == "DDPStrategy" and result["world_size"] == 2
    assert result["captures"] == ["lightning-check.rank0.jsonl", "lightning-check.rank1.jsonl"]
    assert all(r["spike"] == {"step": 60, "first": result["seeded_block"]} for r in result["ranks"].values())
    assert "All checks passed" in done.stdout


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks Lightning's refusal of FSDP without CUDA")
def test_lightning_fsdp_without_cuda_stops_with_lightnings_own_refusal(tmp_path):
    pytest.importorskip("lightning")
    pytest.importorskip("transformers")
    done = _run([str(EXAMPLES / "lightning_check.py"), "--toy", "--strategy", "fsdp", "--devices", "2",
                 "--steps", "60", "--seed-step", "50", "--out", str(tmp_path / "f")], cwd=tmp_path)
    assert done.returncode == 2, done.stdout[-2000:] + done.stderr[-2000:]
    assert "requires a GPU accelerator" in done.stdout


# ---- Hugging Face Trainer under DDP -------------------------------------------------------------


def _torchrun(tmp_path, *args):
    """The check under torchrun, run again on a new port when torchrun's agent found it taken (`_ports`)."""
    return run_with_a_port(
        lambda port: [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-addr",
                      "127.0.0.1", "--master-port", str(port), str(EXAMPLES / "trainer_ddp_check.py"), "--toy",
                      "--steps", "120", "--seed-step", "60", "--log-every", "10", "--probe-every", "40", *args],
        cwd=tmp_path, env=_env(), timeout=300, folders=[tmp_path])


@needs_distributed
@pytest.mark.parametrize("mode", [["--eager"], ["--backend", "aot_eager"]], ids=["eager", "aot_eager"])
def test_trainer_ddp_on_two_cpu_ranks(tmp_path, mode):
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    out = tmp_path / "trainer-ddp"
    done = _torchrun(tmp_path, *mode, "--out", str(out))
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    result = json.loads((out / "result.json").read_text())
    assert result["passed"] and result["world_size"] == 2 and result["distributed_type"] == "DistributedType.MULTI_CPU"
    assert result["captures"] == ["trainer-ddp-check.rank0.jsonl", "trainer-ddp-check.rank1.jsonl"]
    assert all(r["spike"]["step"] == 60 for r in result["ranks"].values())


@needs_distributed
def test_trainer_ddp_control_counts_the_same_wrapper_breaks_without_tensorquill(tmp_path):
    """The author's terms, Nov 22, 2026: the DDP wrapper's graph breaks are "documented as observed in
    both control and instrumented runs". The control run has no TensorQuill callback and no capture."""
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    results = {}
    for name, extra in (("control", ["--control"]), ("checked", [])):
        out = tmp_path / name
        done = _torchrun(tmp_path, "--backend", "aot_eager", *extra, "--out", str(out))
        assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
        results[name] = json.loads((out / "result.json").read_text())
    control, checked = results["control"], results["checked"]
    assert control["control"] is True and control["passed"] and control["tensorquill"] == "not attached"
    assert not list((tmp_path / "control").glob("*.jsonl"))  # nothing captured
    assert checked["control"] is False and checked["passed"]
    for rank in ("0", "1"):
        without, with_tq = control["ranks"][rank], checked["ranks"][rank]
        assert sum(without["ddp_wrapper_breaks"].values()) >= 1
        assert without["ddp_wrapper_breaks"] == with_tq["ddp_wrapper_breaks"]  # the same breaks, the same counts
        assert without["other_breaks"] == {} == with_tq["other_breaks"]


def test_trainer_ddp_control_cannot_be_eager(tmp_path):
    done = _run([str(EXAMPLES / "trainer_ddp_check.py"), "--toy", "--control", "--eager", "--out", str(tmp_path / "t")], cwd=tmp_path)
    assert done.returncode == 2 and "--control" in done.stderr


def test_trainer_ddp_refuses_one_process(tmp_path):
    done = _run([str(EXAMPLES / "trainer_ddp_check.py"), "--toy", "--out", str(tmp_path / "t")], cwd=tmp_path)
    assert done.returncode == 2 and "torchrun" in done.stderr


def test_skip_agreement_compares_each_step_with_accelerate():
    from trainer_ddp_check import skip_agreement

    records = [{"step": 0, "grad_scale": 65536.0}, {"step": 1, "grad_scale": 32768.0, "step_skipped": True},
               {"step": 2, "grad_scale": 32768.0}]
    assert skip_agreement(records, [False, True, False]) == []
    assert skip_agreement(records, [True, True, False]) == [
        "step 0: recorded step_skipped=False, Accelerate step_was_skipped=True"]
    assert skip_agreement(records[:2], [False, True, False]) == ["step 2: not recorded"]
    assert skip_agreement([{"step": 0}], [False]) == ["step 0: no grad_scale"]
    # An optimizer whose flag could not be read is unknown, never "not skipped".
    assert skip_agreement(records[:1], [None]) == ["step 0: Accelerate's step_was_skipped could not be read"]


def test_split_breaks_keeps_only_ddp_wrapper_breaks_apart():
    from trainer_ddp_check import split_breaks

    wrapper = "Attempted to call function marked as skipped\n  Explanation: ... `DistributedDataParallel._inside_ddp_forward` in"
    logger = "Unsupported method call\n  Explanation: Dynamo does not know how to trace method `set_runtime_stats_and_log` of class `Logger`"
    model = "Data-dependent branching\n  Explanation: in the model's forward"
    ddp, other = split_breaks({wrapper: 2, logger: 1, model: 1})
    assert ddp == {wrapper: 2, logger: 1} and other == {model: 1}


def test_mean_over_ranks():
    from trainer_ddp_check import mean_over_ranks

    assert mean_over_ranks([[1.0, 2.0, None], [3.0, "nan", 1.0]]) == [2.0, pytest.approx(float("nan"), nan_ok=True), None]


def test_lightning_expects_the_watched_wrapper_of_a_wrapped_block():
    # FSDP's per-layer wrap puts each decoder layer inside a wrapper, as `_fsdp_wrapped_module`; the
    # blocks TensorQuill watches are then the wrappers, and the spike is expected there.
    from lightning_check import watched_block
    from torch import nn

    class Wrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._fsdp_wrapped_module = inner

        def forward(self, x):
            return self._fsdp_wrapped_module(x)

    layers = [nn.Sequential(nn.Linear(4, 4), nn.ReLU()) for _ in range(4)]
    plain = nn.Module()
    plain.layers = nn.ModuleList(layers)
    assert watched_block(plain, layers[2]) == "layers.2"
    wrapped = nn.Module()
    wrapped.layers = nn.ModuleList(Wrapper(layer) for layer in layers)
    assert watched_block(wrapped, layers[2]) == "layers.2"
    assert watched_block(wrapped, nn.Linear(1, 1)) is None


HF_PACKAGES = {"trainer": ("transformers", "accelerate"), "trl": ("trl", "peft", "datasets", "transformers", "accelerate")}
CONTINUITY = [(True, "none"), (True, "repeat"), (True, "skip"), (True, "new"), (True, "second"), (True, "text"),
              (False, "new"), (False, "repeat")]


def _read_rank(out: Path, rank: int = 0) -> dict:
    folder = out / f"rank-{rank}"
    return dict(result=json.loads((folder / "result.json").read_text()),
                evidence=json.loads((folder / "evidence.json").read_text()),
                seen=json.loads((folder / "seen.json").read_text()),
                records=[json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()])


def _assert_continuity(run: dict, overlap: bool, fault: str, rank: int = 0, world: int = 1) -> None:
    """What the harness's own judge holds, read again from the files it wrote: the texts trained on, each attempt's steps
    and hashes, the rolled-back history and the finding at step 4."""
    import framework_check as fc
    from tensorquill.data import batch_hash
    from tensorquill.evidence import resolve_attempts

    args = type("A", (), {"overlap": overlap, "fault": fault, "rank": rank, "world": world})()
    assert [tuple(s[:3]) + (s[3],) for s in run["seen"]] == fc.expected_seen(args)
    records, evidence = run["records"], run["evidence"]
    first, second = list(dict.fromkeys(r["attempt"] for r in records))
    assert [r["step"] for r in records if r["attempt"] == first] == list(range(6 if overlap else 4))
    assert [r["step"] for r in records if r["attempt"] == second] == [4, 5]
    trained = {}
    for attempt, step, _, texts in run["seen"]:
        trained.setdefault((attempt, step), []).append([fc.text_of(attempt, fault, t) for t in texts])
    for r in records:
        assert r["data"]["batch_hash"] == batch_hash(*trained[int(r["attempt"] == second), r["step"]])
        assert r["data"]["batches"] == 2
    history = resolve_attempts(records)
    assert [(r["step"], r["attempt"]) for r in history] == [(s, first if s < 4 else second) for s in range(6)]
    found = [i for i in evidence["incidents"] if i["kind"] == "resume_data_mismatch"]
    listed = [n for n in evidence.get("not_checked", []) if n["check"] == "resume_data"]
    assert [i["kind"] for i in evidence["incidents"] if i["kind"] != "resume_data_mismatch"] == []
    wanted = fc.expected_resume(overlap, fault)
    if wanted is None:
        assert found == [] and listed == [] and run["result"]["not_checked"] == []
        assert evidence["kind_checks"]["resume_data_mismatch"]["value"] == "checked"
    elif wanted == "unavailable":
        assert found == [] and [n["step"] for n in listed] == [4]
        assert "drew the resumed batch nowhere" in listed[0]["reason"]
        assert evidence["kind_checks"]["resume_data_mismatch"]["value"] == "unavailable"
        assert evidence["run_state"]["state"] == "degraded"
    else:
        [incident] = found
        [change] = incident["changes"]
        assert incident["step"] == 4 and listed == []
        assert {k: change[k] for k in wanted} == wanted
        assert (change["attempt"], change["previous_attempt"]) == (second, first)
        resumed = next(r for r in records if r["attempt"] == second and r["step"] == 4)
        assert change["resumed_hash"] == resumed["data"]["batch_hash"]
        if overlap:
            replaced = next(r for r in records if r["attempt"] == first and r["step"] == 4)
            assert change["expected_hash"] == replaced["data"]["batch_hash"] != change["resumed_hash"]
    if overlap and fault == "text":
        at = {a: next(r for r in records if r["attempt"] == a and r["step"] == 4) for a in (first, second)}
        assert at[first]["data"]["batch_hash"] == at[second]["data"]["batch_hash"]
        texts = {a: [s[3] for s in run["seen"] if s[:2] == [a, 4]] for a in (0, 1)}
        assert texts[0] != texts[1]


@pytest.mark.parametrize("overlap,fault", CONTINUITY, ids=[f"{'overlap' if o else 'no-overlap'}-{f}" for o, f in CONTINUITY])
@pytest.mark.parametrize("case", ["trainer", "trl"])
def test_batch_continuity_across_a_resume(tmp_path, case, overlap, fault):
    """Distinct examples in an injected order. With overlap the first attempt trains through steps 4 and 5
    before the step-4 checkpoint is loaded again; each fault changes what the resumed attempt is given."""
    for package in HF_PACKAGES[case]:
        pytest.importorskip(package)
    out = tmp_path / case
    done = _run([str(EXAMPLES / "framework_check.py"), "--case", case, "--device", "cpu", "--fault", fault,
                 *(["--overlap"] if overlap else []), "--out", str(out)], cwd=tmp_path)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    run = _read_rank(out)
    assert run["result"]["passed"] and (run["result"]["overlap"], run["result"]["fault"]) == (overlap, fault)
    _assert_continuity(run, overlap, fault)


@needs_distributed
@pytest.mark.parametrize("case,fault", [("trainer", "repeat"), ("trl", "skip")])
def test_batch_continuity_on_two_cpu_ranks(tmp_path, case, fault):
    """The same under torchrun: each rank reads its own rows of the injected order (Accelerate's `BatchSamplerShard`)."""
    for package in HF_PACKAGES[case]:
        pytest.importorskip(package)
    out = tmp_path / case
    done = run_with_a_port(
        lambda port: [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2", "--master-addr",
                      "127.0.0.1", "--master-port", str(port), str(EXAMPLES / "framework_check.py"), "--case", case,
                      "--device", "cpu", "--overlap", "--fault", fault, "--out", str(out)],
        cwd=tmp_path, env=_env(), timeout=300, folders=[tmp_path])
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    seen = []
    for rank in (0, 1):
        run = _read_rank(out, rank)
        assert run["result"]["world_size"] == 2
        _assert_continuity(run, True, fault, rank=rank, world=2)
        seen.append({t for s in run["seen"] for t in s[3]})
    assert not seen[0] & seen[1]


def _synthetic(fault: str, overlap: bool = True):
    """Records and seen texts a correct capture gives for `fault`, made from the harness's own expectation."""
    import framework_check as fc
    from tensorquill.data import batch_hash

    args = type("A", (), {"overlap": overlap, "fault": fault, "rank": 0, "world": 1, "case": "trainer"})()
    seen = fc.expected_seen(args)
    rows = []
    for attempt, start in ((0, 0), (1, 4)):
        steps = sorted({s for a, s, _, _ in seen if a == attempt})
        for step in steps:
            indices = [[fc.text_of(attempt, fault, t) for t in texts] for a, s, _, texts in seen if (a, s) == (attempt, step)]
            rows.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1000 + attempt, "step": step,
                         "data": {"batches": 2, "batch_hash": batch_hash(*indices)}})
    return args, rows, seen


@pytest.mark.parametrize("fault", ["none", "repeat", "skip", "new", "second", "text"])
def test_continuity_judge_passes_the_capture_the_injected_order_gives(fault):
    import framework_check as fc
    import tensorquill

    args, rows, seen = _synthetic(fault)
    assert fc.continuity_failures(args, rows, tensorquill.build_evidence(rows), seen, seen) == []


def test_continuity_judge_fails_each_way_continuity_can_break():
    import framework_check as fc
    import tensorquill

    args, rows, seen = _synthetic("none")

    def judge(records, off=seen, on=seen):
        return fc.continuity_failures(args, records, tensorquill.build_evidence(records), off, on)

    other = [*seen[:-1], (*seen[-1][:3], [99])]
    assert any("different texts" in f for f in judge(rows, off=other))
    assert any("not the injected order" in f for f in judge(rows, off=other, on=other))
    wrong = [dict(r, data=dict(r["data"], batch_hash=rows[0]["data"]["batch_hash"])) if (r["attempt"], r["step"]) == (1001, 5)
             else r for r in rows]
    assert any(f.startswith("attempt 1 step 5: recorded") for f in judge(wrong))
    late = [r for r in rows if not (r["attempt"] == 1001 and r["step"] == 4)]
    failures = judge(late)
    assert any("attempt 1 recorded steps [5]" in f for f in failures)
    assert any(f.startswith("rolled-back history [") for f in failures)
    args.fault = "repeat"
    assert any("expected {'finding': 'repeated'" in f for f in judge(rows))
    args.fault, args.overlap = "none", False
    assert any("a resume with no reference read" in f for f in judge(rows))


def test_resumed_orders_put_the_named_batch_at_the_resume_step():
    import framework_check as fc

    groups = fc.groups_for(1)
    at = fc.SAVE * fc.ACCUM

    def step(order, s):
        return order[s * fc.ACCUM:(s + 1) * fc.ACCUM]

    assert step(fc.resumed_groups(groups, "none"), 4) == step(groups, 4)
    assert step(fc.resumed_groups(groups, "repeat"), 4) == step(groups, 1)
    assert step(fc.resumed_groups(groups, "skip"), 4) == step(groups, 5)
    drawn = [g for s in range(fc.END) for g in step(groups, s)]
    assert not set(map(tuple, step(fc.resumed_groups(groups, "new"), 4))) & set(map(tuple, drawn))
    second = step(fc.resumed_groups(groups, "second"), 4)
    assert second[0] == groups[at] and tuple(second[1]) not in set(map(tuple, drawn))
    for fault in fc.FAULTS:
        order = fc.resumed_groups(groups, fault)
        assert len(order) == len(groups) and order[:at] == groups[:at]
        if fault != "repeat":
            assert sorted(i for g in order for i in g) == list(range(fc.ROWS))
    assert [fc.read_text([3, *fc.text_tokens(t), 4]) for t in range(fc.ROWS)] == list(range(fc.ROWS))


def _zero2_rows(skipped: int | None, save: int = 4) -> list[dict]:
    """Records the ZeRO-2 case writes on one rank: steps 0 to `save` - 1, then `save` and the step after it in a
    resumed attempt, each with the rate `zero_rate` gives and `step_skipped` at `skipped`."""
    import framework_check as fc

    rows, applied = [], 0
    for step in range(save + 2):
        rows.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1 if step < save else 2, "step": step,
                     "lr": [fc.zero_rate(applied)], "step_skipped": step == skipped, "scalars": {"train/loss": 0.1}})
        applied += step != skipped
    return rows


def test_zero2_fp16_skip_before_the_resume_leaves_resume_lr_unchecked():
    """Why the FP16 ZeRO-2 run may still list `resume_lr`. Step 3 kept step 2's rate after the overflow, but WarmupLR
    gives its minimum twice, so the applied step 0 kept the rate too: the records show a schedule flat on an applied
    update, which a scheduler that moved on the skip and was flat there would also give, so the rule does not read the
    rates by updates applied, resumed at 4 or at 5. Read so, they would be the history of the run with every update
    applied resumed at step 3, which lists the resume too."""
    import tensorquill

    def listed(rows):
        evidence = tensorquill.build_evidence(rows)
        assert evidence["incidents"] == []
        return [(n["check"], n["step"]) for n in evidence.get("not_checked", [])]

    assert listed(_zero2_rows(None)) == []
    assert listed(_zero2_rows(2)) == [("resume_lr", 4)]
    assert listed(_zero2_rows(None, save=3)) == [("resume_lr", 3)]
    assert listed(_zero2_rows(2, save=5)) == [("resume_lr", 5)]


def test_the_fp16_zero2_allowance_is_one_resume_lr_gap_at_the_resume_step():
    """The FP16 ZeRO-2 check passes over `resume_lr` listed once at the resume's step and nothing else: the same entry
    under FP32 or another framework, at another step, twice, or beside another gap fails the check."""
    import framework_check as fc
    import tensorquill

    listed = tensorquill.build_evidence(_zero2_rows(2))["not_checked"]
    later, data = [{**listed[0], "step": 5}], [{"check": "resume_data", "step": 4}]
    assert fc.unexpected_gaps("deepspeed", "fp16", None, listed) == []
    assert fc.unexpected_gaps("deepspeed", "fp16", None, []) == []
    assert fc.unexpected_gaps("deepspeed", "fp32", None, listed) == ["resume_lr"]
    assert fc.unexpected_gaps("accelerate", "fp16", None, listed) == ["resume_lr"]
    assert fc.unexpected_gaps("deepspeed", "fp16", None, later) == ["resume_lr"]
    assert fc.unexpected_gaps("deepspeed", "fp16", None, listed + later) == ["resume_lr", "resume_lr"]
    assert fc.unexpected_gaps("deepspeed", "fp16", None, listed + data) == ["resume_data"]
    assert fc.unexpected_gaps("trainer", "fp32", "unavailable", data) == []
    assert fc.unexpected_gaps("trainer", "fp32", None, data) == ["resume_data"]
