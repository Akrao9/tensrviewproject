"""On a model sharded across ranks a probe is either run by every rank at the same step or by none, so one rank whose
capture stopped cannot leave the job mismatched.

Under sharding the model's forward is a collective (each sharded unit gathers its parameters from every rank), so the
probe's forward is one too. A rank whose session had stopped skipped its probe while its peers ran theirs, and a probe
that raised part-way left its forward early: the peers' collectives then met that rank's next training collectives.
Reproduced on two Gloo ranks on the CPU on Nov 24, 2026: one rank's process aborted in Gloo and the other waited.

Each case here is two real processes over Gloo on the CPU, with `probe=` set on both and a sink on rank 1 that fails
from step 5, under a deadline that ends every process:

- FSDP2 (`fully_shard`): the probe runs on both ranks at every scheduled step, the stopped rank's too (it records
  nothing), both ranks train all 16 steps, and the healthy rank's capture is whole with every probe's results;
- FSDP1 with nested wrappers, and FSDP1 with one wrapper outside the module `init` is given (Lightning's FSDP
  strategy with no wrap policy): the probe stays off, the callback is never entered, both ranks train all 16 steps,
  the healthy rank's capture is whole, each rank says once that the probe is off, with `RuntimeWarning` made an
  error, and the evidence calls the probe's kinds unavailable with the reason;
- not sharded: the probes still run on both ranks.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest
import torch

from tensorquill.evidence import ATTN_KINDS, detect_attention_anomalies

import _probe_ranks_harness as harness
from _probe_ranks_harness import DEADLINE, needs_cpu_fsdp2, probes, where as _where

STEPS, PROBE_EVERY = 16, 4
SAID = "the probe is off"


def _run(flavor: str, out: Path, *more: str) -> dict:
    return harness.run(flavor, out, *more, steps=STEPS)


def test_a_port_taken_between_its_choice_and_the_listen_is_chosen_again(tmp_path: Path, monkeypatch) -> None:
    """The port is chosen here and listened on by rank 0 a moment later, and another process can take it in
    between: on CI (Python 3.11, PyTorch 2.14, run 45494662452) rank 0 then ended with PyTorch's "The server
    socket has failed to listen on any local network address" and the case failed at the deadline. The
    harness chooses again; the case is not about ports."""
    # Taken on every address, as the port was on CI: PyTorch's store listens on all of them, and on macOS a
    # port taken on 127.0.0.1 alone does not stop it.
    try:
        taken = socket.socket(socket.AF_INET6)
        taken.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        taken.bind(("::", 0))
    except OSError:  # no IPv6 here
        taken = socket.socket()
        taken.bind(("0.0.0.0", 0))
    with taken:
        taken.listen(1)
        choices = iter([taken.getsockname()[1]])
        free = harness._free_port
        monkeypatch.setattr(harness, "_free_port", lambda: next(choices, None) or free())
        run = _run("none", tmp_path / "none")
    assert [(r["in_time"], r["code"]) for r in run["ranks"]] == [(True, 0), (True, 0)], _where(run)
    assert run["seconds"] < DEADLINE, "the taken port was waited out to the deadline"


@needs_cpu_fsdp2
@pytest.mark.parametrize("stepping", ["auto", "manual", "record", "scaler", "two"])
def test_on_fsdp2_every_rank_runs_the_probe_and_both_train_to_the_end_when_one_rank_stops(
    stepping: str, tmp_path: Path
) -> None:
    """Steps ended automatically, by `session.step()`, by `session.record_step()`, at a `GradScaler`'s update, or
    by the first of two optimizers: the stopped rank counts its step ends as the healthy one does."""
    run = _run("fsdp2", tmp_path / "fsdp2", "--stepping", stepping)
    healthy, stopped = run["ranks"]
    assert all(r["in_time"] for r in run["ranks"]), f"a rank did not finish in {DEADLINE:.0f} s: {_where(run)}"
    assert [r["code"] for r in run["ranks"]] == [0, 0], _where(run)
    assert [r["steps"] for r in run["ranks"]] == [STEPS, STEPS], _where(run)

    # Both ranks entered the probe at each scheduled step, the stopped one too.
    scheduled = list(range(PROBE_EVERY - 1, STEPS, PROBE_EVERY))
    assert [healthy["entered"], stopped["entered"]] == [len(scheduled)] * 2, _where(run)

    # The healthy rank wrote every step, with its gradient norms and every probe's results.
    assert [r["step"] for r in healthy["records"]] == list(range(STEPS))
    assert all(r.get("grad_norm") is not None for r in healthy["records"])
    found = probes(healthy["records"])
    assert [step for step, _ in found] == scheduled, found
    assert all("error" not in p and "not_run" not in p and p["histograms"] for _, p in found), found

    # The rank whose sink failed stopped capturing, said so once, trained on and recorded no probe after the stop.
    assert "stopped capturing" in stopped["log"] and len(stopped["records"]) < STEPS
    assert stopped["log"].count("stopped capturing") == 1, stopped["log"]
    assert all(step < 5 for step, _ in probes(stopped["records"]))
    for r in run["ranks"]:
        assert SAID not in r["log"], r["log"]

    not_checked: list[dict] = []
    detect_attention_anomalies(healthy["records"], not_checked=not_checked)
    assert not_checked == [], not_checked


@pytest.mark.parametrize("flavor", ["fsdp1", "fsdp1-inner"])
def test_under_fsdp1_the_probe_stays_off_and_both_train_to_the_end_when_one_rank_stops(flavor: str, tmp_path: Path) -> None:
    run = _run(flavor, tmp_path / flavor)
    healthy, stopped = run["ranks"]

    # The probe callback was never entered, on either rank, in any step.
    assert not healthy["entered"] and not stopped["entered"], f"the probe callback was entered on a sharded model: {_where(run)}"
    # Both ranks finish every step inside the deadline, and neither process aborted.
    assert all(r["in_time"] for r in run["ranks"]), f"a rank did not finish in {DEADLINE:.0f} s: {_where(run)}"
    assert [r["code"] for r in run["ranks"]] == [0, 0], _where(run)
    assert [r["steps"] for r in run["ranks"]] == [STEPS, STEPS], _where(run)

    # Ordinary capture goes on: the healthy rank wrote every step, with its gradient norms.
    assert [r["step"] for r in healthy["records"]] == list(range(STEPS))
    assert all(r.get("grad_norm") is not None for r in healthy["records"])
    # The rank whose sink failed stopped capturing, as before, and trained on.
    assert "stopped capturing" in stopped["log"] and len(stopped["records"]) < STEPS

    # Said once on each rank, under `-W error::RuntimeWarning`, and `init` returned.
    for rank, r in enumerate(run["ranks"]):
        assert r["log"].count(SAID) == 1, f"rank {rank} said it {r['log'].count(SAID)} times:\n{r['log']}"
        assert "session started" in r["trace"]

    # The capture says so once, on its first record, and no record holds a probe's results or error.
    notes = [r["probe"] for r in healthy["records"] if "probe" in r]
    assert len(notes) == 1 and "probe" in healthy["records"][0], notes
    assert set(notes[0]) == {"not_run"} and "shard" in notes[0]["not_run"], notes
    # The evidence: the probe's kinds are unavailable, with that reason, and nothing was found.
    not_checked: list[dict] = []
    assert detect_attention_anomalies(healthy["records"], not_checked=not_checked) == []
    assert len(not_checked) == 1, not_checked
    entry = not_checked[0]
    assert entry["check"] == "probe" and entry["kinds"] == list(ATTN_KINDS)
    assert notes[0]["not_run"] in entry["reason"] and "failed" not in entry["reason"], entry


def test_without_sharding_the_probe_still_runs_on_both_ranks(tmp_path: Path) -> None:
    run = _run("none", tmp_path / "none")
    healthy, stopped = run["ranks"]
    assert all(r["in_time"] for r in run["ranks"]) and [r["code"] for r in run["ranks"]] == [0, 0], _where(run)
    assert [r["steps"] for r in run["ranks"]] == [STEPS, STEPS], _where(run)
    assert healthy["entered"] and stopped["entered"], _where(run)
    probes = [(r["step"], sorted(r["probe"])) for r in healthy["records"] if "probe" in r]
    assert [step for step, _ in probes] == list(range(PROBE_EVERY - 1, STEPS, PROBE_EVERY)), probes
    assert all("error" not in keys and "not_run" not in keys for _, keys in probes), probes
    assert all(SAID not in r["log"] for r in run["ranks"])


def test_a_note_that_the_probe_is_off_is_not_a_failed_probe_and_a_failure_beside_it_is_the_entry() -> None:
    note = {"step": 0, "probe": {"not_run": "the model is sharded across ranks (FSDP2, fully_shard)"}}
    plain = [{"step": step} for step in range(1, 4)]
    not_checked: list[dict] = []
    assert detect_attention_anomalies([note, *plain], not_checked=not_checked) == []
    assert not_checked == [{
        "check": "probe", "kinds": list(ATTN_KINDS), "step": 0,
        "reason": "the probe was not run: the model is sharded across ranks (FSDP2, fully_shard)",
    }]
    failed = {"step": 1, "probe": {"error": "RuntimeError: CUDA out of memory"}}
    not_checked = []
    detect_attention_anomalies([note, failed], not_checked=not_checked)
    assert [entry["reason"] for entry in not_checked] == ["1 of 1 probe failed, the first at step 1: RuntimeError: CUDA out of memory"]


def test_a_model_that_is_not_sharded_keeps_its_probe_and_detection_never_raises() -> None:
    from torch import nn

    import tensorquill
    from tensorquill.capture import _sharded
    from tensorquill.sink import MemorySink

    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    assert _sharded(model) is None

    class Odd(nn.Module):
        def modules(self):  # noqa: ANN202
            raise RuntimeError("no modules to list")

    assert _sharded(Odd()) is None  # what cannot be read is not called sharded, and `init` goes on

    calls = []
    fixed = torch.randn(2, 4)

    def probe(m):  # noqa: ANN001, ANN202
        calls.append(1)
        return m(fixed)

    sink = MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with tensorquill.init(model, sink=sink, every=2, probe=probe, probe_every=2, heartbeat_seconds=None, stack_seconds=None):
        for _ in range(4):
            model(torch.randn(3, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
    assert len(calls) == 2
    probes = [r["probe"] for r in sink.records if "probe" in r]
    assert len(probes) == 2 and all("not_run" not in p and "error" not in p for p in probes)


@pytest.mark.parametrize("flavor", ["fsdp1", "fsdp1-inner"])
def test_the_activation_compare_is_refused_by_name_on_a_sharded_model(flavor: str, tmp_path: Path) -> None:
    """`replica_probe=True` on a sharded model: its probe forward is never run, both ranks train to the end when one
    stops, and the first record of the healthy rank says why under `replica_probe`; the compare then reads the kind
    unavailable with that reason."""
    from tensorquill import activation_compare

    run = _run(flavor, tmp_path / flavor, "--replica-probe")
    healthy, stopped = run["ranks"]
    assert not healthy["entered"] and not stopped["entered"], _where(run)
    assert all(r["in_time"] for r in run["ranks"]) and [r["code"] for r in run["ranks"]] == [0, 0], _where(run)
    assert [r["steps"] for r in run["ranks"]] == [STEPS, STEPS], _where(run)
    notes = [r for r in healthy["records"] if "replica_probe" in r]
    assert [r["step"] for r in notes] == [0], notes
    assert "shard" in notes[0]["replica_probe"]["not_run"] and notes[0]["replica_probe"]["group"] == [0, 1]
    check, gap = activation_compare.kind_check(activation_compare.compare_probes(healthy["records"]))
    assert check["value"] == "unavailable" and notes[0]["replica_probe"]["not_run"] in check["reason"], check
    assert gap == {"check": "replica_probe", "kinds": [activation_compare.KIND], "reason": check["reason"]}
