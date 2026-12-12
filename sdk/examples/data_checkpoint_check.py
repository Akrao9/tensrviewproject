"""A forgotten `set_epoch` and a bad resume, caught on CPU, beside a run that does both right.

Trains a small linear model on 36 samples through a `DistributedSampler` (6 batches an epoch)
with `session.watch_loader`, saves a checkpoint with `session.checkpoint`, "crashes" a few steps
later and resumes in a second `tensorquill.init` from that checkpoint, the way a job restarted by
its scheduler does. Then `build_evidence` reads both attempts.

- `--case bad`: `set_epoch` is never called, so every epoch draws the batches in the first
  epoch's order (`epoch_order_repeated`). The checkpoint is taken in the middle of epoch 2 and
  holds the model and optimizer only; the resume forgets `optimizer.load_state_dict` and starts
  the epoch over, so it draws batches the run already trained on (`resume_data_mismatch`) and
  its optimizer starts empty, with no RNG state or data position in the checkpoint
  (`resume_incomplete`). At step 20 of the resumed attempt the same checkpoint is loaded again
  inside the attempt, a rollback in the same process, without the model's `bias`: that load is
  a second change of `resume_incomplete`, at step 20, naming `bias` (since Dec 5, 2026).
- `--case good`: `set_epoch` each epoch; the checkpoint is taken at the end of an epoch with the
  model, optimizer, RNG state and the sampler's epoch; the resume restores all of it, and so does
  a second load of it inside the resumed attempt at step 20. None of these kinds is reported.

Five more cases, each the good run with one thing changed (Dec 12, 2026, for `validate_detectors.py`); none is
part of `both`:

- `--case reorder`: the resumed attempt sets its sampler to the epoch after the right one, so the batch it draws at
  the resume step is not the one the run drew there (`resume_data_mismatch` at step 12).
- `--case nodata`: the bad run, with the resumed attempt reading its loader without `watch_loader`: no batch hash at
  the resume step, so the resume is listed under `not_checked` (`resume_data`) and `resume_data_mismatch` is not
  raised.
- `--case shape`: the load inside the resumed attempt at step 20 is recorded with a model state whose `weight` has
  shape [1, 5] where the model's has [1, 4] (`resume_incomplete` at step 20, `shape_differs`).
- `--case weights`: an intentional weights-only resume: the load is the model's state alone, recorded as such. The
  rule cannot read intent, so `resume_incomplete` lists the optimizer as missing, as an observation.
- `--case unrecorded`: the good run with no `session.checkpoint` call at all: nothing says what the resume
  restored, so `resume_incomplete` must not read checked.

`--seed` (default 0) seeds the model and the data; the sampler's own seed stays 1, so the batch order, and every step
named above, is the same for any seed.

Prints a PASS or FAIL line per case and exits 1 if any fails.

    python examples/data_checkpoint_check.py --case both --out runs/data-check
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import tensorquill

KINDS = ("epoch_order_repeated", "resume_data_mismatch", "resume_incomplete", "data_stalled")
EPOCH = 6  # batches an epoch
RELOAD_AT = 20  # the step of the resumed attempt at which the checkpoint is loaded again


GOOD_LIKE = ("good", "reorder", "shape", "weights", "unrecorded")


def _attempt(case: str, out: Path, *, start: int, epochs: range, state: dict[str, Any] | None,
             save_after: int | None, stop_after: int, seed: int = 0) -> dict[str, Any] | None:
    """One process's life: train from `start`, save after step `save_after`, stop after `stop_after`."""
    torch.manual_seed(seed)
    good = case in GOOD_LIKE
    recorded = case != "unrecorded"
    data = TensorDataset(torch.randn(36, 4), torch.randn(36, 1))
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.Adam(model.parameters(), 1e-2)
    sampler = DistributedSampler(data, num_replicas=1, rank=0, shuffle=True, seed=1)
    session = tensorquill.init(model, run_id=f"data-{case}", every=4, start_step=start, heartbeat_seconds=None,
                               sink=tensorquill.JsonlSink(out / f"data-{case}.rank0.jsonl"))
    if state is not None:
        # A copy: torch's Optimizer.load_state_dict keeps the given step tensor (and moments on the same device), which
        # the updates then move on, so the dict kept for the rollback below would no longer be the save.
        loaded = copy.deepcopy(state)
        model.load_state_dict(loaded["model"])
        if good and case != "weights":
            optimizer.load_state_dict(loaded["optimizer"])
            torch.set_rng_state(loaded["rng"])
        if case == "weights":
            session.checkpoint({"model": loaded["model"]}, event="load")
        elif recorded:
            session.checkpoint(loaded, event="load")
    loader = DataLoader(data, batch_size=6, sampler=sampler)
    if not (case == "nodata" and state is not None):
        loader = session.watch_loader(loader, epoch=epochs.start)
    saved = None
    step = start
    for epoch in epochs:
        if good:
            sampler.set_epoch(epoch + 1 if case == "reorder" and state is not None else epoch)
        for x, y in loader:
            if state is not None and step == RELOAD_AT and case in ("bad", "good", "shape", "nodata"):
                _reload(case, session, model, optimizer, state)
            loss = ((model(x) - y) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            session.log(loss=loss)
            if step == save_after:
                saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
                if good:
                    saved.update(rng=torch.get_rng_state(), sampler={"epoch": epoch + 1})
                saved = copy.deepcopy(saved)
                if recorded:
                    session.checkpoint(saved)
            if step == stop_after:
                session.close()
                return saved
            step += 1
    session.close()
    return saved


def _reload(case: str, session: Any, model: torch.nn.Module, optimizer: Any, state: dict[str, Any]) -> None:
    """A rollback inside the resumed attempt: the checkpoint loaded again (a copy, as above), without the model's `bias`
    in the bad case."""
    state = copy.deepcopy(state)
    if case == "shape":
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        other = {**state["model"], "weight": torch.zeros(1, 5)}
        session.checkpoint({**state, "model": other}, event="load", model_state=other)
        return
    if case == "good":
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        session.checkpoint(state, event="load", model_state=state["model"])
        return
    reloaded = {"model": {k: v for k, v in state["model"].items() if k != "bias"}, "optimizer": state["optimizer"]}
    model.load_state_dict(reloaded["model"], strict=False)
    session.checkpoint(reloaded, event="load", model_state=reloaded["model"])


def run(case: str, out: Path, seed: int = 0) -> dict[str, Any]:
    """The bad run (and `nodata`) is saved after step 13, the middle of epoch 2, killed after 16 and resumed at 14
    from the start of epoch 2; the good run and the cases made from it are saved after step 11, the end of epoch 1,
    killed after 14 and resumed at 12 in epoch 2."""
    out.mkdir(parents=True, exist_ok=True)
    (out / f"data-{case}.rank0.jsonl").unlink(missing_ok=True)
    if case in ("bad", "nodata"):
        state = _attempt(case, out, start=0, epochs=range(4), state=None, save_after=13, stop_after=16, seed=seed)
        _attempt(case, out, start=14, epochs=range(2, 4), state=state, save_after=None, stop_after=23, seed=seed)
    else:
        state = _attempt(case, out, start=0, epochs=range(4), state=None, save_after=11, stop_after=14, seed=seed)
        _attempt(case, out, start=12, epochs=range(2, 4), state=state, save_after=None, stop_after=23, seed=seed)
    return tensorquill.build_evidence(out / f"data-{case}.rank0.jsonl")


def rolled_back(records: list[dict[str, Any]]) -> bool:
    """Whether the good case's load inside the attempt rolled the optimizer back to the save: its step counter after the
    step is the saved optimizer's (the save's record) plus one. Without the copies above it is not: the kept dict's step
    had moved on with the updates since the resume."""
    [save] = [r["checkpoint"]["save"] for r in records if "save" in (r.get("checkpoint") or {})]
    [load] = [r for r in records if r["step"] == RELOAD_AT and "load" in (r.get("checkpoint") or {})]
    saved = save["components"]["optimizer"].get("step")
    after = (load["checkpoint"].get("optimizer") or {}).get("step_after")
    return saved is not None and after == saved + 1


def check_more(case: str, evidence: dict[str, Any]) -> tuple[bool, str]:
    """The five cases made from the good run (and `nodata`, from the bad one), each judged on the one kind it changes."""
    found = {i["kind"]: i for i in evidence["incidents"] if i["kind"] in KINDS}
    checks = evidence["kind_checks"]
    if case == "reorder":
        data = found.get("resume_data_mismatch")
        ok = data is not None and data["step"] == 12
    elif case == "nodata":
        listed = [n for n in evidence.get("not_checked", []) if n.get("check") == "resume_data"]
        ok = "resume_data_mismatch" not in found and any("no batch hash recorded at the first step" in n["reason"] for n in listed)
    elif case == "shape":
        state = found.get("resume_incomplete")
        changes = [c for c in (state or {}).get("changes", []) if c["step"] == RELOAD_AT]
        ok = bool(changes) and any(f["finding"] == "shape_differs" for f in changes[0]["findings"])
    elif case == "weights":
        state = found.get("resume_incomplete")
        findings = {(f["component"], f["finding"]) for c in (state or {}).get("changes", []) for f in c["findings"]}
        ok = state is not None and ("optimizer", "missing") in findings and "observation" in state["note"]
    else:
        ok = "resume_incomplete" not in found and checks["resume_incomplete"]["value"] != "checked"
    return ok, f"found {sorted(found)}; resume_incomplete reads {checks['resume_incomplete']['value']}"


def check(case: str, evidence: dict[str, Any], records: list[dict[str, Any]] | None = None) -> tuple[bool, str]:
    """`records` (the good case's): its rollback is checked too (`rolled_back`)."""
    if case not in ("bad", "good"):
        return check_more(case, evidence)
    found = {i["kind"]: i for i in evidence["incidents"] if i["kind"] in KINDS}
    if case == "good":
        back = records is None or rolled_back(records)
        return not found and back, (f"data and checkpoint incidents: {sorted(found) or 'none'}"
                                    + ("" if back else "; the optimizer was not rolled back at the load inside the attempt"))
    wanted = {"epoch_order_repeated", "resume_data_mismatch", "resume_incomplete"}
    ok = set(found) == wanted
    if ok:
        change = found["resume_data_mismatch"]["changes"][0]
        findings = {(f["component"], f["finding"]) for f in found["resume_incomplete"]["changes"][0]["findings"]}
        inside = [c for c in found["resume_incomplete"]["changes"] if c["step"] == RELOAD_AT]
        ok = (found["epoch_order_repeated"]["step"] == EPOCH and change["finding"] == "repeated"
              and change["matched_step"] == 2 * EPOCH
              and {("optimizer", "empty"), ("rng", "missing"), ("data", "missing")} <= findings)
        ok = ok and len(inside) == 1 and {"component": "model", "finding": "missing_tensors", "count": 1,
                                          "tensors": ["bias"]} in inside[0]["findings"]
    return ok, f"found {sorted(found)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("bad", "good", "both", "reorder", "nodata", "shape", "weights", "unrecorded"),
                        default="both")
    parser.add_argument("--out", type=Path, default=Path("tensorquill-out/data-check"))
    parser.add_argument("--seed", type=int, default=0, help="seeds the model and the data (default 0)")
    args = parser.parse_args(argv)
    failed = False
    for case in ("bad", "good") if args.case == "both" else (args.case,):
        evidence = run(case, args.out, args.seed)
        ok, detail = check(case, evidence, tensorquill.load_records(args.out / f"data-{case}.rank0.jsonl", all_attempts=True))
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'} {case}: {detail}")
        if case == "bad":
            print(tensorquill.incident_summary(evidence))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
