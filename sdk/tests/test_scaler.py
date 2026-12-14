"""The loss scaler and `auto_step`.
"""

from __future__ import annotations

import torch
from torch import nn

import tensorquill
from tensorquill import capture


def _run(scaler_steps, overflow_at, auto_step=True):
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=2, scaler=scaler, auto_step=auto_step)
    for i in range(scaler_steps):
        opt.zero_grad()
        scaler.scale(model(torch.ones(2, 4)).sum()).backward()
        if i in overflow_at:
            model.weight.grad[0, 0] = float("inf")
        scaler.step(opt)
        scaler.update()
        if not auto_step:
            session.step()
    session.close()
    return sink.records, scaler


def test_skipped_steps_are_counted_and_marked():
    records, scaler = _run(4, overflow_at={1})
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    assert [r["step_skipped"] for r in records] == [False, True, False, False]
    assert [r["grad_scale"] for r in records] == [1024.0, 1024.0, 512.0, 512.0]
    assert "update" not in vars(scaler)  # close() removed the wrapper
    evidence = tensorquill.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == "non_finite"]


def test_manual_steps_still_get_the_scaler_fields():
    records, _ = _run(3, overflow_at={0}, auto_step=False)
    assert [r["step_skipped"] for r in records] == [True, False, False]


def _loss_scale(records):
    return next((i for i in tensorquill.build_evidence(records)["incidents"] if i["kind"] == "loss_scale_trouble"), None)


def test_loss_scale_trouble_detector():
    base = [{"run_id": "s", "step": s, "step_skipped": False, "grad_scale": 512.0} for s in range(30)]
    assert _loss_scale(base) is None
    for r in base[5:8]:  # a short run of skips is normal
        r["step_skipped"] = True
    assert _loss_scale(base) is None
    for r in base[10:22]:
        r["step_skipped"] = True
    hit = _loss_scale(base)
    assert hit["step"] == 19 and hit["reason"] == "skips" and hit["skipped_steps"] == 15
    collapsed = [{"run_id": "s", "step": 0, "step_skipped": False, "grad_scale": 2.0},
                 {"run_id": "s", "step": 1, "step_skipped": False, "grad_scale": 0.5}]
    assert _loss_scale(collapsed)["reason"] == "scale"
    assert _loss_scale(collapsed[1:]) is None
    summary = tensorquill.incident_summary(tensorquill.build_evidence(base))
    assert "Loss scaling in trouble at step 19" in summary


# ==== Lane V1 (wave V): SDK-26 ====================================================================
# SDK-26: `init`'s docstring for `auto_step` agrees with `scaler`.


# --- SDK-26: the auto_step docstring ------------------------------------------------------------------


def _arg(doc: str, name: str) -> str:
    # By each line's indent relative to the argument's own line, not by a fixed number of spaces:
    # Python 3.13 strips a docstring's common indentation when it compiles it.
    lines = doc.splitlines()

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip())

    start = next(i for i, line in enumerate(lines) if line.strip().startswith(f"{name}:"))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() and indent(lines[i]) <= indent(lines[start])),
               len(lines))
    return " ".join(line.strip() for line in lines[start:end])


def test_init_docstring_auto_step_agrees_with_scaler():
    doc = tensorquill.init.__doc__
    auto_step = _arg(doc, "auto_step")
    assert "scaler=" in auto_step and "scaler.update()" in auto_step
    assert "Pass False and call `session.step()` yourself when using `torch.amp.GradScaler`" not in auto_step
    step_doc = " ".join(capture.Session.step.__doc__.split())
    assert "scaler=" in step_doc
