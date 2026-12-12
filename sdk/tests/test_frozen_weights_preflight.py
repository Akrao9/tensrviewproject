"""`tensorquill.scan(..., frozen_check=...)`: what the frozen-parameter check would watch (`frozen_check_scope`) and the
frozen parameters an optimizer given holds (`frozen_held_by_optimizer`), planned without a hook or a device read and
never raising. Added by the frozen-parameter work of Dec 12, 2026 (row 126).
"""

from __future__ import annotations

import torch
from torch import nn

import tensorquill
from tensorquill import capture_options, preflight

from test_frozen_weights_capture import model_and_clone


def _found(findings, check):
    return [f for f in findings if f["check"] == check]


def _model():
    model, _ = model_and_clone()
    return model


def test_without_the_option_scan_gives_no_frozen_finding():
    findings = tensorquill.scan(_model())
    assert not _found(findings, "frozen_check_scope") and not _found(findings, "frozen_held_by_optimizer")


def test_the_scope_names_what_would_be_watched_and_no_hook_is_left():
    model = _model()
    before = [len(m._load_state_dict_post_hooks) for m in model.modules()]
    trainable = [p for p in model.parameters() if p.requires_grad]
    findings = tensorquill.scan(model, torch.optim.AdamW(trainable), frozen_check=True)
    [scope] = _found(findings, "frozen_check_scope")
    assert scope["status"] == "ok" and scope["names"] == ["backbone.0.weight", "backbone.0.bias",
                                                          "backbone.2.weight", "backbone.2.bias"]
    assert "4 frozen tensors would be watched" in scope["why"]
    [held] = _found(findings, "frozen_held_by_optimizer")
    assert held["status"] == "ok"
    assert [len(m._load_state_dict_post_hooks) for m in model.modules()] == before


def test_an_optimizer_that_holds_a_frozen_parameter_is_named():
    model = _model()
    findings = tensorquill.scan(model, torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1),
                                frozen_check=False)
    [held] = _found(findings, "frozen_held_by_optimizer")
    assert held["status"] == "found" and held["names"] == sorted(["backbone.0.weight", "backbone.0.bias",
                                                                  "backbone.2.weight", "backbone.2.bias"])
    assert not _found(findings, "frozen_check_scope")


def test_refusals_and_unmatched_patterns_are_named_with_their_reasons():
    model = _model()
    model.empty = nn.Parameter(torch.zeros(0), requires_grad=False)
    findings = tensorquill.scan(model, None, frozen_check=["backbone.0.*", "empty", "decoder.*"])
    [scope] = _found(findings, "frozen_check_scope")
    assert scope["status"] == "found" and scope["names"] == ["empty", "decoder.*"]
    assert "2 frozen tensors would be watched" in scope["why"] and "empty: it holds no elements" in scope["why"]
    [held] = _found(findings, "frozen_held_by_optimizer")
    assert held["status"] == "not_checked"


def test_a_sharded_model_is_said_to_be_unavailable(monkeypatch):
    for module in (capture_options, preflight):
        monkeypatch.setattr(module, "_sharded", lambda model: "FSDP2")
    findings = tensorquill.scan(_model(), None, frozen_check=True)
    [scope] = _found(findings, "frozen_check_scope")
    assert scope["status"] == "found" and scope["why"].startswith("frozen_check= would be unavailable:")


def test_a_bad_option_is_a_finding_not_an_exception():
    [scope] = _found(tensorquill.scan(_model(), None, frozen_check=5), "frozen_check_scope")
    assert scope["status"] == "not_checked" and "TypeError" in scope["why"]
