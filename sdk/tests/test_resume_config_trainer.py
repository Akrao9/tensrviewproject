"""`resume_config_mismatch` through a real Hugging Face `Trainer` (`TensorQuillCallback(resume_config=True)`): the
two-run pattern of Transformers' own test of `compare_trainer_and_checkpoint_args` (train and save, then a second
`Trainer` resumed from a checkpoint folder), against a temporary output folder.

Held here: an unchanged resume reads checked and clean; a resume with the accumulation and the batch per device
changed (the effective batch kept, as in Transformers' test, which changes both) is an observation that names both
fields and says the effective batch is unchanged; a resume whose script asks for another learning rate trains on the
checkpoint's (`Optimizer.load_state_dict` restores the groups) and lists the request as overridden, without a
difference; loading the older of two checkpoints compares with that one's own sidecar; the sidecar holds no path,
output folder, tracker or hub setting. Added Dec 12, 2026 (0.1.0, row 137 of the detector list).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

import tensorquill  # noqa: E402
from tensorquill import evidence as ev  # noqa: E402
from tensorquill.integrations.huggingface import TensorQuillCallback, trainer_config  # noqa: E402

KIND = "resume_config_mismatch"


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x, labels=None):
        return {"loss": (self.net(x).squeeze(-1) - labels).pow(2).mean()}


def _data(n: int = 128) -> list[dict[str, Any]]:
    generator = torch.Generator().manual_seed(0)
    return [{"x": torch.randn(4, generator=generator), "labels": torch.randn((), generator=generator)}
            for _ in range(n)]


def _train(out: Path, *, resume: str | None = None, **changes: Any) -> None:
    torch.manual_seed(0)
    settings = dict(max_steps=10, per_device_train_batch_size=4, gradient_accumulation_steps=2, learning_rate=0.1,
                    save_steps=5, save_strategy="steps", lr_scheduler_type="linear", warmup_steps=2,
                    max_grad_norm=1.0, report_to="none", disable_tqdm=True, use_cpu=True, logging_steps=5,
                    run_name="private-run-name")
    settings.update(changes)
    args = transformers.TrainingArguments(output_dir=str(out), **settings)
    callback = TensorQuillCallback(run_id="hf-resume", resume_config=True, heartbeat_seconds=None)
    trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(), callbacks=[callback])
    trainer.train(resume_from_checkpoint=resume)


def _evidence(out: Path) -> dict[str, Any]:
    return tensorquill.build_evidence(ev.load_records(out / "tq" / "hf-resume.rank0.jsonl"))


def _incident(evidence: dict[str, Any]) -> dict[str, Any] | None:
    return next((i for i in evidence["incidents"] if i["kind"] == KIND), None)


@pytest.fixture()
def out(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("TENSORQUILL_DIR", str(tmp_path / "tq"))
    _train(tmp_path)
    return tmp_path


def test_the_saves_hold_the_effective_configuration_and_nothing_private(out):
    sidecar = json.loads((out / "checkpoint-5" / "tensorquill-config.rank0.json").read_text())
    fields = sidecar["fields"]
    assert fields["optimizer"] == "adamw" and fields["learning_rate"] == 0.1 and fields["scheduler"] == "linear"
    assert (fields["grad_accum"], fields["micro_batch_size"], fields["process_batch_size"]) == (2, 4, 4)
    assert (fields["data_parallel_size"], fields["global_batch_size"]) == (1, 8)
    assert (fields["warmup_steps"], fields["total_steps"], fields["precision"]) == (2, 10, "fp32")
    assert sidecar["sources"]["grad_accum"] == "trainer" and sidecar["sources"]["learning_rate"] == "optimizer.initial_lr"
    assert sidecar["after_step"] == 4
    text = (out / "checkpoint-5" / "tensorquill-config.rank0.json").read_text()
    assert str(out) not in text and "private" not in text and "report_to" not in text
    assert json.loads((out / "checkpoint-10" / "tensorquill-config.rank0.json").read_text())["after_step"] == 9


def test_an_unchanged_resume_is_checked_and_clean(out):
    _train(out, resume=str(out / "checkpoint-5"))
    evidence = _evidence(out)
    assert _incident(evidence) is None
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    load = evidence["resume_config"]["loads"][-1]
    assert load["state"] == "matched" and load["step"] == 5 and load["checkpoint"]["after_step"] == 4


def test_accumulation_and_batch_changed_with_the_effective_batch_kept(out):
    _train(out, resume=str(out / "checkpoint-5"), gradient_accumulation_steps=1, per_device_train_batch_size=8)
    incident = _incident(_evidence(out))
    assert incident is not None and incident["class"] == "observation" and incident["step"] == 5
    change = incident["changes"][0]
    assert [d["field"] for d in change["differences"]] == ["grad_accum", "micro_batch_size", "process_batch_size"]
    assert change["effective_batch"] == "unchanged"


def test_a_requested_rate_the_checkpoint_overrides_is_listed_not_a_difference(out):
    _train(out, resume=str(out / "checkpoint-5"), learning_rate=0.5)
    evidence = _evidence(out)
    assert _incident(evidence) is None
    load = evidence["resume_config"]["loads"][-1]
    assert load["state"] == "matched"
    assert load["overridden"] == [{"field": "learning_rate", "requested": 0.5, "effective": 0.1}]


def test_the_older_checkpoint_is_compared_with_its_own_configuration(out):
    _train(out / "second", max_steps=10, gradient_accumulation_steps=4)
    second = out / "second"
    older = json.loads((second / "checkpoint-5" / "tensorquill-config.rank0.json").read_text())
    assert older["fields"]["grad_accum"] == 4
    config = trainer_config(transformers.TrainingArguments(output_dir=str(second), gradient_accumulation_steps=4,
                                                           per_device_train_batch_size=4, use_cpu=True,
                                                           report_to="none"), None)
    assert config["fields"]["grad_accum"] == 4 and "grad_accum" not in config.get("defaults", [])
    _train(out, resume=str(out / "checkpoint-5"), max_steps=12, gradient_accumulation_steps=4)
    incident = _incident(_evidence(out))
    assert incident["changes"][0]["checkpoint"]["after_step"] == 4
    differences = incident["changes"][0]["differences"]
    assert [d["field"] for d in differences] == ["total_steps", "grad_accum", "global_batch_size"]
    assert differences[1] == {"field": "grad_accum", "group": "batch", "saved": 2, "current": 4,
                              "unit": "microbatches an optimizer step"}
    assert (differences[0]["saved"], differences[0]["current"]) == (10, 12)
