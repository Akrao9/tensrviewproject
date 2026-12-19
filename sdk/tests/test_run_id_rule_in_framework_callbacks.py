"""The `run_id` rule against what the Lightning and Hugging Face callbacks pass: what happens today, pinned.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest


# --------------------------------------------------------------------------------------------------
# Wave AO's seam (lane AO-S): what no lane of wave AO could test alone, on the joined tree.
#
# 3. Checks across lanes, through a real server of this tree: (a) BUG-07 end to end at batch sizes 1
#    and 64, the default series equal through `scalar_series` and MCP `get_series`; (b) BUG-20 through
#    the store, all four readers giving the newer attempt's point; (c) a version 2 line with no
#    `"record": "scalars"` beside good lines, through the sender, the store and the local readers;
#    (d) a session that logs a value it cannot read, streamed; (e) lane AO-1's `run_id` rule against
#    what the Lightning and Hugging Face callbacks pass (what happens today, pinned; nothing changed).
# --------------------------------------------------------------------------------------------------


# (e) Lane AO-1's `run_id` rule (BUG-06) against the callbacks: an explicit `run_id` that breaks it is
# refused at `init`, one from the environment is fitted with a warning. The Lightning callback passes
# its logger's run ID to `init` as an explicit one, so such an ID would stop the fit; MLflow's IDs
# (32 hex digits) and W&B's (letters and digits) never break it. Pinned as it is today, for the owner.

class _MLflowLoggerStandIn:
    run_id = "exp/1"  # no real MLflow run ID has a '/': a stand-in for one that breaks the rule


def _lightning_trainer(loggers: list) -> SimpleNamespace:
    return SimpleNamespace(loggers=loggers, is_global_zero=True, precision_plugin=SimpleNamespace(), global_step=0)


def test_today_a_lightning_loggers_run_id_that_breaks_the_rule_stops_the_fit_at_its_start(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    from tensorquill import manifest
    from tensorquill.integrations.lightning import TensorQuillCallback

    monkeypatch.chdir(tmp_path)
    callback = TensorQuillCallback(heartbeat_seconds=None)
    with pytest.raises(ValueError, match="run_id 'exp/1' cannot be used: it holds '/'"):
        callback.on_fit_start(_lightning_trainer([_MLflowLoggerStandIn()]), torch.nn.Linear(2, 2))
    assert callback.session is None and not list(tmp_path.iterdir())  # nothing opened, nothing written
    # The same ID from the environment is fitted, with a warning (lane AO-1's rule).
    monkeypatch.setenv("MLFLOW_RUN_ID", "exp/1")
    callback = TensorQuillCallback(heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        callback.on_fit_start(_lightning_trainer([]), torch.nn.Linear(2, 2))
    callback.session.close()
    assert any("MLFLOW_RUN_ID gives the run ID 'exp/1'" in str(w.message) for w in said)
    assert (tmp_path / "tensorquill-out" / "exp-1.rank0.jsonl").exists()
    for real in ("0123456789abcdef0123456789abcdef", "3k9x2m1q"):  # an MLflow and a W&B run ID
        assert manifest.run_id_problem(real) is None


def test_a_run_id_given_to_the_hugging_face_callback_is_the_users_and_refused_when_it_breaks_the_rule(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    monkeypatch.chdir(tmp_path)
    callback = TensorQuillCallback(run_id="exp/1", heartbeat_seconds=None)
    args = SimpleNamespace(eval_on_start=False, resume_from_checkpoint=None, output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="run_id 'exp/1' cannot be used: it holds '/'"):
        callback.on_train_begin(args, SimpleNamespace(global_step=0), SimpleNamespace(), model=torch.nn.Linear(2, 2))
    assert callback.session is None and not list(tmp_path.iterdir())
