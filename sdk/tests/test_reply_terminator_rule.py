"""The `reply_terminator_masked` rule (`tensorquill.reply_terminator`) over step records, and the session's path into
them: a verified violation at the first affected step under an explicit policy, an observation that reads
`unavailable` without one, and every check that could not be made named in `not_checked` rather than read as clean.

Holds row 29's second half (Dec 12, 2026): old records read `not_configured`; partial and unread microbatches,
endings that are all excluded, truncated or unknown, and an observe-only policy read `unavailable` with the reason;
a fully masked microbatch is `loss_mask_empty`'s headline alone; the step is the optimizer step across gradient
accumulation and the microbatch is named; `RankJudge` fed in any chunks equals `build_evidence`; the report the judge
sends reads back as the evidence; a kind an older reader does not know never reads healthy; the default capture
writes no new key and capture never raises into training.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.data import DataStep
from tensorquill.reply_endings import COUNT_FIELDS, ReplyEndings
from tensorquill.reply_terminator import KIND, ReplyTerminatorMasked, has_reply_endings

EOS = 2
I = -100


def block(*, policy="require", counted=1, unread=0, reason=None, first_masked_mb=None, **counts):
    out = {"policy": policy, "boundary": "reply_mask", "mask_key": "assistant_masks", "shift": "model",
           "terminators": [EOS], "ignore_index": -100, "counted": counted, "unread": unread}
    if reason is not None:
        out["unread_reason"] = reason
    out.update({field: int(counts.get(field, 0)) for field in COUNT_FIELDS})
    if first_masked_mb is not None:
        out["first_masked_mb"] = first_masked_mb
        out["masked_mbs"] = [first_masked_mb]
    return out


def rec(step, reply=None, *, batches=1, rank=0, attempt=1):
    data = {"batches": batches, "batch_hash": f"v2:{step:016x}"}
    if reply is not None:
        data["reply_endings"] = reply
    return {"run_id": "rt", "rank": rank, "attempt": attempt, "step": step, "ts": float(step), "data": data}


def clean(step, **kw):
    return rec(step, block(replies=2, eligible=2, supervised=2), **kw)


def masked(step, *, policy="require", mb=0, **kw):
    return rec(step, block(policy=policy, replies=2, eligible=2, supervised=1, masked=1, first_masked_mb=mb), **kw)


def hits(evidence):
    return [i for i in evidence["incidents"] if i["kind"] == KIND]


def entries(evidence):
    return [e for e in evidence.get("not_checked") or () if KIND in (e.get("kinds") or ())]




def test_a_masked_terminator_under_the_require_policy_is_an_invariant_at_its_first_step():
    records = [clean(0), clean(1), masked(2, mb=1), masked(3), clean(4)]
    evidence = tensorquill.build_evidence(records)
    [hit] = hits(evidence)
    assert hit["class"] == "invariant"
    assert (hit["step"], hit["through_step"], hit["steps_affected"]) == (2, 3, 2)
    assert (hit["rank"], hit["attempt"]) == (0, 1)
    assert (hit["masked"], hit["eligible"], hit["supervised"], hit["first_microbatch"]) == (1, 2, 1, 1)
    assert (hit["total_masked"], hit["total_eligible"]) == (2, 4)
    assert hit["policy"] == "require" and hit["boundary"] == "reply_mask" and hit["terminators"] == [EOS]
    assert hit["source"] == "data.reply_endings" and hit["reason"].startswith("1 of 2 replies with trained content at step 2")
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert not entries(evidence)


def test_without_the_policy_a_masked_terminator_is_an_observation_and_the_kind_unavailable():
    evidence = tensorquill.build_evidence([clean(0), masked(1, policy="observe"), clean(2)])
    assert not hits(evidence)
    [entry] = entries(evidence)
    assert entry["check"] == "reply_terminator_policy"
    assert (entry["first_step"], entry["masked"], entry["eligible"]) == (1, 1, 2)
    assert "require=True" in entry["reason"]
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"
    assert evidence["run_state"]["state"] != "healthy"


def test_every_terminator_supervised_reads_checked_and_clean_under_either_policy():
    for policy in ("require", "observe"):
        records = [rec(s, block(policy=policy, replies=1, eligible=1, supervised=1)) for s in range(3)]
        evidence = tensorquill.build_evidence(records)
        assert not hits(evidence) and not entries(evidence)
        assert evidence["kind_checks"][KIND]["value"] == "checked"


@pytest.mark.parametrize("reason", ["truncated", "missing", "pad_only", "unknown", "excluded", "empty_batch"])
def test_no_eligible_ending_reads_unavailable_with_the_reasons(reason):
    evidence = tensorquill.build_evidence([rec(s, block(replies=3, **{reason: 3})) for s in range(2)])
    [entry] = entries(evidence)
    assert entry["check"] == "reply_endings_eligible"
    assert entry[reason] == 6 and reason in entry["reason"]
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"


def test_unread_microbatches_read_unavailable_and_keep_the_incident():
    records = [masked(0), rec(1, block(counted=1, unread=1, reason="no 'assistant_masks' in the batch", replies=1,
                                       eligible=1, supervised=1), batches=2)]
    evidence = tensorquill.build_evidence(records)
    assert len(hits(evidence)) == 1
    [entry] = entries(evidence)
    assert entry["check"] == "reply_endings_unread"
    assert (entry["unread_batches"], entry["first_step"]) == (1, 1)
    assert "assistant_masks" in entry["reason"]
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"


def test_batches_noted_without_a_count_are_unread():
    evidence = tensorquill.build_evidence([rec(0, block(replies=1, eligible=1, supervised=1), batches=3)])
    [entry] = entries(evidence)
    assert entry["check"] == "reply_endings_unread" and entry["unread_batches"] == 2


def test_old_records_read_not_configured():
    old = [rec(s) for s in range(4)] + [{"run_id": "rt", "rank": 0, "attempt": 1, "step": 4, "ts": 4.0}]
    evidence = tensorquill.build_evidence(old)
    assert evidence["kind_checks"][KIND]["value"] == "not_configured"
    assert not hits(evidence) and not entries(evidence)
    assert not has_reply_endings(old[0]["data"])


def test_malformed_blocks_are_unread_not_clean():
    bad = rec(0, {"policy": "require", "counted": "two", "masked": -1})
    evidence = tensorquill.build_evidence([bad])
    assert evidence["kind_checks"][KIND]["value"] != "checked"


@pytest.mark.parametrize("cuts", [[1], [2, 5], [1, 1, 1, 1, 1, 1, 1], [7]])
def test_the_rank_judge_fed_in_any_chunks_equals_build_evidence(cuts):
    records = [clean(0), masked(1, policy="observe"), masked(2), clean(3),
               rec(4, block(replies=1, truncated=1)), masked(5, mb=1), clean(6)]
    want = tensorquill.build_evidence(records)
    judge = ev.RankJudge()
    at = 0
    for size in cuts * 7:
        if at >= len(records):
            break
        assert judge.feed(records[at:at + size]) == "ok"
        at += size
    got = judge.evidence()
    for key in ("incidents", "not_checked", "kind_checks", "run_state"):
        assert got[key] == want[key], key


def test_a_resumed_attempt_is_judged_on_its_own_steps():
    records = [clean(0), clean(1), masked(2), rec(2, block(replies=1, eligible=1, supervised=1), attempt=2),
               clean(3, attempt=2)]
    evidence = tensorquill.build_evidence(records)
    assert not hits(evidence)


def test_the_judges_report_reads_back_as_the_evidence(tmp_path):
    from test_judge_report import _j5

    assert _j5(tmp_path, [clean(0), masked(1), masked(2, mb=1), clean(3)]) == []
    assert _j5(tmp_path / "observe", [clean(0), masked(1, policy="observe")]) == []


def test_a_reader_that_does_not_know_the_kind_never_reads_healthy(monkeypatch):
    from tensorquill import evidence_kinds, evidence_status

    records = [clean(0), masked(1), clean(2)]
    incidents = hits(tensorquill.build_evidence(records))
    for module in (evidence_kinds, evidence_status):
        monkeypatch.setattr(module, "INCIDENT_CLASSES", {k: v for k, v in evidence_kinds.INCIDENT_CLASSES.items()
                                                       if k != KIND}, raising=False)
    state = ev.run_state(incidents=[{k: v for k, v in i.items() if k != "class"} for i in incidents],
                         steps_judged=True, status=None, status_expected=False)
    assert state["state"] == "unhealthy"


def test_the_summary_says_what_was_masked_and_where():
    evidence = tensorquill.build_evidence([clean(0), masked(1, mb=1)])
    [hit] = hits(evidence)
    from tensorquill.judge import incident_sentence

    line = incident_sentence(hit)
    assert "step 1" in line and "1 of 2" in line and "microbatch 1" in line




class TinyLM(nn.Module):
    def __init__(self, vocab=32, width=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.out = nn.Linear(width, vocab)

    def forward(self, input_ids):
        return self.out(self.emb(input_ids))


def loss_of(model, batch):
    logits = model(batch["input_ids"])[:, :-1]
    target = batch["labels"][:, 1:]
    total = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=I,
                                        reduction="sum")
    return total / (target != I).sum().clamp(min=1)


def sft_batch(mask_terminator=False, all_masked=False):
    ids = torch.tensor([[3, 4, 10, 11, 12, EOS, 0, 0], [3, 5, 13, 14, EOS, 0, 0, 0]])
    attention = (torch.arange(8) < torch.tensor([[6], [5]])).long()
    reply = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0, 0, 0]])
    labels = torch.where(reply.bool(), ids, torch.full_like(ids, I))
    if mask_terminator:
        labels = torch.where(ids == EOS, torch.full_like(ids, I), labels)
    if all_masked:
        labels = torch.full_like(ids, I)
    return {"input_ids": ids, "attention_mask": attention, "assistant_masks": reply, "labels": labels}


def train(tmp_path, plan, *, spec=None, name="run", batch_stats=True, accumulate=2, indexed=False):
    """Trains `TinyLM` on CPU for `len(plan) // accumulate` steps; `plan` is one batch a microbatch. With `indexed`,
    `plan` is watched through a map-style `DataLoader` (`batch_size=None`), whose sampler gives each batch's index,
    so the steps carry a `batch_hash`; a plain list watched as it is gives none."""
    torch.manual_seed(0)
    model = TinyLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / f"{name}.jsonl"
    session = tensorquill.init(model, run_id=name, sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    source = torch.utils.data.DataLoader(plan, batch_size=None) if indexed else plan
    loader = session.watch_loader(source, batch_stats=batch_stats, reply_endings=spec)
    for index, batch in enumerate(loader):
        (loss_of(model, batch) / accumulate).backward()
        if (index + 1) % accumulate == 0:
            opt.step()
            opt.zero_grad()
    session.close()
    return path, tensorquill.load_records(path)


SPEC = ReplyEndings(EOS, reply_mask="assistant_masks", require=True, pad_token_id=0)


def test_a_plain_loop_finds_the_masked_terminator_at_its_step_and_microbatch(tmp_path):
    plan = [sft_batch(), sft_batch(), sft_batch(), sft_batch(mask_terminator=True), sft_batch(), sft_batch()]
    _, records = train(tmp_path, plan, spec=SPEC)
    assert [r["data"]["reply_endings"]["masked"] for r in records] == [0, 2, 0]
    evidence = tensorquill.build_evidence(records)
    [hit] = hits(evidence)
    assert (hit["step"], hit["first_microbatch"], hit["masked"], hit["eligible"]) == (1, 1, 2, 4)
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert not [i for i in evidence["incidents"] if i["kind"] == "loss_mask_empty"]


def test_the_healthy_twin_stays_clean(tmp_path):
    """The twin is watched through a map-style loader, an index source: `watch_loader` over a plain list records no
    `batch_hash`, so `data_stalled`'s `same_batch` half truly cannot look there and the run reads degraded with a
    `data_hash` entry (join, Dec 12, 2026), which is not this rule's to hide."""
    _, records = train(tmp_path, [sft_batch() for _ in range(6)], spec=SPEC, indexed=True)
    assert all(r["data"].get("batch_hash") for r in records)
    evidence = tensorquill.build_evidence(records)
    assert not hits(evidence) and not entries(evidence)
    assert evidence["kind_checks"][KIND]["value"] == "checked"
    assert evidence["run_state"]["state"] == "healthy" or "no_status" in json.dumps(evidence["run_state"])


def test_a_completely_masked_microbatch_has_one_headline(tmp_path):
    plan = [sft_batch(), sft_batch(all_masked=True), sft_batch(), sft_batch()]
    _, records = train(tmp_path, plan, spec=SPEC)
    evidence = tensorquill.build_evidence(records)
    assert [i["kind"] for i in evidence["incidents"] if i["kind"] in (KIND, "loss_mask_empty")] == ["loss_mask_empty"]
    assert records[0]["data"]["reply_endings"]["empty_batch"] == 2


def test_the_default_capture_writes_no_new_key(tmp_path):
    plan = [sft_batch() for _ in range(4)]
    _, with_stats = train(tmp_path, plan, name="stats")
    _, plain = train(tmp_path, plan, name="plain", batch_stats=False)
    assert all("reply_endings" not in r.get("data", {}) for r in with_stats + plain)
    step = DataStep()
    step.add([1, 2], {"epoch": 0})
    assert step.record() == {"batches": 1, "batch_hash": step.record()["batch_hash"], "epoch": 0}


def test_a_batch_that_cannot_be_read_never_raises_into_training(tmp_path):
    broken = {k: v for k, v in sft_batch().items() if k != "assistant_masks"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, records = train(tmp_path, [broken, sft_batch(), broken, broken], spec=SPEC)
    blocks = [r["data"]["reply_endings"] for r in records]
    assert [(b["counted"], b["unread"]) for b in blocks] == [(1, 1), (0, 2)]
    assert "assistant_masks" in blocks[0]["unread_reason"]
    evidence = tensorquill.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"


def test_a_count_that_raises_is_unread_and_training_goes_on(tmp_path, monkeypatch):
    import tensorquill.reply_endings as re_mod

    def boom(*a, **k):
        raise RuntimeError("secret token 12345")

    monkeypatch.setattr(re_mod, "_count", boom)
    _, records = train(tmp_path, [sft_batch(), sft_batch()], spec=SPEC)
    reply = records[0]["data"]["reply_endings"]
    assert reply["unread"] == 2 and "RuntimeError" in reply["unread_reason"]
    assert "12345" not in json.dumps(records)


def test_no_raw_ids_or_labels_are_recorded(tmp_path):
    _, records = train(tmp_path, [sft_batch(mask_terminator=True), sft_batch()], spec=SPEC)
    reply = records[0]["data"]["reply_endings"]
    assert set(reply) <= {"policy", "boundary", "mask_key", "shift", "terminators", "ignore_index", "counted",
                          "unread", "unread_reason", "first_masked_mb", "masked_mbs", *COUNT_FIELDS}


def test_session_data_with_a_spec_and_no_batch_is_unread(tmp_path):
    model = TinyLM()
    path = tmp_path / "nobatch.jsonl"
    session = tensorquill.init(model, run_id="nobatch", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None, auto_step=False)
    session.data([0, 1], reply_endings=SPEC)
    session.step()
    session.close()
    [record] = tensorquill.load_records(path)
    assert record["data"]["reply_endings"]["unread"] == 1


def test_the_example_passes_each_case_and_fails_when_the_rule_is_off(tmp_path, monkeypatch, capsys):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "examples" / "reply_terminator_check.py"
    loaded = importlib.util.spec_from_file_location("reply_terminator_check", path)
    example = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(example)
    assert example.main(["--case", "all", "--out", str(tmp_path / "on")]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines() if line[:4] in ("PASS", "FAIL")] == [
        "PASS"] * 4
    from tensorquill import reply_terminator

    monkeypatch.setattr(reply_terminator.ReplyTerminatorMasked, "_violation", lambda *args: None)
    assert example.main(["--case", "masked", "--out", str(tmp_path / "off")]) == 1


def test_counts_kept_on_the_device_are_moved_at_the_flush_and_equal_the_counts_read_at_once(tmp_path):
    from tensorquill.reply_endings import reply_endings_for

    def run(name, defer):
        model = TinyLM()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        path = tmp_path / f"{name}.jsonl"
        session = tensorquill.init(model, run_id=name, sink=tensorquill.JsonlSink(path), every=2,
                                   heartbeat_seconds=None, stack_seconds=None)
        for index, batch in enumerate([sft_batch(), sft_batch(mask_terminator=True), sft_batch(), sft_batch()]):
            counts = reply_endings_for(batch, SPEC, defer_device=defer)
            if defer == "always":
                assert all(isinstance(v, torch.Tensor) and v.dim() == 0 for v in counts["counts"].values())
            session.data([index], reply_counts=counts)
            loss_of(model, batch).backward()
            opt.step()
            opt.zero_grad()
        session.close()
        return [r["data"]["reply_endings"] for r in tensorquill.load_records(path)]

    deferred, at_once = run("deferred", "always"), run("at-once", False)
    assert deferred == at_once and [b["masked"] for b in deferred] == [0, 2, 0, 0]
    assert all(isinstance(b[field], int) for b in deferred for field in COUNT_FIELDS)


def test_the_all_ranks_view_groups_the_same_masked_terminator_on_every_rank():
    from tensorquill.evidence_all_ranks import _incident_identity

    def judged(rank, masked, step=2):
        records = [{**r, "rank": rank} for r in (clean(0), clean(1), masked_rec(step, masked), clean(3))]
        [hit] = hits(tensorquill.build_evidence(records))
        return hit

    def masked_rec(step, count):
        return rec(step, block(masked=count, supervised=4 - count, first_masked_mb=1, masked_mbs=[1]))

    first, second = judged(0, 1), judged(1, 2)
    assert first["rank"] != second["rank"] and first["masked"] != second["masked"]
    assert _incident_identity(first) == _incident_identity(second)
    assert _incident_identity(judged(1, 1, step=1)) != _incident_identity(first)
