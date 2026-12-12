"""Row 29's masked reply terminator, caught on a plain PyTorch loop, beside a run that trains it.

A tiny language model is trained on chat-shaped batches (a user turn, then an assistant reply that ends on an
end-of-turn token), two microbatches an optimizer step. Each batch is moved to the device and then noted with
`session.data(index, batch=batch, reply_endings=...)`, so its counts are made where the batch is. Each batch carries `input_ids`, `attention_mask`, `labels` (Hugging Face's convention: the model shifts them) and the
template's `assistant_masks`. The record keeps only counts, never a token.

- `--case healthy`: every reply's terminator is a loss target; under `require=True` the kind reads `checked` with no
  incident.
- `--case masked`: the collator leaves the terminator's label at -100 in one microbatch of step 1, as a template whose
  assistant span stops before its end-of-turn token does; under `require=True` it is `reply_terminator_masked` at
  step 1, microbatch 1, 2 of the step's 4 replies.
- `--case observe`: the same batches with no policy declared; the kind reads `unavailable` and `not_checked` holds
  `reply_terminator_policy` with the counts.
- `--case unread`: the batches lack the declared mask key; the kind reads `unavailable` with
  `reply_endings_unread`, and training goes on.

Prints a PASS or FAIL line per case and exits 1 if any fails. With `--device cuda` the counts are made on the GPU and
stay there, as 0-d tensors, until the step's flush moves them with the step's other batch counts.

    python examples/reply_terminator_check.py --case all --out runs/reply-terminator
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

import tensorquill
from tensorquill.reply_endings import ReplyEndings

EOT = 2
PAD = 0
STEPS = 3
ACCUMULATE = 2
CASES = ("healthy", "masked", "observe", "unread")
KIND = "reply_terminator_masked"


class TinyLM(torch.nn.Module):
    """An embedding and a linear head: enough for a loss over next-token targets."""

    def __init__(self, vocab: int = 32, width: int = 16) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, width)
        self.head = torch.nn.Linear(width, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(ids))


def chat_batch(*, mask_terminator: bool, with_mask: bool = True) -> dict[str, torch.Tensor]:
    """Two right-padded rows: a user turn (3, 4, x), then the assistant's reply (5, 6, y..., EOT)."""
    rows = [[3, 4, 10, 5, 6, 11, 12, EOT, PAD], [3, 4, 13, 5, 6, 14, EOT, PAD, PAD]]
    ids = torch.tensor(rows)
    attention = (ids != PAD).long()
    reply = torch.zeros_like(ids)
    reply[0, 5:8] = 1
    reply[1, 5:7] = 1
    labels = torch.where(reply.bool(), ids, torch.full_like(ids, -100))
    if mask_terminator:
        labels[ids == EOT] = -100
    batch = {"input_ids": ids, "attention_mask": attention, "labels": labels}
    if with_mask:
        batch["assistant_masks"] = reply
    return batch


def plan(case: str) -> list[dict[str, torch.Tensor]]:
    """One batch a microbatch; in every case but `healthy` microbatch 1 of step 1 masks its terminator."""
    out = []
    for step in range(STEPS):
        for mb in range(ACCUMULATE):
            masked = case != "healthy" and step == 1 and mb == 1
            out.append(chat_batch(mask_terminator=masked, with_mask=case != "unread"))
    return out


def loss_of(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(batch["input_ids"])[:, :-1]
    target = batch["labels"][:, 1:]
    kept = target != -100
    losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                               target.clamp(min=0).reshape(-1), reduction="none")
    return (losses * kept.reshape(-1)).sum() / kept.sum().clamp(min=1)


def run(case: str, out: Path, device: str) -> dict[str, Any]:
    torch.manual_seed(0)
    model = TinyLM().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    spec = ReplyEndings(EOT, reply_mask="assistant_masks", require=case != "observe", pad_token_id=PAD)
    path = out / f"reply-{case}.rank0.jsonl"
    session = tensorquill.init(model, run_id=f"reply-{case}", sink=tensorquill.JsonlSink(path), every=1,
                               heartbeat_seconds=None, stack_seconds=None)
    for n, batch in enumerate(plan(case)):
        batch = {key: value.to(device) for key, value in batch.items()}
        session.data([n], batch=batch, reply_endings=spec)
        (loss_of(model, batch) / ACCUMULATE).backward()
        if n % ACCUMULATE == ACCUMULATE - 1:
            optimizer.step()
            optimizer.zero_grad()
    session.close()
    return tensorquill.build_evidence(tensorquill.load_records(path))


def verdict(case: str, evidence: dict[str, Any]) -> list[str]:
    """What is wrong with `evidence` for `case`, or nothing."""
    hits = [i for i in evidence["incidents"] if i["kind"] == KIND]
    value = evidence["kind_checks"][KIND]["value"]
    entries = [e for e in evidence.get("not_checked") or () if KIND in (e.get("kinds") or ())]
    checks = [e["check"] for e in entries]
    problems = []
    if case == "healthy" and (hits or value != "checked" or entries):
        problems.append(f"expected checked and clean, got {value}, {len(hits)} incidents, {checks}")
    if case == "masked":
        found = [(i["step"], i.get("first_microbatch"), i["masked"], i["eligible"]) for i in hits]
        if found != [(1, 1, 2, 4)] or value != "checked":
            problems.append(f"expected one incident at step 1, microbatch 1, 2 of 4; got {found}, {value}")
    if case == "observe" and (hits or value != "unavailable" or checks != ["reply_terminator_policy"]):
        problems.append(f"expected unavailable with reply_terminator_policy, got {value}, {checks}, {len(hits)}")
    if case == "unread" and (hits or value != "unavailable" or "reply_endings_unread" not in checks):
        problems.append(f"expected unavailable with reply_endings_unread, got {value}, {checks}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    parser.add_argument("--out", type=Path, default=Path("tensorquill-out/reply-terminator"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for case in CASES if args.case == "all" else (args.case,):
        evidence = run(case, args.out, args.device)
        problems = verdict(case, evidence)
        failed = failed or bool(problems)
        state = evidence["run_state"]["state"]
        print(f"{'FAIL' if problems else 'PASS'} {case}: {KIND} {evidence['kind_checks'][KIND]['value']}, run {state}"
              + "".join(f"; {p}" for p in problems))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
