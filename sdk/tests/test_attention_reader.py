"""The probe's attention readers (`tensorquill.probe.AttentionReader`, given as `init(..., attention_readers=[...])`) on
a plain loop's model whose attention calls a kernel of its own, never `scaled_dot_product_attention`, through a reader
written in the tests (`_attention_kernels.py`). OLMo-core's reader is held in `test_olmo_core_attention_reader.py`,
the probe with a reader on blocks compiled one by one in `test_per_block_compile.py`, and on a sharded model in
`test_probe_on_a_model_sharded_on_one_rank.py` and `test_probe_on_a_model_sharded_across_ranks.py`.

Deliberate breaks in `probe.py`'s `_readers_switched`, each taken out again (PyTorch 2.15.0, macOS on arm64, Dec 18,
2026): with no restore called, 5 of this file's tests fail, the restored-kernel rows among them, with the two
reader rows of `test_per_block_compile.py` and three reader rows of `test_probe_on_a_model_sharded_on_one_rank.py`;
with the switch left out (a restore recorded but no switch made), 5 fail here, with those two compiled rows and four
reader rows of the one-rank file. Measured again here after this file grew to 20 tests (same day and versions): 10
fail with no restore called and 11 with the switch left out.
"""

from __future__ import annotations

import threading

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tensorquill
from tensorquill.probe import AttentionReader

from _attention_kernels import KernelReader, OwnKernel, SdpaKernel

WIDTH, HEADS, VOCAB, STEPS, PROBE_EVERY = 16, 4, 32, 4, 2
PROBE = torch.randint(0, VOCAB, (2, 8), generator=torch.Generator().manual_seed(1))
ATTN_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")


class Attention(nn.Module):
    """Holds the kernel one level below the block, so the reader names `blocks.N.attn` and the attention series is
    keyed `blocks.N`."""

    def __init__(self, kernel: type[nn.Module]) -> None:
        super().__init__()
        self.kernel = kernel()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.kernel(q, k, v)


class Block(nn.Module):
    def __init__(self, kernel: type[nn.Module]) -> None:
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.attn = Attention(kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        y = self.attn(q, k, v)
        return x + self.out(y.transpose(1, 2).reshape(batch, tokens, WIDTH))


class Toy(nn.Module):
    def __init__(self, kernel: type[nn.Module] = OwnKernel) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.blocks = nn.ModuleList(Block(kernel) for _ in range(2))
        self.head = nn.Linear(WIDTH, VOCAB)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def _train(model: nn.Module, *, steps: int = STEPS, probe=PROBE, **init) -> list[dict]:
    sink = tensorquill.MemorySink()
    options = {"probe": probe, "probe_every": PROBE_EVERY} if probe is not None else {}
    session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None, **options, **init)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    data = torch.Generator().manual_seed(2)
    for _ in range(steps):
        ids = torch.randint(0, VOCAB, (2, 8), generator=data)
        F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
        optimizer.step()
        optimizer.zero_grad()
    session.close()
    return sink.records


def _probes(records: list[dict]) -> list[dict]:
    return [r["probe"] for r in records if "probe" in r]


def test_a_reader_written_here_gives_a_plain_loops_own_kernel_the_attention_statistics_of_pytorchs_call():
    """With the reader, the probe records each block's attention as for the same model whose kernel is PyTorch's
    call, and the note says the reader switched it; without it, the record is as before: no attention, today's note."""
    read = _probes(_train(Toy(), attention_readers=[KernelReader()]))
    native = _probes(_train(Toy(SdpaKernel)))
    alone = _probes(_train(Toy()))
    assert len(read) == len(native) == len(alone) == STEPS // PROBE_EVERY
    for got, want, before in zip(read, native, alone):
        assert "error" not in got and set(got["attention"]) == set(want["attention"]) == {"blocks.0", "blocks.1"}
        assert got["attention_note"] == KernelReader.note and "attention_not_read" not in got
        for name, att in want["attention"].items():
            for key in ("max_logit", "entropy", "entropy_share"):
                assert got["attention"][name][key] == pytest.approx(att[key], rel=1e-5, abs=1e-6), (name, key)
        assert before["attention"] == {} and before["attention_note"] == "no scaled_dot_product_attention call seen"
        assert "attention_not_read" not in before
    kinds = tensorquill.build_evidence(_train(Toy(), attention_readers=[KernelReader()]))["kind_checks"]
    assert all(kinds[kind]["value"] != "unavailable" for kind in ATTN_KINDS), kinds


def _kernels(model: nn.Module) -> list[tuple[str, list[str], int]]:
    return [(name, list(m._modules), id(m._modules.get("kernel"))) for name, m in model.named_modules()]


@pytest.mark.parametrize("raises", [None, "inside", "after"], ids=["returned", "inside", "after"])
def test_after_the_probe_every_module_holds_its_own_kernel_and_training_is_bit_for_bit_as_without_it(raises):
    """Whether the probe's pass returned or raised (inside the forward or after it), every module holds the very
    kernel object it held before, in its place among its children, and the parameters are bit for bit those of the
    same training without a probe."""
    model = Toy()
    before = _kernels(model)

    def probe(m):
        if raises == "inside":
            hook = m.blocks[1].register_forward_pre_hook(lambda *_: (_ for _ in ()).throw(RuntimeError("planted")))
            try:
                return m(PROBE)
            finally:
                hook.remove()
        out = m(PROBE)
        if raises == "after":
            raise RuntimeError("planted after the forward")
        return out

    records = _train(model, probe=probe, attention_readers=[KernelReader()])
    assert _kernels(model) == before
    probes = _probes(records)
    assert len(probes) == STEPS // PROBE_EVERY
    assert all(("error" in p) == (raises is not None) for p in probes), probes
    plain = Toy()
    _train(plain, probe=None)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), plain.parameters()))


class _Refusing(KernelReader):
    """Switches every module but those named in `refuse`, whose switch raises."""

    def __init__(self, *refuse: str) -> None:
        self.refuse = refuse

    def modules(self, model):
        self.names = {id(m): name for name, m in super().modules(model)}
        return super().modules(model)

    def switch(self, module, unread):
        if self.names[id(module)] in self.refuse:
            raise RuntimeError("this kernel takes no switch")
        return super().switch(module, unread)


REFUSED = "switching it raised RuntimeError: this kernel takes no switch"


def _listed_in_every_reader(records: list[dict], tmp_path, entry: dict, value: str) -> None:
    """`entry` is the evidence's one `attention_not_read` entry and each attention kind reads `value`, naming the
    modules not judged while it is checked: in `build_evidence`, in a `RankJudge` fed one record at a time, in the
    command line's summary, in the judge's report, and in the MCP tools on the records file; and in the all-ranks
    view of these records as rank 1 beside a rank that read every module, with the command line's summary of that
    folder (`--rank all`) and its MCP answer; the judge's report read back is `build_evidence` (`_j5`)."""
    from tensorquill import evidence as ev
    from tensorquill import judge as jd
    from tensorquill.compare import open_run

    from _reader_helpers import call, write
    from test_judge_report import _j5

    records = [{**r, "run_id": "attn"} for r in records]
    evidence = tensorquill.build_evidence(records)
    judge = ev.RankJudge()
    for record in records:
        judge.feed([record])
    fed = judge.evidence()
    assert fed["not_checked"] == evidence["not_checked"] and fed["kind_checks"] == evidence["kind_checks"]
    assert [e for e in evidence["not_checked"] if e["check"] == "attention_not_read"] == [entry]
    for kind in ATTN_KINDS:
        check = evidence["kind_checks"][kind]
        assert check["value"] == value, (kind, check)
        if value == "checked":
            assert check["modules_not_judged"] == entry["modules"], (kind, check)
        else:
            assert check["check"] == "attention_not_read" and check["reason"] == entry["reason"], (kind, check)
            assert "modules_not_judged" not in check, (kind, check)
    assert f"Not checked (attention_not_read): {entry['reason']}" in ev.incident_summary(evidence)
    report = jd.report_from_evidence(fed, attempt=0, last_step=records[-1]["step"], steps=judge.count)
    assert entry in report["not_checked"]
    assert _j5(tmp_path / "report", records) == []
    assert all(report["kind_checks"][kind] == evidence["kind_checks"][kind] for kind in ATTN_KINDS)
    answer = call(write(tmp_path / "file" / "attn.rank0.jsonl", records), "list_incidents")
    assert entry in answer["not_checked"]
    assert all((answer["kinds"]["unavailable"].get(kind) == entry["reason"]) == (value == "unavailable")
               for kind in ATTN_KINDS), answer["kinds"]["unavailable"]
    if value == "checked":
        assert all(answer["kind_checks"][kind]["modules_not_judged"] == entry["modules"] for kind in ATTN_KINDS)

    folder = tmp_path / "ranks"
    write(folder / "attn.rank0.jsonl", [{**r, "run_id": "attn"} for r in _train(Toy(), attention_readers=[KernelReader()])])
    write(folder / "attn.rank1.jsonl", [{**r, "rank": 1} for r in records])
    view = open_run("attn", source=folder)["evidence"]
    assert view["not_checked_by_rank"] == [{"rank": 1, "not_checked": evidence["not_checked"]}]
    assert f"Not checked on rank 1 (attention_not_read): {entry['reason']}" in ev.incident_summary(
        ev.all_ranks_evidence(folder))
    status = call(folder, "get_all_ranks_status")
    assert {**entry, "ranks": "1"} in status["not_checked"]
    for kind in ATTN_KINDS:
        assert view["kind_checks"][kind]["value"] == value, kind
        assert (kind in status["kinds"]["unavailable"]) == (value == "unavailable"), kind
        if value == "checked":
            assert view["kind_checks"][kind]["modules_not_judged"] == entry["modules"]
            assert view["kind_checks"][kind]["modules_not_judged_by_rank"] == {"1": entry["modules"]}
            assert status["kind_checks"][kind]["modules_not_judged_by_rank"] == {"1": entry["modules"]}


def test_one_module_the_reader_cannot_switch_is_listed_and_the_attention_kinds_stay_checked_on_the_others(tmp_path):
    """The reader names `blocks.1.attn`; the record names it by its block, `blocks.1`, the key its attention would
    have in `attention`. As for modules whose layers were not read, the kinds stay checked on the module that was read
    and the one that was not is listed, in every reader."""
    records = _train(Toy(), attention_readers=[_Refusing("blocks.1.attn")])
    for probe in _probes(records):
        assert set(probe["attention"]) == {"blocks.0"}
        assert probe["attention_not_read"] == {"blocks.1": REFUSED}
    _listed_in_every_reader(records, tmp_path, {
        "check": "attention_not_read", "coverage": "partial", "modules": ["blocks.1"],
        "reason": f"the probe read no attention of blocks.1: {REFUSED}", "step": PROBE_EVERY - 1}, "checked")


def test_with_no_module_read_the_attention_kinds_read_unavailable(tmp_path):
    records = _train(Toy(), attention_readers=[_Refusing("blocks.0.attn", "blocks.1.attn")])
    for probe in _probes(records):
        assert probe["attention"] == {} and probe["attention_not_read"] == {"blocks.0": REFUSED, "blocks.1": REFUSED}
    _listed_in_every_reader(records, tmp_path, {
        "check": "attention_not_read", "coverage": "none", "kinds": list(ATTN_KINDS), "modules": ["blocks.0", "blocks.1"],
        "reason": f"the probe read no attention of blocks.0: {REFUSED}; the probe read no attention of blocks.1: {REFUSED}",
        "step": PROBE_EVERY - 1}, "unavailable")


class _ModulesRaiseOnce(KernelReader):
    """Its modules() raises at the first probe only; later probes switch every module."""

    def __init__(self) -> None:
        self.raised = False

    def modules(self, model):
        if not self.raised:
            self.raised = True
            raise RuntimeError("planted in modules()")
        return super().modules(model)


LIST_FAILED = "the attention reader {} failed: its modules() raised RuntimeError: planted in modules()"


def test_a_reader_that_cannot_list_its_modules_beside_a_block_read_natively_leaves_the_attention_kinds_unavailable(tmp_path):
    """`blocks.0` calls PyTorch's attention and is read without the reader; the reader's modules() raises, so nobody
    knows which modules went unread. The kinds read unavailable with the entry's reason, never checked, in every
    reader."""
    model = Toy()
    model.blocks[0].attn.kernel = SdpaKernel()
    records = _train(model, attention_readers=[_BrokenModules()])
    assert all(set(p["attention"]) == {"blocks.0"} for p in _probes(records))
    _listed_in_every_reader(records, tmp_path, {
        "check": "attention_not_read", "coverage": "partial", "kinds": list(ATTN_KINDS), "readers": ["_BrokenModules"],
        "reason": LIST_FAILED.format("_BrokenModules"), "step": PROBE_EVERY - 1}, "unavailable")


def test_a_reader_that_failed_to_list_its_modules_at_one_probe_leaves_the_kinds_unavailable_from_it_on(tmp_path):
    """The first probe's reader fails to list its modules; the later probes read every module. The kinds read
    unavailable from that probe on, in `build_evidence` and in a `RankJudge` fed the records in two parts at every
    cut, the failing probe in one and the clean ones in the other."""
    from tensorquill import evidence as ev

    records = [{**r, "run_id": "attn"} for r in _train(Toy(), steps=3 * PROBE_EVERY, attention_readers=[_ModulesRaiseOnce()])]
    first, *later = _probes(records)
    assert first["attention_reader_failed"] == {"_ModulesRaiseOnce": "its modules() raised RuntimeError: planted in modules()"}
    assert later and all(set(p["attention"]) == {"blocks.0", "blocks.1"} and "attention_reader_failed" not in p
                         for p in later)
    evidence = tensorquill.build_evidence(records)
    for cut in range(len(records) + 1):
        judge = ev.RankJudge()
        judge.feed(records[:cut])
        judge.feed(records[cut:])
        fed = judge.evidence()
        assert fed["not_checked"] == evidence["not_checked"] and fed["kind_checks"] == evidence["kind_checks"], cut
    _listed_in_every_reader(records, tmp_path, {
        "check": "attention_not_read", "coverage": "partial", "kinds": list(ATTN_KINDS), "readers": ["_ModulesRaiseOnce"],
        "reason": LIST_FAILED.format("_ModulesRaiseOnce"), "step": PROBE_EVERY - 1}, "unavailable")


def test_a_reader_that_cannot_list_its_modules_at_a_probe_that_raises_is_on_its_error_record(tmp_path):
    """The first probe's reader fails to list its modules and its pass then raises; the later probes read every module.
    The error record names the reader under `attention_reader_failed` as a probe record that did not raise does, and
    the attention kinds read unavailable from that probe on, beside the probe's own entry, in `build_evidence` and in
    a `RankJudge` fed one record at a time and in two parts at every cut; the command line's summary, the judge's report
    (read back as `build_evidence`, `_j5`) and MCP `list_incidents` give the entry; training is not raised into under
    `-W error`. The kinds' own reason is the probe entry's, which comes first."""
    import warnings

    from tensorquill import evidence as ev
    from tensorquill import judge as jd

    from _reader_helpers import call, write
    from test_judge_report import _j5

    calls = []

    def probe(m):
        calls.append(1)
        m(PROBE)
        if len(calls) == 1:
            raise RuntimeError("planted after the forward")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records = _train(Toy(), steps=3 * PROBE_EVERY, probe=probe, attention_readers=[_ModulesRaiseOnce()])
    records = [{**r, "run_id": "attn"} for r in records]
    first, *later = _probes(records)
    assert first == {"error": "RuntimeError: planted after the forward",
                     "attention_reader_failed": {"_ModulesRaiseOnce": "its modules() raised RuntimeError: planted in modules()"}}
    assert later and all("error" not in p and set(p["attention"]) == {"blocks.0", "blocks.1"}
                         and "attention_reader_failed" not in p for p in later)
    entry = {"check": "attention_not_read", "coverage": "partial", "kinds": list(ATTN_KINDS),
             "readers": ["_ModulesRaiseOnce"], "reason": LIST_FAILED.format("_ModulesRaiseOnce"), "step": PROBE_EVERY - 1}
    evidence = tensorquill.build_evidence(records)
    assert [e for e in evidence["not_checked"] if e["check"] == "attention_not_read"] == [entry]
    assert all(evidence["kind_checks"][kind]["value"] == "unavailable" for kind in ATTN_KINDS), evidence["kind_checks"]
    judge = ev.RankJudge()
    for record in records:
        judge.feed([record])
    fed = judge.evidence()
    assert fed["not_checked"] == evidence["not_checked"] and fed["kind_checks"] == evidence["kind_checks"]
    for cut in range(len(records) + 1):
        judge = ev.RankJudge()
        judge.feed(records[:cut])
        judge.feed(records[cut:])
        fed = judge.evidence()
        assert fed["not_checked"] == evidence["not_checked"] and fed["kind_checks"] == evidence["kind_checks"], cut
    assert f"Not checked (attention_not_read): {entry['reason']}" in ev.incident_summary(evidence)
    report = jd.report_from_evidence(fed, attempt=0, last_step=records[-1]["step"], steps=judge.count)
    assert entry in report["not_checked"]
    assert _j5(tmp_path / "report", records) == []
    assert entry in call(write(tmp_path / "file" / "attn.rank0.jsonl", records), "list_incidents")["not_checked"]


def test_a_module_listed_as_not_read_at_one_probe_is_still_judged_on_the_probes_that_read_it():
    """`blocks.1` is not read at the second probe and read at every other, then collapses: what was read of it is
    judged, the incident on it stands, and the attention kinds still list it under `modules_not_judged`, in
    `build_evidence` and in a `RankJudge` fed one record at a time."""
    from tensorquill import evidence as ev

    from test_attention import probe_run, steady

    def unread(i, probe):
        if i == 1:
            probe["attention_not_read"] = {"blocks.1": "planted: not read at this probe"}

    records = probe_run({"blocks.0": steady(), "blocks.1": lambda i: None if i == 1 else (0.15 if i >= 5 else 0.4, 10.0)},
                        8, extra=unread)
    judge = ev.RankJudge()
    for record in records:
        judge.feed([record])
    for evidence in (tensorquill.build_evidence(records), judge.evidence()):
        assert [(i["kind"], [m["module"] for m in i["modules"]]) for i in evidence["incidents"]
                if i["kind"] in ATTN_KINDS] == [("attention_collapse", ["blocks.1"])]
        assert all(evidence["kind_checks"][kind]["value"] == "checked"
                   and evidence["kind_checks"][kind]["modules_not_judged"] == ["blocks.1"] for kind in ATTN_KINDS)


def test_modules_switched_before_one_whose_switch_raises_are_put_back():
    """`blocks.0.attn` is switched before `blocks.1.attn`'s switch raises; after every probe it holds its very kernel
    again and training is bit for bit that of a run without a probe."""
    model = Toy()
    before = _kernels(model)
    records = _train(model, attention_readers=[_Refusing("blocks.1.attn")])
    assert all(p["attention_not_read"] == {"blocks.1": REFUSED} for p in _probes(records))
    assert _kernels(model) == before
    plain = Toy()
    _train(plain, probe=None)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), plain.parameters()))


def test_after_a_restore_that_raises_the_modules_switched_before_it_are_still_put_back():
    """The probe puts the last switched back first: `blocks.1.attn`'s restore raises first, and `blocks.0.attn`, switched
    before it, is still put back."""
    model = Toy()
    own = model.blocks[0].attn.kernel
    reader = _RestoreFailsOnce()
    reader.stuck = model.blocks[1].attn
    with pytest.warns(RuntimeWarning, match="put back"):
        records = _train(model, steps=PROBE_EVERY, attention_readers=[reader])
    assert _probes(records)[0]["attention_restore_failed"] == {"blocks.1": "RuntimeError: planted in restore"}
    assert model.blocks[0].attn.kernel is own


class _Unreading(KernelReader):
    """Switches each module to a kernel that computes no call itself: it calls `unread` and the module's own kernel."""

    def switch(self, module, unread):
        own = module.kernel

        class Back(nn.Module):
            def forward(self, q, k, v):
                unread("planted: this call is not one PyTorch's call computes the same")
                return own(q, k, v)

        module.kernel = Back()
        return lambda: setattr(module, "kernel", own)


def test_a_call_the_switched_module_does_not_compute_is_computed_by_its_own_kernel_and_named():
    model = Toy()
    reference = Toy()
    records = _train(model, attention_readers=[_Unreading()])
    for probe in _probes(records):
        assert probe["attention"] == {}
        assert probe["attention_not_read"] == {
            name: "planted: this call is not one PyTorch's call computes the same" for name in ("blocks.0", "blocks.1")}
    _train(reference, probe=None)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), reference.parameters()))


class _BrokenModules(KernelReader):
    def modules(self, model):
        raise RuntimeError("planted in modules()")


class _BrokenRestore(KernelReader):
    """Its restore of `blocks.0` raises before it puts the kernel back."""

    def switch(self, module, unread):
        restore = super().switch(module, unread)
        if module is self.first:
            def broken():
                raise RuntimeError("planted in restore")
            return broken
        return restore


def test_a_reader_that_raises_listing_or_restoring_never_raises_into_training_and_is_on_the_record():
    records = _train(Toy(), attention_readers=[_BrokenModules()])
    for probe in _probes(records):
        assert probe["attention"] == {} and "error" not in probe and "attention_not_read" not in probe
        assert probe["attention_reader_failed"] == {"_BrokenModules": "its modules() raised RuntimeError: planted in modules()"}
    entry = next(e for e in tensorquill.build_evidence(records)["not_checked"] if e["check"] == "attention_not_read")
    assert entry == {"check": "attention_not_read", "coverage": "none", "kinds": list(ATTN_KINDS),
                     "readers": ["_BrokenModules"], "step": PROBE_EVERY - 1,
                     "reason": "the attention reader _BrokenModules failed: its modules() raised RuntimeError: planted in"
                               " modules()"}

    model = Toy()
    reader = _BrokenRestore()
    reader.first = model.blocks[0].attn
    own = model.blocks[1].attn.kernel
    records = _train(model, attention_readers=[reader])
    first = _probes(records)[0]
    assert first["attention_restore_failed"] == {"blocks.0": "RuntimeError: planted in restore"}
    assert set(first["attention"]) == {"blocks.0", "blocks.1"}
    assert model.blocks[1].attn.kernel is own


class _RestoreFailsOnce(KernelReader):
    """At the first probe its restore of `blocks.1.attn` raises before it puts the kernel back; every other restore is
    made. Later probes find that module no more (its kernel is not an `OwnKernel`), so their records look clean."""

    def __init__(self) -> None:
        self.failed = False

    def switch(self, module, unread):
        restore = super().switch(module, unread)
        if module is self.stuck and not self.failed:
            def broken():
                self.failed = True
                raise RuntimeError("planted in restore")
            return broken
        return restore


RESTORE_WHY = ("blocks.1 was not put back after the probe at step 1: its restore raised RuntimeError: planted in restore,"
               " so it may still hold what the attention reader switched it to")


def test_a_restore_that_raises_is_warned_once_and_the_module_is_listed_from_that_probe_on_in_every_reader(tmp_path):
    model = Toy()
    reader = _RestoreFailsOnce()
    reader.stuck = model.blocks[1].attn
    with pytest.warns(RuntimeWarning) as warned:
        records = _train(model, steps=3 * PROBE_EVERY, attention_readers=[reader])
    said = [str(w.message) for w in warned if "put back" in str(w.message)]
    assert said == ["TensorQuill's attention reader could not put back after the probe the module blocks.1 (RuntimeError:"
                    " planted in restore): it may still hold what the reader switched it to, and the evidence lists it"
                    " under not_checked (attention_not_read) from this step on."]
    first, *later = _probes(records)
    assert first["attention_restore_failed"] == {"blocks.1": "RuntimeError: planted in restore"}
    assert later and all("attention_restore_failed" not in p and "attention_not_read" not in p for p in later)
    assert all(set(p["attention"]) == {"blocks.0", "blocks.1"} for p in later)
    _listed_in_every_reader(records, tmp_path, {
        "check": "attention_not_read", "coverage": "partial", "modules": ["blocks.1"], "reason": RESTORE_WHY,
        "step": PROBE_EVERY - 1}, "checked")


def test_a_restore_that_raises_after_a_probe_that_raised_is_listed_too():
    model = Toy()
    reader = _RestoreFailsOnce()
    reader.stuck = model.blocks[1].attn

    def probe(m):
        m(PROBE)
        raise RuntimeError("planted after the forward")

    with pytest.warns(RuntimeWarning):
        records = _train(model, probe=probe, attention_readers=[reader])
    first = _probes(records)[0]
    assert "error" in first and first["attention_restore_failed"] == {"blocks.1": "RuntimeError: planted in restore"}
    entry = next(e for e in tensorquill.build_evidence(records)["not_checked"] if e["check"] == "attention_not_read")
    assert entry["modules"] == ["blocks.1"] and entry["reason"] == RESTORE_WHY and entry["step"] == PROBE_EVERY - 1


class _NoteRaises(KernelReader):
    @property
    def note(self):
        raise RuntimeError("planted in note")


class _Unsayable:
    def __str__(self):
        raise TypeError("planted in __str__")


class _UnreadingUnsayable(KernelReader):
    """Switches each module to a kernel that calls `unread` with a reason whose `str()` raises, then its own kernel."""

    def switch(self, module, unread):
        own = module.kernel

        class Back(nn.Module):
            def forward(self, q, k, v):
                unread(_Unsayable())
                return own(q, k, v)

        module.kernel = Back()
        return lambda: setattr(module, "kernel", own)


def test_a_note_or_a_reason_that_cannot_be_read_loses_no_probe_record_and_is_named():
    """A note that raised while every module was read is named under its own key, `attention_note_failed`, apart from
    a reader that failed to list its modules: nothing went unread, so the evidence has no entry for it, the kinds stay
    checked and the run reads as with a reader whose note was said, in `build_evidence` and in a `RankJudge` fed one
    record at a time."""
    from tensorquill import evidence as ev

    records = _train(Toy(), attention_readers=[_NoteRaises()])
    for probe in _probes(records):
        assert "error" not in probe and set(probe["attention"]) == {"blocks.0", "blocks.1"}
        assert probe["attention_note_failed"] == {"_NoteRaises": "its note raised RuntimeError: planted in note"}
        assert "attention_reader_failed" not in probe
        assert probe["attention_note"] == AttentionReader.note
    evidence = tensorquill.build_evidence(records)
    judge = ev.RankJudge()
    for record in records:
        judge.feed([record])
    fed = judge.evidence()
    said = tensorquill.build_evidence(_train(Toy(), attention_readers=[KernelReader()]))
    for found in (evidence, fed):
        assert "not_checked" not in found and found["run_state"] == said["run_state"] == {"state": "healthy", "reasons": []}
        assert all(found["kind_checks"][kind] == said["kind_checks"][kind] and found["kind_checks"][kind]["value"] == "checked"
                   for kind in ATTN_KINDS)
    for probe in _probes(_train(Toy(), attention_readers=[_UnreadingUnsayable()])):
        assert "error" not in probe and probe["attention"] == {}
        assert probe["attention_not_read"] == {
            name: "it was not read, and its reader's reason could not be read as text: TypeError: planted in __str__"
            for name in ("blocks.0", "blocks.1")}


def test_another_threads_forward_during_the_probe_is_not_recorded():
    """The probe records only its own thread's calls: a forward another thread makes while the probe runs is not
    recorded, whichever kernel it ran through."""
    model = Toy()
    seen = []

    def probe(m):
        other = threading.Thread(target=lambda: seen.append(m(PROBE).shape))
        other.start()
        other.join()
        return m(PROBE)

    for p in _probes(_train(model, probe=probe, attention_readers=[KernelReader()])):
        assert set(p["attention"]) == {"blocks.0", "blocks.1"}
    assert len(seen) == STEPS // PROBE_EVERY


@pytest.mark.parametrize("kernel", [OwnKernel, SdpaKernel], ids=["own-kernel", "pytorchs-call"])
def test_a_model_with_no_module_the_reader_knows_reads_as_without_the_reader(kernel):
    """A reader whose `modules()` names nothing on the model switches nothing: the records are those of a run without
    it, with no `attention_not_read`, whether the model's attention calls PyTorch's call or a kernel of its own."""

    class Nothing(KernelReader):
        def modules(self, model):
            return []

    read = _train(Toy(kernel), attention_readers=[Nothing()])
    alone = _train(Toy(kernel))
    assert _probes(read) == _probes(alone) and len(_probes(read)) == STEPS // PROBE_EVERY
    assert all("attention_not_read" not in p and "attention_restore_failed" not in p for p in _probes(read))
    if kernel is OwnKernel:
        assert all(p["attention"] == {} and p["attention_note"] == "no scaled_dot_product_attention call seen"
                   for p in _probes(read))


@pytest.mark.parametrize("given, words", [
    (KernelReader(), "list or tuple"),
    ([object()], "not an attention reader"),
], ids=["a-reader-alone", "not-a-reader"])
def test_attention_readers_are_checked_at_init(given, words):
    with pytest.raises(ValueError, match=words):
        tensorquill.init(Toy(), sink=tensorquill.MemorySink(), probe=PROBE, attention_readers=given)


def test_attention_readers_without_a_probe_are_refused_at_init():
    with pytest.raises(ValueError, match="probe="):
        tensorquill.init(Toy(), sink=tensorquill.MemorySink(), attention_readers=[KernelReader()])


def test_the_base_reader_is_the_interface():
    assert issubclass(KernelReader, AttentionReader)
    with pytest.raises(NotImplementedError):
        AttentionReader().modules(Toy())
