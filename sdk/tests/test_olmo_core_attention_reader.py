"""`OlmoCoreAttentionReader` on OLMo-core's tiny transformer, on the CPU.

No flash package is installed here and OLMo-core builds only PyTorch's backend without CUDA, so each attention module's
backend is replaced after the build by `OwnBackend`, a backend of this file's own, a subclass of OLMo-core's
FlashAttention 2 backend so that the reader switches it, that computes what OLMo-core 2.6.0's
flash_2 and flash_3 dispatch compute (causal attention, the window as `(left, right)` keys around each query, grouped
query heads, and with `cu_doc_lens` and `max_doc_len` each document as a sequence of its own, the output flattened over
the batch) by an explicit softmax, one document at a time, and never calls `scaled_dot_product_attention`. What is
held here is held against that backend, not against FlashAttention; nothing here has run on a GPU.

Deliberate breaks, each taken out again (PyTorch 2.11.0, OLMo-core 2.6.0, macOS on arm64, Dec 18, 2026): with the
reader's restore not putting the backend back, 11 of this file's 23 tests fail, among them the identity and
bit-for-bit rows and the compiled blocks' row; with the reader's switch left out (the stand-in made but not put in
the module's place), 19 fail; with `_readers_switched` in `probe.py` never calling a restore, 7 fail, and with it making no switch, 8; with the probe's
eager stance taken out, the compiled blocks' row fails. Measured again after this file grew to 28 tests (same day and
versions): 12, 20, 7 and 9 of them fail with those four breaks. Later (Dec 18, 2026, the same versions): with the reader switching
a backend of any class, the row of another class fails; with any window switched, the three window rows fail.
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("olmo_core", reason="needs OLMo-core (pip install ai2-olmo-core)")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from olmo_core.nn.attention import SlidingWindowAttentionConfig  # noqa: E402
from olmo_core.nn.attention.backend import (  # noqa: E402
    AttentionBackend, FlashAttention2Backend, TorchAttentionBackend)
from olmo_core.nn.transformer import TransformerConfig  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.integrations.olmo_core import TensorQuillCallback  # noqa: E402
from tensorquill.readers.olmo_core import OlmoCoreAttentionReader  # noqa: E402

VOCAB, SEQ, STEPS, PROBE_EVERY = 32, 16, 4, 2
BLOCKS = ("blocks.0", "blocks.1", "blocks.2")
ATTN_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")
IDS = torch.randint(0, VOCAB, (2, SEQ), generator=torch.Generator().manual_seed(1))
DOC_LENS = torch.tensor([[5, 11], [16, 0]])
MAX_DOC_LENS = [11, 16]


class OwnBackend(FlashAttention2Backend):
    """The stand-in for OLMo-core's FlashAttention 2 backend (the module docstring), of its class so that the reader
    switches it. `threads` lists the thread of each call."""

    @classmethod
    def assert_supported(cls):
        pass

    @classmethod
    def assert_supports_swa(cls):
        pass

    @classmethod
    def assert_supports_ring_cp(cls):
        pass

    @classmethod
    def assert_supports_ulysses_cp(cls):
        pass

    @classmethod
    def assert_supports_packed_qkv(cls):
        pass

    @classmethod
    def assert_supports_kv_cache(cls):
        pass

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.threads: list[int] = []

    def forward(self, qkv, cu_doc_lens=None, cu_doc_lens_q=None, cu_doc_lens_k=None, max_doc_len=None,
                max_doc_len_q=None, max_doc_len_k=None, local_k_slice=None, kv_cache_manager=None):
        if not torch.compiler.is_compiling():
            self.threads.append(threading.get_ident())
        q, k, v = qkv.unbind(2) if isinstance(qkv, torch.Tensor) else qkv
        batch, tokens, heads, dim = q.shape
        varlen = cu_doc_lens is not None and max_doc_len is not None
        bounds = cu_doc_lens.tolist() if varlen else [b * tokens for b in range(batch + 1)]
        flat = [t.reshape(batch * tokens, t.shape[2], dim) for t in (q, k, v)]
        out = torch.zeros(batch * tokens, heads, dim, dtype=q.dtype)
        for start, end in zip(bounds[:-1], bounds[1:]):
            dq, dk, dv = (t[start:end] for t in flat)
            dk = dk.repeat_interleave(heads // dk.shape[1], dim=1)
            dv = dv.repeat_interleave(heads // dv.shape[1], dim=1)
            scores = torch.einsum("qhd,khd->hqk", dq, dk) * (self.scale or dim ** -0.5)
            i = torch.arange(end - start)[:, None]
            j = torch.arange(end - start)[None, :]
            allowed = j <= i
            left, right = self.window_size
            if left >= 0:
                allowed &= j >= i - left
            if right >= 0:
                allowed &= j <= i + right
            out[start:end] = torch.einsum("hqk,khd->qhd", scores.masked_fill(~allowed, float("-inf")).softmax(-1), dv)
        return out if varlen else out.view(batch, tokens, heads, dim)


class OtherBackend(AttentionBackend):
    """A backend of a class other than OLMo-core's flash and Transformer Engine backends, which the reader was not
    written for; it computes what `OwnBackend` computes."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.threads: list[int] = []

    forward = OwnBackend.forward


def _own_backends(model: torch.nn.Module) -> list[OwnBackend]:
    """Each attention module's backend replaced by an `OwnBackend` of the same heads, scale and window."""
    made = []
    for module in model.modules():
        built = module._modules.get("backend")
        if isinstance(built, TorchAttentionBackend):
            module.backend = OwnBackend(head_dim=built.head_dim, n_heads=built.n_heads, n_kv_heads=built.n_kv_heads,
                                        scale=built.scale, window_size=built.window_size)
            made.append(module.backend)
    return made


def _model(own: bool = True, window: int | None = 3) -> torch.nn.Module:
    """Three blocks of four query heads over two key and value heads; with `window`, a sliding window on every block."""
    sliding = None if window is None else SlidingWindowAttentionConfig(
        pattern=[window], force_full_attention_on_first_layer=False, force_full_attention_on_last_layer=False)
    config = TransformerConfig.llama_like(d_model=16, vocab_size=VOCAB, n_layers=3, n_heads=4, n_kv_heads=2,
                                          hidden_size_multiple_of=16, sliding_window=sliding)
    torch.manual_seed(0)
    model = config.build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))
    if own:
        _own_backends(model)
    return model


def _documents(model):
    return model(IDS, doc_lens=DOC_LENS, max_doc_lens=MAX_DOC_LENS)


def _train(model, *, probe=IDS, steps: int = STEPS, **init) -> list[dict]:
    sink = tensorquill.MemorySink()
    options = {"probe": probe, "probe_every": PROBE_EVERY} if probe is not None else {}
    session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, stack_seconds=None, **options, **init)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    data = torch.Generator().manual_seed(2)
    for _ in range(steps):
        ids = torch.randint(0, VOCAB, (2, SEQ), generator=data)
        F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
        optimizer.step()
        optimizer.zero_grad()
    session.close()
    return sink.records


def _probes(records):
    return [r["probe"] for r in records if "probe" in r]


@pytest.mark.parametrize("probe", ["plain", "documents"])
def test_with_the_reader_the_probe_records_each_attention_block_and_says_the_backend_was_switched(probe):
    batch = IDS if probe == "plain" else _documents
    read = _probes(_train(_model(), probe=batch, attention_readers=[OlmoCoreAttentionReader()]))
    alone = _probes(_train(_model(), probe=batch))
    assert len(read) == len(alone) == STEPS // PROBE_EVERY
    for got, before in zip(read, alone):
        assert "error" not in got and set(got["attention"]) == set(BLOCKS), got.get("attention_not_read")
        assert got["attention_note"] == OlmoCoreAttentionReader.note and "attention_not_read" not in got
        assert all(got["attention"][name]["query_len"] == SEQ for name in BLOCKS)
        assert before["attention"] == {} and before["attention_note"] == "no scaled_dot_product_attention call seen"
        assert "attention_not_read" not in before


def test_the_switched_blocks_read_as_the_same_model_with_pytorchs_own_backend():
    """With no document lengths PyTorch's backend computes the same attention, so the probe reads the same numbers
    from the model whose backends were switched as from the model built with PyTorch's."""
    read = _probes(_train(_model(), attention_readers=[OlmoCoreAttentionReader()]))
    native = _probes(_train(_model(own=False)))
    for got, want in zip(read, native):
        assert "attention_note" not in want and set(want["attention"]) == set(BLOCKS)
        for name in BLOCKS:
            for key in ("max_logit", "entropy", "entropy_share", "masked_rows"):
                assert got["attention"][name][key] == pytest.approx(want["attention"][name][key], rel=1e-5,
                                                                    abs=1e-6), (name, key)


def test_through_the_callback_the_trainer_s_probe_reads_each_block(tmp_path, monkeypatch):
    from olmo_core.data import NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerConfig
    from olmo_core.optim import AdamWConfig
    from olmo_core.train import Duration, TrainerConfig
    from olmo_core.train.train_module import TransformerTrainModuleConfig
    from olmo_core.utils import seed_all
    import json
    import numpy as np

    monkeypatch.setenv("TENSORQUILL_DIR", str(tmp_path / "records"))
    monkeypatch.setenv("TENSORQUILL_QUIET", "1")
    data = tmp_path / "tokens.npy"
    np.random.default_rng(7).integers(2, VOCAB, size=SEQ * 4 * 16, dtype=np.uint8).tofile(data)
    seed_all(0)
    model = TransformerConfig.llama_like(d_model=16, vocab_size=VOCAB, n_layers=2, n_heads=2,
                                         hidden_size_multiple_of=16).build(init_device="meta")
    module = TransformerTrainModuleConfig(rank_microbatch_size=2 * SEQ, max_sequence_length=SEQ,
                                          optim=AdamWConfig(lr=1e-3)).build(model, device=torch.device("cpu"))
    _own_backends(module.model)
    loader = NumpyDataLoaderConfig(global_batch_size=4 * SEQ, seed=0, num_workers=0).build(NumpyFSLDatasetConfig(
        paths=[str(data)], sequence_length=SEQ, work_dir=str(tmp_path / "work"),
        tokenizer=TokenizerConfig(vocab_size=VOCAB, eos_token_id=1, pad_token_id=0)).build())
    trainer = TrainerConfig(save_folder=str(tmp_path / "save"), save_overwrite=True, device="cpu",
                            max_duration=Duration.steps(STEPS), metrics_collect_interval=1, async_bookkeeping=False,
                            callbacks={}).build(module, loader)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id="olmo-attention", probe=IDS, probe_every=PROBE_EVERY,
                                                            attention_readers=[OlmoCoreAttentionReader()]))
    trainer.fit()
    rows = [json.loads(line) for line in (tmp_path / "records" / "olmo-attention.rank0.jsonl").read_text().splitlines()]
    probes = [r["probe"] for r in rows if "probe" in r and r.get("seq") is None]
    assert len(probes) == STEPS // PROBE_EVERY
    for probe in probes:
        assert set(probe["attention"]) == {"blocks.0", "blocks.1"} and probe["attention_note"] == OlmoCoreAttentionReader.note


def _attention(window, kv_heads, rope: bool = True):
    from olmo_core.nn.attention import Attention
    from olmo_core.nn.rope import RoPEConfig

    torch.manual_seed(3)
    attention = Attention(d_model=16, n_heads=4, n_kv_heads=kv_heads, rope=RoPEConfig() if rope else None,
                          window_size=window)
    _own_backends(attention)
    return attention


CASES = {
    "causal": ({}, None, 4),
    "window": ({}, 3, 4),
    "grouped": ({}, None, 2),
    "documents": ({"cu_doc_lens": torch.tensor([0, 5, 16, 20, 25, 32], dtype=torch.int32), "max_doc_len": 11}, None, 2),
    "documents-and-window": ({"cu_doc_lens": torch.tensor([0, 5, 16, 32], dtype=torch.int32), "max_doc_len": 16}, 3, 2),
    "lengths-without-their-longest": ({"cu_doc_lens": torch.tensor([0, 5, 16, 32], dtype=torch.int32)}, 3, 4),
}
TOLERANCE = 1e-5
"""The largest difference allowed between an output of the switched module and of its own backend, in float32 on the
CPU, absolute and relative: the largest measured was 1.2e-7 absolute, on every case below (PyTorch 2.11.0, OLMo-core
2.6.0, macOS on arm64, Dec 18, 2026)."""


@pytest.mark.parametrize("case", list(CASES))
def test_the_switched_module_gives_the_output_of_its_own_backend(case):
    """On the arguments OLMo-core's trainer passes (document lengths, a window, grouped heads), the module switched by
    the reader gives the output its own backend gives, within `TOLERANCE`, and calls PyTorch's call."""
    kwargs, window, kv_heads = CASES[case]
    attention = _attention(window, kv_heads)
    x = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(4))
    unread: list[str] = []
    own = attention(x, **kwargs)
    restore = OlmoCoreAttentionReader().switch(attention, unread.append)
    seen = []
    call = F.scaled_dot_product_attention
    try:
        F.scaled_dot_product_attention = lambda *a, **k: seen.append(1) or call(*a, **k)
        switched = attention(x, **kwargs)
    finally:
        F.scaled_dot_product_attention = call
        restore()
    assert unread == [] and seen == [1]
    torch.testing.assert_close(switched, own, atol=TOLERANCE, rtol=TOLERANCE)


def test_a_scale_of_the_module_s_own_gives_the_output_of_its_own_backend():
    """An attention built with a softmax scale of its own (0.05, not the head size's -1/2 power) gives through the
    switched backend the output of its own backend within `TOLERANCE`, with a window and document lengths."""
    from olmo_core.nn.attention import Attention

    torch.manual_seed(3)
    attention = Attention(d_model=16, n_heads=4, n_kv_heads=2, window_size=3, softmax_scale=0.05)
    _own_backends(attention)
    kwargs = {"cu_doc_lens": torch.tensor([0, 5, 16, 32], dtype=torch.int32), "max_doc_len": 16}
    x = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(4))
    own = attention(x, **kwargs)
    unread: list[str] = []
    restore = OlmoCoreAttentionReader().switch(attention, unread.append)
    try:
        switched = attention(x, **kwargs)
    finally:
        restore()
    assert unread == [] and attention.backend.scale == 0.05
    torch.testing.assert_close(switched, own, atol=TOLERANCE, rtol=TOLERANCE)


def test_packed_queries_keys_and_values_give_the_output_of_the_module_s_own_backend():
    """Queries, keys and values packed in one tensor of shape (batch, tokens, 3, heads, head size), as OLMo-core's fused
    attention passes them, go through PyTorch's call on the switched backend and give its own backend's output within
    `TOLERANCE`, with a window and with document lengths. Called on the backend itself: OLMo-core builds its fused
    attention module only with flash_2."""
    for window, kwargs in ((None, {}), (3, {}),
                           (None, {"cu_doc_lens": torch.tensor([0, 5, 16, 32], dtype=torch.int32), "max_doc_len": 11})):
        attention = _attention(window, 4)
        qkv = torch.randn(2, 16, 3, 4, 4, generator=torch.Generator().manual_seed(5))
        own = attention.backend(qkv, **kwargs)
        unread: list[str] = []
        restore = OlmoCoreAttentionReader().switch(attention, unread.append)
        seen = []
        call = F.scaled_dot_product_attention
        try:
            F.scaled_dot_product_attention = lambda *a, **k: seen.append(1) or call(*a, **k)
            switched = attention.backend(qkv, **kwargs)
        finally:
            F.scaled_dot_product_attention = call
            restore()
        assert unread == [] and seen == [1] and switched.shape == own.shape, (window, kwargs)
        torch.testing.assert_close(switched, own, atol=TOLERANCE, rtol=TOLERANCE)


def _compiled_blocks_run(probe: bool):
    """`_train` on the model whose blocks are each compiled on their own (`Module.compile`) on a counting backend,
    with the reader and the probe when `probe`. Returns the graphs compiled, the graphs compiled and compiled calls
    made while each probe ran, and the records."""
    torch._dynamo.reset()
    count = {"graphs": 0, "calls": 0}

    def counting(graph, inputs):
        count["graphs"] += 1

        def run(*args):
            count["calls"] += 1
            return graph.forward(*args)
        return run

    model = _model()
    for block in model.blocks.values():
        block.compile(backend=counting)
    during = []

    def run_probe(m):
        before = dict(count)
        out = m(IDS)
        during.append((count["graphs"] - before["graphs"], count["calls"] - before["calls"]))
        return out

    options = {"probe": run_probe, "attention_readers": [OlmoCoreAttentionReader()]} if probe else {"probe": None}
    records = _train(model, **options)
    torch._dynamo.reset()
    return count["graphs"], during, records


def test_the_probe_with_the_reader_on_blocks_compiled_one_by_one_adds_no_graph_and_enters_no_compiled_code():
    plain_graphs, _, _ = _compiled_blocks_run(False)
    graphs, during, records = _compiled_blocks_run(True)
    probes = _probes(records)
    assert len(probes) == STEPS // PROBE_EVERY and plain_graphs > 0
    assert graphs == plain_graphs and during == [(0, 0)] * len(probes)
    for probe in probes:
        assert set(probe["attention"]) == set(BLOCKS) and "attention_not_read" not in probe, probe


NOT_TAKEN = {
    "queries-and-keys-apart": ({"cu_doc_lens_q": torch.tensor([0, 16, 32], dtype=torch.int32),
                                "cu_doc_lens_k": torch.tensor([0, 16, 32], dtype=torch.int32),
                                "max_doc_len_q": 16, "max_doc_len_k": 16}, "given apart for queries and keys"),
    "a-document-across-rows": ({"cu_doc_lens": torch.tensor([0, 10, 32], dtype=torch.int32), "max_doc_len": 22},
                               "do not start at each of the batch's 2 rows of 16 tokens"),
    "documents-short-of-the-batch": ({"cu_doc_lens": torch.tensor([0, 16, 30], dtype=torch.int32), "max_doc_len": 16},
                                     "or do not cover them"),
    "local_k_slice": ({"local_k_slice": slice(0, 16)}, "local_k_slice"),
}


@pytest.mark.parametrize("case", list(NOT_TAKEN))
def test_an_argument_pytorchs_backend_does_not_take_is_computed_by_the_module_s_own_backend_and_named(case):
    kwargs, words = NOT_TAKEN[case]
    attention = _attention(None, 4, rope=False)
    x = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(4))
    unread: list[str] = []
    own = attention(x, **kwargs)
    restore = OlmoCoreAttentionReader().switch(attention, unread.append)
    try:
        switched = attention(x, **kwargs)
    finally:
        restore()
    assert len(unread) == 1 and words in unread[0], unread
    assert torch.equal(switched, own)


def test_a_call_not_taken_in_the_probe_names_its_module_and_the_attention_kinds_read_unavailable():
    def probe(model):
        return model(IDS, doc_lens=torch.tensor([[5, 9], [16, 0]]), max_doc_lens=[9, 16])

    records = _train(_model(window=None), probe=probe, attention_readers=[OlmoCoreAttentionReader()])
    for got in _probes(records):
        assert got["attention"] == {} and set(got["attention_not_read"]) == set(BLOCKS)
    kinds = tensorquill.build_evidence(records)["kind_checks"]
    assert all(kinds[kind]["value"] == "unavailable" for kind in ATTN_KINDS), kinds


def _held(model):
    return [(name, list(m._modules), id(m._modules.get("backend"))) for name, m in model.named_modules()]


@pytest.mark.parametrize("raises", [None, "inside", "after"], ids=["returned", "inside", "after"])
def test_after_the_probe_every_module_holds_its_very_backend_and_training_is_bit_for_bit_as_without_it(raises):
    model = _model()
    before = _held(model)

    def probe(m):
        if raises == "inside":
            hook = m.blocks["2"].register_forward_pre_hook(lambda *_: (_ for _ in ()).throw(RuntimeError("planted")))
            try:
                return _documents(m)
            finally:
                hook.remove()
        out = _documents(m)
        if raises == "after":
            raise RuntimeError("planted after the forward")
        return out

    probes = _probes(_train(model, probe=probe, attention_readers=[OlmoCoreAttentionReader()]))
    assert _held(model) == before
    assert all(("error" in p) == (raises is not None) for p in probes) and len(probes) == STEPS // PROBE_EVERY
    plain = _model()
    _train(plain, probe=None)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), plain.parameters()))


def test_a_backend_the_reader_does_not_switch_is_named_and_the_attention_kinds_stay_checked_on_the_others():
    """A backend with a dropout above 0 is not switched (in the probe), nor one with context parallelism on (asked
    directly: a model with it on does not train in one process)."""
    model = _model()
    own = model.blocks["1"].attention.backend
    own.dropout_p = 0.1
    records = _train(model, attention_readers=[OlmoCoreAttentionReader()])
    for got in _probes(records):
        assert set(got["attention"]) == {"blocks.0", "blocks.2"}
        assert got["attention_not_read"] == {"blocks.1": (
            "switching it raised RuntimeError: its backend's dropout_p is 0.1, which OLMo-core's FlashAttention 2 "
            "backend passes to its kernel also in eval mode, and the probe's PyTorch backend applies no dropout")}
    assert model.blocks["1"].attention.backend is own
    kinds = tensorquill.build_evidence(records)["kind_checks"]
    assert all(kinds[kind]["value"] == "checked" and kinds[kind]["modules_not_judged"] == ["blocks.1"]
               for kind in ATTN_KINDS), kinds
    attention = _attention(None, 4)
    attention.backend.cp_enabled = True
    with pytest.raises(RuntimeError, match="context parallelism"):
        OlmoCoreAttentionReader().switch(attention, print)
    assert isinstance(attention.backend, OwnBackend)


NOT_READ_CLASS = ("switching it raised RuntimeError: its backend is of the class OtherBackend, not one of OLMo-core's FlashAttention 2,"
                  " 3 or 4 or Transformer Engine backends, whose causal calls the probe's PyTorch backend was written"
                  " from")


def test_a_backend_of_another_class_is_named_and_not_switched():
    """Only OLMo-core's FlashAttention 2, 3 and 4 and Transformer Engine backends are switched, each called causal by
    OLMo-core 2.6.0; a backend of another class, which may compute another attention, is named with why and keeps
    its place, and the kinds stay checked on the blocks read."""
    model = _model()
    own = model.blocks["1"].attention.backend
    other = OtherBackend(head_dim=own.head_dim, n_heads=own.n_heads, n_kv_heads=own.n_kv_heads, scale=own.scale,
                         window_size=own.window_size)
    model.blocks["1"].attention.backend = other
    records = _train(model, attention_readers=[OlmoCoreAttentionReader()])
    for got in _probes(records):
        assert set(got["attention"]) == {"blocks.0", "blocks.2"}
        assert got["attention_not_read"] == {"blocks.1": NOT_READ_CLASS}
    assert model.blocks["1"].attention.backend is other
    kinds = tensorquill.build_evidence(records)["kind_checks"]
    assert all(kinds[kind]["value"] == "checked" and kinds[kind]["modules_not_judged"] == ["blocks.1"]
               for kind in ATTN_KINDS), kinds


@pytest.mark.parametrize("window", [(2, 1), (2, -1), (-1, 0)], ids=["right-side-1", "right-side-unbounded",
                                                                      "left-side-unbounded"])
def test_a_window_olmo_core_does_not_build_is_not_switched(window):
    """OLMo-core's attention builds its backend's window as (size - 1, 0) or none, (-1, -1); any other was never read
    from its calls, so the module is not switched and says why."""
    attention = _attention(None, 4)
    own = attention.backend
    own.window_size = window
    with pytest.raises(RuntimeError, match=rf"its backend's window is \({window[0]}, {window[1]}\)"):
        OlmoCoreAttentionReader().switch(attention, print)
    assert attention.backend is own


def test_a_model_with_pytorchs_own_backend_is_read_as_before():
    read = _probes(_train(_model(own=False), attention_readers=[OlmoCoreAttentionReader()]))
    for got in read:
        assert set(got["attention"]) == set(BLOCKS) and "attention_note" not in got and "attention_not_read" not in got


def test_another_threads_forward_during_the_probe_runs_on_the_module_s_own_backend():
    """The switch is on the module, but a forward another thread makes while the probe runs goes to the module's own
    backend, and the probe records only its own thread's calls."""
    model = _model()
    backends = [model.blocks[b].attention.backend for b in ("0", "1", "2")]
    others: list[int] = []

    def probe(m):
        def evaluate():
            others.append(threading.get_ident())
            m(IDS)

        thread = threading.Thread(target=evaluate)
        thread.start()
        thread.join()
        return m(IDS)

    probes = _probes(_train(model, probe=probe, attention_readers=[OlmoCoreAttentionReader()]))
    assert all(set(p["attention"]) == set(BLOCKS) for p in probes)
    assert len(others) == len(probes)
    for backend in backends:
        assert sum(t in others for t in backend.threads) == len(probes)
