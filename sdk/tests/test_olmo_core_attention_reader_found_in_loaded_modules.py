"""`OlmoCoreAttentionReader` reaches OLMo-core only through `sys.modules`: it imports nothing, and reads
`olmo_core.nn.attention.backend` when `modules()` and `switch()` run. These tests need no OLMo-core: each puts a
module of its own under that name, or none, so they run in the plain jobs. What the reader computes is held on
OLMo-core itself by `test_olmo_core_attention_reader.py`.
"""

from __future__ import annotations

import sys
import threading
import types

import pytest
import torch

from tensorquill.readers import olmo_core as readers
from tensorquill.readers.olmo_core import OlmoCoreAttentionReader

NAME = "olmo_core.nn.attention.backend"


def _backends():
    """A base class, a PyTorch backend and a FlashAttention 2 backend, made anew for each test, built with the
    keywords OLMo-core 2.6.0's backends take."""

    class AttentionBackend(torch.nn.Module):
        def __init__(self, *, head_dim, n_heads, n_kv_heads=None, scale=None, window_size=(-1, -1)):
            super().__init__()
            self.head_dim, self.n_heads, self.n_kv_heads = head_dim, n_heads, n_kv_heads or n_heads
            self.scale, self.window_size = scale, window_size

    class TorchAttentionBackend(AttentionBackend):
        pass

    class FlashAttention2Backend(AttentionBackend):
        pass

    return AttentionBackend, TorchAttentionBackend, FlashAttention2Backend


def _loaded(monkeypatch, **names):
    module = types.ModuleType(NAME)
    for key, value in names.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, NAME, module)
    return module


class Block(torch.nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.backend = backend


def _model(backend_class, blocks=1):
    return torch.nn.Sequential(*(Block(backend_class(head_dim=4, n_heads=2)) for _ in range(blocks)))


def _refused(module):
    with pytest.raises(RuntimeError) as raised:
        OlmoCoreAttentionReader().switch(module, print)
    return str(raised.value)


def test_with_no_olmo_core_module_loaded_nothing_is_found_and_a_switch_names_the_backends_class(monkeypatch):
    monkeypatch.delitem(sys.modules, NAME, raising=False)
    _, _, flash = _backends()
    model = _model(flash)
    assert OlmoCoreAttentionReader().modules(model) == []
    assert _refused(model[0]).startswith("its backend is of the class FlashAttention2Backend, not one of OLMo-core's")


@pytest.mark.parametrize("names", ["none", "no base", "no PyTorch backend", "blocked"])
def test_a_module_loaded_without_the_backend_classes_reads_as_no_olmo_core(monkeypatch, names):
    """As a module another thread is still importing: its names are not there yet."""
    base, own_torch, flash = _backends()
    if names == "blocked":
        monkeypatch.setitem(sys.modules, NAME, None)
    else:
        _loaded(monkeypatch, **{"none": {}, "no base": {"TorchAttentionBackend": own_torch,
                                                         "FlashAttention2Backend": flash},
                                "no PyTorch backend": {"AttentionBackend": base,
                                                       "FlashAttention2Backend": flash}}[names])
    model = _model(flash)
    assert OlmoCoreAttentionReader().modules(model) == []
    assert _refused(model[0]).startswith("its backend is of the class FlashAttention2Backend, not one of OLMo-core's")


def test_an_olmo_core_without_the_flash_backends_is_found_and_refused_by_class(monkeypatch):
    base, own_torch, flash = _backends()
    _loaded(monkeypatch, AttentionBackend=base, TorchAttentionBackend=own_torch)
    model = _model(flash)
    assert OlmoCoreAttentionReader().modules(model) == [("0", model[0])]
    assert _refused(model[0]).startswith("its backend is of the class FlashAttention2Backend, not one of OLMo-core's")


def test_with_the_module_loaded_its_flash_backend_is_switched_and_put_back(monkeypatch):
    base, own_torch, flash = _backends()
    _loaded(monkeypatch, AttentionBackend=base, TorchAttentionBackend=own_torch, FlashAttention2Backend=flash)
    model = torch.nn.Sequential(Block(flash(head_dim=4, n_heads=2)), Block(own_torch(head_dim=4, n_heads=2)))
    assert OlmoCoreAttentionReader().modules(model) == [("0", model[0])]
    own = model[0].backend
    restore = OlmoCoreAttentionReader().switch(model[0], print)
    assert isinstance(model[0].backend, own_torch) and model[0].backend is not own
    restore()
    assert model[0].backend is own


def test_two_threads_making_their_first_switch_at_once_get_one_stand_in_class(monkeypatch):
    """Both threads are held inside the making of the class until the other has arrived, so each makes one; the one
    kept for the base class is the one both modules get."""
    gate = threading.Barrier(2)
    base, own_torch, flash = _backends()

    class Held(own_torch):
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            try:
                gate.wait(timeout=2)
            except threading.BrokenBarrierError:
                pass

    _loaded(monkeypatch, AttentionBackend=base, TorchAttentionBackend=Held, FlashAttention2Backend=flash)
    model, start, made, restores, failed = _model(flash, blocks=2), threading.Barrier(2), {}, [], []

    def switch(index):
        try:
            start.wait(timeout=5)
            restores.append(OlmoCoreAttentionReader().switch(model[index], print))
            made[index] = type(model[index].backend)
        except BaseException as error:  # noqa: BLE001
            failed.append(error)

    threads = [threading.Thread(target=switch, args=(index,)) for index in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert failed == [] and set(made) == {0, 1}, failed
    assert made[0] is made[1] and issubclass(made[0], Held), made
    assert readers._STAND_INS[Held] is made[0]
    for restore in restores:
        restore()
    assert [type(block.backend) for block in model] == [flash, flash]
    OlmoCoreAttentionReader().switch(model[0], print)
    assert type(model[0].backend) is made[0]
