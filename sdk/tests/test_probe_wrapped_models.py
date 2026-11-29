"""The probe on blocks that return a dict (SDK-25) and on a module that wraps the Hugging Face model
(SDK-16). Lane V2 (wave V): each test reproduces a row of OPEN_BUGS.md and failed on the base
commit (66b52d7).
"""

from __future__ import annotations

import torch


# --- SDK-25: blocks that return a dict --------------------------------------------------------


def test_sdk25_a_block_returning_a_dict_gets_its_histogram():
    from tensorquill import probe as P

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, x):
            return {"mask": x > 0, "hidden_states": self.lin(x)}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block(), Block()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)["hidden_states"]
            return x

    model = Model()
    state = P.ProbeState()
    state.head_off = True
    P.install_probe_hooks(list(model.layers.named_children()), state)
    result = P.run_probe(model, lambda m: m(torch.randn(2, 4)), state, [])
    assert set(result["histograms"]) == {"0", "1"}
    assert sum(result["histograms"]["0"]["counts"]) == 8


# --- SDK-16: a module that wraps the Hugging Face model ---------------------------------------


class _HFInner(torch.nn.Module):
    def __init__(self, attention="flash_attention_2"):
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(_attn_implementation=attention)
        self.body = torch.nn.Linear(4, 4)
        self.lm_head = torch.nn.Linear(4, 6)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, x):
        return self.lm_head(self.body(x))


class _Wrapper(torch.nn.Module):
    """A LightningModule or a DDP of a Hugging Face model: no `config`, no `get_output_embeddings`."""

    def __init__(self, *inner):
        super().__init__()
        self.model = inner[0]
        if len(inner) > 1:
            self.teacher = inner[1]

    def forward(self, x):
        return self.model(x)


def test_sdk16_the_head_of_a_wrapped_model_is_found():
    from tensorquill import probe as P

    assert P.find_head(_Wrapper(_HFInner()), None) == ("model.lm_head", "get_output_embeddings", None)


def test_sdk16_two_wrapped_models_with_different_heads_read_none():
    from tensorquill import probe as P

    name, found_by, reason = P.find_head(_Wrapper(_HFInner(), _HFInner()), None)
    assert (name, found_by) == (None, None) and "model" in reason and "teacher" in reason


def test_sdk16_flash_attention_of_a_wrapped_model_is_switched_for_the_probe_and_back():
    from tensorquill import probe as P

    wrapper = _Wrapper(_HFInner(), _HFInner("eager"))
    with P._sdpa_instead_of_flash(wrapper) as switched:
        during = (wrapper.model.config._attn_implementation, wrapper.teacher.config._attn_implementation)
    assert switched and during == ("sdpa", "eager")
    assert wrapper.model.config._attn_implementation == "flash_attention_2"
    assert wrapper.teacher.config._attn_implementation == "eager"


def test_sdk16_a_wrapper_with_a_config_of_its_own_still_switches_the_model_inside():
    from tensorquill import probe as P

    wrapper = _Wrapper(_HFInner())
    wrapper.config = {"lr": 1e-3}  # a LightningModule's hyperparameters
    with P._sdpa_instead_of_flash(wrapper) as switched:
        assert switched and wrapper.model.config._attn_implementation == "sdpa"
    assert wrapper.model.config._attn_implementation == "flash_attention_2" and wrapper.config == {"lr": 1e-3}


def test_sdk16_a_wrapped_model_s_record_carries_its_head_numbers():
    import tensorquill

    from test_probe import Toy

    class Inner(Toy):
        def get_output_embeddings(self):
            return self.head

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def forward(self, ids):
            return self.inner(ids)

    torch.manual_seed(0)
    ids = torch.randint(0, 32, (1, 6))
    session = tensorquill.init(Wrapper(), sink=tensorquill.MemorySink(), probe=ids)
    try:
        head = session._probe()["head"]
    finally:
        session.close()
    assert head["module"] == "inner.head" and head["found_by"] == "get_output_embeddings"
    assert head["positions"] == 6 and "not_read" not in head and head["norm"] > 0


def test_sdk16_a_config_inside_a_layer_is_not_taken_for_the_model_s():
    from types import SimpleNamespace

    from tensorquill import probe as P

    inner = _HFInner()
    inner.body.config = SimpleNamespace(_attn_implementation="flash_attention_3")  # an attention layer's own
    wrapper = _Wrapper(inner)
    with P._sdpa_instead_of_flash(wrapper):
        assert inner.body.config._attn_implementation == "flash_attention_3"
        assert inner.config._attn_implementation == "sdpa"
