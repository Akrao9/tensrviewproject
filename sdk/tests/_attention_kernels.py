"""A kernel of attention of the tests' own, which never calls `scaled_dot_product_attention`, and a reader that switches a
module's kernel to one that does: for the attention-reader tests (`test_attention_reader.py`,
`test_per_block_compile.py`, `test_probe_on_a_model_sharded_on_one_rank.py`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tensorquill.probe import AttentionReader


class OwnKernel(nn.Module):
    """Causal attention of (batch, heads, tokens, dim) by an explicit softmax."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        tokens = q.shape[-2]
        causal = torch.ones(tokens, tokens, dtype=torch.bool, device=q.device).tril()
        return scores.masked_fill(~causal, float("-inf")).softmax(-1) @ v


class SdpaKernel(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class KernelReader(AttentionReader):
    """Switches each module whose `kernel` is an `OwnKernel` to an `SdpaKernel`, and puts the very kernel back."""

    note = "the tests' kernel switched to scaled_dot_product_attention for the probe"

    def modules(self, model: nn.Module):
        return [(name, m) for name, m in model.named_modules() if isinstance(m._modules.get("kernel"), OwnKernel)]

    def switch(self, module: nn.Module, unread):
        own = module.kernel
        module.kernel = SdpaKernel()
        return lambda: setattr(module, "kernel", own)
