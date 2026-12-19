"""The readers that belong to OLMo-core, passed at `init` (also through its integration's `TensorQuillCallback`):
`SkipStepAdamWReader`, an update reader for its SkipStepAdamW, and `OlmoCoreAttentionReader`, the probe's attention
reader for its attention modules.

This module imports no OLMo-core, at its top or in a function. `SkipStepAdamWReader` reads the optimizer's own
attributes and state. `OlmoCoreAttentionReader` finds OLMo-core's backend classes in `sys.modules` when it runs, as
the core finds trackers and FSDP: a model that holds one of those backends has their module loaded, and a module not
loaded, or loaded without those classes, reads as no OLMo-core (`modules()` finds nothing, `switch()` refuses the
backend by its class).
"""

from __future__ import annotations

import math
import sys
import threading
from typing import Any, Callable

import torch
import torch.nn.functional as F

from ..capture_updates import UpdateReader
from ..distributed import unwrap_local
from ..probe import AttentionReader

_BACKEND_MODULE = "olmo_core.nn.attention.backend"
_READ_BACKEND_NAMES = (
    "FlashAttention2Backend", "FlashAttention3Backend", "FlashAttention4Backend", "TEAttentionBackend")


SKIP_STEP_REASONS: dict[str, str] = {
    "optimizer": ("SkipStepAdamWReader reads an optimizer with a 0-d step_skipped tensor and a stepfix bool, as "
                  "OLMo-core's SkipStepAdamW has; this one has {what}"),
    "group": "SkipStepAdamWReader reads SkipStepAdamW's groups; this group has no {key}",
    "state": ("SkipStepAdamWReader reads SkipStepAdamW's state (exp_avg, exp_avg_sq and a 0-d step tensor); a "
              "parameter's state here holds {keys}"),
}


class SkipStepAdamWReader(UpdateReader):
    """The update size of OLMo-core's SkipStepAdamW (read against OLMo-core 2.6.0, its for-loop and its foreach step),
    and of any optimizer that steps as it does: AdamW whose decay, both moments, update and, with `stepfix`, step
    count are multiplied by a factor of 0 or 1 that it decides on the device, keeping `step_skipped = 1 - factor`.

    Read after the step, from the optimizer's own state, by Adam's formula: `lr / (1 - beta1**t) * ||m / (sqrt(v) /
    sqrt(1 - beta2**t) + eps)|| / sqrt(n)`, in float32 or wider, with `t` the optimizer's own step count as its
    step used it: `state["step"]` after the step with `stepfix` (it does not move on a skipped step, so after a skip
    it is behind the session's numbering), `state["step"] + 1` without it (the count never moves). The bias
    corrections are worked out in the step count's own dtype (float32), as SkipStepAdamW works them out: in float64
    the size of its first update at beta2 = 0.999 differs from the update applied by a relative 6.7e-6. The decoupled
    decay is left out, as AdamW's is. Under FSDP2 the moments are the rank's shard and, as with the built-in Adam
    reading, the size is the shard's, not the whole parameter's the measurement of `capture_updates` asks for.

    A skipped update is never given a size: the value is divided by `step_skipped == 0` on the device, so a skipped
    step, or a factor that is neither 0 nor 1, gives a value that is not finite. The reader hands the optimizer's
    `step_skipped` to the step as well (`skipped`), which takes it when the step call gives no `skipped=` (with the
    optimizer hooks ending the steps, or a `step()` without it), as when the OLMo-core callback gives it: the record
    then says the update was skipped by the optimizer, its sizes are left out and nothing is said. An optimizer without a 0-d `step_skipped` tensor or a `stepfix` bool, a group without
    `lr`, `betas` or `eps`, and a state without `exp_avg`, `exp_avg_sq` and a 0-d `step` tensor are not read,
    with the reason; nothing is read on the host. The work is the built-in Adam reading's, all on the device: one
    float32 temporary the size of each parameter's moments (two for moments kept in a lower precision), elementwise
    operations and one norm a parameter.

    Register it for that class: `init(..., updates=True, update_readers={SkipStepAdamW: SkipStepAdamWReader()})`; the
    OLMo-core callback does so when given `updates=True`. Another optimizer on OLMo-core's skip-step base (SkipStepLion)
    is not read by it and is named as not read. Checked against the weights' change in
    `tests/test_skip_step_update_reader.py` on an optimizer written there to step as SkipStepAdamW 2.6.0 does, and in
    `tests/test_olmo_core_callback.py` on SkipStepAdamW itself (CPU, PyTorch 2.11.0, OLMo-core 2.6.0, Dec 16,
    2026); not on a GPU."""

    @torch.no_grad()
    def after(self, optimizer: Any, before: Any) -> dict[torch.Tensor, Any]:
        out: dict[torch.Tensor, Any] = {}
        flag, stepfix = getattr(optimizer, "step_skipped", None), getattr(optimizer, "stepfix", None)
        why = None
        if not isinstance(flag, torch.Tensor) or flag.dim() != 0:
            why = SKIP_STEP_REASONS["optimizer"].format(what="no 0-d step_skipped tensor")
        elif not isinstance(stepfix, bool):
            why = SKIP_STEP_REASONS["optimizer"].format(what="no stepfix bool")
        for group in optimizer.param_groups:
            group_why = why or next(
                (SKIP_STEP_REASONS["group"].format(key=key) for key in ("lr", "betas", "eps") if key not in group), None)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group_why is not None:
                    out[p] = group_why
                    continue
                state = optimizer.state.get(p)
                if not state:
                    out[p] = None
                    continue
                first, second, steps = state.get("exp_avg"), state.get("exp_avg_sq"), state.get("step")
                if not (isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
                        and isinstance(steps, torch.Tensor) and steps.dim() == 0):
                    out[p] = SKIP_STEP_REASONS["state"].format(keys=", ".join(sorted(map(str, state))))
                    continue
                first, second = (unwrap_local(x) if type(x) is not torch.Tensor else x for x in (first, second))
                dtype = torch.promote_types(first.dtype, torch.float32)
                first, second = first.to(dtype), second.to(dtype)
                beta1, beta2 = group["betas"]
                t = steps.detach() if stepfix else steps.detach() + 1
                update = torch.sqrt(second)
                update.div_(torch.sqrt(1 - beta2**t).to(dtype)).add_(group["eps"])
                torch.div(first, update, out=update)
                size = torch.linalg.vector_norm(update) * (group["lr"] / (1 - beta1**t)).to(dtype)
                out[p] = (size / math.sqrt(update.numel()) / (flag.detach() == 0)).float()
        return out

    def skipped(self, optimizer: Any) -> Any:
        flag = getattr(optimizer, "step_skipped", None)
        return flag if isinstance(flag, torch.Tensor) and flag.dim() == 0 else None


class OlmoCoreAttentionReader(AttentionReader):
    """The probe's attention reader for OLMo-core's attention modules (`init(..., attention_readers=[...])`, also through
    `TensorQuillCallback`). Each module holding one of OLMo-core's FlashAttention 2, 3 or 4 or Transformer Engine
    backends (`self.backend`), each called causal by OLMo-core 2.6.0, has it replaced for the probe's pass by a PyTorch
    backend that calls `scaled_dot_product_attention` with the same heads, scale and window, and gets its very backend
    object back after the pass. A module holding a backend of another class, which may compute another attention, or
    a window other than `(left, 0)` or none (`(-1, -1)`), the only ones OLMo-core's attention builds, is not switched
    and is named under the probe record's `attention_not_read` with why.

    The PyTorch backend computes the attention the flash backends compute in OLMo-core 2.6.0: causal, the sliding
    window as `(left, 0)` keys around each query, the key and value heads repeated for grouped queries, packed
    QKV split, and document lengths given as `cu_doc_lens` with `max_doc_len` as a mask that keeps each query to its
    own document, with the output flattened over the batch as the flash kernels' variable-length call gives it. What
    it does not compute that way is computed by the module's own backend, and the module is named under the probe
    record's `attention_not_read` with why: a KV cache, `local_k_slice`, document lengths given apart for queries
    and keys, and documents that do not start at each row of the batch or do not cover it. A backend with context
    parallelism on, or with a dropout above 0 (which OLMo-core's FlashAttention 2 backend applies also in eval mode;
    its FlashAttention 3 and 4 backends refuse one when built), is not switched and is named there too. A forward
    another thread makes while the probe runs uses the module's own backend. Read against OLMo-core 2.6.0's
    `olmo_core.nn.attention` and tested on the CPU only, with a backend of the tests' own, of FlashAttention 2's class,
    that makes no `scaled_dot_product_attention` call, since OLMo-core builds only PyTorch's backend without CUDA;
    packed QKV is tested on the backend itself, since OLMo-core builds its fused attention module only with flash_2.
    What FlashAttention 2, 3 and 4 and Transformer Engine compute is read from OLMo-core's calls to them, not run."""

    note = "OLMo-core attention backend switched to PyTorch's scaled_dot_product_attention for the probe"

    def modules(self, model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
        classes = _backend_classes()
        if classes is None:
            return []
        AttentionBackend, TorchAttentionBackend, _ = classes
        found = []
        for name, module in model.named_modules():
            backend = module._modules.get("backend")
            if isinstance(backend, AttentionBackend) and not isinstance(backend, TorchAttentionBackend):
                found.append((name, module))
        return found

    def switch(self, module: torch.nn.Module, unread: Callable[[str], None]) -> Callable[[], None]:
        classes = _backend_classes()
        own = module._modules["backend"]
        if classes is None or not isinstance(own, classes[2]):
            raise RuntimeError(f"its backend is of the class {type(own).__name__}, not one of OLMo-core's FlashAttention 2, 3 or 4 "
                               "or Transformer Engine backends, whose causal calls the probe's PyTorch backend was "
                               "written from")
        window = tuple(own.window_size)
        if window != (-1, -1) and (window[0] < 0 or window[1] != 0):
            raise RuntimeError(f"its backend's window is {window}, which OLMo-core's attention does not build: the "
                               "probe's PyTorch backend computes a window of (left, 0) keys around each query, or none")
        if getattr(own, "cp_enabled", False):
            raise RuntimeError("its backend runs context parallelism, which the probe's PyTorch backend does not")
        if getattr(own, "dropout_p", 0.0):
            raise RuntimeError(f"its backend's dropout_p is {own.dropout_p}, which OLMo-core's FlashAttention 2 backend "
                               "passes to its kernel also in eval mode, and the probe's PyTorch backend applies no "
                               "dropout")
        stand_in = _stand_in_class(classes[1])(own, unread)
        module.backend = stand_in

        def restore() -> None:
            stand_in.live = False
            module.backend = own

        return restore


_STAND_INS: dict[type, type] = {}


def _backend_classes() -> tuple[type, type, tuple[type, ...]] | None:
    """OLMo-core's `AttentionBackend`, its `TorchAttentionBackend` and the backend classes the reader switches
    (FlashAttention 2, 3 and 4 and Transformer Engine, those it has), read from `olmo_core.nn.attention.backend` in
    `sys.modules` when called; None when that module is not loaded or lacks either of the first two, as one still being
    imported by another thread may. Nothing is imported, so no import lock is taken."""
    loaded = sys.modules.get(_BACKEND_MODULE)
    base, torch_backend = getattr(loaded, "AttentionBackend", None), getattr(loaded, "TorchAttentionBackend", None)
    if not (isinstance(base, type) and isinstance(torch_backend, type)):
        return None
    return base, torch_backend, tuple(cls for cls in (getattr(loaded, name, None) for name in _READ_BACKEND_NAMES)
                                      if isinstance(cls, type))


def _stand_in_class(base: type) -> type:
    """The class of the PyTorch backend `OlmoCoreAttentionReader` puts in a module's place, a subclass of `base`
    (OLMo-core's `TorchAttentionBackend`), made at the first switch and kept: one for each base class, also when two
    threads make their first switch at once, since each keeps what `setdefault` returns."""
    made = _STAND_INS.get(base)
    if made is not None:
        return made

    class _ProbeTorchBackend(base):  # type: ignore[misc,valid-type]
        """The PyTorch backend `OlmoCoreAttentionReader` puts in a module's place for the probe's pass: its calls on the
        probe's thread while `live` go through `scaled_dot_product_attention`; any other goes to the module's own
        backend, which is held as a plain attribute, not a submodule."""

        def __init__(self, own: Any, unread: Callable[[str], None]) -> None:
            super().__init__(head_dim=own.head_dim, n_heads=own.n_heads, n_kv_heads=own.n_kv_heads, scale=own.scale,
                             window_size=tuple(own.window_size))
            self.__dict__["_own"] = own
            self._unread = unread
            self._thread = threading.get_ident()
            self.live = True

        def forward(self, qkv: Any, cu_doc_lens: Any = None, cu_doc_lens_q: Any = None, cu_doc_lens_k: Any = None,
                    max_doc_len: Any = None, max_doc_len_q: Any = None, max_doc_len_k: Any = None,
                    local_k_slice: Any = None, kv_cache_manager: Any = None) -> torch.Tensor:
            given = dict(cu_doc_lens=cu_doc_lens, cu_doc_lens_q=cu_doc_lens_q, cu_doc_lens_k=cu_doc_lens_k,
                         max_doc_len=max_doc_len, max_doc_len_q=max_doc_len_q, max_doc_len_k=max_doc_len_k,
                         local_k_slice=local_k_slice, kv_cache_manager=kv_cache_manager)
            own = self.__dict__["_own"]
            if not self.live or threading.get_ident() != self._thread:
                return own(qkv, **given)
            q, k, v = qkv.unbind(2) if isinstance(qkv, torch.Tensor) else qkv
            batch, tokens = q.shape[0], q.shape[1]
            varlen = cu_doc_lens is not None and max_doc_len is not None
            why = _not_reproduced(given, batch, tokens) if varlen or any(
                given[key] is not None for key in ("cu_doc_lens_q", "cu_doc_lens_k", "max_doc_len_q", "max_doc_len_k",
                                                   "local_k_slice", "kv_cache_manager")) else None
            if why is not None:
                self._unread(why)
                return own(qkv, **given)
            mask = None
            if varlen or self.window_size != (-1, -1):
                mask = self._build_sliding_window_mask(seq_len_q=tokens, seq_len_kv=tokens, device=q.device,
                                                       window_size=self.window_size)
                if varlen:
                    place = torch.arange(batch * tokens, device=q.device)
                    doc = (torch.searchsorted(cu_doc_lens.to(q.device, torch.int64), place, right=True) - 1).view(
                        batch, tokens)
                    mask = mask & (doc[:, :, None] == doc[:, None, :])
                    mask = mask.unsqueeze(1)
            repeat = q.shape[2] // k.shape[2]
            k, v = k.repeat_interleave(repeat, dim=2), v.repeat_interleave(repeat, dim=2)
            att = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask,
                                                 is_causal=mask is None, scale=self.scale)
            att = att.transpose(1, 2).contiguous()
            return att.view(batch * tokens, *att.shape[2:]) if varlen else att

    return _STAND_INS.setdefault(base, _ProbeTorchBackend)


def _not_reproduced(given: dict[str, Any], batch: int, tokens: int) -> str | None:
    """Why the probe's PyTorch backend would not compute a call as the flash backends do, or None."""
    if given["kv_cache_manager"] is not None:
        return "its backend was called with a KV cache, which the probe's PyTorch backend does not keep"
    if given["local_k_slice"] is not None:
        return "its backend was called with a local_k_slice, which the probe's PyTorch backend does not take"
    if any(given[key] is not None for key in ("cu_doc_lens_q", "cu_doc_lens_k", "max_doc_len_q", "max_doc_len_k")):
        return ("its backend was called with document lengths given apart for queries and keys, which the probe's "
                "PyTorch backend does not take")
    bounds = [int(b) for b in given["cu_doc_lens"].tolist()]
    rows = set(range(0, batch * tokens + 1, tokens))
    if bounds[:1] != [0] or bounds[-1] != batch * tokens or not rows <= set(bounds):
        return (f"its backend was called with document lengths ({len(bounds) - 1} documents) that do not start at each "
                f"of the batch's {batch} rows of {tokens} tokens or do not cover them, which the probe's PyTorch "
                "backend does not take")
    return None
