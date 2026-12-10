"""Watching MoE routers, below `Session`: `Router`, the forward hook that counts a router's chosen experts
on the device, its token entropy, the checks of a router given to `init`, and why a router is refused. Moved
out of `capture.py` as it stood, which re-exports every name here, so `tensorquill.capture.<name>` (and
`tensorquill.Router`) still resolves; `Router.__module__` is now this module's name.

- `Router`, and what `routers="auto"` hands a hook (`_AutoIndices`).
- The hook (`_router_hook`), its counts buffer's width (`_count_width`), and what it reads from a router's
  output (`_detached`, `_routing_map`, `_tokens`, `_ids_per_token`, `_token_entropy`).
- The refusals, each with its reason and its fix (`_refusal`, `_auto_refusal`, `_not_indices`,
  `_unusable`, `_index_range_problem`, `_entropy_refusal`), and the checks made before any hook
  (`_check_router`).
- `_router_stats`, what a record says of one router's counts: tokens routed, entropy, diversity, dead experts.

The two rules stated at the top of `capture.py` hold for the hook here. It is made by its factory
(`_router_hook` returns it) when `Session` registers it, before `torch.compile`, so the function registered
is the one made there, as before the move; nothing in the package keys on a hook's `__module__` or
`__qualname__`.

Imports torch, the standard library and `capture_stats.py` only. It must not import `capture.py`:
`capture.py` and `capture_options.py` import it.
"""

from __future__ import annotations

import math
import operator
import sys
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
from torch import nn

from .capture_stats import (
    _first_tensor,
    _compiled_subclass,
    _Traced,
    _short,
    _DTensor,
    _add_compiled,
    _entropy_update_compiled,
    _Evaluating,
    _evaluating,
    _Held,
    _skip_forward,
)


@dataclass(frozen=True)
class Router:
    """An MoE router to watch.

    `indices` picks the tensor of chosen expert indices out of the module's output. By
    default it is the first integer tensor in the output; else a bool routing map
    `[..., n_experts]` with one row per token, as Megatron's `TopKRouter` returns beside its
    probabilities, counted per expert as the map routes, leaving out entries whose paired float
    (the first floating-point tensor of the map's shape) is exactly zero (`_routing_map`); else
    the top-`top_k` indices of the first floating-point tensor whose last dimension equals
    `n_experts`.

    A function given as `indices` is checked as the default is, and more: it must return an
    integer tensor on the counts' device. One that raises, or returns anything else, has its router
    refused for the session (`_router_hook`), never an error in training.

    Expert ids, from `indices` or the default integer tensor, must number `top_k` for each token
    the router was called on (the open part of C06): any other count refuses the router with a
    reason naming the count, the tokens and the declared `top_k`, since `moe_top_k` tells the
    detectors how large an expert's share can be. Judged from shapes alone, so the same under
    `torch.compile`; not judged when the tokens cannot be read from the router's first argument.
    A `top_k` above `n_experts` refuses the router on every path (the default integer tensor, a
    function given as `indices`, a routing map and the top-k of logits), with the reason "its
    top_k is K but it has E experts".

    Expert ids, from `indices` or the default integer tensor, are judged on their values (the
    author's decision on C06): an id below 0 is no assignment (Megatron's -1 for no route), not
    counted, and how many there were in a step is recorded as `moe_unassigned`; an id at or above
    `n_experts` matches no expert and refuses the router from the block in which it appears. A
    routing map's entries left out of the counts (their paired float is exactly zero) are recorded
    per expert as `moe_left_out`, so `moe[e] + moe_left_out[e]` is the map's own count. Both are
    written with explicit zeros whenever their check ran, and left out when it did not apply.

    The function need not detach: it is called with grad off, on a detached view of the
    output, so it changes nothing in the model's autograd graph (activation checkpointing
    included). A router whose output holds no integer or floating-point tensor is refused.

    `n_experts` and `top_k` are integers of 1 or more: `init` refuses any other value, a bool included,
    with a ValueError before anything is made.
    """

    n_experts: int
    top_k: int = 1
    indices: Callable[[Any], torch.Tensor] | None = None
    logits: Callable[[Any], torch.Tensor | None] | None = None
    # `top_k` is also written into every record as `moe_top_k`, because the detectors
    # need it to judge expert shares: in a top-8 router no expert can exceed 1/8 of the
    # assignments. Set it when `indices` returns top-k indices.
    # `logits`, optional when `indices` is given, extracts the router's pre-softmax logits
    # tensor `[..., n_experts]` from its output so `token_entropy=True` (and router logit
    # magnitude / z-loss) can read it without recomputing the gate linear projection.


def _detached(output: Any) -> Any:
    """The output as an `indices=` function is given it (`_router_hook`): a tensor, or a plain
    tuple, list or dict of what it holds, detached; any other output as it is. Only the top
    level, as `_first_tensor` reads it, and only the exact container types, so a named tuple or
    a model's own output class reaches the function unchanged."""
    if isinstance(output, torch.Tensor):
        return output.detach()
    if type(output) in (tuple, list):
        return type(output)(x.detach() if isinstance(x, torch.Tensor) else x for x in output)
    if type(output) is dict:
        return {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in output.items()}
    return output


def _routing_map(output: Any, n_experts: int, tokens: int | None) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """A router's bool routing map, and the float tensor paired with it, from its output's top level
    (as `_first_tensor` reads it); None when there is no map. The author's decision on F1.

    The map is the first bool tensor whose last dimension is `n_experts` and whose other dimensions
    multiply to the `tokens` the router was called on (not checked where the count is symbolic, as
    the integer branch of `_router_hook` does not), so a mask over the experts alone is not one.
    Megatron's `TopKRouter` returns `(probs, routing_map)`, both `[tokens, n_experts]`.

    Only an output that also holds a floating-point tensor is read this way, so that only an output
    of a float tensor and a bool map is counted differently from before: a bool tensor alone is
    refused, as it was. The paired float is the first floating-point tensor of exactly the map's
    shape; with none of that shape, every true entry of the map is counted. Where a router
    returns more than one (logits, then probabilities, then the map), the first is paired: logits
    are never exactly zero, so padding in the map (`pad_to_capacity`) would then be counted. Judged
    from types and shapes alone, so it traces the same under `torch.compile`."""
    if isinstance(output, torch.Tensor):
        candidates: Any = (output,)
    elif isinstance(output, (tuple, list)):
        candidates = output
    elif isinstance(output, dict):
        candidates = list(output.values())
    else:
        return None
    found = None
    for item in candidates:
        if isinstance(item, torch.Tensor) and item.dtype == torch.bool and item.ndim >= 1 and item.shape[-1] == n_experts:
            rows = item.numel() // n_experts if n_experts > 0 else None
            if tokens and type(rows) is int and rows != tokens:
                continue
            found = item
            break
    if found is None or not any(isinstance(item, torch.Tensor) and item.is_floating_point() for item in candidates):
        return None
    # A plain loop, not `next(generator, None)`: Dynamo on PyTorch 2.6 cannot trace that call, and
    # this runs inside the compiled router hook.
    paired = None
    for item in candidates:
        if isinstance(item, torch.Tensor) and item.is_floating_point() and item.shape == found.shape:
            paired = item
            break
    return found, paired


def _tokens(args: Any) -> int | None:
    """How many tokens a router was called on: every dimension of its first tensor argument
    but the last. None when that cannot be read from the shapes alone."""
    x = args[0] if isinstance(args, (tuple, list)) and args else args
    if not isinstance(x, torch.Tensor) or x.ndim < 2:
        return None
    width = x.shape[-1]
    if type(width) is not int or width <= 0:
        return None
    total = x.numel()
    return total // width if type(total) is int else None


def _index_range_problem(spec: Router, counts: torch.Tensor, n: int, steps: Sequence[int]) -> tuple[str, None] | None:
    """The refusal of a router whose expert ids reached `n_experts` on a step of a block, from its counts
    on the CPU (`_judge_index_ranges`, and the pinned path's `_settle_refusals`); None when none did."""
    width = _count_width(spec)
    outside = counts.reshape(n, width)[:, spec.n_experts + 1].tolist()
    bad = next((i for i, v in enumerate(outside) if v), None)
    if bad is None:
        return None
    source = "its indices= function returned" if spec.indices is not None else "its output's first integer tensor held"
    return (
        f"{source} {outside[bad]} value{'s' if outside[bad] != 1 else ''} "
        f"outside 0 to {spec.n_experts - 1} at step {steps[bad]}, which match no expert",
        None,
    )


def _refusal(name: str, spec: Router, why: str, fix: str | None = None, device: Any = None,
             auto: str | None = None) -> str:
    """Why a router is not counted and the two ways to have it counted, as one text: the
    session's warning and the value of `moe_refused` (so the evidence and the server print
    the same words). The fixes depend on how the router was named, which only the capture
    knows, and for two reasons on the reason itself (`fix`, set by `_router_hook`): output on
    another device than the counts (`device`), where the inner module's output would be too,
    and a `top_k` above the number of experts. No "; ": the evidence joins several routers'
    reasons with it.

    `auto`, for a router `routers="auto"` chose (lane SR2), names the class and entry that chose it.
    Its reason then says how the registry reads the router (an `indices=` of TensorQuill's, `_AutoIndices`,
    not the user's), and the fix is the one way left: the router given by hand."""
    if auto is not None:
        why = why.replace(
            "its indices= function returned",
            'routers="auto" reads the chosen experts as the first integer tensor of its output, and found', 1,
        )
        hand = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} by hand "
            f"with a function that returns the chosen expert indices from its output"
        )
        if fix == "device":
            hand += f" on {device}, where the counts are"
        return f'{why}. routers="auto" chose this router for {auto}. To count it, {hand}'
    inner = "name the module inside it whose output is the router's logits"
    if fix is not None and fix.startswith("top_k=") and int(fix.removeprefix("top_k=")) > spec.n_experts:
        fix = None  # more ids a token than experts: no top_k would count them, so the usual two fixes
    if fix == "device":
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} with a "
            f"function that returns the chosen expert indices from its output on {device}, where the counts are"
        )
    elif fix == "subclass":
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} with a "
            f"function that returns the chosen expert indices as a plain torch.Tensor, or {inner}"
        )
    elif fix is not None and fix.startswith("top_k="):
        # The ids numbered a whole multiple of the tokens, but not `top_k` for each (`_ids_per_token`).
        shown = fix.removeprefix("top_k=")
        if spec.indices is None:
            fix = (
                f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {shown})}} if it chooses {shown} "
                f"experts for each token, or tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...) with a "
                f"function that returns {spec.top_k} expert ids for each token from its output"
            )
        else:
            fix = (
                f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {shown}, indices=...)}} if it "
                f"chooses {shown} experts for each token, or change its indices= function to return {spec.top_k} "
                f"expert ids for each token"
            )
    elif fix == "top_k":
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router(n_experts, top_k)}} with its number of experts and a "
            f"top_k of at most that number"
        )
    elif spec.indices is None:
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} with a "
            f"function that returns the chosen expert indices from its output, or {inner}"
        )
    else:
        fix = (
            f"change its indices= function to return the chosen expert indices, integers from 0 to "
            f"{spec.n_experts - 1}, one or {spec.top_k} for each token, or drop indices= and {inner}"
        )
    return f"{why}. To count it, {fix}"


class _AutoIndices:
    """The `indices=` of a router `routers="auto"` chose in the registry's `INDICES` form
    (`router_registry`): the first integer tensor at the top level of the router's output, which the
    entry's source was read to hold the chosen expert ids. With none, it returns the first
    floating-point tensor, or else the output as it is, which `_router_hook` refuses by its type (and
    `_refusal` words for `routers="auto"`): never the top-k of logits, which for a router that leaves
    the choice to its parent (DeepSeek-V3's on transformers 5.0 to 5.12) would count other experts
    with no refusal. Reads types only and never raises, so it is the same under `torch.compile`."""

    __slots__ = ("family",)

    def __init__(self, family: str) -> None:
        self.family = family

    def __call__(self, output: Any) -> Any:
        found = _first_tensor(output, integer=True)
        if found is not None:
            return found
        other = _first_tensor(output, integer=False)
        return other if other is not None else output

    def __repr__(self) -> str:
        return f'<routers="auto" indices of {self.family}>'


class _AutoLogits:
    """The `logits=` of a router `routers="auto"` chose in the registry's `INDICES` form:
    reads the `router_logits` tensor already returned in the router's 3-tuple output on
    transformers 5.x (`output[0]` on Mixtral, OLMoE, Qwen2-MoE, Qwen3-MoE, DeepSeek-V3 5.13+
    and Granite 5.21+; `output[2]` on Granite 5.13–5.20 where `output[0]` holds integer ids).
    Returns None when the output holds no such logits tensor (e.g. DeepSeek-V3 4.51–4.57's
    2-tuple `(indices, weights)`), so `token_entropy` refuses that router cleanly while its
    expert counts stay unaffected. Reads types and shapes only, so it traces identically under
    `torch.compile`."""

    __slots__ = ("family", "n_experts")

    def __init__(self, family: str, n_experts: int) -> None:
        self.family = family
        self.n_experts = n_experts

    def __call__(self, output: Any) -> torch.Tensor | None:
        if not isinstance(output, (tuple, list)) or len(output) < 3:
            return None
        first = output[0]
        if (
            isinstance(first, torch.Tensor)
            and first.is_floating_point()
            and first.ndim >= 1
            and first.shape[-1] == self.n_experts
        ):
            return first
        third = output[2]
        if (
            isinstance(first, torch.Tensor)
            and not first.is_floating_point()
            and isinstance(third, torch.Tensor)
            and third.is_floating_point()
            and third.ndim >= 1
            and third.shape[-1] == self.n_experts
        ):
            return third
        return None

    def __repr__(self) -> str:
        return f'<routers="auto" logits of {self.family}>'


def _auto_refusal(name: str, why: str, auto: Any) -> str:
    """The `moe_refused` text of a router `routers="auto"` refused before any hook (`router_registry.resolve`):
    the registry's reason and how to count it by hand. Under the model class's own name when no router
    could be named (a class not in the registry, a configuration that does not say where routers are).
    The fix names no numbers: a router refused for its width or its top_k does not route with the
    configuration's, and one given those by hand would be counted wrongly; a name that is no module of
    the model cannot be given at all."""
    hand = "tensorquill.Router(n_experts, top_k) with the number of experts and the top_k it routes with"
    if name == auto.model_class:
        return f"{why}. To count its routers, pass routers= by hand, each router module's name mapped to {hand}"
    if name in auto.missing:
        return (f"{why}. To count the router of that layer, pass routers= by hand with the name of the module "
                f"that routes it, mapped to {hand}")
    return (f"{why}. To count it, pass routers={{{name!r}: {hand}}} by hand, with indices= if the first "
            f"integer tensor of its output is not the chosen expert ids")


def _not_indices(idx: Any, device: torch.device) -> str | None:
    """What makes the `indices=` function's result unusable as expert indices, from its type
    alone; None when it is an integer tensor on the counts' device."""
    if not isinstance(idx, torch.Tensor):
        return f"its indices= function returned {type(idx).__name__}, not a tensor"
    if idx.is_floating_point() or idx.is_complex() or idx.dtype == torch.bool:
        return f"its indices= function returned a {str(idx.dtype).removeprefix('torch.')} tensor, not integer expert indices"
    if idx.device != device:
        return f"its indices= function returned a tensor on {idx.device}, not on {device} where the counts are"
    wrong = _unusable(idx, device, "the tensor its indices= function returned")
    return None if wrong is None else wrong[0]


# Integer types `==` cannot compare with the int64 expert numbers: it raises, eager and compiled.
_UNCOMPARABLE = tuple(getattr(torch, name) for name in ("uint16", "uint32", "uint64") if hasattr(torch, name))


def _unusable(t: torch.Tensor, device: torch.device, what: str) -> tuple[str, str | None] | None:
    """What makes a tensor of indices or logits raise in the counting (`_router_hook`), from
    its type, layout, device and dtype alone: no data, so no sync, and the same under
    `torch.compile`, where an op that raises fails the trace before any `except` could see
    it. The reason, and the fix `_refusal` names for it; None when the counting can read the
    tensor. In eager mode only what raises is refused (and the hook's `try` catches the rest).
    Under `torch.compile` a tensor subclass other than `nn.Parameter` is refused by its type alone
    (`_compiled_subclass`), the well-behaved ones that AOTAutograd would have counted included:
    the author's decision on lane T2's item 3, since a raising op fails the trace there."""
    if _DTensor is not None and isinstance(t, _DTensor):
        return f"{what} is a DTensor, not a plain tensor", None
    if _compiled_subclass(t):
        return f"{what} is a {type(t).__name__}, a tensor subclass, which TensorQuill does not count under torch.compile", "subclass"
    if t.is_nested:
        return f"{what} is a nested tensor", None
    if t.layout != torch.strided:
        return f"{what} is a {str(t.layout).removeprefix('torch.')} tensor, not a dense one", None
    if t.device != device:
        return f"{what} is on {t.device}, not on {device} where the counts are", "device"
    if t.dtype in _UNCOMPARABLE or (t.is_floating_point() and t.dtype.itemsize == 1):
        # uint16/32/64 cannot be compared with int64; PyTorch has no argmax or topk for float8.
        return f"{what} is {str(t.dtype).removeprefix('torch.')}, which TensorQuill cannot count", None
    return None


# The author's decision on C06 and F1: `moe_unassigned` and `moe_left_out` are written with explicit
# zeros whenever the router was counted and the check applied, and left out when it did not apply.
# Readers take a missing value, every older record's included, as unknown.


def _ids_per_token(chosen: Any, tokens: int | None, spec: Router) -> int | None:
    """How many expert ids for each token `chosen` ids, a whole multiple of `tokens`, are, when that
    is not the router's `top_k`, so the router is refused (`_ids_per_token_why`, and the fix
    `_refusal` names for it); None when they number `top_k` for each token, or when either count is
    not a plain int (no tokens read from the first argument; a symbolic size under `torch.compile`).
    Before, any whole multiple was counted whatever `top_k` said (C06): two ids a token under a
    declared top-1 were counted as top-1 assignments, and the share detectors, which read
    `moe_top_k`, judged them against the wrong limit."""
    if not tokens or type(tokens) is not int or type(chosen) is not int:
        return None
    if chosen == tokens * max(spec.top_k, 1):
        return None
    return chosen // tokens


def _ids_per_token_why(what: str, chosen: int, tokens: int, spec: Router) -> str:
    """The refusal's reason for `_ids_per_token`, built once (`refuse`)."""
    return (
        f"{what} {chosen} expert ids for the {tokens} tokens it was called on, {chosen // tokens} for each, "
        f"but its top_k is {spec.top_k}"
    )


# A router is refused as one whose output is probabilities only on a step of at least this many tokens, every one of
# whose rows reads so: ordinary logits read so one row at a time often enough at 2 experts (up to 3,044 rows in a
# million in bfloat16) or near 1/n_experts that one short step must not end the router for the session. Decided on
# the host at the flush, from the three numbers it already reads.
_PROBABILITIES_TOKENS = 32


def _probabilities_tolerance(dtype: torch.dtype) -> float:
    """How far from 1 a row's sum, and the sum of its magnitudes, may be and still read as probabilities
    (`_token_entropy`): the larger of 1e-3 and the machine epsilon of the hooked output's dtype. A softmax rounded to
    that dtype has each `p_e` within half an epsilon of itself relative to it, so the row's sum is within half an
    epsilon of 1 whatever the number of experts (sum of `p_e * eps / 2` is `eps / 2`): bfloat16 0.0039, so its
    tolerance is 0.0078; float16 and float32 keep 1e-3. Read from the dtype alone, a constant under
    `torch.compile`."""
    return max(1e-3, float(torch.finfo(dtype).eps))


# Width of a router's per-step logit-statistics buffer (`_token_entropy`):
# `[sum_H, tokens, prob_tokens, sum_lse_sq, max_abs_logit, logits_forwards]`.
_ENTROPY_WIDTH = 6


def _token_entropy(logits: torch.Tensor, entropy: torch.Tensor) -> None:
    """Add one forward's token entropy, z-loss (`logsumexp(logits)^2`), and largest `|logit|`
    to a router's `_ENTROPY_WIDTH`-slot `entropy` buffer (`token_entropy=True`), in place, with
    no sync: `[sum of H, tokens, tokens whose row reads as probabilities, sum of logsumexp^2,
    max(|logit|) ignoring -inf masks, forwards read]`.

    One `logsumexp` in float32 gives both `log_softmax` (`x - lse`) and `z_loss` (`lse^2`),
    avoiding a second reduction over experts. `max(|logit|)` excludes `-inf` masked experts
    (while keeping `+inf` and `NaN`) and reduces via `maximum` across gradient-accumulation
    microbatches; empty batches (`0` tokens) trace without data-dependent branches.
    Under `torch.compile` the write goes through `_entropy_update_compiled`."""
    x = logits.float()  # one float32 view/copy shared across all reductions
    lse = torch.logsumexp(x, dim=-1)
    lp = x - lse.unsqueeze(-1)
    p = lp.exp()
    # A masked expert's -inf becomes the lowest finite float, so its p * log p is 0 * finite = 0, and a NaN stays NaN.
    h = p.mul_(lp.clamp_min_(torch.finfo(torch.float32).min)).sum(dim=-1).neg_()
    z = lse.square()
    near = _probabilities_tolerance(logits.dtype)
    total = x.sum(dim=-1)
    size = torch.linalg.vector_norm(x, 1, dim=-1)
    probs = ((total - 1).abs() <= near) & ((size - 1).abs() <= near)
    # Exclude masked -inf entries from max(|logit|) while preserving +inf and NaN; append one 0.0 so empty batches trace.
    row_max = torch.where(torch.isneginf(x), 0.0, x.abs()).amax(dim=-1).reshape(-1)
    max_abs = torch.cat((row_max, x.new_zeros(1))).amax().to(entropy.dtype)
    rows = torch.stack((h, torch.ones_like(h), probs.to(h.dtype), z), dim=-1).reshape(-1, 4)
    sums = rows.to(entropy.dtype).sum(dim=0)
    zero = sums.new_zeros(1)
    one = sums.new_ones(1)
    added = torch.cat((sums, zero, one))
    if torch.compiler.is_compiling():
        _entropy_update_compiled(entropy, added, max_abs)
    else:
        entropy.add_(added)
        entropy[4] = torch.maximum(entropy[4], max_abs)


def _count_width(spec: Router) -> int:
    """Slots in a router's counts buffer, filled by `_router_hook` and read in `flush` with the copy to
    the CPU made anyway, so the values are judged without a sync and the hook's shapes depend on the
    `Router` alone (the same under `torch.compile`). For `E = n_experts`:

    - `[0, E)`: assignments per expert (`moe`);
    - `E`: ids below 0, which are no assignment (Megatron's -1 for no route): `moe_unassigned`;
    - `E + 1`: ids at or above `E`, which match no expert: the router is refused (`_judge_index_ranges`);
    - `[E + 2, 2E + 2)`: true routing-map entries left out because their paired float is exactly 0,
      per expert, so `moe[e] + moe_left_out[e]` is Megatron's own `routing_map.sum(dim=0)`: `moe_left_out`;
    - `2E + 2`: forwards whose expert ids were checked (the integer and `indices=` paths);
    - `2E + 3`: forwards whose routing map was checked against a paired float;
    - `2E + 4`: forwards counted from a routing map, paired or not;
    - `2E + 5`: forwards counted from the top-k of scores (logits);
    - `2E + 6`: forwards left out as evaluations and held (`_skip_forward`, eager only): on a step
      where one was held and none of `2E + 2`, `2E + 4` and `2E + 5` counts a forward, nothing of the
      step's forward was read, and the router is left out of that record (AUD-1, wave AG).

    The last four tell `moe_source`'s form (`_moe_forms`) from the counts the flush copies anyway, so
    the hooks keep no Python state of their own, which under `torch.compile` would be guarded on. They
    also tell the flush whether a router asked for its token entropy (`token_entropy=True`) was read from
    its logits (`2E + 5`) or from expert ids or a routing map, where it has no logits to read. The token
    entropy itself is a float and has a buffer of its own (`_token_entropy`)."""
    return 2 * spec.n_experts + 7


def _router_hook(
    counts: torch.Tensor,
    spec: Router,
    problems: list[tuple[str, str | None]] | None = None,
    phase: _Evaluating | None = None,
    held: _Held | None = None,
    entropy: torch.Tensor | None = None,
    traced: _Traced | None = None,
) -> Callable[..., None]:
    """The forward hook that adds a router's chosen experts to `counts`. Nothing in it raises
    into training: what cannot be counted refuses the router for the session (`problems`,
    said once by the session and written under `moe_refused`), first from types, layouts,
    devices and shapes alone, so the same under `torch.compile`, and in eager mode from any
    exception left, which is caught. A forward that is not training (`_evaluating`) is left
    out before anything is read, so an evaluation batch is neither counted nor refused.

    `entropy` (`token_entropy=True`, a router given with no `indices=`): the router's token entropy is
    added to it on the top-k-of-logits path only, the one path where the hooked module's output is its
    logits (`_token_entropy`). Without it the hook is the one it was: the choice is made here, before
    any trace, not inside the hook."""
    phase = phase or _Evaluating()
    traced = _Traced() if traced is None else traced
    traced.problems = problems
    experts = spec.n_experts
    # What one forward adds to `counts` before its assignments (`_count_width`), made once on the
    # counts' device: for expert ids, the slot that says they were checked; for the top-k of
    # logits, nothing. The count goes by index (lane AD3), so no tensor of expert ids is kept: one
    # per router on the device that nothing read was made at `init` until wave AF.
    ids_start = torch.zeros(_count_width(spec), dtype=counts.dtype, device=counts.device)
    ids_start[2 * experts + 2] = 1  # the ids were checked; no routing map
    scores_start = torch.zeros_like(ids_start)
    scores_start[2 * experts + 5] = 1  # counted from the top-k of scores
    # The same two as int32, which is what one forward is counted into (see `count`).
    ids_start32, scores_start32 = ids_start.to(torch.int32), scores_start.to(torch.int32)
    no_ids = torch.zeros(2, dtype=counts.dtype, device=counts.device)
    map_checked = torch.tensor([0, 1, 1, 0, 0], dtype=counts.dtype, device=counts.device)
    unchecked_map = torch.zeros(experts + 7, dtype=counts.dtype, device=counts.device)
    unchecked_map[experts + 4] = 1  # a routing map with no paired float: counted from a map, nothing left out

    def refuse(why: Callable[[], str], fix: str | None = None) -> None:
        if torch.compiler.is_compiling():
            # Stored, never read, in a traced hook, as `_stats_hook` does: reading `problems` there guarded
            # the graph on the list's length, so the first refusal recompiled it once. The reason is a constant
            # of the trace, decided from types and shapes alone; the session takes it on the host
            # (`Session._take_router_traced`).
            traced.why, traced.fix = why(), fix
            return
        # Built only the first time: a refused router's hook still runs on every forward, and
        # the text may format a user's exception or a shape. `fix` picks the fix `_refusal` names.
        found = traced.problems
        if found is not None and not found:
            found.append((why(), fix))

    def count(args: Any, output: Any) -> None:
        logits = None  # set only on the top-k-of-logits path
        if spec.indices is not None:
            # The user's function: one that raises, or returns what cannot be expert indices,
            # refuses this router and never raises into training. Checked from types and
            # shapes only; its values are counted into fixed slots of `counts` (`_count_width`) and
            # judged in `flush`, after the copy to the CPU that is made anyway.
            # Read with grad off, on a detached view of the output, so the function builds no
            # autograd graph and saves nothing for backward, whether or not it detaches: under
            # non-reentrant checkpointing the recomputation, where this hook does not run, must
            # save the same tensors as the forward, or `backward()` raises. The model's own
            # output keeps its graph.
            try:
                with torch.no_grad():
                    idx = spec.indices(_detached(output))
            except Exception as error:  # noqa: BLE001
                refuse(lambda: f"its indices= function raised {_short(error)}")
                return
            wrong = _not_indices(idx, counts.device)
            if wrong is not None:
                refuse(lambda: wrong)
                return
            tokens, chosen = _tokens(args), idx.numel()
            if tokens and type(chosen) is int and (chosen < tokens or chosen % tokens):
                refuse(lambda: (
                    f"its indices= function returned shape {tuple(idx.shape)}, which is not expert indices for "
                    f"the {tokens} tokens it was called on"
                ))
                return
            each = _ids_per_token(chosen, tokens, spec)
            if each is not None:
                refuse(lambda: _ids_per_token_why("its indices= function returned", chosen, tokens, spec), f"top_k={each}")
                return
            if spec.top_k > spec.n_experts:
                # As on the default integer path (C06): ids that do number `top_k` for each token are
                # still judged against 1 / top_k by the share detectors, so with more ids a token than
                # experts they are refused, not counted (L19). From the `Router` alone, after the
                # count checks above, which name their own reason.
                refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                return
            if entropy is not None and spec.logits is not None:
                # Read the router's pre-softmax logits tensor from its output (no extra gate matmul).
                # Any problem here leaves expert counting intact; slot 5 of `entropy` stays 0 and
                # `_entropy_entries` refuses token_entropy cleanly on the flush.
                if torch.compiler.is_compiling():
                    with torch.no_grad():
                        extracted = spec.logits(_detached(output))
                else:
                    try:
                        with torch.no_grad():
                            extracted = spec.logits(_detached(output))
                    except Exception:  # noqa: BLE001
                        extracted = None
                if (
                    isinstance(extracted, torch.Tensor)
                    and extracted.is_floating_point()
                    and extracted.ndim >= 1
                    and extracted.shape[-1] == spec.n_experts
                    and _unusable(extracted, entropy.device, "its logits tensor") is None
                ):
                    _token_entropy(extracted.detach(), entropy)
        else:
            idx = _first_tensor(output, integer=True)
            if idx is not None:
                # An integer tensor in the output is taken as the chosen expert indices, `top_k`
                # for each token (`_ids_per_token`). One that cannot be that (a router that returns
                # per-expert token counts first, as nanoMoE's does) would be counted as indices
                # and give wrong loads with no error. The shapes alone show it, so nothing here
                # depends on the data; the session warns once and this router is not counted.
                tokens, chosen = _tokens(args), idx.numel()
                if tokens and type(chosen) is int and (chosen < tokens or chosen % tokens):
                    refuse(lambda: (
                        f"its output's first integer tensor has shape {tuple(idx.shape)}, which is not expert "
                        f"indices for the {tokens} tokens it was called on"
                    ))
                    return
                if spec.top_k > spec.n_experts:
                    # No router chooses more distinct experts for a token than it has, and the share
                    # detectors judge an expert's share against 1 / top_k (`moe_top_k`): counted, these
                    # ids would be judged against the wrong limit (C06). Before, such a top_k was only
                    # written down. From the `Router` alone, so the same under `torch.compile`.
                    refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                    return
                each = _ids_per_token(chosen, tokens, spec)
                if each is not None:
                    refuse(lambda: _ids_per_token_why("its output's first integer tensor holds", chosen, tokens, spec), f"top_k={each}")
                    return
                # One the counting below would raise on (another device than the counts, say).
                wrong = _unusable(idx, counts.device, "its output's first integer tensor")
                if wrong is not None:
                    refuse(lambda: wrong[0], wrong[1])
                    return
            elif (found := _routing_map(output, spec.n_experts, _tokens(args))) is not None:
                # A bool routing map (Megatron's `routing_map`): each expert's count is the tokens the
                # map routes to it, so an assignment dropped at capacity is not counted, and a token
                # with fewer than top_k assignments adds only what it has. Entries whose paired
                # float is exactly zero are left out: the padding `pad_to_capacity` adds to the map,
                # and with it a real assignment whose weight is exactly zero (an underflow, say).
                routing_map, paired = found
                if spec.top_k > spec.n_experts:
                    # A map routes a token to each expert at most once, so it cannot hold `top_k`
                    # assignments a token, and `moe_top_k` would judge its shares against the wrong
                    # limit (L19, C06's refusal). From the `Router` alone.
                    refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                    return
                for tensor, what in ((routing_map, "its routing map"), (paired, "the float tensor paired with its routing map")):
                    wrong = None if tensor is None else _unusable(tensor, counts.device, what)
                    if wrong is not None:
                        refuse(lambda: wrong[0], wrong[1])
                        return
                kept = routing_map.detach()
                if paired is None:
                    # No float of the map's shape: every true entry is counted, none can be left out,
                    # so that check did not apply (no `moe_left_out` for this forward).
                    hits = torch.cat([kept.reshape(-1, experts).sum(0), unchecked_map])
                else:
                    # The map is tokens x experts already, so its own size is the floor here; the
                    # routed count is the map's sum less what is left out, with no second mask.
                    left = (kept & (paired.detach() == 0)).reshape(-1, experts).sum(0)
                    routed = kept.reshape(-1, experts).sum(0) - left
                    hits = torch.cat([routed, no_ids, left, map_checked])
            else:
                logits = _first_tensor(output, integer=False)
                if logits is None:
                    # Nothing to read: counting nothing would write zeros that read as a router
                    # that routed no token. Only the top level is looked in (`_first_tensor`).
                    refuse(lambda: (
                        f"its output is a {str(output.dtype).removeprefix('torch.')} tensor, not expert indices or logits"
                        if isinstance(output, torch.Tensor)
                        else f"its output, a {type(output).__name__}, holds no integer or floating-point tensor "
                        f"at its top level"
                    ))
                    return
                # Logits of another width are not this router's: counting nothing would write
                # zeros that read as a router that routed no token.
                if logits.ndim < 1 or logits.shape[-1] != spec.n_experts:
                    refuse(lambda: (
                        f"its output has no integer tensor and its first floating-point tensor has shape "
                        f"{tuple(logits.shape)}, which is not logits for its {spec.n_experts} experts"
                    ))
                    return
                if spec.n_experts < max(spec.top_k, 1):
                    # `topk` would raise (and `argmax` over no experts).
                    refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                    return
                wrong = _unusable(logits, counts.device, "its output's first floating-point tensor")
                if wrong is not None:
                    refuse(lambda: wrong[0], wrong[1])
                    return
                # Detached, so the hook saves nothing for backward: non-reentrant
                # checkpointing checks that recomputation saves the same tensors.
                logits = logits.detach()
                idx = (
                    logits.argmax(dim=-1)
                    if spec.top_k <= 1
                    else logits.topk(spec.top_k, dim=-1).indices
                )
                if entropy is not None:
                    _token_entropy(logits, entropy)
        # Fixed output shape: `bincount` would make the shape depend on the data. Each assignment
        # adds one at its slot (`index_add_`), so what is made is in proportion to the assignments
        # and the counts' width: before lane AD3 every id was compared with every expert, a bool
        # matrix of assignments by experts (16,384 tokens at top-8 over 256 experts: 33.5 million
        # entries a forward). Integer adds, so the counts are exact in any order, and PyTorch takes
        # a deterministic path for `index_add_` on CUDA when deterministic algorithms are on.
        # One forward is counted into int32 and widened into the int64 `counts` after: on a GPU
        # Inductor lowers an accumulating index write itself except into int64 or bool, where it
        # calls PyTorch's `index_put_` (a sort of the indices and a bounds check per router).
        # Measured on an A100 with PyTorch 2.14.1 at Granite's shape (24 routers, 1,024 tokens,
        # top-8 of 32): 6.6 ms a step less than into int64, with equal counts. A forward of 2**31
        # assignments or more (a shape, so no sync and no data-dependent branch) keeps int64.
        # Accumulate across gradient-accumulation microbatches; `_commit` zeroes `counts`.
        if idx is not None:
            flat = idx.detach().reshape(-1).to(torch.int64)
            narrow = flat.numel() < 2**31
            if spec.indices is not None or logits is None:
                # Ids the router or its `indices=` function gave: those below 0 are no assignment
                # (counted at slot E, not refused), those at or above n_experts at slot E + 1, which
                # refuses the router at the flush (`_judge_index_ranges`). Every slot is in range, so
                # no device assert. Device work only; no sync here.
                slot = torch.where(flat < 0, experts, torch.where(flat >= experts, experts + 1, flat))
                hits = (ids_start32 if narrow else ids_start).clone()
            else:
                slot = flat  # top-k of logits: always in range, nothing to check
                hits = (scores_start32 if narrow else scores_start).clone()
            hits.index_add_(0, slot, torch.ones_like(slot, dtype=hits.dtype))
            hits = hits.to(counts.dtype)
        if torch.compiler.is_compiling():
            _add_compiled(counts, hits)
        else:
            counts.add_(hits)

    def hook(module: nn.Module, args: Any, output: Any) -> None:
        if torch.compiler.is_compiling():
            # No `try` in a traced hook: the checks above are what keep it from raising there.
            # Nothing is held here: Dynamo runs a reentrant checkpoint as a non-reentrant one.
            if _evaluating(module, phase):
                return
            count(args, output)
            return
        before = held.n if held is not None else 0
        if _skip_forward(module, phase, held):
            if held is not None and held.n > before:
                try:  # said in the counts, so the writer can leave the router out (`_count_width`)
                    counts.narrow(0, 2 * experts + 6, 1).add_(1)
                except Exception:  # noqa: BLE001
                    pass
            return
        try:
            count(args, output)
        except Exception as error:  # noqa: BLE001
            # What the checks above do not foresee (an unusual tensor type, say) refuses the
            # router as they do, and training goes on.
            refuse(lambda: f"counting its output raised {_short(error)}")

    hook.traced = traced  # type: ignore[attr-defined]
    return hook


def _check_router(name: Any, spec: Any) -> None:
    """A router given by hand to `init(routers=...)`, checked before anything is made: its expert count (a bare
    count, or a `Router`'s `n_experts`) and its `top_k` must each be an integer of 1 or more, not a bool. Raises
    ValueError otherwise. Before, a count below 1 raised a torch error from deep inside `init` (the counts buffer has
    `2 * n_experts + 7` slots), and a `top_k` of 0 was written into every record as `moe_top_k`, which no share
    can be judged against. A `top_k` above the count is not refused here: the hook refuses that router by name."""
    if isinstance(spec, Router):
        checked = (("n_experts", spec.n_experts), ("top_k", spec.top_k))
    else:
        checked = (("its expert count", spec),)
    for what, value in checked:
        # A bare count is read with `int()` as before (a NumPy integer, 8.0, "8"), a fraction refused; a `Router`'s
        # numbers are used as given, so they must be integers themselves (a NumPy integer is one). Never a bool.
        try:
            read = operator.index if isinstance(spec, Router) else int
            whole = None if isinstance(value, bool) else read(value)
        except (TypeError, ValueError, OverflowError):
            whole = None
        if whole is None or whole < 1 or (isinstance(value, float) and value != whole):
            shown = repr(value) if isinstance(value, (bool, int, float, str)) else type(value).__name__
            raise ValueError(f"routers[{name!r}]: {what} must be an integer of 1 or more, not {shown}")


def _entropy_fix(spec: Router) -> str:
    """How to have a router's token entropy read, said in each of its refusals for `token_entropy=True`."""
    return (
        "to have it read, name in its place a module whose output is the router's logits (an nn.Linear gate inside "
        f"it), with no indices=: routers={{'<that module>': tensorquill.Router({spec.n_experts}, {spec.top_k})}}, or "
        "keep it and give it two functions of its output, indices= returning the chosen expert ids and logits= "
        f"returning its pre-softmax logits of width {spec.n_experts}: tensorquill.Router({spec.n_experts}, "
        f"{spec.top_k}, indices=..., logits=...)"
    )


def _entropy_refusal(name: str, spec: Router, auto: Any) -> str | None:
    """Why a router's token entropy is not read (`token_entropy=True`), from its `Router` alone, before any hook;
    None when it is read. A router is read when it has no `indices=` (hooked module's output is its logits) OR
    when it supplies `logits=` (including `routers="auto"`'s `_AutoLogits` for transformers 5.x routers that
    return `router_logits` alongside chosen ids). A router with fewer than two experts has no entropy to speak of."""
    if spec.n_experts < 2:
        return f"it has {spec.n_experts} expert{'s' if spec.n_experts != 1 else ''}, and a token's entropy over fewer than two says nothing"
    if spec.indices is not None and spec.logits is None:
        return (
            "its chosen experts are read through its indices= function, not from its logits, and token_entropy "
            "reads only a router whose hooked module's output is its logits or that is given logits=: "
            f"{_entropy_fix(spec)}"
        )
    return None


def _router_stats(counts: list[int]) -> dict[str, Any]:
    n_experts = len(counts)
    total = sum(counts)
    if total > 0 and n_experts > 0:
        dead = sum(1 for c in counts if c == 0)
        shares = [c / total for c in counts if c > 0]
        entropy = -math.fsum(s * math.log(s) for s in shares)
        diversity = math.exp(entropy) / n_experts
        dead_frac = dead / n_experts
    else:
        dead = 0
        entropy = 0.0
        diversity = 0.0
        dead_frac = 0.0
    return {
        "routed_tokens": total,
        "entropy": entropy,
        "diversity": diversity,
        "dead_experts": dead,
        "dead_frac": dead_frac,
    }
