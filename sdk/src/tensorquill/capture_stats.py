"""What capture computes on the device, below `Session`: the forward hook that writes a watched block's
output statistics, what every forward hook shares, the choice of the watched blocks, and the sums the
gradient and weight norms are added up in. Moved out of `capture.py` as it stood, which re-exports every
name here, so `tensorquill.capture.<name>` still resolves.

- The layer statistics: their columns (`STATS`, `_SEEN`), the hook (`_stats_hook`) and why an output is
  not read (`_output_unread`, `_Traced`).
- What the router hook (`capture_routers.py`) shares with it: the tensor types a hook reads under
  `torch.compile` (`_PLAIN_TYPES`, `_compiled_subclass`, `_first_tensor`, `_DTensor`), the buffer writes
  Dynamo puts into a graph as one opaque node (`_add_compiled`, `_row_max_compiled`, `_set_row_compiled`)
  with the autograd version bookkeeping they need, the forwards a hook leaves out (`_recomputing`,
  `_evaluating`, `_skip_forward`), and `_short`, an exception in one line for a reason.
- The watched blocks (`_select_layers`, `_block_layers`, `LayerFilter`).
- The norm-of-squares sums that do not overflow (`_add_square`, `_norm_of_squares`, `_foreach_norm`).

The two rules stated at the top of `capture.py` hold for every hook here. A hook is made by its factory
(`_stats_hook` returns it) when `Session` registers it, before the model's first compiled call, so the function registered
is the one made there, as before the move; nothing in the package keys on a hook's `__module__` or
`__qualname__`.

Imports torch and the standard library only. It must not import `capture.py` or any other module of the
package: `capture.py`, `capture_routers.py` and `capture_options.py` import it.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
from torch import nn


STATS = ("mean", "std", "abs_max", "zero_frac")
_SEEN = len(STATS)
_LOW_PRECISION = (torch.float16, torch.bfloat16)


LayerFilter = Callable[[str, nn.Module], bool]


def _first_tensor(output: Any, *, integer: bool) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        candidates = (output,)
    elif isinstance(output, (tuple, list)):
        candidates = output
    elif isinstance(output, dict):
        candidates = output.values()
    else:
        return None
    for item in candidates:
        if not isinstance(item, torch.Tensor) or item.is_complex():
            continue
        if item.is_floating_point() != integer and item.dtype != torch.bool:
            return item
    return None


_PLAIN_TYPES = (torch.Tensor, nn.Parameter)


def _compiled_subclass(t: torch.Tensor) -> bool:
    """Whether `t` is a tensor subclass the hooks do not read, which only matters under `torch.compile`."""
    return torch.compiler.is_compiling() and type(t) not in _PLAIN_TYPES


def _output_unread(x: torch.Tensor, device: torch.device) -> str | None:
    """Why a watched block's output is not read into the layer statistics kept on `device`, from
    its type, layout and device alone: no data, so no sync, and the same under `torch.compile`,
    where an op that raises fails the trace before any `except` could see it. None when it is read.

    Another device is read when the four numbers can be moved to `device` without a wait the hook
    did not already make: between two GPUs, a device-to-device copy that PyTorch orders with
    stream events (`copy_device_to_device` in `aten/src/ATen/native/cuda/Copy.cu`, read at v2.6.0,
    not run here: no GPU), so the host does not wait; from the CPU, one copy to the device, where
    the hook before this made three (`torch.where` copied each CPU number to the device). An output
    on a device whose numbers would have to be read back to the host, an MPS or CUDA output with
    the statistics on the CPU (a model split between CPU and MPS; by reading, not run, also FSDP's
    CPU offload, whose first parameter is on the CPU), is not read: that copy waits for the device
    at every forward."""
    if x.is_nested:
        return "its output is a nested tensor"
    if x.layout != torch.strided:
        return f"its output is a {str(x.layout).removeprefix('torch.')} tensor, not a dense one"
    if x.device == device or x.device.type == "cpu" or x.device.type == device.type == "cuda":
        return None
    if x.device.type == "meta":
        return "its output is on meta, which holds no values"
    return (
        f"its output is on {x.device}, not on {device} where the layer statistics are kept, and moving its "
        "statistics there would make the host wait for a device at every forward"
    )


class _Traced:
    """The reason a compiled hook found it could not read its output (`_stats_hook`), or could not count a
    router's (`_router_hook`, with the fix `_refusal` names in `fix`): written by the traced hook and read
    only on the host, so the trace holds no guard on it. `problems` is the router hook's own list of problems,
    held here and not in the hook's closure: PyTorch 2.6 guards a compiled graph on the length of a list its
    closure holds, read or not, and the session adds the traced reason to that list on the host."""

    __slots__ = ("why", "fix", "problems")

    def __init__(self) -> None:
        self.why: str | None = None
        self.fix: str | None = None
        self.problems: list[tuple[str, str | None]] | None = None


def _stats_hook(
    buf: torch.Tensor,
    stat_idx: torch.Tensor,
    row: int,
    phase: _Evaluating | None = None,
    problems: list[str] | None = None,
    held: _Held | None = None,
    traced: _Traced | None = None,
) -> Callable[..., None]:
    """The forward hook that writes a watched block's output statistics into row `row` of `buf`.
    Nothing in it raises into training. An output it cannot read leaves no entry for the block
    in that step's `layers` and is said once in `problems` (the hook's `problems` attribute when
    none is given): judged first from type, layout and device alone (`_output_unread`), so the
    same under `torch.compile`, and in eager mode from any exception left, which is caught. Under
    `torch.compile` an output that is a tensor subclass other than `nn.Parameter` is not read
    (`_compiled_subclass`); a DTensor is unwrapped to its local tensor first.

    A DTensor output (tensor parallelism with `use_local_output=False`) is read on its local
    tensor: under Replicate that is the output, under Shard it is this rank's part, read as
    `grad_norms` and `weight_norms` already are for FSDP2's parameters. Under Partial each rank
    holds an addend of the output, so no statistic of it would be true, and it is not read.

    The session says `problems` under `layers_not_read` (contract, part 7; lane AD3), once, for a
    block whose output was never read on any step before it (`Session._layers_not_read`). An output
    with no real floating-point tensor is refused; an empty one is not (an expert given no tokens has
    no values on that forward and is read when it has some). A block refused on every step of the
    first block of steps written after its refusal stays named when it is read later: the note is
    written with those steps, and a later read cannot take it back (a stated limit).

    Under `torch.compile` the row is `index`, a one-element tensor of the hook's own; the integer is held only by
    `kept_eager` and `write_eager`, which are never traced. PyTorch treats an integer a compiled hook reads as a
    constant, and 2.6 guards every value a function it traces inline closes over, read or not, so blocks compiled
    one by one (`Module.compile` on each) got a compiled entry each, for the hook on the block or for the block's
    forward with hooks on its layers, until PyTorch stopped at its limit of 8 and ran the rest uncompiled. A tensor is
    matched by its dtype, shape and device, so every block's hook shares one entry (measured on the CPU on Dec 16,
    2026 with PyTorch 2.6.0 and 2.15.0, `tests/test_per_block_compile.py`)."""
    phase = phase or _Evaluating()
    problems = [] if problems is None else problems
    traced = _Traced() if traced is None else traced
    index = torch.tensor([row], dtype=torch.int64, device=buf.device)

    def kept_eager() -> torch.Tensor:
        return buf[row, 2]

    def write_eager(stats: torch.Tensor) -> None:
        buf[row] = stats

    def refuse(why: Callable[[], str]) -> None:
        if torch.compiler.is_compiling():
            traced.why = why()
            return
        if not problems:
            problems.append(why())

    def read(output: Any) -> None:
        x = _first_tensor(output, integer=False)
        if x is None:
            refuse(lambda: (
                "its output holds no real floating-point tensor at its top level (a tensor, or a tuple, list or "
                "dict of them)"
            ))
            return
        if _DTensor is not None and isinstance(x, _DTensor):
            if any(placement.is_partial() for placement in x.placements):
                refuse(lambda: (
                    "its output is a DTensor with a Partial placement: each rank holds an addend of the output, "
                    "not its values"
                ))
                return
            x = x.detach().to_local()
        if _compiled_subclass(x):
            refuse(lambda: (
                f"its output is a {type(x).__name__}, a tensor subclass, which TensorQuill does not read under "
                "torch.compile"
            ))
            return
        wrong = _output_unread(x, buf.device)
        if wrong is not None:
            refuse(lambda: wrong)
            return
        if x.numel() == 0:
            return
        x = x.detach()
        xf = x.float()
        if x.numel() > 1:
            std, mean = torch.std_mean(xf)
        else:
            mean = xf.reshape(())
            std = torch.zeros_like(mean)
        peak = xf.abs().amax()
        zfrac = ((xf if x.dtype.itemsize == 1 else x) == 0).float().mean()
        if x.device != buf.device:
            mean, std, peak, zfrac = torch.stack((mean, std, peak, zfrac)).to(buf.device).unbind()
        kept = _row_max_compiled(buf, index) if torch.compiler.is_compiling() else kept_eager()
        amax = torch.maximum(peak, kept)
        stats = torch.where(
            stat_idx == 0,
            mean,
            torch.where(
                stat_idx == 1,
                std,
                torch.where(
                    stat_idx == 2,
                    amax,
                    torch.where(stat_idx == 3, zfrac, 1.0),
                ),
            ),
        )
        if torch.compiler.is_compiling():
            _set_row_compiled(buf, index, stats)
        else:
            write_eager(stats)

    def hook(module: nn.Module, args: Any, output: Any) -> None:
        if torch.compiler.is_compiling():
            if _evaluating(module, phase):
                return
            read(output)
            return
        if _skip_forward(module, phase, held):
            return
        try:
            read(output)
        except Exception as error:  # noqa: BLE001
            refuse(lambda: f"reading its output raised {_short(error)}")

    hook.problems = problems  # type: ignore[attr-defined]
    hook.traced = traced  # type: ignore[attr-defined]
    return hook


def _short(error: BaseException) -> str:
    text = " ".join(f"{type(error).__name__}: {error}".split()).replace("; ", ", ")
    return text if len(text) <= 200 else text[:199] + "…"


try:
    from torch.distributed.tensor import DTensor as _DTensor
except Exception:  # noqa: BLE001
    _DTensor = None



def _real(buf: torch.Tensor) -> bool:
    return type(buf) is torch.Tensor


def _version_setter_takes_sequences() -> bool | None:
    """Whether `torch._C._autograd._unsafe_set_version_counter` takes sequences of tensors and versions
    (later releases) or one tensor and one version (PyTorch 2.6), asked once with two empty tuples:
    a release that takes sequences sets nothing, one that does not raises a `TypeError` whose text
    names only the two empty tuples. None when the function is not there."""
    setter = getattr(getattr(torch._C, "_autograd", None), "_unsafe_set_version_counter", None)
    if setter is None:
        return None
    try:
        setter((), ())
    except Exception:  # noqa: BLE001
        return False
    return True


_VERSION_SETTER_TAKES_SEQUENCES = _version_setter_takes_sequences()


def _restore_versions(tensors: Sequence[torch.Tensor], versions: Sequence[int]) -> None:
    """Set each tensor's autograd version back, what `torch.autograd._unsafe_preserve_version_counter`
    does on exit, in the form this PyTorch takes (`_VERSION_SETTER_TAKES_SEQUENCES`), so no call fails.
    Private API, so best effort: without it the version stays bumped, as before."""
    form = _VERSION_SETTER_TAKES_SEQUENCES
    if form is None:
        return
    try:
        setter = torch._C._autograd._unsafe_set_version_counter
        if form:
            setter(tuple(tensors), tuple(versions))
        else:
            for tensor, version in zip(tensors, versions):
                setter(tensor, version)
    except Exception:  # noqa: BLE001
        pass


class _NotRecomputed:
    """While AOTAutograd traces a hook's write: leave the write out of a checkpointed block's
    recompute set.

    Dynamo marks every node of a block wrapped in `torch.utils.checkpoint.checkpoint` as "must
    recompute", the hook's write among them, and the mark reaches the nodes AOTAutograd traces
    through `torch.fx.traceback`'s current metadata. PyTorch 2.6's partitioner then saves every
    graph input such a node reads for the backward pass, so it saved the hook's buffer, though
    nothing in backward reads it. The next write to the buffer (a second forward before the
    backward, or the zeroing at a step) then made `backward()` raise "modified by an inplace
    operation". PyTorch 2.9 and later no longer save an input backward does not use. The write
    needs no recomputing: it has no gradient and backward never reads the buffer.

    Private API, so best effort: where the metadata cannot be reached the write is traced as it
    was."""

    __slots__ = ("_meta", "_tag")

    def __enter__(self) -> None:
        self._meta = None
        try:
            meta = torch.fx.traceback.get_current_meta()
            if "recompute" in meta:
                self._tag = meta.pop("recompute")
                self._meta = meta
        except Exception:  # noqa: BLE001
            self._meta = None

    def __exit__(self, *exc: object) -> None:
        if self._meta is not None:
            self._meta["recompute"] = self._tag


@torch.compiler.allow_in_graph
def _add_compiled(counts: torch.Tensor, hits: torch.Tensor) -> None:
    if not _real(counts):
        with _NotRecomputed():
            counts.add_(hits)
    elif torch._C._current_graph_task_id() == -1:
        version = counts._version
        counts.add_(hits)
        _restore_versions((counts,), (version,))


@torch.compiler.allow_in_graph
def _entropy_update_compiled(entropy: torch.Tensor, added: torch.Tensor, max_abs: torch.Tensor) -> None:
    """Update a router's 6-slot logit-stats buffer under `torch.compile`: add the five additive slots
    (`[sum_H, tokens, prob_tokens, sum_lse_sq, forwards]`) and take the elementwise maximum for slot 4
    (`max_abs_logit`), preserving the buffer's autograd version counter."""
    if not _real(entropy):
        with _NotRecomputed():
            entropy.add_(added)
            entropy[4] = torch.maximum(entropy[4], max_abs)
    elif torch._C._current_graph_task_id() == -1:
        version = entropy._version
        entropy.add_(added)
        entropy[4] = torch.maximum(entropy[4], max_abs)
        _restore_versions((entropy,), (version,))


@torch.compiler.allow_in_graph
def _row_max_compiled(buf: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The largest magnitude a layer's row holds so far: the hook's one read of its buffer."""
    if not _real(buf):
        with _NotRecomputed():
            return buf.index_select(0, index)[0, 2]
    return buf.index_select(0, index)[0, 2]


@torch.compiler.allow_in_graph
def _set_row_compiled(buf: torch.Tensor, index: torch.Tensor, stats: torch.Tensor) -> None:
    if not _real(buf):
        with _NotRecomputed():
            buf.index_put_((index,), stats.unsqueeze(0))
    elif torch._C._current_graph_task_id() == -1:
        version = buf._version
        buf.index_put_((index,), stats.unsqueeze(0))
        _restore_versions((buf,), (version,))


def _mark_static(buf: torch.Tensor) -> None:
    """Mark a hook's buffer as held at a fixed address, for CUDA graphs, without a guard on which tensor it is
    (`guard=False`, the default in PyTorch 2.15.0; 2.6.0 guards by default). With the guard, a router's own counts
    and entropy buffers gave each router a compiled entry of its own in blocks compiled one by one, and PyTorch
    stopped compiling at its limit of 8 (measured on Dec 16, 2026 with PyTorch 2.6.0 on the CPU)."""
    try:
        torch._dynamo.mark_static_address(buf, guard=False)
    except Exception:  # noqa: BLE001
        pass


def _leaf_layers(named: list[tuple[str, nn.Module]]) -> list[tuple[str, nn.Module]]:
    return [
        (name, module)
        for name, module in named
        if not any(module.children()) and any(True for _ in module.parameters(recurse=False))
    ]


def _block_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """The model's repeated blocks, such as a transformer's decoder layers: the items of every
    outermost `ModuleList`, or values of every outermost `ModuleDict`, of two or more composite
    modules, in the model's order.

    A list counts when its children share one class and the first is composite (as before), or,
    for a list that mixes classes, when every child is composite: a hybrid stack of attention and
    state-space layers is one stack (SDK-23). Every such list is taken, not only the largest, so
    an encoder-decoder's two stacks are both watched. A list inside a block already taken (an MoE
    layer's experts, a stage's blocks) is not, and a module reachable from two lists is watched
    once, under its first name: no block is watched twice, so no block's hooks run inside
    another's. A list whose items are whole sub-models (`ModuleList([encoder, decoder])`) is taken
    as two blocks, not their layers.

    A `ModuleDict` follows the same rules as a list (OLMo-core's `Transformer.blocks` and
    torchtitan's `layers` are dicts keyed "0", "1", ...): its values are named by their keys
    (`blocks.0`, `layers.zeta`) and taken in the order they were registered, which is not always
    the order the forward calls them in. A list and a dict side by side are both taken, in the
    model's order; nested, the outermost is taken, whichever form it has. A dict of single layers
    (heads by name) is not taken for blocks, and neither is a dict of one entry or none. A dict
    holding a `ModuleList` or `ModuleDict` is not taken either, since a bare container is never
    called and a hook on it would never run; the containers inside it are judged instead, so a
    dict of lists of blocks gives the blocks, as before dicts were taken. (A list of bare lists is
    still taken as it was.) The blocks are chosen once, at `init`: a list or dict changed
    afterwards is not seen.

    This is the unit PyTorch's FSDP `transformer_auto_wrap_policy` wraps. One hook per
    block locates a problem to a block at a fraction of the cost of one per leaf module.
    """
    blocks: list[tuple[str, nn.Module]] = []
    inside: set[int] = set()
    for name, module in model.named_modules():
        if not isinstance(module, (nn.ModuleList, nn.ModuleDict)) or len(module) < 2 or id(module) in inside:
            continue
        keyed = list(module.items()) if isinstance(module, nn.ModuleDict) else list(enumerate(module))
        children = [child for _, child in keyed]
        if isinstance(module, nn.ModuleDict) and any(isinstance(c, (nn.ModuleList, nn.ModuleDict)) for c in children):
            continue
        if len({type(c) for c in children}) == 1:
            if not any(children[0].children()):
                continue
        elif not all(any(c.children()) for c in children):
            continue
        for key, child in keyed:
            if id(child) in inside:
                continue
            blocks.append((f"{name}.{key}" if name else str(key), child))
            inside.update(id(m) for m in child.modules())
    return blocks


def _root_leaf(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """A model that is itself one leaf module with parameters (an `nn.Linear` alone), named by its
    class (`_get_name()`, as sagemaker-debugger names the root module), since `named_modules` names
    it `""`. Empty for any other model: one with children has its leaves observed instead."""
    if not any(model.children()) and any(True for _ in model.parameters(recurse=False)):
        return [(model._get_name(), model)]
    return []


def _select_layers(
    model: nn.Module, layers: LayerFilter | Sequence[str] | str | None, *, root: bool = False
) -> list[tuple[str, nn.Module]]:
    """The modules whose outputs are summarized. `root`: a model that is one leaf module is its own
    layer (`_root_leaf`) under `"blocks"` and `"all"`, for the statistics; module names and filters
    never see the root."""
    named = [(name, module) for name, module in model.named_modules() if name]
    if layers is None or layers == "blocks":
        return _block_layers(model) or _leaf_layers(named) or (_root_leaf(model) if root else [])
    if layers == "all":
        return _leaf_layers(named) or (_root_leaf(model) if root else [])
    if isinstance(layers, str):
        raise ValueError('layers must be "blocks", "all", a list of module names or a filter')
    if callable(layers):
        return [(name, module) for name, module in named if layers(name, module)]
    wanted = list(layers)
    by_name = dict(named)
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise ValueError(f"no such modules: {missing}")
    return [(name, by_name[name]) for name in wanted]


def _recomputing() -> bool:
    """True while activation checkpointing recomputes a forward pass during backward.

    Recomputation runs eagerly inside the autograd engine (PyTorch disables Dynamo for
    it), so a hook firing then would count the same tokens and activations twice. Under
    compilation the check is skipped here, since it would be decided once at trace time;
    a compiled block that is checkpointed can still be replayed when the backend runs
    Dynamo's graph as it is, and `_add_compiled` and `_set_row_compiled` check for that
    when they run.
    """
    return not torch.compiler.is_compiling() and torch._C._current_graph_task_id() != -1


class _Evaluating:
    """Whether the session's phase is `"eval"` (`Session.set_phase`), shared with its hooks.
    An attribute of an object of its own, so a hook that reads it guards on one bool. Set
    on the instance from the start: one that moved from the class to the instance at the
    first `set_phase` would fail the guard and compile the training graph again."""

    def __init__(self) -> None:
        self.on = False


def _evaluating(module: nn.Module, phase: _Evaluating) -> bool:
    """True for a forward that is not training: one whose statistics belong to no optimizer
    step, so they must not reach the next step's record.

    Lightning and the Hugging Face `Trainer` evaluate with the model in eval mode and without
    gradients (`torch.no_grad` or `torch.inference_mode`), as most hand-written loops do, so
    the two together mark an evaluation without anything from the user. Neither alone does:
    reentrant activation checkpointing runs a training forward without gradients, and some
    training keeps modules in eval mode (frozen blocks, dropout turned off). Under
    `session.phase("eval")` (which the Lightning and Hugging Face callbacks set), either one
    is enough. The phase alone never is: a training forward in train mode with gradients
    counts even under a phase left behind by a callback that missed its end.

    What is read is ordered for `torch.compile`, where each value read becomes a guard.
    Dynamo always guards on grad mode, but on a module's `training` only when something
    reads it. With gradients on, the phase flag is read first and `training` only under the
    eval phase, so `model.eval()` alone compiles nothing that the model without the hooks
    would not; the training graph gains one guard, on the flag. With gradients off (a new
    graph anyway), `training` is read first and the flag only in train mode.
    """
    if torch.is_grad_enabled():
        return phase.on and not module.training
    return not module.training or phase.on


class _Held:
    """One hook's count of forwards it left out as evaluations that may be the first forward of
    reentrant activation checkpointing in a model trained in eval mode (AUD-1, `_skip_forward`).
    Python state read in eager mode only; `Session._commit` sets it back to 0 at each step."""

    __slots__ = ("n",)

    def __init__(self) -> None:
        self.n = 0


def _skip_forward(module: nn.Module, phase: _Evaluating, held: _Held | None) -> bool:
    """Whether an eager forward hook leaves this forward out: a recomputation inside backward
    (`_recomputing`) or an evaluation (`_evaluating`), with one exception (AUD-1, wave AG).

    Reentrant activation checkpointing runs a training forward without gradients and runs it again
    inside backward. In train mode the first is counted and the second left out, as before. With
    the modules in eval mode the first reads as an evaluation, so nothing of the step was counted
    and the record carried zeros. What tells the two apart is that only a training forward is run
    again in backward: a forward without gradients in eval mode, outside the `"eval"` phase, is held
    (`held`), and a recomputation inside backward is counted when it finds one held, one for one.
    It is the same forward on the same inputs (the checkpoint restores the random state), so it
    gives the counts and statistics the first would have.

    A forward counted in the usual way (gradients on, or train mode) lets go of what is held, so a
    recomputation after it is left out as before; so does the end of each step. A non-reentrant
    checkpoint's first forward has gradients on and is counted, and its recomputation is left out.
    Not told apart: an evaluation forward without gradients made in the same step before a
    training forward that is itself held, and a forward run inside backward that is not a
    checkpoint's recomputation, which would claim it; both need an evaluation inside a step."""
    if _recomputing():
        if held is not None and held.n > 0:
            held.n -= 1
            return False
        return True
    if _evaluating(module, phase):
        if held is not None and not phase.on and not module.training and not torch.is_grad_enabled():
            held.n += 1
        return True
    if held is not None:
        held.n = 0
    return False


def _add_square(acc: torch.Tensor, value: torch.Tensor | float) -> None:
    """Add the square of a norm to `acc`, in place, on `acc`'s device and with no sync. `acc` is
    `[s, e]`, standing for the sum of squares `s * 4**e`: `e` is the largest binary exponent of the
    norms added this step and `s` their squares scaled by it, so `s` stays near 1 whatever their size.

    BUG-04: the squares were added in float32, so a finite norm above about 1.8e19 (a float64 model's,
    or one passed by hand) became `inf` and a false `non_finite` incident fired, and a Python float
    above about 1.3e154 raised `OverflowError` from `float(norm) ** 2`. The norm is split into its
    mantissa and exponent (`frexp`) in its own dtype and on its own device first, so one of any float64
    size fits, also in a session on Apple MPS, which has no float64. In float32's range the sum is the
    one float32 squares added up gave, bit for bit: scaling by a power of two is exact. A NaN or an
    infinite norm stays one. Called once per clipping call: a dozen element-wise operations on two
    numbers, traced like any other under `torch.compile`."""
    if isinstance(value, torch.Tensor) and value.dtype == torch.float64:
        mantissa, exponent = torch.frexp(value)
        m, e = mantissa.to(acc), exponent.to(acc)
        m2 = m * m
    elif isinstance(value, torch.Tensor):
        v = value.to(acc)
        big = v.abs() > _SQUARE_SPLIT
        small = v.abs() < _SQUARE_TINY
        m = torch.where(big, v * _SQUARE_SHRINK, torch.where(small, v * _SQUARE_GROW, v))
        e = big.to(acc) * _SQUARE_SHIFT - small.to(acc) * _SQUARE_GROW_SHIFT
        m2 = m * m
    else:
        mantissa_host, exponent_host = math.frexp(value)
        m2 = torch.full((), mantissa_host * mantissa_host, dtype=acc.dtype, device=acc.device)
        e = torch.full((), exponent_host, dtype=acc.dtype, device=acc.device)
    s0, e0 = acc[0], acc[1]
    top = torch.where(s0 == 0, e, torch.where(m2 == 0, e0, torch.maximum(e0, e)))
    plain0 = (s0 == 0) | ~torch.isfinite(s0)
    plain = (m2 == 0) | ~torch.isfinite(m2)
    a = torch.where(plain0, s0, torch.ldexp(s0, 2 * (e0 - top)))
    b2 = torch.where(plain, m2, torch.ldexp(m2, 2 * (e - top)))
    acc.copy_(torch.stack((a + b2, top)))


_SQUARE_SPLIT, _SQUARE_SHIFT = 2.0**60, 66.0
_SQUARE_SHRINK = 2.0 ** -_SQUARE_SHIFT
_SQUARE_TINY, _SQUARE_GROW_SHIFT = 2.0**-60, 100.0
_SQUARE_GROW = 2.0**_SQUARE_GROW_SHIFT


def _norm_of_squares(s: float, e: float) -> float:
    """The norm `_add_square`'s `[s, e]` stands for, `sqrt(s) * 2**e`, read on the host in float64."""
    root = math.sqrt(s)
    if root == 0 or not math.isfinite(root) or not math.isfinite(e):
        return root
    try:
        return math.ldexp(root, int(e))
    except OverflowError:
        return math.inf


def _foreach_norm(
    tensors: list[torch.Tensor], dtype: torch.dtype | None
) -> tuple[torch.Tensor, ...] | list[torch.Tensor]:
    foreach = getattr(torch, "_foreach_norm", None)
    if foreach is not None:
        try:
            return foreach(tensors, 2, dtype=dtype)
        except (RuntimeError, TypeError):
            pass
    return [torch.linalg.vector_norm(t, 2, dtype=dtype) for t in tensors]


def _copy_rows(target: torch.Tensor, index: torch.Tensor, source: torch.Tensor, put: bool) -> None:
    """`target[index] = source` along the first dimension, for positions that are each named once. With `put` (a
    session whose device is Apple MPS, `Session._rows_by_put`, decided once at `init`) by `index_put_`, else by
    `index_copy_`. PyTorch 2.6.0 has no MPS kernel for `index_copy_` (`native_functions.yaml` at v2.6.0 line 3102
    dispatches `index_copy.out` to CPU and CUDA only; v2.15.0 adds `index_copy_out_mps`), while `_index_put_impl_`
    has one at both tags. The CPU and CUDA paths keep `index_copy_`, the operation `examples/gpu_check.py` ran."""
    if put:
        target.index_put_((index,), source)
    else:
        target.index_copy_(0, index, source)
