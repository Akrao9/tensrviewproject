"""Resume configuration: the training settings a checkpoint was saved with, and the ones in force after it is loaded
(`resume_config_mismatch`, `resume_config_checks.py`).

Opt-in: `Session.checkpoint(..., path=..., resume_config=...)` and `Session.checkpoint_files(..., resume_config=...)`.
Nothing here runs, and no file is written or read, unless `resume_config=` is given.

- **The snapshot** (`training_config`, `as_snapshot`) holds only the fields of `FIELDS`, each of one type: a known
  name (from a fixed alias table, or a class's own name read from a live object), a finite number, a whole number
  or a bool. Anything else given for a field is refused by name (`refused`) and never turned into text; a key that
  is not a field is dropped and only counted (`dropped`), so no path, token, user name, logging destination or trial
  ID can enter a snapshot. A field not given is absent, never zero or false. Each field keeps where it came from
  (`sources`): given, derived, read from a live optimizer, scheduler or model, or from a `Trainer`'s arguments.
- **Learning rate**: the configured (peak) rate, `initial_lr` of each parameter group as a torch scheduler leaves it,
  else the scheduler's `base_lrs`, else the group's `lr` when no scheduler is given. The scheduled, instantaneous
  rate is `resume_lr_change`'s and is never read here; nor is a scheduler's position (`last_epoch`), which is
  `resume_incomplete`'s, nor the data position, which is `resume_data_mismatch`'s.
- **Batch units**: `micro_batch_size` is samples a device takes in one microbatch, `process_batch_size` samples a
  process takes (a `Trainer` under `DataParallel` multiplies by its GPUs), `grad_accum` microbatches an optimizer step,
  `data_parallel_size` ranks. `global_batch_size`, samples an optimizer step over all data-parallel ranks, is derived
  on each side from that side's own topology (process or micro batch, accumulation, data-parallel size), so batch
  sizes are never compared across two topologies' units.
- **Effective, not requested**: `torch.optim.Optimizer.load_state_dict` restores every group's hyperparameters, so a
  snapshot read from the live optimizer after a load holds the checkpoint's rate whatever the script asked for. What
  the script asked for may be given as `requested=`; a requested value the effective one does not match is listed
  under `overridden` and is not a difference with the checkpoint (Megatron-LM's `check_checkpoint_args` likewise
  prefers the saved effective setting over a stale argument).
- **The sidecar** (`write_sidecar`, `read_sidecar`): a JSON file TensorQuill owns, `tensorquill-config.rank<N>.json`
  inside a checkpoint folder or `<file>.tensorquill-config.rank<N>.json` beside a checkpoint file, written whole
  (a temporary file, then a rename) at a save. It names the checkpoint by a random ID, the save's last step, attempt,
  rank and world size, and holds the snapshot. A load reads its own rank's sidecar, else the lowest rank's (an
  elastic restart with more ranks than were saved); at most `SIDECAR_MOST_BYTES` of strict JSON, checked field by
  field. Nothing of the framework's checkpoint is opened or changed, and no pickle is ever read.
- **The comparison** (`compare`) is over the fields both sides hold: a field one side lacks is listed
  (`only_saved`, `only_current`), never compared with a default. Lists of per-group values are equal when every
  group is. Declared changes (`allowed`) are listed with both values and are not differences.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import os
import re
import secrets
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

CONFIG_VERSION = 1
SIDECAR_STEM = "tensorquill-config.rank"
SIDECAR_MOST_BYTES = 1 << 16
GROUPS_KEPT = 16
DIFFERENCES_LISTED = 16

FIELDS: dict[str, tuple[str, str, str]] = {
    "optimizer": ("name", "", "optimizer"),
    "learning_rate": ("floats", "configured peak learning rate of each parameter group, not the scheduled value",
                      "optimizer"),
    "weight_decay": ("floats", "", "optimizer"),
    "betas": ("pair", "", "optimizer"),
    "eps": ("floats", "", "optimizer"),
    "momentum": ("floats", "", "optimizer"),
    "nesterov": ("bool", "", "optimizer"),
    "scheduler": ("name", "", "scheduler"),
    "warmup_steps": ("int", "optimizer steps", "scheduler"),
    "total_steps": ("int", "optimizer steps", "scheduler"),
    "max_grad_norm": ("float", "", "clipping"),
    "grad_accum": ("int", "microbatches an optimizer step", "batch"),
    "micro_batch_size": ("int", "samples a device takes in one microbatch", "batch"),
    "process_batch_size": ("int", "samples a process takes in one microbatch", "batch"),
    "data_parallel_size": ("int", "data-parallel ranks", "topology"),
    "global_batch_size": ("int", "samples an optimizer step, over all data-parallel ranks", "batch"),
    "tensor_parallel_size": ("int", "ranks", "topology"),
    "pipeline_parallel_size": ("int", "ranks", "topology"),
    "precision": ("name", "", "precision"),
    "param_dtype": ("name", "", "precision"),
    "seq_length": ("int", "tokens", "sequence"),
    "packing": ("bool", "", "sequence"),
}
_ORDER = {name: i for i, name in enumerate(FIELDS)}
SOURCES = ("given", "derived", "optimizer", "optimizer.initial_lr", "optimizer.lr", "scheduler", "scheduler.base_lrs",
           "model", "trainer")

OPTIMIZER_NAMES: dict[str, str] = {
    **{name: "adamw" for name in ("adamw", "adamw_torch", "adamw_torch_fused", "adamw_hf", "adamw_apex_fused",
                                  "adamw_torch_xla", "adamw_torch_npu_fused", "adamw_torch_4bit", "fusedadamw")},
    **{name: "adamw_8bit" for name in ("adamw_8bit", "adamw8bit", "adamw_bnb_8bit")},
    **{name: "adamw_8bit_paged" for name in ("paged_adamw_8bit", "pagedadamw8bit")},
    **{name: "adamw_paged" for name in ("paged_adamw", "paged_adamw_32bit", "pagedadamw", "pagedadamw32bit")},
    **{name: "lion" for name in ("lion", "lion_32bit", "lion_8bit")},
    **{name: name for name in ("adam", "sgd", "adafactor", "adagrad", "adadelta", "adamax", "nadam", "radam",
                               "rmsprop", "rprop", "lbfgs", "asgd", "sparseadam", "lamb", "muon", "lomo", "adalomo",
                               "galore_adamw", "schedule_free_adamw", "schedule_free_sgd", "apollo_adamw")},
}
SCHEDULER_NAMES: frozenset[str] = frozenset({
    "linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup", "inverse_sqrt",
    "reduce_lr_on_plateau", "cosine_with_min_lr", "cosine_warmup_with_min_lr", "warmup_stable_decay",
    "lambda_lr", "multiplicative_lr", "step_lr", "multi_step_lr", "constant_lr", "linear_lr", "exponential_lr",
    "sequential_lr", "polynomial_lr", "cosine_annealing_lr", "chained_scheduler", "cyclic_lr", "one_cycle_lr",
    "cosine_annealing_warm_restarts",
})
PRECISION_NAMES: dict[str, str] = {
    **{name: "fp32" for name in ("fp32", "32", "32-true", "32_true", "float32", "no", "none", "full")},
    **{name: "bf16_mixed" for name in ("bf16", "bf16-mixed", "bf16_mixed", "amp_bf16")},
    **{name: "fp16_mixed" for name in ("fp16", "16", "16-mixed", "16_mixed", "fp16-mixed", "fp16_mixed", "amp",
                                       "amp_fp16")},
    **{name: "bf16_true" for name in ("bf16-true", "bf16_true")},
    **{name: "fp16_true" for name in ("16-true", "16_true", "fp16-true", "fp16_true")},
    **{name: "fp8_mixed" for name in ("fp8", "fp8_mixed", "transformer-engine")},
}
DTYPE_NAMES: dict[str, str] = {
    **{name: "float32" for name in ("float32", "torch.float32", "fp32", "float")},
    **{name: "bfloat16" for name in ("bfloat16", "torch.bfloat16", "bf16")},
    **{name: "float16" for name in ("float16", "torch.float16", "fp16", "half")},
    **{name: "float64" for name in ("float64", "torch.float64", "double")},
}
_NAMES = {"optimizer": OPTIMIZER_NAMES, "precision": PRECISION_NAMES, "param_dtype": DTYPE_NAMES}
_CLASS_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
_ID = re.compile(r"[0-9a-f]{16}")
_ATTEMPT_MOST = 64
_GROUP_FIELDS = ("learning_rate", "weight_decay", "betas", "eps", "momentum", "nesterov")
_GROUP_KEYS = {"weight_decay": "weight_decay", "betas": "betas", "eps": "eps", "momentum": "momentum",
               "nesterov": "nesterov"}


def _known_name(field: str, value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > 64:
        return None
    key = value.strip().lower()
    if field == "scheduler":
        key = key.replace("-", "_")
        return key if key in SCHEDULER_NAMES else None
    return _NAMES[field].get(key)


def _class_token(name: str) -> str | None:
    token = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).lower()
    return token if _CLASS_NAME.fullmatch(token) else None


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or isinstance(value, float):
        return None
    try:
        number = operator.index(value)
    except TypeError:
        return None
    return number if 0 <= number < 1 << 53 else None


def _one(kind: str, field: str, value: Any) -> Any:
    if kind == "name":
        return _known_name(field, value)
    if kind == "float":
        return _float(value)
    if kind == "int":
        return _int(value)
    if kind == "bool":
        return value if isinstance(value, bool) else None
    if kind == "pair":
        if isinstance(value, (list, tuple)) and len(value) == 2:
            pair = [_float(v) for v in value]
            return pair if all(v is not None for v in pair) else None
        return None
    return _float(value)


def _value(field: str, value: Any, *, live_name: bool = False) -> Any:
    """`value` as `field` holds it, or None when it is not of the field's type. `live_name`: a class's own name,
    read from a live object, which may be a name the alias table does not know."""
    kind = FIELDS[field][0]
    if kind == "name":
        if live_name and isinstance(value, str):
            token = _class_token(value) or ""
            return _known_name(field, value) or _known_name(field, token) or _known_name(
                field, token.replace("_", "")) or (token or None)
        return _known_name(field, value)
    per_group = field in _GROUP_FIELDS and isinstance(value, (list, tuple)) and (
        kind != "pair" or (len(value) > 0 and all(isinstance(v, (list, tuple)) for v in value)))
    if per_group:
        if not value or len(value) > GROUPS_KEPT:
            return None
        each = [_one(kind, field, v) for v in value]
        if any(v is None for v in each):
            return None
        return each[0] if all(_same(v, each[0]) for v in each) else each
    return _one(kind, field, value)


def _derive(fields: dict[str, Any], sources: dict[str, str]) -> None:
    if "global_batch_size" in fields:
        return
    batch = fields.get("process_batch_size", fields.get("micro_batch_size"))
    accum, ranks = fields.get("grad_accum"), fields.get("data_parallel_size")
    if batch is not None and accum is not None and ranks is not None:
        fields["global_batch_size"] = batch * accum * ranks
        sources["global_batch_size"] = "derived"


def _optimizer_object(optimizer: Any) -> Any:
    for _ in range(3):
        inner = getattr(optimizer, "optimizer", None)
        if inner is None or inner is optimizer or not hasattr(inner, "param_groups"):
            break
        optimizer = inner
    return optimizer


def _read_optimizer(optimizer: Any, scheduler: Any, fields: dict[str, Any], sources: dict[str, str],
                    refused: list[str]) -> None:
    optimizer = _optimizer_object(optimizer)
    name = _value("optimizer", type(optimizer).__name__, live_name=True)
    if name is not None:
        fields["optimizer"], sources["optimizer"] = name, "optimizer"
    groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, list) or not groups or not all(isinstance(g, Mapping) for g in groups):
        return
    if all("initial_lr" in g for g in groups):
        rates, source = [g["initial_lr"] for g in groups], "optimizer.initial_lr"
    elif scheduler is not None and isinstance(getattr(scheduler, "base_lrs", None), list):
        rates, source = list(scheduler.base_lrs), "scheduler.base_lrs"
    else:
        rates, source = [g.get("lr") for g in groups], "optimizer.lr"
    found = _value("learning_rate", rates)
    if found is not None:
        fields["learning_rate"], sources["learning_rate"] = found, source
    elif any(r is not None for r in rates):
        refused.append("learning_rate")
    for field, key in _GROUP_KEYS.items():
        values = [g.get(key) for g in groups]
        if all(v is None for v in values):
            continue
        found = _value(field, values)
        if found is not None:
            fields[field], sources[field] = found, "optimizer"
        else:
            refused.append(field)


def _read_scheduler(scheduler: Any, fields: dict[str, Any], sources: dict[str, str]) -> None:
    name = _value("scheduler", type(scheduler).__name__, live_name=True)
    if name is not None:
        fields["scheduler"], sources["scheduler"] = name, "scheduler"
    for attribute in ("total_steps", "T_max", "total_iters"):
        steps = _int(getattr(scheduler, attribute, None))
        if steps is not None:
            fields["total_steps"], sources["total_steps"] = steps, "scheduler"
            break


def _read_model(model: Any, fields: dict[str, Any], sources: dict[str, str]) -> None:
    try:
        parameters = model.parameters()
        for parameter in parameters:
            if getattr(parameter, "is_floating_point", lambda: False)():
                name = _value("param_dtype", str(parameter.dtype))
                if name is not None:
                    fields["param_dtype"], sources["param_dtype"] = name, "model"
                return
    except Exception:  # noqa: BLE001
        return


def _snapshot(fields: dict[str, Any], sources: dict[str, str], refused: Iterable[str], dropped: int,
              overridden: list[dict[str, Any]] | None = None, defaults: Iterable[str] = ()) -> dict[str, Any]:
    order = sorted(fields, key=_ORDER.__getitem__)
    out: dict[str, Any] = {"v": CONFIG_VERSION, "fields": {k: fields[k] for k in order},
                           "sources": {k: sources.get(k, "given") for k in order}}
    refused = sorted(set(refused) - set(fields), key=_ORDER.__getitem__)
    if refused:
        out["refused"] = refused
    if dropped:
        out["dropped"] = int(dropped)
    if overridden:
        out["overridden"] = overridden
    defaults = sorted(set(defaults) & set(fields), key=_ORDER.__getitem__)
    if defaults:
        out["defaults"] = defaults
    return out


def build_config(optimizer: Any, scheduler: Any, model: Any, requested: Mapping[str, Any] | None,
                 settings: Mapping[str, Any]) -> dict[str, Any]:
    """`training_config` with the settings given as one mapping, so that a setting named `optimizer` or
    `scheduler` (a name) can be given beside the live objects."""
    fields: dict[str, Any] = {}
    sources: dict[str, str] = {}
    refused: list[str] = []
    if optimizer is not None:
        _read_optimizer(optimizer, scheduler, fields, sources, refused)
    if scheduler is not None:
        _read_scheduler(scheduler, fields, sources)
    if model is not None:
        _read_model(model, fields, sources)
    dropped = 0
    for key, value in settings.items():
        if key not in FIELDS:
            dropped += 1
            continue
        found = _value(key, value)
        if found is None:
            refused.append(key)
            fields.pop(key, None)
            sources.pop(key, None)
        else:
            fields[key], sources[key] = found, "given"
    _derive(fields, sources)
    overridden = []
    for key, value in (requested or {}).items():
        if key in FIELDS and key in fields:
            asked = _value(key, value)
            if asked is not None and not _same(asked, fields[key]):
                overridden.append({"field": key, "requested": asked, "effective": fields[key]})
    return _snapshot(fields, sources, refused, dropped, overridden)


def training_config(optimizer: Any = None, scheduler: Any = None, model: Any = None, *,
                    requested: Mapping[str, Any] | None = None, **settings: Any) -> dict[str, Any]:
    """A configuration snapshot for `resume_config=`: the fields of `FIELDS` read from a live `optimizer`
    (an Accelerate or Lightning wrapper is looked through), `scheduler` and `model` (the dtype of its first floating
    parameter), and `settings` given by name, which win over what was read; an `optimizer` or `scheduler` given as
    text is a setting. Call it after the checkpoint is loaded, so that it reads what training will use. `requested`:
    what the script asked for, by field; a requested value the effective one does not match is listed under
    `overridden`. Reads attributes only: no tensor value, no device."""
    given = dict(settings)
    if isinstance(optimizer, str):
        given["optimizer"], optimizer = optimizer, None
    if isinstance(scheduler, str):
        given["scheduler"], scheduler = scheduler, None
    return build_config(optimizer, scheduler, model, requested, given)


def as_snapshot(given: Any) -> dict[str, Any]:
    """`resume_config=` as a snapshot: one `training_config` made (checked again field by field, its sources kept
    where they are known words), or a mapping of settings by field name. Anything else gives an empty snapshot."""
    if isinstance(given, Mapping) and given.get("v") == CONFIG_VERSION and isinstance(given.get("fields"), Mapping):
        fields: dict[str, Any] = {}
        sources: dict[str, str] = {}
        refused = [k for k in given.get("refused") or () if isinstance(k, str) and k in FIELDS]
        named = given.get("sources") if isinstance(given.get("sources"), Mapping) else {}
        for key, value in given["fields"].items():
            if key not in FIELDS:
                continue
            found = _value(key, value, live_name=named.get(key) in ("optimizer", "scheduler"))
            if found is None:
                refused.append(key)
                continue
            fields[key] = found
            source = named.get(key)
            sources[key] = source if source in SOURCES else "given"
        overridden = [o for o in given.get("overridden") or () if isinstance(o, Mapping) and o.get("field") in fields
                      and _value(o["field"], o.get("requested")) is not None]
        overridden = [{"field": o["field"], "requested": _value(o["field"], o["requested"]),
                       "effective": fields[o["field"]]} for o in overridden]
        dropped = _int(given.get("dropped")) or 0
        defaults = [k for k in given.get("defaults") or () if isinstance(k, str) and k in FIELDS]
        return _snapshot(fields, sources, refused, dropped, overridden, defaults)
    if isinstance(given, Mapping):
        named = {k: v for k, v in given.items() if isinstance(k, str)}
        snap = build_config(None, None, None, None, named)
        extra = len(given) - len(named)
        if extra:
            snap["dropped"] = snap.get("dropped", 0) + extra
        return snap
    return _snapshot({}, {}, (), 0)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def digest(fields: Mapping[str, Any]) -> str:
    """The first 16 hex digits of the SHA-256 of the fields as canonical JSON."""
    text = json.dumps(dict(fields), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def checked_fields(fields: Any) -> dict[str, Any] | None:
    """`fields` of a snapshot read from a record or a sidecar, each checked against `FIELDS`; None when any is not
    a field or not of its field's type."""
    if not isinstance(fields, Mapping):
        return None
    out: dict[str, Any] = {}
    for key, value in fields.items():
        if key not in FIELDS:
            return None
        found = _value(key, value, live_name=True)
        if found is None:
            return None
        out[key] = found
    return out


def compare(saved: Mapping[str, Any], current: Mapping[str, Any], allowed: Iterable[Any] = ()) -> dict[str, Any]:
    """The differences between two snapshots' fields, over the fields both hold, in `FIELDS` order; each
    `{"field", "group", "saved", "current"}` and the field's `unit` where it has one. `allowed` fields that differ
    are listed under `allowed` instead. `effective_batch` is `unchanged` or `changed` when both sides give a
    global batch, else `unknown`."""
    both = sorted(set(saved) & set(current), key=_ORDER.__getitem__)
    allow = {a for a in allowed if isinstance(a, str)} & set(FIELDS)
    found, accepted = [], []
    for field in both:
        if _same(saved[field], current[field]):
            continue
        _, unit, group = FIELDS[field]
        entry = {"field": field, "group": group, "saved": saved[field], "current": current[field],
                 **({"unit": unit} if unit else {})}
        (accepted if field in allow else found).append(entry)
    g_saved, g_current = saved.get("global_batch_size"), current.get("global_batch_size")
    effective = "unknown" if g_saved is None or g_current is None else (
        "unchanged" if g_saved == g_current else "changed")
    return {
        "fields_compared": len(both),
        "differences": found[:DIFFERENCES_LISTED],
        "differences_count": len(found),
        "allowed": accepted,
        "only_saved": sorted(set(saved) - set(current), key=_ORDER.__getitem__),
        "only_current": sorted(set(current) - set(saved), key=_ORDER.__getitem__),
        "effective_batch": effective,
    }


def sidecar_path(target: str | os.PathLike[str], rank: int) -> Path:
    """The sidecar of `rank` for a checkpoint folder (inside it) or file (beside it)."""
    target = Path(target)
    name = f"{SIDECAR_STEM}{int(rank)}.json"
    return target / name if target.is_dir() else target.with_name(f"{target.name}.{name}")


def _attempt(value: Any) -> Any:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, str) and 0 < len(value) <= _ATTEMPT_MOST):
        return value
    return None


def write_sidecar(target: str | os.PathLike[str], snapshot: Mapping[str, Any], *, rank: int, world_size: Any,
                  attempt: Any, after_step: int | None) -> dict[str, Any]:
    """Write `snapshot` as the sidecar of `rank` for the checkpoint at `target`, whole or not at all, and give the
    save's entry: `{"v", "id", "digest", "fields", "sidecar"}`, `sidecar` being `written` or `failed` (no path and
    no error text kept)."""
    fields = dict(snapshot.get("fields") or {})
    ident = secrets.token_hex(8)
    entry: dict[str, Any] = {"v": CONFIG_VERSION, "id": ident, "digest": digest(fields), "fields": len(fields)}
    body = {"tensorquill_config": CONFIG_VERSION, "id": ident, "rank": int(rank), "world_size": _int(world_size),
            "attempt": _attempt(attempt), "after_step": _int(after_step), "fields": fields,
            "sources": dict(snapshot.get("sources") or {})}
    for key in ("refused", "overridden", "defaults"):
        if snapshot.get(key):
            body[key] = snapshot[key]
    path = sidecar_path(target, rank)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(body, sort_keys=True, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    except Exception:  # noqa: BLE001
        try:
            temporary.unlink()
        except OSError:
            pass
        entry["sidecar"] = "failed"
        return entry
    entry["sidecar"] = "written"
    return entry


def _candidates(target: Path, rank: int) -> list[tuple[int, Path]]:
    own = sidecar_path(target, rank)
    if own.is_file():
        return [(int(rank), own)]
    folder, prefix = (target, SIDECAR_STEM) if target.is_dir() else (target.parent, f"{target.name}.{SIDECAR_STEM}")
    found = []
    try:
        for entry in folder.iterdir():
            name = entry.name
            if name.startswith(prefix) and name.endswith(".json"):
                number = name[len(prefix):-len(".json")]
                if number.isdigit() and len(number) < 8:
                    found.append((int(number), entry))
    except OSError:
        return []
    return sorted(found)[:1]


def _reject(_: str) -> Any:
    raise ValueError


def read_sidecar(target: str | os.PathLike[str], *, rank: int) -> tuple[dict[str, Any] | None, str | None]:
    """The sidecar for the checkpoint at `target` (its own rank's, else the lowest rank's), checked, or None and why:
    `no_sidecar`, `too_large`, `unreadable`, `corrupt` (not strict JSON, or a field not of its type) or `version`."""
    try:
        found = _candidates(Path(target), rank)
    except Exception:  # noqa: BLE001
        return None, "unreadable"
    if not found:
        return None, "no_sidecar"
    _, path = found[0]
    try:
        if path.stat().st_size > SIDECAR_MOST_BYTES:
            return None, "too_large"
        raw = path.read_bytes()[: SIDECAR_MOST_BYTES + 1]
    except OSError:
        return None, "unreadable"
    if len(raw) > SIDECAR_MOST_BYTES:
        return None, "too_large"
    try:
        body = json.loads(raw.decode("utf-8"), parse_constant=_reject)
    except Exception:  # noqa: BLE001
        return None, "corrupt"
    if not isinstance(body, dict):
        return None, "corrupt"
    if body.get("tensorquill_config") != CONFIG_VERSION:
        return None, "version"
    ident = body.get("id")
    fields = checked_fields(body.get("fields"))
    if not isinstance(ident, str) or not _ID.fullmatch(ident) or fields is None:
        return None, "corrupt"
    named = body.get("sources") if isinstance(body.get("sources"), Mapping) else {}
    out = {"id": ident, "rank": _int(body.get("rank")), "world_size": _int(body.get("world_size")),
           "attempt": _attempt(body.get("attempt")), "after_step": _int(body.get("after_step")), "fields": fields,
           "sources": {k: named[k] if named.get(k) in SOURCES else "given" for k in fields}}
    return out, None


def save_entry(snapshot: Mapping[str, Any], target: Any, *, rank: int, world_size: Any, attempt: Any,
               after_step: int | None) -> dict[str, Any]:
    """The save manifest's `resume_config`: the sidecar written beside `target`, or `sidecar: "no_path"` without one."""
    if target is None:
        fields = dict(snapshot.get("fields") or {})
        return {"v": CONFIG_VERSION, "digest": digest(fields), "fields": len(fields), "sidecar": "no_path"}
    return write_sidecar(target, snapshot, rank=rank, world_size=world_size, attempt=attempt, after_step=after_step)


def load_entry(snapshot: Mapping[str, Any], target: Any, *, rank: int, allowed: Iterable[Any] = ()) -> dict[str, Any]:
    """The load manifest's `resume_config`: the checkpoint's saved snapshot and the current one, for the judge to
    compare (`state: "read"`), or `state: "unavailable"` with `why` and the current snapshot."""
    current = {"current": dict(snapshot.get("fields") or {}), "current_sources": dict(snapshot.get("sources") or {})}
    for key in ("refused", "overridden", "defaults", "dropped"):
        if snapshot.get(key):
            current[key] = snapshot[key]
    allow = sorted({a for a in allowed if isinstance(a, str)} & set(FIELDS), key=_ORDER.__getitem__)
    if allow:
        current["allowed"] = allow
    if target is None:
        return {"v": CONFIG_VERSION, "state": "unavailable", "why": "no_path", **current}
    body, why = read_sidecar(target, rank=rank)
    if body is None:
        return {"v": CONFIG_VERSION, "state": "unavailable", "why": why, **current}
    checkpoint = {k: body[k] for k in ("id", "after_step", "attempt", "rank", "world_size") if body.get(k) is not None}
    return {"v": CONFIG_VERSION, "state": "read", "checkpoint": checkpoint, "saved": body["fields"],
            "saved_sources": body["sources"], **current}
