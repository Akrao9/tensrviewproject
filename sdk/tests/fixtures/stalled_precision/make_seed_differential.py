"""Writes `seed_differential.json`: for 900 generated lists of one rank's records with stalls and rows whose
`extra_json` could not be read, what the stall rule as it was before the 16-bit class raised at every prefix. The file
is frozen as written, with the stall rule as it was in the commit that added the two kind names, before the 16-bit class
(its `evidence.py`, given as the argument). Run from the repo root:

    PYTHONPATH=sdk/src python sdk/tests/fixtures/stalled_precision/make_seed_differential.py OLD_EVIDENCE_PY

where OLD_EVIDENCE_PY is that version of `sdk/src/tensorquill/evidence.py`, saved to a file.

The lists are made here (`make_lists`, from a fixed seed) and made again by `test_stalled_precision.py`, which reads
this file and holds the rule now against it: at every prefix, every parameter the earlier rule raised is in the
incident (at the same onset) or under `below_precision`, and then only when the list made it 16-bit and held by an
optimizer that stepped or of ownership not recorded; and nothing else is in either. For each list the file holds the
`digest` of its records (so a changed generator is caught) and `raised`: `[prefix, onset step, parameter]` for each
parameter, the length of the first prefix whose incident names it. The earlier rule lists every parameter in its
onsets here (three parameters, well under its caps), and a parameter has one onset a run.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRITTEN_WITH = "the stall rule as it was in the commit that added the two kind names, before the 16-bit class"
LISTS = 900
NAMES = ("a", "b", "c")


def make_lists(count: int = LISTS) -> list[dict]:
    """`count` lists, each `{"records", "unread", "sixteen_held"}`: the records (a weight check on every step but the
    first of each attempt), the steps whose rows are stored with `extra_json` unreadable, and the parameters the list
    holds as 16-bit and by an optimizer that stepped, or of ownership not recorded or not established."""
    rng = random.Random(20261201)
    out = []
    for _ in range(count):
        kind = rng.choice(["float32", "bfloat16", "mixed"])
        sixteen = {"float32": set(), "bfloat16": set(NAMES), "mixed": set(rng.sample(NAMES, rng.choice([1, 2])))}[kind]
        owned = rng.choice(["none", "held", "unheld", "unknown"])
        unheld = set(rng.sample(NAMES, rng.choice([1, 2]))) if owned == "unheld" else set()
        dtypes = ({"float32": 3} if kind == "float32" else {"bfloat16": 3} if kind == "bfloat16"
                  else {"bfloat16": len(sixteen), "float32": 3 - len(sixteen)})
        length = rng.randrange(8, 48)
        resume = rng.randrange(4, length) if rng.random() < 0.25 else None
        p_unread = rng.choice([0.0, 0.2, 0.5, 0.9, 1.0])
        p_break = rng.choice([0.05, 0.15, 0.35])
        moving = {name: False for name in NAMES}
        records, unread = [], []
        for step in range(length):
            attempt = 2 if resume is not None and step >= resume else 1
            record = {"schema_version": 1, "run_id": "seeddiff", "rank": 0, "attempt": attempt, "step": step,
                      "ts": float(step), "grad_norms": {name: 1.0 for name in NAMES}, "grad_norm": 3 ** 0.5,
                      "weight_dtypes": dict(dtypes)}
            if owned in ("held", "unheld"):
                record["optimizer_ownership"] = {"state": "known", "unheld": sorted(unheld), "unheld_count": len(unheld)}
            elif owned == "unknown":
                record["optimizer_ownership"] = {"state": "unknown", "reason": "not established for this optimizer"}
            if step and step != resume:
                for name in NAMES:
                    moving[name] = rng.random() < p_break
                unchanged = [name for name in NAMES if not moving[name]]
                record["weights_unchanged"] = unchanged
                if kind == "mixed":
                    record["weights_unchanged_16bit"] = [name for name in unchanged if name in sixteen]
            if rng.random() < p_unread:
                unread.append(step)
            records.append(record)
        out.append({"records": records, "unread": unread,
                    "sixteen_held": sorted(name for name in sixteen if name not in unheld)})
    return out


def unreadable(record: dict) -> dict:
    """`record` as the store's reader gives back a row whose `extra_json` does not parse."""
    from tensorquill import flight

    row = flight.record_to_row(dict(record))
    row["extra_json"] = "{bad json"
    return flight.row_to_record(row)


def as_stored(made: dict) -> list[dict]:
    unread = set(made["unread"])
    return [unreadable(r) if r["step"] in unread else dict(r) for r in made["records"]]


def digest(made: dict) -> str:
    return hashlib.sha256(json.dumps(made, sort_keys=True).encode()).hexdigest()[:16]


def _seed_evidence(path: str):
    """The old `evidence.py` at `path`, loaded beside the package this checkout holds."""
    source = Path(path).read_text(encoding="utf-8")
    import tensorquill  # noqa: F401  the package its relative imports resolve in

    spec = importlib.util.spec_from_loader("tensorquill._seed_evidence", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "tensorquill"
    sys.modules[spec.name] = module
    exec(compile(source, "seed evidence.py", "exec"), module.__dict__)
    return module


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_seed_differential.py OLD_EVIDENCE_PY")
    seed = _seed_evidence(sys.argv[1])
    lists = []
    for made in make_lists():
        records = as_stored(made)
        first: dict[str, list] = {}
        for end in range(1, len(records) + 1):
            found = seed.detect_stalled_weights(records[:end])
            for onset in (found or {}).get("onsets", ()):
                for name in onset["parameters"]:
                    first.setdefault(name, [end, onset["step"], name])
        lists.append({"digest": digest(made), "raised": sorted(first.values())})
    (HERE / "seed_differential.json").write_text(json.dumps({"written_with": WRITTEN_WITH, "lists": lists}, indent=0)
                                                + "\n", encoding="utf-8")
    print("seed_differential.json", len(lists), sum(len(entry["raised"]) for entry in lists))


if __name__ == "__main__":
    main()
