"""F3 of the folder route's contract (lane FR-1): the Rust converter's rows against today's sender's.

    .venv/bin/python -I experiments/folder-route/converter_f3.py --out DIR RECORDS.jsonl [RECORDS.jsonl ...]
    .venv/bin/python -I experiments/folder-route/converter_f3.py --out DIR --generate 20000 --seed 1

For each records file:

1. The sender's path, as FlightSender reads a file: flight.read_lines from the offset, 50 lines and
   4 MiB a batch (flight.BATCH_STEPS, BATCH_BYTES), flight.parse_lines, then flight.rows_to_send against
   flight.flight_schema(). Its batches go to an Arrow IPC file in DIR, its counts beside it.
2. The converter, in the same batches: the ignored test f3_convert_a_records_file of
   server/tests/lane_fr1_convert_test.rs, in a release build, which writes its batches to a second IPC
   file and compares them with the sender's itself (the schema field by field, then each row).
3. Here, independently of the Rust comparison, with Python's json: every row of the two files, each
   value with its type (json.dumps of make_cases.encode_row, so 1 is not 1.0 and -0.0 is not 0.0), the
   JSON text columns read as JSON values with each object's key order (section 2.4, Q2 (a)); and the
   counts (lines, rows, lines skipped, lines left out, the moved keys). It also says how many text
   column values are byte for byte Python's, which section 2.4 does not ask for. Then batch by batch: each
   batch's lines, end offset, rows, lines skipped and left out, the lines left out by their place in the
   file and the field named (the sender's refused, as _say_skipped places them), the training steps and
   the moved keys. A file is named by its path below the folder holding every records file given.

--generate N writes a records file of N lines first (to DIR, seeded): steps shaped as the captures'
records with random values, and lines made to hit the converter's rules (values past a column, text
Arrow cannot hold, number text, duplicate keys, UTF-16, lines that are not JSON or not of the run).

Needs pyarrow and cargo (run from the repository; CARGO_BUILD_JOBS and the like are passed through).
Writes only under DIR (and cargo under server/target), and reads the records files only. Not run by CI: the recorded captures are not in
the repository, and pyarrow is not in the plain jobs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdk" / "src"))

from tensorquill import flight  # noqa: E402

TEXT_COLUMNS = ("extra_json", "data_json", "checkpoint_json", "system_json", "probe_json")


def _make_cases():
    spec = importlib.util.spec_from_file_location("folder_route_make_cases",
                                                  ROOT / "sdk" / "tests" / "fixtures" / "folder_route" / "make_cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAKE = _make_cases()


def run_id_of(path: Path) -> str:
    with open(path, "rb") as file:
        for line in file:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and isinstance(record.get("run_id"), str):
                return record["run_id"]
    raise SystemExit(f"{path}: no line names its run")


def sender(path: Path, run_id: str, out: Path) -> dict:
    """The sender's batches of the file, written to out, and its counts."""
    import pyarrow as pa

    schema = flight.flight_schema()
    offset, lines_read, skipped_total, left_out_total, rows = 0, 0, 0, 0, 0
    moved_all: list = []
    batches: list = []
    started = time.perf_counter()
    with pa.OSFile(str(out), "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        while True:
            lines, end = flight.read_lines(path, offset, flight.BATCH_STEPS, flight.BATCH_BYTES)
            if not lines:
                break
            places: list = []
            records, skipped = flight.parse_lines(lines, run_id, places)
            moved: list = []
            refused: list = []
            batch, steps, left_out = flight.rows_to_send(records, schema, moved, refused)
            writer.write_batch(batch)
            # As the sender names a line it leaves out (_say_skipped): its place among the lines read.
            batches.append({"lines": len(lines), "end": end, "rows": batch.num_rows, "skipped": skipped,
                            "left_out": left_out,
                            "left_out_lines": [[lines_read + places[index], field] for index, field, _ in refused],
                            "training_steps": steps, "moved": [[step, key] for step, key in moved]})
            offset, lines_read = end, lines_read + len(lines)
            skipped_total, left_out_total, rows = skipped_total + skipped, left_out_total + left_out, rows + batch.num_rows
            moved_all.extend([step, key] for step, key in moved)
    return {"lines": lines_read, "offset": offset, "rows": rows, "skipped": skipped_total, "left_out": left_out_total,
            "moved": moved_all, "batches": batches, "seconds": round(time.perf_counter() - started, 3)}


def rust(path: Path, run_id: str, out: Path, sender_ipc: Path) -> dict:
    env = dict(os.environ, FR1_RECORDS=str(path), FR1_RUN_ID=run_id, FR1_RUST_IPC=str(out),
               FR1_SENDER_IPC=str(sender_ipc))
    command = ["cargo", "test", "--release", "--manifest-path", str(ROOT / "server" / "Cargo.toml"), "--test",
               "lane_fr1_convert_test", "f3_convert_a_records_file", "--", "--ignored", "--exact", "--nocapture"]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    shown = [line for line in done.stdout.splitlines() if line.startswith("F3 rust")]
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).splitlines()[-40:])
        raise SystemExit(f"the Rust half failed on {path.name}:\n{tail}")
    counts = json.loads(out.with_suffix(".json").read_text())
    counts["rust_said"] = shown
    return counts


def as_values(row: dict) -> dict:
    """A row as cases.json writes it, with its JSON text columns read as values in their key order."""
    out = MAKE.encode_row(row)
    for column in TEXT_COLUMNS:
        if column in out:
            out[column] = json.loads(out[column], object_pairs_hook=lambda pairs: {"$object": [list(p) for p in pairs]})
    return out


def typed(value) -> str:
    return json.dumps(MAKE.encode(value) if not isinstance(value, dict) else value, sort_keys=False)


def compare(sender_ipc: Path, rust_ipc: Path) -> dict:
    import pyarrow as pa

    with pa.memory_map(str(sender_ipc)) as a, pa.memory_map(str(rust_ipc)) as b:
        theirs, ours = pa.ipc.open_file(a).read_all(), pa.ipc.open_file(b).read_all()
        same_schema = theirs.schema.equals(ours.schema, check_metadata=True)
        theirs, ours = theirs.to_pylist(), ours.to_pylist()
    differences, texts, texts_same_bytes = [], 0, 0
    for at, (t, o) in enumerate(zip(theirs, ours)):
        for column in TEXT_COLUMNS:
            if t.get(column) is not None or o.get(column) is not None:
                texts += 1
                texts_same_bytes += t.get(column) == o.get(column)
        tv, ov = as_values(t), as_values(o)
        if json.dumps(tv, sort_keys=True) != json.dumps(ov, sort_keys=True):
            keys = sorted(k for k in set(tv) | set(ov) if json.dumps(tv.get(k)) != json.dumps(ov.get(k)))
            differences.append({"row": at, "step": t.get("step"), "columns": keys,
                                "sender": {k: tv.get(k) for k in keys}, "converter": {k: ov.get(k) for k in keys}})
    if len(theirs) != len(ours):
        differences.append({"rows": [len(theirs), len(ours)]})
    return {"same_schema": same_schema, "rows_compared": min(len(theirs), len(ours)), "differences": len(differences),
            "first_differences": differences[:5], "text_values": texts, "text_values_byte_for_byte": texts_same_bytes}


# --- --generate: a records file made to hit the converter's rules ---------------------------------------------


def generated(path: Path, count: int, seed: int, run_id: str) -> None:
    rng = random.Random(seed)
    bs = chr(92)

    def f32() -> float:
        return struct.unpack("f", struct.pack("f", rng.uniform(-2, 2)))[0]

    def number():
        return rng.choice([rng.uniform(-1e3, 1e3), rng.random() * 10 ** rng.randint(-30, 30), rng.randint(-5, 5),
                           2 ** 53 + rng.randint(1, 9), 10 ** rng.randint(19, 40), 0.0, -0.0, "nan", "inf", "-inf",
                           True, None, "text", [1], 1e-7, 1e16, 2 ** 31, 2 ** 63])

    def name() -> str:
        return rng.choice(["model.layers.%d" % rng.randint(0, 40), "blocks.%d.attn" % rng.randint(0, 9), "router",
                           "caf" + chr(233), "x" + chr(0x1F600), "a b", "k" + str(rng.randint(0, 3))])

    def raw(value) -> str:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=rng.random() < 0.5, allow_nan=True)

    def step_record(step: int) -> dict:
        record = {"schema_version": 1, "run_id": run_id, "rank": 0, "attempt": 1764201600000, "step": step,
                  "ts": 1764201600.0 + step, "grad_norm": rng.choice([rng.random(), None, "nan"])}
        if rng.random() < 0.8:
            record["layers"] = {name(): {f: (rng.random() if rng.random() < 0.95 else number())
                                         for f in flight.LAYER_FIELDS if rng.random() < 0.97}
                                for _ in range(rng.randint(0, 12))}
        if rng.random() < 0.3:
            record["moe_stats"] = {name(): {"routed_tokens": rng.choice([rng.randint(0, 999), 16.0, 2 ** 63]),
                                            "entropy": rng.random(), "diversity": number(), "dead_experts": rng.randint(0, 4),
                                            "dead_frac": rng.random()} for _ in range(rng.randint(0, 3))}
            record["moe"] = {name(): [rng.choice([rng.randint(0, 99), 2 ** 63, 1.0]) for _ in range(4)]
                             for _ in range(rng.randint(0, 3))}
            record["moe_top_k"] = {name(): rng.choice([2, 3000000000, 2.0, None]) for _ in range(rng.randint(0, 2))}
        for key in ("scalars", "grad_norms", "weight_norms", "update_rms"):
            if rng.random() < 0.4:
                record[key] = {name(): number() for _ in range(rng.randint(0, 5))}
        if rng.random() < 0.2:
            record["probe"] = {"step": step, "histograms": {name(): {"lo": -1.0, "hi": rng.choice([1.0, "inf"]),
                                                                     "counts": [rng.randint(0, 9) for _ in range(4)],
                                                                     "nonfinite": rng.randint(0, 2)}
                                                            for _ in range(rng.randint(0, 3))},
                               "attention": {name(): {"heads": 2, "max_logit": [rng.random()],
                                                      "map": [[rng.choice([f32(), f32(), 0.1, "nan"]) for _ in range(3)]
                                                              for _ in range(2)]} for _ in range(rng.randint(0, 3))}}
        for key in ("lr", "replica_spread"):
            if rng.random() < 0.3:
                record[key] = [number() for _ in range(2)] if key == "lr" else {name(): [number()] for _ in range(2)}
        for key in ("data", "checkpoint", "system", "custom"):
            if rng.random() < 0.15:
                record[key] = {name(): number(), "z": [number(), {"b": number(), "a": 1}]}
        for key in ("clip_grad_norm", "weight_norm", "grad_scale", "data_wait", "step_time", "step_skipped",
                    "weights_unchanged"):
            if rng.random() < 0.2:
                record[key] = rng.choice([number(), [name()], False])
        return record

    with open(path, "wb") as out:
        for step in range(count):
            kind = rng.random()
            record = step_record(step)
            if kind < 0.85:
                line = raw(record).encode()
            elif kind < 0.88:
                line = raw({"schema_version": 2, "record": "scalars", "run_id": run_id, "rank": 0,
                            "attempt": 1764201600000, "step": step, "seq": rng.choice([step, -1, None]),
                            "scalars": {name(): number()}, "ts": None}).encode()
            elif kind < 0.9:
                record["step"] = rng.choice([-1, 1.0, 2 ** 63, None, "1"])
                line = raw(record).encode()
            elif kind < 0.92:
                record["schema_version"] = rng.choice([0, 2, 7, -1, "1", 2 ** 31])
                line = raw(record).encode()
            elif kind < 0.94:
                text = raw(record)
                line = text[: rng.randint(1, len(text) - 1)].encode()  # a torn record
            elif kind < 0.95:
                line = rng.choice([b"", b"   ", b"\r", b"[1,2]", b"null", b"\xff\xfe", b"\xef\xbb\xbf" + raw(record).encode()])
            elif kind < 0.96:
                line = raw(dict(record, run_id="another-run")).encode()
            elif kind < 0.97:
                line = raw(record).encode("utf-8")[:-1] + b',"x":"\xed\xa0\x80"}'
            elif kind < 0.98:
                text = raw(record)[:-1]
                line = (text + ',"esc":"' + bs + "ud800" + bs + "ud83d" + bs + "ude00" + bs + 'u00e9","ts":1,"ts":2,'
                        + '"n":[NaN,Infinity,-Infinity,1e400,-0,1E5,' + "9" * 30 + "]}").encode()
            elif kind < 0.99:
                line = raw(record).encode("utf-16-le")
            else:
                line = raw(record).encode() + b"\r"
            out.write(line + b"\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="a scratch folder for the IPC files and the report")
    parser.add_argument("--generate", type=int, default=0, help="write and compare a generated file of this many lines")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = list(args.records)
    if args.generate:
        path = args.out / f"generated-{args.seed}.rank0.jsonl"
        generated(path, args.generate, args.seed, "fr1-generated")
        files.append(path)
    report = {}
    # Each file is named by its path below the folder that holds every records file given (a generated
    # file by its name), so two files of one name in two folders are told apart.
    given = [path.resolve() for path in args.records]
    folder = Path(os.path.commonpath([path.parent for path in given])) if given else None
    for path in files:
        generated_file = path.name.startswith("generated-")
        run_id = "fr1-generated" if generated_file else run_id_of(path)
        label = path.name if generated_file else str(path.resolve().relative_to(folder))
        stem = args.out / label.replace("/", "--")
        python = sender(path, run_id, stem.with_suffix(".sender.arrow"))
        made = rust(path, run_id, stem.with_suffix(".rust.arrow"), stem.with_suffix(".sender.arrow"))
        compared = compare(stem.with_suffix(".sender.arrow"), stem.with_suffix(".rust.arrow"))
        counts_same = {key: python[key] == made[key] for key in ("lines", "offset", "rows", "skipped", "left_out", "moved")}
        # Batch by batch, in the sender's 50 lines and 4 MiB: each batch's lines, end offset, rows, counts,
        # the lines left out (by their place in the file and the field named), training steps and moved keys.
        theirs, ours = python["batches"], made["batches"]
        batch_differences = [{"batch": at, "sender": a, "converter": b} for at, (a, b) in enumerate(zip(theirs, ours))
                             if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
        if len(theirs) != len(ours):
            batch_differences.append({"batches": [len(theirs), len(ours)]})
        brief = lambda counts: {k: v for k, v in counts.items() if k not in ("moved", "batches")} | {
            "moved": len(counts["moved"]), "batches": len(counts["batches"]),
            "left_out_lines": sum(len(b["left_out_lines"]) for b in counts["batches"])}
        report[label] = {"sender": brief(python), "converter": brief(made), "counts_same": counts_same,
                         "batch_differences": len(batch_differences), "first_batch_differences": batch_differences[:3],
                         **compared}
        print(json.dumps({label: report[label]}, indent=1, default=str))
    (args.out / "f3-report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
