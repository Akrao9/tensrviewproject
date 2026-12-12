"""The records writer encodes a record that holds no NaN or infinity directly and walks it with `sink._finite`
only when `json.dumps` refuses it (Dec 11, 2026). With gradient capture on, a step's record is about 22 KB, and the
walk cost about a third of the writer thread's time for it. After a record that needed the walk, the next
`sink._RECORDS_WALKED_AFTER_A_FALLBACK` (64) records are walked with no direct attempt, since a run that has gone
non-finite holds a NaN in every record and a direct attempt that fails late costs most of an encoding on top. Held
here: every record is written as the same bytes as `json.dumps(sink._finite(record), separators=(",", ":"),
allow_nan=False)`, in the plain and the gzip form, through any mix of finite and non-finite records; a record that
could not be written raises the same exception type as before, also inside the hold-off; a finite record on a sink
outside a hold-off never goes through `_finite`; the hold-off holds exactly 64 records and the direct attempt is made
again after it; and a write that raised leaves the sink writing whole lines after it, as `JsonlSink.write` says.
"""

from __future__ import annotations

import enum
import gzip
import json
import math

import pytest

from tensorquill import sink as _sink
from tensorquill.sink import JsonlSink

NAN = float("nan")
INF = float("inf")


class _Float(float):
    pass


class _Weight(float, enum.Enum):
    HALF = 0.5


def _record(bad: float | None = None, at: str = "none") -> dict:
    """A record of the capture's shape with gradient norms: per-parameter norms under long names, layers of
    statistics, a step, a time, learning rates and scalars. `bad` is put at `at`: the first norm, the last
    layer's statistic, or a scalar."""
    norms = {f"model.layers.{i // 9}.block.sublayer_{i % 9}.weight_param": 0.001 * (i + 1) for i in range(290)}
    layers = {f"model.layers.{i}": {"mean": 0.01 * i, "std": 1.0 + i, "abs_max": 3.5 * (i + 1), "zero_frac": 0.0}
              for i in range(32)}
    record = {"step": 12, "ts": 1765400000.123456, "lr": [0.0003, 1e-05], "grad_norm": 1.25, "grad_norms": norms,
              "layers": layers, "scalars": {"loss": 2.375, "tokens": 4096}}
    if at == "norm":
        norms[next(iter(norms))] = bad
    elif at == "layer":
        layers["model.layers.31"]["abs_max"] = bad
    elif at == "scalar":
        record["scalars"]["loss"] = bad
    return record


def _nest(depth: int, inner: object) -> object:
    value = inner
    for level in range(depth):
        value = [value] if level % 2 else {"k": value}
    return value


WRITTEN = {
    "finite record": _record(),
    "NaN in the first norm": _record(NAN, "norm"),
    "inf in the last layer": _record(INF, "layer"),
    "-inf in a scalar": _record(-INF, "scalar"),
    "non-finite at depth": {"a": [{"b": ({"c": [NAN]},)}], "d": (INF, (-INF, 1.0))},
    "tuples": {"t": (1, (2.5, ()), [()]), "u": ((),)},
    "nested empty containers": {"a": {}, "b": [], "c": [{}, [[]], {"d": {}}], "e": ()},
    "float subclass": {"x": _Float(1.5), "y": [_Float(-0.0)]},
    "float subclass NaN": {"x": _Float("nan"), "y": [_Float("inf"), _Float("-inf")]},
    "float enum": {"w": _Weight.HALF, "v": [_Weight.HALF, NAN]},
    "non-string keys": {1: "a", 2.5: "b", True: "c", None: "d", -3: [NAN]},
    "finite float key": {0.1: 1.0, 1e300: 2.0},
    "bool and None values": {"a": True, "b": False, "c": None, "d": [None, NAN]},
    "text": {"name": "λ é \"quoted\" \\ \n", "nan": "nan"},
    "large integers": {"big": 2 ** 80, "neg": -(2 ** 70), "v": [NAN]},
    "nested 50 levels": _nest(50, 1.0),
    "nested 50 levels with NaN": _nest(50, NAN),
}

FINITE = ("finite record", "tuples", "nested empty containers", "float subclass", "finite float key")


def _circular() -> dict:
    value: dict = {"a": 1.0}
    value["self"] = value
    return value


def _circular_with_nan() -> list:
    value: list = [NAN]
    value.append(value)
    return value


RAISED = {
    "an object": lambda: {"a": object()},
    "a set": lambda: {"a": {1.0}},
    "NaN before an object": lambda: [NAN, object()],
    "an object before NaN": lambda: [object(), NAN],
    "NaN as a key": lambda: {NAN: 1.0},
    "inf as a key beside a NaN value": lambda: {INF: NAN},
    "a circular dict": _circular,
    "a circular list holding NaN": _circular_with_nan,
    "an integer too long for text": lambda: {"n": 10 ** 5000},
    "NaN and an integer too long for text": lambda: [NAN, 10 ** 5000],
}

FORMS = pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])


def _reference(record: object) -> str:
    return json.dumps(_sink._finite(record), separators=(",", ":"), allow_nan=False)


def _raised(make) -> type:
    try:
        _reference(make())
    except BaseException as error:
        return type(error)
    raise AssertionError("the reference wrote it")


def _path(tmp_path, compress: bool):
    return tmp_path / ("r.rank0.jsonl.gz" if compress else "r.rank0.jsonl")


def _text(path, compress: bool) -> bytes:
    data = path.read_bytes()
    return gzip.decompress(data) if compress else data


@FORMS
@pytest.mark.parametrize("name", list(WRITTEN))
def test_every_record_is_written_as_the_bytes_finite_made(tmp_path, compress, name):
    """The line written is the reference's text and a newline, byte for byte, in either form."""
    record = WRITTEN[name]
    path = _path(tmp_path, compress)
    sink = JsonlSink(path)
    sink.write([record])
    sink.close()
    assert _text(path, compress) == _reference(record).encode("utf-8") + b"\n"


@FORMS
def test_several_records_in_one_write_are_the_lines_finite_made(tmp_path, compress):
    """A write of finite and non-finite records together gives their reference lines in order."""
    records = list(WRITTEN.values())
    path = _path(tmp_path, compress)
    sink = JsonlSink(path)
    sink.write(records)
    sink.close()
    assert _text(path, compress) == b"".join(_reference(r).encode("utf-8") + b"\n" for r in records)


@FORMS
@pytest.mark.parametrize("name", list(RAISED))
def test_a_record_that_could_not_be_written_raises_as_before(tmp_path, compress, name):
    """The reference raises on each of these, and `write` raises the same type: TypeError for a value JSON has
    no form for, ValueError for a non-finite key or an integer too long, RecursionError for a structure that
    holds itself (the walk recurses into it)."""
    expected = _raised(RAISED[name])
    sink = JsonlSink(_path(tmp_path, compress))
    with pytest.raises(BaseException) as raised:
        sink.write([RAISED[name]()])
    sink.close()
    assert type(raised.value) is expected


def test_the_expected_types_are_the_ones_named():
    """The types the reference raises, written out, so that a change to the reference shows here."""
    assert {name: _raised(make) for name, make in RAISED.items()} == {
        "an object": TypeError, "a set": TypeError, "NaN before an object": TypeError,
        "an object before NaN": TypeError, "NaN as a key": ValueError, "inf as a key beside a NaN value": ValueError,
        "a circular dict": RecursionError, "a circular list holding NaN": RecursionError,
        "an integer too long for text": ValueError, "NaN and an integer too long for text": ValueError,
    }


@FORMS
def test_a_finite_record_never_goes_through_finite(tmp_path, monkeypatch, compress):
    """With `_finite` made to raise, finite records are still written, as plain `json.dumps` text."""
    def refuse(value):
        raise AssertionError("a finite record went through _finite")

    monkeypatch.setattr(_sink, "_finite", refuse)
    records = [WRITTEN[name] for name in FINITE]
    path = _path(tmp_path, compress)
    sink = JsonlSink(path)
    sink.write(records)
    sink.close()
    assert _text(path, compress) == b"".join(
        json.dumps(r, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n" for r in records)


@FORMS
def test_a_write_that_raised_leaves_whole_lines_after_it(tmp_path, compress):
    """A write whose record JSON cannot hold raises, and the records of the writes that returned, before and after
    it, are read whole. In the plain form a record of the failed write before the bad one was already written; in
    the gzip form nothing of the failed write is."""
    first, second, third = _record(), _record(NAN, "norm"), {"step": 13, "loss": INF}
    path = _path(tmp_path, compress)
    sink = JsonlSink(path)
    sink.write([first])
    with pytest.raises(TypeError):
        sink.write([second, {"step": 13, "bad": object()}])
    sink.write([third])
    sink.close()
    kept = [first, third] if compress else [first, second, third]
    assert _text(path, compress) == b"".join(_reference(r).encode("utf-8") + b"\n" for r in kept)


HOLD = _sink._RECORDS_WALKED_AFTER_A_FALLBACK


class _Seen:
    """Which records were tried directly (`json.dumps` given the record itself) and which were walked (`_finite`
    given the record itself), by their place in `records`."""

    def __init__(self, monkeypatch, records: list) -> None:
        self.places = {id(record): place for place, record in enumerate(records)}
        self.direct: list[int] = []
        self.walked: list[int] = []
        finite, dumps = _sink._finite, json.dumps
        seen = self

        def walk(value):
            if id(value) in seen.places:
                seen.walked.append(seen.places[id(value)])
            return finite(value)

        class _Json:
            def __getattr__(self, name):
                return getattr(json, name)

            @staticmethod
            def dumps(value, **options):
                if id(value) in seen.places:
                    seen.direct.append(seen.places[id(value)])
                return dumps(value, **options)

        monkeypatch.setattr(_sink, "_finite", walk)
        monkeypatch.setattr(_sink, "json", _Json())


def _write(tmp_path, compress: bool, records: list, one_by_one: bool) -> bytes:
    path = _path(tmp_path, compress)
    sink = JsonlSink(path)
    if one_by_one:
        for record in records:
            sink.write([record])
    else:
        sink.write(records)
    sink.close()
    return _text(path, compress)


def _non_finite(record: dict) -> bool:
    return any(isinstance(v, float) and not math.isfinite(v) for v in record.values())


def _expected_direct(records: list[dict]) -> list[int]:
    """The places tried directly under the rule: every record, except the `HOLD` after one that needed the walk."""
    direct, left = [], 0
    for place, record in enumerate(records):
        if left:
            left -= 1
            continue
        direct.append(place)
        if _non_finite(record):
            left = HOLD
    return direct


WRITES = pytest.mark.parametrize("one_by_one", [True, False], ids=["a write each", "one write"])


def test_the_hold_off_is_64_records():
    assert HOLD == 64


@FORMS
@WRITES
def test_after_a_non_finite_record_the_next_64_are_walked_and_then_tried_directly(tmp_path, monkeypatch, compress,
                                                                                  one_by_one):
    """A record with a NaN, then finite records: the 64 after the NaN are walked with no direct attempt, and the
    direct attempt is made again from the 65th on, which is then not walked. The bytes are the reference's."""
    records = [_record(NAN, "scalar")] + [_record() for _ in range(HOLD + 3)]
    expected = b"".join(_reference(r).encode("utf-8") + b"\n" for r in records)
    seen = _Seen(monkeypatch, records)
    written = _write(tmp_path, compress, records, one_by_one)
    assert written == expected
    assert seen.direct == [0, HOLD + 1, HOLD + 2, HOLD + 3]
    assert seen.walked == list(range(HOLD + 1))


def _mixed() -> list[dict]:
    bad = {0: NAN, 40: INF, 64: -INF, 65: NAN, 66: NAN, 100: NAN, 130: INF, 131: NAN, 196: NAN, 199: -INF,
           263: NAN, 264: NAN, 330: NAN}
    return [{"step": place, "loss": bad.get(place, 0.5 + place), "norms": {"a": place * 1e-3, "b": [place, 2.0]}}
            for place in range(340)]


@FORMS
@WRITES
def test_a_mix_of_finite_and_non_finite_records_across_the_hold_off_is_written_as_before(tmp_path, monkeypatch,
                                                                                         compress, one_by_one):
    """Non-finite records at the start, inside, at the end of and just after a hold-off, and finite ones around them:
    the bytes are the reference's, and the records tried directly are the ones the rule names."""
    records = _mixed()
    expected = b"".join(_reference(r).encode("utf-8") + b"\n" for r in records)
    seen = _Seen(monkeypatch, records)
    assert _write(tmp_path, compress, records, one_by_one) == expected
    assert seen.direct == _expected_direct(records)
    direct = set(seen.direct)
    assert seen.walked == [place for place, r in enumerate(records) if place not in direct or _non_finite(r)]


@FORMS
@pytest.mark.parametrize("name", list(RAISED))
def test_a_record_that_could_not_be_written_raises_as_before_inside_a_hold_off(tmp_path, compress, name):
    """The same types are raised when the record comes while the sink walks every record."""
    expected = _raised(RAISED[name])
    sink = JsonlSink(_path(tmp_path, compress))
    sink.write([_record(NAN, "layer")])
    with pytest.raises(BaseException) as raised:
        sink.write([RAISED[name]()])
    sink.close()
    assert type(raised.value) is expected
