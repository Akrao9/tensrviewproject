"""A config this SDK writes is never refused by its own readers. `init(config=...)` keeps a config `CONFIG_DEPTH` (32)
levels deep, the config's own dictionary the first, and replaces a dictionary or list past that, and one that holds a
dictionary or list it is inside, by a short text that says it was cut, with one warning and never an error (also
under `-W error`). Until Nov 30, 2026 a config 99 dictionaries deep wrote a manifest `read_manifest` returned None
for, so `runs` listed the run as uncategorized, and a dictionary that held itself raised RecursionError out of
`init`. Held through `init`, the local manifest, the copy that rides on the stream (`manifest_to_send`, and a real
server's `run.json`), `list_runs` and `compare_runs`.

The other writers that take values from the job write none nested: `session.log` refuses anything but a number or a
one-element tensor, and the scalars mirrored from W&B or MLflow are numbers only (both held below). The trackers give
names, and the trigger's payload is made of the evidence's own blocks: read in the code, not tested here.
"""

from __future__ import annotations

import json
import warnings

import pytest

import tensorquill
from tensorquill import jsontext
from tensorquill import manifest as mf

from test_run_manifest import no_tracker, real_server, run, streamed  # noqa: F401  the fixture is used by name

DEPTHS = [31, 32, 33, 99, 150, 5_000]


def _nest(levels: int):
    value = 1
    for _ in range(levels):
        value = {"a": value}
    return value


def _cut_at(levels: int):
    """What the manifest keeps of `_nest(levels)`."""
    if levels <= mf.CONFIG_DEPTH:
        return _nest(levels)
    below = levels - mf.CONFIG_DEPTH
    value = f"<cut: {below} more level{'s' if below != 1 else ''} of dict here, past the {mf.CONFIG_DEPTH} kept>"
    for _ in range(mf.CONFIG_DEPTH):
        value = {"a": value}
    return value


@pytest.mark.parametrize("levels", DEPTHS)
def test_a_config_nested_deep_is_kept_to_32_levels_and_every_reader_takes_its_manifest(toy_moe, tmp_path, levels):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        run(toy_moe, tmp_path, "deep", project="deep", name="deep", config=_nest(levels))
    about = [str(w.message) for w in said if "config given to init" in str(w.message)]
    if levels <= mf.CONFIG_DEPTH:
        assert about == []
    else:
        assert about == [f"the config given to init is nested {levels} levels deep: the run manifest keeps"
                         f" {mf.CONFIG_DEPTH} levels, and each value past them is a text that says it was cut"]
    manifest = mf.read_manifest(tmp_path / "deep.run.json")
    assert manifest is not None and manifest["config"] == _cut_at(levels)
    sent, left_out = mf.manifest_to_send(manifest)
    assert left_out is None and jsontext.loads(json.dumps(sent)) == manifest
    run(toy_moe, tmp_path, "other", project="deep", name="other", config={"a": 2})
    rows = {row["run_id"]: row for row in tensorquill.list_runs(tmp_path)}
    assert rows["deep"]["project"] == "deep" and rows["deep"]["has_manifest"] is True
    setup = tensorquill.compare_runs("deep", "other", source=tmp_path)["setup"]
    assert "config_not_known" not in setup
    assert any(d["field"].startswith("config.a") for d in setup["differs"])


def test_a_config_that_holds_itself_is_cut_there(toy_moe, tmp_path):
    config = {"lr": 0.01, "inner": {"b": [1, 2]}}
    config["inner"]["back"] = config
    config["inner"]["b"].append(config["inner"]["b"])
    with pytest.warns(RuntimeWarning, match="holds a dictionary or list inside itself"):
        run(toy_moe, tmp_path, "loop", project="deep", config=config)
    manifest = mf.read_manifest(tmp_path / "loop.run.json")
    assert manifest["config"] == {"lr": 0.01, "inner": {"b": [1, 2, "<cut: holds a list it is inside>"],
                                                        "back": "<cut: holds a dict it is inside>"}}


def test_under_warnings_as_errors_a_deep_config_still_starts_the_run(toy_moe, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(toy_moe, tmp_path, "strict", project="deep", config=_nest(99))
    assert mf.read_manifest(tmp_path / "strict.run.json")["config"] == _cut_at(99)


def test_a_server_stores_the_manifest_of_a_config_5000_levels_deep(toy_moe, tmp_path, monkeypatch):
    store = tmp_path / "store"
    server = real_server(store)
    try:
        with pytest.warns(RuntimeWarning, match="nested 5000 levels deep"):
            streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "deep", project="deep", name="deep",
                     config=_nest(5_000))
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "other", project="deep", name="other",
                 config={"a": 2})
    finally:
        assert server.terminate() == 0
    stored = mf.read_manifest(store / "runs" / "deep" / "run.json")
    assert stored is not None and stored["config"] == _cut_at(5_000)
    assert stored == mf.read_manifest(tmp_path / "local" / "deep.run.json")
    rows = {row["run_id"]: row for row in tensorquill.list_runs(store)}
    assert rows["deep"]["project"] == "deep"
    setup = tensorquill.compare_runs("deep", "other", source=store)["setup"]
    assert "config_not_known" not in setup


def test_a_nested_value_logged_or_mirrored_is_never_written(toy_moe, tmp_path):
    """`session.log` refuses a dictionary as a value before anything is recorded, and the mirror of a tracker's
    logged values takes numbers only, so neither writes a nested value into a record."""
    from tensorquill import mirror

    with tensorquill.init(toy_moe, run_id="logged", routers={"router": 4}, every=2,
                          sink=tensorquill.JsonlSink(tmp_path / "logged.rank0.jsonl")) as session:
        with pytest.raises(TypeError):
            session.log({"nested": _nest(150)})
    assert mirror._number(_nest(150)) is mirror._MISSING and mirror._number([1.0]) is mirror._MISSING
    taken = mirror._wandb_values(({"loss": 1.0, "nested": _nest(150)},), {})
    assert [name for name, _ in taken] == ["loss"] and all(isinstance(v, (int, float)) for _, v in taken)
