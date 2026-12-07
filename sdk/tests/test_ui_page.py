"""The page `tensorquill-server --ui` serves (server/ui/): what it holds in common with the SDK and what it reads.

- Its table of each incident kind's class equals `evidence.INCIDENT_CLASSES`, so a kind added or moved in the SDK
  breaks a test, not the page.
- Its pure functions pass their own tests (server/tests/page/), run with Node where Node is installed.
- `python -m tensorquill serve --ui` passes the flag on, adds no address of its own and prints the page's address;
  and on a small run the page, every file it loads and every read its first three views make (the runs, a run's
  verdict, an incident) answer 200 with the keys the page reads, so a renamed key breaks a test, not a user.
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

import pytest

from tensorquill import evidence
from tensorquill import judge as jd

from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "server" / "ui"


def ui_file(name: str) -> str:
    path = UI / name
    if not path.is_file():
        pytest.skip("server/ not in this checkout")
    return path.read_text(encoding="utf-8")


def test_the_page_gives_each_kind_the_class_the_sdk_gives_it():
    text = ui_file("js/logic/kinds.js")
    block = re.search(r"export const KIND_CLASS = \{(.*?)\n\};", text, re.S)
    assert block, "KIND_CLASS not found in logic/kinds.js"
    table = dict(re.findall(r"^\s*([a-z_]+): \"([a-z]+)\",$", block.group(1), re.M))
    assert table == evidence.INCIDENT_CLASSES


def test_the_page_s_pure_functions_pass_their_tests():
    ui_file("js/logic.js")
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    done = subprocess.run([node, str(ROOT / "server" / "tests" / "page" / "run.mjs")], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert " passed, 0 failed" in done.stdout


def test_serve_passes_ui_on_and_adds_no_address_of_its_own():
    command = jd.server_command("/bin/tq", ["--records", "/r", "--ui"], 42)
    assert "--ui" in command and "--http-listen" not in command
    command = jd.server_command("/bin/tq", ["--records", "/r", "--ui", "--http-listen", "127.0.0.1:0"], 42)
    assert command.count("--http-listen") == 1 and "127.0.0.1:0" in command


RUN = "ui-run"
STEPS = 160


def _records(folder: Path) -> Path:
    """One rank whose total gradient norm jumps at step 120 for three steps: a grad_spike for the incident view. Each
    step also carries a router's even counts and token entropy, and every tenth a steady CUDA memory reading, so the
    router read and the series of the records' own fields have something to give; none of them fires."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{RUN}.rank0.jsonl").open("w", encoding="utf-8") as out:
        for step in range(STEPS):
            norm = 60.0 if 120 <= step < 123 else 1.0 + 0.01 * (step % 7)
            record = {"schema_version": 1, "run_id": RUN, "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                      "grad_norm": norm, "loss": 1.0, "moe": {"blk.0.gate": [64, 64, 64, 64]},
                      "token_entropy": {"blk.0.gate": {"mean": 1.2, "tokens": 256}}}
            if step % 10 == 9:
                record["system"] = {"cuda": {"allocated": 1 << 30, "reserved": 1 << 31, "total": 1 << 36}}
            out.write(json.dumps(record) + "\n")
    return folder


def _raw(address: str, path: str) -> tuple[int, dict[str, str], bytes]:
    host, port = address.rsplit(":", 1)
    connection = http.client.HTTPConnection(host, int(port), timeout=30)
    try:
        connection.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", address)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
    finally:
        connection.close()


def _has(body, path: str) -> bool:
    """Whether `body` holds the dotted `path`; `[]` steps into a list's first item."""
    value = body
    for part in path.split("."):
        if part == "[]":
            if not isinstance(value, list) or not value:
                return False
            value = value[0]
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return False
    return True


def _page_files(address: str) -> dict[str, bytes]:
    """The page and every file it loads: the index's src and href, the style sheet's url(), the modules' imports and
    re-exports (`export { ... } from`, which logic.js uses for its modules since Dec 6, 2026, over several lines)."""
    status, headers, index = _raw(address, "/")
    assert status == 200 and headers["content-type"].startswith("text/html")
    found = {"/": index}
    queue = ["./" + name for name in re.findall(r'(?:src|href)="\./([^"#]+)"', index.decode())]
    while queue:
        relative = queue.pop()
        path = "/" + relative.removeprefix("./")
        if path in found:
            continue
        status, headers, body = _raw(address, path)
        assert status == 200, (path, status)
        found[path] = body
        base = path.rsplit("/", 1)[0]
        text = body.decode("utf-8", "replace") if not path.endswith(".woff2") else ""
        if path.endswith(".js"):
            for name in re.findall(r'^(?:import|export)\b[^;]*?\bfrom "(\.{1,2}/[^"]+)";$', text, re.M):
                queue.append(_join(base, name))
        if path.endswith(".css"):
            for name in re.findall(r'url\("([^"#][^"]*)"\)', text):
                queue.append(_join(base, name))
    assert "/ui/js/logic/kinds.js" in found, sorted(found)  # the modules behind logic.js's re-exports are reached
    return found


def _join(base: str, name: str) -> str:
    parts = [part for part in base.split("/") if part]
    for piece in name.split("/"):
        if piece == "..":
            parts.pop()
        elif piece != ".":
            parts.append(piece)
    return "./" + "/".join(parts)


# The keys each read of the first three views uses (js/views/runs.js, run.js, incident.js, js/run-data.js).
READS = {
    "/v1/status": ["store_id"],
    "/v1/runs?limit=100": ["runs.[].run_id", "runs.[].state", "runs.[].last_step", "runs.[].ranks", "runs.[].incidents",
                           "runs.[].kind_checks", "runs.[].status_written_ms"],
    f"/v1/runs/{RUN}": ["state", "last_step", "world_size", "ranks.[].rank", "ranks.[].attempt", "ranks.[].state",
                        "ranks.[].report.last_step"],
    f"/v1/runs/{RUN}/status": ["run_state.state", "run_state.reasons", "written_at_ms", "ranks.[].seconds_since_progress",
                               "ranks.[].state", "incidents"],
    f"/v1/runs/{RUN}/incidents": ["incidents.[].kind", "incidents.[].class", "incidents.[].step", "incidents.[].rank"],
    f"/v1/runs/{RUN}/ranks/0/rows?page_size=1": ["rows.[].step"],
    # A rank's attempts (run-data.js, rowsProbe): the first row of its first attempt and the newest attempt stored, the
    # resolved row from a step on, and the first row in the attempts' order within a range of steps.
    f"/v1/runs/{RUN}/ranks/0/rows?page_size=1&attempts=all": ["rows.[].attempt", "rows.[].step", "stored_through.attempt",
                                                              "stored_through.step"],
    f"/v1/runs/{RUN}/ranks/0/rows?page_size=1&from_step=5": ["rows.[].attempt", "rows.[].step"],
    f"/v1/runs/{RUN}/ranks/0/rows?page_size=1&attempts=all&from_step=5&to_step=160": ["rows.[].attempt", "rows.[].step"],
    f"/v1/runs/{RUN}/ranks/0/report": ["kind_checks.grad_spike.value", "not_checked", "rank"],
    f"/v1/runs/{RUN}/ranks/0/series?kind=grad_norm&points=1000": ["points.[]", "downsampled", "of"],
    f"/v1/runs/{RUN}/ranks/0/rows?columns=scalars&page_size=1&from_step=120&to_step=121": ["rows.[].step"],
    # js/heatmap.js and logic.js's heatmap functions; the series of the records' own fields (logic.seriesFor).
    f"/v1/runs/{RUN}/ranks/0/router?name=blk.0.gate&points=500": [
        "router", "experts", "from_step", "to_step", "width", "columns.[].steps", "columns.[].tokens", "columns.[].low",
        "columns.[].high", "left_out", "first_left_out"],
    f"/v1/runs/{RUN}/ranks/0/series?kind=token_entropy&name=blk.0.gate&points=1000": ["points.[]", "downsampled", "of"],
    f"/v1/runs/{RUN}/ranks/0/series?kind=memory&name=allocated&points=1000": ["points.[]", "downsampled", "of"],
}


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed")
@pytest.mark.skipif(not HAS_BINARY, reason="tensorquill-server is not built")
def test_serve_with_ui_serves_the_page_and_every_read_of_its_first_views(tmp_path):
    served = Served(tmp_path, _records(tmp_path / "records"), tmp_path / "store", "--ui")
    try:
        served.wait_for(lambda: judged(tmp_path / "store", RUN, {0: STEPS - 1}), "the judge's report")
        served.wait_for(lambda: f"the page: http://{served.address}/" in served.said(), "the page's address")
        files = _page_files(served.address)
        assert {"/ui/js/main.js", "/ui/js/logic.js", "/ui/js/views/incident.js", "/ui/app.css",
                "/ui/fonts/recursive.woff2", "/ui/vendor/uPlot.iife.min.js"} <= set(files), sorted(files)
        for path, keys in READS.items():
            status, body = served.get(path)
            assert status == 200, (path, status, body)
            missing = [key for key in keys if not _has(body, key)]
            assert not missing, (path, missing, body)
        status, body = served.get(f"/v1/runs/{RUN}/incidents")
        assert [incident["kind"] for incident in body["incidents"]] == ["grad_spike"], body
        assert body["incidents"][0]["step"] == 120
        status, body = served.get(f"/v1/runs/{quote(RUN)}/ranks/0/report")
        assert body["kind_checks"]["grad_spike"]["value"] == "checked"
    finally:
        served.stop()
