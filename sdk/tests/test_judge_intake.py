"""The server's judge intake (lane 2S of the one-engine work, its contract's rules I1 to I8): a Python judge hands
the server a rank's report and a run's cross-rank object over the read API's listener, and the server stores and
shows them as it does its own detectors'. Each case of `fixtures/one_engine/cases.json` (written by its
`make_cases.py`; `server/tests/read_api/judge_intake.rs` runs the same cases from cargo) starts the built server
binary on a records folder of its own and drives it with the standard library's HTTP client, so no optional
package is needed. Skipped one by one when the binary is not built.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tensorquill.server_detect import find_binary

CASES_FILE = Path(__file__).parent / "fixtures" / "one_engine" / "cases.json"
DOCUMENT = json.loads(CASES_FILE.read_text(encoding="utf-8"))
BINARY = find_binary()
NEEDS_BINARY = pytest.mark.skipif(not BINARY or not os.path.isfile(BINARY), reason="tensorquill-server is not built")
WAIT = 15.0


def _fill(template, **numbers):
    """The template with each "{name}" string replaced by its number."""
    if isinstance(template, dict):
        return {key: _fill(value, **numbers) for key, value in template.items()}
    if isinstance(template, str) and template.startswith("{") and template.endswith("}"):
        return numbers[template[1:-1]]
    return template


class Harness:
    """One case's records folder, store and server."""

    def __init__(self, base: Path, case: dict) -> None:
        self.base = base
        self.case = case
        self.run = DOCUMENT["run"]
        self.records = base / "records"
        self.store = base / "store"
        self.process: subprocess.Popen | None = None
        self.address = ""
        self.kept: bytes | None = None
        self.records.mkdir(parents=True)
        for rank in (0, 1):
            path = self.records / f"{self.run}.rank{rank}.jsonl"
            with path.open("w", encoding="utf-8") as out:
                for step in range(DOCUMENT["steps"]):
                    out.write(json.dumps(_fill(DOCUMENT["record"], rank=rank, step=step)) + "\n")
            if case["server"].get("finished"):
                marker = _fill(DOCUMENT["end_marker"], rank=rank, records_bytes=path.stat().st_size)
                (self.records / f"{self.run}.rank{rank}.end.json").write_text(json.dumps(marker), encoding="utf-8")

    def command(self, token: str | None) -> tuple[list[str], dict[str, str]]:
        server = self.case["server"]
        env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
        env["XDG_STATE_HOME"] = str(self.base / "state")
        env["XDG_CACHE_HOME"] = str(self.base / "cache")
        env["TMPDIR"] = str(self.base)
        if token == "ok":
            env["TENSORQUILL_JUDGE_TOKEN"] = DOCUMENT["token"]
        elif token == "short":
            env["TENSORQUILL_JUDGE_TOKEN"] = DOCUMENT["token"][:31]
        if server.get("viewer"):
            args = ["--store", str(self.store), "--http-listen", "127.0.0.1:0"]
        else:
            args = ["--records", str(self.records), "--store", str(self.store), "--watchdog-seconds", "0.3",
                    "--flush-seconds", "0.2"]
            if server.get("http", True):
                args += ["--http-listen", "127.0.0.1:0"]
        if server.get("no_detect"):
            args.append("--no-detect")
        return [BINARY, *args], env

    def start(self, token: str | None) -> None:
        command, env = self.command(token)
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = self.process.stdout.readline()
            if line.startswith("tensorquill-server http on "):
                self.address = line.split()[-1]
                break
            assert line, f"the server did not start: {self.process.stderr.read()}"
        self.wait_stored()

    def refused(self) -> str:
        command, env = self.command(self.case["server"]["token"])
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=60)
        assert done.returncode != 0, done.stdout + done.stderr
        assert "http on" not in done.stdout, done.stdout
        return done.stderr

    def stop(self) -> None:
        if self.process is not None:
            self.process.send_signal(signal.SIGTERM)
            assert self.process.wait(30) == 0, self.process.stderr.read()
            self.process.stdout.close()
            self.process.stderr.close()
            self.process = None

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait(30)
        if self.process is not None:
            self.process.stdout.close()
            self.process.stderr.close()
        self.process = None

    def rank_folder(self, rank: int) -> Path:
        return self.store / "runs" / self.run / f"rank={rank}"

    def wait_stored(self) -> None:
        """Until both ranks' parts hold the last step."""
        last = DOCUMENT["steps"] - 1
        deadline = time.monotonic() + WAIT
        while True:
            done = all(any(part.name.endswith(f"-{last:08}.parquet") for part in self.rank_folder(rank).glob("attempt=*/part-*.parquet"))
                       for rank in (0, 1))
            if done:
                return
            assert time.monotonic() < deadline, "the server did not store the records"
            time.sleep(0.05)

    # --- HTTP -----------------------------------------------------------------------------------------------------

    def send(self, method: str, path: str, body: bytes | None = None, auth: str = "token", host: str | None = None,
             origin: str | None = None, length: int | None = None) -> tuple[int, dict, bytes]:
        host_name, port = self.address.rsplit(":", 1)
        connection = http.client.HTTPConnection(host_name, int(port), timeout=30)
        try:
            connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            connection.putheader("Host", host or self.address)
            if origin:
                connection.putheader("Origin", origin)
            token = {"token": DOCUMENT["token"], "wrong": DOCUMENT["wrong_token"]}
            if auth in token:
                connection.putheader("Authorization", f"Bearer {token[auth]}")
            elif auth == "basic":
                connection.putheader("Authorization", f"Basic {DOCUMENT['token']}")
            elif auth == "lower_bearer":
                connection.putheader("Authorization", f"bearer {DOCUMENT['token']}")
            if length is not None:
                connection.putheader("Content-Length", str(length))
            elif body is not None:
                connection.putheader("Content-Length", str(len(body)))
                connection.putheader("Content-Type", "application/json")
            connection.endheaders(body if length is None else None)
            response = connection.getresponse()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        finally:
            connection.close()

    def path(self, template: str, **values) -> str:
        return template.replace("{run}", values.get("run", self.run))

    def report_body(self, step: dict) -> bytes:
        if "raw" in step:
            return step["raw"].encode()
        body = {"schema_version": 1, "source": "tensorquill-server", "engine": "python", "run_id": self.run,
                "rank": step["rank"], "attempt": 1, "last_step": DOCUMENT["steps"] - 1, "incidents": [],
                "not_checked": [], "kind_checks": {}}
        for key, value in step.get("report", {}).items():
            if value == "$drop":
                body.pop(key, None)
            else:
                body[key] = value
        return json.dumps(body).encode()

    # --- the steps ------------------------------------------------------------------------------------------------

    def check_answer(self, status: int, headers: dict, body: bytes, expect: dict, what: str) -> None:
        assert status == expect["status"], f"{what}: {status} {body!r}"
        if status == 204:
            assert body == b"" and "content-length" not in headers and "transfer-encoding" not in headers, headers
        if "code" in expect or "names" in expect:
            error = json.loads(body)["error"]
            if "code" in expect:
                assert error["code"] == expect["code"], f"{what}: {error}"
            if "names" in expect:
                assert expect["names"] in error["message"], f"{what}: {error}"
        if what.startswith("PUT /v1/judge"):
            assert headers.get("connection") == "close", headers
        if status == 401:
            assert headers.get("www-authenticate") == "Bearer", headers
            assert DOCUMENT["token"] not in body.decode() and DOCUMENT["wrong_token"] not in body.decode()

    def do(self, step: dict) -> None:
        kind = step["do"]
        if kind == "put_report":
            run = step.get("path_run", self.run)
            rank = step.get("path_rank", str(step["rank"]))
            path = f"/v1/judge/runs/{run}/ranks/{rank}/report"
            answer = self.send("PUT", path, self.report_body(step), step.get("auth", "token"), step.get("host"),
                               step.get("origin"))
            self.check_answer(*answer, step["expect"], f"PUT {path} {step}")
        elif kind == "put_cross_rank":
            path = f"/v1/judge/runs/{step.get('path_run', self.run)}/cross-rank"
            answer = self.send("PUT", path, json.dumps(step["object"]).encode(), step.get("auth", "token"))
            self.check_answer(*answer, step["expect"], f"PUT {path} {step}")
        elif kind == "request":
            path = self.path(step["path"])
            answer = self.send(step["method"], path, None, step.get("auth", "token"))
            self.check_answer(*answer, step["expect"], f"{step['method']} {path}")
        elif kind == "declared_length":
            path = self.path(step["path"])
            answer = self.send("PUT", path, None, "token", length=step["length"])
            self.check_answer(*answer, step["expect"], f"PUT {path} (declared)")
        elif kind == "v1_status":
            status, _, body = self.send("GET", "/v1/status", auth="none")
            assert status == 200
            assert json.loads(body)["judge_intake"] is step["expect"]["judge_intake"]
        elif kind == "report":
            status, _, body = self.send("GET", f"/v1/runs/{self.run}/ranks/{step['rank']}/report", auth="none")
            expect = step["expect"]
            assert status == expect["status"], (status, body)
            if status == 200:
                found = json.loads(body)
                for key in ("last_step", "engine", "attempt_order"):
                    if key in expect:
                        assert found.get(key) == expect[key], (key, found)
                if "behind" in expect:
                    assert found.get("behind", False) is expect["behind"], found
        elif kind == "incidents":
            deadline = time.monotonic() + WAIT
            while True:
                status, _, body = self.send("GET", f"/v1/runs/{self.run}/incidents", auth="none")
                found = sorted([i["rank"], i["kind"]] for i in json.loads(body)["incidents"]) if status == 200 else None
                if found == step["expect"]["kinds"]:
                    break
                assert time.monotonic() < deadline, (status, body)
                time.sleep(0.1)
        elif kind == "watchdog":
            self.wait_watchdog(step["expect"])
        elif kind == "restart":
            self.stop()
            path = self.store / "runs" / self.run / "watchdog.json"
            self.kept = path.read_bytes() if path.exists() else None
            self.start(step["token"])
        elif kind == "watchdog_kept":
            time.sleep(step["seconds"])
            assert self.kept is not None
            assert (self.store / "runs" / self.run / "watchdog.json").read_bytes() == self.kept
        elif kind == "stop":
            self.stop()
        elif kind == "start":
            self.start(step["token"])
        elif kind == "block_report":
            (self.rank_folder(step["rank"]) / "incidents.json").mkdir()
        elif kind == "unblock_report":
            (self.rank_folder(step["rank"]) / "incidents.json").rmdir()
        elif kind == "edit_stored_report":
            path = self.rank_folder(step["rank"]) / "incidents.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            document.update(step["set"])
            path.write_text(json.dumps(document), encoding="utf-8")
        else:
            raise AssertionError(f"no step {kind!r}")

    def wait_watchdog(self, expect: dict) -> None:
        deadline = time.monotonic() + WAIT
        path = self.store / "runs" / self.run / "watchdog.json"
        while True:
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                status = None
            seen = None if status is None else watchdog_view(status, expect)
            if seen is not None and all(seen[key] == value for key, value in expect.items()):
                return
            assert time.monotonic() < deadline, f"watchdog.json: {seen} where {expect} was expected"
            time.sleep(0.1)


def watchdog_view(status: dict, expect: dict) -> dict:
    """What a `watchdog` step compares, read from the status."""
    reasons = status.get("run_state", {}).get("reasons", [])
    unknown = next((r for r in reasons if r.get("code") == "ranks_unknown"), None)
    return {
        "summary": status.get("summary"),
        "state": status.get("run_state", {}).get("state"),
        "unknown_ranks": unknown["ranks"] if unknown else [],
        "reason_has": expect.get("reason_has") if unknown and expect.get("reason_has", "") in unknown["detail"] else None,
        "ranks_compared": status.get("ranks_compared"),
        "replica": "replica" in status,
        "duplicate_batches": "duplicate_batches" in status,
        "incident_kinds": [[i.get("kind"), i.get("class")] for i in status.get("incidents", [])],
    }


@NEEDS_BINARY
@pytest.mark.parametrize("case", DOCUMENT["cases"], ids=[case["name"] for case in DOCUMENT["cases"]])
def test_shared_case(case, tmp_path):
    harness = Harness(tmp_path, case)
    if "refused" in case:
        said = harness.refused()
        assert case["refused"] in said, said
        assert DOCUMENT["token"] not in said and DOCUMENT["token"][:31] not in said, said
        return
    try:
        harness.start(case["server"]["token"])
        for step in case["steps"]:
            harness.do(step)
        harness.stop()
    finally:
        harness.kill()


def test_every_answer_code_of_the_intake_is_in_a_case():
    """I1 to I7's answers: 204, 400, 401, 403, 404, 405, 409, 413 and 503 each appear in a case."""
    codes = {step["expect"]["status"] for case in DOCUMENT["cases"] for step in case.get("steps", ())
             if step["do"] in ("put_report", "put_cross_rank", "request", "declared_length")}
    assert codes == {204, 400, 401, 403, 404, 405, 409, 413, 503}


def test_the_cases_are_what_make_cases_writes(tmp_path):
    """cases.json is written by make_cases.py, never by hand."""
    copy = tmp_path / "make_cases.py"
    shutil.copy(CASES_FILE.with_name("make_cases.py"), copy)
    subprocess.run([sys.executable, str(copy)], check=True)
    assert json.loads((tmp_path / "cases.json").read_text(encoding="utf-8")) == DOCUMENT
