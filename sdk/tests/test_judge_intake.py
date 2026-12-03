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
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tensorquill.judge import find_binary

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
        self.stalled: list[socket.socket] = []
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
        for connection in self.stalled:
            connection.close()
        self.stalled.clear()
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait(30)
        if self.process is not None:
            self.process.stdout.close()
            self.process.stderr.close()
        self.process = None

    def rank_folder(self, rank: int) -> Path:
        return self.store / "runs" / self.run / f"rank={rank}"

    def wait_stored(self, last: int | None = None, ranks=(0, 1)) -> None:
        """Until the ranks' parts hold the last step (by default each rank's last record's)."""
        last = DOCUMENT["steps"] - 1 if last is None else last
        deadline = time.monotonic() + WAIT
        while True:
            done = all(any(part.name.endswith(f"-{last:08}.parquet") for part in self.rank_folder(rank).glob("attempt=*/part-*.parquet"))
                       for rank in ranks)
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

    def raw(self, method: str, path: str, extra: list[str] = (), host: str | None = None) -> dict:
        """One request with no Authorization and no Connection header unless `extra` gives them, read by its
        Content-Length: its status, `Allow`, `Connection` and error code."""
        connection = self.connect()
        try:
            lines = [f"{method} {path} HTTP/1.1", f"Host: {host or self.address}", *extra]
            connection.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
            return read_answer(connection, method)[0]
        finally:
            connection.close()

    def connect(self) -> socket.socket:
        host, port = self.address.rsplit(":", 1)
        connection = socket.create_connection((host, int(port)), timeout=30)
        return connection

    def report_head(self, length: int | None, chunked: bool = False) -> bytes:
        lines = [f"PUT /v1/judge/runs/{self.run}/ranks/0/report HTTP/1.1", f"Host: {self.address}",
                 f"Authorization: Bearer {DOCUMENT['token']}"]
        lines.append("Transfer-Encoding: chunked" if chunked else f"Content-Length: {length}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode()

    def start_cut(self, chunked: bool) -> socket.socket:
        """A report PUT whose first 50 bytes alone are sent."""
        body = self.report_body({"rank": 0})
        connection = self.connect()
        if chunked:
            connection.sendall(self.report_head(None, True) + b"%x\r\n" % len(body) + body[:50])
        else:
            connection.sendall(self.report_head(len(body)) + body[:50])
        return connection

    def path(self, template: str, **values) -> str:
        return template.replace("{run}", values.get("run", self.run))

    def report_body(self, step: dict) -> bytes:
        if "raw" in step:
            return step["raw"].encode()
        if "raw_hex" in step:
            return bytes.fromhex(step["raw_hex"])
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
        if re.match(r"PUT /v1/judge/runs/[^/ ]+/(ranks/[^/ ]+/report|cross-rank)( |$)", what):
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
            began = time.monotonic()
            answer = self.send("PUT", path, self.report_body(step), step.get("auth", "token"), step.get("host"),
                               step.get("origin"))
            self.check_answer(*answer, step["expect"], f"PUT {path} {step}")
            if "within" in step:
                assert time.monotonic() - began < step["within"], (step, time.monotonic() - began)
        elif kind == "raw":
            extra = [f"Origin: {step['origin']}"] if "origin" in step else []
            found = self.raw(step["method"], self.path(step["path"]), extra, step.get("host"))
            assert found == step["expect"], (step, found)
        elif kind == "pipelined":
            first = step["first"]
            auth = [f"Authorization: Bearer {DOCUMENT['token']}"] if first.get("auth") == "token" else []
            head = "\r\n".join([f"{first['method']} {self.path(first['path'])} HTTP/1.1", f"Host: {self.address}", *auth])
            second = f"GET /v1/status HTTP/1.1\r\nHost: {self.address}\r\nConnection: close"
            connection = self.connect()
            try:
                connection.sendall((head + "\r\n\r\n" + second + "\r\n\r\n").encode())
                one, rest = read_answer(connection, first["method"])
                two, _ = read_answer(connection, "GET", rest)
            finally:
                connection.close()
            assert [one["status"], two["status"]] == step["expect"], (one, two)
        elif kind == "cut_body":
            how = step["how"]
            began = time.monotonic()
            connection = self.start_cut(how.startswith("chunked"))
            try:
                if how in ("close", "chunked_close"):
                    pass
                elif how == "wait_close":
                    time.sleep(1.0)
                else:
                    if how == "half_close":
                        connection.shutdown(socket.SHUT_WR)
                    began = time.monotonic()
                    found, _ = read_answer(connection, "PUT")
                    took = time.monotonic() - began
                    assert found["status"] == step["expect"]["status"], found
                    assert took < step["expect"]["within"], took
                    assert found["connection"] == "close", found
            finally:
                connection.close()
        elif kind == "split_half_close":
            for number in range(step["repeat"]):
                body = self.report_body({"rank": 0, "report": {"n": number}})
                lines = [f"PUT /v1/judge/runs/{self.run}/ranks/0/report HTTP/1.1", f"Host: {self.address}",
                         f"Content-Length: {len(body)}"]
                token = {"token": DOCUMENT["token"], "wrong": DOCUMENT["wrong_token"]}.get(step["auth"])
                if token:
                    lines.append(f"Authorization: Bearer {token}")
                connection = self.connect()
                try:
                    connection.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
                    time.sleep(0.02)
                    connection.sendall(body)
                    connection.shutdown(socket.SHUT_WR)
                    found, _ = read_answer(connection, "PUT")
                finally:
                    connection.close()
                assert found["status"] == step["expect"], (number, found)
                if step.get("stored"):
                    stored = json.loads((self.rank_folder(0) / "incidents.json").read_bytes())
                    assert stored["n"] == number, (number, stored.get("n"))
        elif kind == "stall":
            for _ in range(step["count"]):
                self.stalled.append(self.start_cut(False))
            time.sleep(0.3)
        elif kind == "append":
            path = self.records / f"{self.run}.rank{step['rank']}.jsonl"
            first = DOCUMENT["steps"]
            with path.open("a", encoding="utf-8") as out:
                for number in range(first, first + step["steps"]):
                    out.write(json.dumps(_fill(DOCUMENT["record"], rank=step["rank"], step=number)) + "\n")
            self.wait_stored(first + step["steps"] - 1, ranks=(step["rank"],))
        elif kind == "stop_while_stalled":
            began = time.monotonic()
            self.process.send_signal(signal.SIGTERM)
            assert self.process.wait(30) == 0
            took = time.monotonic() - began
            said = self.process.stderr.read()
            self.process.stdout.close()
            self.process.stderr.close()
            self.process = None
            for connection in self.stalled:
                connection.close()
            self.stalled.clear()
            assert took < step["within"], took
            assert said.count(step["line"]) == 1, said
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
            began = time.monotonic()
            status, _, body = self.send("GET", "/v1/status", auth="none")
            assert time.monotonic() - began < step.get("within", 30), time.monotonic() - began
            assert status == 200
            assert json.loads(body)["judge_intake"] is step["expect"]["judge_intake"]
        elif kind == "report":
            status, _, body = self.send("GET", f"/v1/runs/{self.run}/ranks/{step['rank']}/report", auth="none")
            expect = step["expect"]
            assert status == expect["status"], (status, body)
            if status == 200:
                found = json.loads(body)
                for key in ("last_step", "engine", "attempt_order", "incidents"):
                    if key in expect:
                        assert found.get(key) == expect[key], (key, found)
                if "behind" in expect:
                    assert found.get("behind", False) is expect["behind"], found
                if expect.get("strict"):
                    strict_json(body)
        elif kind == "incidents":
            deadline = time.monotonic() + WAIT
            while True:
                status, _, body = self.send("GET", f"/v1/runs/{self.run}/incidents", auth="none")
                entries = json.loads(body)["incidents"] if status == 200 else None
                found = sorted([i["rank"], i["kind"]] for i in entries) if entries is not None else None
                if found == step["expect"]["kinds"]:
                    if "sentences" in step["expect"]:
                        said = sorted(([i["rank"], i["kind"], i.get("sentence")] for i in entries), key=json.dumps)
                        assert said == step["expect"]["sentences"], said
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


def strict_json(text: bytes) -> object:
    """`text` read as JSON as strictly as the server reads it: valid UTF-8 with no lone surrogate in any string, no
    NaN or infinity, no number a double does not hold."""
    def refuse(constant):
        raise ValueError(f"{constant} is not JSON")

    def number(literal):
        value = float(literal)
        if value in (float("inf"), float("-inf")):
            raise ValueError(f"{literal} is not a number a double holds")
        return value

    found = json.loads(text.decode("utf-8"), parse_constant=refuse, parse_float=number)

    def walk(value):
        if isinstance(value, str):
            value.encode("utf-8")  # a lone surrogate does not encode
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(key)
                walk(item)

    walk(found)
    return found


def read_answer(connection: socket.socket, method: str, rest: bytes = b"") -> tuple[dict, bytes]:
    """One answer read from `connection` by its Content-Length (none for HEAD and 204), and the bytes after it."""
    data = rest
    while b"\r\n\r\n" not in data:
        piece = connection.recv(65536)
        assert piece, f"the connection ended before an answer: {data!r}"
        data += piece
    head, data = data.split(b"\r\n\r\n", 1)
    lines = head.decode().split("\r\n")
    headers = {name.strip().lower(): value.strip() for name, value in (line.split(":", 1) for line in lines[1:])}
    status = int(lines[0].split()[1])
    length = 0 if method == "HEAD" or status == 204 else int(headers.get("content-length", "0"))
    while len(data) < length:
        piece = connection.recv(65536)
        assert piece, "the connection ended inside an answer"
        data += piece
    body, data = data[:length], data[length:]
    code = json.loads(body)["error"]["code"] if body and status >= 400 else None
    return {"status": status, "allow": headers.get("allow"), "code": code, "connection": headers.get("connection")}, data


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


@NEEDS_BINARY
def test_a_client_killed_inside_its_body_frees_the_intake(tmp_path):
    """A judge process killed (SIGKILL) while it sends a body: the next PUT is taken at once (lane 2S, round 2)."""
    case = {"name": "killed", "server": {"token": "ok", "no_detect": True}, "steps": []}
    harness = Harness(tmp_path, case)
    try:
        harness.start("ok")
        host, port = harness.address.rsplit(":", 1)
        body = harness.report_body({"rank": 0})
        script = ("import socket, sys, time\n"
                  f"c = socket.create_connection(({host!r}, {port}))\n"
                  f"c.sendall({harness.report_head(len(body)) + body[:50]!r})\n"
                  "print('sent', flush=True)\n"
                  "time.sleep(60)\n")
        child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
        assert child.stdout.readline().strip() == "sent"
        time.sleep(0.3)
        child.kill()
        child.wait(10)
        child.stdout.close()
        began = time.monotonic()
        harness.do({"do": "put_report", "rank": 0, "expect": {"status": 204}})
        assert time.monotonic() - began < 1.0
        harness.stop()
    finally:
        harness.kill()


def test_every_answer_code_of_the_intake_is_in_a_case():
    """I1 to I7's answers: 204, 400, 401, 403, 404, 405, 409, 413 and 503 each appear in a case."""
    codes = {step["expect"]["status"] for case in DOCUMENT["cases"] for step in case.get("steps", ())
             if step["do"] in ("put_report", "put_cross_rank", "request", "declared_length")}
    assert codes == {204, 400, 401, 403, 404, 405, 409, 413, 503}
    cut = {step["expect"]["status"] for case in DOCUMENT["cases"] for step in case.get("steps", ())
           if step["do"] == "cut_body" and "expect" in step}
    assert cut == {400, 408}


def test_the_cases_are_what_make_cases_writes(tmp_path):
    """cases.json is written by make_cases.py, never by hand."""
    copy = tmp_path / "make_cases.py"
    shutil.copy(CASES_FILE.with_name("make_cases.py"), copy)
    subprocess.run([sys.executable, str(copy)], check=True)
    assert json.loads((tmp_path / "cases.json").read_text(encoding="utf-8")) == DOCUMENT
