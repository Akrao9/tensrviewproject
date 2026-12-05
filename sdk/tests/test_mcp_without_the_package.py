"""The MCP server without the `mcp` package: one line naming the extra, and exit code 2.

The server runs on the MCP Python SDK since Dec 4, 2026 (lane M of the wave-1 build), which is an extra of its own
(`tensorquill[mcp]`), imported only inside `main`. These tests hide the package from a child interpreter with an
import hook, so they hold the same thing whether the package is installed or not, and run in the plain CI jobs:

- `python -m tensorquill.mcp_server PATH` prints one line to standard error and exits with code 2, before it
  reads its standard input, and prints nothing on its standard output;
- `--help` still works, and the module imports, so the pure functions the in-process tests call need no package;
- an `mcp` outside the range the extra declares (an mcp 1.x, which imports, or a 2.4 not yet read) is refused the
  same way, in one line naming the extra and the version found, before any import of it can fail.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from test_mcp_server import child_env
from test_mcp_wire_fixture import CAPTURE

LINE = "tensorquill: the MCP server needs the mcp package: pip install 'tensorquill[mcp]'"

# Run the module as `python -m` runs it, with every import of `mcp` (or a module under it) refused as a
# missing package is refused.
HIDDEN = textwrap.dedent("""
    import runpy, sys

    class Hide:
        def find_spec(self, name, path=None, target=None):
            if name == "mcp" or name.startswith("mcp."):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Hide())
    sys.argv = ["tensorquill.mcp_server", *sys.argv[1:]]
    runpy.run_module("tensorquill.mcp_server", run_name="__main__", alter_sys=True)
""")


def _run(*arguments: str, tmp_path) -> subprocess.CompletedProcess:
    env = {**child_env(), "PYTHONWARNINGS": "ignore:Failed to initialize NumPy"}
    return subprocess.run([sys.executable, "-c", HIDDEN, *arguments], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, cwd=tmp_path, env=env, timeout=120)


def test_without_the_package_the_server_says_so_in_one_line_and_exits_with_code_2(tmp_path):
    done = _run(str(CAPTURE), tmp_path=tmp_path)
    assert (done.returncode, done.stdout, done.stderr) == (2, "", LINE + "\n")
    assert list(tmp_path.iterdir()) == []


def test_without_the_package_help_and_the_pure_functions_still_work(tmp_path):
    done = _run("--help", tmp_path=tmp_path)
    assert done.returncode == 0 and "MCP server" in done.stdout and done.stderr == "", done.stderr
    code = HIDDEN.replace('runpy.run_module("tensorquill.mcp_server", run_name="__main__", alter_sys=True)', textwrap.dedent("""
        from tensorquill import mcp_server
        reply = mcp_server.call_tool(mcp_server.Source(sys.argv[1]), 1, {"name": "list_incidents", "arguments": {}})
        assert reply["result"]["isError"] is False, reply
        assert "mcp" not in sys.modules
        print(len(mcp_server.TOOLS))
    """))
    env = {**child_env(), "PYTHONWARNINGS": "ignore:Failed to initialize NumPy"}
    done = subprocess.run([sys.executable, "-c", code, str(CAPTURE)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          cwd=tmp_path, env=env, timeout=120)
    assert (done.returncode, done.stdout, done.stderr) == (0, "6\n", ""), done.stderr[-2000:]


def _fake_mcp(folder, version: str):
    """A package named `mcp` at `version`, found before the installed one: a module that imports and a distribution
    record that says the version, as an installed mcp 1.x would have."""
    (folder / "mcp").mkdir(parents=True)
    (folder / "mcp" / "__init__.py").write_text("", encoding="utf-8")
    info = folder / f"mcp-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: mcp\nVersion: {version}\n", encoding="utf-8")


@pytest.mark.parametrize("version", ["1.9.4", "2.4.0"])
def test_an_mcp_outside_the_extras_range_is_refused_in_one_line_naming_the_version(version, tmp_path):
    _fake_mcp(tmp_path / "site", version)
    env = {**child_env(), "PYTHONWARNINGS": "ignore:Failed to initialize NumPy"}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "site"), env["PYTHONPATH"]])
    (tmp_path / "cwd").mkdir()
    done = subprocess.run([sys.executable, "-m", "tensorquill.mcp_server", str(CAPTURE)], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, cwd=tmp_path / "cwd", env=env, timeout=120)
    assert (done.returncode, done.stdout) == (2, ""), done.stderr[-2000:]
    [line] = done.stderr.splitlines()
    assert line.startswith("tensorquill: the MCP server needs the mcp package") and "pip install 'tensorquill[mcp]'" in line
    assert f"mcp {version}" in line and ">=2.3.0,<2.4" in line, line
