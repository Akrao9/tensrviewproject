"""Hatchling build hook: the platform wheel of `tensorquill` carries the `tensorquill-server` program.

A wheel build compiles the crate with cargo (`--locked`) and puts the program in the wheel's scripts
(`tensorquill-<version>.data/scripts/tensorquill-server`), so pip installs it beside the interpreter, where
`judge.find_binary` looks; the wheel is then tagged `py3-none-<platform>`. Two environment switches:

- `TENSORQUILL_BUILD_SKIP_SERVER=1` builds the `py3-none-any` wheel without the program, for platforms the server
  is not built for.
- `TENSORQUILL_BUILD_CARGO_PROFILE` names the cargo profile (`release` when unset; `dev` for a quick local build).

An editable install (`pip install -e sdk`) never compiles: the tests find the program in `server/target`.

The crate is at `../server` in the repository and at `server/` in the sdist, which carries it with
`Cargo.lock`, the page's files and `rust-toolchain.toml`.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

SKIP_ENV = "TENSORQUILL_BUILD_SKIP_SERVER"
PROFILE_ENV = "TENSORQUILL_BUILD_CARGO_PROFILE"
PROGRAM = "tensorquill-server"
MACOS_TARGET = "11.0"


class ServerBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel" or version == "editable":
            return
        if os.environ.get(SKIP_ENV, "").lower() in ("1", "true"):
            return
        program = self._build_program()
        build_data["shared_scripts"][str(program)] = PROGRAM
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{_platform_tag()}"

    def _crate(self):
        root = Path(self.root)
        for crate in (root / "server", root.parent / "server"):
            if (crate / "Cargo.toml").is_file():
                return crate
        self.app.abort(f"no server crate (Cargo.toml) in {root / 'server'} or {root.parent / 'server'}; "
                       f"set {SKIP_ENV}=1 to build the wheel without the program")

    def _build_program(self):
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
        if not Path(cargo).is_file():
            self.app.abort(f"cargo was not found: the {PROGRAM} program needs Rust (https://rustup.rs), or set "
                           f"{SKIP_ENV}=1 to build the wheel without it")
        crate = self._crate()
        profile = os.environ.get(PROFILE_ENV) or "release"
        env = dict(os.environ)
        if sys.platform == "darwin":
            env.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_TARGET)
        self.app.display_waiting(f"Building {PROGRAM} with cargo (profile {profile})...")
        done = subprocess.run(
            [cargo, "build", "--locked", "--profile", profile, "--bin", PROGRAM, "--message-format=json-render-diagnostics"],
            cwd=crate, env=env, stdout=subprocess.PIPE, check=True,
        )
        for line in done.stdout.decode().splitlines():
            message = json.loads(line)
            if message.get("reason") == "compiler-artifact" and message.get("executable"):
                return Path(message["executable"])
        self.app.abort(f"cargo built no {PROGRAM} executable")


def _platform_tag():
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        major, minor = (os.environ.get("MACOSX_DEPLOYMENT_TARGET") or MACOS_TARGET).split(".")[:2]
        return f"macosx_{major}_{minor if int(major) < 11 else 0}_{machine}"
    return f"linux_{machine}"
