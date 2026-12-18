"""Hatchling build hook: the platform wheel of `tensorquill` carries the `tensorquill-server` program.

A wheel build compiles the crate with `cargo build --locked` and puts the program in the wheel's scripts
(`tensorquill-<version>.data/scripts/tensorquill-server`), so pip installs it beside the interpreter, where
`judge.find_binary` looks. The wheel is tagged for the target cargo built for (`CARGO_BUILD_TARGET`, else rustc's
host): `py3-none-macosx_11_0_<arch>` (`MACOSX_DEPLOYMENT_TARGET`, 11.0 when unset, is passed to cargo and named in
the tag) or `py3-none-linux_<arch>` for glibc Linux, which `auditwheel repair` retags `manylinux_2_17_<arch>` in the
manylinux2014 image after reading the program's symbol versions. Any other target is refused.

- `TENSORQUILL_BUILD_SKIP_SERVER=1` builds the `py3-none-any` wheel without the program, for every platform the
  server is not built for.
- `TENSORQUILL_BUILD_CARGO_PROFILE` names the cargo profile (`release` when unset; `dev` for a quick local build).

An editable install (`pip install -e sdk`) never compiles: the tests find the program in `server/target`.

The crate is at `../server` in the repository and at `server/` in the sdist, which carries it with
`Cargo.lock`, the page's files and `rust-toolchain.toml`.
"""
import json
import os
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
        program, tag = self._build_program()
        build_data["shared_scripts"][str(program)] = PROGRAM
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag}"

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
        env = dict(os.environ)
        rustc = shutil.which("rustc", path=str(Path(cargo).parent)) or "rustc"
        target = env.get("CARGO_BUILD_TARGET") or host_target(
            subprocess.run([rustc, "-vV"], cwd=crate, env=env, stdout=subprocess.PIPE, check=True).stdout.decode())
        if target.endswith("-apple-darwin"):
            env.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_TARGET)
        try:
            tag = platform_tag(target, env.get("MACOSX_DEPLOYMENT_TARGET"))
        except ValueError as error:
            self.app.abort(str(error))
        profile = os.environ.get(PROFILE_ENV) or "release"
        self.app.display_waiting(f"Building {PROGRAM} for {target} with cargo (profile {profile})...")
        done = subprocess.run(
            [cargo, "build", "--locked", "--profile", profile, "--bin", PROGRAM, "--message-format=json-render-diagnostics"],
            cwd=crate, env=env, stdout=subprocess.PIPE, check=True,
        )
        for line in done.stdout.decode().splitlines():
            message = json.loads(line)
            if message.get("reason") == "compiler-artifact" and message.get("executable"):
                return Path(message["executable"]), tag
        self.app.abort(f"cargo built no {PROGRAM} executable")


def host_target(rustc_version: str) -> str:
    """The `host:` line of `rustc -vV`: the target cargo builds for when none is given."""
    for line in rustc_version.splitlines():
        if line.startswith("host: "):
            return line.split(": ", 1)[1].strip()
    raise ValueError(f"rustc -vV printed no host line: {rustc_version!r}")


def platform_tag(target: str, macos: str | None = None) -> str:
    """The wheel's platform tag for a program built for the Rust `target`."""
    arch, _, system = target.partition("-")
    if system == "apple-darwin" and arch in ("aarch64", "x86_64"):
        major, minor = (macos or MACOS_TARGET).split(".")[:2]
        return f"macosx_{major}_{minor if int(major) < 11 else 0}_{'arm64' if arch == 'aarch64' else arch}"
    if system == "unknown-linux-gnu" and arch in ("aarch64", "x86_64"):
        return f"linux_{arch}"
    raise ValueError(f"the {PROGRAM} wheel is built for Linux (glibc) and macOS on x86_64 and aarch64, not {target}; "
                     f"set {SKIP_ENV}=1 to build the wheel without the program")
