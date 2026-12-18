"""Check what a built tensorquill wheel and sdist actually contain.

    python packaging/check_archives.py <dist-dir>

The wheel is the `py3-none-any` one or a platform one (which also holds `.data/scripts/tensorquill-server`), and the
sdist is the one a platform wheel is built from: it must carry the hook, the toolchain pin and the crate cargo builds
the program from (Cargo.toml, Cargo.lock, src/, the page's files in ui/), and none of the crate's tests, examples or
build output. Fails (exit 1) if tests, examples, experiments or bytecode ship, if either license file is missing
or differs between the two archives, if the wheel's dist-info lacks exactly one METADATA (or the
sdist exactly one PKG-INFO), if the metadata lacks the dual license expression, or if it carries
author or maintainer fields the project owner has not chosen yet, or if the wheel requires anything of every
install but pyarrow, or names `tensorquill-server`, a program in the wheel and no distribution, in any requirement.
"""
import re
import sys
import tarfile
import zipfile
from pathlib import Path

LICENSES = ["LICENSE-APACHE", "LICENSE-MIT"]
FORBIDDEN_TOP = {"tests", "test", "examples", "experiments", "docs"}
FORBIDDEN_SERVER = {"target", "tests", "examples", "fuzz", "packaging"}
SDIST_CRATE = ["hatch_build.py", "rust-toolchain.toml", "server/Cargo.toml", "server/Cargo.lock", "server/src/main.rs",
               "server/ui/index.html"]
problems: list[str] = []


def check(ok: bool, message: str) -> None:
    if not ok:
        problems.append(message)


def check_metadata(text: str, where: str) -> None:
    header = text.split("\n\n", 1)[0]
    check(re.search(r"^License-Expression: Apache-2\.0 OR MIT$", header, re.M) is not None, f"{where}: License-Expression is not 'Apache-2.0 OR MIT'")
    check(sorted(re.findall(r"^License-File: (.+)$", header, re.M)) == LICENSES, f"{where}: License-File lines are not exactly {LICENSES}")
    check(not re.search(r"^(Author|Author-email|Maintainer|Maintainer-email):", header, re.M), f"{where}: has author or maintainer fields")
    check(not re.search(r"^Classifier: License ::", header, re.M), f"{where}: has a License classifier")


dist = Path(sys.argv[1])
wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
check(len(wheels) == 1 and len(sdists) == 1, f"expected exactly one wheel and one sdist in {dist}, found {len(wheels)} and {len(sdists)}")
wheel_licenses: dict[str, bytes] = {}
sdist_licenses: dict[str, bytes] = {}

if wheels:
    with zipfile.ZipFile(wheels[0]) as z:
        names = z.namelist()
        print(f"wheel {wheels[0].name}: {len(names)} files")
        distinfo = {n.split("/", 1)[0] for n in names if ".dist-info/" in n}
        check(len(distinfo) == 1, f"wheel: expected one dist-info directory, found {distinfo}")
        for n in names:
            if n.endswith("/"):
                continue  # a folder entry, as auditwheel's repair writes them
            top = n.split("/", 1)[0]
            program = len(distinfo) == 1 and n == f"{next(iter(distinfo))[: -len('.dist-info')]}.data/scripts/tensorquill-server"
            check(top == "tensorquill" or top in distinfo or program, f"wheel: unexpected top-level entry {n}")
            check("__pycache__" not in n and not n.endswith((".pyc", ".pyo")), f"wheel: bytecode shipped: {n}")
        info = next(iter(distinfo)) if len(distinfo) == 1 else "<dist-info>"
        for lic in LICENSES:
            member = f"{info}/licenses/{lic}"
            check(member in names, f"wheel: {member} missing")
            if member in names:
                wheel_licenses[lic] = z.read(member)
        # Exactly one metadata record, at the dist-info's top: pip reads that file and no other.
        meta = [n for n in names if n == f"{info}/METADATA"]
        check(len(meta) == 1, f"wheel: expected exactly one {info}/METADATA, found {len(meta)}")
        if meta:
            check_metadata(z.read(meta[0]).decode(), "wheel METADATA")
            header = z.read(meta[0]).decode().split("\n\n", 1)[0]
            required = re.findall(r"^Requires-Dist: (.+)$", header, re.M)
            server = [r for r in required if re.match(r"tensorquill[-_.]server\b", r, re.I)]
            check(not server, f"wheel METADATA: a requirement names tensorquill-server, a program in the wheel: {server}")
            every = [r for r in required if not re.search(r";\s*extra ==", r)]
            check([re.split(r"[<>=!~ ;]", r, maxsplit=1)[0] for r in every] == ["pyarrow"],
                  f"wheel METADATA: the package must require pyarrow alone; its requirements of every install: {every}")
        scripts = [n for n in names if n == f"{info}/entry_points.txt"]
        entry_points = z.read(scripts[0]).decode() if scripts else ""
        for script in ("tensorquill = tensorquill.evidence:main", "tensorquill-mcp = tensorquill.mcp_server:main"):
            check(script in entry_points, f"wheel: console script `{script}` missing")

if sdists:
    with tarfile.open(sdists[0]) as t:
        names = t.getnames()
        print(f"sdist {sdists[0].name}: {len(names)} entries")
        root = names[0].split("/", 1)[0]
        for n in names:
            parts = n.split("/")
            check(parts[0] == root, f"sdist: entry outside {root}/: {n}")
            check(len(parts) < 2 or parts[1] not in FORBIDDEN_TOP, f"sdist: ships {n}")
            check(len(parts) < 3 or parts[1] != "server" or parts[2] not in FORBIDDEN_SERVER, f"sdist: ships {n}")
            check("__pycache__" not in n and not n.endswith((".pyc", ".pyo")), f"sdist: bytecode shipped: {n}")
        for needed in [*LICENSES, "README.md", "pyproject.toml", "PKG-INFO", "src/tensorquill/__init__.py", *SDIST_CRATE]:
            check(f"{root}/{needed}" in names, f"sdist: {needed} missing")
        for lic in LICENSES:
            if f"{root}/{lic}" in names:
                sdist_licenses[lic] = t.extractfile(f"{root}/{lic}").read()
        pkg_info = [n for n in names if n == f"{root}/PKG-INFO"]
        check(len(pkg_info) <= 1, f"sdist: expected exactly one {root}/PKG-INFO, found {len(pkg_info)}")
        if pkg_info:
            check_metadata(t.extractfile(f"{root}/PKG-INFO").read().decode(), "sdist PKG-INFO")

for lic in LICENSES:
    check(wheel_licenses.get(lic) == sdist_licenses.get(lic), f"{lic} differs between the wheel and the sdist")
    check(len(wheel_licenses.get(lic, b"")) > 500, f"{lic} is missing or truncated")
check(b"Apache License" in wheel_licenses.get("LICENSE-APACHE", b"") and b"Version 2.0, January 2004" in wheel_licenses.get("LICENSE-APACHE", b""), "LICENSE-APACHE is not the Apache-2.0 text")
check(b"Copyright (c) 2026 TensorQuill contributors" in wheel_licenses.get("LICENSE-MIT", b""), "LICENSE-MIT lacks the project copyright line")

if problems:
    print("\n".join(f"FAIL: {p}" for p in problems))
    sys.exit(1)
print("archive contents OK")
