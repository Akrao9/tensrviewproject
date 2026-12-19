"""Check what a built tensorquill sdist contains, and that its license files are the wheel's.

    python packaging/check_archives.py <dist-dir>

The folder holds one wheel and one sdist. The sdist is the one the platform wheels are built from: it must carry the
hook, the toolchain pin and the crate cargo builds the program from (Cargo.toml, Cargo.lock, src/, the page's files in
ui/), and none of the crate's tests, examples or build output. Fails (exit 1) if tests, examples, experiments or
bytecode ship in the sdist, if it lacks exactly one PKG-INFO, if that lacks the dual license expression or carries
author or maintainer fields the project owner has not chosen yet or a License classifier, or if either license file is
missing, truncated, or differs between the two archives, and if either archive lacks one of PACKAGE_FILES (the package's
sub-folders and the modules in them). The wheel itself (its contents, metadata, requirements and console scripts) is
checked by packaging/check_wheel.py, which every job that runs this also runs on the wheel.
"""
import re
import sys
import tarfile
import zipfile
from pathlib import Path

LICENSES = ["LICENSE-APACHE", "LICENSE-MIT"]
FORBIDDEN_TOP = {"tests", "test", "examples", "experiments", "docs"}
FORBIDDEN_SERVER = {"target", "tests", "examples", "fuzz", "packaging"}
PACKAGE_FILES = ["tensorquill/integrations/__init__.py", "tensorquill/integrations/accelerator.py",
                 "tensorquill/integrations/huggingface.py", "tensorquill/integrations/lightning.py",
                 "tensorquill/integrations/olmo_core.py", "tensorquill/readers/__init__.py",
                 "tensorquill/readers/olmo_core.py"]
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
        for needed in PACKAGE_FILES:
            check(needed in names, f"wheel: {needed} missing")
        for lic in LICENSES:
            member = next((n for n in names if n.endswith(f".dist-info/licenses/{lic}")), None)
            if member:
                wheel_licenses[lic] = z.read(member)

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
        for needed in [*LICENSES, "README.md", "pyproject.toml", "PKG-INFO", "src/tensorquill/__init__.py",
                       *(f"src/{name}" for name in PACKAGE_FILES), *SDIST_CRATE]:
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
