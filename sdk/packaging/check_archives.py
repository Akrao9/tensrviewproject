"""Check what a built tensorquill wheel and sdist actually contain.

    python packaging/check_archives.py <dist-dir>

Fails (exit 1) if tests, examples, experiments or bytecode ship, if either archive names a license
or holds a license file (the project has chosen none while it is in development), if the wheel's
dist-info lacks exactly one METADATA (or the sdist exactly one PKG-INFO), or if the metadata carries
author, maintainer or URL fields the project owner has not chosen yet, or if the wheel requires anything of every
install or holds the `tensorquill-server` requirement anywhere but its `server` extra, by a version range.
"""
import re
import sys
import tarfile
import zipfile
from pathlib import Path

LICENSE_NAME = re.compile(r"(?i)^(licen[sc]e|copying|notice)")
FORBIDDEN_TOP = {"tests", "test", "examples", "experiments", "server", "docs"}
problems: list[str] = []


def check(ok: bool, message: str) -> None:
    if not ok:
        problems.append(message)


def check_metadata(text: str, where: str) -> None:
    header = text.split("\n\n", 1)[0]
    check(not re.search(r"^(License-Expression|License|License-File):", header, re.M), f"{where}: names a license; the project names none while it is in development")
    check(not re.search(r"^(Author|Author-email|Maintainer|Maintainer-email|Project-URL|Home-page|Download-URL):", header, re.M), f"{where}: has author, maintainer or URL fields")
    check(not re.search(r"^Classifier: License ::", header, re.M), f"{where}: has a License classifier")


dist = Path(sys.argv[1])
wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
check(len(wheels) == 1 and len(sdists) == 1, f"expected exactly one wheel and one sdist in {dist}, found {len(wheels)} and {len(sdists)}")

if wheels:
    with zipfile.ZipFile(wheels[0]) as z:
        names = z.namelist()
        print(f"wheel {wheels[0].name}: {len(names)} files")
        distinfo = {n.split("/", 1)[0] for n in names if ".dist-info/" in n}
        check(len(distinfo) == 1, f"wheel: expected one dist-info directory, found {distinfo}")
        for n in names:
            top = n.split("/", 1)[0]
            check(top == "tensorquill" or top in distinfo, f"wheel: unexpected top-level entry {n}")
            check("__pycache__" not in n and not n.endswith((".pyc", ".pyo")), f"wheel: bytecode shipped: {n}")
        info = next(iter(distinfo)) if len(distinfo) == 1 else "<dist-info>"
        for n in names:
            check(not n.startswith(f"{info}/licenses/") and not LICENSE_NAME.match(n.rsplit("/", 1)[-1]), f"wheel: holds a license file: {n}")
        # Exactly one metadata record, at the dist-info's top: pip reads that file and no other.
        meta = [n for n in names if n == f"{info}/METADATA"]
        check(len(meta) == 1, f"wheel: expected exactly one {info}/METADATA, found {len(meta)}")
        if meta:
            check_metadata(z.read(meta[0]).decode(), "wheel METADATA")
            # The server package by a version range, on every platform: no marker after it.
            header = z.read(meta[0]).decode().split("\n\n", 1)[0]
            required = re.findall(r"^Requires-Dist: (tensorquill-server\b.*)$", header, re.M)
            server = re.fullmatch(r"(tensorquill-server[^;]*); extra == \"server\"", required[0]) if len(required) == 1 else None
            check(server is not None and ">=" in server.group(1) and "<" in server.group(1),
                  f"wheel METADATA: expected one tensorquill-server requirement with a version range and no marker but "
                  f"extra == \"server\", found {required}")
            every = [r for r in re.findall(r"^Requires-Dist: (.+)$", header, re.M) if not re.search(r";\s*extra ==", r)]
            check(not every, f"wheel METADATA: the package must require nothing; requirements of every install: {every}")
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
            check("__pycache__" not in n and not n.endswith((".pyc", ".pyo")), f"sdist: bytecode shipped: {n}")
        for needed in ["README.md", "pyproject.toml", "PKG-INFO", "src/tensorquill/__init__.py"]:
            check(f"{root}/{needed}" in names, f"sdist: {needed} missing")
        for n in names:
            check(not LICENSE_NAME.match(n.rsplit("/", 1)[-1]), f"sdist: holds a license file: {n}")
        pkg_info = [n for n in names if n == f"{root}/PKG-INFO"]
        check(len(pkg_info) <= 1, f"sdist: expected exactly one {root}/PKG-INFO, found {len(pkg_info)}")
        if pkg_info:
            check_metadata(t.extractfile(f"{root}/PKG-INFO").read().decode(), "sdist PKG-INFO")

if problems:
    print("\n".join(f"FAIL: {p}" for p in problems))
    sys.exit(1)
print("archive contents OK")
