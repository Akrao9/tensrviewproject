"""Check a Linux tensorquill-server wheel's platform tag against what auditwheel reads in its program.

    python manylinux_tag.py <tensorquill_server-*-manylinux*.whl>

Runs auditwheel show --json on the wheel (auditwheel must be installed for the Python running this; it reads the
program under .data/scripts as it reads a library) and fails (exit 1) when:

- a platform tag in the file name claims an older glibc than the symbol versions the program uses allow (a
  manylinux_2_17 tag on a program that needs GLIBC_2.28, say), or names another architecture;
- the program needs a shared library outside the manylinux policy (auditwheel's overall tag is then linux_*);
- auditwheel finds no program at all, or a tag it cannot read.

auditwheel show itself exits 0 in each of these cases: it says what tag the wheel is consistent with, and leaves the
comparison to the reader. That is what this does. It prints the wheel's tags and the glibc floor auditwheel read.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

# PEP 600 names, and the legacy aliases of PEP 513, 571 and 599 with the glibc each stands for.
MANYLINUX = re.compile(r"manylinux_(\d+)_(\d+)_(\w+)")
LEGACY = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}


def glibc_of(tag: str):
    """(major, minor, arch) of a manylinux platform tag, or None for any other tag."""
    found = MANYLINUX.fullmatch(tag)
    if found:
        return int(found.group(1)), int(found.group(2)), found.group(3)
    name, _, arch = tag.partition("_")
    if name in LEGACY and arch:
        return (*LEGACY[name], arch)
    return None


def platform_tags(wheel_name: str) -> list:
    """The platform tags of a wheel's file name (its last field, a dot-separated set)."""
    return wheel_name[: -len(".whl")].split("-")[-1].split(".")


def problems(wheel_name: str, report: dict) -> list:
    """What is wrong with the tags of the wheel named wheel_name, given auditwheel show --json's report on it; empty
    when nothing is."""
    found = []
    if report.get("pure"):
        found.append("auditwheel finds no program or library in it")
    overall = glibc_of(str(report.get("overall_tag", "")))
    if overall is None:
        found.append(f"auditwheel's tag is {report.get('overall_tag')!r}, no manylinux tag")
    if report.get("external_libs"):
        found.append(f"it needs shared libraries outside the manylinux policy: {sorted(report['external_libs'])}")
    for tag in platform_tags(wheel_name):
        claimed = glibc_of(tag)
        if claimed is None:
            found.append(f"its file name's tag {tag} is no manylinux tag")
        elif overall is not None and claimed[2] != overall[2]:
            found.append(f"its file name's tag {tag} names {claimed[2]}, auditwheel read {overall[2]}")
        elif overall is not None and claimed[:2] < overall[:2]:
            found.append(f"its file name's tag {tag} promises glibc {claimed[0]}.{claimed[1]}, and its program "
                         f"needs {overall[0]}.{overall[1]} (auditwheel: {report['overall_tag']})")
    return found


def main(argv: list) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    wheel = Path(argv[0])
    done = subprocess.run([sys.executable, "-m", "auditwheel", "show", "--json", str(wheel)], capture_output=True,
                          text=True)
    if done.returncode != 0:
        print(f"manylinux_tag: auditwheel show failed ({done.returncode}):\n{done.stdout}{done.stderr}", file=sys.stderr)
        return 1
    report = json.loads(done.stdout)
    found = problems(wheel.name, report)
    for line in found:
        print(f"manylinux_tag: {wheel.name}: {line}", file=sys.stderr)
    if found:
        return 1
    overall = glibc_of(report["overall_tag"])
    print(f"{wheel.name}: tags {', '.join(platform_tags(wheel.name))}; auditwheel reads {report['overall_tag']} "
          f"(glibc {overall[0]}.{overall[1]} or newer), no library outside the policy")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
