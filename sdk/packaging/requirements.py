"""Print what tensorquill requires with the extras named, one requirement per line, without `tensorquill-server`.

    python packaging/requirements.py [extra ...]                     # from pyproject.toml
    python packaging/requirements.py --wheel <tensorquill-*.whl> [extra ...]   # from a built wheel's metadata

The package requires the server program, `tensorquill-server`, and pyarrow, which `serve` and the sender read and write
with, so that one `pip install tensorquill` brings what the server needs (since Dec 14, 2026); torch is the `torch`
extra. The output is the package's own requirements but the server, then those of the extras named, `torch` included
only when it is named.

A stopgap, to be deleted with its callers' two-step installs: `tensorquill-server` is not on PyPI before the first
release, so `pip install tensorquill` (or `-e .`) cannot resolve it yet. CI and the wheel smoke
test install these lines and then the package itself with `--no-deps`. Both modes fail (exit 1) unless the package's
own requirements hold the one `tensorquill-server` requirement, a version range with no marker, and no extra names
it, so the two-step install cannot hide that it was dropped or moved into an extra.
"""
import re
import sys
import tomllib
import zipfile
from pathlib import Path

SERVER = "tensorquill-server"


def name_of(requirement: str) -> str:
    return re.split(r"[\s\[<>=!~;(]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def check_server(required: list[str], extras: dict[str, list[str]], where: str) -> None:
    """Exit 1 unless the package's own requirements hold exactly one `tensorquill-server` requirement, with a version
    range and no marker, and no extra names it."""
    server = [r for r in required if name_of(r) == SERVER]
    elsewhere = [f"{r} (extra {name})" for name, listed in extras.items() for r in listed if name_of(r) == SERVER]
    if len(server) != 1 or ";" in server[0] or not re.search(r">=", server[0]) or "<" not in server[0] or elsewhere:
        sys.exit(f"{where}: expected one `{SERVER}` requirement with a version range and no marker, among the "
                 f"package's own requirements alone; found {server} there and {elsewhere} in the extras")


def listed(required: list[str], extras: dict[str, list[str]], chosen: list[str], where: str) -> list[str]:
    check_server(required, extras, where)
    lines = list(required)
    for extra in chosen:
        if extra not in extras:
            sys.exit(f"{where}: no extra named {extra!r}")
        lines += extras[extra]
    return [line for line in lines if name_of(line) != SERVER]


def from_pyproject(chosen: list[str]) -> list[str]:
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with path.open("rb") as fh:
        project = tomllib.load(fh)["project"]
    return listed(list(project.get("dependencies", [])), dict(project.get("optional-dependencies", {})), chosen,
                  str(path))


def from_wheel(wheel: str, chosen: list[str]) -> list[str]:
    """The wheel's own requirements and those of the extras named. A requirement of an extra is written
    `<requirement>; extra == "<name>"` in the metadata, as setuptools writes it, and is listed without that marker."""
    with zipfile.ZipFile(wheel) as z:
        [metadata] = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        header = z.read(metadata).decode().split("\n\n", 1)[0]
    required: list[str] = []
    extras: dict[str, list[str]] = {name: [] for name in re.findall(r"^Provides-Extra: (.+)$", header, re.M)}
    for line in re.findall(r"^Requires-Dist: (.+)$", header, re.M):
        found = re.fullmatch(r"(.+?)\s*;\s*extra\s*==\s*[\"']([^\"']+)[\"']\s*", line)
        if found:
            extras.setdefault(found.group(2), []).append(found.group(1))
        else:
            required.append(line)
    return listed(required, extras, chosen, wheel)


if __name__ == "__main__":
    args = sys.argv[1:]
    for line in from_wheel(args[1], args[2:]) if args[:1] == ["--wheel"] else from_pyproject(args):
        print(line)
