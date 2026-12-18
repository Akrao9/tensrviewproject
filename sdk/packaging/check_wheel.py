"""Check one built tensorquill wheel, which one pip installed, or the set of files to upload. Standard library only.

    python check_wheel.py wheel <file.whl> <platform>
    python check_wheel.py installed <platform>
    python check_wheel.py release <folder>

<platform> is one of: manylinux_2_17_x86_64, manylinux_2_17_aarch64, macosx_arm64, any.

`wheel` checks the file: its tags; every field of its file name (distribution, version, interpreter, ABI and platform
tags) against METADATA and WHEEL, since the name is what pip and PyPI read (a build tag is refused, as the release
builds none); its version against Cargo.toml's (in a checkout) and the `__version__` written in the wheel's own
tensorquill/__init__.py; both license files and the license expression; that it requires pyarrow alone of every
install and that nothing in it names `tensorquill-server` as a requirement; the two console scripts; that it holds the
package and, for a platform, the program `tensorquill-<version>.data/scripts/tensorquill-server`, executable, and for
`any` no program. Where the program can run on this machine (its platform is this one's), it must report the protocol
of the wheel's own judge.py and `tensorquill-server <the wheel's version>`. There, for a Linux wheel, it also reads
the program's own GLIBC symbol versions with `objdump`, when that is on PATH (manylinux_tag.py reads them anywhere).

`installed` checks the environment it is run in: the tag in the installed WHEEL file says which wheel pip chose, and
the program is, or for `any` is not, in the scripts directory; one that is there must report the installed package's
protocol and version. It is how a job with every wheel on offer shows that pip took the right one.

`release` checks the folder of files the upload job is given: one wheel for each platform above and one sdist, all of
one version, each wheel passing `wheel`, no file of a distribution named `tensorquill-server` (it is a program in the
wheels, never a project of its own), and none over PyPI's limit of 100 MB a file. It prints each file's size.
"""

import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path

DISTRIBUTION = "tensorquill"
PROGRAM = "tensorquill-server"
LICENSES = {"LICENSE-APACHE", "LICENSE-MIT"}
SCRIPTS = {"tensorquill = tensorquill.evidence:main", "tensorquill-mcp = tensorquill.mcp_server:main"}
MAX_BYTES = 100 * 1000 * 1000
# The tags each platform's wheel may carry. `manylinux2014` is the older name of `manylinux_2_17`
# (PEP 600), and auditwheel writes both. Anything else, such as `manylinux_2_28` or `linux`, fails.
ALLOWED = {
    "manylinux_2_17_x86_64": {"py3-none-manylinux_2_17_x86_64", "py3-none-manylinux2014_x86_64"},
    "manylinux_2_17_aarch64": {"py3-none-manylinux_2_17_aarch64", "py3-none-manylinux2014_aarch64"},
    "any": {"py3-none-any"},
}
PLATFORMS = (*ALLOWED, "macosx_arm64")
MAC = re.compile(r"py3-none-macosx_1[1-9]_\d+_arm64")
# PEP 427: {distribution}-{version}(-{build tag})?-{python tag}-{abi tag}-{platform tag}.whl, where
# a tag may be a dot-separated set ("compressed tag set") and a build tag starts with a digit.
WHEEL_NAME = re.compile(r"(?P<name>[^-]+)-(?P<version>[^-]+)(?:-(?P<build>\d[^-]*))?"
                        r"-(?P<python>[^-]+)-(?P<abi>[^-]+)-(?P<platform>[^-]+)\.whl")
GLIBC_FLOOR = (2, 17)


def fail(message: str) -> None:
    raise SystemExit(f"check_wheel: {message}")


def check_tags(tags: set, platform: str, where: str) -> None:
    if platform == "macosx_arm64":
        ok = bool(tags) and all(MAC.fullmatch(t) for t in tags)
    else:
        required = f"py3-none-{platform}"
        ok = required in tags and tags <= ALLOWED[platform]
    if not ok:
        fail(f"{where}: tags {sorted(tags)} are not those of a {platform} wheel")


def normalize(name: str) -> str:
    """A distribution name as PEP 503 compares names (`tensorquill_server` is `tensorquill-server`)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def check_file_name(path: Path, dist_info: str, name: list, version: list, tags: set) -> None:
    """Every field of the file name against the dist-info directory, METADATA and WHEEL."""
    match = WHEEL_NAME.fullmatch(path.name)
    if not match:
        fail(f"{path.name}: not a wheel file name (distribution-version-python-abi-platform.whl)")
    field = match.groupdict()
    if field["build"] is not None:
        fail(f"{path.name}: file name has the build tag {field['build']}; the release builds none")
    if len(name) != 1 or normalize(field["name"]) != normalize(name[0]):
        fail(f"{path.name}: file name distribution {field['name']!r} is not METADATA's Name {name}")
    if len(version) != 1 or field["version"] != version[0]:
        fail(f"{path.name}: file name version {field['version']!r} is not METADATA's Version {version}")
    folder = dist_info[: -len(".dist-info")].rsplit("-", 1)
    if len(folder) != 2 or normalize(folder[0]) != normalize(field["name"]) or folder[1] != field["version"]:
        fail(f"{path.name}: dist-info directory {dist_info} does not match the file name's "
             f"{field['name']}-{field['version']}")
    triples = [tuple(tag.split("-")) for tag in tags]
    for index, part in enumerate(("python", "abi", "platform")):
        named, inside = set(field[part].split(".")), {t[index] for t in triples if len(t) == 3}
        if named != inside:
            label = {"python": "interpreter", "abi": "ABI", "platform": "platform"}[part]
            fail(f"{path.name}: file name {label} tags {sorted(named)} disagree with WHEEL's {sorted(inside)}")
    product = {f"{p}-{a}-{t}" for p in field["python"].split(".") for a in field["abi"].split(".")
               for t in field["platform"].split(".")}
    if product != tags:
        fail(f"{path.name}: file name tags {sorted(product)} disagree with WHEEL tags {sorted(tags)}")


def wheel_tags(text: str) -> set:
    return {line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("Tag:")}


def crate_version():
    """Cargo.toml's version, or None outside a checkout (a copy of this file alone in a container)."""
    path = Path(__file__).resolve().parents[2] / "server" / "Cargo.toml"
    if not path.is_file():
        return None
    package = path.read_text().split("[package]", 1)[1].split("\n[", 1)[0]
    return re.search(r'^version\s*=\s*"([^"]+)"', package, flags=re.M).group(1)


def newest_glibc(program: Path):
    out = subprocess.run(["objdump", "-T", str(program)], capture_output=True, text=True, check=True).stdout
    found = {tuple(int(n) for n in m.split(".")) for m in re.findall(r"GLIBC_(\d+(?:\.\d+)+)", out)}
    if not found:
        fail(f"objdump found no GLIBC symbol version in {program.name}")
    return max(found)


def runs_here(platform: str) -> bool:
    """Whether a program of `platform` can be run on this machine."""
    machine = os.uname().machine if hasattr(os, "uname") else ""
    if platform == "macosx_arm64":
        return sys.platform == "darwin" and machine == "arm64"
    return platform.startswith("manylinux") and sys.platform.startswith("linux") and platform.endswith("_" + machine)


def ask(program: Path, argument: str) -> str:
    done = subprocess.run([str(program), argument], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=30)
    if done.returncode != 0:
        fail(f"{program} {argument}: exit status {done.returncode}: {done.stderr.strip()}")
    return done.stdout.strip()


def check_program(program: Path, protocol: str, version: str, where: str) -> None:
    """The program reports `protocol` and `version`."""
    spoken, reported = ask(program, "protocol"), ask(program, "--version")
    if spoken != protocol:
        fail(f"{where}: the program speaks protocol {spoken} and the package's judge.py says {protocol}")
    if reported != f"{PROGRAM} {version}":
        fail(f"{where}: the program reports {reported!r}, not {PROGRAM} {version}")
    print(f"{where}: the program reports protocol {spoken} and {reported}")


def package_text(wheel: zipfile.ZipFile, name: str, pattern: str, where: str) -> str:
    """The one value `pattern` finds in the package's file `name` inside the wheel."""
    path = f"tensorquill/{name}"
    if path not in wheel.namelist():
        fail(f"{where}: {path} is not in the wheel")
    found = re.findall(pattern, wheel.read(path).decode(), flags=re.M)
    if len(found) != 1:
        fail(f"{where}: {path} holds {len(found)} matches of {pattern!r}")
    return found[0]


def check_wheel(path: Path, platform: str) -> None:
    if path.stat().st_size > MAX_BYTES:
        fail(f"{path.name}: {path.stat().st_size} bytes, over PyPI's limit of {MAX_BYTES} bytes a file")
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        folders = {n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")}
        if len(folders) != 1:
            fail(f"{path.name}: expected one dist-info directory, found {sorted(folders)}")
        dist_info = folders.pop()
        for record in ("METADATA", "WHEEL"):
            count = names.count(f"{dist_info}/{record}")
            if count != 1:
                fail(f"{path.name}: expected exactly one {dist_info}/{record}, found {count}")
        metadata = wheel.read(f"{dist_info}/METADATA").decode()
        tags = wheel_tags(wheel.read(f"{dist_info}/WHEEL").decode())
        check_tags(tags, platform, path.name)

        head = metadata.split("\n\n", 1)[0]
        fields = [tuple(part.strip() for part in line.split(":", 1)) for line in head.splitlines() if ":" in line]
        get = lambda key: [v for k, v in fields if k == key]
        # The file name is what pip and PyPI read; every field of it must say what the wheel says.
        check_file_name(path, dist_info, get("Name"), get("Version"), tags)
        if get("Name") != [DISTRIBUTION]:
            fail(f"{path.name}: Name is {get('Name')}")
        version = get("Version")[0]
        crate = crate_version()
        if crate is not None and version != crate:
            fail(f"{path.name}: Version {version} is not Cargo.toml's {crate}")
        written = package_text(wheel, "__init__.py", r'^__version__ = "([^"]+)"$', path.name)
        if written != version:
            fail(f"{path.name}: tensorquill/__init__.py says __version__ {written}, METADATA Version {version}")
        if get("License-Expression") != ["Apache-2.0 OR MIT"]:
            fail(f"{path.name}: License-Expression is {get('License-Expression')}")
        if set(get("License-File")) != LICENSES:
            fail(f"{path.name}: License-File lines are {get('License-File')}")
        for key in ("Author", "Author-email", "Maintainer", "Maintainer-email"):
            if get(key):
                fail(f"{path.name}: {key} is set; the owner chooses it at first publish")
        if any(value.startswith("License ::") for value in get("Classifier")):
            fail(f"{path.name}: has a License classifier beside the License-Expression")
        for license_name in LICENSES:
            if f"{dist_info}/licenses/{license_name}" not in names:
                fail(f"{path.name}: {license_name} is not in the wheel")
        required = get("Requires-Dist")
        server = [r for r in required if re.match(r"tensorquill[-_.]server\b", r, flags=re.I)]
        if server:
            fail(f"{path.name}: requires {server}: {PROGRAM} is a program in the wheel, no distribution")
        every = [r for r in required if not re.search(r";\s*extra\s*==", r)]
        if [re.split(r"[<>=!~ ;\[(]", r, maxsplit=1)[0].lower() for r in every] != ["pyarrow"]:
            fail(f"{path.name}: requires {every} of every install, not pyarrow alone")
        entry_points = wheel.read(f"{dist_info}/entry_points.txt").decode() if f"{dist_info}/entry_points.txt" in names else ""
        for script in sorted(SCRIPTS):
            if script not in entry_points:
                fail(f"{path.name}: console script `{script}` missing")

        script = f"{dist_info[: -len('.dist-info')]}.data/scripts/{PROGRAM}"
        # Folder entries (auditwheel's repair writes them) hold nothing.
        outside = [n for n in names if not n.startswith((dist_info + "/", "tensorquill/")) and not n.endswith("/")]
        stray = [n for n in names if "__pycache__" in n or n.endswith((".pyc", ".pyo"))]
        if stray:
            fail(f"{path.name}: bytecode in the wheel: {stray}")
        if platform == "any":
            if outside:
                fail(f"{path.name}: the wheel for every other platform must hold no program, found {outside}")
            print(f"{path.name}: ok ({platform}, {path.stat().st_size} bytes)")
            return
        if outside != [script]:
            fail(f"{path.name}: expected the program {script} and nothing else outside the package, found {outside}")
        if wheel.getinfo(script).external_attr >> 16 & 0o111 == 0:
            fail(f"{path.name}: {script} is not marked executable")
        protocol = package_text(wheel, "judge.py", r"^PROTOCOL = (\d+)$", path.name)
        with tempfile.TemporaryDirectory() as scratch:
            program = Path(wheel.extract(script, path=scratch))
            program.chmod(0o755)
            if platform.startswith("manylinux") and shutil.which("objdump") and runs_here(platform):
                newest = newest_glibc(program)
                if newest > GLIBC_FLOOR:
                    fail(f"{path.name}: the program needs GLIBC_{'.'.join(map(str, newest))}, newer than 2.17")
                print(f"{path.name}: newest GLIBC symbol version is {'.'.join(map(str, newest))}")
            if runs_here(platform):
                check_program(program, protocol, version, path.name)
            else:
                print(f"{path.name}: the program is not run on this machine ({sys.platform})")
    print(f"{path.name}: ok ({platform}, {path.stat().st_size} bytes)")


def check_installed(platform: str) -> None:
    from importlib import metadata

    dist = metadata.distribution(DISTRIBUTION)
    tags = wheel_tags(dist.read_text("WHEEL"))
    check_tags(tags, platform, "installed wheel")
    program = Path(sysconfig.get_path("scripts")) / (PROGRAM + (".exe" if sys.platform == "win32" else ""))
    if platform == "any":
        if program.exists() or shutil.which(PROGRAM):
            fail(f"the wheel without the program is installed but a {PROGRAM} program was found")
        print(f"installed: {sorted(tags)}, version {dist.version}, and no {PROGRAM} program")
        return
    if not program.is_file():
        fail(f"{program} is missing")
    from tensorquill import judge

    check_program(program, str(judge.PROTOCOL), dist.version, "installed")
    print(f"installed: {sorted(tags)}, version {dist.version}, program at {program}")


def check_release(folder: Path) -> None:
    files = sorted(p for p in folder.iterdir() if p.is_file())
    for path in files:
        print(f"{path.name}: {path.stat().st_size} bytes")
    server = [p.name for p in files if re.match(r"tensorquill[-_.]server", p.name, flags=re.I)]
    if server:
        fail(f"{folder}: {server} would upload a distribution named {PROGRAM}")
    large = [p.name for p in files if p.stat().st_size > MAX_BYTES]
    if large:
        fail(f"{folder}: {large} over PyPI's limit of {MAX_BYTES} bytes a file")
    wheels = [p for p in files if p.suffix == ".whl"]
    sdists = [p for p in files if p.name.endswith(".tar.gz")]
    if len(sdists) != 1 or len(files) != len(wheels) + 1:
        fail(f"{folder}: expected the wheels and one sdist, found {[p.name for p in files]}")
    versions = {WHEEL_NAME.fullmatch(p.name).group("version") if WHEEL_NAME.fullmatch(p.name) else p.name for p in wheels}
    version = crate_version()
    if versions != {version} or sdists[0].name != f"{DISTRIBUTION}-{version}.tar.gz":
        fail(f"{folder}: versions {sorted(versions)} and {sdists[0].name}, not all {version}")
    for platform in PLATFORMS:
        taken = [p for p in wheels if p.name.endswith(f"-{platform}.whl") or (
            platform == "macosx_arm64" and re.search(r"-macosx_\d+_\d+_arm64\.whl$", p.name)) or (
            platform.startswith("manylinux") and f".{platform}." in f".{p.name[:-4].split('-')[-1]}.")]
        if len(taken) != 1:
            fail(f"{folder}: expected one {platform} wheel, found {[p.name for p in taken]}")
        check_wheel(taken[0], platform)
    if len(wheels) != len(PLATFORMS):
        fail(f"{folder}: expected {len(PLATFORMS)} wheels, found {[p.name for p in wheels]}")
    print(f"{folder}: the release set of {DISTRIBUTION} {version} is ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "wheel" and args[2] in PLATFORMS:
        check_wheel(Path(args[1]), args[2])
    elif len(args) == 2 and args[0] == "installed" and args[1] in PLATFORMS:
        check_installed(args[1])
    elif len(args) == 2 and args[0] == "release":
        check_release(Path(args[1]))
    else:
        raise SystemExit(__doc__)
