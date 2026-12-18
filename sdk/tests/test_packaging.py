"""Cheap packaging checks: no network, no build, no import of `tensorquill`.

They pin what a release must carry: one distribution, `tensorquill`, whose platform wheels carry the
`tensorquill-server` program (sdk/hatch_build.py), its version written in Cargo.toml and in the package and equal,
the dual `Apache-2.0 OR MIT` license with both license files shipped, the sdist kept to the package's source and the
crate's, and no author metadata that the project owner has not chosen yet. The wheel and sdist contents themselves
are checked by packaging/check_wheel.py and packaging/check_archives.py on real builds (test_release_checks.py holds
those checks).
"""

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

import tomllib

SDK = Path(__file__).resolve().parents[1]
ROOT = SDK.parent
SERVER = ROOT / "server"

LICENSE_EXPRESSION = "Apache-2.0 OR MIT"
LICENSE_FILES = ["LICENSE-APACHE", "LICENSE-MIT"]
APACHE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
MIT_COPYRIGHT = "Copyright (c) 2026 TensorQuill contributors"

needs_server = pytest.mark.skipif(not (SERVER / "Cargo.toml").exists(), reason="server/ not in this checkout")


def _toml(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _project() -> dict:
    return _toml(SDK / "pyproject.toml")["project"]


def _read(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


@pytest.mark.parametrize("name", LICENSE_FILES)
@pytest.mark.parametrize("where", ["root", "sdk", "server"])
def test_license_file_exists_and_is_not_empty(where, name):
    directory = {"root": ROOT, "sdk": SDK, "server": SERVER}[where]
    if where == "server" and not SERVER.exists():
        pytest.skip("server/ not in this checkout")
    path = directory / name
    assert path.is_file(), f"{path} is missing, so the package built from {directory} would not ship it"
    assert path.stat().st_size > 500, f"{path} is empty or truncated"


def test_apache_text_is_the_unmodified_original():
    text = _read(ROOT / "LICENSE-APACHE")
    assert hashlib.sha256(text).hexdigest() == APACHE_SHA256, "LICENSE-APACHE differs from the apache.org text"


def test_mit_text_uses_the_project_copyright_line():
    text = _read(ROOT / "LICENSE-MIT").decode()
    assert text.startswith("MIT License")
    assert MIT_COPYRIGHT in text
    assert "Permission is hereby granted, free of charge" in text
    assert len(re.findall(r"^Copyright \(c\)", text, flags=re.M)) == 1


@pytest.mark.parametrize("name", LICENSE_FILES)
def test_package_license_copies_match_the_root_ones(name):
    root = (ROOT / name).read_bytes()
    assert (SDK / name).read_bytes() == root, f"sdk/{name} drifted from the root copy"
    if SERVER.exists():
        assert (SERVER / name).read_bytes() == root, f"server/{name} drifted from the root copy"


def test_sdk_license_is_the_dual_spdx_expression():
    project = _project()
    assert project["license"] == LICENSE_EXPRESSION
    assert project["license-files"] == LICENSE_FILES


def test_sdk_has_no_license_classifier():
    assert not [c for c in _project().get("classifiers", []) if c.startswith("License ::")]


def test_sdk_names_every_python_version_from_its_floor_in_its_classifiers():
    """Each minor version from `requires-python`'s floor to the newest one named is a classifier: 3.10, the floor CI
    ran until Dec 10, 2026, was once left out. The floor is 3.11 since then (3.10 reached its end of life on Oct 1,
    2026)."""
    project = _project()
    low = int(re.fullmatch(r">=3\.(\d+)", project["requires-python"]).group(1))
    assert low == 11, project["requires-python"]
    named = {int(m.group(1)) for c in project["classifiers"]
             if (m := re.fullmatch(r"Programming Language :: Python :: 3\.(\d+)", c))}
    assert named and min(named) == low and named == set(range(low, max(named) + 1)), sorted(named)


def test_sdk_build_backend_understands_pep_639():
    build = _toml(SDK / "pyproject.toml")["build-system"]
    assert build["build-backend"] == "hatchling.build"
    versions = [tuple(int(n) for n in m.groups()) for r in build["requires"]
                if (m := re.fullmatch(r"hatchling\s*>=\s*(\d+)\.(\d+)", r.strip()))]
    assert versions and max(versions) >= (1, 27), "license expressions and license-files need hatchling>=1.27"


def test_sdk_readme_is_declared_and_present():
    assert _project()["readme"] == "README.md"
    assert (SDK / "README.md").is_file()


def test_sdist_is_kept_to_the_package_and_the_crate():
    """The sdist carries the package, the hook, and what cargo needs to build the program from it alone: the crate's
    manifest, its lock (the hook builds with --locked), its source, the page's files it compiles in and the toolchain
    pin. Not the tests or examples of either, which would not run from it."""
    sdist = _toml(SDK / "pyproject.toml")["tool"]["hatch"]["build"]["targets"]["sdist"]
    assert sdist["only-include"] == ["src/tensorquill", "hatch_build.py", "README.md", "LICENSE-APACHE", "LICENSE-MIT"]
    assert sdist["force-include"] == {
        "../server/Cargo.toml": "server/Cargo.toml", "../server/Cargo.lock": "server/Cargo.lock",
        "../server/src": "server/src", "../server/ui": "server/ui", "../server/LICENSE-APACHE": "server/LICENSE-APACHE",
        "../server/LICENSE-MIT": "server/LICENSE-MIT", "../rust-toolchain.toml": "rust-toolchain.toml"}
    for source in sdist["force-include"]:
        assert (SDK / source).exists(), source
    assert not (SDK / "MANIFEST.in").exists(), "hatchling does not read MANIFEST.in"


@needs_server
def test_server_license_matches_the_sdk():
    package = _toml(SERVER / "Cargo.toml")["package"]
    assert package["license"] == LICENSE_EXPRESSION
    assert "license-file" not in package, "the license is the SPDX expression alone, as in both pyproject.toml files"


def _package_version() -> str:
    """`__version__` as written in tensorquill/__init__.py, read without importing the package."""
    source = (SDK / "src" / "tensorquill" / "__init__.py").read_text(encoding="utf-8")
    (found,) = re.findall(r'^__version__ = "([^"]+)"$', source, flags=re.M)
    return found


def test_the_version_is_the_crates_in_the_package_and_in_the_build():
    """The number is written twice, in server/Cargo.toml and in tensorquill/__init__.py, and the two must agree; the
    wheel's metadata takes Cargo.toml's (hatchling's regex source), and the program reports Cargo.toml's. A built
    wheel's three are compared by packaging/check_wheel.py."""
    crate = _toml(SERVER / "Cargo.toml")["package"]["version"]
    assert _package_version() == crate, f"tensorquill/__init__.py says {_package_version()}, Cargo.toml {crate}"
    pyproject = _toml(SDK / "pyproject.toml")
    assert "version" not in pyproject["project"] and pyproject["project"]["dynamic"] == ["version"]
    source = pyproject["tool"]["hatch"]["version"]
    assert source["path"] == "../server/Cargo.toml"
    assert [m.group("version") for m in re.finditer(source["pattern"], (SERVER / "Cargo.toml").read_text())] == [crate]


def test_nothing_in_the_tree_builds_a_distribution_named_tensorquill_server():
    """One distribution: `tensorquill-server` is a program inside tensorquill's wheels, never a project of its own."""
    found = [str(path.relative_to(ROOT)) for path in ROOT.rglob("pyproject.toml")
             if not {".git", "target", "node_modules"} & set(path.parts)]
    assert found == ["sdk/pyproject.toml"], found
    assert _project()["name"] == "tensorquill"


@needs_server
def test_server_crate_ships_both_license_files():
    package = _toml(SERVER / "Cargo.toml")["package"]
    include = package.get("include")
    if include is not None:
        for name in LICENSE_FILES:
            assert name in include, f"{name} is missing from [package] include, so `cargo package` would drop it"


@needs_server
def test_server_crate_metadata_is_present():
    package = _toml(SERVER / "Cargo.toml")["package"]
    assert package["description"].strip()
    assert package["keywords"] and len(package["keywords"]) <= 5
    assert package["categories"] and len(package["categories"]) <= 5
    assert "readme" not in package or (SERVER / package["readme"]).is_file()


def test_no_contact_metadata_the_owner_has_not_chosen():
    """Authors are the project owner's call. Delete or relax this once they are chosen."""
    project = _project()
    for key in ("authors", "maintainers"):
        assert key not in project, f"[project] {key} is set; the owner picks it at first publish"
    texts = {"sdk/pyproject.toml": (SDK / "pyproject.toml").read_text()}
    if (SERVER / "Cargo.toml").exists():
        package = _toml(SERVER / "Cargo.toml")["package"]
        for key in ("authors",):
            assert key not in package, f"server [package] {key} is set; the owner picks it at first publish"
        texts["server/Cargo.toml"] = (SERVER / "Cargo.toml").read_text()
    for name, text in texts.items():
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text), f"{name} contains an email address"


# --- pyarrow required, torch an extra, the two console scripts, and the program built by the hook ---------------


def test_sdk_requires_pyarrow_alone_and_offers_torch_as_an_extra():
    """One `pip install tensorquill` brings the server program (in the platform wheel) and pyarrow, which `serve` and
    the sender need, and nothing else. torch is the `torch` extra; nothing names `tensorquill-server`, which is no
    distribution."""
    project = _project()
    assert project["dependencies"] == ["pyarrow>=17"]
    extras = project["optional-dependencies"]
    assert extras["torch"] == ["torch>=2.6"] and "server" not in extras
    for name, extra in extras.items():
        assert not [d for d in extra if re.match(r"tensorquill[-_]server\b", d)], (name, extra)
        if name != "torch":
            assert not [d for d in extra if re.match(r"torch\b", d)], (name, extra)


def test_the_packages_python_stays_pure_and_the_hook_builds_the_program():
    build = _toml(SDK / "pyproject.toml")
    assert build["tool"]["hatch"]["build"]["hooks"]["custom"] == {}
    assert build["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/tensorquill"]
    compiled = [p.name for p in (SDK / "src" / "tensorquill").rglob("*")
                if p.suffix in (".c", ".cc", ".cpp", ".pyx", ".rs", ".so", ".pyd", ".dylib")]
    assert not compiled, f"not pure Python: {compiled}"


def test_sdk_console_scripts_are_the_reader_and_the_mcp_server():
    assert _project()["scripts"] == {
        "tensorquill": "tensorquill.evidence:main",
        "tensorquill-mcp": "tensorquill.mcp_server:main",
    }
    # Both targets exist as functions, read from the source without importing the package.
    for target in _project()["scripts"].values():
        module, function = target.split(":")
        source = (SDK / "src" / Path(*module.split("."))).with_suffix(".py").read_text(encoding="utf-8")
        assert re.search(rf"^def {function}\(", source, re.M), f"{target} is not a function"


@pytest.fixture
def hook(monkeypatch):
    """sdk/hatch_build.py, loaded with a stand-in for hatchling's hook interface (hatchling is the build's, not the
    tests')."""
    import importlib.util
    import sys
    import types

    names = ["hatchling", "hatchling.builders", "hatchling.builders.hooks", "hatchling.builders.hooks.plugin",
             "hatchling.builders.hooks.plugin.interface"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[names[-1]].BuildHookInterface = object
    spec = importlib.util.spec_from_file_location("tensorquill_hatch_build", SDK / "hatch_build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("target,macos,tag", [
    ("aarch64-apple-darwin", None, "macosx_11_0_arm64"),
    ("aarch64-apple-darwin", "12.3", "macosx_12_0_arm64"),
    ("x86_64-apple-darwin", "10.12", "macosx_10_12_x86_64"),
    ("x86_64-unknown-linux-gnu", None, "linux_x86_64"),
    ("aarch64-unknown-linux-gnu", None, "linux_aarch64"),
])
def test_the_wheel_is_tagged_for_the_target_cargo_built_for(hook, target, macos, tag):
    """From cargo's target (`CARGO_BUILD_TARGET`, else rustc's host), not from the Python running the build: a Python
    under Rosetta on an Apple silicon Mac reports x86_64 while rustup's native cargo builds for aarch64."""
    assert hook.platform_tag(target, macos) == tag


@pytest.mark.parametrize("target", ["x86_64-unknown-linux-musl", "x86_64-pc-windows-msvc", "riscv64gc-unknown-linux-gnu"])
def test_a_target_the_wheels_are_not_built_for_is_refused_with_the_switch_named(hook, target):
    with pytest.raises(ValueError) as refused:
        hook.platform_tag(target)
    assert target in str(refused.value) and "TENSORQUILL_BUILD_SKIP_SERVER=1" in str(refused.value)


def test_a_wheel_build_without_rust_says_so_and_names_the_switch(hook, monkeypatch, tmp_path):
    """An sdist or tree built with no cargo (pip install --no-binary, or a platform with no wheel of its own) fails
    with one message saying the program needs Rust and how to build the wheel without it; an editable build and a
    build with the switch never look for cargo."""
    class App:
        def abort(self, message):
            raise SystemExit(message)

        def display_waiting(self, message):
            pass

    monkeypatch.setattr(hook.shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setattr(hook.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("TENSORQUILL_BUILD_SKIP_SERVER", raising=False)
    build = hook.ServerBuildHook()
    build.target_name, build.app, build.root = "wheel", App(), str(SDK)
    with pytest.raises(SystemExit) as refused:
        build.initialize("standard", {"shared_scripts": {}})
    assert "cargo was not found" in str(refused.value) and "https://rustup.rs" in str(refused.value)
    assert "TENSORQUILL_BUILD_SKIP_SERVER=1" in str(refused.value)
    data = {"shared_scripts": {}}
    build.initialize("editable", data)
    monkeypatch.setenv("TENSORQUILL_BUILD_SKIP_SERVER", "1")
    build.initialize("standard", data)
    assert data == {"shared_scripts": {}}


def test_the_program_is_always_built_with_the_release_profile(hook, monkeypatch, tmp_path):
    """Every wheel that carries the program carries a release build: no switch of the environment picks another
    cargo profile."""
    class App:
        def abort(self, message):
            raise SystemExit(message)

        def display_waiting(self, message):
            pass

    cargo = tmp_path / "cargo"
    cargo.write_text("")
    ran = []

    def run(command, **kwargs):
        ran.append(command)
        out = ("host: aarch64-apple-darwin\n" if command[-1] == "-vV" else
               '{"reason": "compiler-artifact", "executable": "/built/tensorquill-server"}\n')
        return subprocess.CompletedProcess(command, 0, stdout=out.encode())

    monkeypatch.setattr(hook.shutil, "which", lambda name, **kwargs: str(cargo) if name == "cargo" else None)
    monkeypatch.setattr(hook.subprocess, "run", run)
    monkeypatch.delenv("TENSORQUILL_BUILD_SKIP_SERVER", raising=False)
    monkeypatch.setenv("TENSORQUILL_BUILD_CARGO_PROFILE", "dev")
    build = hook.ServerBuildHook()
    build.target_name, build.app, build.root = "wheel", App(), str(SDK)
    data = {"shared_scripts": {}}
    build.initialize("standard", data)
    assert ran[-1][:4] == [str(cargo), "build", "--locked", "--release"] and "--profile" not in ran[-1]
    assert data["shared_scripts"] == {"/built/tensorquill-server": "tensorquill-server"}


def test_the_host_target_is_read_from_rustc(hook):
    text = "rustc 1.100.0 (abc 2026-11-26)\nbinary: rustc\nhost: aarch64-apple-darwin\nrelease: 1.100.0\n"
    assert hook.host_target(text) == "aarch64-apple-darwin"
    with pytest.raises(ValueError):
        hook.host_target("rustc 1.100.0\n")


def test_the_installed_package_check_needs_the_standard_library_only():
    """`packaging/installed_package.py` runs under the runner's or a container's bare Python, before anything is
    installed: an import of anything else (torch, pyarrow, tomli) would fail there before the check began."""
    import ast
    import sys

    tree = ast.parse((SDK / "packaging" / "installed_package.py").read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0}
    assert imported - {"__future__"} <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)


def test_the_linux_install_script_runs_the_installed_check_on_the_floor_and_the_newest_python_by_digest():
    """`packaging/linux_installed.sh` runs `installed_package.py` in fresh containers of the SDK's floor and its newest
    Python, each run by the digest it names (a tag moved later cannot change what was checked), offering pip the
    folder of every wheel so that it must choose the platform's own."""
    text = (SDK / "packaging" / "linux_installed.sh").read_text(encoding="utf-8")
    assert 'IMAGES="${IMAGES:-python:3.11-slim python:3.14-slim}"' in text
    assert "{{index .RepoDigests 0}}" in text and '"$digest" bash -ec' in text
    assert 'python /in/installed_package.py --wheels /in/wheels' in text
    assert 'cp "$HERE/installed_package.py" "$STAGE/"' in text


def _manylinux_tag():
    import importlib.util

    spec = importlib.util.spec_from_file_location("manylinux_tag", SDK / "packaging" / "manylinux_tag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# What auditwheel 6.8.2 (`auditwheel show --json`) gave on Dec 3, 2026 for the aarch64 wheel of the server-wheels run
# on main for d14380b7 (a tensorquill-server wheel then; the reading is of its program alone), and for that wheel with its program replaced by Debian's /usr/bin/sort (python:3.12-slim) and by
# /usr/local/bin/python3.12, which needs libpython. Only the keys manylinux_tag.py reads are kept.
REPORT_GOOD = {"pure": False, "overall_tag": "manylinux_2_17_aarch64", "external_libs": {}}
REPORT_NEWER_GLIBC = {"pure": False, "overall_tag": "manylinux_2_38_aarch64", "external_libs": {}}
REPORT_OUTSIDE_POLICY = {"pure": False, "overall_tag": "linux_aarch64", "external_libs": {"libpython3.12.so.1.0": None}}
AARCH64 = "tensorquill-0.0.1-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl"


@needs_server
def test_a_tag_that_auditwheel_agrees_with_passes():
    tags = _manylinux_tag()
    assert tags.problems(AARCH64, REPORT_GOOD) == []
    # A tag that promises less than the program allows is no fault: a manylinux_2_28 tag on a 2.17 program.
    assert tags.problems("tensorquill-0.0.1-py3-none-manylinux_2_28_aarch64.whl", REPORT_GOOD) == []
    assert tags.glibc_of("manylinux2014_x86_64") == (2, 17, "x86_64")
    assert tags.glibc_of("manylinux_2_28_aarch64") == (2, 28, "aarch64")
    assert tags.glibc_of("linux_x86_64") is None


@needs_server
def test_a_tag_that_promises_an_older_glibc_than_the_program_needs_fails():
    found = _manylinux_tag().problems(AARCH64, REPORT_NEWER_GLIBC)
    assert len(found) == 2, found  # both names of the tag, manylinux2014 and manylinux_2_17
    assert all("promises glibc 2.17" in line and "needs 2.38" in line for line in found), found


@needs_server
def test_a_program_that_needs_a_library_outside_the_policy_fails():
    found = _manylinux_tag().problems(AARCH64, REPORT_OUTSIDE_POLICY)
    assert any("libpython3.12.so.1.0" in line for line in found), found
    assert any("'linux_aarch64', no manylinux tag" in line for line in found), found


@needs_server
def test_a_tag_of_another_architecture_or_no_program_fails():
    tags = _manylinux_tag()
    x86 = "tensorquill-0.0.1-py3-none-manylinux_2_17_x86_64.whl"
    assert any("names x86_64, auditwheel read aarch64" in line for line in tags.problems(x86, REPORT_GOOD))
    assert tags.problems(AARCH64, {**REPORT_GOOD, "pure": True}) == ["auditwheel finds no program or library in it"]
    assert tags.problems("tensorquill-0.0.1-py3-none-linux_aarch64.whl", REPORT_GOOD) == [
        "its file name's tag linux_aarch64 is no manylinux tag"]
