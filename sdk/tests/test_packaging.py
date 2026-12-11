"""Cheap packaging checks: no network, no build, no import of `tensorquill`.

They pin what a release must carry: the dual `Apache-2.0 OR MIT` license in both packages with
both license files shipped, the sdist kept to source, and no author or URL metadata that the
project owner has not chosen yet. The wheel and sdist contents themselves are checked by the
build job (see the packaging notes), because that needs a real `python -m build`.
"""

import hashlib
import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, which `requires-python` still allows
    tomllib = pytest.importorskip("tomli")

SDK = Path(__file__).resolve().parents[1]
ROOT = SDK.parent
SERVER = ROOT / "server"

LICENSE_EXPRESSION = "Apache-2.0 OR MIT"
LICENSE_FILES = ["LICENSE-APACHE", "LICENSE-MIT"]
# SHA-256 of the unmodified Apache-2.0 text served at https://www.apache.org/licenses/LICENSE-2.0.txt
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
# The license files are kept with the two packages that ship them. The repository root has none since
# Nov 23, 2026 (the author: this private repository is where the code is developed, not what is published).
@pytest.mark.parametrize("where", ["sdk", "server"])
def test_license_file_exists_and_is_not_empty(where, name):
    directory = {"sdk": SDK, "server": SERVER}[where]
    if where == "server" and not SERVER.exists():
        pytest.skip("server/ not in this checkout")
    path = directory / name
    assert path.is_file(), f"{path} is missing, so the package built from {directory} would not ship it"
    assert path.stat().st_size > 500, f"{path} is empty or truncated"


def test_apache_text_is_the_unmodified_original():
    text = _read(SDK / "LICENSE-APACHE")
    assert hashlib.sha256(text).hexdigest() == APACHE_SHA256, "LICENSE-APACHE differs from the apache.org text"


def test_mit_text_uses_the_project_copyright_line():
    text = _read(SDK / "LICENSE-MIT").decode()
    assert text.startswith("MIT License")
    assert MIT_COPYRIGHT in text
    assert "Permission is hereby granted, free of charge" in text
    assert len(re.findall(r"^Copyright \(c\)", text, flags=re.M)) == 1


@pytest.mark.parametrize("name", LICENSE_FILES)
def test_the_two_packages_license_copies_are_the_same(name):
    if not SERVER.exists():
        pytest.skip("server/ not in this checkout")
    assert (SERVER / name).read_bytes() == (SDK / name).read_bytes(), f"server/{name} and sdk/{name} differ"


@pytest.mark.parametrize("name", LICENSE_FILES)
def test_the_repository_root_holds_no_license_file(name):
    assert not (ROOT / name).exists(), f"{name} is back at the repository root; the packages carry their own"


def test_sdk_license_is_the_dual_spdx_expression():
    project = _project()
    assert project["license"] == LICENSE_EXPRESSION
    assert project["license-files"] == LICENSE_FILES


def test_sdk_has_no_license_classifier():
    # Setuptools rejects a `License ::` classifier next to a license expression (PEP 639).
    assert not [c for c in _project().get("classifiers", []) if c.startswith("License ::")]


def test_sdk_names_every_python_version_from_its_floor_in_its_classifiers():
    """Each minor version from `requires-python`'s floor to the newest one named is a classifier: 3.10 is the floor
    CI runs, and it was left out."""
    project = _project()
    low = int(re.fullmatch(r">=3\.(\d+)", project["requires-python"]).group(1))
    named = {int(m.group(1)) for c in project["classifiers"]
             if (m := re.fullmatch(r"Programming Language :: Python :: 3\.(\d+)", c))}
    assert named and min(named) == low and named == set(range(low, max(named) + 1)), sorted(named)


def test_sdk_build_backend_understands_pep_639():
    requires = _toml(SDK / "pyproject.toml")["build-system"]["requires"]
    versions = [int(m.group(1)) for r in requires if (m := re.fullmatch(r"setuptools\s*>=\s*(\d+)(?:\.\S*)?", r.strip()))]
    assert versions and max(versions) >= 77, "license expressions and license-files need setuptools>=77"


def test_sdk_readme_is_declared_and_present():
    assert _project()["readme"] == "README.md"
    assert (SDK / "README.md").is_file()


def test_sdist_is_kept_to_source():
    manifest = (SDK / "MANIFEST.in").read_text().splitlines()
    for line in ("prune tests", "prune examples"):
        assert line in manifest, f"MANIFEST.in must contain '{line}': the sdist would ship tests without their conftest"


@needs_server
def test_server_license_matches_the_sdk():
    package = _toml(SERVER / "Cargo.toml")["package"]
    assert package["license"] == LICENSE_EXPRESSION
    assert "license-file" not in package, "the license is the SPDX expression alone, as in both pyproject.toml files"


@needs_server
def test_server_wheel_metadata_matches_the_crate():
    """The server goes to PyPI as maturin wheels (server/pyproject.toml), not to crates.io."""
    pyproject = _toml(SERVER / "pyproject.toml")
    project = pyproject["project"]
    assert project["name"] == _toml(SERVER / "Cargo.toml")["package"]["name"] == "tensorquill-server"
    assert project["license"] == LICENSE_EXPRESSION
    assert project["license-files"] == LICENSE_FILES
    assert not [c for c in project.get("classifiers", []) if c.startswith("License ::")]
    # One version number: maturin reads it from Cargo.toml when it is dynamic here.
    assert "version" not in project and project["dynamic"] == ["version"]
    assert pyproject["tool"]["maturin"]["bindings"] == "bin", "the wheel's content is the binary, as a script"
    assert pyproject["build-system"]["build-backend"] == "maturin"
    assert (SERVER / project["readme"]).is_file()
    # The wheel has no Python in it, so its floor must not be tighter than the SDK's.
    floor = lambda spec: tuple(int(n) for n in re.fullmatch(r">=(\d+)\.(\d+)", spec).groups())
    assert floor(project["requires-python"]) <= floor(_project()["requires-python"])


@needs_server
def test_server_crate_ships_both_license_files():
    package = _toml(SERVER / "Cargo.toml")["package"]
    include = package.get("include")
    if include is not None:  # without `include`, cargo packages every tracked file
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
    """Authors and URLs are the project owner's call. Delete or relax this once they are chosen."""
    project = _project()
    for key in ("authors", "maintainers", "urls", "optional-urls"):
        assert key not in project, f"[project] {key} is set; the owner picks it at first publish"
    texts = {"sdk/pyproject.toml": (SDK / "pyproject.toml").read_text()}
    if (SERVER / "Cargo.toml").exists():
        package = _toml(SERVER / "Cargo.toml")["package"]
        for key in ("authors", "repository", "homepage", "documentation"):
            assert key not in package, f"server [package] {key} is set; the owner picks it at first publish"
        texts["server/Cargo.toml"] = (SERVER / "Cargo.toml").read_text()
        server_project = _toml(SERVER / "pyproject.toml")["project"]
        for key in ("authors", "maintainers", "urls"):
            assert key not in server_project, f"server [project] {key} is set; the owner picks it at first publish"
        texts["server/pyproject.toml"] = (SERVER / "pyproject.toml").read_text()
    for name, text in texts.items():
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text), f"{name} contains an email address"


# --- torch and the server package as extras, and the two console scripts -----------------------
#
# The author's rules (v3 plan, Decisions: "Packaging and the release plan"): "Keep `tensorquill`
# pure Python. It depends on the server package by version range, with no platform markers."
# and "Document `uvx --from tensorquill tensorquill-mcp`."

def test_sdk_requires_nothing_and_offers_torch_and_the_server_as_extras():
    """ARCHITECTURE.md, v0.1 item 2: a plain `pip install tensorquill` brings the readers alone. torch is the `torch`
    extra and the server program the `server` extra, by a version range with no platform marker, and no other
    extra repeats either."""
    project = _project()
    assert project["dependencies"] == []
    extras = project["optional-dependencies"]
    assert extras["torch"] == ["torch>=2.6"]
    [requirement] = extras["server"]
    assert ";" not in requirement, "no platform marker: the extra holds on every platform"
    assert re.fullmatch(r"tensorquill-server>=\d+(\.\d+)*,<\d+(\.\d+)*", requirement), requirement
    for name, extra in extras.items():
        if name not in ("torch", "server"):
            assert not [d for d in extra if re.match(r"(torch|tensorquill[-_]server)\b", d)], (name, extra)


def test_sdk_range_holds_the_server_version_in_this_checkout():
    """The range must take the server this checkout builds, or a release of the two would not install together."""
    if not (SERVER / "Cargo.toml").exists():
        pytest.skip("server/ not in this checkout")
    [requirement] = _project()["optional-dependencies"]["server"]
    low, high = re.fullmatch(r"tensorquill-server>=([\d.]+),<([\d.]+)", requirement).groups()
    number = lambda text: tuple(int(part) for part in text.split("."))  # noqa: E731
    server = _toml(SERVER / "Cargo.toml")["package"]["version"]
    assert number(low) <= number(server) < number(high), f"server {server} is outside {requirement}"


def test_sdk_stays_pure_python():
    build = _toml(SDK / "pyproject.toml")["build-system"]
    assert build["build-backend"] == "setuptools.build_meta"
    assert all(re.match(r"setuptools\b", r) for r in build["requires"]), build["requires"]
    assert "ext-modules" not in _toml(SDK / "pyproject.toml").get("tool", {}).get("setuptools", {})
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


def _helper(*args: str) -> "subprocess.CompletedProcess":
    import subprocess
    import sys

    return subprocess.run([sys.executable, str(SDK / "packaging" / "requirements.py"), *args], capture_output=True,
                          text=True, timeout=60)


def test_the_install_helper_lists_the_extras_named_but_the_server_package():
    """`packaging/requirements.py` stands in for `pip install -e .[extras]` until the server
    package is on PyPI. It must drop that one requirement and nothing else, and list torch only when its extra is
    named, as pip would."""
    project = _project()
    extras = sorted(project["optional-dependencies"])
    done = _helper(*extras)
    assert done.returncode == 0, done.stderr
    expected = [d for extra in extras for d in project["optional-dependencies"][extra]
                if not d.startswith("tensorquill-server")]
    assert done.stdout.splitlines() == expected and "torch>=2.6" in expected
    assert _helper().stdout.splitlines() == [] and _helper("server").stdout.splitlines() == []
    assert _helper("dev", "torch").stdout.splitlines() == ["pytest", "torch>=2.6"]
    assert _helper("no-such-extra").returncode != 0


def test_the_install_helper_refuses_a_server_requirement_out_of_its_extra():
    """The two-step install must not hide a server requirement dropped, given a marker, or made a requirement of
    every install."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("requirements_helper", SDK / "packaging" / "requirements.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    good = {"torch": ["torch>=2.6"], "server": ["tensorquill-server>=0.1.0,<0.2"]}
    assert helper.listed([], good, ["torch", "server"], "here") == ["torch>=2.6"]
    for required, extras in (
        ([], {"torch": ["torch>=2.6"]}),
        ([], {"server": ['tensorquill-server>=0.1.0,<0.2; sys_platform == "linux"']}),
        ([], {"server": ["tensorquill-server"]}),
        (["tensorquill-server>=0.1.0,<0.2"], good),
        ([], {**good, "all": ["tensorquill-server>=0.1.0,<0.2"]}),
    ):
        with pytest.raises(SystemExit):
            helper.listed(required, extras, [], "here")


def test_ci_installs_the_sdk_through_the_helper_and_nowhere_resolves_the_unpublished_server():
    """Delete this with the helper once `tensorquill-server` is on PyPI and CI installs `-e .[...]` again."""
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.exists():
        pytest.skip("no workflow in this checkout")
    text = workflow.read_text(encoding="utf-8")
    assert not re.search(r"^\s*pip install -e ", text, re.M), "`pip install -e .` cannot resolve tensorquill-server yet"
    # Wave AO (BUG-30, lane AO-9): `requirements.py` writes a file first, so its failure fails the step.
    assert (text.count("pip install --no-deps -e .") == text.count('pip install -r "$RUNNER_TEMP/requirements.txt"')
            == text.count("python packaging/requirements.py ") >= 1)


def test_the_install_helper_reads_a_built_wheels_requirements(tmp_path):
    """The `--wheel` mode `packaging/smoke.sh` uses, on metadata written as setuptools writes it."""
    import zipfile

    def listed(name: str, *requires: str, extras: tuple = ()) -> "subprocess.CompletedProcess":
        wheel = tmp_path / name
        metadata = "Metadata-Version: 2.4\nName: tensorquill\nVersion: 0.0.1\n" + "".join(
            f"Provides-Extra: {extra}\n" for extra in ("dev", "torch", "server", "flight")) + "".join(
            f"Requires-Dist: {line}\n" for line in requires) + "\nThe long description, which may say Requires-Dist: x\n"
        with zipfile.ZipFile(wheel, "w") as z:
            z.writestr("tensorquill-0.0.1.dist-info/METADATA", metadata)
        return _helper("--wheel", str(wheel), *extras)

    good = ('pytest; extra == "dev"', 'torch>=2.6; extra == "torch"', 'tensorquill-server<0.2,>=0.1.0; extra == "server"',
            'pyarrow>=17; extra == "flight"')
    done = listed("good.whl", *good)
    assert (done.returncode, done.stdout.splitlines()) == (0, []), done.stderr
    done = listed("good.whl", *good, extras=("torch", "server"))
    assert (done.returncode, done.stdout.splitlines()) == (0, ["torch>=2.6"]), done.stderr
    assert listed("good.whl", *good, extras=("nope",)).returncode != 0
    # A wheel that lost the requirement, put a platform marker on it, or requires it of every install is refused.
    assert listed("dropped.whl", *good[:2]).returncode != 0
    assert listed("marked.whl", *good[:2], 'tensorquill-server<0.2,>=0.1.0; extra == "server" and sys_platform == "linux"'
                  ).returncode != 0
    assert listed("required.whl", *good[:2], "tensorquill-server<0.2,>=0.1.0").returncode != 0


def test_the_installed_pair_check_needs_the_standard_library_only():
    """`packaging/installed_pair.py` runs under the runner's or a container's bare Python, before anything is
    installed: an import of anything else (torch, pyarrow, tomli) would fail there before the check began."""
    import ast
    import sys

    if sys.version_info < (3, 10):
        pytest.skip("sys.stdlib_module_names is from Python 3.10")
    tree = ast.parse((SDK / "packaging" / "installed_pair.py").read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0}
    assert imported - {"__future__"} <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)



def test_the_linux_install_script_runs_the_pair_check_on_the_floor_and_the_newest_python_by_digest():
    """`packaging/linux_pair.sh` runs `installed_pair.py` in fresh containers of the SDK's floor and its newest
    Python, each run by the digest it names (a tag moved later cannot change what was checked), offering pip the
    folder of server wheels so that it must choose the platform's own."""
    text = (SDK / "packaging" / "linux_pair.sh").read_text(encoding="utf-8")
    assert 'IMAGES="${IMAGES:-python:3.10-slim python:3.14-slim}"' in text
    assert "{{index .RepoDigests 0}}" in text and '"$digest" bash -ec' in text
    assert 'python /in/installed_pair.py --server-wheel /in/server --sdk-wheel "/in/$SDK_WHEEL"' in text
    assert 'cp "$HERE/installed_pair.py" "$STAGE/"' in text



def _manylinux_tag():
    import importlib.util

    spec = importlib.util.spec_from_file_location("manylinux_tag", SERVER / "packaging" / "manylinux_tag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# What auditwheel 6.8.2 (`auditwheel show --json`) gave on Dec 3, 2026 for the aarch64 wheel of the server-wheels run
# on main for d14380b7, and for that wheel with its program replaced by Debian's /usr/bin/sort (python:3.12-slim) and by
# /usr/local/bin/python3.12, which needs libpython. Only the keys manylinux_tag.py reads are kept.
REPORT_GOOD = {"pure": False, "overall_tag": "manylinux_2_17_aarch64", "external_libs": {}}
REPORT_NEWER_GLIBC = {"pure": False, "overall_tag": "manylinux_2_38_aarch64", "external_libs": {}}
REPORT_OUTSIDE_POLICY = {"pure": False, "overall_tag": "linux_aarch64", "external_libs": {"libpython3.12.so.1.0": None}}
AARCH64 = "tensorquill_server-0.0.1-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl"


@needs_server
def test_a_tag_that_auditwheel_agrees_with_passes():
    tags = _manylinux_tag()
    assert tags.problems(AARCH64, REPORT_GOOD) == []
    # A tag that promises less than the program allows is no fault: a manylinux_2_28 tag on a 2.17 program.
    assert tags.problems("tensorquill_server-0.0.1-py3-none-manylinux_2_28_aarch64.whl", REPORT_GOOD) == []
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
    x86 = "tensorquill_server-0.0.1-py3-none-manylinux_2_17_x86_64.whl"
    assert any("names x86_64, auditwheel read aarch64" in line for line in tags.problems(x86, REPORT_GOOD))
    assert tags.problems(AARCH64, {**REPORT_GOOD, "pure": True}) == ["auditwheel finds no program or library in it"]
    assert tags.problems("tensorquill_server-0.0.1-py3-none-linux_aarch64.whl", REPORT_GOOD) == [
        "its file name's tag linux_aarch64 is no manylinux tag"]



@needs_server
def test_the_install_scripts_and_workflows_run_only_subcommands_the_server_has():
    """`testpypi_install.sh` ran `tensorquill-server detect --help`, a subcommand retired on Nov 30, 2026, so the
    first install from TestPyPI would have failed after the program had installed and run. Every subcommand a
    packaging script or a workflow gives the installed program must be one of the server's (its `Command` enum)."""
    source = (SERVER / "src" / "main.rs").read_text(encoding="utf-8")
    enum = source.split("enum Command {", 1)[1].split("\n}", 1)[0]
    known = {re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower() for name in re.findall(r"^    ([A-Z]\w*)", enum, re.M)}
    assert "protocol" in known, known
    files = [*sorted((SERVER / "packaging").glob("*.sh")), *sorted((SDK / "packaging").glob("*.sh")),
             *sorted((ROOT / ".github" / "workflows").glob("*.yml"))]
    used = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.lstrip().startswith("#"):
                used += [(path.name, word) for word in re.findall(r"/tensorquill-server\"? ([a-z][\w-]*)", line)]
    assert used, "no subcommand found: the pattern no longer reads these files"
    assert [(name, word) for name, word in used if word not in known] == []
