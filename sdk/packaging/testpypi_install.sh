#!/usr/bin/env bash
# Clean install of `tensorquill` from TestPyPI in Linux containers.
#
#   sdk/packaging/testpypi_install.sh [version]
#
# Run it after the files are on TestPyPI. With no version it uses the one in server/Cargo.toml.
# It needs Docker (or set CONTAINER=podman). The container has the machine's own architecture,
# so on an Apple Silicon Mac it tests the arm64 wheel and on an x86_64 machine the x86_64 one;
# set PLATFORM=linux/amd64 or PLATFORM=linux/arm64 to choose (the other one runs under emulation).
#
# tensorquill alone comes from TestPyPI, with --no-deps so that nothing else can come from there; the check needs
# nothing it requires. It passes only if pip took the manylinux_2_17 wheel and its program reports the package's
# protocol and version. A second container (Alpine, musl) must get the py3-none-any wheel and no program.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VERSION="${1:-$(sed -n '/^\[package\]/,/^\[/s/^version *= *"\(.*\)"/\1/p' "$HERE/../../server/Cargo.toml")}"
CONTAINER="${CONTAINER:-docker}"
INDEX="https://test.pypi.org/simple/"
PLATFORM_ARGS=()
if [ -n "${PLATFORM:-}" ]; then PLATFORM_ARGS=(--platform "$PLATFORM"); fi

echo "tensorquill==$VERSION from $INDEX"

"$CONTAINER" run --rm ${PLATFORM_ARGS[@]+"${PLATFORM_ARGS[@]}"} -e VERSION="$VERSION" -e INDEX="$INDEX" \
  -v "$HERE/check_wheel.py:/check_wheel.py:ro" python:3.12-slim bash -ec '
    python -m venv /tmp/venv
    /tmp/venv/bin/pip install --no-cache-dir --no-deps --index-url "$INDEX" "tensorquill==$VERSION"
    /tmp/venv/bin/python /check_wheel.py installed "manylinux_2_17_$(uname -m)"
    /tmp/venv/bin/tensorquill-server protocol
    echo "glibc container: the manylinux_2_17 wheel installed and the program ran"
  '

"$CONTAINER" run --rm ${PLATFORM_ARGS[@]+"${PLATFORM_ARGS[@]}"} -e VERSION="$VERSION" -e INDEX="$INDEX" \
  -v "$HERE/check_wheel.py:/check_wheel.py:ro" python:3.12-alpine sh -ec '
    python -m venv /tmp/venv
    /tmp/venv/bin/pip install --no-cache-dir --no-deps --index-url "$INDEX" "tensorquill==$VERSION"
    /tmp/venv/bin/python /check_wheel.py installed any
    echo "musl container: the py3-none-any wheel installed, with no program"
  '

echo "PASSED: tensorquill $VERSION from TestPyPI"
