#!/usr/bin/env bash
# The installed-pair check (installed_pair.py) in fresh Linux containers, from built wheels.
#
#   packaging/linux_pair.sh <folder of tensorquill-server wheels> <tensorquill-*.whl>
#
# The folder holds the server wheels as the server-wheels workflow makes them (gh run download puts each in a folder
# of its own; any depth is read): pip in the container chooses among them as it would on an index, and the check fails
# if it took the fallback wheel, which has no program. Each image (IMAGES, default python:3.11-slim and
# python:3.14-slim, the SDK's floor and its newest Python) is pulled and run by its digest, which is printed. The
# container has the machine's architecture unless PLATFORM is set (linux/amd64 or linux/arm64; the other one runs
# under emulation, which is slow: linux/amd64 under colima on an Apple M1 Pro spent over 10 minutes in pip alone on
# Dec 3, 2026, and was not run to the end). The wheels and the scripts go in over standard input, so no folder needs to be shared with
# Docker. Torch comes from PyTorch's CPU index (TORCH_INDEX_URL to change it), everything else from PyPI.
# It needs Docker, or CONTAINER=podman.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SERVER_DIR="$(cd "$1" && pwd)"
SDK_WHEEL="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
CONTAINER="${CONTAINER:-docker}"
IMAGES="${IMAGES:-python:3.11-slim python:3.14-slim}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
PLATFORM_ARGS=()
if [ -n "${PLATFORM:-}" ]; then PLATFORM_ARGS=(--platform "$PLATFORM"); fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/server"
find "$SERVER_DIR" -name 'tensorquill_server-*.whl' -exec cp {} "$STAGE/server/" \;
test -n "$(ls "$STAGE/server")" || { echo "no tensorquill_server-*.whl under $SERVER_DIR"; exit 1; }
cp "$SDK_WHEEL" "$STAGE/"
cp "$HERE/installed_pair.py" "$STAGE/"
echo "server wheels offered:"; ls "$STAGE/server"
echo "SDK wheel: $(basename "$SDK_WHEEL")"

for image in $IMAGES; do
  "$CONTAINER" pull ${PLATFORM_ARGS[@]+"${PLATFORM_ARGS[@]}"} -q "$image" >/dev/null
  digest="$("$CONTAINER" image inspect --format '{{index .RepoDigests 0}}' "$image")"
  echo "== $image ($digest)"
  tar -C "$STAGE" -cf - . | "$CONTAINER" run --rm -i ${PLATFORM_ARGS[@]+"${PLATFORM_ARGS[@]}"} \
    -e SDK_WHEEL="$(basename "$SDK_WHEEL")" -e TORCH_INDEX_URL="$TORCH_INDEX_URL" "$digest" bash -ec '
      mkdir /in && tar -C /in -xf -
      echo "$(python --version), $(ldd --version | head -n 1), $(uname -m)"
      python /in/installed_pair.py --server-wheel /in/server --sdk-wheel "/in/$SDK_WHEEL" \
        --torch-index-url "$TORCH_INDEX_URL"
    '
done
echo "PASSED in: $IMAGES"
