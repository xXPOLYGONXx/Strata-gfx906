#!/usr/bin/env bash
# build-image.sh - build the gfx906 image from the CURRENT checkout, with a lean build context.
#
# `docker compose build` sends this repository as the context, .git folders included (the upstream submodule's history is
# 40+ MB that the build never reads).  This script copies the tree without .git, build folders and virtualenvs into a
# temporary folder and builds from there, so a build always starts from the sources on disk - the upstream tree in
# strata/ (the submodule) and the patches in gfx906-patches/gfx906/patches included.
#
# The submodule must be there: git submodule update --init strata
#
#   gfx906-patches/gfx906/build-image.sh                       # image strata-gfx906:0.2.15
#   IMAGE=strata-gfx906 TAG=dev gfx906-patches/gfx906/build-image.sh
#   gfx906-patches/gfx906/build-image.sh --no-cache --build-arg STRATA_BUILD_JOBS=8
#
# Extra arguments go to `docker build`.  A machine without network cannot build this image: the pinned llama.cpp and
# the Python requirements are fetched.  See gfx906-patches/gfx906/README.md.
set -euo pipefail

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(CDPATH= cd -- "$HERE/../.." && pwd)
IMAGE=${IMAGE:-strata-gfx906}
TAG=${TAG:-0.2.15}

command -v docker >/dev/null 2>&1 || { echo "[X] docker is not on the PATH" >&2; exit 1; }
[ -f "$REPO/strata/CMakeLists.txt" ] || {
    echo "[X] the Strata source tree is missing at $REPO/strata" >&2
    echo "    it is the upstream submodule: git submodule update --init strata" >&2
    exit 1
}

CTX=$(mktemp -d "${TMPDIR:-/tmp}/strata-gfx906-ctx.XXXXXX")
cleanup() { rm -rf "$CTX"; }
trap cleanup EXIT

echo "[i] staging the build context from $REPO" >&2
tar -C "$REPO" -cf - \
    --exclude=./.git \
    --exclude=./strata/.git \
    --exclude=./build \
    --exclude='./build-*' \
    --exclude=./.venv \
    --exclude=./strata/build \
    --exclude='./strata/build-*' \
    --exclude=./strata/.venv \
    --exclude=./Strata-data \
    --exclude=./strata/Strata-data \
    --exclude='./*.log' \
    --exclude='./strata/*.log' \
    . | tar -C "$CTX" -xf -

echo "[i] docker build -t ${IMAGE}:${TAG}" >&2
docker build \
    -f "$CTX/gfx906-patches/gfx906/Dockerfile" \
    -t "${IMAGE}:${TAG}" \
    "$@" \
    "$CTX"

echo "[i] built ${IMAGE}:${TAG}" >&2
echo "[i] next: docker compose -f gfx906-patches/gfx906/docker-compose.yml run --rm strata pack" >&2
