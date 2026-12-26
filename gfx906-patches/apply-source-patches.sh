#!/bin/sh
# apply-source-patches.sh - apply the patches for a gfx906 build to a Strata source tree, in file-name order.
#
#   sh gfx906-patches/apply-source-patches.sh [SOURCE_TREE]
#
# SOURCE_TREE defaults to strata/, the upstream Strata tree as a git submodule beside gfx906-patches/ (init it with
# `git submodule update --init`).  Pass a path to patch another tree: a tarball, a newer release, a staging copy.
#
# The image is built from a clean tree: nothing in it is edited by hand, so a container can always be rebuilt against the
# current sources.  A change this container needs (or a local fix someone wants to try) lives as a patch file instead
# of an edit.
#
#   gfx906-patches/added-source-files/<path>     copied to <tree>/<path>     (new files; the dsv41 gfx906 header)
#   gfx906-patches/patches/*.patch  applied, in name order
#
# Paths are the tree's own, so a file added to the engine is added-source-files/engine/<path> and one added to the server
# is added-source-files/terminal/<path> (upstream moved the top level into app/ engine/ terminal/ docs/ tools/ for 0.2.16; before
# that the same path had no prefix).  Patches carry the same prefixes, so they apply with -p1 from the tree root either way.
#
# each patch says at the top which backend it belongs to:
#
#   # backend: both      both engines (`strata` and `strata-dsv41`)
#   # backend: ds41      the DeepSeek engine only
#   # backend: qwen      the Qwen engine only (none of these is applied)
#
# PATCH_DIR / FILES_DIR override the two folders, and SKIP_FILES=1 leaves the copy out (for a tree that already has the
# new files).  A patch that is already applied is skipped; a patch that does not apply stops the build with the patch
# name, which is the point - a half-applied change must not reach the container silently.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DIR=${PATCH_DIR:-$HERE/patches}
FILES=${FILES_DIR:-$HERE/added-source-files}

say() { printf '%s\n' "$*" >&2; }

# the tree to patch: strata/, the upstream submodule beside gfx906-patches/, unless one was passed
ROOT=${1:-$HERE/../strata}
[ -d "$ROOT" ] || {
    say "[X] no Strata source tree at $ROOT"
    say "    the tree is the upstream submodule: git submodule update --init strata"
    say "    or name one: sh gfx906-patches/apply-source-patches.sh <tree>"
    exit 1
}
ROOT=$(CDPATH= cd -- "$ROOT" && pwd)

# ---------------------------------------------------------------- 1. the new files
if [ "${SKIP_FILES:-0}" = "1" ]; then
    say "[files] SKIP_FILES=1: not installing added-source-files/"
elif [ -d "$FILES" ]; then
    # v0.2.44 upstream ships its own native src/dsv41.  The fork's vendored gfx906
    # engine is an overlay, not a patch of that tree: remove the native directories
    # first so files which exist only upstream cannot leak into the vendored build.
    # The vendored CMake module is the marker that this overlay is intended.
    if [ -f "$FILES/engine/cmake/strata_dsv41.cmake" ] && [ -d "$FILES/engine/src/dsv41" ]; then
        for rel in engine/src/dsv41 engine/include/strata/dsv41 terminal/tools/dsv41; do
            if [ -d "$ROOT/$rel" ]; then
                rm -rf "$ROOT/$rel"
                say "[files] $rel: removed upstream/native copy for the vendored gfx906 overlay"
            fi
        done
    fi
    # one file at a time (no -r merge): these paths are new files this container owns
    (cd "$FILES" && find . -type f -print) | while IFS= read -r rel; do
        rel=${rel#./}
        src=$FILES/$rel
        dst=$ROOT/$rel
        if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
            say "[files] $rel: already there"
        else
            mkdir -p "$(dirname "$dst")"
            cp -a "$src" "$dst"
            say "[files] $rel: installed"
        fi
    done
else
    say "[files] no folder $FILES: nothing to install"
fi

# ---------------------------------------------------------------- 2. the patches
[ -d "$DIR" ] || { say "[patches] no folder $DIR: nothing to apply"; exit 0; }
set -- "$DIR"/*.patch
[ -e "$1" ] || { say "[patches] no *.patch in $DIR: nothing to apply"; exit 0; }

# `git apply` works on a plain directory (no repository needed); `patch` is the fallback for trees without git.
apply_patch() {
    p=$1
    tag=$2
    # -C "$ROOT": the tree is not necessarily the working directory (the image's is /src, the tree /src/strata), and
    # the patch paths are the tree's own
    if git -C "$ROOT" apply --check --reverse "$p" 2>/dev/null; then
        say "[patches] $tag $(basename "$p"): already applied"
        return 0
    fi
    if git -C "$ROOT" apply --check "$p" 2>/dev/null; then
        git -C "$ROOT" apply "$p"
        say "[patches] $tag $(basename "$p"): applied"
        return 0
    fi
    if patch -p1 -d "$ROOT" --dry-run -i "$p" >/dev/null 2>&1; then
        patch -p1 -d "$ROOT" -i "$p" >/dev/null
        say "[patches] $tag $(basename "$p"): applied (patch)"
        return 0
    fi
    say "[X] $(basename "$p") does not apply to this tree.  git apply says:"
    git -C "$ROOT" apply --check "$p" 2>&1 | sed 's/^/    /' | head -10
    say "    Refresh it against the current sources:"
    say "    cd <tree> && git apply gfx906-patches/patches/$(basename "$p")   # fix the rejects, then"
    say "    git diff > gfx906-patches/patches/$(basename "$p")"
    exit 1
}

cd "$ROOT"
for p in "$@"; do
    # the patch's own first line says which backend it belongs to ("# backend: both|ds41|qwen")
    backend=$(sed -n 's/^# backend: *\([a-z0-9]*\).*/\1/p' "$p" | head -1)
    apply_patch "$p" "[${backend:-untagged}]"
done
say "[patches] done"
