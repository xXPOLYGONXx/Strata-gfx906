# Strata for AMD gfx906 — a fork for MI50 / MI60 class cards

**This is a fork of [Strata](https://github.com/Niko1221/Strata) for the gfx906 series of AMD GPUs** — Instinct MI50,
Instinct MI60, Radeon Pro VII and Radeon VII (wave64, no matrix cores). What this fork adds is a container build that
makes the engines actually run on these cards, and the source changes that requires.

## Where the changes live

**The upstream Strata tree is the [`strata/`](strata/) git submodule**, pinned to a release tag (currently `v0.2.15`).
Nothing in it is edited — not one file — so the submodule is always exactly the upstream release it names.

**Every change this fork makes is in the [`gfx906-patches/`](gfx906-patches/) folder**, plus this `README.md`, which carries this
notice. The container applies those changes to a copy of the tree at build time: patch files for files it must change,
added source files for the ones it adds. A port onto a newer Strata is therefore a submodule bump and a refreshed patch
set, and the diff between two such ports is a handful of files instead of the whole engine.

## What was changed

- **The Qwen backend is Strata 0.2.34** (engine `0.1.84`, `qwen4exp` — including the one-engine Qwen4-35B-A3B route,
  `strata-q4-lite` having left every package in 0.2.32) and is built for gfx906 from the upstream sources
  as they are, with the missing CUDA→HIP mappings and two build fixes carried as patches.
- **The DeepSeek backend was ported to gfx906 as well, and is carried at version 0.2.13** — the last upstream release
  that still contained it. Upstream removed the DeepSeek engine from the tree in v0.2.14, so this fork vendors v0.2.13's
  `src/dsv41` engine (0.1.59), its `tools/dsv41` packer and its server package into `gfx906-patches/`, wires it back
  into the 0.2.15 CMake build, and compiles it for gfx906 behind a compat layer: no matrix cores, no `mma.sync`, no
  `__ldcv`, and F32 forms of the low-bit expert kernels.
- Both engines live in one image and one container. The model's own GGUF metadata decides which engine serves it — a
  DeepSeek set goes to `strata-dsv41`, anything else to `strata` — so there is nothing to choose at run time.

The build and run guide is **[`gfx906-patches/README.md`](gfx906-patches/README.md)**; the full manual, including
how ROCm is obtained, every build argument and setting, what the build is verified to do and how to read a failure, is
**[`gfx906-patches/REFERENCE.md`](gfx906-patches/REFERENCE.md)**.

## AI disclaimer

**All changes in this fork were made with the help of DeepSeek-V4.1-Flash, run on an RTX Pro 6000 with Strata.** The
port, the patches, the container build and the documentation in the `gfx906-patches` folder were produced in that assisted
workflow, then built and exercised on real gfx906 hardware. Treat it as you would any contributed code: read the
patches, run the verification script, and take your own numbers — `gfx906-patches/REFERENCE.md`, "Measuring on your
hardware", says how.

## Build and run, in short

First, once per clone, get the engine sources — they are a submodule:

```sh
git submodule update --init strata
```

All commands run from the repository root, the folder that contains `gfx906-patches/` and `strata/`.

```sh
# 1. build the image (both engines for gfx906; the long step, tens of minutes)
gfx906-patches/build-image.sh                     # -> strata-gfx906:0.2.15

# 2. configure once: the .env goes BESIDE the compose file - that is where compose reads it
cp gfx906-patches/.env.example gfx906-patches/.env   # then set STRATA_MODEL_DIR / STRATA_DATA_DIR / MODEL_GGUF
                                                            # and, on rootless Docker, MEMLOCK (see below)

# 3. pack the model for the engine that will serve it (once per model)
docker compose -f gfx906-patches/docker-compose.yml run --rm strata pack

# 4. serve it
docker compose -f gfx906-patches/docker-compose.yml up -d
docker compose -f gfx906-patches/docker-compose.yml logs -f       # "healthy" when the API answers

# 5. ask it something
KEY=$(docker compose -f gfx906-patches/docker-compose.yml exec -T strata cat /data/state/api-key)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"<model-id>","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Before you start: a gfx906 card with a working `amdgpu` driver, Docker (rootless works), and the model as GGUF — the
container expects the host folder in `STRATA_MODEL_DIR` and mounts it read-only at `/models`. On rootless Docker also set
`MEMLOCK` in that `.env` to the user's hard limit in bytes (`ulimit -Hl` × 1024, usually `8388608`): the daemon cannot
raise it, and without it the container refuses to start with `error setting rlimits for ready process: error setting
rlimit type 8: operation not permitted`. Requirements, the full walkthrough and the sample configurations are in
[`gfx906-patches/README.md`](gfx906-patches/README.md).

---

## The upstream sources

The Strata sources themselves are not in this repository: they are the **`strata/` git submodule**, pinned to an
upstream release tag (`v0.2.34` as of this commit). That is what makes a port to a newer Strata a one-line diff - bump
the submodule pointer, refresh the patches, rebuild:

```sh
git clone --recurse-submodules https://github.com/xXPOLYGONXx/Strata-gfx906   # or, in an existing clone:
git submodule update --init strata

git -C strata describe --tags             # what is pinned now

git -C strata fetch --tags
git -C strata checkout v0.2.34            # the tag you want (v0.2.34 is the newest upstream release)
gfx906-patches/verify-container-files.sh  # do the patches still apply? it names any that do not
git add strata
git commit -m "[gfx906] strata v0.2.34"
```

`git -C strata` runs the submodule's git, so none of that needs a `cd`. The pin is a gitlink in this repository's
commit: nothing inside `strata/` is committed here, and `.gitmodules` does not change on a bump.

Their README, docs and licence live there: [`strata/README.md`](strata/README.md),
[`strata/docs/`](strata/docs), [`strata/LICENSE`](strata/LICENSE). Nothing in `strata/` is edited - see
[`gfx906-patches/patches/README.md`](gfx906-patches/patches/README.md) for why, for how a change is carried instead, and
for [the whole bump](gfx906-patches/patches/README.md#when-upstream-moves-again): the patch refresh, and the version
strings in `gfx906-patches/` that a bump also updates.
