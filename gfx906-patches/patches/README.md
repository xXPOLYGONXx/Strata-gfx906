# Patches for the gfx906 container

The image in `gfx906-patches` is built from a clean copy of the Strata tree, the repository's `strata/` submodule.
Nothing in that tree is edited by hand, so an image can always be rebuilt against whatever release the submodule pins.
Eleven patches carry this port onto 0.2.44 (engine 0.1.96); the gfx906 fixes came out of real builds, one failure at a
time. A measured decode default sits in `optional/` and is deliberately NOT applied (see below).
Any change this container needs — or any local experiment someone wants to try — lives here as a patch file, and a new
file lives in `added-source-files/`.

`apply-source-patches.sh` runs before CMake, in the Dockerfile's build stage:

```
added-source-files/<path>        copied to <tree>/<path>      (new files: the dsv41 engine and header, the CMake module)
patches/*.patch                  applied, in file-name order  (changes to files the repository already has)
patches/optional/**              ignored
```

- A patch that does not apply stops the build and names the file. A half-applied change must not reach a container.
- A patch that is already applied is skipped, so a rebuild of a tree that carries the change still works.
- `git apply` is tried first, `patch -p1` second (a staging copy without `.git` still applies).

## What is applied

| Patch | Backend | What it does |
| --- | --- | --- |
| `0001-both-gfx906-compat-missing-mappings.patch` | both | the `cuda*`→HIP mappings the compat layer is missing: the 4-bit expert fill's error codes, an occupancy query, function and pointer attributes, a graph flag, `cudaMemset2DAsync` (session.cpp) and the P2P pair of the multi-card probe. **Required**: without it the engine targets stop on an unmapped name. Refreshed for 0.2.29 - each name was a real build failure, in the order the build stopped. |
| `0002-ds41-vendored-engine-cmake.patch` | both | the build wiring for the vendored DeepSeek engine: `CMakeLists.txt` calls `cmake/strata_dsv41.cmake` once the gfx906 backend has set up `CUDA::cudart`, `CUDA::cublas` and `strata_prefill`; `cmake/strata_ggml.cmake` builds ggml-cpu with BMI2 OFF when `STRATA_BUILD_DSV41` is on, as upstream's own dsv41 block did. On gfx906 the upstream native dsv41 targets are excluded, while other backends retain them; `apply-source-patches.sh` installs the vendored engine as a complete overlay so upstream-only files cannot leak into it. |
| `0003-both-gfx906-hip-runtime-include.patch` | both | `-include cuda_runtime.h` for every HIP translation unit, which is what nvcc does for CUDA. Without it `engine/src/kernels/cuda/qsa.cu` stops in `kv_fp8.hpp` (`unknown type name '__forceinline__'`, then a `uint8_t` cascade): those headers are included before the .cu file's own runtime include. |
| `0005-both-gfx906-fuse-wait-default.patch` | both | **NOT APPLIED** (lives in `optional/` as `0005-NOT-APPLIED-...`). gfx906 defaults `STRATA_FUSE_WAIT=1`: the verify window's plan-flag and CPU-rows-flag waits fold into the copy kernels after them (143-amdk), two fewer dependent graph nodes per doorbell layer; upstream defaults this on gfx12 only, and a gfx906 build compiles the CUDA branch of `fuse_wait_on()`, default off. Byte-identical output proven (residual taps), but the decode delta could not be reproduced: a first serve run measured +3-6% (32.7/34.7/35.6 vs 31.9/33.8 tok/s), and a FUSE_WAIT-alone run landed inside the baseline's own run-to-run spread (31.1/31.9/34.1), with the per-window stage sum worse (30.5 vs 23.1 ms). Cross-run tok/s on this engine is confounded by draft acceptance (the adaptive tier's placement changes accepted drafts, hence the window count), so no default change is justified by measurement. Numbers and method: `../bench-results/2026-12-09-gfx906-roundtrip/README.md`. |
| `0007-both-gfx906-lend-ring-reserve.patch` | both | refreshed for 0.2.44 (the two sizing loops gained `STRATA_HAVE_Q4S` branches; the rule is added to both). A split whose stage caches would hold **every** profiled pair leaves `--prefill`'s lend ring nothing to borrow; the prompt path then allocates its own buffers, and on this host that start hangs (reproduced 4x on 2 cards, 5x on 4 cards: engine at ~1 core, every GPU idle, 10+ minutes with no progress). Keeps `Prefill::ring_slots_for(chunk) + 8` slots back, on CUDA0's cache and on each stage's; a cache with room, a run without `--prefill`, and a single card are unchanged. With it, the 2-card Qwen4 start reached READY in ~3 min (5120 → 4728 slots per stage). Observation on one host, not a controlled A/B. |
| `0006-both-gfx906-q8-row-blocked-experts.patch` | both | refreshed for 0.2.44 (anchors moved; `Fmt<8>`/`S27<8>` unchanged upstream). **Q8_0 on the row-blocked grouped kernels** (`s27_gu_kernel` / `S27<8>`, the `STRATA_EXPERT_V2K` path), default in a gfx906 build, with this card's shapes (`RD=2`, `RG=4`) and `STRATA_TSUM` sums. The v2k condition listed only Q4_K / Q5_K gate/up, so a Q8_0 layer ran `native_gu_kernel` — the file's own words: *"one entry at a time, the weight words re-read per column"*. Measured (4x MI60, `native_expert_bench`, real Q8_0 rows, whole call): T=1 92.3 → 87.5 µs, T=4 242.6 → **100.0 µs (2.43x)**, T=8 471.7 → **180.6 µs (2.61x)**; `0 differing` at every width. `STRATA_EXPERT_V2K=0` restores the old kernels; `STRATA_V2K_RG/_RD` and `STRATA_TSUM` keep the tuning knobs. |
| `0010-both-gfx906-mi50-perf-graft.patch` | both | **the MI50 performance graft** (rpcribari/Strata [platinum-r101](https://github.com/rpcribari/Strata/releases/tag/platinum-r101) / Niko1221/Strata [PR #5361](https://github.com/Niko1221/Strata/pull/5361), the `rp-graft-0214` line), originally ported onto 0.2.34, refreshed for 0.2.44, and **extended with the Q8_0 experts on the repacked GEMM** (`rp::supported()` + `gather_group_q8_0_kernel` in `added-source-files/engine/src/prefill/rp_moe.cu`; `prefill.cpp` passes the down type). The image builds `-DSTRATA_MMQ=ON`: `strata_cuda_mmq()` compiles llama.cpp's MMQ prompt kernels from the tree's re-vendored ggml-cuda subset (MIT, in `added-source-files/`, whose `vendors/hip.h` carries the macro guard) with the rp repacked GEMM beside them; the prompt path's defaults (`STRATA_PF_RP`, `STRATA_DENSE_MMQ`, `STRATA_MMQ_KQ`, `STRATA_DENSE_RP`, `STRATA_HIP_PROMPT_F16`, each `=0` turns that part off) are set by the engine on a gfx906 build. The graft's decode-side hunks are deliberately NOT here (no measured gain on this host). Measured on 4x MI50, Qwen3.8-Flash-Next Q8_0, against plain v0.2.34, bitwise-checked (`STRATA_PF_RP_CHECK=1`, 2000 products, 0 differ): **968.6 → 1184.7 tok/s prefill-8K** (+22.3%; ~1.9K: 524.7 → 638.2, +21.6%; decode unchanged) - `../bench-results/2026-12-21-gfx906-q8rp-0234/`. The `q4_lite` engine build stays without MMQ: the graft's expert routing carries the Flash-Next geometry's shapes. |
| `0012-both-gfx906-q4-opt-gate-guard.patch` | both | keeps the CUDA-only Q4 QSA gate quantization out of gfx906 q4_lite links. Upstream v0.2.44 guards the call with `STRATA_Q4_OPT` and the language macros but not `STRATA_HIP_GFX906`, while the declaration and definition are excluded from HIP; gfx906 uses the existing native fallback instead. |
| `0013-nemochonk-gguf-tokenizer.patch` | nemochonk | accepts the community NemoChonk GGUF's exact `tokenizer.ggml.pre=tekken-num3` name as the already implemented Tekken v15/NemoChonk rule and ships that rule when extracting the serve tokenizer. This enables native GGUF serving without changing token ids or guessing at other `tekken-*` variants. |
| `0014-nemochonk-prefill-pipeline.patch` | nemochonk | adds the opt-in, restricted two-GPU chunk prefill pipeline and native `--serve` eligibility integration. It preserves serial fallback for ineligible configurations and does not change defaults or include the slower experimental GCN DP4A adapter. |
| `0011-gfx906-wave-rows2.patch` | both | **2 rows per wave in the gfx906 dense Q8_0 MMVQ kernel** (`native_mmvq_wave_kernel`, `STRATA_WAVE_ROWS2`, default on). The wave64 kernel ran one output row per wave; two rows per wave shares each column's x-block loads across rows (they CSE) and halves the block count. Measured on qwen4-35B-A3B's decode shapes (16 weight copies, Q8_0, % of the 772 GB/s peak): ssm_out/QSA-out 4096->2048 **25 -> 46-64% at every T** (the 45us cliffs are gone); qkv/QSA-q 2048->8192, gate 2048->4096, head **+17-24 pts at T>=3**; shared-down 512->2048 at T=2-3 **3 -> 21-23%**. Small-n_out shapes (k/v, HC, router) and T=2 of the 2048->8192/4096 family lose, so the gate is shape- and T-scoped; `STRATA_WAVE_ROWS2=0` restores R=1. Bitwise identical to R=1 (per-row kbx order, lane mapping and butterfly unchanged; only block->row assignment moves) - verified: identical greedy outputs, 3 prompts x 128 tokens. Production A/B (qwen4 Q8, 2x MI50, 5x512-token medians, alternating instances): **72.8 -> 78.1 tok/s median, +7.3%, 3/3 rounds on>off** (even the worst on-round 74.8 beats the best off-round 73.0). `../bench-results/2026-12-22-dense-mmvq-bench/`. |

**Dropped at the v0.2.44 bump:** `0004-both-gfx906-hybrid-group-fallbacks.patch` and
`0008-both-gfx906-gemm-bf16-out-lt-guard.patch` are no longer needed: upstream now guards the deferred-GDN call sites
and the BF16-out call itself. They were removed rather than left as failing patches.

The gfx906 backend itself is part of the upstream tree (`strata/engine/CMakeLists.txt` builds the CUDA targets through
`strata/engine/include/strata/platform/hip_compat/` when `-DSTRATA_HIP_GFX906=ON`, and `strata/docs/AMD_HIP.md`
documents the gfx906 switches), so it needs no patch.

## The DeepSeek engine is vendored, not patched

Upstream removed the DeepSeek-V4.1 engine from the source tree in **v0.2.14** (commit series "DeepSeek out (1/7)..(7/7)"):
`src/dsv41`, `tools/dsv41`, the dsv41 headers, its CMake targets and the server-side code paths are gone; only a frozen
feed entry for Strata 0.2.13 and earlier is left.

This container still serves DeepSeek-V4.1-Flash on gfx906 cards, so it carries the last tree that had the engine:

| Where | What |
| --- | --- |
| `added-source-files/src/dsv41/` | the engine's sources (v0.2.13, engine 0.1.59, MIT, from Project Maya's `maya-ds4`), with this card's changes baked in — see `added-source-files/src/dsv41/GFX906-CHANGES.md` |
| `added-source-files/include/strata/dsv41/` | its headers, `hip_extra.h` (its compat mappings) and `hip_gfx906.h` (the few names only this engine uses) |
| `added-source-files/tools/dsv41/` | the packer (`pack_gguf.py`) and its helpers.  The lab scripts beside it (`ista_intake.py` and friends) keep upstream's own hardcoded paths — they are the maintainers' intake tools, nothing the container runs uses them |
| `added-source-files/cmake/strata_dsv41.cmake` | the target definitions, called by patch `0002` |
| `serve-ds41/serve_ds41/` | v0.2.13's `serve/` package (renamed `serve_ds41`): the DeepSeek family switch, DSML tool calls and its picture tower, which 0.2.34's server no longer has |

The engine's gfx906 changes used to be patches `0003`-`0006` against the 0.2.7 tree. They are now part of the vendored
copy because the code is ours to ship: the same guards (`#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)`
around the WMMA/tensor-core paths, `tc_ok()` false on gfx906, the arithmetic BF16/E4M3 conversions, volatile loads
instead of `__ldcv`, no `%globaltimer` asm), re-derived for 0.1.59's line numbers. `GFX906-CHANGES.md` lists the six
files and what each change is.

## Which backend a patch belongs to

The image carries the main Qwen/DeepSeek engines plus native Inkling and NemoChonk engines, so every patch says which
family it is for, in its own first line and in its file name:

```
# backend: both      both engines
# backend: ds41      the DeepSeek engine only
# backend: qwen      the Qwen engine only
# backend: inkling   the Inkling engine only
# backend: nemochonk the NemoChonk engine only
```

The build prints the tag it found while applying each one (`[patches] [both] 0001-…: applied`).

## `optional/`

`optional/` holds reviewed changes that are **not** applied. They are real patches against the current tree, verified to
apply; they are off because upstream makes that behaviour opt-in, and this container does not change defaults on its own.
To use one, copy it into this folder and rebuild:

```sh
cp gfx906-patches/patches/optional/0007-qwen-gfx906-attn-query-swizzle-default.patch gfx906-patches/patches/
docker compose -f gfx906-patches/docker-compose.yml build
```

| Patch | Backend | What it does |
| --- | --- | --- |
| `optional/0007-qwen-gfx906-attn-query-swizzle-default.patch` | qwen | refreshed for 0.2.34 (path prefix `engine/`). `STRATA_GFX906_ATTN_QUERY_SWIZZLE` on by default (unset = on, `0`/`false`/empty = off). Upstream's own bench made it worth offering: +14.6% on the QSA attention component, +1.19% prompt, −1.05% latency, token ids unchanged (`bench/results/2026-10-08-gfx906-qsa-query-swizzle`). |

## Adding a patch

1. Make the change in a checkout you can throw away.
2. Write the diff with paths from the repository root, so `-p1` works:

   ```sh
   git diff > gfx906-patches/patches/0007-both-short-name.patch
   ```

   One problem per patch, a file name that starts with the next number and the backend (`both-`, `ds41-`, `qwen-`), and a
   first line `# backend: <backend>` so `apply-source-patches.sh` and `verify-container-files.sh` can report it.
3. Check that it applies to the current tree, and to a tree that already has it:

   ```sh
   git apply --check gfx906-patches/patches/0007-both-short-name.patch
   gfx906-patches/verify-container-files.sh
   ```

4. Rebuild the image. The build prints `[patches] [both] 0007-both-short-name.patch: applied`.

A patch that changes engine behaviour should say in its header what was measured, on which card and with which model —
the same rule as `CONTRIBUTING.md` asks of a pull request. A patch that changes a default belongs in `optional/` rather
than here, unless the container cannot work without it.

## When upstream moves again

The tree is the `strata/` submodule, so a new Strata is a new commit for it and nothing else in this repository changes.

### What is pinned, and how to see it

```sh
git submodule status              # "+464a7bde8… strata (v0.2.44)" - the pointer and the tag it lands on
git -C strata describe --tags     # v0.2.44
git -C strata status --porcelain  # nothing: the tree IS that tag, not a modified copy of it
```

The pin is a gitlink in this repository's commit: nothing inside `strata/` is committed here, and `.gitmodules` does not
change on a bump.

### Pinning a newer release

```sh
git -C strata fetch --tags
git -C strata checkout v0.2.44                  # the tag you want; a detached HEAD is expected here
git -C strata diff --stat v0.2.43..v0.2.44 | tail -3     # what upstream actually changed
gfx906-patches/verify-container-files.sh                  # does the patch set still apply?
git add strata
git commit -m "[gfx906] strata v0.2.44"
```

`git -C strata` runs the submodule's git, so none of this needs a `cd`, and pinning to a tag rather than a branch is
deliberate: the image is built from a release, and `git describe --tags` can then name what is pinned. A commit works
too (`git -C strata checkout <sha>`) - it just cannot be named.

### What else a bump touches

The pin is the tree. These are the values this folder states by hand, and a bump that misses them leaves the docs and
the image labels claiming the old release:

| Where | What |
| --- | --- |
| `build-image.sh` | `TAG=${TAG:-0.2.44}`, the image tag a plain build produces |
| `docker-compose.yml` | `image: ${STRATA_IMAGE:-strata-gfx906:0.2.44}` |
| `Dockerfile` | `ARG STRATA_VERSION=0.1.96`, the image label - the tree's own `project()` version |
| `README.md`, `REFERENCE.md` | the release and engine numbers in the text, and the evidence under "What this build is verified to do", which is a measurement of one specific build |

### When a patch no longer applies

A patch that no longer matches is the normal case on that move. `verify-container-files.sh` names it, its "the patch
set" section being the one that applies every patch to a clean copy of the tree; refresh it with

```sh
cd strata && git apply ../gfx906-patches/patches/0001-....patch   # fix the rejects by hand, then
git diff > ../gfx906-patches/patches/0001-....patch
```

and run the script again. If a file a patch changes has moved or gone upstream, the fix belongs in the patch (a new
path) or, for a source file that upstream dropped, in `added-source-files/`. The vendored DeepSeek engine is frozen at
v0.2.13 and does not follow upstream at all: it is a copy, not a patch, so a move leaves it as it is until someone
ports it again.

The pin is the release the image was built and exercised against, so bump it in a commit of its own, with the image
build that followed it.
