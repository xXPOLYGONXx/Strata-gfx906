# HANDOFF — gfx906 performance work (branch `gfx906-fused-routed-experts`)

> Historical handoff. The current branch is `gfx906/strata-v0.2.44-nemochonk`, with the submodule at v0.2.44. The
> measurements and branch-specific instructions below were written for the earlier 0.2.29/0.2.34 work; use the current
> README and `bench-results/2026-12-26-gfx906-v0.2.44-nemochonk/` for the latest verification.

Written 2026-12-09 at commit `0037446`. Read this whole file before touching anything.

**Use pi's `todo` tool to track this work.** Create the tasks in §8 with `todo` (`action: "create"`, `tasks: [...]`),
mark one `in_progress` before starting it and `completed` immediately when it is done — never batch completions, and
never mark something completed while a build or a measurement is failing. Keep exactly one task `in_progress`.

---

## 1. TL;DR — the task pivoted. Do not build the fused kernel.

The branch was opened to build a **wave64 fused routed-expert kernel** for gfx906, on the claim that Strata issues
~960–1440 expert kernel launches per token on these cards where a Strix Halo issues ~2 per layer, making decode
launch-bound.

**That claim was wrong and has been withdrawn** (commit `0037446`). The fusion already exists:

- `native_expert_grouped` (`strata/engine/include/strata/kernels/iq_kernels.hpp`) already takes **all** top-k experts
  in one call — `grp_ptr[g]`, `grp_start[g]`, `grid_groups` groups side by side in a single launch.
- `session_capture` (`strata/engine/src/core/session.cpp:307`) already captures **two graphs per layer**, split at the
  router, with a doorbell so the host CPU pool works while the GPU runs.
- Measured: one layer's whole routed-expert step at one token is **~90 µs**, gate/up at **590 GB/s = 76% of this
  card's measured 772 GB/s peak**. Across 48 layers that is **~4.3 ms/token**, not 17 ms.

The error was methodological: a real microbenchmark (11.8 µs per dependent launch) was multiplied by a launch count
**inferred from arithmetic** (layers × top-k × 3) that was never checked against the code. Do not repeat that. Every
number in this file is either measured here or quoted from upstream's own source with the file and line.

**The real open problem is in §5.** ~20 ms of a ~25 ms per-token budget is unaccounted for, and upstream's own header
already names the likely cause and the fix.

---

## 2. Repo conventions that bind this work

The upstream tree is a **git submodule** at `strata/`, currently pinned to tag `v0.2.44` (engine `0.1.96`; the earlier
handoff measurements used v0.2.29 / 0.1.77). **Never edit a file inside `strata/`.** Everything this fork changes lives in `gfx906-patches/`:

- a change to an upstream file → `gfx906-patches/patches/NNNN-<backend>-<name>.patch`, first line `# backend: both|ds41|qwen|inkling|nemochonk`
- a new file → `gfx906-patches/added-source-files/<the tree's own path>`, e.g. `added-source-files/engine/src/...`
  (the tree's top level is `app/ engine/ terminal/ docs/ tools/` since 0.2.16)
- `gfx906-patches/apply-source-patches.sh` installs both into a copy of the tree before CMake.

Rules from `CONTRIBUTING.md` and `AGENTS.md` that apply here:

- **New behaviour is opt-in.** The default path must stay byte-identical. Put a new kernel behind an env switch.
- **No claim without a measurement.** Say what it was measured on. Mark anything from reading code as *unconfirmed
  static analysis*.
- **A change to a default needs a measured win**, with the numbers and the hardware.
- Validate with `sh gfx906-patches/verify-container-files.sh` — it must pass in full. It applies the patch set to a
  clean copy of the tree, runs the tree's own gfx906 checks, and checks the container wiring. No GPU needed.
- Commit titles start with an area: `[Engine]`, `[Benchmark]`, `[Docs]`, …

---

## 3. The hardware and software you are working on

| | |
| --- | --- |
| Cards | 4 × AMD Instinct MI60 (gfx906, wave64, **no WMMA / matrix cores**), 32 GiB each |
| CPU / RAM | AMD EPYC 7551P, 32 cores / 64 threads, **4 NUMA nodes**, 125 GiB |
| OS / kernel | AlmaLinux 10, `6.12.0-211.68.1.el10_2.x86_64`, bare metal (`systemd-detect-virt` → none) |
| Container runtime | **rootless podman 5.8.2**. No docker. No `podman-compose`. |
| Privileges | user `jamie`, groups `jamie,wheel`. **`sudo` needs a password — you do not have it.** No root. |
| Host toolchain | ROCm 7.2.53211 (`/usr/bin/hipcc`) but **no cmake, ninja, gcc, make on the host**. Build inside the image. |
| Image ROCm | TheRock `therock-dist-linux-gfx906-10.3.0a20261027`, clang 24 |
| Device nodes | `/dev/kfd` and `/dev/dri/renderD*` are `0666` (usable). `/dev/dri/card0..4` are `root:video 0660` (**not** usable — use the render nodes; podman `--device /dev/dri` is fine). |
| memlock | user hard limit **8192 KiB**. A rootless daemon cannot raise it → always pass `--ulimit memlock=8388608:8388608`. |
| PCIe | all four cards report 16x @ 16.0 GT/s. Engine probes 14.2 / 14.3 / 6.8 / 12.5 GB/s host→device. |

**Build with `-j32`.** The user explicitly asked for more than one core; 32 are available.

---

## 4. Measurements already taken (all on this host, 2026-12-09)

### 4.1 HBM bandwidth and clocks — `gfx906-patches/bench-hbm.sh`

```
busy=100%  sclk=8:1725Mhz*  mclk=2:1000Mhz*     <- both maximum for the whole run
iters=10793 elapsed=30.0s  772.5 GB/s read
```

Reproduced: `gfx906-patches/bench-hbm.sh 12 0` → **771.0 GB/s**.

At **idle** the cards sit at `sclk 930 MHz (max 1725)`, `mclk 350 MHz (max 1000)`, level `auto`, profile
`BOOTUP_DEFAULT`. That is normal DPM behaviour, **not** a handicap. An earlier draft of the results page claimed it
was; that was withdrawn. `gfx906-patches/gpu-performance-mode.sh` reads this and can force `high` with `sudo --set`
(you cannot run it — no root). It is a diagnostic, not a remedy: the cards already ramp.

Probe source: `gfx906-patches/bench/hbm-bandwidth.hip`.

### 4.2 Kernel launch overhead — `gfx906-patches/bench/launch-overhead.hip`

```
tiny launches, one sync per batch :   2.74 us/launch  ->   3.9 ms for 1440   (253 tok/s ceiling)
tiny launches, sync after each    :  11.77 us/launch  ->  17.0 ms for 1440   ( 59 tok/s ceiling)
1x2560x640 GEMM, sync each        : 992.03 us/launch  <- DELIBERATELY NAIVE single-block kernel, NOT the engine's
```

The first two are real. **The "for 1440" columns are the withdrawn inference** — the launch count was wrong. The
third case is a strawman (one block of 640 threads, 59 of 60 CUs idle); it is labelled as such in the source. Do not
quote it as an engine number.

### 4.3 The grouped expert kernel — upstream's `native_expert_bench`

Built at `/home/jamie/benchbuild/b/native_expert_bench` (see §6 for how to rebuild). Real Q8_0 rows of
Flash-Next, **shard 4** (that is where `blk.N.ffn_{gate,up,down}_exps.weight` live — shards 1–3 have none), 10 groups,
mode 0 (CUDA layout) vs mode -1 (gfx906 default = mode 7), bitwise compared:

| tokens/group | mode 0 total | mode 7 total | gate/up BW | down BW | verdict |
| --- | --- | --- | --- | --- | --- |
| **1 (decode)** | **90.5 µs** | **92.3 µs** | **590 GB/s** | 550 GB/s | bitwise equal |
| 2 | 154.7 µs | 142.1 µs | 326 GB/s | 474 GB/s | bitwise equal |
| 4 | 291.9 µs | 242.7 µs | 171 GB/s | 431 GB/s | bitwise equal |

Layers 0, 1, 2 all agree within ~2%. `0 differing` every time.

Reproduce:

```sh
podman exec -e LD_LIBRARY_PATH=/opt/rocm/lib -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e HIP_VISIBLE_DEVICES=0 \
  benchbuild /work/b/native_expert_bench \
  /models/Qwen3.8-Flash-Next-Q8_0-00004-of-00006.gguf 0,1,2 10 1 0 -1 20
```

Usage: `native_expert_bench <shard1.gguf> <layer[,layer...]> <groups> <tokens/group> <ref mode> <mode> [iters]`.
Modes are `STRATA_EXP_MODE` values. Needs `TARGET ggml-cpu`, i.e. configure with `-DSTRATA_BUILD_TESTS=ON`.

**Read this as: the expert step is near bandwidth-bound at T=1 and the tuned wave64 layout already wins at T=2–4.
There is no fused kernel to build.**

### 4.4 End-to-end serve numbers

**Qwen3.8-Flash-Next-Q8_0** (188 GB, 6 shards), 4 cards, layer split auto, experts 100% resident, `CONTEXT=8192`,
`KV=int8`, `--spec 3`, no MTP. Start → `/v1/models` 200 in ~3 min.

| request | prompt | decode |
| --- | --- | --- |
| first (cold graphs) | 67 tok @ 38.6 tok/s | 52 tok @ 18.4 tok/s |
| 1875-token prompt | **591.6 tok/s** (re-run: 601.5) | 8 tok @ 32.3 tok/s |
| short, warm | 5 tok reused | 52 tok @ **41.2 tok/s** (re-run: 46.7) |
| 256-token generation | 63 tok @ 77.5 | 129 tok @ **34.8 tok/s** |
| repeat | 5 tok reused | 130 tok @ **36.4 tok/s** |

Correctness: `17*23 → 391`, `finish_reason: stop`, `reasoning_content` separate from `content`. Decode expert-cache
hit rate 99.2–99.7%, no file-tier reads during measured requests.

**Qwen4-35B-A3B-Q8_0** (60 GB, 2 shards) — needs three upstream steps first (§6.3). On **2 cards**, `--kv fp16`,
`STRATA_GFX906_ATTN_QUERY_SWIZZLE=0`, `STRATA_GFX906_ATTN_REDUCE12=0`, `CONTEXT=4096`, `PREFILL=256`:

| request | prompt | decode |
| --- | --- | --- |
| 1835-token prompt | **233.8 tok/s** | 8 tok @ 57.3 tok/s |
| short, warm | 4 tok @ 108.7 | 16 tok @ **60.6 tok/s** |
| short after long | 4 tok | 16 tok @ **62.0 tok/s** |
| 512-token generation | — | 7.0 / 13.3 tok/s |
| 1024-token request | 33 tok @ 63.4 | 201 tok @ 10.9 tok/s, **287 chars of content**, `stop` |

With **MTP** (`--mtp /data/mtp/qwen4-blk40 --spec 3`, plus `--expert-cache 6000` to get past a start-up stall):
drafter loads in 892 MiB VRAM, decode **73.6 tok/s with 9 of 13 drafts accepted** — ~+20% over no-MTP. Peak, not
steady state; the run degraded afterwards.

**Shape defaults now in the fork** (commit `e51a21e`): `generate-run-config.py --print-shape` reads the GGUF's counts
(40 layers / 256 experts / hidden 2048 / ff 512 = `q4_lite`; 48 / 512 = `flash_next`). For `q4_lite` only, and only
when unset, the entrypoint defaults `KV=fp16` and both gfx906 attention switches off. int8 KV stalls a q4_lite start;
the switches cost 3.5× prefill on it. Flash-Next path unchanged.

### 4.5 The comparison that started this

User's Strix Halo laptop: Qwen4-35B **Q8_0 with MTP**, **>100 tok/s decode, ~3000 tok/s prefill**, on a gufo-derived
engine. Against 57–62 / 234 here.

`strata/engine/third_party/gufo/NOTICE.md`: the adapted routed-expert F16 GEMMs (`src/prefill/moe_f16_kq.cu`,
`moe_f16_common.cuh`, `moe_p1a.cu` behind `STRATA_PF_P1A`) are **gfx11 / gfx1151 WMMA** kernels.
`moe_p1a.cu:47` guards on `__gfx1100__|1101|1102|1103|1150|1151` and launches one `pair_kernel` + one `down_kernel`
per layer over `dim3(kMoeFF/64, work_bound)`. gfx906 has no WMMA and is not in that guard — but its own
`native_expert_grouped` is already one call for all top-k experts (§4.3), so the launch-count story does not hold.

---

## 5. The real open problem, and the plan

> **OUTCOME (2026-12-09, later the same day): THIS SECTION'S HYPOTHESIS IS REFUTED, AND THE PLAN IS SPENT.**
> Measured on this host in the serve configuration (§7.1): the host round trip is **~1.7 ms of a ~31 ms
> decode window (~5.5%)**; **~94.5% is GPU time inside the verify windows** (0.60–0.64 ms/layer against a
> ~0.15 ms bandwidth ideal). The quote below was measured on `session_loop`/`--no-pool`, and that path does
> not run here: a native pack + a layer split decodes through the **Verifier's** T-token window graphs, which
> make **no per-layer driver calls** (only a `cudaStreamQuery` flush per ~2 ms of spinning). Two graph-level
> levers were then taken to the production path: the staged hyper-connection read (a real 10.6 ms/window in a
> serialized profile, hidden by production's side streams) and `STRATA_FUSE_WAIT=1` (a first run looked like
> +3–6%, a FUSE_WAIT-alone repeat landed inside the baseline's spread). **Neither shipped.** Full numbers,
> the confound that makes cross-run tok/s unreliable here, and read this before re-running anything:
> `gfx906-patches/bench-results/2026-12-09-gfx906-roundtrip/README.md`.
> Also learned the hard way: the §7.3 one-shot is not the serve path (it runs all 48 layers on CUDA0 over
> P2P — no `set_stage`/`set_next`), `--no-pool` is refused by the native-pack spec loop, and the 94 GiB
> page-locked complement can be replaced by `STRATA_RESIDENT_PIN=0` (pageable, ~35 s instead of a >25 min
> stall caused by `numa_pin_free()` returning 0 when any NUMA node has 0 kB free).

**~20 ms of the ~25 ms per-token budget is unaccounted for.** Routed experts are ~4.3 ms (§4.3). Measured decode is
36–41 tok/s = 24–28 ms/token. Flash-Next Q8_0's bandwidth ceiling is ~327 tok/s (2.36 GB/token ÷ 772 GB/s), so the
gap is real and large.

**Upstream already measured and documented the likely cause.** `strata/engine/include/strata/core/session.hpp:221-239`:

> `--no-pool` measures **38.73 ms/token against a 26.32 ms pure-GPU floor**, so ~12.4 ms/token — a quarter of the
> token — is spent in the loop with no expert work at all: **0.258 ms per layer**.
>
> - `ms_to_ring` — launch → ring observed. The GPU is working (or already finished) here.
> - `ms_host` — ring observed → `pre[l+1]` launched. **The GPU has nothing queued and is IDLE for all of this**
>   unless `pre[l]`'s tail still covers it. This is `cudaMemcpyAsync(parts)` + `cudaGraphLaunch(post[l])` +
>   `cudaGraphLaunch(pre[l+1])` + `cudaEventRecord`, and **if it is the large half then the fix is fewer driver
>   calls (R2.4), not a faster kernel**.

That is 48 layers × ~0.258 ms ≈ 12.4 ms/token of host round-trip with the GPU idle — the right order of magnitude for
the missing ~20 ms. **This is a quotation from upstream's source, not a measurement on this host. Confirm it here
before acting on it.**

The mechanism is in `session.cpp:795-830`: the host spins on `cudaEventQuery(probe)` **every iteration**, because on
this driver the device's write to mapped pinned memory only becomes host-visible when the driver is entered. Three
upstream experiments (rounds 287, 195) established that throttling the call breaks correctness — so do not naively
remove it.

### Plan, in order

1. **Get the split measured on this host.** The engine already counts `ms_to_ring` and `ms_host` and prints them
   under `--stats` (`generate.cpp:4497` sets `o.stats`; the prints are `ring latency` at `generate.cpp:27393` and `host after ring` at `generate.cpp:27403`, inside `main()`,
   so it needs a **clean exit** — SIGTERM does not reach it).
   - Best route: **one-shot mode**, not `--serve`. `strata --pack DIR --tokens "id,id,..." --max-new N --stats`
     exits cleanly and prints. An attempt was made and aborted; the command is in §7.3.
   - Alternative: `--serve` plus a graceful shutdown that reaches the end of `main`.
2. **Run the `--no-pool` arm** (`generate.cpp:4136`) to isolate the round trip from expert work, as upstream did.
   Compare ms/token with and without.
3. **If `ms_host` is the large half**, the lever is fewer driver calls per layer (upstream's "R2.4"): batch the
   `post[l]` / `pre[l+1]` launches, or restructure so the GPU has work queued across the ring. This is a
   **host-side / graph-structure change**, not a device kernel. Carry it as a patch, opt-in, and prove bitwise
   equality of output plus a measured ms/token win.
4. **If `ms_to_ring` dominates instead**, profile what the GPU is doing in that window (QSA attention with 24 heads
   and indexer top-k 2048, GDN layers, dense projections, KV streaming). Use the tree's own benches:
   `bench/gdn_chunk_bench.cpp`, `bench/qsa_prompt_attn_sm70_bench.cpp`, `src/kernels/expdec_bench.cpp`,
   `q8_gemv_bench`. Do not infer.
5. Only after 1–4: consider device-kernel work, and only with a measured target.

---

## 6. Artifacts already on disk (do not rebuild these)

| path | what |
| --- | --- |
| `localhost/strata-gfx906:0.2.29` (10.7 GB) | the runtime image, built from `v0.2.29` + the 4 patches |
| `localhost/strata-build:0.2.29` (11.2 GB) | the **builder stage** — has ROCm clang, cmake, ninja; use it to compile anything |
| `/home/jamie/q4build/build-q4/strata` | engine built with **`-DSTRATA_GEOMETRY=q4_lite`** (needed for Qwen4-35B) |
| `/home/jamie/benchbuild/b/native_expert_bench` | the bench from §4.3 (build dir 77 MB, configured with `STRATA_BUILD_TESTS=ON`) |
| `/home/jamie/strata-data/packs/default` | Flash-Next Q8_0 pack, 1.4 GB |
| `/home/jamie/strata-data/packs/qwen4-35b-q8` | Qwen4-35B trunk pack, 750 MB |
| `/home/jamie/strata-data/models/Qwen4-35B-A3B-Q8_0-trunk.gguf` | 37 GB trunk view (40 blocks, merged tensors split) |
| `/home/jamie/strata-data/models/qwen4-neutral-profile.bin` | neutral 40×256 expert profile |
| `/home/jamie/strata-data/mtp/qwen4-blk40/` | MTP drafter, 881 MB, **with `draft_vocab.bin` beside it** |
| `/home/jamie/models/` | Flash-Next Q8_0 (6 shards; **experts in shard 4**), Flash-Next UD-IQ4_XS under `strata/models/`, others |
| `/home/jamie/Downloads/` | Qwen4-35B-A3B-Q8_0 (2 shards; **PLE table in shard 2**) |

### 6.1 Rebuild the runtime image

```sh
./gfx906-patches/build-image.sh --build-arg STRATA_BUILD_JOBS=32
```

`build-image.sh` uses docker if present else podman (`CONTAINER_ENGINE` overrides). It stages a context without
`.git`. **`.dockerignore` must not exclude `strata/engine/`** — that is the source tree since 0.2.16, and an earlier
version of this fork excluded it by mistake; `verify-container-files.sh` now checks for that.

### 6.2 Rebuild the bench / a test-enabled engine

```sh
podman run -d --name benchbuild --security-opt label=disable --device /dev/kfd --device /dev/dri \
  -v /home/jamie/benchbuild:/work:z -v /home/jamie/models:/models:ro,z strata-build:0.2.29 sleep infinity
podman exec benchbuild sh -c '. /opt/rocm/.strata-rocm-info; \
  export HIP_PLATFORM=amd HIP_PATH=/opt/rocm HIPCXX="$STRATA_HIP_C_COMPILER" \
         HIP_DEVICE_LIB_PATH="$STRATA_ROCM_DEVICE_LIBS" ROCM_PATH=/opt/rocm \
         PATH="$STRATA_HIP_LLVM_BIN:/opt/rocm/bin:$PATH"; \
  cmake -S /src/strata/engine -B /work/b -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_TESTS=ON -DSTRATA_PORTABLE=ON \
    -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DCMAKE_HIP_ARCHITECTURES=gfx906 \
    -DCMAKE_C_COMPILER="$STRATA_HIP_C_COMPILER" -DCMAKE_CXX_COMPILER="$STRATA_HIP_COMPILER" \
    -DCMAKE_HIP_COMPILER="$STRATA_HIP_COMPILER" -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
    -DCMAKE_PREFIX_PATH=/opt/rocm'
podman exec benchbuild sh -c '... same env ...; cmake --build /work/b --target native_expert_bench -j 32'
```

Note `-DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF` is **required**: inkling2 calls `enable_language(CUDA)`
and wants nvcc, and the gfx906 backend turns `STRATA_ENABLE_CUDA` on.

### 6.3 Qwen4-35B preparation (already done; here if you need to redo it)

```sh
# 1. trunk view (the published file is llama.cpp's layout: 41 blocks, merged tensors)
podman run --rm --entrypoint python3 ... strata-gfx906:0.2.29 \
  /opt/strata/tools/qwen4_split_gguf.py --gguf /downloads/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --out /data/models/Qwen4-35B-A3B-Q8_0-trunk.gguf
# 2. pack (iq_pack.py has NO --ple-gguf flag; the engine gets it at run time)
... /opt/strata/tools/iq_pack.py --gguf /data/models/...-trunk.gguf --out /data/packs/qwen4-35b-q8 --compat-bf16
# 3. neutral profile (the shipped expert-profile.bin is 48x512 and is REFUSED for this shape)
... /opt/strata/tools/qwen4_neutral_profile.py /data/models/qwen4-neutral-profile.bin
# 4. MTP drafter from blk.40, then copy terminal/data/draft_vocab.bin beside it
... /opt/strata/tools/qwen4_mtp_rt.py --gguf /downloads/...-00001-of-00002.gguf --out /data/mtp/qwen4-blk40 --experts native
```

Run-time extras: `--ple-gguf /downloads/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` (**shard 2**, that is where
`per_layer_token_embd.weight` lives), `--native-dense-gguf <trunk>` per upstream's recipe, `--kv fp16`.
Upstream's recipe: `strata/docs/QWEN4_35B.md`.

---

## 7. Working patterns that are known to work

### 7.1 Serve container (rootless podman)

```sh
podman run -d --name NAME \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=8388608:8388608 \
  -v /home/jamie/models:/models:ro,z -v /home/jamie/Downloads:/downloads:ro,z \
  -v /home/jamie/strata-data:/data:z \
  -e MODEL_GGUF=/models/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  -e GPUS=0,1,2,3 -e CONTEXT=8192 -e STRATA_CONFIG_RESET=1 -e EXTRA_ARGS='--stats' \
  -p 127.0.0.1:8081:8080 strata-gfx906:0.2.29
```

- `--security-opt label=disable` is needed for the bind mounts (SELinux).
- The entrypoint takes commands: `serve` (default), `pack`, `mtp`, `info`, `config`, `device`, `engine`, `ds41`,
  `health`, `shell`. **`podman run ... IMAGE sh -c ...` fails** — use `--entrypoint sh`.
- API key: `/home/jamie/strata-data/state/api-key`. Health: `GET /v1/models` with `Authorization: Bearer <key>`.
- Every response carries a `timings` block (`prompt_per_second`, `predicted_per_second`, `draft_n`,
  `draft_n_accepted`) — **use it, do not estimate**.
- To mount a rebuilt engine over the image's: `-v /home/jamie/q4build/build-q4/strata:/opt/strata/engine/strata:ro,z`.
- `EXTRA_ARGS` is appended **last**, so it overrides earlier flags (e.g. a second `--kv` wins).

### 7.2 Parallel experiments

The user explicitly suggested using the 4 GPUs for parallel hypotheses. Two containers, `GPUS=0,1` and `GPUS=2,3`,
each with its **own `/data` dir** (config/logs/key), sharing the pack and model mounts read-only. The server sets
`HIP_VISIBLE_DEVICES` for the engine process from `GPUS`. Caveat: two engines loading at once contend for host CPU and
RAM and **distort each other's timings** — measure one at a time for numbers you intend to quote.

### 7.3 The one-shot `--stats` run (aborted last time — this is the next concrete step)

```sh
podman run --rm --entrypoint /opt/strata/engine/strata \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=8388608:8388608 \
  -v /home/jamie/models:/models:ro,z -v /home/jamie/strata-data:/data:z \
  -e LD_LIBRARY_PATH=/opt/rocm/lib -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  strata-gfx906:0.2.29 \
  --pack /data/packs/default --native /models/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --expert-profile /opt/strata/data/expert-profile.bin --expert-cache auto --prefill 512 \
  --max-context 8192 --kv int8 --spec 3 --tokens "9707,11,1936,374,264,13" --max-new 48 --stats
```

It loads the whole model (minutes) and prints the stats block at clean exit. Look for `ring latency`,
`rings seen MID-GRAPH`, and `host after ring` (that last one is `ms_host`: ms/token, ms/layer, after the ring). **Run it in the background and poll** — do not block a tool call for
10 minutes. Then repeat with `--no-pool`.

---

## 8. Host instability — read this before chasing any hang

**The user says this server has had stability issues for a long time and rebooting has never helped.** Identical
configurations worked and then did not:

- Flash-Next started in ~3 min and measured well at 09:15; the same image/cards/config at 12:53 sat at
  `lend sizing` for 7.5 min with all cards at 0% and never became ready.
- Qwen4 config H ran 8 requests cleanly; the identical config an hour later did not finish its first request.
- At a wedge: engine main thread in `futex_do_wait`, **0 CPU ticks/10 s, 0 bytes read/10 s, GFX 1%**. In other runs
  the engine burns host CPU with the cards idle.
- Kernel log: **0** GPU resets, **0** ring timeouts, **0** page faults today. But repeated
  `amdgpu: Failed to send message 0x10/0x11/0x14, response 0x0` and `[powerplay] Failed to export SMU metrics table!`
  on **three of the four cards** (`0000:23:00.0`, `43:00.0`, `63:00.0`; `05:00.0` is clean).
- DPM is **not** the problem — §4.1 proves the cards ramp to maximum and deliver 772 GB/s.

Practical rules:

- **Cap every request** (`BENCH_TIMEOUT`, 60–90 s) and every readiness poll. A wedge must cost 90 s, not 10 minutes.
- Run long things with `nohup ... &` and poll with short bounded loops. Never block a tool call for minutes.
- Prefer **standalone benches** (`native_expert_bench`, `bench-hbm.sh`) over full model runs — they do not wedge.
- A start-up stall at `the prompt path allocates its own buffers (too few cache slots to borrow)` was seen on 4-card
  runs and with `--conversation-cache-mib 0`. An **explicit `--expert-cache 6000`** got a 2-card MTP run past it.
- If something is unexplainable, say so and record the evidence. Do not invent a cause. **If it is explainable, fix it.**
- Do not kill or restart the user's other services. There is a long-running production engine and other containers
  (`tika`, `searxng`, `openwebui`) — leave them alone.

---

## 9. Tasks to create with pi's `todo` tool

Create these with `todo` (`action: "create"`, `tasks: [...]`), then work them one at a time:

1. **Measure the per-layer round-trip split on this host** — one-shot `--stats` (§7.3), read `ring latency` /
   `ms_host`. Blocked by nothing. This is the first thing to do.
2. **Run the `--no-pool` arm and compare ms/token** — isolates the round trip from expert work, as upstream did.
3. **Decide the lever from the measurement** — if `ms_host` dominates, fewer driver calls per layer (upstream R2.4);
   if `ms_to_ring` dominates, profile the GPU window with the tree's benches. Write the decision down with numbers.
4. **Implement the chosen change as an opt-in patch** — `gfx906-patches/patches/NNNN-both-*.patch`, default path
   byte-identical, bitwise-equal output proven.
5. **Measure the win and record it** — `gfx906-patches/bench-results/<date>-gfx906-.../README.md`, configuration and
   hardware stated, passed/failed/not-run kept apart.
6. **Verify, commit, push** — `verify-container-files.sh` in full, area-prefixed commit title, push the branch.

Also worth doing if time allows (independent, cheap):

7. **Re-measure Qwen4 with MTP on a quiet host** — the 73.6 tok/s was a peak before a wedge; get a steady state.
8. **Try the UD-IQ4_XS Flash-Next** (`/home/jamie/models/strata/models/`) — half the bytes per token, and it engages
   the IQ-only LDS expert layouts that Q8_0 does not use. A/B against the Q8_0 numbers in §4.4.

---

## 10. What NOT to do

- **Do not build the fused routed-expert kernel.** It exists (§1, §4.3). The branch name is historical.
- Do not edit anything under `strata/` — it is a submodule pinned to an upstream tag.
- Do not force GPU performance mode as a "fix"; the clocks already ramp (§4.1). You have no root anyway.
- Do not quote the 992 µs naive-GEMM figure or the "1440 launches" arithmetic as engine measurements.
- Do not claim a speedup without a bitwise-equality check and a measured ms/token or tok/s delta on this hardware.
- Do not remove the per-iteration `cudaEventQuery` in the doorbell spin without reading `session.cpp:795-830` —
  three upstream experiments showed throttling it breaks correctness on this driver.
- Do not block a tool call for minutes. Background + bounded polls.

---

## 11. Where things are written down

- `gfx906-patches/bench-results/2026-12-09-gfx906-0.2.29/README.md` — every run, its configuration, the correction.
- `gfx906-patches/REFERENCE.md` — "The cards' clocks, and what decode is actually waiting on", build stages, settings.
- `gfx906-patches/README.md` — build/run guide, the two Qwen shapes and their defaults.
- `gfx906-patches/patches/README.md` — the 4 patches, and "When upstream moves again" (submodule bump procedure).
- `gfx906-patches/bench/` — `hbm-bandwidth.hip`, `launch-overhead.hip` (sources for §4.1, §4.2).
- Upstream: `strata/docs/AMD_HIP.md` (gfx906 section), `strata/docs/QWEN4_35B.md`,
  `strata/engine/include/strata/core/session.hpp:221-239` (the round-trip measurement quoted in §5).

Branch state: `gfx906-fused-routed-experts` at `0037446`, pushed to `origin`. Parent work is on
`strata-v0.2.29` at `9ef8aa8` (the 0.2.29 port, the shape-aware defaults, the benches), also pushed.
