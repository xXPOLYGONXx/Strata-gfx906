# gfx906 round-trip investigation — where the decode token actually goes

Measured 2026-12-09 on this fork's host, continuing `gfx906-patches/HANDOFF.md` §9 tasks 1–6.
Branch `gfx906-fused-routed-experts`. Image `localhost/strata-gfx906:0.2.29` (v0.2.29 + the four patches),
engine 0.1.77. Every number below is a response `timings` block, an engine `--stats` / `STRATA_SPLIT_TIMING`
print, or a standalone bench on this host — nothing is inferred from arithmetic.

## The machine

4 × AMD Instinct MI60 (gfx906, wave64, no WMMA), 32 GiB each; AMD EPYC 7551P (32 cores / 64 threads,
**4 NUMA nodes**), 125 GiB RAM; AlmaLinux 10, kernel 6.12.0-211.68.1.el10_2; rootless podman 5.8.2;
TheRock ROCm 10.3.0a20261027, clang 24; memlock 8 MiB (user hard limit); `iommu=pt`.
HBM read peak 772 GB/s (`bench-hbm.sh`, HANDOFF §4.1). Model: Qwen3.8-Flash-Next-Q8_0 (188 GB, 6 shards),
pack `/data/packs/default`, 4-card layer split auto, CONTEXT=8192, KV=int8, SPEC=3 (suffix drafts, no MTP).

## Headline

**The §5 hypothesis is refuted for the measured serve configuration.** The host round trip is ~1.7 ms of a
~31 ms decode window (~5.5%); ~94.5% is GPU time inside the verify windows. The upstream `session.hpp`
quote (12.4 ms/token of host round trip) was measured on `session_loop` / `--no-pool`, a path this
configuration does not run.

Two levers were then carried to the production path and **neither survived it**: the staged hyper-connection
read (a real 10.6 ms/window in a serialized profile, hidden in production by side streams) and the
doorbell-wait fusion `STRATA_FUSE_WAIT=1` (+3-6% on one run, inside the baseline's spread on a repeat).
No default was changed. What this session does deliver besides the refutation: the measured per-stage split,
the one-shot/serve structural difference, the `--no-pool` incompatibility, and the explanation and workaround
for the start-up stall that blocked the handoff's own §7.3 route.

## 1. Which path runs (static analysis, confirmed by logs)

- Native pack + 4-GPU split + `--spec 3` decode runs through the **Verifier** (verify.cpp): per stage a
  T-token window graph; per layer the GPU rings a doorbell and a device spin-kernel waits for the host flag;
  the host runs the CPU pool for misses and raises the flag. **No per-layer driver calls** in steady state —
  only a `cudaStreamQuery` flush every ~2 ms of spinning (verify.cpp:5145-5160).
- `session_capture` is skipped for native packs (generate.cpp:11364); the single-GPU token graph additionally
  requires `!native_pack && !multi_gpu` (11896). The §5 `session_loop` mechanism (cudaEventQuery every
  iteration, session.cpp:795-830) does not run here.
- **The §7.3 one-shot is structurally different from serve**: its spec loop never calls
  `Verifier::set_stage`/`set_next` (only serve does, 14241/14319). Without `--trim-stage-weights` every card
  loads a full dense copy and the one-shot verifier runs all 48 layers on CUDA0, reading the other cards'
  expert caches over P2P. Serve runs the true split (4 stage verifiers, local VRAM reads, hand-offs).
  The one-shot route cannot measure the serve regime; its numbers below are labelled accordingly.
- `--no-pool` is incompatible with a native pack: `graph_hits` requires `!no_pool` (11825) → no device
  residency table → the spec loop refuses (26161); the plain loop breaks straight into the spec loop for
  native packs (25915). The isolation arms used instead: stage 0's zero-doorbell all-resident graph vs
  stages 1–3's doorbell path, and the fusion A/B.

## 2. The split, measured on this host (serve, warm)

Config: `STRATA_RESIDENT_PIN=0` + `--resident-budget-gib 94` (pageable complement; see §5), SPEC=3 explicit
(the image's config generator predates the repo's SPEC-default fix), `STRATA_SPLIT_TIMING=1`.
Split auto K=11,24,36; stage caches 5632+5996+6015+5885 = 23528 of 24576 pairs (~100% of the routed mass);
CUDA0 holds all 5632 pairs of its 11 layers → **stage 0 runs the zero-doorbell all-resident graph**.
Decode expert-cache hit rate **99.5%** (40509/40700). The engine's own split search predicts 33.7 ms/window
(0.70 ms/layer); measured 29.6–31.9 ms/token.

Requests (greedy, temperature 0, timings blocks): warmup 32 tok @ 31.3; sea 111 tok @ 31.9; mountains
107 tok @ 33.8 tok/s. A later baseline run: 31.9 / 32.5 / 34.4.

Per window at 271 windows (ms, `STRATA_SPLIT_TIMING`):

| stage | layers | wait for GPU | pool+plan | host staging | commit |
| --- | --- | --- | --- | --- | --- |
| 0 (zero-doorbell) | 11 | 0.000 (ar path does not count it) | 0.000 | 0.293 | 0.091 |
| 1 | 13 | 7.857 | 0.719 | 0.001 | 0.086 |
| 2 | 12 | 7.596 | 0.177 | 0.001 | 0.086 |
| 3 | 12 | 7.686 | 0.206 | 0.001 | 0.051 |

GPU ≈ 23.1 ms counted + ~6.6 ms stage 0 (hidden by the ar accounting) ≈ 29.7 ms; host ≈ 1.71 ms (~5.5%).
Per layer 0.60–0.64 ms against a ~0.15 ms bandwidth ideal (≈73 MB dense + ≈40 MB experts per layer at
772 GB/s): the window is latency-bound small kernels, not host round trips and not bandwidth.

## 3. GPU attribution (one-shot + STRATA_VERIFY_PROFILE, serialized; observer effect noted)

`q8_gemv_bench` (the engine's `native_mmvq`, engine shapes, 16 copies to miss LLC, GPU 0, `--bw 772`), T=1:
GDN qkv 27.85 MB 54.7 µs (66% of peak); GDN gate 16.71 MB 33.4 µs (65%); out 16.71 MB 34.1 µs (63%);
QSA q 33.42 MB 55.9 µs (77%); QSA k/v 1.39 MB 8.3 µs (22%); HC down/up 3.48 MB 13.6/13.9 µs (33%);
shared gu/down 1.74 MB 9.4/7.4 µs; head 675 MB 978.5 µs (89%). Large GEMVs 63–80% of peak; small ones
latency-bound.

Profiled T=1 window (n=93, one-shot, cold pool): GDN per-window `hc0 down` **11.631 ms** (323 µs/layer)
against QSA's 0.248 ms (20.7 µs/layer) and the bench's 13.6 µs. Cause: the staged hyper-connection read's
cp.async is a **synchronous copy on HIP** (fused_gr.cu's own comment), so the staging structure is pure
overhead on gfx906. `STRATA_HC_SPLIT=0` (the plain read, the bitwise reference) collapses it to 1.025 ms
window (28.5 µs/layer): ~10.6 ms/window serialized.

**But the serve A/B shows no production win**: HC_SPLIT=0 gave 29.7 / 31.0 / 33.6 tok/s vs baseline
31.3 / 31.9 / 33.8, output verbatim identical. Production's side streams (df_branch / side_mixer / sh_stream,
which STRATA_VERIFY_PROFILE disables) overlap the staged cost behind other work. The serialized profile
exposed a cost production hides. **Negative result; no HC patch.** The observer effect is the lesson:
profile attribution must be confirmed on the production path before it becomes a lever.

## 4. The fusion set: a win that did not reproduce

Serve A/B with `STRATA_FUSE_WAIT=1 FUSE_HITS=1 QFUSE_HC=1 ONE_TOKEN_COMMIT=1 I8_DEFER=1 Q80_ROWS1=1
GU_NT512=1`: warm decode **32.7 / 34.7 / 35.6 tok/s** (sea / mountains / sea-reuse). The baseline on its own
repeats gave 31.3 / 31.9 / 32.5 (sea) and 33.8 / 34.4 (mountains) — so the first reading looked like +3-6%.
It did not hold up:

- **`STRATA_FUSE_WAIT=1` alone: 31.1 / 31.9 / 34.1 tok/s** — inside the baseline's spread, and its per-window
  stage sum was worse (stage waits 7.730 + 15.090 + 7.699 = 30.5 ms against the baseline's 23.1 ms).
- **Cross-run tok/s is a confounded metric on this engine.** The adaptive expert tier's placement decides
  which experts run on the GPU and which on the CPU, and the two round differently, so greedy output (and
  with it the suffix-draft acceptance and the window count) shifts between runs: 271 windows against the
  fusion run's 381 for the same three requests. A run-to-run difference smaller than that effect cannot be
  read as a speedup.
- The five other switches are provably inert here (compile-time analysis below); I8_DEFER is prefill-only and
  the prompt rates did not move (75.4/77.2 vs 74.9/76.7).

**Verdict: no measured win → no default change.** Per `AGENTS.md`/`CONTRIBUTING.md` ("a change to a default
needs a measured win"), the patch was moved to `patches/optional/0005-NOT-APPLIED-...` with these numbers in
its header, and `apply-source-patches.sh` does not apply it. Operators can still try the fold with
`STRATA_FUSE_WAIT=1`; it is bitwise safe.

Compile-time attribution (the gfx906 build defines `STRATA_HIP_GFX906` but **not** `STRATA_USE_HIP`,
cmake/backends/hip.cmake:16-22):

| switch | status on gfx906 / Flash-Next |
| --- | --- |
| FUSE_HITS | `fuse_hits_on()` `#else return false` — inert |
| QFUSE_HC | `g_qfuse_hc()` `#else return false` — inert |
| ONE_TOKEN_COMMIT | non-HIP branch defaults ON — already on |
| Q80_ROWS1 | `dev_class()` gfx906 = 0; rows-1 kernel needs class 1/2/3 — inert |
| GU_NT512 | n_embd 2048 only (q4_lite); Flash-Next is 2560 — inert |
| I8_DEFER | prefill streaming only; prompt rates unchanged |
| FUSE_WAIT | live (CUDA branch env==1), default off on gfx906 — the only effective switch, 
  and its effect is inside the noise |

`FUSE_WAIT=1` folds the plan-flag wait and the CPU-rows-flag wait into the copy kernels that follow them
(`wait_copy_i32_from_mapped` / `copy_rows_from_mapped_after`): two fewer dependent graph nodes per doorbell
layer; a dependent node costs microseconds whatever it does (upstream's gfx1201 figure ~2.4 µs).

Bitwise proof: `STRATA_TAP_FILE` residual taps (layers 5/15/25/35/45, every window row, raw floats),
one-shot, `--adapt-every 0` (deterministic placement), 16 tokens, same prompt: see §6 verdict.

## 5. The start-up stalls, explained and worked around (measured)

- The §7.3 one-shot with `--expert-cache auto` builds a ~94 GiB page-locked RAM complement. With nodes 2/3
  at **0 kB MemFree**, `numa_pin_free()` (expert_source.cpp:184-188) returns 0 → `free_memory_bytes()` false
  → the #1250 guard (drop caches + paced pin) is **skipped entirely** → one 94 GiB `cudaHostAlloc` under
  extreme reclaim pressure (~8 MB/s effective; >25 min, aborted). The guard disables itself exactly when it
  is most needed. No root: cannot drop caches or raise memlock.
- `STRATA_PIN_GUARD=2` (forced paced) faulted the pages (~7 min) but the single `cudaHostRegister` of 94 GiB
  then ground >25 min at ~1 core kernel time (aborted).
- **`STRATA_RESIDENT_PIN=0` (pageable resident complement) solves it**: 94 GiB copied at ~2.8 GB/s (~35 s).
  Serve's complement is only 6.5 GiB anyway (stage caches hold ~95.7% of pairs); start to ready ~2.5 min.
- Serve starts are intermittently pathological on this host (§8): 4 of 8 starts stalled minutes-long in the
  silent post-`session is up` / post-`lend sizing` interval with the engine burning userspace CPU; the others
  were ready in ~150 s. `STRATA_SPLIT_OVERLAP=1` is NOT the cause (the wedge point precedes its code, and a
  no-overlap start stalled identically). The overlap A/B is **not measured**; its potential is ≤ ~1 ms/window
  (host staging 0.3 ms) — not the critical path.
- One-shot decode stalls (§8 device class): rt-warm window 23 hung 60 s at layer 24's hc-read0 breadcrumb
  (GPU-side; released flags drained it normally); rt-tap-def timed out at layer 34. No kernel GPU resets /
  ring timeouts logged. With `--adapt-every 0` and 16 tokens the tap runs completed cleanly (2/2).
- **Measurement correction**: `podman inspect .State.Pid` is tini, not the engine — early "0 ticks" wedge
  calls measured the idle init. Engine CPU must be read from the `engine/strata` process.

## 6. Verdicts and the patch

- Task 1 (split measured): **done** — §2. GPU-bound, host ~5.5%.
- Task 2 (--no-pool arm): **not runnable** with a native pack (§1); isolation via the zero-doorbell stage
  and the fusion A/B instead. Overlap A/B not measured (§5).
- Task 3 (decision): the dominant half is GPU time inside the window graph (94.5%), not the host loop; the
  two candidate graph-level levers were taken to the production path and both failed to reproduce (§3, §4).
- Task 4 (patch): `patches/optional/0005-NOT-APPLIED-gfx906-fuse-wait-default.patch` — written, byte-identity
  proven, **deliberately not applied**: no reproducible win. Nothing in `patches/` changes.
- Task 5 (this file): numbers above; passed/failed/not-run kept apart.
- Bitwise tap verdict: **BYTE-IDENTICAL.** One-shot, `--adapt-every 0`, 16 tokens, same prompt, 46 window
  rows x layers 5/15/25/35/45 x 2560 floats: `taps-os-def.bin` vs `taps-os-fuse.bin` (FUSE_WAIT=1),
  md5 `57191826fbba48049423e9e9567f65cf` both; output token ids identical
  (`198 262 3175 27896 283 5046 248045 763 220 16 15 15 17 21 19 11`). The serve fusion-set run also
  returned the sea and mountains paragraphs verbatim identical to baseline.

## 7. Follow-up: the kernel audit (what a gfx906 kernel must do)

The measurement above prices the *window*; a separate audit prices the *arithmetic*:
`gfx906-patches/KERNEL-AUDIT.md`. Its two facts that matter for the Strix Halo comparison:

- The newest fused int8 expert kernel (`native_w11_kernel`) is **compiled out on gfx906** (it is gated on
  WMMA, which Vega 20 lacks), so prefill runs the older non-WMMA int8 kernels.
- Those kernels run at **3.1% (T=1) / 3.6% (T=4)** of this card's measured dot ceiling (36.2 TOPS dp4a,
  72.4 TOPS dot8, `bench/gfx906-dot-tops.hip`). At T=4 they take 3.5x longer for the same weight bytes -
  neither bandwidth- nor dot-bound, but row-scaling in the grouped kernel. That is ~28x of headroom, and it
  is the T>=2 regime (verify windows, prefill) - not the decode window this file measured.

## Not run / not claimed

- `--gpu-only-full` / `--gpu-stages`: refused on a layer split (generate.cpp:5750).
- STRATA_SPLIT_OVERLAP A/B: starts stalled; not measured.
- FUSE_WAIT-alone serve confirmation: run — **no win** (31.1 / 31.9 / 34.1 tok/s; stage sum 30.5 ms vs 23.1).
- Any decode win at all from graph-level switches: **not demonstrated.** Both levers were real in a serialized
  profile and invisible (or negative) in production.
- The ~327 tok/s bandwidth ceiling is not reachable at T=1: the window is a serial chain of ~20 small
  kernels per layer at 0.60–0.64 ms/layer; the gap to the ceiling is latency floors, not one fixable cost.