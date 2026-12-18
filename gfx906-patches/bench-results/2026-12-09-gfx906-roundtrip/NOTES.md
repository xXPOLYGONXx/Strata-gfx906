# Working notes — round-trip investigation (2026-12-09, continued)

Host: 4x MI60 gfx906, EPYC 7551P (4 NUMA nodes), 125 GiB RAM, AlmaLinux 10, rootless podman.
Branch: gfx906-fused-routed-experts. Task: HANDOFF.md §9.

## What path actually runs in the measured serve config (static analysis, confirmed by run logs)

- The serve/one-shot config is **native pack + 4-GPU layer split + --spec 3**.
- `session_capture` is SKIPPED for native packs (generate.cpp:11364, "plan v0.3 P6: a native pack runs verify
  windows only"). The token graph (`session_capture_token`) additionally requires `!native_pack && !multi_gpu`
  (generate.cpp:11896). So neither `session_loop` nor the single-GPU token graph runs decode here.
- Decode runs through the **Verifier** (verify.cpp): per stage, a T-token window graph; per layer the GPU rings a
  doorbell and a device spin-kernel waits for the host flag; the host runs the CPU pool for misses and raises the
  flag. NO per-layer driver calls in the steady state — only a `cudaStreamQuery` flush every ~2 ms of spinning
  (verify.cpp:5145-5160). The §5 "per-layer driver call" story (session.cpp:795-830, cudaEventQuery every iteration)
  applies to `session_loop`, which this config does not use.
- The "token graph hit path: N resident experts, decided on the device" log line is the device-side hit decision
  (TokenHits) used by the verifier — NOT the TokenGraph.
- Per-window host costs that DO exist: staging + graph launch + sync per stage (4 stages, serial by default),
  commit (GDN state replay etc.), PLE gather, head sampling. `STRATA_SPLIT_OVERLAP=1` (opt-in, measured upstream on
  2x RX 7900 XTX only) chains the stages with device-side handoff flags instead of host syncs.
- Stats to read (one-shot --stats, clean exit): `verify window` line = wait for rings / pool / host / commit
  ms/round (generate.cpp:27145-27150); `window cost (ms/round)` per T; `accepted per round`; `pool multi`;
  `dispatch`. With no MTP drafter, rounds are T=1 windows (+suffix drafts when context matches).
- `--no-pool` is INCOMPATIBLE with the native-pack one-shot: it disables the device residency table
  (graph_hits requires !no_pool, generate.cpp:11825) and the spec loop refuses without it (generate.cpp:26161).
  The plain loop breaks straight into the spec loop for native packs (generate.cpp:25915). Valid isolation arms
  instead: (a) full-resident cache -> zero-doorbell all-resident graph (ar_on), (b) STRATA_SPLIT_OVERLAP=1 A/B,
  (c) upstream's exact --no-pool arm on 1 GPU non-native (session_loop path).

## The start-up stall, explained (measured on this host)

The §7.3 one-shot with `--expert-cache auto` builds a ~94 GiB page-locked RAM complement. Two attempts stalled:

1. `peaceful_shaw` (started ~14:15, found running): stuck >25 min at "allocating 94.40 GiB page-locked cache
   complement". Mechanism found in source + /proc: nodes 2/3 had **0 kB MemFree** (file cache from the model
   reads). `free_memory_bytes()` judges by the emptiest NUMA node (`numa_pin_free`, expert_source.cpp:184-188):
   smallest=0 -> returns 0 -> the #1250 guard (drop caches + paced pin) is SKIPPED entirely -> one 94 GiB
   cudaHostAlloc under extreme reclaim pressure. ~8 MB/s effective, kswapd reclaiming ~100 MB/s. The guard
   disables itself exactly when it is most needed. (No root: cannot drop caches or raise memlock.)
2. `rt-stats` (relaunch with STRATA_PIN_GUARD=2, the documented forced-paced switch): fault loop completed
   (~7 min, RSS ~100 GB), then the single cudaHostRegister of ~94 GiB ground >25 min at ~1 core of kernel time
   (stime climbing, VmPin still 0, nodes 2/3 still 0 free). Aborted.

Fix for the measurement: `--resident-budget-gib 40` caps the complement at the hottest 40 GiB by profile rank
(the miss tier is ~0.3% of routing, far inside it), leaving ~60 GiB headroom so faulting/pinning is not
reclaim-bound. Deviation from §7.3 recorded; decode path unchanged. Run: `rt-stats2`.

## Runs

- rt-stats2: §7.3 + STRATA_PIN_GUARD=2 + --resident-budget-gib 40. Complement ready in 43 s (fix confirmed).
  First decode window timed out at layer 42 (30 s default). No kernel GPU errors logged. (§8 intermittent wedge.)
- rt-stats3: same + STRATA_VERIFY_TRACE=1 + STRATA_VERIFY_TIMEOUT_S=60. COMPLETED, clean exit, stats printed.
  **But a different regime from serve:** auto cache = 5264 of 24576 slots TOTAL (21.4% coverage, ~6.4 GiB/card),
  adaptive tier cold (every 2 rounds, 192 swaps), hits 81.7% (serve: 99.7%). Decode 0.37 tok/s:
  - verify window: wait for rings **1996.707** ms/round, pool 202.419, host 0.081, commit 0.049
  - 5237 expert blobs read from FILES during decode (327.8 MB/round, 146.2 ms/round of reading); ~1.02 PCIe
    experts/layer read zero-copy from the file mmap whose pages are NOT resident (40 GiB budget covers only the
    hottest 8224) -> GPU DMA stalls on page-fault-sized NVMe reads, ~40 ms/layer ~= the 1996 ms/round.
  - the §7.3 `--expert-cache auto` one-shot does NOT reproduce the serve regime: `owned_prefill_mib()` (--prefill
    512) is reserved BEFORE auto sizing (generate.cpp:9956-9968), shrinking the cache; serve sized near-full
    (README: 30.8/31.7 GiB/card, hits 99.7%). The handoff's "experts 100% resident" serve config is the one to
    reproduce.
- rt-full: --expert-cache 24576 -> TRIMMED to 5315 (sizing caps at CUDA0's free VRAM, generate.cpp:10280-10290);
  the rest went to a 94 GiB pinned complement -> aborted before the registration grind. Lesson: explicit N does
  not buy full residency on this rig; the cache is ~26 GiB total either way.
- rt-warm: STRATA_RESIDENT_PIN=0 (pageable complement) + --resident-budget-gib 94 + --max-new 192.
  **The pinning stall is solved by STRATA_RESIDENT_PIN=0**: 94 GiB copied at ~2.8 GB/s (~35 s), no driver
  registration. (in flight)

## THE ONE-SHOT IS NOT THE SERVE PATH (static analysis + rt-stats3 numbers)

The one-shot multi-GPU spec loop (generate.cpp:26142+) never calls Verifier::set_stage / set_next (only the serve
path does, 14241/14319). Without --trim-stage-weights every card loads a FULL dense copy; the one-shot verifier
runs ALL 48 layers on CUDA0 and reads the other cards' expert caches over P2P (the residency table maps remote
slots, staged to every device at 11875+). Evidence: rt-stats3 hits 81.7% while CUDA0's own cache covers only
layers 0-11 (~25% of routings) -> most hits are remote reads; ~5.7 GB/round of P2P expert traffic at ~10 GB/s
~= 570 ms/round floor, plus the cold file stalls = the 1996 ms/round measured.

Serve runs the TRUE layer split: 4 stage verifiers, 12 layers each, local VRAM expert reads at 772 GB/s,
hand-off between stages. **The §7.3 one-shot route cannot measure the serve regime.** Pivot: --serve with
STRATA_SPLIT_TIMING=1 (per-stage wait/pool/host/commit per window, generate.cpp:25528-25535) + the response
timings block. STRATA_SPLIT_OVERLAP=1 is wired in serve (14200+) and is a ready-made A/B lever.

Cache coverage clarification: auto sizes ~5264 slots against CUDA0 free VRAM; each stage sizes its own cache
from its own free VRAM (10745+), so per-stage coverage is ~85.7% of its 12 layers' 6144 pairs. The #4870
"21.4%" line counts before the stage caches open. Serve's "100% resident / 99.7% hits" = warm adaptive tier
over that coverage, misses served from the full RAM complement (no file reads).

## TASK 1 RESULT — the split, measured on this host (serve, warm, 271 windows)

rt-serve: image strata-gfx906:0.2.29, 4 GPUs, CONTEXT=8192, KV=int8, SPEC=3 (explicit — the image's
config generator predates the repo's SPEC-default fix and refuses the native pack without it),
STRATA_RESIDENT_PIN=0 + --resident-budget-gib 94 (pageable complement, ready in ~35 s; start to ready ~2.5 min),
STRATA_SPLIT_TIMING=1. Split auto K=11,24,36; caches 23242/24576 pairs (~100% of routed mass); CUDA0 holds ALL
5632 pairs of its 11 layers -> stage 0 runs the ZERO-DOORBELL all-resident graph. Hit rate 99.5% (40509/40700).
Engine's own split-search prediction: 33.7 ms/window (0.70 ms/layer).

Requests (timings blocks, temperature 0): 32 tok @ 31.3 (cold-ish), 111 tok @ 31.9, 107 tok @ 33.8 tok/s.

Per window (ms, cumulative averages at 271 windows):

| stage | layers | wait for GPU | pool+plan | host staging | commit |
| --- | --- | --- | --- | --- | --- |
| 0 (zero-doorbell) | 11 | 0.000 (not counted on the ar path) | 0.000 | 0.293 | 0.091 |
| 1 | 13 | 7.857 | 0.719 | 0.001 | 0.086 |
| 2 | 12 | 7.596 | 0.177 | 0.001 | 0.086 |
| 3 | 12 | 7.686 | 0.206 | 0.001 | 0.051 |

- GPU window time: 23.14 ms counted (stages 1-3) + ~6.6 ms stage 0 (11 x ~0.6, hidden by the ar path's
  accounting) ~= 29.7 ms. Per layer: 0.60-0.64 ms.
- Host total: staging 0.30 + commit 0.31 + pool 1.10 = **1.71 ms/window ~= 5.5%**. GPU ~= 94.5%.
- **The §5 hypothesis (host round-trip dominates) is REFUTED for the serve config.** The verifier's flag
  handshake makes no per-layer driver calls; ms_host is tiny. The dominant half is GPU time inside the window
  (plan step 4): ~0.6 ms/layer against a ~0.065 ms/layer bandwidth ideal (50 MB/layer at 772 GB/s) — ~10x,
  latency-bound small kernels, matching the engine's own 0.70 ms/layer split-search model.
- The upstream session.hpp quote (12.4 ms/token host round trip) was measured on session_loop/--no-pool, a path
  this config does not run.

## TASK 2 — the isolation arms

- `--no-pool` CANNOT run with a native pack: graph_hits requires !no_pool (generate.cpp:11825) -> thits.d_res
  null -> the spec loop refuses (26161); the plain loop breaks straight into the spec loop for native packs
  (25915). Verified in source; not run.
- The natural isolation arm already measured: stage 0 (zero-doorbell, no pool, all-resident) vs stages 1-3
  (doorbell + pool at 99.5% hits): the per-layer host handshake costs ~0.03 ms/layer (pool 1.10 ms / 37 layers).
- STRATA_SPLIT_OVERLAP=1 A/B: TWO starts wedged at "lend sizing" (0 CPU ticks, 0% GPU, >90 s each; killed).
  The wedge point is BEFORE any overlap code runs (env read at generate.cpp:14204, after lend sizing at 13769),
  so this is the §8 start-up instability, not the flag. NOT MEASURED. Potential anyway <= ~1 ms/window
  (host staging is 0.3 ms); not the critical path.

## GPU profiling (plan step 4)

q8_gemv_bench (the engine's native_mmvq call, engine shapes, 16 copies to miss LLC, GPU 0, --bw 772), T=1:

| shape | MB | us | GB/s | % of 772 |
| --- | --- | --- | --- | --- |
| GDN qkv 2560->10240 | 27.85 | 54.7 | 509 | 66% |
| GDN gate 2560->6144 | 16.71 | 33.4 | 501 | 65% |
| GDN/QSA out 6144->2560 | 16.71 | 34.1 | 490 | 63% |
| QSA q 2560->12288 | 33.42 | 55.9 | 598 | 77% |
| QSA k/v 2560->512 | 1.39 | 8.3 | 168 | 22% |
| HC down 10240->320 | 3.48 | 13.6 | 256 | 33% |
| HC up 320->10240 | 3.48 | 13.9 | 251 | 33% |
| shared gate/up 2560->640 | 1.74 | 9.4 | 185 | 24% |
| shared down 640->2560 | 1.74 | 7.4 | 235 | 30% |
| head 2560->248320 | 675 | 978.5 | 690 | 89% |

Large GEMVs 63-80% of peak; small ones latency-bound (22-33%). Per-layer GEMV bytes ~73 MB -> ~95 us ideal,
~166 us measured. Experts ~40 MB/layer -> 52 us ideal, ~90 us measured (§4.3). Bandwidth ideal ~150 us/layer
vs ~620 us measured in serve: the gap is latency-bound small kernels + inter-kernel gaps.

rt-warm breadcrumbs (one-shot path): in-window stage deltas ~2x the standalone bench for the same GEMVs —
but the production window runs side streams (df_branch / side_mixer / sh_stream) that STRATA_VERIFY_PROFILE
disables, so breadcrumb deltas on the main stream are not full kernel costs. The profiled run serializes and
stamps every stage -> clean attribution.

CORRECTION to the overlap "wedge" finding: `podman inspect .State.Pid` is TINI, not the engine. The ovl/ovl2
"0 ticks" readings measured the idle init — wrong. The engine processes were burning CPU (the rt-prof engine
ran 0.9 core userspace for 400+ s in the silent post-lend-sizing interval, GPU0 9%). That interval is
init_prompt_paths (generate.cpp:13850-13945); the successful run crossed it in <1 s. 3/3 later serve starts
stalled there (with and without overlap/profile env) — the §8 instability, mechanism unexplained; recorded,
not invented. The first serve start (rt-serve) worked and produced all baseline numbers.

Serve cache clarification: the STAGE caches hold 23528 of 24576 pairs (5632+5996+6015+5885); only 5.10 GiB of
experts are non-resident -> the RAM complement is 6.50 GiB (not 94), which is why serve starts in ~2.5 min.
The one-shot's #4870 "21.4%" counts CUDA0's cache only at that point; its decode structure is still the
single-device P2P one (no set_stage/set_next).

rt-osp-prof / rt-osp-prof2: one-shot + STRATA_VERIFY_PROFILE=1 (+ STRATA_SPEC_T_CYCLE=1 for the report),
pageable 94 GiB budget. Profiled T=1 per-window GDN kernel costs (ms, 36 layers): qkv gemv 1.884, out-proj
1.410, z 1.055, rec 0.796, shared+quant 1.284, VRAM hits 2.694, router 2.582, **hc0 down 11.631**, hc1 down
0.730; QSA (12 layers): q+q-idx 1.401, attention 0.987, VRAM hits 1.169, hc0 down 0.248. waitCPU (cold pool)
dominates the window but is separate from kernel costs.

## THE HC LEVER: real in the profile, DEAD in production (measured)

The staged hc down-projection read costs 323 us/GDN layer vs the plain read's 28.5 us (11.3x): on HIP the
cp.async staging is a SYNCHRONOUS copy (fused_gr.cu's own comment), so the staging structure is pure overhead.
BUT serve A/B with STRATA_HC_SPLIT=0: 29.7 / 31.0 / 33.6 tok/s vs baseline 31.3 / 31.9 / 33.8 — NO production
win. Production's side streams (df_branch / side_mixer / sh_stream, which STRATA_VERIFY_PROFILE disables)
overlap the staged cost behind other work. The serialized profile exposed a cost production hides.
Output identical (sea paragraph verbatim). Negative result recorded; no HC patch.

## THE FUSION SET: did not reproduce — NO DEFAULT CHANGE

Serve A/B with STRATA_FUSE_WAIT=1 FUSE_HITS=1 QFUSE_HC=1 ONE_TOKEN_COMMIT=1 I8_DEFER=1 Q80_ROWS1=1 GU_NT512=1:
warm decode 32.7 / 34.7 / 35.6 tok/s (sea / mountains / sea-reuse). Baseline repeats on the same host:
sea 31.3 / 31.9 / 32.5, mountains 33.8 / 34.4. It looked like +3-6%. Then FUSE_WAIT=1 ALONE: 31.1 / 31.9 /
34.1 tok/s — inside the baseline spread — and its per-window stage waits summed to 30.5 ms against the
baseline's 23.1 ms. Sea and mountains content verbatim identical in every run.

WHY THE METRIC IS CONFOUNDED: the adaptive expert tier's placement decides which experts run on the GPU and
which on the CPU, and the two round differently, so greedy output (hence suffix-draft acceptance and the
window count) shifts run to run: 271 windows (baseline) vs 381 (fusion set) for the same three requests. A
difference smaller than that effect cannot be read as a speedup. VERDICT: no measured win -> no default
change. The patch is written and byte-identity-proven but moved to
patches/optional/0005-NOT-APPLIED-gfx906-fuse-wait-default.patch (not applied by apply-source-patches.sh).

Attribution by compile-time analysis (gfx906 build defines STRATA_HIP_GFX906 but NOT STRATA_USE_HIP,
cmake/backends/hip.cmake:16-22):
- FUSE_HITS: fuse_hits_on() #else return false -> INERT.
- QFUSE_HC: g_qfuse_hc() #else return false -> INERT.
- ONE_TOKEN_COMMIT: non-HIP branch defaults ON (v==nullptr || !=0) -> already on, INERT change.
- Q80_ROWS1: native_mmvq.cu dev_class(): gfx906 = class 0; the rows-1 kernel needs class 1/2/3 -> INERT.
- GU_NT512: iq_kernels.cu:6926 — n_embd 2048 only (q4_lite); Flash-Next is 2560 -> INERT for this model.
- I8_DEFER: prefill streaming only; prompt rates unchanged (75.4/77.2 vs 74.9/76.7).
- FUSE_WAIT: live (CUDA branch env==1), default off on gfx906 -> the only effective switch, effect in the noise.

Bitwise proof: STRATA_TAP_FILE residual taps (layers 5/15/25/35/45, every window row, raw floats), one-shot,
--adapt-every 0, 16 tokens, same prompt, default vs FUSE_WAIT=1: BYTE-IDENTICAL (md5
57191826fbba48049423e9e9567f65cf both), output ids identical. Serve runs also returned identical content.
So the fold is bitwise safe - it simply does not buy measurable time on this host.