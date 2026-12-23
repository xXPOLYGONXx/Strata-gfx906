# Expert-kernel deep dive — where the decode compute actually goes

Date: 2026-12-22 · Branch `gfx906-trace` · Subject: Qwen4-35B-A3B Q8_0 (2× MI50/MI60 gfx906, layer split K=20)

## Question

After R2 row blocking shipped (+7.3%, bitwise), where is the remaining decode time
lost relative to the hardware ceiling, and what compute can be saved **without
changing a single output bit**?

## Method

Code read of the production decode path (`verify.cpp` quantize/mm lambdas, the
`native_mmvq` wave kernel, `fused_gr.cu`, and the grouped expert kernels in
`iq_kernels.cu`), cross-checked against `KERNEL-PLAN.md` (the repo's own measured
roofline) and the `native_expert_bench` numbers from this branch.

## Findings

### 1. Dense GEMVs are near their roof — done

R2 (`0011-gfx906-wave-rows2.patch`) took the wave kernel to R=2 row blocking on the
winning shape/T cells. The dense GEMVs now sit ~60% of the 772 GB/s peak at T=4 and
are at the bandwidth roof at T=1 (`KERNEL-PLAN.md`: "T=1 at the bandwidth roof,
rewrite out of scope"). No further bitwise-safe dense work identified.

### 2. The grouped expert GEMM is COMPUTE-bound, not bandwidth-bound

The Q8_0 experts run `s27_gu_kernel` / `s27_down_kernel` (patch `0006`, v2k path,
default on gfx906). Measured (this branch's `native_expert_bench`, real Q8_0 rows):

| T | gu GB/s | down GB/s | note |
|---|---------|-----------|------|
| 1 | 362 | 181 | bandwidth-bound (T=1 alone hits 572 GB/s = 74% of peak) |
| 4 | 316 | 158 | |
| 8 | 176 |  86 | |

GB/s falls ~1/T while **TFLOPS stays flat at ~1.3** — the signature of a
compute/issue-bound kernel: the same weight bytes get amortized over T× the
arithmetic. `KERNEL-PLAN.md` puts this at **3.6% of the 36.2 TOPS dp4a ceiling**
(the `dot8` ceiling is 72.4 TOPS; dp4a is 36.2). So for T≥2 the expert GEMM is
nowhere near the bandwidth wall — it is starving the issue pipes.

### 3. The concrete inefficiency: small groups waste most of the accumulator block

`s27_gu_kernel`'s inner loop (iq_kernels.cu ~line 4661):

```cpp
for (int k = lane; k < nb * F::ipb; k += 32) {
    ...
    typename S::W w[RPW];
    for (int q = 0; q < RPW; ++q) w[q] = S::load(wr[q], kbx, iqs);
    for (int q = 0; q < RPW; ++q)
        for (int c = 0; c < GRP_NC; ++c)
            if (c < n) s[q][c] += S::apply(w[q], xbase + off[c] + ..., iqs);
}
```

`RPW` (= `STRATA_V2K_RG`, default 4) rows × `GRP_NC` (= 4) tokens = 16 accumulators
`s[RPW][GRP_NC]`. The `if (c < n)` guard means a group with `n` entries only has
`RPW × n` accumulators live.

**Production decode is dominated by n=1 groups.** With a spec window of T≈2.5-4 and
top-8 of 256 experts, a window routes ~T·8 token-expert pairs over ~30 distinct
experts — about **one token per expert**. For those n=1 groups only `RPW=4` of the
16 accumulators do work → **effective ILP ≈ 4**, with 12 accumulators held dead in
registers. That is a plausible reason the kernel sits at a few percent of the dp4a
ceiling at T≥2.

`STRATA_V2K_RG=8` would make n=1 groups run 8 live accumulator chains (ILP≈8) — at
the cost of a 32-accumulator block (register pressure / occupancy). Whether the ILP
gain beats the occupancy loss is an empirical question.

### 4. Why the earlier RG sweep may have mis-ranked RG for the real workload

The earlier RG×RD sweep (and `0006`'s) used `native_expert_bench`'s positional mode,
which builds **uniform** grids: `start[g] = g*T`, i.e. every group has exactly `T`
entries. At `T=4` that is n=4 groups, where `RG=4` fills all 16 accumulators and
looks optimal. The production workload is n=1-dominated, where the ranking can be
different. **The sweep never tested the shape decode actually runs.**

(The `--nibble` bench mode does use real top-10 routings, but it targets the 4-bit
nibble packs, not the Q8_0 trunk.)

## The test

Serve-level A/B on the shipped `0.2.36-r2` image (R2 + SPEC=3), qwen4 decode,
`STRATA_V2K_RG` ∈ {4, 8} with `STRATA_V2K_RD=2`, **3 alternating rounds** of
5×512-token medians (the protocol that measured R2's +7% at 3/3 consistency).
RG ∈ {2,4,8} are all instantiated by `0006`'s `S27_SWEEP` macro, so this needs no
rebuild — the env var is read at dispatch.

Driver: `~/strata-bench/rg-ab.sh` → `~/strata-bench/rg-ab.log`.

### Serve A/B result — inconclusive (host bimodality)

| round | RG=4 median | RG=8 median | RG=8 vs 4 |
|-------|-------------|-------------|-----------|
| 1 | 76.6 | 79.0 | +3.1% |
| 2 | 68.2 | 88.5 | +29.8% (RG=4 stuck in the low speed mode all 5 reps) |
| 3 | 74.1 | 71.5 | **-3.5%** |

2/3 rounds favor RG=8 but the margins are wildly inconsistent (+3 / +30 / -3.5):
the host's two speed modes dominate. Round 2's "+30%" is RG=4 landing in the slow
mode, not the kernel. **The serve-level test cannot resolve an effect this small
on an unpinned host.**

### Micro-bench result — RG=8 is refuted

The micro-bench (`native_expert_bench`, min of 3 interleaved rounds, no bimodality)
is the clean instrument. It first had to be un-blocked: the bench binary faults
with "Memory in use" unless the container carries the serve flags
`--ipc=host --ulimit memlock=8388608:8388608 --security-opt label=disable
--security-opt seccomp=unconfined` (the GPU agent faults on the mmapped GGUF host
address otherwise). Rebuilt in `builder-opt` against the matching ROCm and run
with those flags, on the real qwen4 Q8_0 rows, layer 0, G=32:

| config | RG=4 gu | RG=8 gu | RG=8 vs 4 |
|--------|---------|---------|-----------|
| T=1 (n=1 groups) | 456 GB/s | 438 GB/s | **-4%** |
| T=4 (n=4 groups) | 397 GB/s | 347 GB/s | **-13%** |

(both bitwise equal to the reference, "0 differing")

RG=8 activates more accumulator chains for n=1 groups, but its 32-accumulator
block costs more in registers / occupancy than the ILP gain returns. **RG=4 is
optimal; the earlier sweep was correct; the noisy serve A/B was mode-luck.**

## Verdict

- **RG=8 door closed.** The expert kernel's rows-per-warp is already at its sweet
  spot; no change ships. (`STRATA_V2K_RG`/`RD` stay at the gfx906 defaults 4/2.)
- The deeper finding stands: the grouped expert GEMM is **compute/issue-bound at
  ~3.6% of the dp4a ceiling for T≥2**, and a naive accumulator bump does not fix
  it. The plan's from-scratch kernel — ILP-8 dp4a chains over *distinct weight
  words* held to ≤128 VGPR (2-4 WG/CU) with LDS double-buffered weight staging,
  epilogue copied verbatim — is the only remaining lever for the expert GEMM, and
  it is multi-day work. The RG=8 result is the caution: the constraint is fitting
  ILP-8 *inside* the VGPR budget, not adding accumulators.
- **Measurement caveat for any future kernel work:** the serve A/B needs root clock
  pinning (`gfx906-patches/gpu-performance-mode.sh --set`) to resolve <10% effects;
  the micro-bench (with the container flags above) is the reliable instrument and
  should be the first line of any expert-kernel change.

---

## Addendum — the GRP_NC=1 experiment ("from-scratch kernel", option a)

Following the RG=8 verdict, the other axis the plan proposes was tried: making
`GRP_NC` (tokens per weight load) tunable and testing **GRP_NC=1**, which removes
the dead-accumulator waste for small-n groups. Production decode spreads a W-token
window's top-8 routing over ~23 experts → mostly **n=1** groups, but the hardcoded
`GRP_NC=4` forces `tsum<16>`/`tsum<8>` reductions where `tsum<4>`/`tsum<2>` would
suffice.

### Change

Templated `GRP_NC` → `GN` on `s27_gu_kernel` / `s27_down_kernel` / `s27_launch`
and the `S27_SWEEP`/`S27_RDV` macros, gated by `STRATA_GFX906_EXPERT_V2=1`
(GN=1, else GN=4). `RPW` (rows-per-warp, `STRATA_V2K_RG`/`RD`) is orthogonal.
It is work-assignment only — no output's kbx→lane partition, `apply`, or epilogue
changes — so it was expected to be bitwise-neutral.

### Results (Qwen4-35B-A3B-Q8_0 layer 0, G=32, FNV output hash)

| n (tokens/group) | GN=4 hash | GN=4 all | GN=1 hash | GN=1 all | bitwise? |
|---|---|---|---|---|---|
| 1 | `3aeae790…` | 246.9 µs | `3aeae790…` | **234.1 µs (-5%)** | ✅ |
| 2 | `f5c4c903…` | 256.3 µs | `eabe1701…` | 444.0 µs (+73%) | ❌ |
| 3 | `00d2b826…` | 266.3 µs | `22fce235…` | 658.9 µs (+147%) | ❌ |
| 4 | `35dda806…` | 284.7 µs | `f0c0df5f…` | 885.7 µs (+211%) | ❌ |

### Why it is a dead end for this workload

1. **Bitwise only at n=1.** GN=1 matches the reference hash at n=1 but diverges at
   n≥2 (reproducible; the exact mechanism — a subtle P-dependence in the tsum
   halving vs. the multi-token activation/clamp path — was not isolated). So GN=1
   is safe only when *every* group is n=1.
2. **Production decode is not all-n=1.** A SPEC=3 verify window routes W×8
   (token, expert) pairs over 256 experts; hot experts get n≥2. GN=1 would emit
   non-bitwise output for those groups.
3. **GN=1 is 1.7-2.5× slower for n≥2 anyway** — it reloads the expert weights once
   per token instead of once per ≤4-token chunk.
4. **RPW=8 is itself non-bitwise** (GN=1 rg8/rd8 diverges even at n=1) — a
   pre-existing defect in the 0006 sweep's RG=8 path, which had only been validated
   trivially (-1 vs -1). Another reason RG=8/RD=8 cannot ship.

### Verdict

- **GRP_NC=1 door closed.** It wins only the pure n=1 case (W=1 decode, no spec),
  which this workload does not run; it is non-bitwise and slower for the n≥2 groups
  that SPEC decode produces.
- **No bitwise-safe expert-kernel win exists for the production decode.** The
  current config (GN=4, RG=4, RD=2) is optimal among every bitwise-safe variant
  tested (RG/RD sweeps, GRP_NC=1). At n=1 the expert GEMM sits at 59% (gu) / 30%
  (down) of the 772 GB/s roof; the down kernel's 30% is short-K latency that only a
  from-scratch LDS-staging kernel could address — and that kernel would have to
  reproduce the epilogue bit-for-bit *and* beat GN=4's weight reuse at n≥2.
- **The expert kernel is not the decode bottleneck.** Per the production profile,
  experts (VRAM hits) are ~1.7 ms of a ~15.5 ms stage; HC (3.44 ms) and QSA (2.5 ms)
  are larger, and the structural ~50% GPU idle (sequential layer-split stages)
  dwarfs both. The plan's "3.6% of the dp4a ceiling / 36.2 TOPS" headline is the
  *prefill / large-batch* regime (T=8, n=8 groups), not single-request decode —
  prefill runs a different kernel (`moe_fused_iq.cu`).