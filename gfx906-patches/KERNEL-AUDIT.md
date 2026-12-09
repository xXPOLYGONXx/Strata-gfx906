# gfx906 kernel audit — where the arithmetic goes, and what a gfx906 kernel must do

Written 2026-12-09 on this host (4 × MI60, gfx906, wave64). The plan that follows from it is
`KERNEL-PLAN.md`. Every number here was measured in this session
with the sources cited; nothing is inferred from arithmetic alone. Companion numbers:
`bench-results/2026-12-09-gfx906-roundtrip/README.md` (where a decode token goes).

## 1. What the architecture offers

gfx906 (Vega 20) has **no matrix cores** — no `v_mfma_*`, no WMMA. Its densest arithmetic is the dot family:

| instruction | builtin (this toolchain: clang 24, ROCm 10.3) | per lane/cycle |
| --- | --- | --- |
| `v_dot4_i32_i8` | `__builtin_amdgcn_sdot4` | 4 int8 MACs → int32 |
| `v_dot8_i32_i4` | `__builtin_amdgcn_sdot8` | 8 int4 MACs → int32 |
| `v_dot2_f32_f16` | packed half2 ops | 2 fp16 MACs → fp32 |

All three **emit on gfx906** with this toolchain (verified by compiling for `--offload-arch=gfx906` and reading
the ISA). `sudot4`/`sudot8` (`v_dot4_i32_iu8`, signed×unsigned) are RDNA3+ and are not used in any gfx906 path.

### Measured ceiling on one MI60 — `bench/gfx906-dot-tops.hip`

Occupancy sweep, 256 threads, ILP 8, operands in registers:

| WG/CU | dp4a | dot8 |
| --- | --- | --- |
| 1 | 19.6 TOPS | 39.6 TOPS |
| 2 | 30.8 TOPS | 61.7 TOPS |
| 4 | **36.2 TOPS** (68% of 53 TOPS peak) | **72.4 TOPS** (68% of 106 TOPS) |

The same benchmark's first version read its operands from LDS inside the loop and got **4% of peak** — an
LDS-latency bound, not a dot bound. That is the single most important lesson in this file: the instruction
choice is necessary but not sufficient; ILP and where the operands live decide the result.

## 2. What the engine actually runs on gfx906

Audit by grep over `engine/src` + `engine/include` (counts are file hits, gated or not):

| intrinsic / path | hits | reachable on gfx906? |
| --- | --- | --- |
| `__builtin_amdgcn_sdot4` | 11 | yes — this is the int8 hot path (`platform/hip_compat/strata_hip.h` lists `__gfx906__` first) |
| `__builtin_amdgcn_sdot8` | **0** | **nothing in the tree uses int4 dot8** |
| `__builtin_amdgcn_sdot2` / `v_dot2_f32_f16` | 0 / 6 | only `hy4flash` and `inkling2` (other model families), not the Qwen kernels |
| `sudot4` | 12 | gfx11/gfx12 gated (`hip_compat/intrinsics.hpp`, `rdna_*.cu`, split/inkling/hy4flash) |
| `mfma` / `wmma_i32` / `wmma_f32` | 30 / 35 / 69 | CDNA/RDNA-gated; the Qwen expert kernel's WMMA body is **compiled out** |

The decisive one: `engine/src/prefill/moe_fused_iq.cu` builds `native_w11_kernel` only `#if STRATA_NAT_WMMA`,
and `STRATA_NAT_WMMA` is `__gfx1100__…__gfx1151__` or `__gfx1200__/__gfx1201__` — **not gfx906**. Its dot
primitive falls back to `__builtin_trap()`. So the newest fused int8 expert kernel does not exist on this
card, and prefill runs the older non-WMMA int8 kernels.

`__dp4a` on gfx906 is already the right instruction (one `v_dot4_i32_i8`, verified in the ISA), so the int8
*instruction choice* is correct; what is missing is the dense dot8 path and the kernel structure around them.

## 3. What those kernels achieve (measured, `native_expert_bench`, Q8_0 real rows)

Gate/up, 10 groups, layers 0–2 (all three within 2%):

| tokens/group | gate/up time | bytes/step | GB/s | effective | % of 36.2 TOPS |
| --- | --- | --- | --- | --- | --- |
| 1 (decode) | 58.7 µs | 34.8 MB | 593 (76% of the 772 GB/s peak) | 1.12 TFLOPS | 3.1% |
| 2 | 118.6 µs* | same | 326 | 1.11 TFLOPS | 3.1% |
| 4 | 203.3 µs | same | 171 (22% of peak) | 1.29 TFLOPS | 3.6% |

\* from HANDOFF §4.3, same bench and card; re-measure if it matters.

**Read it this way:** at T=1 the kernel is bandwidth-bound and good (76% of peak — nothing to win there).
At T=4 the *same bytes* take **3.5× longer**, so it is neither bandwidth- nor dot-bound: it is the kernel's
row scaling. That is the T≥2 regime (verify windows and prefill), and it sits ~28× below the dot ceiling.

## 4. What a gfx906 kernel must do (the brief's rules, applied here)

1. **Densest dot the workload allows.** int8 (Q8_0 packs) → `sdot4`, already correct. 4-bit plain types
   (Q4_0/Q4_1/Q4_K) → `sdot8`: today they are nibble-expanded to bytes and run through `dp4a`
   (`q4_0_centred` + `ggml_cuda_dp4a` in `iq_kernels.cu`), which is half the arithmetic density the chip
   has. IQ formats (IQ2/IQ3/IQ4 codebooks) stay on table-lookup + `dp4a` — no dot8 applies.
2. **≤128 VGPR, ≤32 KiB LDS, 2+ WG/CU.** The ceiling sweep above gains 1.8× from 1 → 4 WG/CU at equal work.
   The existing kernels report 22–25 VGPR, so there is room to spend on accumulators.
3. **ILP.** The engine's grouped kernel is a GEMV-shaped design (one row per lane, one dependent chain). The
   measured ILP-1 → ILP-8 delta on the raw dot is 9.7 → 36.2 TOPS (**3.7×**) at fixed instruction choice.

## 5. Step 1 is DONE — and it needed a dispatch line, not a new kernel (measured)

The gap was already solved in the tree, for other formats. `native_expert_grouped`'s `STRATA_EXPERT_V2K` path
uses `s27_gu_kernel` / `s27_down_kernel`, which split each format's dot into `S27<T>::load` (everything that
depends on the weight) and `apply` (the activation words), so a weight word is decoded once and applied to
several entries. Its condition listed only Q4_K / Q5_K gate/up, so **Q8_0 gate/up** fell to
`native_gu_kernel` / `native_down_kernel` — the file's own comment calls them *"one entry at a time, the weight
words re-read per column"*.

Patch `0006-both-gfx906-q8-row-blocked-experts.patch` adds Q8_0 to that dispatch and makes the path the
default in a gfx906 build (`STRATA_EXPERT_V2K=0` restores the old kernels). Measured on this host
(`native_expert_bench`, real Q8_0 rows, 10 groups, whole call: gate/up + SwiGLU + q8_1 + down):

| tokens/group | before | after | speedup |
| --- | --- | --- | --- |
| 1 | 92.3 µs | 91.2 µs | 1.01x (no regression) |
| 4 | 242.6 µs | **129.1 µs** | **1.88x** |
| 8 | 471.7 µs | **232.0 µs** | **2.03x** |

`0 differing` at every width against the reference kernels, so the arithmetic is unchanged.

Three further knobs were then tuned on this card (all bitwise, all in the same patch):

- **`STRATA_TSUM=1` on by default** (the transposed butterfly sums, `s26_tsum.cuh`): 1.20–1.24x at T=4..8.
- **`RD = 2`** (down rows per block; gfx1201's choice was 4): a full RG x RD x TS sweep at T=1/4/8 showed
  RD=2 ahead at every other setting.
- **`RG = 4`** kept (2 and 8 were equal or worse).

Cumulative, with no environment set at all:

| tokens/group | original | now | speedup |
| --- | --- | --- | --- |
| 1 | 92.3 µs | 87.5 µs | 1.06x |
| 4 | 242.6 µs | **100.0 µs** | **2.43x** |
| 8 | 471.7 µs | **180.6 µs** | **2.61x** |

Effective rate at T=8: **1.31 -> 4.34 TFLOPS** (12% of the 36.2 TOPS ceiling; bandwidth used 288 of 772 GB/s).

### The T sweep at prompt-chunk widths (the bench was widened past its 8-token cap for this)

| tokens/group | old (V2K=0) | tuned (v2k) | speedup | effective |
| --- | --- | --- | --- | --- |
| 8 | 472.0 µs | 181.3 µs | 2.61x | 4.34 TFLOPS |
| 16 | 947.1 µs | 345.5 µs | 2.74x | 4.34 |
| 32 | 2033.6 µs | 696.3 µs | 2.92x | 4.34 |
| 64 | 4200.2 µs | 1465.1 µs | 2.87x | 4.34 |
| 128 | 8286.4 µs | 2916.7 µs | 2.84x | 4.34 |
| 256 | 16943.9 µs | 5808.4 µs | **2.92x** | **4.34** |

Time is exactly linear in T from 8 to 256, and the effective rate is the same 4.34 TFLOPS at every width. So the
kernel is now **compute-bound at a flat 4.34 TFLOPS** — bandwidth (9 GB/s of weight traffic at T=256) is
irrelevant there. That is the prefill wall, and it is 8.3x below the card's 36.2 TOPS dp4a ceiling.

### Output equality, across paths, at every width

The bench prints a hash of its outputs. Running the reference kernels (`STRATA_EXPERT_V2K=0`) and the new path
on the same build and the same inputs:

| T | reference | new path | hash (both) |
| --- | --- | --- | --- |
| 1 | 92.4 µs | 94.0 µs | `9320ae182f115dc2` |
| 4 | 243.0 µs | 102.9 µs | `3a3b68fae438ec43` |
| 8 | 471.0 µs | 186.9 µs | `c305a0fb84beeee3` |
| 64 | 4189.2 µs | 1466.6 µs | `a4c663d9b4d56cf0` |
| 256 | 17042.2 µs | 5907.4 µs | `c1da4a731d2495e0` |

Identical hashes at every width — the new path is bitwise the reference kernels, not merely "close", including at
prompt-chunk widths where the old kernel is 2.89x slower.  T=1 is neutral (94.0 vs 92.4 µs, within run noise; it
is bandwidth-bound either way).

### Knobs tried that did NOT help (so nobody repeats them)

- `VDR_Q8_0` 2 -> 8 (one call covering a whole 32-value block): slower everywhere — T=8 222.8 vs 180.6 µs.
- `RD=8` or `RG=8` (coarser row blocking): monotonically worse (T=8 up to 343 µs).
- `LX=0` (no activation staging): much worse, T=8 322.5 vs 180.8 µs.
- `__launch_bounds__(256, 2)` (2 WG/CU): identical, so occupancy is not the limiter.

### Why it stops at 4.34 TFLOPS, and the next kernel

Per 32-value block per (row, token) the kernel issues 8 `dp4a` **plus** 8 two-byte-aligned weight loads
(`get_int_b2`: a Q8_0 block is 34 bytes, so its code bytes are never 16-byte aligned), 8 LDS reads of the
activation words, one scale fma and the loop bookkeeping — roughly 5 instructions per dot. A single dependent
`dp4a` chain alone reaches 9.7 TOPS on this card (measured, `bench/gfx906-dot-tops.hip`), so the dot itself is
not the wall: the *surrounding* work is.

The kernel that fixes it, in this order of leverage:

1. **Stage a tile of weight rows in LDS, decoded and 32-byte aligned** (`w[j]` padded to 8 aligned dwords, one
   scale float beside it) — this removes the `b2` unaligned loads entirely and lets each weight word serve
   every token in the window (and every row the tile holds).
2. **Reuse each activation word across 2+ output rows** (2 rows per lane), halving the LDS reads per dot.
3. 2 rows x T tokens accumulators per lane (16 at T=8), 2 WG/CU.

This is the design `i8_expert.cuh` already uses for the prompt path (tile of 64 weight rows, sub-block decoded
once per tile into int8 in shared memory, dp4a), gated on 32..64 entries per expert — too wide for a verify
window. The work is to add a narrow-entries tile for T=2..8 and Q8_0, not to invent a new structure.

Predicted effect, to be measured: expert GEMM 4.34 -> 10-15 TFLOPS at T>=8, i.e. ~2-3x on the expert call that
prefill spends most of its time in (2-card Qwen4 prefill was 234 -> ~450-600 tok/s, and more on 4 cards with
the experts resident).

## 5b. END-TO-END RESULT (measured after a host reboot): flat, and why

Qwen4-35B-A3B Q8_0, 2 and 3 cards, KV=fp16, the two gfx906 attention switches off, MTP draft,
`PREFILL=512`, `--resident-budget-gib 70`, one engine binary, only `STRATA_EXPERT_V2K` differing:

| cards | resident | arm | prefill | decode (short prompts) |
| --- | --- | --- | --- | --- |
| 2 | 92% | reference | 590.7 tok/s | 70.1 / 73.0 / 71.3 tok/s |
| 2 | 92% | new kernels | 586.8 tok/s | 72.2 / 73.0 / 73.3 tok/s |
| 3 | 99% | reference | 608.4 tok/s | 67.0 / 67.7 / 66.2 tok/s |
| 3 | 99% | new kernels | 606.4 tok/s | 68.3 / 65.8 / 67.1 tok/s |

**Prefill and decode are unchanged (within noise) despite the expert call being 2.4-2.9x faster in isolation.**
That is not a contradiction, and the profile of the same runs says why:

- With the experts resident, **prefill runs the prompt-path kernels** (`moe_fused_iq.cu`, the log line
  "prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels"), and **decode runs the resident hit
  path** ("VRAM hits" in the verify profile). `native_expert_grouped` - the call this patch accelerates - is
  the **non-resident / CPU-miss** path, which a 92-99% resident run barely takes (the same runs report
  "0 blob reads from the file" during requests).
- So the patch is real but sits on the path these configurations do not use. It should matter exactly where
  the tier is small: 1 GPU + RAM (the low-residency configuration), and any run with a cache that does not
  hold most pairs. That A/B is prepared but the start is a lottery on this host (see §5c).

Two further facts from the same runs, both worth having:

- **The configuration matters more than the kernel did.** The handoff's 2-card prefill of 233.8 tok/s was
  with a complement too small for the lend region, so every prompt chunk re-read experts from the SSD
  ("0 of their experts fit in RAM" warning). With `PREFILL=512` and `--resident-budget-gib 70` the same
  2 cards read prompts at **590.7 tok/s** - 2.5x the handoff number, from configuration alone. 3 cards: 608.4.
- **The 4-stage split does not start** (2 and 3 cards do): it hangs in the prompt-path init with 7
  `strata-stage` threads asleep and one thread spinning, before the GEMM warm-up lines. Reproduced with
  `STRATA_EXPERT_V2K=0`, with `--resident-budget-gib 0/30/70`, and on the **base image with zero patches**
  before the reboot. Not this fork's kernel work; a real 4-card start bug to chase.

## 6. The work, in order (with the files)

1. **Structure, not instructions, first.** Take `native_w11_kernel` (moe_fused_iq.cu) — fused gate/up pair,
   LDS double-buffered weights, K-staged per-16 scales, SwiGLU in registers — and give it a gfx906 body whose
   fragment dot is `v_dot4_i32_i8` (4 lanes cooperate per 16-k step instead of WMMA's single op). That is the
   exact-function port the missing macro (`STRATA_NAT_WMMA = 0`) forces.
2. **dot8 for plain 4-bit expert types** (`sdot8` is unused in the tree): Q4_K/Q4_0/Q4_1 layers would halve
   their dot count. Measure on `native_expert_bench` with a Q4 pack; the bench already reports bitwise
   equality against the reference modes.
3. **The T≥2 grouped kernel** (`native_expert_grouped`, iq_kernels.cu) — the regression measured in §3.
   Raise ILP (several accumulators per lane) and rows per block before touching anything else.
4. **Then** autotune tile/block/unroll under the §4 budgets, as the brief suggests.

## 7. How to validate (protocol that already exists)

- `native_expert_bench <shard1.gguf> <layers> <groups> <tokens/group> <ref mode> <mode> [iters]` — prints
  µs, GB/s and **bitwise** equality per layer; the mode/mode A/B is exactly what a new kernel needs.
- `q8_gemv_bench` — dense GEMV shapes at T=1 (measured: 63–80% of peak, i.e. fine — the dense side is not
  the problem).
- `bench/gfx906-dot-tops.hip` — the arithmetic ceiling a new kernel should be judged against (this file).
- Acceptance for any change: bitwise-equal output, ≥2× the current GB/s at T=4, no T=1 regression, and the
  container rules (`verify-container-files.sh`, opt-in switch, measured win before a default changes).

## 8. What this does NOT fix

- Decode's 0.60–0.64 ms/layer window (`bench-results/2026-12-09-gfx906-roundtrip/`) is a serial chain of
  ~20 small kernels per layer at 94.5% of the window; a faster expert GEMM narrows only its ~0.09 ms share
  unless the chain is fused too. Prefill is where the expert kernel's 28× gap is worth real tokens.
- Capacity, not kernels, decides the Strix-Halo comparison for a model that does not fit: the laptop holds
  Qwen4-35B Q8_0 in 128 GB unified memory and reads it once per chunk; a 2-card MI60 run streams it over PCIe.
  Four cards with the corrected q4_lite defaults is the configuration to compare — and it has never been
  measured (the only 4-card run used int8 KV and the gfx906 attention switches on, which cost ~3.5× prefill,
  and 100% residency leaves zero lendable slots for the prompt path, which is where that start stalls).
