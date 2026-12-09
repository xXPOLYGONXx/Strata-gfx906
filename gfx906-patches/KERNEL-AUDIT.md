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
So both rooflines still have room, and the next step is the weight staging (LDS) rather than more constants —
but this is now a kernel that behaves sensibly at every window width instead of collapsing as 1/T.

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
