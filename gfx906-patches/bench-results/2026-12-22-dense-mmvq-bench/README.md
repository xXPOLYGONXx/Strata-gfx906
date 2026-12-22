# gfx906, 2026-12-22 — the dense Q8_0 GEMV bench on qwen4's shapes: where the multi-column kernel loses, and why SPEC=4 won

The trace pass (`../2026-12-22-qwen4-trace/`) said the decode window runs 12.2x above the bandwidth
floor and the dense projection chain is half the window. This is the bench that aimed at it: the
tree's own `q8_gemv_bench` (engine/CMakeLists.txt, unconditional target) rebuilt with **qwen4's real
shapes** (read from the trunk GGUF: H=2048, GDN qkv 2048->8192, gate 2048->4096, ssm_out 4096->2048,
QSA q 2048->8192, k/v 2048->512, output 4096->2048, HC down/up 8192<->256, shared 2048<->512, router
2048->256, head 2048->248320), Q8_0, 16 weight copies to miss the LLC, `--cols 1..8`, on one MI50.
The binary is kept at `~/strata-bench/perf-2026-12-21/tools/q8_gemv_bench` (the shape edit is a
two-line table swap in `engine/src/kernels/q8_gemv_bench.cpp`; rebuild target `q8_gemv_bench`).

## The efficiency curve (% of the 772 GB/s measured peak)

| shape | c=1 | c=2 | c=3 | c=4 | c=5 | c=6 | c=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN q 2048->8192 (17.8 MB) | 76 | 68 | 54 | 50 | 37 | 36 | 28 |
| QSA q 2048->8192 (17.8 MB) | 72 | 68 | 53 | 50 | 37 | 36 | 28 |
| GDN gate 2048->4096 (8.9 MB) | 58 | 53 | 47 | 45 | 32 | 30 | 26 |
| ssm_out / QSA out 4096->2048 (8.9 MB) | 23 | 25 | 25 | **43** | 30 | 28 | 24 |
| shared down 512->2048 (1.1 MB) | **3** | **3** | **3** | **21** | 12 | 14 | 11 |
| QSA k/v 2048->512 (1.1 MB) | 21 | 23 | 21 | 16 | 11-14 | 13 | 11 |
| HC down 8192->256 / up 256->8192 | 24 / 23 | 21 / 22 | 22 / 19 | 22 / 18 | 16 / 13 | 15 / 11 | 12 / 8 |
| router 2048->256 | 12 | 12 | 11 | 10 | — | — | — |
| head 2048->248320 (540 MB) | 91 | 72 | 59 | 50 | — | — | — |

Three readings:

1. **The multi-column kernel decays with the column count**: 73% at one column, 50% at four, 28% at
   eight — the kernel is weight-stationary already (`native_mmvq_multi_kernel` loads each weight block
   once per (row, block) and applies it per column), so the decay is the per-column work: NCOLS x
   (activation load + dp4a + scale FMA) against one weight stream, with the `tmp[NCOLS][ROWS]`
   accumulators and the `partial[NW-1][NCOLS][ROWS][WARP]` LDS reduction growing with NCOLS. It is
   issue/occupancy-bound beyond ~4 columns, not bandwidth-bound.
2. **Non-monotonic cliffs at NCOLS=4** (ssm_out 25->43%, shared down 3->21%): the NCOLS=2/3 and
   NCOLS=4 instantiations of the same template land on different occupancy/issue behaviour. The
   shared-down 512->2048 case at NCOLS 2-3 (**3% of peak — 45-50 us for 1.1 MB**) is the single
   worst kernel in the window; at SPEC=4 windows (NCOLS>=4) it mostly stops being hit.
3. **Small shapes are latency-bound everywhere** (10-24%): k/v, HC, router are 0.5-2.2 MB against a
   6-16 us floor — per-launch overhead, not bandwidth. Fusing them (HC down+up+norm, k+v+router) is
   the lever there, worth ~1-2 ms/window across the small families.

## Why this matters for the production number

The window's GEMV calls carry NCOLS = T (the verify window's token count; `split_` is opt-in, so
G=1 and the full T rides one call). SPEC=3 windows average T=2.8 — spread over the 54%/25%/3% rows of
the curve. SPEC=4 windows land on the NCOLS>=4 rows (50%/43%/21%). **The measured production win of
the SPEC=4 default (+3-7%, `../2026-12-22-qwen4-trace/`) is this curve**: more tokens per window on
the better half of the kernel's dispatch. SPEC=6 measured worse (71.1) — past ~4 the decay (36%) and
the drafter's cost outweigh the amortization.

## Knobs tested against the curve (all negative or excluded on gfx906)

| knob | result |
| --- | --- |
| `STRATA_NO_MMVQ_ROWS2=1` (ROWS=1, fewer accumulators) | worse or equal at every NCOLS (qkv c=2: 59 vs 68%; c=4: 45 vs 50%) — the decay is not accumulator count |
| `STRATA_B6_MMVQ_ROWS` (the b6 kernel) | declined for Q8_0 off RDNA2/3 and RDNA4 (`b6_launch` gates on `rdna23_active() || r9700_q4_active()`) |
| `native_mmvq_il` (interleaved ILP path) | CUDA-only; a gfx906 stub falls back to `native_mmvq`; it also does not cover Q8_0 (types 23/12/13/14/11 only) |
| the r97 wide/LDS dense paths | `#if !defined(STRATA_HIP_GFX906)` — excluded here |

## The fix this points at (scoped, not done)

A column-parallel or LDS-staged multi-column Q8_0 kernel for gfx906 — the shape of the r97-wide path
(`launch_multi_r97_wide_n`, RDNA4-only today): stage the weight block once, let warp groups own column
subsets, keep the FMA order (the r97 comment promises its hoist is "100.000000% bitwise identical").
Target from this table: hold ~65% at NCOLS 4-8 instead of 50->28%, i.e. ~1.5-2 ms/window back on the
qwen4 decode (the dense chain's share), bitwise-checkable per product like 0006's. The fused small
families (HC, k/v+router) are a second, smaller target. Both are kernel projects with the bench above
as the scoreboard; nothing here shipped except the SPEC=4 default, which this curve explains.