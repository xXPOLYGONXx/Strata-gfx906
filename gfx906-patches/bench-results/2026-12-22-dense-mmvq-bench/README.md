# gfx906, 2026-12-22 — the dense Q8_0 GEMV bench on qwen4's shapes: the wave kernel's 1/N decay, and the R=2 row-blocking fix (shipped, +7.3% decode)

The trace pass (`../2026-12-22-qwen4-trace/`) said the decode window runs 12.2x above the bandwidth
floor and the dense projection chain is half the window. This is the bench that aimed at it: the tree's own
`q8_gemv_bench` (engine/CMakeLists.txt, unconditional target) rebuilt with **qwen4's real shapes** (read from
the trunk GGUF: H=2048, GDN qkv 2048->8192, gate 2048->4096, ssm_out 4096->2048, QSA q 2048->8192, k/v
2048->512, output 4096->2048, HC down/up 8192<->256, shared 2048<->512, router 2048->256, head 2048->248320),
Q8_0, 16 weight copies to miss the LLC, on one MI50.

**Which kernel this measured** (worth stating, because the dispatch has layers): on a gfx906 build every
Q8_0 GEMV reaches `native_mmvq` -> `native_q8_0_mmvq` -> `small_mmvq`, whose `STRATA_WAVE_MMVQ` macro routes
into `wave_launch` -> **`native_mmvq_wave_kernel`** (wave64-native, one row per wave, R=1) and returns.
The 32-lane-logical `native_mmvq_multi_kernel` and the RDNA4-only r97 wide/LDS kernels sit *behind* that
route and never run for Q8_0 here (the r97 path was force-enabled and bench-tested anyway: no gain, and it
is unreachable — see "Dead ends" below). So the table below is the **production kernel's** curve.

## The production curve (% of the 772 GB/s measured peak), wave kernel R=1

| shape | c=1 | c=2 | c=3 | c=4 | c=5 | c=6 | c=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN q 2048->8192 (17.8 MB) | 76 | 68 | 55 | 50 | 37 | 35 | 27 |
| QSA q 2048->8192 (17.8 MB) | 72 | 67 | 57 | 50 | 37 | 35 | 27 |
| GDN gate 2048->4096 (8.9 MB) | 58 | 56 | 46 | 45 | 33 | 33 | 26 |
| ssm_out / QSA out 4096->2048 (8.9 MB) | 23 | **25** | **25** | 43 | 32 | 32 | 24 |
| shared down 512->2048 (1.1 MB) | — | **3** | **3** | 20 | 16 | 16 | 12 |
| QSA k / shared gate-up 2048->512 (1.1 MB) | 21 / 23 | 23 | 20 | 16 | 13 | 13 | 12 |
| HC down 8192->256 (2.2 MB) | 24 | 21 | 22 | 21 | 17 | 17 | 14 |
| HC up 256->8192 (2.2 MB) | 23 | 22 | 19 | 15 | 13 | 13 | 9 |
| router 2048->256 (0.6 MB) | 12 | 13 | 11 | 10 | — | — | 7 |
| head 2048->248320 (540 MB) | 91 | 72 | 59 | 50 | 36 | 36 | 28 |

(c=1 is the single-row kernel `native_small_mmvq_kernel`, not the wave kernel; the rest is the wave kernel.)

Three readings:

1. **The wave kernel decays with the column count**: 68-76% at two columns for the big shapes, 50% at four,
   27-28% at eight. It is already weight-stationary (`F::load` once per (row, block), then one `F::apply` per
   column), so the decay is the per-column issue work — NCOLS x (x-block load + dp4a + scale conversion +
   accumulate) against one weight stream — plus the NCOLS x 6-shuffle 64-lane butterfly epilogue.
2. **Non-monotonic cliffs**: ssm_out/QSA-out run at 25% for c=2-3 (45.8 us for 8.9 MB!) and 43% at c=4;
   shared-down runs at **3%** (45-46 us for 1.1 MB) at c=2-3. Different template instantiations land on
   different occupancy/issue behaviour — the kernel's performance is not smooth in NCOLS.
3. **Small shapes are latency-bound everywhere** (7-24%): k/v, HC, router are 0.6-2.2 MB against a 6-16 us
   floor — per-launch overhead, not bandwidth.

## The fix: 2 rows per wave, shape- and T-gated (patch `0011-gfx906-wave-rows2.patch`, default on)

`wave_launch_n` hardcodes R=1 (one row per wave, `blocks = n_out/4`). The kernel template already accepts R:
with **R=2** each wave owns two rows, the per-column x-block loads CSE across the two rows (the `x + j*x_stride
+ kby` pointer does not depend on the row), and the block count halves. The same template also takes R=4 —
measured, and worse everywhere (grid too small, `tmp[NCOLS][4]` register pressure).

Measured on the same bench (Q8_0, 16 copies, % of peak):

| shape | c=2 | c=3 | c=4 | c=6 | c=8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GDN/QSA q 2048->8192 | 68 -> 51-61 (loses, gated out) | 55 -> **72** | 50 -> **60** | 35 -> **45** | 27 -> **32** |
| GDN gate 2048->4096 | 56 -> 23-24 (loses, gated out) | 46 -> **61** | 45 -> **51** | 33 -> **38** | 26 -> **29** |
| ssm_out / QSA out 4096->2048 | 25 -> **46-64** | 25 -> **51-55** | 43 -> **49** | 32 -> **37** | 24 -> **31** |
| shared down 512->2048 | 3 -> **21-23** | 3 -> **19-21** | 20 -> 18 (loses, gated out) | 16 -> 11 (loses) | 12 -> 10 (loses) |
| head 2048->248320 | 72 -> **80** | 59 -> **73** | 50 -> **64** | 36 -> **48** | 28 -> **35** |
| k/v, HC down/up, router, shared gate-up | all lose or wash — gated out | | | | |

The gate (`wave_launch_n`, `STRATA_WAVE_ROWS2`, default on) takes exactly the winning cells:

- `n_in >= 2048 && n_out >= 4096 && T >= 3` — qkv / QSA q / gate / head (T=2 of this family loses);
- `n_in >= 4096 && n_out >= 2048` — ssm_out / QSA out at every T (the big winners; their cliffs vanish);
- `n_in <= 512 && 2048 <= n_out <= 4096 && T <= 3` — shared-down's 3% cliff (T>=4 loses; HC-up 256->8192
  is excluded by the n_out bound — it loses 2.4x at T=2).

`STRATA_WAVE_ROWS2=0` restores R=1 everywhere. **Bitwise identical**: each row's kbx order, lane mapping and
butterfly reduction are unchanged; only the block->row assignment moves. Verified: identical greedy outputs
(3 prompts x 128 tokens, temperature 0) with the gate on vs off, and the shipped clean-tree binary reproduces
the same text.

## Production A/B (qwen4 Q8, 2x MI50, 5x512-token within-instance medians)

Same binary both arms (`strata-q4lite` rebuilt from the patched tree), gate switched by env, instances
alternated to fight the host's bimodality (clocks unpinned — `sudo gfx906-patches/gpu-performance-mode.sh
--set` needs root):

| round | R=2 gate on | R=1 (off) |
| --- | ---: | ---: |
| 1 | 78.1 | 73.0 |
| 2 | 87.4 | 72.8 |
| 3 | 74.8 | 72.8 |
| **median** | **78.1** | **72.8** |

**+5.3 tok/s (+7.3%)**, 3/3 rounds on>off; even the worst on-round (74.8) beats the best off-round (73.0).
The off arm is stable to ±0.2 (the gate is consistently off); the on arm is bimodal (74.8-87.4 — fast/slow
instances, as ever). Against the previous shipped default (SPEC=4, 71.6/72.1/72.1) this is **+8%**.

## Dead ends (measured, closed)

| path | result |
| --- | --- |
| r97 wide/LDS dense kernels on gfx906 (force-enabled the RDNA4 code path) | compiles and runs on gfx906, **but never dispatches for Q8_0** — `small_mmvq`'s wave route returns first; forced through `launch_multi` it measured identical to stock. The decay is not fixed by its unpack-hoist pattern. |
| `native_mmvq_multi_kernel` via `STRATA_MMVQ_WAVE=0` | slightly worse than the wave kernel at c=8 (24 vs 27% on qkv); its own `STRATA_NO_MMVQ_ROWS2=1` knob is a regression (qkv c=2: 68->59%). |
| b6 kernel (`STRATA_B6_MMVQ_ROWS`) | declined for Q8_0 off RDNA2/3 and RDNA4 (`b6_launch` gates on `rdna23_active() || r9700_q4_active()`). |
| `native_mmvq_il` interleaved path | CUDA-only; the gfx906 stub declines, and it does not cover Q8_0 (types 23/12/13/14/11 only). |
| R=4 rows per wave | worse than R=2 at every shape (grid too small, register pressure). |

## What this leaves

The gated shapes now run 46-72% of peak instead of 25-55%; the remaining small-shape latency floor (k/v, HC,
router at 7-24%) is a fusion target (HC down+up+norm, k+v+router), worth ~1-2 ms/window across the small
families. The ungated T=2 cells of the qkv/gate family (R=2 loses there) and the per-instantiation occupancy
cliffs are template/codegen work — the bench above is the scoreboard for any further attempt. Reproduce:
`q8_gemv_bench` with the shape table above (the edit is a two-line swap in `engine/src/kernels/q8_gemv_bench.cpp`;
`cmake --build /build --target q8_gemv_bench`), `STRATA_WAVE_ROWS2=0/1` to toggle the gate.