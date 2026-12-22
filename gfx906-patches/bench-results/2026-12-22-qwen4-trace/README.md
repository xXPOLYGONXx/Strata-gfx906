# gfx906, 2026-12-22 — qwen4 Q8 decode traced: where the window's 40 ms go, and the 12x distance to the bandwidth floor

Subject: **Qwen4-35B-A3B Q8_0**, trunk view (40 layers, H=2048, 256 experts top-8 with FFN 512,
shared expert 512, 32 GDN + 8 QSA layers, hyper-connections x4), 2x MI50, `strata-q4lite`,
image `strata-gfx906:0.2.36-test` (main state). Branch `gfx906-trace`.

Method, after loom-harness's profiling docs (per-kernel dispatch time, family roofline against the
bandwidth it reads, paired within-instance runs, closed doors recorded): the engine's own
`STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 STRATA_SPLIT_TIMING=1` per-kernel window stamps,
the pack's own byte counts for the roofline, and the 5x512-token within-instance median probe for
every A/B. The verify profile serializes the side streams, so its per-family numbers are the
*serialized* attribution — each claim below that matters was re-checked on the production path.

## 1. The window budget (warm, fast instance, 203 windows, avg T 2.80)

```
39.68 ms/window = 2.52 accepted tokens  ->  63.5 tok/s
  verify 34.00 ms  (GPU-reach wait 15.11 + per-layer host 2.51 [CPU experts 4.27 overlap] + stage 0.08)
  draft 3.98 ms | commit/emit 1.50 | adapt wait 0.19
```

Per stage, serialized GPU kernel totals: stage 0 **17.86 ms**, stage 1 **16.04 ms** — 33.9 ms of GPU
for one window, matching the production window (the side streams hide little here; the two stages are
serial anyway).

## 2. The roofline

Bytes one window reads (weights are read once per window, not per token — the T-token verify amortizes
them):

| what | bytes/window | source |
| --- | ---: | --- |
| routed experts (320 blobs x 3.342 MB) | 1.070 GB | the pack's `native_experts.txt` |
| shared experts (40 x 3 x 2048x512 Q8) | 0.131 GB | the pack index |
| dense projections | ~1.31 GB | the engine's own "1440.75 MiB of weights" minus the shared |
| KV reads (2K ctx, 8 QSA layers) | ~0.017 GB | geometry |
| **total** | **~2.51 GB** | |

Floor at this card's measured 772 GB/s: **3.25 ms/window**. Measured: **39.68 ms — 12.2x the floor.**
The serialized kernels move 2.51 GB in 33.9 ms = **74 GB/s, ~10% of peak**. This is the "far from the
hardware ceiling", quantified: it is not host round trips (host ~1.3 ms of the window outside the
overlapped CPU pool), it is not expert residency (21.5 of ~22 expected expert hits per layer-window),
it is not the clocks (1725 MHz held during the fast instances) — it is **many small dependent kernels,
each at a small fraction of streaming bandwidth**.

## 3. Per-family attribution (ms/window, both stages, serialized; effective GB/s)

| family | ms/window | share | bytes | GB/s | % of 772 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense projection chain (q8+qkv, z, rec, conv, ab, out-proj, q, rope) | ~17 | ~50% | ~1.31 GB | ~77 | **10%** |
| hyper-connections (hc0/hc1 norm/down/up) | ~4.0 | 12% | — | — | hidden in production (see 4) |
| expert VRAM reads | ~3.9 | 12% | 1.07 GB | ~275 | 36% |
| shared experts | ~2.7 | 8% | 0.131 GB | ~48 | **6%** |
| router (proj+topk) | ~1.6 | 5% | — | — | — |
| head (stage 1) | ~1.3 | 4% | 0.535 GB | ~410 | 53% |
| waits / PCIe / host staging / combine | ~4 | 12% | — | — | — |

The dense chain is the wall: half the window at a tenth of the bandwidth. Standalone, the same GEMV
shapes stream at 63-80% of peak (`q8_gemv_bench`, the roundtrip audit) — the loss is the window's
structure (per-layer dependent chain, doorbells, small-T rows), not the GEMV kernel.

## 4. Knobs tried, on the production path (5x512-token probes, within-instance medians)

| config | median tg | verdict |
| --- | ---: | --- |
| default (SPEC 3, staged hc) | 66-73 | instance-dependent; the host is bimodal (DPM ramps on some instances, not others) |
| **SPEC=4** | **71.6 / 72.1 / 72.1** | best; never below 71.6; +3-7% over the default's median |
| SPEC=2 / SPEC=6 | 65.1 / 71.1 | no |
| MTP draft (built from the model's blk.40, 83% acceptance) | 66.3 / 66.9 | **closed door**: the drafter's cost outweighs the acceptance; the earlier 76 tok/s reading was a fast-instance artifact |
| STRATA_HC_SPLIT=0 (plain hc read) | 69.8 vs 71.5 staged | **closed door**: the serialized profile's 4 ms hc cost is hidden by the side streams in production — the roundtrip audit's observer-effect lesson, confirmed on qwen4 |

## 5. What a fix has to attack (ranked, unclaimed)

1. **The dense chain's structure** (~17 ms at 10% of peak): row-blocked/ILP treatment for this
   geometry — the same move that took the expert kernels 2.4-2.6x at T>=4 (patch 0006) and that
   KERNEL-PLAN.md scopes as the main open project. Days of kernel work, measure-first.
2. **T amortization**: the window floor divides by T. SPEC=4 is the cheap end of this (+3-7%); a
   better drafter is the expensive end, and MTP is not it (closed door above).
3. **Expert reads at 36% and shared experts at 6%**: worth ~3 ms combined if brought to the
   standalone bench's 590 GB/s; kernel work after (1).

Everything here is inside `~/strata-bench/perf-2026-12-21/trace2/` (profiled run, warm-split) and the
engine log's `strata decode timing` / `strata decode GPU stages` lines, reproduced with:

```sh
STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 STRATA_SPLIT_TIMING=1 \
  IMAGE=strata-gfx906:0.2.36-test DATA_DIR=~/strata-bench/qwen4 \
  bash ~/strata-bench/perf-2026-12-21/tools/bench-driver.sh qwen4 <outdir>
```