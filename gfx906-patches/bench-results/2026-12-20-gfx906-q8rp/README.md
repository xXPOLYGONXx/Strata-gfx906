# 2026-12-20 (round 2) — closing the prefill gap on Q8_0: the Q8_0 experts through the repacked GEMM

Follow-up to `2026-12-20-gfx906-mi50perf-graft/` on the same host (4x MI50 32 GB, Qwen3.8-Flash-Next
Q8_0, MTP `--spec 3`, int8 KV, layer split auto). The first round ported the platinum graft and
found no gain — because on Q8_0 the graft's expert path (its one big lever) never fired: the Q8_0
experts ran llama.cpp's plain MMQ, and `rp::supported()` covered only the IQ formats. This round
extends the repacked GEMM to the Q8_0 experts and tunes the chunk.

## The change

`src/prefill/rp_moe.cu` / `rp_moe.hpp` (added-source-files) + two call sites in `prefill.cpp`
(patch 0010):

- `rp::supported()` covers **Q8_0** (cols a multiple of 128, rows a multiple of 64 — Flash-Next's
  gate/up [1280, 2560] and down [2560, 640] both fit), so a Q8_0 layer's products take the repacked
  GEMM under the existing `STRATA_PF_RP=1` (the engine already defaults it on for gfx906).
- New `gather_group_q8_0_kernel`: the group gather writes each expert's GGUF Q8_0 blocks (2 B f16
  d + 32 B qs) straight into the repacked layout (the same stores as the dense path's
  `repack_q8_0_kernel`) — one launch for a group's gate, up and down, no extra pass.
- `rp::gather_group()` gained the down type (the few-rows call site too); the GEMM side needed
  nothing — `Context::run` already dispatched Q8_0 (the dense path used it).

**Correctness:** `STRATA_PF_RP_CHECK=1` (the engine's own rp-vs-MMQ bitwise comparison, per
product) over a full serve session: **12,000 products compared, 0 differ** — the Q8_0 repacked
product is the MMQ q8_0 product's, bitwise, as the dense path's already was.

## The numbers (Q8_0, medians of three nonce-bearing runs; 8K = 7764-token prompts, `CONTEXT=16384`)

| config | prefill 8K | prefill ~1.9K | decode |
| --- | --- | --- | --- |
| `main` (no graft) | 720 | 549 | ~49 |
| graft ported, defaults (`0.2.15-mi50perf`) | 779 | 530 | ~49 |
| + Q8_0 experts repacked, chunk 512 (`0.2.15-mi50q8`) | 1002 | — | 49 |
| **+ `PREFILL=1024` (the recommended config)** | **1205** | **617** | **49** |

- The repacked GEMM is worth **+29% over the plain-MMQ expert path** at 8K (1002 vs 779) — the
  first measured win of the rp stack on this host's models.
- `PREFILL=1024` is worth another **+20%** (1205 vs 1002); 2048 is worse (1140). The run-config
  default stays 512 (Qwen4-35B is tuned at 256 on other hosts); set `PREFILL=1024` for
  Flash-Next. **Net vs unmodified `main`: +67% prefill at 8K, +12% at ~1.9K, decode unchanged.**
- Component shares measured the same day (the ranking that picked this work): experts off the MMQ
  path (FP16 dequant instead) = **216 t/s** (the expert product is a 3.6x lever); dense off
  (`STRATA_DENSE_MMQ=0 STRATA_DENSE_RP=0`) = 647 (dense rp/MMQ is +20%).
- `STRATA_GFX906_ATTN_QUERY_SWIZZLE=1 STRATA_GFX906_ATTN_REDUCE12=1` (platinum's production
  knobs) on top of the recommended config: **no gain** (1098 vs 1205, decode 47.8 vs 49.3) —
  left off.
- Decode is unmoved by everything above (~49 t/s): it is bandwidth-bound (the repo's own
  microbenchmark: 76% of HBM peak) and these changes are prefill-side.

## What this says about the remaining gap

At 1205 t/s the 8K prefill is ~10 TFLOP/s of useful arithmetic ≈ 18% of the 4-card FP32 peak —
the same efficiency platinum's UD-IQ4_XS number (1290–1305) implies. The realistic tuned ceiling
estimated for this workload class (~2,000–3,000 t/s) still has headroom, in the dequant/gather/
quantize instructions the repack removed only partially and in the attention/GDN layers; the
quantize+gather fuse and the resident-sort experiments were not pursued this round.

## Reproduce

```sh
gfx906-patches/build-image.sh                      # the branch's tree; -> strata-gfx906:0.2.15
# serve the Q8_0 set on 4 cards with PREFILL=1024 CONTEXT=16384 (or 8192 for the 1.9K shape),
# MTP on; correctness: STRATA_PF_RP_CHECK=1 and read "rp check: N products compared, 0 differ"
```