# gfx906, 2026-12-22 — production per-kernel breadcrumbs: where the decode window's 31 ms of GPU time goes, and that the gaps are not the problem

The trace pass said "12.2x above the floor"; the dense bench said "the wave kernel decays 1/N with T";
this is the third leg: **per-kernel-family, per-stage, per-request production attribution** with the
R2-gated build (`STRATA_VERIFY_PROFILE=1`, one 384-token greedy request, layer split K=20, 2x MI50,
engine's own spec-3 default, a slow instance — 36.54 ms/window, avg T 2.49, 2.05 tokens/window).
The numbers are the engine's own GPU stamps, summed per window; they land in `logs/strata.log` at
request end (`profile_by_t_report`, verify.cpp).

## The window's shape

```
36.54 ms/window = verify 31.18 + commit/emit 1.57 + draft 3.63 + adapt wait 0.16
verify 31.18  ~=  GPU stage totals: stage 0 (layers 0-19, GPU0) 15.52 + stage 1 (layers 20-39, GPU1) 15.47
```

Two facts settle the "is it dispatch stalls?" question:

1. **The `(gap)` family — the engine's own inter-kernel stall counter — is 0.02 ms (stage 0) and
   0.01 ms (stage 1) per window.** The GPU stream is not stalling between kernels. The window is
   ~85% genuine GPU kernel time; host overhead (per-layer host 0.65, commit/emit 1.57, draft 3.63)
   is the remainder. There is no graph-launch-gap problem to chase.
2. **The two stages are sequential** (window N's stage 1 needs stage 0's output; the draft for window
   N+1 needs the commit; "adaptive overlap: off" on a layer split). Each GPU is busy ~15.5 ms of
   every ~31 ms window — the other card idles its half. That is structural (layer dependency + the
   spec-decode token dependency), not a knob.

## Where stage 0's 15.5 ms goes (ms/window, all 20 layers of the stage)

| family | ms | bytes | GB/s | reading |
| --- | ---: | ---: | ---: | --- |
| VRAM hits (expert reads) | 1.70 | ~536 MB | ~315 | near the grouped kernel's standalone 316 — fine |
| q8+qkv/q-idx gemv | 1.13 | ~356 MB | ~315 | near standalone c=2-3 (427-554) — R2 working in-window |
| **hc0/hc1 norm+down+up (6 kernels)** | **3.44** | ~178 MB | **~52** | **latency-bound: the worst family in the window** |
| shared+quant | 0.81 | ~67 MB | ~83 | small GEMVs + quantize |
| router (proj+topk) | 0.83 | ~11 MB | ~13 | pure latency |
| out-proj / z / rec / ab (GDN state) | 1.45 | — | — | mixed small kernels |
| waits (waitA/B/CPU) + PCIe + copy+combine | 1.10 | — | — | expert-residency machinery |
| QSA layers' share (q, attention, k/v, out) | ~2.5 | — | — | attention 0.58, q 0.59 dominate |
| (gap) | 0.02 | — | — | **nothing** |

Stage 1 mirrors it (VRAM hits 2.80, head 1.20 at ~450 GB/s post-R2, router 1.09, hc 2.45).

## The target this leaves

The big GEMVs and the expert reads now run at ~315 GB/s in-window (41% of peak, near their standalone
ceiling for these shapes). **The latency-bound small families — HC (6 kernels/layer at ~52 GB/s),
router (~13 GB/s), shared+quant (~83 GB/s) — are ~5-6 ms of every 15.5 ms stage (~35%).** They are
launch/occupancy-bound (router 2048->256 = 64 blocks on 36 CUs; HC up 256->8192 similar), exactly the
"small shapes" row of the dense bench. The fixes, in order of leverage:

1. ~~**Fuse the HC chain**~~ — **scoped and closed**: the HC read is `fused_gr.cu` (11k lines), already
   fused and tuned (gr_norm_fast/gr_up_fast with STRATA_GR_FAST latency hiding, gr_norm_multi/
   gr_down_multi step-split with a bitwise-identical reduction order, a cp.async staged-read path
   bit-checked against the plain read at load). The "~52 GB/s" is a fused norm+projection+combine
   kernel's cost, not a raw small GEMV's; there is no obvious fusion left that upstream has not done.
2. **Fuse k/v + router** and the QSA small kernels: ~1 ms/stage — the router's topk could join its
   projection's epilogue (256 outputs fit one block's LDS); ~0.5 ms/stage, moderate bitwise risk.
3. **Split-K for the small-n_out GEMVs** (router, HC down) to raise block count — needs a reduction
   pass; bitwise-checkable.

None of these are knobs; they are kernel work with the dense bench + this profile as the scoreboard.
The draft's 3.63 ms: the suffix A/B (below) shows the suffix drafter earns its cost; the df2/MTP
internals are the engine's adaptive bandit's choice and were left alone.

## Side experiments recorded (closed doors)

| experiment | result |
| --- | --- |
| `--suffix-draft 0` vs default (2 alternating rounds) | **worse**: tg 61.6/58.0 vs 63.4/68.3; tokens/window 1.99 vs 2.05 (the suffix's drafts are accepted more often than the MTP-only fallback's). Keep it on. |
| expert kernel RG/RD sweep on qwen4's shape (G=8, T=4) | defaults (RG=4, RD=2) already optimal: 316/158 GB/s; RD=1/4 and RG=8 worse. The 158 GB/s down-phase is structural (n_ff=512, short K). |
| r97 wide/LDS kernels on gfx906 | compile and run, but never dispatch for Q8_0 (the wave route returns first); forced through `launch_multi`, no gain. Closed. |

Reproduce the profile: `STRATA_VERIFY_PROFILE=1` + one greedy request; read `logs/strata.log`'s
"decode GPU stages" lines. The per-T report (`profile_by_t_report`) splits every family by window
width T — the raw material for any further kernel work.