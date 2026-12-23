# Prefill (PP) investigation — Qwen4-35B-A3B (gfx906)

Date: 2026-12-23. Branch: gfx906-pipeline-perf.

The decode side has shipped gains (R2 row blocking +7.3%, pipeline windows +24%); the question
here is whether there is a matching prefill / prompt-processing (PP) win.  PP was measured, then
the two levers that could move it were tried.  Neither did.  The working tree is left clean; this
note is the record.

## How PP is measured

`prompt_per_second` from each response's own `timings` (the server logs it per request), median
of several runs.  Two traps, both hit and fixed:

1. **Prefix caching.**  The server keeps conversation checkpoints between requests
   (`--prompt-cache`, default 6).  Re-sending the *same* prompt turns later runs into cache hits
   that report `prompt_n=4` — not a real prefill.  Every request here carries a fresh nonce,
   forcing `cache_n=0` / `prompt_n~8374` (full re-process); confirmed because the model's answer
   tracks the nonce and `cache_n` reads 0.
2. **Host clock bimodality.**  The GPUs idle at ~930 MHz and boost to ~1606; the clocks cannot be
   pinned (no root — `sudo` wants a password).  The same config swings ~2x run to run (474-1424
   tok/s on an 8374-token prompt).  Absolute PP is only meaningful as an interleaved A/B, never
   as a single number.

Baseline (8374-token prompt, good clock window): **~1280 tok/s**, bimodal 474-1424.

## Lever 1 — prefill chunk size: no effect

`--prefill` (default 1024; the engine steps a chunk down 6144..512 when a stage's prompt buffers
do not fit).  Interleaved A/B, 3 rounds, median of 3 fresh-nonce 8K prompts each:

| PREFILL | round 1 | round 2 | round 3 | median |
|---|---|---|---|---|
| 1024 | 1058.7 | 786.1 | 474.0 | **786** |
| 8192 | 607.0  | 781.6 | 1042.1 | **782** |

Identical — round 3 even inverts the order.  The 1024 default stands; chunking is not a lever.

## Lever 2 — the rp repacked-GEMM graft: built, correct, but no PP gain

The 0010 graft (llama.cpp MMQ prompt kernels + the rp repacked-GEMM expert path) is the big PP
lever on Flash-Next (+22%).  It was *not* engaged for q4_lite for two reasons, both fixable:

1. the q4_lite engine was built `-DSTRATA_MMQ=OFF` (the graft's expert routing "carries the
   Flash-Next geometry's shapes");
2. the rp dispatch in `prefill.cpp` hardcoded Flash-Next's expert widths — `1280`/`640` — while
   the patch's own sizing code right beside it already used the compile-time `kFF2`/`kFF`
   (`kCompiledGeometry.n_ff`: 512 for q4_lite, 640 for Flash-Next).

So the port was: `1280/640` -> `kFF2/kFF` in the dispatch (a numerical no-op for Flash-Next,
where `kFF2==1280, kFF==640`) plus `-DSTRATA_MMQ=ON` for q4_lite.  Built as `:0.2.36-rp`.

Correctness held: the text gate is coherent (Paris / a GPU explanation / primary colours /
17x23=391), and `rp::supported()` documents the Q8_0 rp product as "the MMQ q8_0 one's, bitwise".
rp was genuinely engaged — an `STRATA_PF_RP_CHECK=1` run dropped to 202 tok/s, the per-group MMQ
comparison overhead, which only runs when `rp_main` is true.

Performance did **not** follow.  Interleaved image A/B (native `:0.2.36-pipe` vs rp
`:0.2.36-rp`), 3 rounds, median of 5 fresh-nonce 8K prompts each:

| round | native | rp |
|---|---|---|
| 1 | **1282** | 1257 |
| 2 | **1286** | 1221 |
| 3 | **1280** | 983 |

rp <= native in all three rounds.  The repacked GEMM does not pay for qwen4: its experts are
small (n_ff=512) and the native `moe_fused_iq` prefill is already efficient for them, so the
repack/gather overhead does not come back — unlike Flash-Next (n_ff=640, an inefficient native
path), where the same graft is +22%.

**Reverted** (working tree clean; no benefit, and MMQ=ON for q4_lite is added build surface).
The `:0.2.36-rp` image is kept for reference only.

## Both PRs

PP is identical on `gfx906-trace` (PR #8) and `gfx906-pipeline-perf` (PR #9): the q4_lite engine
is the same binary on both, and `--pipeline-windows` overlaps *decode* verify windows — it never
touches the prefill path.  There is no PP win to put in either PR: the rp graft is the only large
lever and it is no faster here (and its bitwise relationship to the native path is unverified —
qwen4 is non-deterministic across requests), so it belongs in neither.

## Bottom line

qwen4's prefill is bounded by a native path that is already efficient for its geometry.  The
decode-side gains (R2, pipeline windows) are the real wins on this model; prefill has no matching
lever short of kernel-level work on `moe_fused_iq`/attention with uncertain payoff.