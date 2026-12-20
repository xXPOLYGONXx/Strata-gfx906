# 2026-12-20 — the MI50 performance graft (platinum-r101 / PR #5361), measured on 4x MI50

Branch `gfx906-mi50-perf` (from `main`, submodule v0.2.15), commit `9406333`: the rp prompt-path
stack + MMQ ported from [rpcribari/Strata platinum-r101](https://github.com/rpcribari/Strata/releases/tag/platinum-r101)
/ [Niko1221/Strata PR #5361](https://github.com/Niko1221/Strata/pull/5361) into the patchfiles
(`patches/0010-both-gfx906-mi50-perf-graft.patch` + `added-source-files/src/prefill/rp*`), built as
`strata-gfx906:0.2.15-mi50perf` against a `strata-gfx906:0.2.15-baseline` built from unmodified `main`.

## Result: no performance gain on this host — the branch is not offered as a PR

**Hardware:** 4x Instinct MI50 32 GB (gfx906, wave64), EPYC Family 17h, 64 cores, 125 GiB RAM,
podman, host ROCm (cards ramped under load; DPM idle reads are not a handicap — see HANDOFF.md on the
MI60 host). Both engines: 0.1.61 (v0.2.15), MTP draft layer on (`--spec 3`), `--kv int8`,
`CONTEXT=8192`, layer split auto, `UD-Q4_K_XL`/`Q8_0` Qwen3.8-Flash-Next packs.

**Method:** one server session per configuration; every measured prompt carries a nonce (no cache
hits); prefill = three ~1880-token prompts, decode = three 256-token generations; median of the
three; two rounds in different orders. Run 1 of each sequence is cold (first graphs) and always
slower — the medians below are of the full three-run sequences.

### Qwen3.8-Flash-Next Q8_0 (the canonical flash-next set), 4 cards

| config | prefill median (tok/s) | decode median (tok/s) |
| --- | --- | --- |
| baseline (`main`) | 548.7 / 538.9 (rounds 1/2) | 50.2 / 48.5 |
| graft, defaults on | 530.2 / 523.9 | 49.1 / 49.4 |
| graft binary, all switches `=0` | 442.2 / 441.5 | 49.8 / 50.0 |

### Qwen3.8-Flash-Next Q8_0, 8K-token prompts (the platinum measurement shape), 4 cards, `CONTEXT=16384`

| config | prefill median (tok/s) | decode median (tok/s) |
| --- | --- | --- |
| baseline (`main`) | 720.3 (696.2, 720.3, 734.2) | 48.2 |
| graft, defaults on | **765.0** (699.3, 770.4, 765.0) — **+6%** | 49.4 |

The graft's prefill advantage is prompt-length dependent: −3% at ~1.9K tokens (the table above), +6%
steady-state at 7764 tokens. The baseline's 720 at 8K lands on PR #5361's own "before" figure
(725 t/s pp8K) — the ecosystem's starting point matches; the graft's "after" (1250–1305) does not
reproduce here because it was measured on UD-IQ4_XS, where the expert products themselves run
through the rp repacked GEMM (below), plus their PPTable/memclock/NUMA envelope and clang 24.

### Qwen3.8-Flash-Next UD-Q4_K_XL (the mixed-quant set), 4 cards

| config | prefill median (tok/s) | decode median (tok/s) |
| --- | --- | --- |
| baseline | 415.4 | 32.1 |
| graft, defaults on | 375.0 (one 140.8 outlier run) | 30.0 |

## What the numbers say

- **Prompt-length dependent.** At ~1.9K-token prompts graft-on sits ~3% under the baseline; at the
  platinum measurement shape (8K-token prompts) it is **+6%** (765 vs 720) with decode level. The
  rp stack's per-chunk costs amortize over a longer prompt.
- **The repack path works — it just has nothing to beat here.** The engine log confirms the graft is
  live (`prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)`, `dense projections through the repacked
  GEMM (STRATA_DENSE_RP=1)`), and within the graft binary the switches are worth +19% prefill
  (527 vs 442). But the v0.2.15 engine's **own** dense/prompt kernels are ~3% faster than the
  graft's for these models' shapes.
- **Why the platinum numbers do not transfer.** The 1290–1305 tok/s prefill and 148–149 tok/s decode
  of platinum-r101 were measured on **UD-IQ4_XS**, where the experts themselves go through MMQ and
  the rp repacked GEMM (`rp::supported` covers IQ4_NL / IQ3 / IQ4_XS / IQ2 expert types). Neither
  model on this host has IQ-format experts: Q8_0 and UD-Q4_K_XL prompts run on the engine's own
  int8 kernels ("prompt kernels: every chunk runs 48 of 48 layers on the int8 kernels"), so only
  the dense-projection levers of the graft engage — and those lose slightly here. The graft's decode
  kernels (MMVQ LDS, wave64 multi-row) are compiled in unconditionally and measure level.
- The graft-off-is-worse-than-baseline gap (442 vs 544) is itself a finding: with `-DSTRATA_MMQ=ON`
  the prefill code compiles against the MMQ infrastructure even when the runtime switches are off,
  and that build's fallback path is slower than the stock engine's. Shipping the graft with its
  switches off would be a regression; with them on it is a wash.

## Verdict

Ported, built, verified (patch set applies clean; `STRATA_PF_RP`/`STRATA_DENSE_MMQ` strings in the
binary, absent from the baseline), measured twice on two models at two prompt lengths: **a +6%
steady-state prefill gain at 8K tokens on Q8_0, −3% at ~1.9K, level on decode, level-to-worse on
UD-Q4_K_XL** — far of the 2x the platinum release claims, because that claim lives in the expert
path (UD-IQ4_XS packs) this host has no model for. The branch stays local as the record of the port.
If a UD-IQ4_XS set (or any IQ4_NL/IQ3 expert pack) is added to the model dir, the graft's expert
path is the one worth re-measuring first: that is the configuration its 2x prefill claim was made on.

## Reproduce

```sh
git checkout gfx906-mi50-perf
gfx906-patches/build-image.sh                       # -> strata-gfx906:0.2.15 (the graft)
# baseline: the same on main's tree, tagged strata-gfx906:0.2.15-baseline
# serve either image on the Q8_0 or UD-Q4_K_XL set (4 cards, CONTEXT=8192) and send nonce-bearing
# ~1880-token prompts and 256-token generations; graft off = STRATA_PF_RP=0 STRATA_DENSE_MMQ=0
# STRATA_DENSE_RP=0 STRATA_HIP_PROMPT_F16=0 STRATA_MMQ_KQ=0
```