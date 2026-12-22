# gfx906, 2026-12-22 — `--pipeline-windows 2`: a real +25% that trades away bitwise identity (parked)

> **UPDATE — branch `gfx906-pipeline-perf` ships this.** The bitwise standard was relaxed for
> throughput on that branch (maintainer's call): `--pipeline-windows 2` + the MTP drafter are now the
> q4_lite default, gated on the draft layer being present (`/data/mtp/rt`); without it the engine falls
> back to the bitwise baseline and says why. Re-measured 2026-12-22 with alternating 3-round 5x512-token
> medians (new entrypoint mounted over `0.2.36-r2`, one image serving both arms): **base median 76.1 vs
> pipe median 94.1 tok/s (+24%)**, pipe>base 3/3 rounds, and the worst pipe run (88.7) beats the best base
> run (79.6). The "parked" decision below is kept as the record of the bitwise-era finding; setting
> `PIPELINE_WINDOWS_2=0` still restores the bitwise baseline exactly.

The production breadcrumbs (`../2026-12-22-production-breadcrumbs/`) showed each GPU ~47% busy: the
two stages of the layer split run *sequentially* (stage 1 needs stage 0's output), so each card idles
half of every window. The engine already has a feature for exactly this — `--pipeline-windows`, which
lets the first card start the next verify window while the last card verifies the current one. It is
**auto-off on gfx906** because its enable gate is hard-coded to RDNA4:

```cpp
static bool decode_defaults_arch_ok() { ... return gfx_arch_is_gfx12_wmma(...); }  // gfx906 -> false
```

The *explicit* flag bypasses that arch gate (its own checks are arch-neutral), but it requires the
**MTP drafter** — the DFlash2 default drafts from the finished window's taps, which cannot overlap, so
the engine rejects the pipeline for it. On qwen4 that means `--draft mtp --pipeline-windows 2`.

## Measured (qwen4 Q8, 2x MI50, image 0.2.36-r2, 5x512-token medians)

| config | tg | notes |
| --- | ---: | --- |
| baseline (SPEC=3, df2/suffix, no pipeline) | 77.7 | matches the known-good R2 output bitwise |
| `--draft mtp --pipeline-windows 2` | **97.8** (reps to 106) | **+25%**, deterministic run-to-run |

## Why it is parked: it is not bitwise

The engine's own doc (`docs/MULTI_GPU.md`, "Pipeline windows") states the guarantee plainly:

> "If the guess holds, half of the next window is already done. If not, the first card restores its
> state and builds the window from the real tokens. **The tokens are the serial loop's, up to CPU
> rounding.**"

The pipeline speculatively runs the next window on *guessed* tokens; the different execution order
exposes floating-point rounding that flips near-tied argmax tokens. Verified empirically: qwen4 is
deterministic (baseline == baseline across separate runs), yet the pipeline's text **diverges from the
correct baseline at word 11** ("...is a specialized electronic circuit" then base "originally..." vs
pipe "designed...") and cascades into a different, still-coherent paragraph. The baseline matches the
known-good R2 output; the pipeline is the outlier.

This project's standard has been bitwise similarity to the baseline throughout. The pipeline breaks it
by design ("up to CPU rounding"), on an architecture (gfx906) where the feature is not a default and
is not exercised by the upstream test matrix. **Decision: keep bitwise as the standard; the pipeline
is parked.** It is a one-flag change (`--draft mtp --pipeline-windows 2`) if that standard is ever
relaxed for throughput-only runs.

## Does it scale to more GPUs / Flash-Next? No.

1. **Clamped to 2** at parse time (`std::min(2, ...)`) — it is the *depth of the window overlap*
   (1 = overlap the prompt's short reads, 2 = overlap decode too), not a GPU count. `--pipeline-windows 4`
   silently becomes 2.
2. **Designed around a two-stage split** — "the first card ... while the last card ...". On a 4-GPU
   split the first/last overlap semantics are undocumented and untested.
3. **Flash-Next cannot use it** — its DFlash2 drafter is pipeline-incompatible by construction; and it
   would need an MTP draft layer Flash-Next may not have. Switching Flash-Next to MTP to enable the
   pipeline was considered and set aside for the same bitwise reason (plus the 4-stage question).

## The bitwise-safe alternative this points at

The ~50% GPU idle is structural (sequential stages + the spec-decode token dependency). The bitwise-safe
path to using the cards harder is **`--batch` / `--batch-groups`** (multi-sequence decode, pipelined
one group per stage) — *if* batching preserves bitwise output (it changes GEMV reduction order, so it
must be verified, not assumed). That, and kernel-level fusion of the latency-bound small families
(router ~13 GB/s, HC ~52 GB/s), are the remaining honest levers. See the breadcrumbs doc for the
per-family budget.