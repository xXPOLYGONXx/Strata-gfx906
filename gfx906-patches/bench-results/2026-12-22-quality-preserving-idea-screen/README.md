# Quality-preserving (non-bitwise) improvement ideas — screened; none shippable on this host

Date: 2026-12-22 · Branch `gfx906-pipeline-perf` · Subject: Qwen4-35B-A3B Q8_0 (2× MI50/MI60 gfx906)

After the pipeline (`+24%`, see `../2026-12-22-pipeline-windows/`) shipped, three further
improvement ideas were tried that **keep quality but are not bitwise-identical** — the relaxed
standard this branch allows. All three were measured on the production probe (5×512-token tg
medians, image `0.2.36-pipe`, pipeline on). **None produced a shippable win.**

## 1. `--spec-min-p` — the draft window-extension confidence  (refuted by A/B)

`--spec-min-p P` is "how sure the draft layer must be to extend a verify window by another guess"
(`generate.cpp`). Quality is preserved by construction — the verify step still guarantees greedy-
correct output; the knob only changes how eagerly the MTP chain proposes.

- **Screen:** 0.25 → 97.6, 0.75 → 103.4 tok/s, vs base 0.5 → 88.8 / 97.3. The 0.75 run's reps were
  tight (97.3–108.4) and looked like a real win.
- **5-round interleaved A/B (0.5 vs 0.75):** base won **3/5** rounds; base median **94.1** vs hi
  **89.6**. The screening's 103.4 was a lucky fast-mode run.
- **Verdict: refuted.** `SPEC_MIN_P=0.5` stays.

## 2. `mtp_first` — MTP drafter on the first card  (no effect)

The pipeline "pay[s] off only with the drafter on the first card" (`generate.cpp`: without it the
drafter shares the last card with the verify window and "each takes ~2x as long" — measured on a
2× R9700). It is **off by default on gfx906** (`mtp_first_default_on()` is gfx12-only) and needs
`draft_vocab.bin` in the MTP dir (copied into the bench volume for this test). `STRATA_MTP_STAGE0=1`
forces it.

- **Result:** 85.5 tok/s vs base 88.8 / 97.3 — **no effect** (within noise). The 2× last-card
  sharing penalty does not manifest as a detectable loss (or win) on MI50 at this context length.
- **Verdict: no win.** `mtp_first` left off (its default).

## 3. int8 KV + Hadamard rotation  (works, but no speed win here)

`KV=int8` halves the K/V cache bandwidth; `STRATA_KV_ROT=1` routes int8 K/V through the Hadamard
rotation that keeps first-token KL ≈ 0 (quality-preserving). The entrypoint warns int8 "stalls this
build" for q4_lite *with the Flash-Next defaults*.

- **Result:** it **does not stall** on the q4_lite path (the warning is Flash-Next-specific or
  stale) — but 91.1 tok/s vs base, **no clear effect** (within noise). At a 512-token probe the KV
  read is a small fraction of the window, so halving it buys nothing measurable here.
- **Verdict: viable but no win at this context.** `KV=fp16` stays (it is also the upstream recipe).

## Measurement caveat — why these are "no win" and not "proven no win"

The host is **bimodal**: identical configs vary ~10% (the two baseline runs of the screen were 88.8
and 97.3), and individual reps swing 63–135 tok/s. Clocks cannot be pinned (no root). Effects below
~15% are therefore **not reliably detectable** — the pipeline's +24% was detectable precisely
because it was large (and separated 3/3 with worst-pipe > best-base). These three ideas could be
re-tried on a clock-pinned host; on this one, none is a shippable win.

## Verdict

None of the three quality-preserving ideas beats the noise floor. The pipeline (`+24%`) remains the
only real decode gain on this branch, and the defaults stand: `SPEC_MIN_P=0.5`, `KV=fp16`,
`mtp_first` off, `--pipeline-windows 2` on (gated on the MTP draft layer).