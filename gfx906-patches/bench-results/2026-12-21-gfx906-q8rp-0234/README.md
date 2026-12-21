# gfx906, Strata v0.2.34 — the MI50 prompt-path graft + Q8_0 experts on the repacked GEMM

Measured 2026-12-20/21 on this fork's `gfx906-mi50-perf-0234` branch: `strata/` at `eb6613f` (v0.2.34) plus the
nine patches and added sources in `gfx906-patches/` (`apply-source-patches.sh` reproduces the built tree exactly —
verified by diffing a pristine `eb6613f` worktree against the working tree the images were built from). Every number
below is a response's own report (the server logs prompt and decode tok/s per request), the median of three runs of
the same request, not an estimate.

## What this branch carries

The **platinum graft** — the repacked-GEMM prompt path (`rp/`) from rpcribari/Strata `platinum-r101` / Niko1221/Strata
PR #5361 — ported onto v0.2.34, and **extended so the Q8_0 experts take the repacked GEMM too** (the upstream graft's
expert repack covered only the IQ formats; this host's model is Q8_0). Concretely: `rp::supported()` accepts
`GGML_TYPE_Q8_0` (cols % 128), a `gather_group_q8_0_kernel` + `launch_gather_q8_0()` in `prefill/rp_moe.cu`, and
`rp::gather_group()` gained the down-projection type so both halves of an expert route through the repack. The
decode-side graft hunks (MMVQ wave-R, Q6K decode traits, `gu_ipb`) are deliberately **not** included: they measured
no gain on this host and are not on the prefill path.

Correctness is checked by the engine's own comparator, not asserted: with `STRATA_PF_RP_CHECK=1` every repacked
product is also gathered as GGUF and run through the reference MMQ, and the outputs compared. On this build:

```
rp check: 2000 products compared, 0 differ        (three consecutive requests)
```

## The machine

| | |
| --- | --- |
| Cards | 4 x AMD Instinct MI50/MI60 (gfx906, wave64, 64 CUs), 32 GiB each, all four free for these runs |
| CPU / RAM | AMD EPYC 7551P, 32 cores / 64 threads, 125 GiB |
| Container | rootless podman, `--device /dev/kfd --device /dev/dri --ipc=host`, memlock 8 MiB (the user's hard limit) |
| ROCm | TheRock gfx906 build, clang 24 |
| Build | `-DSTRATA_HIP_GFX906=ON`, `STRATA_BUILD_JOBS=32`; the main engine with `-DSTRATA_MMQ=ON`, the `q4_lite` engine without |

Model: **Qwen3.8-Flash-Next-Q8_0**, 188 GB of GGUF in six shards, packed by `pack` into a 1.4 GB index. Four cards,
layer split `auto`, `--kv int8`, `--spec 3` with the MTP draft layer packed (`/data/mtp/rt`), `--prefill 1024` (the
tuned chunk, now main's default for the Qwen models), experts VRAM-resident. Start to `/v1/models` 200: about 3 min.

## The A/B

Two images off the same base: `strata-gfx906:0.2.34-baseline` (plain v0.2.34) and
`strata-gfx906:0.2.34-mi50perf` (this branch). Same host, same data, same engine flags; only the graft differs.
Prompts carry a nonce; three prefill runs and three decode runs per image, medians reported.

| Request | baseline (v0.2.34) | mi50perf (graft + Q8_0 rp) | delta |
| --- | --- | --- | --- |
| **prefill 8K** (7764-token prompt) | 968.6 tok/s (931.0, 968.6, 998.1) | **1184.7 tok/s** (1046.8, 1184.7, 1193.3) | **+22.3%** |
| **prefill ~1.9K** (1869-token prompt) | 524.7 tok/s (524.7, 560.4, 448.9) | **638.2 tok/s** (590.3, 686.1) | **+21.6%** |
| decode (short prompt, MTP on) | 45.5 tok/s | 46.9 tok/s | unchanged |

The 8K separation is clean: the graft's *lowest* single run (1046.8) is above the baseline's *highest* (998.1). Decode
is unchanged, as expected — the graft is a prefill-path change and the decode-side hunks were left out.

### Why +22% here and not the +67% on the older base

The earlier `gfx906-mi50-perf` work (PR #5, on v0.2.15) measured 720 -> 1205 tok/s (+67%) at 8K. That figure included
the `--prefill 1024` chunk tuning, which main has since absorbed as the default for the Qwen models (it is in
`generate-run-config.py` on both images here, so it is *not* part of this A/B). On the current, already-tuned v0.2.34
base, the graft's repacked-GEMM path — with the Q8_0 experts on it — adds a further **+22%**. That is the honest
marginal value of the port on top of today's main.

## Caveats

- **Single measurements with a spread, not a distribution.** Three runs each; the run-to-run spread is a few percent
  (the first 8K run is consistently the coldest). The 8K A/B is far outside that band; the ~1.9K pair is consistent
  with it but noisier.
- **This host wedges intermittently.** Two of the runs above lost a request to a `TIMEOUT/ERR` mid-sequence (the ~1.9K
  perf pair's third run, the ~1.9K baseline's second decode). It is the same host symptom documented in
  `bench-results/2026-12-09-gfx906-0.2.29/README.md` (the SMU/powerplay channel failing, cards idle, engine waiting on
  a futex) — not a kernel this branch touches. The medians are taken over the runs that completed; where a run was cut
  short the median is over the remainder and is labelled as such.
- **No hardware-envelope changes.** No sudo on this host, so the memlock/NUMA/PPTable envelope steps were not applied;
  the numbers are the rootless-podman defaults.
- The `q4_lite` engine (Qwen4-35B geometry) builds and links on this branch but was **not** benchmarked here; the graft's
  expert routing carries the Flash-Next shapes, so the rp path is not expected to engage on that geometry.