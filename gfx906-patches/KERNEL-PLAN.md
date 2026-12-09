# gfx906 kernel plan — one kernel, aimed at the measured wall

Companion to `KERNEL-AUDIT.md` (what runs today, and the measured ceilings). This file is the plan.
Target configuration: **Qwen4-35B-A3B Q8_0 with the PLE/engram tables streamed from SSD, on 1 GPU + RAM or
2 GPUs** — not four. Q8 is the default; Q4 is a fallback, not the optimisation target.

## 1. Where the time is (measured on this host, this session)

| regime | measurement | reading |
| --- | --- | --- |
| decode window, T=1, serve, 4-card split | 0.60–0.64 ms/layer; expert part ~75 µs/layer | dense GEMVs run at 63–80% of the 772 GB/s peak (`q8_gemv_bench`); expert GEMM 593 GB/s (76%) — **T=1 is at its bandwidth roof** |
| grouped expert GEMM, T=1 | 586 GB/s, 1.12 TFLOPS | healthy: 76% of bandwidth |
| grouped expert GEMM, T=4 | 171 GB/s, 1.29 TFLOPS | 3.5x slower for the **same bytes** |
| grouped expert GEMM, T=8 | 87 GB/s, 1.31 TFLOPS | 6.7x slower for the same bytes |
| dot-unit ceiling, one MI60 (`bench/gfx906-dot-tops.hip`) | 36.2 TOPS dp4a, 72.4 TOPS dot8 (4 WG/CU) | the kernel is at **3.6%** of it |
| prefill, 2 cards, corrected q4_lite defaults | 234 tok/s ≈ 1.4 TFLOPS aggregate | bandwidth wall would be ~520 tok/s (3 GB active weights/token ÷ 1.54 TB/s) |
| 1 GPU | PCIe probe 14–16 GB/s | non-resident experts (~35 GB of Q8) stream at that rate |

**Two conclusions that set the plan:**

1. The expert kernel's throughput is **flat at ~1.3 TFLOPS for every T** — it is not a bandwidth curve with
   a small-T penalty, it is a hard compute/issue ceiling that happens to coincide with the bandwidth roof at
   T=1. Above T=1, that ceiling is the wall — and T>1 is where **prefill (T=256)** and **MTP/spec windows
   (T=2..4)** live.
2. Therefore a new kernel must be aimed at **T≥2**, and must leave the T=1 path alone (it is already at 76%
   of bandwidth; nothing to win, plenty to lose).

## 2. The kernel to write

**A gfx906 grouped Q8_0 expert GEMM for T≥2**, insel the same slot `native_expert_grouped` fills today
(`engine/src/kernels/cuda/iq_kernels.cu`), behind `STRATA_GFX906_EXPERT_V2=1`, with the old kernel kept as
the reference and the T=1 default.

Design, following the brief's three rules:

- **Per-weight row blocking (the core fix).** Each weight word is loaded once and used against **all T rows**
  whose expert it belongs to, with T accumulators per lane. Today's kernel re-decodes and re-reads weights per
  row, which is exactly why GB/s falls as 1/T. This alone converts the T=8 case from 87 GB/s toward the
  bandwidth roof.
- **dp4a with ILP 8**: eight independent accumulator chains over distinct weight words, per the measured
  9.7 → 36.2 TOPS (ILP 1 → 8) delta. Q8_0 weights × q8_1 activations is exactly `v_dot4_i32_i8`'s shape.
- **Fused gate+up** in one pass (one activation read, both projections, SwiGLU in registers — the structure
  `native_w11_kernel` already uses, which is compiled out here because it is WMMA-gated).
- **LDS double-buffered weight staging**, ≤32 KiB, plus **≤128 VGPR** and **2–4 WG/CU**.
- Epilogue copied from the existing kernel (per-16 scales, `d_w * d_x` order) so results stay **bitwise
  identical**; the bench checks that.

Not in scope, deliberately: `dot8` (an int4 instruction — irrelevant to Q8, and pointless before the
structure is fixed), `dot2`/fp16 (Q8 is int8), and any rewrite of the dense GEMVs (already 63–80% of peak).

## 2b. Status (what is already done)

**Step 2 landed as a dispatch fix, not a new kernel.** The row-blocked kernels the plan describes already
exist in the tree (`s27_gu_kernel` / `S27<T>`, behind `STRATA_EXPERT_V2K`) but their condition omitted **Q8_0
gate/up**, sending every Q8_0 layer to the "weight words re-read per column" kernels. Patch
`0006-both-gfx906-q8-row-blocked-experts.patch` adds Q8_0, defaults the path on in a gfx906 build, and is
validated on `native_expert_bench`: **1.88x at T=4, 2.03x at T=8, `0 differing`, T=1 unchanged**.
A from-scratch kernel is still the path to the remaining ~half of the gap (2.26 of 36.2 TOPS).

## 3. Order of work

**Step 0 — baseline the real config (no code, ~1 hour of runs).**
Qwen4-35B Q8_0 on 2 cards (and once on 1 card) with the corrected q4_lite defaults (`KV=fp16`, both
`STRATA_GFX906_ATTN_*` off), `--expert-cache 6000`, and a ~1800-token prompt. Record prefill/decode per chunk
size (`PREFILL=256` vs `512`) and with CPU share on/off. Two config levers are free and must be priced before
any kernel is judged against them:

- **CPU share during prefill is disabled on every layer split** (`arm_cpu_share(!multi_gpu && …)`,
  generate.cpp:25608 and 25791). On 2 cards, 32 EPYC cores are idle while experts stream. On 1 GPU it is on
  by default.
- **Chunk size** scales prefill throughput while PCIe-bound (same expert bytes per chunk, more tokens):
  256 → 512 is close to free if VRAM allows.

**Step 1 — a bench for the prefill-side kernel (half a day).**
`native_expert_bench` caps T at 8 (`NTOK`), and prefill runs a *different* kernel (`moe_fused_iq.cu`, the
non-WMMA int8 path), so its headroom is currently unmeasured. Add a T=16..256 arm (or a small bench around
the prefill entry) so the plan's second phase is aimed, not guessed.

**Step 2 — write the kernel (the main work).**
New file `engine/src/kernels/cuda/gfx906_expert_q8.cu` + header, dispatched from
`native_expert_grouped` under `STRATA_GFX906_EXPERT_V2=1`. Ship as `added-source-files/` + a patch for the
CMake target and the dispatch site (nothing inside `strata/` is edited).

**Step 3 — measure and decide.**
`native_expert_bench` T=1..8 (bitwise + GB/s), then serve A/B with MTP, then prefill. Three gates:

- bitwise equal to the reference kernel (the bench's existing mode A/B);
- **≥500 GB/s at T=8** (from 87) with **no T=1 regression** (stay ≥580 GB/s);
- prefill on 2 cards **≥450 tok/s** (from 234), decode with MTP not slower.

**Step 4 — only if Step 1 shows it matters:** port the same row-blocked structure to the prefill kernels
(`moe_fused_iq.cu`), where T=256 makes weight reuse 256-fold.

**Step 5 — optional, later:** `dot8` for Q4 packs (Q4_K/Q4_0/Q4_1 layers), which halves their dot count.
Only after the structure is fixed, and only if Q4 becomes the target.

## 4. What "meaningful" should look like

For Qwen4-Q8 on **2 cards**, the bandwidth wall is ~520 tok/s prefill, and we are at 234 — so the kernel work
buys **at most ~2.2x** there; past that, VRAM bandwidth is the wall and the next lever is capacity/streaming,
not arithmetic.

For **1 GPU**, prefill is PCIe-bound (~14–16 GB/s for the ~35 GB of experts a chunk touches ≈ 130 tok/s
before CPU share). There the wins are, in order: CPU share in prefill, chunk size, expert residency — and the
kernel matters mainly for decode and for the resident share.

Decode at T=1 will not move much from a faster expert GEMM (75 µs of a 600 µs layer). Decode moves through
**more tokens per weight byte** — MTP/suffix drafts — which is exactly what a T≥2 kernel makes cheap. That is
the honest decode story: the kernel enables MTP, it does not replace it.

## 4b. Start-up: the prompt path needs lendable slots (patch 0007)

A split whose caches hold every profiled pair leaves `--prefill`'s lend ring nothing to borrow; the prompt path
allocates its own buffers and that start hangs on this host (4 reproductions on 2 cards, 5 on 4). Patch 0007
keeps `ring_slots_for(chunk) + 8` slots back; the 2-card Qwen4 start then reached READY in ~3 min and the
spare slots are visible in the log (`5120 -> 4728 slots per stage`).

## 4c. The start-up stall is the HOST, not this fork (measured, base image, zero patches)

Before blaming the kernel work, the untouched image was started in the configuration that worked at the beginning
of the session - `strata-gfx906:0.2.29` as built, no patch 0006/0007, Qwen3.8-Flash-Next-Q8_0, 4 cards,
`CONTEXT=8192`, `SPEC=3`, `--resident-budget-96`/PREFILL defaults:

- stuck at `strata serve: lend sizing: the prompt path borrows 288 slots ...` for 11+ minutes;
- engine at **~7 cores of userspace CPU** (698 ticks in 10 s), every GPU at **0%**;
- **zero** amdgpu errors, ring timeouts or resets in the kernel log for that window;
- 19 engine threads sleeping, one spinning.

That is the same signature this fork's runs show, and the same one `HANDOFF.md` §8 recorded before any of this
work ("the engine burns host CPU with the cards idle"). So the instability is not introduced by patches 0006 /
0007: it reproduces on the base image. The same base image also *succeeded* (ready in ~2.5 min) earlier in the
session with the identical command, which is the intermittency the handoff describes.

## 5. Risks

- The T=1 path is at the bandwidth roof: keep the old kernel for T=1 and gate the new one by T, not by a
  global switch, so a regression cannot reach the default.
- Bitwise equality depends on the epilogue order (per-16 scales, `d_w * d_x`); copy it rather than re-derive.
- This host is intermittently flaky (starts stall minutes at a time). Every step above is measurable with
  standalone benches (`native_expert_bench`, `gfx906-dot-tops`) that do not need a model load — use those for
  the inner loop and the engine only for the final A/B.
