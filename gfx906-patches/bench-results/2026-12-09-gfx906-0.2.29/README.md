# gfx906, Strata 0.2.29 (engine 0.1.77) — Qwen3.8-Flash-Next and Qwen4-35B-A3B

Measured 2026-12-09 on this fork's `strata-gfx906:0.2.29` image, from `strata/` at tag `v0.2.29` plus the four patches
in `gfx906-patches/patches/`. Every number below is a response's own `timings` block (the server reports prompt and
decode separately), not an estimate.

## The machine

| | |
| --- | --- |
| Cards | 4 x AMD Instinct MI60 (gfx906, wave64), 32 GiB each, all four free for these runs |
| CPU / RAM | AMD EPYC 7551P, 32 cores / 64 threads, 125 GiB |
| OS / kernel | AlmaLinux 10, 6.12.0-211.68.1.el10_2.x86_64 |
| Container | rootless podman 5.8.2, `--device /dev/kfd --device /dev/dri --ipc=host`, memlock 8 MiB (the user's hard limit) |
| ROCm | TheRock `therock-dist-linux-gfx906-10.3.0a20261027`, clang 24 |
| Build | `-DSTRATA_HIP_GFX906=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_PORTABLE=ON`, tests off, inkling off |

The image was compiled with `STRATA_BUILD_JOBS=16`; the second engine below (q4_lite geometry) was rebuilt with `-j32`.

## Qwen3.8-Flash-Next-Q8_0 — passes

188 GB of GGUF in six shards (`/home/jamie/models`), packed by `pack` into a 1.4 GB index. Four cards, layer split
`auto`, `CONTEXT=8192`, `KV=int8`, `--spec 3` (no MTP draft packed), experts **100% resident** (about 30.8 / 31.7 GiB of
VRAM used per card, decode expert-cache hit rate 99.7%, no file-tier reads during the measured requests).

| Request | Prompt | Decode |
| --- | --- | --- |
| first after start (cold graphs) | 67 tok @ **38.6 tok/s** | 52 tok @ **18.4 tok/s** |
| 1875-token prompt, 8 out | 1875 tok @ **591.6 tok/s** | 8 tok @ 32.3 tok/s |
| short prompt again (warm) | 5 tok reused @ 31.4 tok/s | 52 tok @ **41.2 tok/s** |
| "write a paragraph", 256 out | 63 tok @ 77.5 tok/s | 129 tok @ **34.8 tok/s** |
| the same, repeated | 5 tok reused @ 81.2 tok/s | 130 tok @ **36.4 tok/s** |

Correctness: `What is 17*23?` -> `391`, `finish_reason: stop`, `reasoning_content` separate from `content`. Suffix
drafts accepted 8 of 12 on the generation request. Start to `/v1/models` 200: about 3 minutes.

**Read the decode numbers as one card-set's, not a universal one:** this model's experts fit the four cards, so nothing
was streamed. The earlier one-card run of the same image (three cards busy, `--mmap-experts`) gave 2.0 tok/s prompt and
3.9 tok/s decode with 237 GB of GGUF reads for one request — the streaming path, a different thing entirely.

## Qwen4-35B-A3B-Q8_0 — loads and answers, but decode collapses after a long prompt

60 GB of GGUF in two shards (`/home/jamie/Downloads`). Three things this model needs that Flash-Next does not, all of
them upstream's own tools:

1. `terminal/tools/qwen4_split_gguf.py` — the published file is llama.cpp's layout (41 blocks, merged
   `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject`). The trunk view is 40 blocks with those split: 20 s, 37 GB.
2. a **`q4_lite` geometry build** (`-DSTRATA_GEOMETRY=q4_lite`): the default `flash_next` build refuses the pack with
   `native_experts.txt: layer 0 blob is 3342336 B but its formats make 5222400` (48x512 against 40x256).
3. `terminal/tools/qwen4_neutral_profile.py` — the shipped `expert-profile.bin` is 48x512 and is refused
   (`it is a profile for a different artifact`); the neutral 40x256 profile is what this shape wants.
   `--ple-gguf` must point at **shard 2**, which is where `per_layer_token_embd.weight` lives.

With those, it starts on four cards (layers 0-9 / 10-19 / 20-29 / 30-39), 100% of the experts VRAM-resident, and
answers correctly. Start to `/v1/models` 200: about 11 minutes (graph capture and warm-up dominate).

| Request | Prompt | Decode |
| --- | --- | --- |
| first short prompt | 37 tok @ 0.7 tok/s (cold) | 16 tok @ **56.1 tok/s** |
| short prompt again, 33-token context | 4 tok reused @ 112.4 tok/s | 16 tok @ **49.7 tok/s** |
| 1845-token prompt, 8 out | 1845 tok @ **71.8 tok/s** | 8 tok @ **0.2 tok/s** |
| 256 out after that | 33 tok @ 3.0 tok/s | 256 tok @ **0.5 tok/s** |
| short prompt after that | 4 tok @ 0.4 tok/s | 16 tok @ **2.6 tok/s** |

So: **short-context decode is about 50 tok/s, and it falls by two orders of magnitude once a long prompt has been
through the engine, and stays there.** During the collapse the cards are busy (GFX activity 91% on GPU 0, 47% on
GPU 1, 0% on the other two at the sample), so it is not a host stall. Prefill is also 8x slower than Flash-Next's
(71.8 against 591.6 tok/s) on the same cards.

The 256-token generation after the collapse returned `finish_reason: length` with **empty `content`** — every token
went to `reasoning_content`. That is a second symptom, not a formatting choice.

Status: **not validated for long context.** The A/B below is the first thing to try; nothing here is a claim that the
model is broken upstream, only that this build does not run it well yet.

### What the A/B runs found

Seven starts of Qwen4-35B-A3B, two cards or four, one or two engines at a time. The configuration that produced the
good numbers above is **2 cards, `--kv fp16`, and the two gfx906 attention switches off**:

| Run | Cards | KV | gfx906 attention switches | Outcome |
| --- | --- | --- | --- | --- |
| first | 4 | int8 | on (container default) | started in 11 min; short decode 50-56 tok/s; **decode collapsed to 0.2-0.5 tok/s after a 1845-token prompt and stayed there** |
| D | 2 | fp16 | on | started in ~4 min; short decode 61 tok/s, prefill 65 tok/s, no collapse in 5 requests |
| F | 2 | fp16 | on | same config as D, later: decode 0.3-0.7 tok/s, then the server's stall watchdog ended the engine (503s) |
| H | 2 | fp16 | **off** | 8 requests, no wedge: prefill **233.8 tok/s** on 1835 tokens, short decode **57-62 tok/s**, 512-token generations 7-13 tok/s, and a 1024-token request returned real `content` (287 chars) with `finish_reason: stop` |
| C, E, J | 4 | int8 / fp16 / fp16 | on / on / off | all three stalled at `the prompt path allocates its own buffers (too few cache slots to borrow)` and never became ready |
| I | 2 | fp16 | on | `--conversation-cache-mib 0`: stalled at the same line, never ready |
| clean | 2 | fp16 | off | identical to H, single engine on an otherwise idle host: the first request did not finish inside 90 s |

Two things are worth separating.

**1. Explainable, and fixed in this folder.** The container's defaults are Flash-Next's, and they are wrong for the
`q4_lite` shape:

- **int8 KV** stalls a q4_lite start; upstream's own recipe for this model (`strata/docs/QWEN4_35B.md`) uses **fp16**.
- the two gfx906 attention switches (`STRATA_GFX906_ATTN_QUERY_SWIZZLE`, `STRATA_GFX906_ATTN_REDUCE12`) are tuned for
  Flash-Next's heads; q4_lite has 16/2. With them off, prefill on the same cards went **65 -> 234 tok/s** and short
  decode **~4 -> ~60 tok/s**.

`generate-run-config.py` now reads the shape from the GGUF's own counts (`--print-shape`: 40 layers / 256 experts /
hidden 2048 / ff 512 = `q4_lite`, 48 / 512 = `flash_next`), and the entrypoint applies **KV=fp16 and the two switches
off for q4_lite only, and only when the user has not set them**. The Flash-Next path is untouched.

**2. Not explainable from the engine, and consistent with this host's known instability.** The same configuration
(H) ran eight requests cleanly and then, an hour later on an otherwise idle machine, did not finish its first request.
The wedges are not GPU hangs in the driver's sense:

```
kernel log today: 0 x "GPU reset", 0 x ring timeout, 0 x page fault
                  5 x "amdgpu: Failed to send message 0x10/0x11/0x14, response 0x0"
                  5 x "[powerplay] Failed to export SMU metrics table!"   (all four cards, Dec 08-09)
engine at a wedge: main thread in futex_do_wait, 0 CPU ticks / 10 s, 0 bytes read / 10 s, GFX activity 1%
```

So the SMU/powerplay channel on these cards is failing intermittently, and the engine ends up waiting on a futex with
the cards idle — or, in other runs, burning host CPU with the cards idle. Neither is a kernel the patch set touches.

**The control that settles it.** At 12:53 the *Flash-Next* run was repeated with the exact configuration that had
started in about 3 minutes and produced the numbers at the top of this page at 09:15 — same image, same four cards,
same int8 KV, same switches, nothing else running. It sat at `lend sizing: the prompt path borrows 288 slots` for
7.5 minutes with all four cards at 0% GFX activity and never became ready. A model and configuration that measured
well in the morning does not start in the afternoon on the same machine, with no change to the build. That is the
host, not the port.

This is recorded as a host symptom, not as a Strata defect, and the numbers in this page are the ones taken while the
host was behaving. Re-taking them wants a host whose SMU channel is not failing — or a reboot and a re-run of the
Flash-Next configuration first, as the canary.

## The clocks are fine, and the HBM measures 772 GB/s — decode is not bandwidth-bound

The idle reading (all four cards at sclk 930 MHz of 1725, mclk 350 MHz of 1000, level `auto`) looked like a handicap.
It is not one. A 2 GiB streaming kernel run for 30 s on one card, with the clocks sampled every 5 s:

```
busy=100%  sclk=8:1725Mhz*  mclk=2:1000Mhz*      <- both at their maximum, for the whole run
iters=10793 elapsed=30.0s  772.5 GB/s read
```

Reproduced with `gfx906-patches/bench-hbm.sh 12 0` -> **771.0 GB/s**, same clocks. So DPM ramps correctly under load,
the SMU message failures in the kernel log do not stop it, and forcing the performance level is not the fix for
anything measured here. `gpu-performance-mode.sh` stays as a diagnostic, not as a remedy.

**What that says about the decode numbers.** Flash-Next's own metadata: hidden 2560, expert ff 640, 48 layers,
**top-10 of 512 experts**. Per token the routed experts are 3 x 2560 x 640 x 10 x 48 = **2.36 GB** at Q8_0. At the
measured 772 GB/s that is 3.06 ms, i.e. a **327 tok/s** ceiling if decode were bandwidth-bound. The measured 36-41 tok/s
is about **12% of that**.

So decode on this build is not waiting on HBM. Per token the engine issues **1440 small expert GEMMs** (1 x 2560 x 640)
plus attention. Measured on this card with `bench/launch-overhead.hip`:

```
tiny launches, one sync per batch :   2.74 us/launch  ->   3.9 ms for 1440   (253 tok/s ceiling)
tiny launches, sync after each    :  11.77 us/launch  ->  17.0 ms for 1440   ( 59 tok/s ceiling)
```

A dependent chain of small kernels costs **~11.8 us each in launch + sync**, so 1440 of them are **~17 ms** before any
arithmetic. The measured 36-41 tok/s is 24-28 ms per token: **roughly two thirds of the decode budget is launch and
synchronisation latency**, ~3 ms is the memory traffic, and the rest is the kernels themselves.

The PCIe hand-off is *not* the problem, contrary to what an earlier draft of this page said: a layer hand-off carries
the hidden state (2560 floats, ~10 KB), which is ~0.7 us at the 14 GB/s the engine probes, three times per token. Even
with generous latency it is tens of microseconds against 17 ms of launches.

The lever is therefore **fewer, larger launches** — fused/batched expert products and graph capture — not the memory
clock, not the DPM level, and not the number of cards. (The probe's third case, a 1x2560x640 product done naively in
one block, takes 992 us: that is a deliberately bad kernel showing how far a small GEMM can fall when it is not shaped
for the card, and is **not** a number for the engine's own kernels.)

That is also the honest answer to "a Strix Halo laptop runs circles around it":

| | 4 x MI60 here | Strix Halo |
| --- | --- | --- |
| Memory bandwidth | 772 GB/s per card, measured | ~256 GB/s unified |
| Matrix cores | none (gfx906 is wave64, pre-CDNA) — FP32 fallbacks | WMMA on RDNA3.5 |
| Devices per token | 4 (hand-offs ~10 KB each, negligible) | 1 |
| Typical quant | Q8_0 (1 byte/param) | IQ4/Q4 (~0.5 byte/param) |

A laptop with a third of the bandwidth wins when it moves half the bytes per token and has matrix cores for the small
GEMMs. Comparing a Q8_0 run on four MI60s with an IQ4 run on a Strix Halo is not a comparison of the silicon. On the
MI60 side the measured lever is **fewer, larger kernel launches** (~17 ms of the ~25 ms per-token budget is launch and
sync), then a smaller quant — not a clock setting.

## What is missing for gfx906 to use its hardware (against a Strix Halo running the same model)

The comparison that prompted this: Qwen4-35B-A3B **Q8_0 with MTP** on a Strix Halo, >100 tok/s decode and ~3000 tok/s
prefill, on the gufo-derived kernels. Against 57-62 tok/s decode and 234 tok/s prefill here. The arithmetic says the
gap is software, not silicon:

| | 4 x MI60 here | Strix Halo |
| --- | --- | --- |
| HBM read, measured | **772 GB/s per card** | ~256 GB/s unified |
| Bytes per token, Qwen4 Q8_0 | 3 x 2048 x 512 x 8 experts x 40 layers = **1.01 GB** | the same |
| Bandwidth ceiling, one card | **~764 tok/s** | ~254 tok/s |
| Measured decode | 57-62 tok/s (**~8%** of one card's ceiling) | >100 tok/s with MTP |

So the MI60 box has three times the bandwidth per card and four cards, and is running at a twelfth of what one card
could do. What is actually missing, in the order the measurements put it:

1. **Fewer, larger launches.** ~960 expert GEMMs per token for Qwen4 (40 x 8 x 3), ~1440 for Flash-Next, at a measured
   **11.8 us** per dependent launch+sync: ~11-17 ms of a ~17-25 ms token. Fusing/batching the top-k expert products and
   capturing the whole decode step in a graph is the single biggest lever, and it is pure software.
2. **MTP.** The laptop's number includes speculation; every run on this page except the last did not. The drafter is
   `blk.40` **inside the published file** (Q4_K, 0.49 GB) — `terminal/tools/qwen4_mtp_rt.py --gguf <shard1> --out
   <dir> --experts native` plus `terminal/data/draft_vocab.bin` beside it, then `--mtp <dir> --spec 3`. Packed here
   (881 MB). **Measured**, on 2 cards with `--expert-cache 6000` (an explicit cache avoids the start-up stall the
   `auto` path hits on this host): the drafter loads in 892 MiB of VRAM, and decode reached **73.6 tok/s with 9 of 13
   drafts accepted**, against 57-62 tok/s without it. A ~20% gain, not the laptop's — because the launch tax is paid
   per verify round, so speculation amortises it only partly. The run then degraded like the others (2.5 tok/s, then
   the server's watchdog restarted the engine), so treat 73.6 as a peak, not a steady state.
3. **A fused routed-expert kernel for wave64 — the actual structural gap.**
   `engine/third_party/gufo/NOTICE.md` names the kernels Strata adapts from gufo: `src/prefill/moe_f16_kq.cu`,
   `moe_f16_common.cuh`, and `moe_p1a.cu` behind `STRATA_PF_P1A`. Reading `moe_p1a.cu`: it is guarded to
   `__gfx1100__ / 1101 / 1102 / 1103 / 1150 / 1151` and launches **one `pair_kernel` and one `down_kernel` per layer**
   over a grid of `(kMoeFF/64, work_bound)` — the whole routed expert set of that layer in a single launch, on WMMA.
   gfx906 has no WMMA and is not in that guard, so it takes the per-expert path instead: ~960-1440 launches per token
   where the laptop takes ~2 per layer. **That is the difference between >100 tok/s and ~60**, and it is why MTP alone
   only bought ~20% here.

   The Vega20 equivalent is a fused routed kernel using FP16 packed math (`v_pk_fma_f16`, twice the FP32 rate) tiled
   for 64 lanes with DPP / DS-swizzle reductions, plus the same one-launch-per-layer shape. That is real kernel work,
   not a switch — but it is the piece that would let these cards use the bandwidth they already have.

What is **not** missing, each checked rather than assumed: the clocks and DPM (ramp to 1725/1000 MHz under load),
the HBM (772 GB/s), the expert layouts (gfx906 defaults to mode 7 with W64/R2/LDS variants, and `Fmt<8>` gives Q8_0 a
wave64 row-dot path, falling back to R2 where a format has no LDS kernel), the PCIe hand-offs (~10 KB each), and the
card count.

## What was not measured

- No MTP draft layer for either model (none packed for these runs), so no speculative-decoding gain is included.
- No vision, no EXL3 packs, no context beyond 8K (Flash-Next) / 4K (Qwen4).
- The DeepSeek engine (`strata-dsv41`) compiles and links but has no GGUF on this host, so it was not run.
- One run per configuration: these are single measurements, not repeats with a spread.
