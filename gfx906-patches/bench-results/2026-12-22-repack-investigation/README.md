# Hardware-friendly repack / quantisation — the pack is already dp4a-native (closed door)

Date: 2026-12-22 · Branch `gfx906-pipeline-perf` · Subject: Qwen4-35B-A3B Q8_0 (2× MI50/MI60 gfx906)

## Question

With bitwise parity relaxed to "same quality, not bitwise", can the model be **repacked or
re-quantised** so the gfx906 cards read it faster — a layout/format that fits the hardware better
while keeping Q8-class quality?

## What the pack actually is

Read from `tools/iq_pack.py` and the pack at `/data/packs/qwen4-35b-q8`:

| part | format | why |
| --- | --- | --- |
| `dense.bin` (attention, HC-free dense, embed, output) | **Q8_0, `ALIGN=64`** (index.txt header) | the engine's wave kernel reads Q8_0 natively |
| experts | **standard ggml `block_q8_0`** (34 B = 32×int8 + fp16 scale), read straight from the GGUF via `native_experts.txt`; placed in the VRAM arena on a **4 KiB page-aligned blob stride** (`expert_source.cpp`) | the s27 kernels read `block_q8_0` directly |
| small projections (router `ffn_gate_inp`, all `hc_*`/`output_hc_*`, GDN `ssm_*`, QSA `indexer.*`, PLE) | **dequantised to BF16** (`--compat-bf16`) | **the engine's kernels read these as BF16** — `iq_pack.py` lines 68–85 list them as the tensors "the residual, router, GDN, QSA and PLE kernels read … as BF16". It is a kernel contract, not a packing choice. |

## Why Q8_0 is already the right format

- The expert/dense kernels consume Q8_0 through `ggml_cuda_dp4a` (`iq_kernels.cu`
  `vec_dot_q8_0_q8_1`, `VDR_Q8_0 = 2`): **four int8 weights per dp4a, no unpack**. Q8_0 is the
  densest dp4a-native 8-bit format on this card.
- There is no 8-bit format that is dp4a-friendlier *and* same-quality. Q4/Q5 move fewer bytes but
  lose quality — excluded by the "Q8-class quality" requirement. A per-tensor int8 would save ~6%
  of bytes (drop the per-32 scale) but changes the reduction and needs a kernel rewrite — negligible
  and not bitwise-adjacent.

## Where the bytes go, and why a repack does not buy speed

Production stage-0 family budget (see `../2026-12-22-production-breadcrumbs/`):

| family | time | GB/s | % of the 772 GB/s roof | bound by |
| --- | ---: | ---: | ---: | --- |
| HC (6 kernels) | 3.44 ms | ~52 | 6.7% | **latency/overhead** (tiny dependent kernels) |
| router | 0.83 ms | ~13 | 1.7% | **latency/overhead** |
| experts (VRAM hits) | 1.70 ms | ~315 | 41% | bandwidth + contention |
| dense q8/qkv | 1.13 ms | ~315 | 41% | bandwidth + contention |

The two families that are *far* from the roof (HC, router) are **latency-bound, not byte-bound** —
they run a handful of tiny dependent kernels that cannot fill the memory pipe. Halving their bytes
would not speed them up (and their bytes are not ours to halve: the BF16 form is what the kernels
read). The two families that *are* bandwidth-bound (experts, dense) are already aligned and
dp4a-native; in isolation the same kernels reach **60–76%** of peak (`../2026-12-22-dense-mmvq-bench/`),
so the 41% production figure is **HBM contention from the concurrent families and the sequential
stages** — a structural/scheduling effect a repack cannot remove. (That is exactly what the
pipeline on this branch attacks: it overlaps the stages so the cards stop idling.)

## Verdict

- **The pack is already in the most hardware-friendly form the engine's kernels can consume**:
  Q8_0 (dp4a-native) + 64 B-aligned dense + page-aligned expert blobs + BF16 exactly where the
  kernels demand BF16. There is no layout or 8-bit format left that is both friendlier to the card
  and quality-preserving.
- The slow families are latency-bound (a repack moves fewer *bytes*, not fewer *cycles*); the
  near-roof families have no layout headroom. **No cheap, high-payoff repack/quantisation exists at
  Q8 quality** — recorded here so it is not re-attempted.
- The honest decode levers remain the ones this branch and the breadcrumbs doc identify: the
  structural ~50% GPU idle (the pipeline, +11–25% measured below) and the latency-bound small
  families (HC fusion — already scoped and closed in `bf7402f`).