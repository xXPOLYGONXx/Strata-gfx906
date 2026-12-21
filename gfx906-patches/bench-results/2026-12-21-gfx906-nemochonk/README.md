# gfx906, Strata v0.2.36 — Mistral 5 NemoChonk-Nano-95B on MI50, and the other backends

Measured 2026-12-21 on this fork's `gfx906-nemochonk` branch: `strata/` bumped to the newest upstream commit
(`69332f62e`, the v0.2.36.1 line) plus the nine existing `gfx906-patches/` patches, which all apply clean to the new
base. Every number below is a run's own report on this host (4x MI50), not an estimate.

## The machine

| | |
| --- | --- |
| Cards | 4 x AMD Instinct MI50/MI60 (gfx906, wave64, 60-64 CUs), 32 GiB each |
| CPU / RAM | AMD EPYC 7551P, 32 cores / 64 threads, 125 GiB |
| Container | rootless podman, `--device /dev/kfd --device /dev/dri --ipc=host`, memlock 8 MiB |
| ROCm | TheRock gfx906 build, clang 24 |

## What the bump brings

v0.2.36 adds the **Mistral 5 NemoChonk-Nano-95B-A7B** native backend (`engine/src/nemochonk/`, "zero llama.cpp / zero
GGML"). It ships an upstream **standalone AMD HIP build** (`engine/src/nemochonk/hip/`): the same `.cu` sources as the
CUDA build, compiled as HIP through `include/strata/hip_compat`, with the arch list extended for Wave64
(`gfx906|gfx90a|gfx942|gfx950` -> `STRATA_HIP_WAVE64=1`). **No fork source change was needed** to run it on gfx906 —
it builds with `-DNC_HIP_ARCH=gfx906` into two binaries (verified here with that standalone build; folding it into the
image is a follow-up - the ncx runtime's link is very slow under gfx906, see the note at the end):

- `strata-nemochonk` — the **ncx** runtime: the `.strata` v1.2/v3.1 pack container (load / verify / plan / `--serve`).
- `strata-nemochonk-pr` — the **PR #10138** native engine: GGUF / HF-safetensors, `--chat` / `--prompt` / `--port`.

## NemoChonk-Nano-95B-A7B on MI50

### Q8_0 GGUF (unsloth `NemoChonk-Nano-95B-A7B-Preview-GGUF`, UD-Q8_K_XL, 58 GB) — via `strata-nemochonk-pr`

Two MI50, Tekken v15 tokenizer from the GGUF. The model is 40 blocks (32 GDP, 8 DSA, 28 MoE, 4 Dense, H=3072):

```
[nc] Loaded in 30.82s | ... P2P=1 | overlap=1 | promote=3 | kv=bf16 | chunk=4096
[nc]   GPU 0 (MI50, blocks 0..19): dense=3.34 GiB, kv+scratch=1.72 GiB, experts=22.31 GiB (512/512 = 100.0%)
[nc]   GPU 1 (MI50, blocks 20..39): dense=4.87 GiB, kv+scratch=1.72 GiB, experts=22.31 GiB (512/512 = 100.0%)
[nc]   Total VRAM experts: 14336/14336 (100.0%) | Host RAM experts: 0.00 GiB
"What is 17*23? Answer with just the number."
[THINK]... 17*23 = 391 ...[/THINK]391
[nc] pp: 28 tok in 0.878s (31.90 tok/s) | tg: 40 tok in 0.986s (39.57 tok/s) | VRAM expert hits: 100.0%
```

The whole Q8 model is VRAM-resident on two cards (100% expert residency, no host tier), the answer is correct (391),
and decode is **39.6 tok/s**. The prefill figure is for a 28-token prompt (fixed-overhead dominated); a longer prompt
was not measured here.

### Ultra `.strata` pack (strata-engine `NemoChonk-Nano-95B-A7B-Ultra.strata`, 50.70 GB) — via `strata-nemochonk` (ncx)

SHA-256 verified against the repo's `SHA256SUMS.txt` (`ee07f145...eb1c`). The pack loads, verifies and plans on gfx906;
the ncx runtime generates from it:

```
[ncx] ARCH AMD Instinct MI60 / MI50 (gfx906): sm_90, 60 SMs, L2 8 MiB, VRAM 32.0 GiB (discrete)
      -> class unknown, table: PRO 6000 defaults [UNMEASURED COPY]
[ncx] PLAN: context 0.78 + trunk 4.33 + state 0.10 + scratch 0.55 + experts 25.84 (pool 8302) = 31.61 GiB of 31.98
[ncx] READY: trunk 4.33 + experts 26.26 (pool) + state 0.10; load 84.9s
decode 24 tokens: 0.673s (35.65 tok/s)
```

`--gpu-plan --ep 2` (two cards) plans a **hybrid** tier at **98.46% expert residency** (trunk 4.95 + experts 41.57 GiB),
i.e. the recommended Ultra pack fits two MI50 with room to spare. The `run` above is one card (experts pool + pinned-RAM
+ CPU tier with promotion); decode **35.7 tok/s**.

Two honest notes: the ncx arch-tuning table has **no gfx906 class** (it falls back to "PRO 6000 defaults [UNMEASURED
COPY]"), so the Nemochonk kernels run on untested defaults — a measured gfx906 tuning entry is an open performance
opportunity. And the ncx `serve` HTTP path in this tree is a protocol skeleton (its chat reply is a placeholder); the
verified generation paths are `ncx run` (token ids) and the `--serve` line protocol that `terminal/serve/nemochonk_kind.py`
drives, and `strata-nemochonk-pr` for GGUF.

## The other backends still work on v0.2.36 (regression)

| Backend | Engine | Model | Result on gfx906 |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next | `strata` (flash_next) | Q8_0, 6 shards | server ready 170 s; **prefill 582.5 tok/s**, decode 44.3 tok/s (one run hit the host's documented intermittent wedge) |
| Qwen4-35B-A3B | `strata-q4lite` (q4_lite) | Q8_0, converted per `QWEN4_35B.md` (split -> pack -> 40x256 profile) | loads + generates on 4x MI50, **decode 30.13 tok/s**, speculative decode + adaptive expert tier active |
| Inkling-2-Mini | `strata-inkling` | Q8_0 GGUF | **`[selfcheck] PASS backend=hip`** on gfx906 |

The main engine and all patches build clean on the new base (0 error lines). The Qwen4 prefill in that run is for a
4-token smoke prompt (cold); `docs/QWEN4_35B.md` measures 2,550-4,756 tok/s prefill on real prompts.

## How it is built and run

The engines come from `engine/src/nemochonk/hip`, a standalone CMake project; the gfx906 build that produced the
binaries above is:

```sh
cmake -S engine/src/nemochonk/hip -B build-nc -G Ninja -DNC_HIP_ARCH=gfx906 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$ROCM_ROOT" -DCMAKE_HIP_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++" ...
cmake --build build-nc --target ncx strata-nemochonk
# -> build-nc/strata-nemochonk    (the ncx .strata runtime; CMake target `ncx`)
# -> build-nc/strata-nemochonk-pr (the GGUF/safetensors engine)
```

Folding this into `gfx906-patches/Dockerfile` as an image build step is a **follow-up**: the ncx runtime's final link
is very slow under gfx906 (LTO codegen over the modern kernel sources - it ran for a long time and the image build did
not complete here), so it is not yet a practical image step; the engines themselves are built and verified as above.
To serve:

```sh
# GGUF (unsloth Q8) through the native engine, OpenAI-compatible:
strata-nemochonk-pr --model /models/NemoChonk-...-UD-Q8_K_XL-00001-of-00002.gguf --gpu-ids 0,1 --port 8081
# .strata pack through the ncx runtime, Strata --serve line protocol:
strata-nemochonk --serve --model /models/NemoChonk-Nano-95B-A7B-Ultra.strata --gpu-ids 0,1
```

The fork's `generate-run-config.py` does not yet route a NemoChonk GGUF to these engines (it routes by
`general.architecture`; NemoChonk would need a `nemochonk` branch) — wiring that into the serve entrypoint is the
natural follow-up; the engines themselves are built, verified, and runnable as above.