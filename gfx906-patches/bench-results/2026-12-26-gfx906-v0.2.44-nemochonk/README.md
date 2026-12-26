# gfx906 v0.2.44 and NemoChonk verification

Date: 2026-12-26
Branch worktree: `Strata-gfx906-nemochonk-v0.2.44`
Upstream pin: `v0.2.44`, commit `464a7bde8c67caf98a65a971fa8bc9856720941c`
Hardware used for the model checks: four AMD Instinct MI60 (gfx906) cards; the short Qwen/Inkling checks used one card.

This report covers only the v0.2.44/gfx906 update and the NemoChonk work. The unrelated Glimmer experiment in the
original dirty checkout is not part of this branch or this report.

## Static verification

The complete no-GPU/no-Docker check passed after the final script and routing edits:

```sh
PYTHON=/path/to/python-with-regex-and-yaml \
  gfx906-patches/verify-container-files.sh
```

It checked that all patches apply to a clean v0.2.44 tree and that a second application is a no-op, parsed the shell,
Python and compose files, and generated configs for DeepSeek, Qwen, Inkling and NemoChonk. The final log is
`/tmp/gfx906-verify-v0244-nemochonk-final.log` on the test host.

## Build and version checks

| Target | Result |
| --- | --- |
| `strata` | `strata 0.1.96` |
| q4_lite `strata` | `strata 0.1.96` |
| `strata-dsv41` | `strata-dsv41 0.1.96 build vendored-0.1.59` |
| `strata-inkling` | `strata-inkling 0.1.83` |
| `strata-device --list-devices` | four MI60 devices reported |
| standalone native NemoChonk HIP binary | `strata-nemochonk 0.1.96` (the output file is `strata-nemochonk-pr`) |

The main and q4_lite targets were rebuilt after the final patch application; Ninja reported no remaining work because
the last patch only changes the Python tokenizer reader. The standalone NemoChonk target was configured and compiled
against the patched tree with `NC_HIP_ARCH=gfx906`, and its shared libraries resolve.

The full container image build also completed successfully as `strata-gfx906:0.2.44` (image ID
`fd4c8f41dc3fa76ab8575e13fc420b1e4b007ec0934f8097404f1a3f5db128e8`). Its build log is
`/tmp/strata-gfx906-v0244-image-build.log`; the main build reported zero error lines, and the q4_lite and NemoChonk
stages both completed. The image contains `/opt/strata/engine/strata-nemochonk-pr` and the patched
`tekken-num3` tokenizer reader.

Upstream's standalone HIP CMake file gives the native target the output name `strata-nemochonk-pr`; the ncx target is
named `strata-nemochonk`. The Dockerfile, run-config generator, entrypoint and benchmark script all select the native
`-pr` binary for native GGUF serving.

## Image-level NemoChonk checks

Using the built image and the real Nano GGUF mounted at `/models:ro`:

- `config --print` selected `strata-nemochonk-pr`, generated native-GGUF arguments, and extracted the tokenizer with
  the patched reader.
- `info` returned the expected NemoChonk architecture and shard information with exit status 0.
- A short `serve` run loaded the model on one MI60 and a request to `/v1/chat/completions` returned a valid
  four-token completion (19 prompt tokens, 4 completion tokens). The model-side profile hash was unchanged.

Logs and outputs: `/tmp/strata-gfx906-v0244-image-config.json`,
`/tmp/strata-gfx906-v0244-image-config.log`, `/tmp/strata-gfx906-v0244-image-info.log`, and
`/tmp/strata-gfx906-v0244-image-chat.json`.

## Functional model checks

These are short functional smoke tests, not throughput benchmarks.

### Qwen3.8 and Qwen4

The final Qwen3.8 invocation used the local `q8_0` pack, shard 1 as `--native`, shard 3 as `--ple-gguf`,
`--tokens 1,2,3 --max-new 1 --spec 3 --expert-cache 256 --mmap-experts --gpu 0`, with
`STRATA_WINDOW_WARM=0`. It reached `session is up (engine 0.1.96)` and generated token `16`.

The q4_lite invocation used the local `qwen4` pack, `qwen4-trunk40.gguf`, shard 2 as `--ple-gguf`,
`--tokens 1,2,3 --max-new 1 --spec 3 --expert-cache 256 --kv fp16 --mmap-experts --gpu 0`. It reached engine 0.1.96
and generated token `3`.

Logs: `/tmp/strata-qwen38-v0244-smoke-final.log` and `/tmp/strata-qwen4-v0244-smoke-final.log`.

### Inkling2

The native self-check passed on one MI60:

```text
[selfcheck] PASS backend=hip (AMD Instinct MI60 / MI50, gfx906, 60 CUs, eff=31.98 GiB, chunk<=8192)
```

The final 128-token-prompt / 4-token generation benchmark completed at **45.5 tok/s decode** (95.0 prefill tokens/s).
The supplied `dspark-Inkling-2-Mini-Q8_0.gguf` lacks `fuse_weight`, so drafting was disabled; no dspark drafting claim
is made. Logs: `/tmp/strata-inkling2-v0244-selfcheck-final.log` and
`/tmp/strata-inkling2-v0244-bench-final.log`.

### DeepSeek 4.1

`strata-dsv41` builds, reports `0.1.96 build vendored-0.1.59`, and displays `--help`. There is no usable local
DeepSeek-V4.1 model in this environment, so **end-to-end ds4.1 generation was not tested and is not claimed**.

## NemoChonk configuration and diagnosis

The generated native-GGUF config uses:

```text
--model SHARD --ctx CONTEXT --chunk 1024 --promote 0 \
--expert-profile auto --kv bf16 [--gpu-ids CSV]
```

`PROMOTE=0` is the safe default in the container config and `bench-nemochonk.sh`; `PROMOTE=3` remains available as an
explicit opt-in. `auto` resolves a directory model to `MODEL_DIR/nemochonk.eprof`, or a single GGUF shard to
`SHARD.gguf.eprof`, when that file exists. An explicit `EXPERT_PROFILE` path or `off` overrides it.

The controlled Flash comparison used the same native engine and settings, changing only the profile:

| Flash, four GPUs, 64 generated tokens | VRAM hit | Decode at prompt 512 | Decode at prompt 4096 | Prefill at prompt 512 / 4096 |
| --- | ---: | ---: | ---: | ---: |
| `--expert-profile off` | about 50% | 9.66 tok/s | 9.49 tok/s | 40.12 / 44.49 tok/s |
| explicit copy of the supplied `nemochonk.eprof` | about 94% | **17.27 tok/s** | **17.07 tok/s** | **48.53 / 53.71 tok/s** |

The profile therefore explains most of the slow Flash configuration: it raises the VRAM hit rate from about 50% to
about 94% and approximately doubles decode in that controlled run. Dynamic promotion is a separate problem: its
load-time host-memory allocation was killed by the host OOM killer. This branch avoids that path by default; it does
not claim to fix the engine's dynamic-promotion allocator.

For reproducibility, the controlled profile was copied to `/tmp/nemochonk-flash-v0244.eprof` (the actual filename uses
`nemochonk`, without a space). Do not use a writable model-side `auto` profile as a fixed A/B input: `NcEngine::unload()`
merges observed counts and writes the profile back. A final auto-profile run confirmed `eprof=1` and about 94% VRAM
hits, but its profile hash changed on unload, so its throughput is not comparable with the controlled table. The
container mounts models read-only at `/models:ro`, which prevents that mutation; an explicit profile copy is the other
safe way to reproduce a run. The original Flash model-side profile was restored after the test.

### Nano benchmark

Two four-GPU runs are recorded because decode varies between runs. Both had all **14336/14336 experts VRAM-resident**
and zero host experts.

| Nano run | Prompt 512 prefill / decode | Prompt 4096 prefill / decode | Configuration |
| --- | ---: | ---: | ---: |
| earlier run | 167.84 / 36.76 tok/s | 227.43 / 34.77 tok/s | chunk 4096, `eprof=1` |
| final safe-default run | 152.27 / 35.97 tok/s | 224.66 / 33.40 tok/s | `--promote 0 --expert-profile auto`, chunk 4096, context 400000 |

The final safe-default command was:

```sh
strata-nemochonk-pr \
  --model /home/jamie/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  --ctx 400000 --gpu-ids 0,1,2,3 --promote 0 --expert-profile auto \
  --chunk 4096 --kv bf16 --bench --pp 512,4096 --tg 64 --repeats 1
```

Log: `/tmp/nemochonk-nano-v0244-auto-bench.log`.

The writable model-side Nano `auto` profile was refreshed by an earlier direct-engine test before the read-only
container test. No original backup was available to restore it; subsequent image tests used `/models:ro` and left
its current hash unchanged (`179df3e292eff99410aa8e8c4be0070347ebd97b4ef00f6e5849c011e83f4d1f`).

### Flash auto-profile smoke run

The final native binary also completed a four-GPU auto-profile run with `--promote 0`, `eprof=1`, and about 94% VRAM
hits. Its 64-token results were 27.59/6.56 tok/s at prompt 512 and 53.91/15.35 tok/s at prompt 4096, but the writable
profile was refreshed during that run (see above), so these numbers are retained as a smoke result, not as the controlled
performance estimate. Log: `/tmp/nemochonk-flash-v0244-auto-final-bench.log`.

## Reproduce

Build the standalone native engine from `strata/engine/src/nemochonk/hip` with `NC_HIP_ARCH=gfx906`, then use
`gfx906-patches/bench-nemochonk.sh`. Set `NC_ENGINE` to the resulting `strata-nemochonk-pr`, set `NANO_MODEL` and
`FLASH_MODEL`, and use a read-only model mount or an explicit profile copy for controlled measurements. The script
defaults to `--promote 0`, `--expert-profile auto`, `--kv bf16`, and writes one complete log per model.

## Remaining limitations

- No usable local ds4.1 model: build/version/help checks only.
- Inkling dspark drafting is disabled because the supplied file has an unsupported layout.
- NemoChonk dynamic promotion still has the load-time host-memory OOM; it is opt-in, not the default.
- The container image was built and passed the NemoChonk config/info/serve smoke checks above; no claim is made for
  ds4.1 generation without a model.
