#!/usr/bin/env bash
# bench-nemochonk.sh - reproducible native-GGUF NemoChonk benchmarks on gfx906.
#
# The engine is the standalone HIP build (engine/src/nemochonk/hip), not the
# main CUDA-only strata target.  Dynamic LRU promotion is off by default: on
# Flash-sized models its host promotion arena can exhaust RAM.  The profile is
# auto by default, so a sibling nemochonk.eprof (or SHARD.gguf.eprof) is used
# when present; pass EXPERT_PROFILE=off only for a deliberate A/B comparison.
# The engine can refresh a writable profile on unload. Use a read-only model
# mount or an explicit profile copy when comparing runs.
#
#   NC_ENGINE=/path/strata-nemochonk-pr gfx906-patches/bench-nemochonk.sh
#   NANO_MODEL=/models/nano.gguf FLASH_MODEL=/models/flash \
#     GPUS=0,1,2,3 CONTEXT=8192 NC_ENGINE=/path/strata-nemochonk-pr \
#     gfx906-patches/bench-nemochonk.sh
#
# Optional: SKIP_NANO=1, SKIP_FLASH=1, PP=512,4096, TG=64, REPEATS=1,
# CHUNK=1024, OUT=/tmp/nemochonk-bench.  Each run leaves its complete log.
set -euo pipefail

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
NC_ENGINE=${NC_ENGINE:-${STRATA_ENGINE_NEMOCHONK:-strata-nemochonk-pr}}
NANO_MODEL=${NANO_MODEL:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}
FLASH_MODEL=${FLASH_MODEL:-$HOME/models/NemoChonk-Flash-422B-MXFP4-GGUF}
GPUS=${GPUS:-}
CONTEXT=${CONTEXT:-8192}
CHUNK=${CHUNK:-1024}
PP=${PP:-512,4096}
TG=${TG:-64}
REPEATS=${REPEATS:-1}
EXPERT_PROFILE=${EXPERT_PROFILE:-auto}
OUT=${OUT:-/tmp/nemochonk-bench}

if [ ! -x "$NC_ENGINE" ] && ! command -v "$NC_ENGINE" >/dev/null 2>&1; then
    echo "[X] NemoChonk engine not found: $NC_ENGINE (set NC_ENGINE)" >&2
    exit 2
fi
mkdir -p "$OUT"

run_one() {
    name=$1
    model=$2
    if [ ! -e "$model" ]; then
        echo "[X] $name model does not exist: $model" >&2
        return 2
    fi
    args=(--model "$model" --ctx "$CONTEXT" --chunk "$CHUNK"
          --promote 0 --expert-profile "$EXPERT_PROFILE" --kv bf16
          --bench --pp "$PP" --tg "$TG" --repeats "$REPEATS")
    if [ -n "$GPUS" ]; then
        args+=(--gpu-ids "$GPUS")
    fi
    printf '\n== %s ==\nmodel: %s\ncommand: %s %s\n' \
        "$name" "$model" "$NC_ENGINE" "${args[*]}" | tee "$OUT/$name.log"
    # pipefail makes a failed engine run stop the script rather than leaving a
    # plausible-looking but incomplete benchmark log.
    "$NC_ENGINE" "${args[@]}" 2>&1 | tee -a "$OUT/$name.log"
}

[ "${SKIP_NANO:-0}" = 1 ] || run_one nano "$NANO_MODEL"
[ "${SKIP_FLASH:-0}" = 1 ] || run_one flash "$FLASH_MODEL"
printf '\nLogs: %s\n' "$OUT"
