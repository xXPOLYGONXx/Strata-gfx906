#!/bin/sh
# bench-gfx906.sh - one command to re-measure a model on this host's gfx906 cards, with the clocks printed first.
#
#   gfx906-patches/bench-gfx906.sh flash-next          # Qwen3.8-Flash-Next-Q8_0, four cards
#   gfx906-patches/bench-gfx906.sh qwen4               # Qwen4-35B-A3B-Q8_0 (trunk view), two cards
#   gfx906-patches/bench-gfx906.sh inkling             # Inkling-2-Mini-UD-Q8_K_XL, one card
#   gfx906-patches/bench-gfx906.sh flash-next --keep   # leave the container up afterwards
#
# It prints the DPM level and the current/max sclk and mclk of every card BEFORE it starts (a card at 350 MHz HBM of
# 1000 makes every number below it a third of what the silicon can do - see REFERENCE.md, "The cards are not at their
# clocks"), starts one container, waits for /v1/models with a bounded timeout, sends a fixed sequence of requests with
# a per-request cap, prints each response's own timings, and stops the container.
#
# Nothing here needs root.  Forcing the clocks does:  sudo gfx906-patches/gpu-performance-mode.sh --set
#
# Overridable: IMAGE (strata-gfx906:0.2.34), CONTAINER_ENGINE (docker, else podman), MODELS_DIR, DOWNLOADS_DIR,
# DATA_DIR, Q4_ENGINE (an engine to mount over the image's strata-q4lite, for testing a rebuild), READY_TIMEOUT (600),
# REQ_TIMEOUT (90).
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(CDPATH= cd -- "$HERE/.." && pwd)
PRESET=${1:-flash-next}
KEEP=0
[ "${2:-}" = "--keep" ] && KEEP=1

IMAGE=${IMAGE:-strata-gfx906:0.2.34}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
DOWNLOADS_DIR=${DOWNLOADS_DIR:-$HOME/Downloads}
DATA_DIR=${DATA_DIR:-$HOME/strata-bench}
READY_TIMEOUT=${READY_TIMEOUT:-600}
REQ_TIMEOUT=${REQ_TIMEOUT:-90}
Q4_ENGINE=${Q4_ENGINE:-}
PACK_DIR=${PACK_DIR:-}
EXPERT_PROFILE=${EXPERT_PROFILE:-}

if [ -n "${CONTAINER_ENGINE:-}" ]; then ENGINE=$CONTAINER_ENGINE
elif command -v docker >/dev/null 2>&1; then ENGINE=docker
elif command -v podman >/dev/null 2>&1; then ENGINE=podman
else echo "[X] neither docker nor podman is on the PATH" >&2; exit 1; fi

say() { printf '%s\n' "$*" >&2; }

case "$PRESET" in
    flash-next)
        MODEL_GGUF=/models/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
        MODEL_NAME=qwen3.8-flash-next-q8_0
        GPUS=${GPUS:-0,1,2,3}; CONTEXT=${CONTEXT:-8192}
        EXTRA=${EXTRA:-}
        MOUNTS=""
        ;;
    qwen4)
        # the trunk view and the neutral profile are written once, by the tools upstream ships:
        #   terminal/tools/qwen4_split_gguf.py --gguf <shard1> --out <DATA_DIR>/models/Qwen4-35B-A3B-Q8_0-trunk.gguf
        #   terminal/tools/qwen4_neutral_profile.py <DATA_DIR>/models/qwen4-neutral-profile.bin
        # Since 0.2.34 the image carries the q4_lite engine itself (/opt/strata/engine/strata-q4lite, built with
        # -DSTRATA_GEOMETRY=q4_lite); generate-run-config.py picks it for this model's shape.  Q4_ENGINE only mounts
        # a rebuild over it.
        MODEL_GGUF=/data/models/Qwen4-35B-A3B-Q8_0-trunk.gguf
        MODEL_NAME=qwen4-35b-a3b
        GPUS=${GPUS:-0,1}; CONTEXT=${CONTEXT:-4096}
        PACK_DIR=${PACK_DIR:-/data/packs/qwen4-35b-q8}   # iq_pack.py over the trunk view (HANDOFF.md 6.3)
        # the shipped expert-profile.bin is 48x512 and is refused by a 40x256 pack; the neutral profile is it (6.3)
        EXPERT_PROFILE=${EXPERT_PROFILE:-/data/models/qwen4-neutral-profile.bin}
        EXTRA=${EXTRA:---ple-gguf /downloads/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf --kv fp16}
        [ -f "$DATA_DIR/models/Qwen4-35B-A3B-Q8_0-trunk.gguf" ] || { say "[X] no trunk view at $DATA_DIR/models/Qwen4-35B-A3B-Q8_0-trunk.gguf (qwen4_split_gguf.py writes it; HANDOFF.md 6.3)"; exit 1; }
        MOUNTS="-v $DATA_DIR/models:/data/models:ro,z"
        [ -n "${Q4_ENGINE:-}" ] && [ -x "$Q4_ENGINE" ] && MOUNTS="$MOUNTS -v $Q4_ENGINE:/opt/strata/engine/strata-q4lite:ro,z"
        ;;
    inkling)
        # strata-inkling reads the GGUF natively: no pack, no trunk view.  23 GB of weights on one 32 GiB card.
        MODEL_GGUF=/models/Inkling-2-Mini-UD-Q8_K_XL.gguf
        MODEL_NAME=inkling-2-mini
        GPUS=${GPUS:-0}; CONTEXT=${CONTEXT:-8192}
        EXTRA=${EXTRA:-}
        MOUNTS=""
        ;;
    *) say "[X] unknown preset '$PRESET' (flash-next | qwen4 | inkling)"; exit 2 ;;
esac

say "== the cards, before anything runs"
"$HERE/gpu-performance-mode.sh" >&2 || true
say ""

mkdir -p "$DATA_DIR"
NAME=bench-$PRESET
"$ENGINE" rm -f "$NAME" >/dev/null 2>&1 || true

PORT=${PORT:-8088}
say "== starting $PRESET on cards $GPUS (image $IMAGE, port $PORT)"
# shellcheck disable=SC2086
"$ENGINE" run -d --name "$NAME" \
    --security-opt label=disable --security-opt seccomp=unconfined \
    --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=8388608:8388608 \
    -v "$MODELS_DIR":/models:ro,z -v "$DOWNLOADS_DIR":/downloads:ro,z -v "$DATA_DIR":/data:z \
    $MOUNTS \
    -e MODEL_GGUF="$MODEL_GGUF" -e MODEL_NAME="$MODEL_NAME" -e GPUS="$GPUS" -e CONTEXT="$CONTEXT" \
    -e PACK_DIR="$PACK_DIR" -e EXPERT_PROFILE="$EXPERT_PROFILE" -e STRATA_CONFIG_RESET=1 -e EXTRA_ARGS="$EXTRA" \
    -p "127.0.0.1:$PORT:8080" "$IMAGE" >/dev/null

cleanup() { [ "$KEEP" = "1" ] || "$ENGINE" rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

KEYFILE=$DATA_DIR/state/api-key
i=0
while [ "$i" -lt "$READY_TIMEOUT" ]; do
    sleep 10; i=$((i + 10))
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
        -H "Authorization: Bearer $(cat "$KEYFILE" 2>/dev/null || echo x)" "http://127.0.0.1:$PORT/v1/models" || echo 000)
    [ "$code" = "200" ] && break
    [ $((i % 60)) = 0 ] && say "  still starting (${i}s) ..."
done
if [ "$code" != "200" ]; then
    say "[X] not ready after ${READY_TIMEOUT}s.  The engine's last lines:"
    tail -5 "$DATA_DIR/logs/strata.log" 2>/dev/null >&2 || true
    say "    the clocks above and REFERENCE.md's 'The cards are not at their clocks' are the first things to check."
    exit 1
fi
say "== ready after ${i}s; sending the request sequence (cap ${REQ_TIMEOUT}s each)"

# Sample the clocks WHILE the requests run.  An idle reading proves nothing: DPM is supposed to sit low with no work
# and ramp under load, so the question is what sclk/mclk do during decode, not what they do before it.
CLKLOG=$DATA_DIR/clocks-during-run.tsv
: > "$CLKLOG"
(
    while :; do
        for d in /sys/class/drm/card[0-9]*; do
            [ -f "$d/device/pp_dpm_sclk" ] || continue
            [ "$(cat "$d/device/vendor" 2>/dev/null)" = "0x1002" ] || continue
            printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$(basename "$d")" \
                "$(cat "$d/device/gpu_busy_percent" 2>/dev/null || echo -1)" \
                "$(grep '\*' "$d/device/pp_dpm_sclk" 2>/dev/null | tr -dc '0-9')" \
                "$(grep '\*' "$d/device/pp_dpm_mclk" 2>/dev/null | tr -dc '0-9')" >> "$CLKLOG"
        done
        sleep 5
    done
) &
SAMPLER=$!

PORT="$PORT" KEYFILE="$KEYFILE" MODEL="$MODEL_NAME" REQ_TIMEOUT="$REQ_TIMEOUT" python3 - <<'PY'
import json, os, time, urllib.request
port, key = os.environ["PORT"], open(os.environ["KEYFILE"]).read().strip()
model, cap = os.environ["MODEL"], int(os.environ["REQ_TIMEOUT"])
long_text = "Strata is an inference engine for large mixture-of-experts language models. " * 120
def ask(prompt, n, label):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": n, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=cap) as r:
            d = json.load(r)
    except Exception as e:
        print(f"{label:22s} TIMEOUT/ERR after {time.time()-t0:.0f}s ({type(e).__name__})", flush=True)
        return
    t, c = d.get("timings", {}), d["choices"][0]
    m = c["message"]
    print(f"{label:22s} prompt {t.get('prompt_n'):5d} @ {t.get('prompt_per_second',0):7.1f} tok/s | "
          f"decode {t.get('predicted_n'):4d} @ {t.get('predicted_per_second',0):6.1f} tok/s | "
          f"wall {time.time()-t0:5.1f}s | {c.get('finish_reason')} | content {len(m.get('content') or '')}c", flush=True)
ask("What is 17*23? Answer with the number only.", 32, "warmup")
ask("What is 17*23? Answer with the number only.", 32, "short")
ask("What is 17*23? Answer with the number only.", 32, "short (warm)")
ask("Read this.\n\n" + long_text + "\n\nReply with the single word: done", 8, "long prompt (~1875)")
ask("What is 17*23? Answer with the number only.", 32, "short after long")
ask("Write a short paragraph about the number 42.", 512, "generate 512")
ask("Explain in one sentence why the sky is blue.", 1024, "generate 1024")
PY

kill "$SAMPLER" 2>/dev/null || true
wait "$SAMPLER" 2>/dev/null || true

say ""
say "== the clocks DURING the run (max seen per card, and the busy% at that moment)"
awk -F'\t' '{ if ($4+0 > s[$2]) { s[$2]=$4+0; sb[$2]=$3 }
              if ($5+0 > m[$2]) { m[$2]=$5+0; mb[$2]=$3 }
              if ($3+0 > b[$2]) b[$2]=$3+0 }
     END { for (c in s) printf "  %-7s max sclk %4d MHz (busy %s%%)  max mclk %4d MHz (busy %s%%)  peak busy %s%%\n",
              c, s[c], sb[c], m[c], mb[c], b[c] }' "$CLKLOG" | sort >&2
say "  (the full 5 s sample is $CLKLOG)"
say "  a card whose mclk stays at its lowest level while busy is not ramping: that is the handicap to fix first."
say ""
say "== the cards, after the run"
"$HERE/gpu-performance-mode.sh" >&2 || true
[ "$KEEP" = "1" ] && say "[i] container $NAME left running on port $PORT (--keep)"
