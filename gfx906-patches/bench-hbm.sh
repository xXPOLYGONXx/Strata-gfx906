#!/bin/sh
# bench-hbm.sh - measure one card's achievable HBM read bandwidth, and watch its clocks while it runs.
#
#   gfx906-patches/bench-hbm.sh [seconds] [card]      # default 30 s, card 0
#
# Why: "the MI50 has fast HBM, why is decode slow?" is answerable only with a number.  This streams 2 GiB of floats
# through a kernel for N seconds and reports GB/s, while sampling sclk/mclk/busy so the reading can be tied to the
# clocks the card actually ran at.  On the MI60 host this fork was measured on: 772.5 GB/s, sclk 1725 MHz (max),
# mclk 1000 MHz (max) - i.e. DPM ramps correctly and the earlier idle reading of 930/350 was just idle.
#
# It compiles bench/hbm-bandwidth.hip with the ROCm clang inside the builder image (strata-build:<tag>, the `builder`
# stage of gfx906-patches/Dockerfile), so it needs no toolchain on the host.  Override IMAGE / BUILDER / HIP_ARCH.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SECS=${1:-30}
CARD=${2:-0}
BUILDER=${BUILDER:-strata-build:0.2.29}
ARCH=${HIP_ARCH:-gfx906}
if command -v docker >/dev/null 2>&1; then E=docker; elif command -v podman >/dev/null 2>&1; then E=podman;
else echo "[X] neither docker nor podman" >&2; exit 1; fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/strata-hbm.XXXXXX")
cleanup() { rm -rf "$WORK"; "$E" rm -f hbm-probe >/dev/null 2>&1 || true; }
trap cleanup EXIT
cp "$HERE/bench/hbm-bandwidth.hip" "$WORK/"

echo "[i] building the probe for $ARCH in $BUILDER" >&2
"$E" run -d --name hbm-probe --security-opt label=disable --device /dev/kfd --device /dev/dri \
    -v "$WORK":/probe:z "$BUILDER" sleep infinity >/dev/null
"$E" exec hbm-probe sh -c ". /opt/rocm/.strata-rocm-info; \"\$STRATA_HIP_COMPILER\" -x hip --offload-arch=$ARCH \
    --rocm-path=/opt/rocm --rocm-device-lib-path=\"\$STRATA_ROCM_DEVICE_LIBS\" -O3 -o /probe/probe /probe/hbm-bandwidth.hip" \
    >/dev/null 2>&1 || { echo "[X] the probe did not compile" >&2; exit 1; }

# the sysfs card node is not the HIP ordinal: find it by PCI bus id ordering, or take CARD as the sysfs index
SYS=/sys/class/drm/card$((CARD + 1))
[ -d "$SYS/device" ] || SYS=$(ls -d /sys/class/drm/card[0-9]* | sed -n "$((CARD + 1))p")
echo "[i] running ${SECS}s on HIP device $CARD, watching $(basename "$SYS")" >&2
(
    "$E" exec -e HIP_VISIBLE_DEVICES="$CARD" -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e LD_LIBRARY_PATH=/opt/rocm/lib \
        hbm-probe /probe/probe "$SECS" > "$WORK/result" 2>&1
) &
RUN=$!
while kill -0 "$RUN" 2>/dev/null; do
    printf '  busy=%s%% sclk=%s mclk=%s\n' \
        "$(cat "$SYS/device/gpu_busy_percent" 2>/dev/null || echo ?)" \
        "$(grep '\*' "$SYS/device/pp_dpm_sclk" 2>/dev/null | tr -d ' ')" \
        "$(grep '\*' "$SYS/device/pp_dpm_mclk" 2>/dev/null | tr -d ' ')"
    sleep 5
done
wait "$RUN" || true
echo "== result"
cat "$WORK/result"
