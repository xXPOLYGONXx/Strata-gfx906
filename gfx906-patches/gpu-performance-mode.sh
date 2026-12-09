#!/bin/sh
# gpu-performance-mode.sh - show (and with --set, force) the DPM performance level of every AMD card on this host.
#
#   gfx906-patches/gpu-performance-mode.sh                 # what the cards are doing now, no change
#   sudo gfx906-patches/gpu-performance-mode.sh --set      # force the highest DPM level on every AMD card
#   sudo gfx906-patches/gpu-performance-mode.sh --set auto # back to the driver's own scaling
#   sudo gfx906-patches/gpu-performance-mode.sh --set --profile compute   # also the COMPUTE power profile
#
# Why this exists: on the MI60 host this fork was measured on, all four cards sat at sclk 930 MHz of 1725 and
# **mclk 350 MHz of 1000** - the HBM at a third of its clock - with the level on `auto` and the BOOTUP_DEFAULT
# profile, and they did not ramp under load.  Decode is memory-bound, so that is a ~2.8x handicap on token
# generation before any kernel is considered, and it looks exactly like "the engine is slow".  The kernel log on
# that host also carries `amdgpu: Failed to send message 0x10, response 0x0` and `[powerplay] Failed to export SMU
# metrics table!`, i.e. the SMU channel the driver uses to scale clocks is failing; forcing the level is the way to
# find out whether the clocks can be moved at all.
#
# Reading needs no privileges.  Writing needs root (the sysfs files are root:root 0644), so --set is refused for a
# normal user with the command to re-run.  Nothing here is persistent: a reboot or a driver reload returns the cards
# to `auto`.  Make it permanent with a udev rule or a systemd unit if it turns out to help (REFERENCE.md says how).
set -eu

SET=0
LEVEL=high
PROFILE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --set) SET=1; shift ;;
        --set=*) SET=1; LEVEL=${1#--set=}; shift ;;
        --profile) PROFILE=${2:-}; shift 2 ;;
        --profile=*) PROFILE=${1#--profile=}; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "[X] unknown argument: $1" >&2; exit 2 ;;
    esac
done

cards=""
for d in /sys/class/drm/card[0-9]*; do
    [ -f "$d/device/power_dpm_force_performance_level" ] || continue
    [ "$(cat "$d/device/vendor" 2>/dev/null)" = "0x1002" ] || continue
    cards="$cards $d"
done
[ -n "$cards" ] || { echo "[X] no AMD card with DPM sysfs under /sys/class/drm (is amdgpu loaded?)" >&2; exit 1; }

show() {
    for d in $cards; do
        n=$(basename "$d")
        lvl=$(cat "$d/device/power_dpm_force_performance_level" 2>/dev/null || echo '?')
        s=$(grep '\*' "$d/device/pp_dpm_sclk" 2>/dev/null | tr -d ' ' || true)
        m=$(grep '\*' "$d/device/pp_dpm_mclk" 2>/dev/null | tr -d ' ' || true)
        smax=$(tail -1 "$d/device/pp_dpm_sclk" 2>/dev/null | tr -d ' ' || true)
        mmax=$(tail -1 "$d/device/pp_dpm_mclk" 2>/dev/null | tr -d ' ' || true)
        printf '  %-7s level=%-8s sclk=%-12s (max %s)  mclk=%-12s (max %s)\n' "$n" "$lvl" "${s:-?}" "${smax:-?}" "${m:-?}" "${mmax:-?}"
    done
}

echo "== before"
show

if [ "$SET" = "1" ]; then
    if [ "$(id -u)" != "0" ]; then
        echo "[X] --set writes root-owned sysfs files.  Re-run with sudo:" >&2
        echo "    sudo $0 --set${PROFILE:+ --profile $PROFILE}" >&2
        exit 1
    fi
    for d in $cards; do
        n=$(basename "$d")
        if printf '%s\n' "$LEVEL" > "$d/device/power_dpm_force_performance_level" 2>/dev/null; then
            echo "[i] $n: performance level -> $LEVEL"
        else
            echo "[!] $n: the driver refused '$LEVEL' (the SMU may not be answering; see the kernel log)" >&2
        fi
        if [ -n "$PROFILE" ] && [ -f "$d/device/pp_power_profile_mode" ]; then
            idx=$(awk -v want="$(echo "$PROFILE" | tr 'a-z' 'A-Z')" '$2 ~ want {print $1; exit}' "$d/device/pp_power_profile_mode" 2>/dev/null || true)
            if [ -n "$idx" ]; then
                printf '%s\n' "$idx" > "$d/device/pp_power_profile_mode" 2>/dev/null \
                    && echo "[i] $n: power profile -> $PROFILE ($idx)" \
                    || echo "[!] $n: the driver refused the $PROFILE profile" >&2
            else
                echo "[!] $n: no profile named $PROFILE (have: $(awk '$2 ~ /:$/ {printf "%s ", $2}' "$d/device/pp_power_profile_mode"))" >&2
            fi
        fi
    done
    echo "== after"
    show
    echo
    echo "[i] if mclk is still 350 MHz with the level on 'high', the SMU is not taking the request:"
    echo "    journalctl -k | grep -iE 'powerplay|Failed to send message' | tail"
    echo "    that is a host/driver condition, not something the engine or this container can change."
else
    echo
    echo "[i] nothing changed.  To force the highest level: sudo $0 --set"
    echo "[i] mclk well below its max is a memory-bandwidth handicap on decode: see REFERENCE.md, 'The cards are not at their clocks'."
fi
