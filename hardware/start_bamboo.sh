#!/bin/bash
# Launch BamboID on the Raspberry Pi display, with a CPU max-freq cap to
# prevent brown-outs / undervolt shutdowns during DINO inference on weak PSUs.
#
# Pass --no-gl to skip OpenGL preview (debugging over SSH).
# Override the cap with:  BAMBOID_CPU_MAX_KHZ=1500000 bash start_bamboo.sh
# Override min floor with: BAMBOID_CPU_MIN_KHZ=800000 bash start_bamboo.sh
#
# On first run this script writes /etc/sudoers.d/bamboid-cpufreq so subsequent
# launches can cap the CPU without prompting. One-time sudo prompt only.
#
# QT_QPA_PLATFORM=xcb  — force Qt to use XWayland (X11 backend) instead of
#   native Wayland.  RPi OS Bookworm sets WAYLAND_DISPLAY in the environment,
#   so Qt would otherwise pick the Wayland backend even with DISPLAY=:0 set.
#   Under the Wayland backend, QtVirtualKeyboard cannot run client-side and
#   prints the "not supported at client side" warning.  Using the XCB backend
#   routes the app through XWayland where QT_IM_MODULE=qtvirtualkeyboard works
#   normally and the on-screen keyboard pops up on text-field focus.

set -u

CPUFREQ_DIR=/sys/devices/system/cpu/cpu0/cpufreq
CAP_KHZ="${BAMBOID_CPU_MAX_KHZ:-1600000}"
MIN_KHZ="${BAMBOID_CPU_MIN_KHZ:-1000000}"
SUDOERS=/etc/sudoers.d/bamboid-cpufreq

# ── 1. One-time sudoers bootstrap ─────────────────────────────────────
if [[ ! -f "$SUDOERS" ]]; then
    echo "[bamboid] First-run setup: granting passwordless sudo for cpufreq writes." >&2
    echo "[bamboid] You'll be prompted for your sudo password ONCE." >&2
    if sudo tee "$SUDOERS" >/dev/null <<EOF
$USER ALL=(root) NOPASSWD: /usr/bin/tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu1/cpufreq/scaling_max_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu2/cpufreq/scaling_max_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu1/cpufreq/scaling_min_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu2/cpufreq/scaling_min_freq, \\
                           /usr/bin/tee /sys/devices/system/cpu/cpu3/cpufreq/scaling_min_freq
EOF
    then
        sudo chmod 0440 "$SUDOERS"
        if ! sudo visudo -c -f "$SUDOERS" >/dev/null; then
            echo "[bamboid] sudoers validation failed; removing drop-in." >&2
            sudo rm -f "$SUDOERS"
        fi
    else
        echo "[bamboid] sudoers install failed; cap will be skipped." >&2
    fi
fi

# ── 2. Cap apply + restore-on-exit ────────────────────────────────────
SKIP_CAP=
AVAILABLE=$(cat "$CPUFREQ_DIR/scaling_available_frequencies" 2>/dev/null || echo "")

# Snap CAP_KHZ down to the nearest available step ≤ CAP_KHZ.
# Stock Pi 5 Bookworm typically exposes only 1500000 and 2400000, so a
# request for 1800000 will snap to 1500000 rather than silently no-op.
if [[ -n "$AVAILABLE" ]]; then
    BEST=
    for f in $AVAILABLE; do
        if (( f <= CAP_KHZ )) && (( f > ${BEST:-0} )); then
            BEST=$f
        fi
    done
    if [[ -z "$BEST" ]]; then
        echo "[bamboid] WARN: no available freq <= $CAP_KHZ ($AVAILABLE) -- skipping cap" >&2
        SKIP_CAP=1
    elif [[ "$BEST" != "$CAP_KHZ" ]]; then
        echo "[bamboid] $CAP_KHZ kHz not available; snapping down to $BEST kHz (available: $AVAILABLE)" >&2
        CAP_KHZ=$BEST
    fi
fi

ORIG_MAX=$(cat "$CPUFREQ_DIR/scaling_max_freq" 2>/dev/null || echo "")
ORIG_MIN=$(cat "$CPUFREQ_DIR/scaling_min_freq" 2>/dev/null || echo "")

restore_freq() {
    if [[ -n "$ORIG_MAX" && -z "$SKIP_CAP" ]]; then
        echo "$ORIG_MAX" | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq >/dev/null 2>&1
        echo "[bamboid] restored scaling_max_freq=$ORIG_MAX kHz" >&2
    fi
    if [[ -n "$ORIG_MIN" && -z "$SKIP_MIN" ]]; then
        echo "$ORIG_MIN" | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_min_freq >/dev/null 2>&1
        echo "[bamboid] restored scaling_min_freq=$ORIG_MIN kHz" >&2
    fi
}
trap restore_freq EXIT INT TERM

if [[ -z "$SKIP_CAP" && -n "$ORIG_MAX" ]]; then
    if echo "$CAP_KHZ" | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq >/dev/null 2>&1; then
        echo "[bamboid] capped scaling_max_freq=$CAP_KHZ kHz (was $ORIG_MAX)" >&2
    else
        echo "[bamboid] WARN: sudo -n tee failed -- running without cap" >&2
        ORIG_MAX=    # don't try to restore something we never set
    fi
fi

SKIP_MIN=
if [[ -z "$ORIG_MIN" ]]; then
    SKIP_MIN=1
elif echo "$MIN_KHZ" | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_min_freq >/dev/null 2>&1; then
    echo "[bamboid] set scaling_min_freq=$MIN_KHZ kHz (was $ORIG_MIN)" >&2
else
    echo "[bamboid] WARN: could not set scaling_min_freq -- skipping min floor" >&2
    SKIP_MIN=1
    ORIG_MIN=
fi

# ── 3. Launch ─────────────────────────────────────────────────────────
DISPLAY=:0 QT_QPA_PLATFORM=xcb QT_IM_MODULE=qtvirtualkeyboard \
    python3 bamboo_app.py "$@"
