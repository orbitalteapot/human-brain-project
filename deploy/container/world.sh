#!/bin/sh
# The Godot world server in its container (deploy/container/Dockerfile.world): the house, the
# people, light and physics, and the being's eyes. HBP_RENDER says how it renders:
#   gpu       Xvfb + VirtualGL's EGL back end: OpenGL on the NVIDIA GPU, no X server on it
#   cpu       Xvfb + Mesa llvmpipe: the same in software (tests, a PC without a GPU)
#   host      the desktop's own X server (DISPLAY and its socket given): Vulkan, Forward+
#   headless  no views (the being then sees nothing)
# Its tokens, visitors file and household are its own volume's (/srv/hbp/world: ./hbp
# provisions them); WORLD_ARGS adds options (--asr http://gpu-pc:8300/v1 --library ...).
# The house is kept there too (house-state.json: the garden, where things were left, the doors
# and lamps, where the people and the being were; world/realistic/scripts/house_state.gd), so a
# rebuild, a crash or a power cut does not make it forget; a stop asks the world to keep it
# first (keep_house).
set -eu
CODE=/opt/hbp/code
PROJECT="$CODE/world/realistic"
HOME=/srv/hbp/world
export HOME
umask 077
# Mesa's shader cache (its CPU renderer compiles shaders for the CPU it runs on) in the
# container's own /tmp, new at every start, never in the world's volume: a world moved to
# another PC, or a machine whose CPU changed, would run code compiled for another CPU (Godot
# dies on "Illegal instruction"), and the nightly backup would carry it. One an older world
# left in the volume goes.
MESA_SHADER_CACHE_DIR=/tmp/mesa-shader-cache
export MESA_SHADER_CACHE_DIR
rm -rf "$HOME/.cache/mesa_shader_cache"
GODOT="$(python "$PROJECT/get_godot.py" --print)"
[ -x "$GODOT" ] || { echo "[world] no Godot in this image (./hbp build --role world)" >&2; exit 1; }
mkdir -p "$HOME/godot-import"
STATE="$HOME/house-state.json"

set -- --server --port 8800 --admin-token-file "$HOME/admin-token" \
    --being-token-file "$HOME/being-token" --visitors-file "$HOME/visitors.json" \
    --house-state "$STATE" "$@"
[ -s "$HOME/household.json" ] && set -- "$@" --household "$HOME/household.json"
[ -s /srv/hbp/world-assets/manifest.json ] && set -- "$@" --assets /srv/hbp/world-assets
# shellcheck disable=SC2086 # WORLD_ARGS is words
set -- "$@" ${WORLD_ARGS:-}

# Runs the world and waits for it. A stop (docker stop: TERM, which tini hands to this script)
# asks the world to keep the house and quit, by the file it looks for once a second beside the
# kept house (STATE.stop), and waits up to 25 s for it (compose's stop_grace_period is 30 s);
# the world's own exit status is this script's.
keep_house() {
    "$@" &
    world=$!
    trap 'echo "[world] stopping: the house is kept first" >&2; : >"$STATE.stop"' TERM INT
    status=0
    wait "$world" || status=$?
    if kill -0 "$world" 2>/dev/null; then
        i=0
        while kill -0 "$world" 2>/dev/null && [ "$i" -lt 250 ]; do
            i=$((i + 1))
            sleep 0.1
        done
        kill -KILL "$world" 2>/dev/null || true
        status=0
        wait "$world" || status=$?
    fi
    exit "$status"
}

xvfb() {
    rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
    Xvfb :99 -screen 0 "${HBP_SCREEN:-1280x720x24}" -nolisten tcp -noreset >/tmp/xvfb.log 2>&1 &
    i=0
    while [ ! -S /tmp/.X11-unix/X99 ]; do
        i=$((i + 1)); [ "$i" -gt 100 ] && { cat /tmp/xvfb.log >&2; echo "[world] Xvfb did not start" >&2; exit 1; }
        sleep 0.1
    done
    export DISPLAY=:99
}

mode="${HBP_RENDER:-cpu}"
echo "[world] Godot $("$GODOT" --headless --version 2>/dev/null | head -1), rendering: $mode" >&2
case "$mode" in
headless)
    keep_house "$GODOT" --headless --path "$PROJECT" -- "$@"
    ;;
cpu)
    xvfb
    export LIBGL_ALWAYS_SOFTWARE=1
    keep_house "$GODOT" --rendering-driver opengl3 --audio-driver Dummy --path "$PROJECT" -- "$@"
    ;;
gpu)
    # VirtualGL renders on the GPU through EGL (no X server on the GPU) and shows the result
    # in Xvfb; the being's eyes are read back from the GPU as before. Only NVIDIA's EGL is
    # offered to it (Mesa's software device would otherwise be a choice too): Godot's log
    # line "Using Device: ..." says which it renders on.
    nvidia=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    if [ -e "$nvidia" ]; then
        export __EGL_VENDOR_LIBRARY_FILENAMES="$nvidia"
    else
        echo "[world] WARNING: no NVIDIA EGL here (is the GPU given with the graphics capability? deploy/compose.gpu.yaml):" \
             "rendering through EGL on Mesa's CPU device instead" >&2
    fi
    xvfb
    keep_house vglrun -d "${VGL_DISPLAY:-egl}" "$GODOT" --rendering-driver opengl3 --audio-driver Dummy \
        --path "$PROJECT" -- "$@"
    ;;
host)
    [ -n "${DISPLAY:-}" ] || { echo "[world] --display host needs DISPLAY (./hbp setup world --display host)" >&2; exit 1; }
    keep_house "$GODOT" --audio-driver Dummy --path "$PROJECT" -- "$@"
    ;;
*)
    echo "[world] HBP_RENDER is gpu, cpu, host or headless, not $mode" >&2
    exit 2
    ;;
esac
