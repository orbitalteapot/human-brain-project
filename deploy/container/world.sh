#!/bin/sh
# The Godot world server in its container (deploy/container/Dockerfile.world): the house, the
# people, light and physics, and the being's eyes. HBP_RENDER says how it renders:
#   gpu       Xvfb + VirtualGL's EGL back end: OpenGL on the NVIDIA GPU, no X server on it
#   cpu       Xvfb + Mesa llvmpipe: the same in software (tests, a PC without a GPU)
#   host      the desktop's own X server (DISPLAY and its socket given): Vulkan, Forward+
#   headless  no views (the being then sees nothing)
# Its tokens, visitors file and household are its own volume's (/srv/hbp/world: ./hbp
# provisions them); WORLD_ARGS adds options (--asr http://gpu-pc:8300/v1 --library ...).
set -eu
CODE=/opt/hbp/code
PROJECT="$CODE/world/realistic"
HOME=/srv/hbp/world
export HOME
umask 077
GODOT="$(python "$PROJECT/get_godot.py" --print)"
[ -x "$GODOT" ] || { echo "[world] no Godot in this image (./hbp build --role world)" >&2; exit 1; }
mkdir -p "$HOME/godot-import"

set -- --server --port 8800 --admin-token-file "$HOME/admin-token" \
    --being-token-file "$HOME/being-token" --visitors-file "$HOME/visitors.json" "$@"
[ -s "$HOME/household.json" ] && set -- "$@" --household "$HOME/household.json"
[ -s /srv/hbp/world-assets/manifest.json ] && set -- "$@" --assets /srv/hbp/world-assets
# shellcheck disable=SC2086 # WORLD_ARGS is words
set -- "$@" ${WORLD_ARGS:-}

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
    exec "$GODOT" --headless --path "$PROJECT" -- "$@"
    ;;
cpu)
    xvfb
    export LIBGL_ALWAYS_SOFTWARE=1
    exec "$GODOT" --rendering-driver opengl3 --audio-driver Dummy --path "$PROJECT" -- "$@"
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
    exec vglrun -d "${VGL_DISPLAY:-egl}" "$GODOT" --rendering-driver opengl3 --audio-driver Dummy \
        --path "$PROJECT" -- "$@"
    ;;
host)
    [ -n "${DISPLAY:-}" ] || { echo "[world] --display host needs DISPLAY (./hbp setup world --display host)" >&2; exit 1; }
    exec "$GODOT" --audio-driver Dummy --path "$PROJECT" -- "$@"
    ;;
*)
    echo "[world] HBP_RENDER is gpu, cpu, host or headless, not $mode" >&2
    exit 2
    ;;
esac
