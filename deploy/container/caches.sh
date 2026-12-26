# shellcheck shell=sh
# caches: the folder each cache variable of deploy/caches.env names in this process's environment
# (./hbp gives each container that loads torch or CUDA its env file), made now where the account
# may, so that no library falls back to a folder it cannot make; one it cannot make is said.
# Sourced by entry.sh, which sets ${CODE}.
caches() {
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in ''|'#'*) continue ;; esac
        eval "folder=\${${line%%=*}:-}"
        if [ -n "$folder" ] && ! mkdir -p "$folder" 2>/dev/null; then
            printf '%s\n' "[caches] cannot make $folder (${line%%=*}): that library's cache is not kept" >&2
        fi
    done < "${CODE:-/opt/hbp/code}/deploy/caches.env"
}
