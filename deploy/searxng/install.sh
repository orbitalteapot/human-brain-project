#!/usr/bin/env bash
# The house's own SearXNG, without Docker (docs/computer.md): its own account and venv, a
# systemd unit, safe search strict, JSON on, no request logs, a Unix socket only the web
# gateway's account (hbp-web) can open.
#
#   sudo deploy/searxng/install.sh                 # on the Spark (where the gateway runs)
#   sudo deploy/searxng/install.sh --ref <commit>  # a SearXNG commit or tag you checked
#   deploy/searxng/install.sh --dry-run            # say what it would do, as anyone
#
# Run deploy/accounts.sh first (it makes hbp-web). This is the one step besides fetching
# models that downloads software from the internet: SearXNG's code (github.com/searxng)
# and its Python packages (PyPI), by you, at set-up. SearXNG then runs as hbp-searxng and
# reaches the public internet only (its unit denies the house's addresses).
set -euo pipefail

DIR=/srv/hbp/searxng
ETC=/etc/hbp/searxng
REF=""
DRY=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="https://github.com/searxng/searxng"

while [ $# -gt 0 ]; do
    case "$1" in
        --dir) DIR="$2"; shift 2 ;;
        --ref) REF="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

run() { if [ "$DRY" = 1 ]; then printf '+ %s\n' "$*"; else "$@"; fi; }
as() { local who="$1"; shift; run runuser -u "$who" -- env HOME="$DIR" "$@"; }

if [ "$DRY" != 1 ] && [ "$(id -u)" != 0 ]; then
    echo "run it as root: sudo $0" >&2
    exit 1
fi

# What SearXNG needs to build (Debian/Ubuntu names; DGX OS is Ubuntu).
run apt-get install -y git build-essential python3-dev python3-venv python3-yaml \
    libxslt-dev zlib1g-dev libffi-dev libssl-dev

id -u hbp-searxng >/dev/null 2>&1 || run useradd --system --user-group --home-dir "$DIR" \
    --shell /usr/sbin/nologin --comment "Human Brain Project (the house's SearXNG)" hbp-searxng
# The gateway, and only the gateway, may open its socket.
if id -u hbp-web >/dev/null 2>&1 || [ "$DRY" = 1 ]; then
    run usermod -a -G hbp-searxng hbp-web
else
    echo "NOTE: there is no account hbp-web yet: run deploy/accounts.sh, then this again" >&2
fi
if [ "$DRY" != 1 ] && id -nG hbp-life 2>/dev/null | tr ' ' '\n' | grep -qx hbp-searxng; then
    run gpasswd -d hbp-life hbp-searxng
fi

run install -d -o hbp-searxng -g hbp-searxng -m 0750 "$DIR"
if [ ! -d "$DIR/searxng-src/.git" ]; then
    as hbp-searxng git clone --quiet "$REPO" "$DIR/searxng-src"
fi
if [ -n "$REF" ]; then
    as hbp-searxng git -C "$DIR/searxng-src" fetch --quiet origin
    as hbp-searxng git -C "$DIR/searxng-src" checkout --quiet "$REF"
fi
[ -x "$DIR/venv/bin/python" ] || as hbp-searxng python3 -m venv "$DIR/venv"
as hbp-searxng "$DIR/venv/bin/pip" install --quiet -U pip setuptools wheel pyyaml uwsgi
as hbp-searxng sh -c "cd '$DIR/searxng-src' && '$DIR/venv/bin/pip' install --quiet --use-pep517 --no-build-isolation -e ."

# Its settings: safe search strict, JSON on, a secret key of its own (kept if there is one).
run install -d -o root -g hbp-searxng -m 0750 "$ETC"
if [ ! -e "$ETC/settings.yml" ]; then
    if [ "$DRY" = 1 ]; then
        echo "+ write $ETC/settings.yml from $HERE/settings.yml, with a new secret key"
    else
        key="$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')"
        sed "s/REPLACED-BY-INSTALL/$key/" "$HERE/settings.yml" > "$ETC/settings.yml"
        chown root:hbp-searxng "$ETC/settings.yml"
        chmod 0640 "$ETC/settings.yml"
    fi
fi
run install -o root -g hbp-searxng -m 0640 "$HERE/uwsgi.ini" "$ETC/uwsgi.ini"

run install -o root -g root -m 0644 "$HERE/hbp-searxng.service" /etc/systemd/system/hbp-searxng.service
run systemctl daemon-reload
cat <<EOF

Done. Start it, then check it from the gateway's side:
  sudo systemctl enable --now hbp-searxng.service
  sudo systemctl restart hbp-web-gateway.service
  python -m world.web_gateway search "how do clouds form"      # as yourself (the owner)
  python system_check.py --role spark                           # "web gateway" and "searxng"
EOF
