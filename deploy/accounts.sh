#!/usr/bin/env bash
# The life under its own account, the research record under another (DGX Spark).
#
#   sudo deploy/accounts.sh --owner "$USER"                       # once; again any time (idempotent)
#   sudo deploy/accounts.sh --owner "$USER" --from ~/human-brain-project --install-units
#   deploy/accounts.sh --owner "$USER" --dry-run                  # say what it would do, as anyone
#
# The owner's decision (docs/security-review.md, H1 and M8): the life's code can change
# itself, so the life runs as an account that owns nothing of the owner's, and the record
# is written by a small process under another account that the life cannot be.
#
#   hbp-life      the life, its trainer and nights, the battery, the device coordinator.
#                 Home /srv/hbp/life (root's, 0751: it cannot rename or replace what is in
#                 it): its own clone of the code, which it reads and cannot write (the gate's,
#                 below), and in it its own checkpoints/, workspace/, corpora/, research/ (the
#                 research API's token and the page's token only) and experiments/;
#                 ~/.config/hbp (the world's being token: what it joins its world with; never
#                 the admin token), ~/.brain (its devices), ~/.cache.
#                 It cannot read the owner's home, the record, the anchors' key, or the
#                 world's admin token.
#   hbp-selfchange  the self-change gate's own process (brain/guard/gatekeeper.py,
#                 docs/self-change.md): the one account that may write the life's clone of the
#                 code, which it owns. The life asks it over /run/hbp-selfchange/selfchange.sock;
#                 it judges a change, tests it contained, commits it or not, and undoes it.
#   hbp-record    the record's writer (brain/research/recorder.py) and the daily anchor
#                 push; owns /srv/hbp/research. Home /srv/hbp/record (.ssh: the anchor key).
#   hbp-research  a group: who may read the record (the owner, the research page).
#   hbp-web       its computer's read-only web gateway (world/web_gateway.py,
#                 docs/computer.md): the one door to the internet. It owns nothing but its
#                 audit log (/var/lib/hbp-web); the life asks it over /run/hbp-web/web.sock.
#
#   /srv/hbp/code       the code the writer, the page and the anchors run, with its .venv:
#                       the owner's checkout (git clone it there); the life runs its own
#                       clone with this .venv's python, which it cannot change.
#   /srv/hbp/research   the record: hbp-record:hbp-research, folders 2750, files 0640.
#   /etc/hbp            life.env (root:hbp-life 0640: the life reads its settings and cannot
#                       change them), record.env (root:hbp-research 0640: the owner's account,
#                       where anchors go),
#                       welfare.toml (the welfare rules the writer runs), web-gateway.toml
#                       (root:hbp-web 0640), web-blocklist.txt and web-names.txt (the owner's
#                       own blocklist and names to strip; root-owned, the gateway reads them).
#
# Run it as root. It never follows a link the life could have planted: what is inside the
# life's folders is written and chmod-ed as hbp-life (runuser), ownership changed with
# chown -h. It changes nothing it does not name here, and prints every step.
set -euo pipefail

HBP_DIR=/srv/hbp
OWNER="${SUDO_USER:-}"
FROM=""
DEVICES=""
DRY=0
INSTALL_UNITS=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_HERE="$(cd "$HERE/.." && pwd)"
CODE=""

usage() {
    sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'
Options:
  --owner NAME       the owner's account (default: the one that ran sudo)
  --dir DIR          where everything lives (default /srv/hbp)
  --code DIR         the owner's checkout the services run (default DIR/code)
  --from DIR         an earlier checkout whose checkpoints/, workspace/, corpora/ and
                     research/ move here (copied only into empty places)
  --devices FILE     a device registry for the life's own ~/.brain/devices.json (the
                     devices that serve it: the GPU PC, aux phones; nothing else of yours)
  --install-units    copy deploy/systemd/system/* to /etc/systemd/system and reload
  --dry-run          print what it would do; change nothing (no root needed)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --owner) OWNER="$2"; shift 2 ;;
        --dir) HBP_DIR="$2"; shift 2 ;;
        --code) CODE="$2"; shift 2 ;;
        --from) FROM="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --install-units) INSTALL_UNITS=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

CODE="${CODE:-$HBP_DIR/code}"
RECORD="$HBP_DIR/research"
RECORD_HOME="$HBP_DIR/record"
LIFE_HOME="$HBP_DIR/life"
LIFE_REPO="$LIFE_HOME/human-brain-project"
GATE_HOME=/var/lib/hbp-selfchange
ETC=/etc/hbp
UNITS=/etc/systemd/system

say() { printf '%s\n' "$*"; }
run() {
    if [ "$DRY" = 1 ]; then printf '+ %s\n' "$*"; else "$@"; fi
}
as() {                       # as ACCOUNT command...: run it as that account, never as root
    local who="$1"; shift
    local home="$LIFE_HOME"
    [ "$who" = hbp-record ] && home="$RECORD_HOME"
    [ "$who" = hbp-selfchange ] && home="$GATE_HOME"
    run runuser -u "$who" -- env HOME="$home" "$@"
}
write_as() {                 # write_as ACCOUNT MODE PATH < content: written by that account
    local who="$1" mode="$2" path="$3"
    if [ "$DRY" = 1 ]; then printf '+ (as %s) write %s, mode %s\n' "$who" "$path" "$mode"; cat >/dev/null; return; fi
    runuser -u "$who" -- sh -c 'umask 077; tmp="$1.new.$$"; rm -f "$tmp"; cat > "$tmp" && chmod "$2" "$tmp" && mv -f "$tmp" "$1"' sh "$path" "$mode"
}
new_token() { od -An -tx1 -N24 /dev/urandom | tr -d ' \n'; }

# ------------------------------------------------------------------ checks
if [ -z "$OWNER" ]; then
    echo "whose? --owner NAME (the owner's account; run with sudo and it is the one that ran it)" >&2
    exit 2
fi
case "$OWNER" in hbp-life|hbp-record|hbp-selfchange|root) echo "--owner must be the owner's own account, not $OWNER" >&2; exit 2 ;; esac
if [ "$DRY" != 1 ] && [ "$(id -u)" != 0 ]; then
    echo "run it as root: sudo $0 --owner $OWNER ..." >&2
    exit 1
fi
if [ "$DRY" != 1 ] && ! id -u "$OWNER" >/dev/null 2>&1; then
    echo "there is no account $OWNER" >&2
    exit 1
fi
OWNER_HOME="$(getent passwd "$OWNER" | cut -d: -f6 || true)"
OWNER_HOME="${OWNER_HOME:-/home/$OWNER}"
if [ ! -x "$CODE/.venv/bin/python" ]; then
    say "NOTE: $CODE/.venv/bin/python is missing. The services run the owner's checkout there:"
    say "  sudo mkdir -p $HBP_DIR && sudo chown $OWNER: $HBP_DIR"
    say "  git clone $REPO_HERE $CODE && cd $CODE && python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    if [ "$DRY" != 1 ]; then exit 1; fi
fi
case "$CODE" in /home/*|/root/*) echo "$CODE is in a home folder, which the services cannot see (ProtectHome): clone it to $HBP_DIR/code" >&2; [ "$DRY" = 1 ] || exit 1 ;; esac

say "Owner: $OWNER ($OWNER_HOME) · code: $CODE · everything else under $HBP_DIR"

# ------------------------------------------------------------------ accounts
getent group hbp-research >/dev/null 2>&1 || run groupadd --system hbp-research
id -u hbp-life >/dev/null 2>&1 || run useradd --system --user-group --home-dir "$LIFE_HOME" \
    --shell /usr/sbin/nologin --comment "Human Brain Project (the life)" hbp-life
id -u hbp-record >/dev/null 2>&1 || run useradd --system --gid hbp-research --home-dir "$RECORD_HOME" \
    --shell /usr/sbin/nologin --comment "Human Brain Project (the research record's writer)" hbp-record
id -u hbp-web >/dev/null 2>&1 || run useradd --system --user-group --home-dir /var/lib/hbp-web \
    --shell /usr/sbin/nologin --comment "Human Brain Project (its computer's web gateway)" hbp-web
id -u hbp-selfchange >/dev/null 2>&1 || run useradd --system --user-group --home-dir "$GATE_HOME" \
    --shell /usr/sbin/nologin --comment "Human Brain Project (the self-change gate)" hbp-selfchange
run usermod -a -G hbp-research "$OWNER"
# The life is in no group that reads the record (it writes through the writer's socket).
if [ "$DRY" != 1 ] && grep -qx hbp-research <<< "$(id -nG hbp-life | tr ' ' '\n')"; then
    run gpasswd -d hbp-life hbp-research
fi

# ------------------------------------------------------------------ folders
run install -d -o root -g root -m 0755 "$HBP_DIR"
run install -d -o hbp-record -g hbp-research -m 2750 "$RECORD"
run install -d -o hbp-record -g hbp-research -m 0750 "$RECORD_HOME"
run install -d -o hbp-record -g hbp-research -m 0700 "$RECORD_HOME/.ssh"
# The life's home is root's: the life cannot rename or replace what is in it (its clone of the
# code above all); the gate's account may pass through it to that clone, and no further. Its own
# folders there are its own.
run install -d -o root -g hbp-life -m 0751 "$LIFE_HOME"
for own in .config .brain .cache; do
    run install -d -o hbp-life -g hbp-life -m 0700 "$LIFE_HOME/$own"
done
run install -d -o hbp-selfchange -g hbp-selfchange -m 0700 "$GATE_HOME"
run install -d -o root -g root -m 0755 "$ETC"

# The life's own clone of the code: its self-changes are committed here by the self-change
# gate's own process (hbp-selfchange.service), whose account owns it; the life reads it and
# cannot write it (docs/self-change.md, "The gate's own process"). The owner's checkout stays
# the owner's. Updated by the owner with (a merge commit once the life has commits of its own,
# so git needs a name for it), as the gate's account:
#   sudo -u hbp-selfchange git -C $LIFE_REPO -c user.name=Owner -c user.email=owner@localhost \
#       pull --no-rebase --no-edit
# git reads another account's repository only if the reader trusts it (safe.directory), and
# for a local clone or pull only from the reader's own ~/.gitconfig (a -c on the command
# line does not reach the side that reads $CODE): the gate's account trusts the owner's
# checkout there. umask 022: what it writes the life may read.
as hbp-selfchange sh -c 'git config --global --get-all safe.directory 2>/dev/null | grep -qxF "$1" || git config --global --add safe.directory "$1"' sh "$CODE/.git"
if [ ! -d "$LIFE_REPO/.git" ]; then
    run install -d -o hbp-selfchange -g hbp-selfchange -m 0755 "$LIFE_REPO"
    as hbp-selfchange sh -c 'umask 022; exec git clone --quiet --no-local "$1" "$2"' sh "$CODE" "$LIFE_REPO"
fi

# ------------------------------------------------------------------ an earlier checkout's data
move_in() {                  # move_in SOURCE TARGET OWNER:GROUP: copy only into an empty place
    local source="$1" target="$2" owner="$3"
    [ -n "$FROM" ] && [ -d "$source" ] || return 0
    if [ -d "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null)" ]; then
        say "kept $target as it is ($source not copied over it)"
        return 0
    fi
    say "copying $source -> $target"
    run mkdir -p "$target"
    run cp -a --reflink=auto "$source/." "$target/"
    run chown -R -h "$owner" "$target"
}
if [ -n "$FROM" ]; then
    move_in "$FROM/checkpoints" "$LIFE_REPO/checkpoints" hbp-life:hbp-life
    move_in "$FROM/workspace" "$LIFE_REPO/workspace" hbp-life:hbp-life
    move_in "$FROM/corpora" "$LIFE_REPO/corpora" hbp-life:hbp-life
    move_in "$FROM/research" "$RECORD" hbp-record:hbp-research
    if [ -e "$FROM/research/welfare.toml" ] && [ ! -e "$ETC/welfare.toml" ]; then
        run install -o root -g root -m 0644 "$FROM/research/welfare.toml" "$ETC/welfare.toml"
    fi
fi

# The folders in its clone the life writes: its own (the gate's account cannot read them). Made
# by root in the gate's clone, where only root and the gate's account can make anything.
for part in checkpoints workspace corpora research experiments; do
    run install -d -o hbp-life -g hbp-life -m 0700 "$LIFE_REPO/$part"
done
as hbp-life mkdir -p "$LIFE_HOME/.config/hbp"
as hbp-life chmod 0700 "$LIFE_HOME/.config/hbp"

# The local copy of the daily anchors (brain/research/anchor.py), beside the record, and the
# verified prefix they vouch for (brain/research/verified.py): the anchor's units may write
# these two files only.
as hbp-record touch "$RECORD/anchors.jsonl" "$RECORD/verified.jsonl"

# The record: the writer's account owns it, its readers' group reads it. Setgid folders
# make the writer share each new file with the group (record.shared_with_group). The
# visitors' join tokens (join/) stay the record account's alone: 0700, files 0600
# (deploy/record-modes.sh, read here and run as hbp-record).
run chown -R -h hbp-record:hbp-research "$RECORD"
say "modes of $RECORD as hbp-record (deploy/record-modes.sh): folders 2750, files 0640; join/ 0700, its files 0600"
as hbp-record sh -s -- "$RECORD" < "$HERE/record-modes.sh"

# ------------------------------------------------------------------ tokens
# The research token: one value, two copies. The record's (group-readable: the research
# page and the owner read it; the owner gives researchers a copy) and the life's own (its
# research API answers with it). The life cannot read the record's copy, nor anything of
# the owner's.
token=""
if [ "$DRY" != 1 ]; then
    if [ -s "$RECORD/.token" ]; then token="$(tr -d ' \n' < "$RECORD/.token")"
    elif [ -s "$FROM/research/.token" ] 2>/dev/null; then token="$(tr -d ' \n' < "$FROM/research/.token")"
    fi
fi
[ "${#token}" -ge 32 ] || token="$(new_token)"
printf '%s\n' "$token" | write_as hbp-record 0640 "$RECORD/.token"
printf '%s\n' "$token" | write_as hbp-life 0600 "$LIFE_REPO/research/.token"
token=""

# The world's being token (docs/security-review.md H5): what the life joins its world with
# (--being-token-file in /etc/hbp/life.env; world/realistic/.being-token on the world PC,
# which the owner copies to ~/.config/hbp/world-being-token). The life holds no other key to
# the world: it makes no admin call of its own, so the admin token stays the owner's, and a
# copy an earlier run of this script gave it is taken back.
being=0
for source in "$OWNER_HOME/.config/hbp/world-being-token" "$FROM/world/realistic/.being-token"; do
    if [ -s "$source" ] 2>/dev/null; then
        write_as hbp-life 0600 "$LIFE_HOME/.config/hbp/world-being-token" < "$source"
        being=1
        break
    fi
done
if [ "$being" = 0 ] && [ "$DRY" != 1 ] && [ ! -s "$LIFE_HOME/.config/hbp/world-being-token" ]; then
    say "NOTE: no being token for the life: copy world/realistic/.being-token from the world PC to"
    say "  $OWNER_HOME/.config/hbp/world-being-token (chmod 600) and run this again; it cannot join its world without it"
fi
if [ "$DRY" = 1 ] || [ -e "$LIFE_HOME/.config/hbp/world-admin-token" ]; then
    say "the life holds no admin token: removing its copy of the world's admin token, if any"
    as hbp-life rm -f "$LIFE_HOME/.config/hbp/world-admin-token"
fi

# The owner's page token (brain/interface/server.py; docs/security-review.md M10): what the
# life's page (/, /mind, the dashboard, tool approval) wants. One value, two copies, as the
# research token: the owner's (~/.config/hbp/page-token, pasted into the page) and the
# life's own (research/.page-token: its page answers with it).
page=""
if [ "$DRY" != 1 ] && [ -s "$OWNER_HOME/.config/hbp/page-token" ]; then
    page="$(tr -d ' \n' < "$OWNER_HOME/.config/hbp/page-token")"
fi
[ "${#page}" -ge 32 ] || page="$(new_token)"
run runuser -u "$OWNER" -- mkdir -p -m 0700 "$OWNER_HOME/.config/hbp"
printf '%s\n' "$page" | write_as "$OWNER" 0600 "$OWNER_HOME/.config/hbp/page-token"
printf '%s\n' "$page" | write_as hbp-life 0600 "$LIFE_REPO/research/.page-token"
page=""

# Its own device registry, if the owner gives one: the devices that serve the life.
if [ -n "$DEVICES" ]; then
    write_as hbp-life 0600 "$LIFE_HOME/.brain/devices.json" < "$DEVICES"
fi

# What stays the owner's: unreadable by others (the life cannot reach /home at all under
# ProtectHome; this keeps it so for anything else on the machine).
for private in "$OWNER_HOME/.config/hbp" "$OWNER_HOME/.brain"; do
    if [ -d "$private" ]; then run chmod go-rwx "$private"; fi
done

# ------------------------------------------------------------------ settings
if [ ! -e "$ETC/life.env" ]; then
    run install -o root -g hbp-life -m 0640 "$HERE/systemd/system/life.env.example" "$ETC/life.env"
    say "wrote $ETC/life.env from the example: edit WORLD and LIFE_ARGS (sudoedit $ETC/life.env)"
else
    # An earlier life.env gave the life the admin token's copy, taken back above: the being
    # token's copy in its place.
    old_admin="--admin-token-file $LIFE_HOME/.config/hbp/world-admin-token"
    if grep -q -- "$old_admin" "$ETC/life.env" && { [ "$being" = 1 ] || [ -s "$LIFE_HOME/.config/hbp/world-being-token" ]; }; then
        run sed -i "s#$old_admin#--being-token-file $LIFE_HOME/.config/hbp/world-being-token#" "$ETC/life.env"
        say "$ETC/life.env: the life joins with its being token now (--being-token-file), not the admin token"
    fi
    if grep -q -- '--admin-token' "$ETC/life.env"; then
        say "NOTE: $ETC/life.env still gives the life the world's admin token (--admin-token...): take it"
        say "  out of LIFE_ARGS, with --being-token-file $LIFE_HOME/.config/hbp/world-being-token in its place (sudoedit $ETC/life.env)"
    fi
    run chown root:hbp-life "$ETC/life.env"
    run chmod 0640 "$ETC/life.env"
fi
if [ ! -e "$ETC/record.env" ]; then
    if [ "$DRY" = 1 ]; then say "+ write $ETC/record.env (HBP_OWNER=$OWNER)"; else
        sed "s/^HBP_OWNER=.*/HBP_OWNER=$OWNER/" "$HERE/systemd/system/record.env.example" > "$ETC/record.env"
    fi
    say "wrote $ETC/record.env: set ANCHOR_TARGETS (where the daily anchor goes)"
fi
# Systemd reads it as root; you (in hbp-research) may read it; the life's account may not, even
# outside its units (where InaccessiblePaths hides it): where the anchors go is not its to know.
run chown root:hbp-research "$ETC/record.env"
run chmod 0640 "$ETC/record.env"
if [ ! -e "$ETC/welfare.toml" ] && [ -e "$RECORD/welfare.toml" ]; then
    run install -o root -g root -m 0644 "$RECORD/welfare.toml" "$ETC/welfare.toml"
fi
# Its computer's web gateway (docs/computer.md): its settings (you may ask it too), your own
# blocklist and your own names to strip. The life can read none of them.
if [ ! -e "$ETC/web-gateway.toml" ]; then
    if [ "$DRY" = 1 ]; then say "+ write $ETC/web-gateway.toml (admin_user = [\"$OWNER\"])"; else
        sed -e "s/^admin_user = .*/admin_user = [\"$OWNER\"]                 # your account/" \
            -e "s#/srv/hbp/code#$CODE#g" "$HERE/web-gateway.toml.example" > "$ETC/web-gateway.toml"
        chown root:hbp-web "$ETC/web-gateway.toml"
        chmod 0640 "$ETC/web-gateway.toml"
    fi
    say "wrote $ETC/web-gateway.toml: its computer's gateway (docs/computer.md)"
fi
for own in web-blocklist.txt web-names.txt; do
    if [ ! -e "$ETC/$own" ]; then
        if [ "$DRY" = 1 ]; then say "+ write $ETC/$own"; else
            case "$own" in
                web-blocklist.txt) printf '%s\n' "# Sites its computer never opens, besides the shipped list (world/web-blocklist.txt)." \
                    "# One a line: example.com (and its subdomains), .suffix, keyword:word." > "$ETC/$own" ;;
                web-names.txt) printf '%s\n' "# Names its web gateway strips from every look-up before it leaves the house, besides" \
                    "# the participants registry's and the household's: yours, your family's. One a line." > "$ETC/$own" ;;
            esac
            chown root:hbp-web "$ETC/$own"
            chmod 0640 "$ETC/$own"
        fi
    fi
done

# ------------------------------------------------------------------ the anchor key
if [ ! -e "$RECORD_HOME/.ssh/hbp-anchor" ]; then
    if [ "$DRY" = 1 ] || command -v ssh-keygen >/dev/null 2>&1; then
        as hbp-record ssh-keygen -q -t ed25519 -N "" -C "hbp-record@$(hostname) anchors" \
            -f "$RECORD_HOME/.ssh/hbp-anchor"
    else
        say "NOTE: no ssh-keygen here, so no anchor key yet: install it (sudo apt install openssh-client)"
        say "  and run this again; anchors to another machine over --ssh need the key (--to DIR does not)"
    fi
fi
if [ -e "$RECORD_HOME/.ssh/hbp-anchor.pub" ]; then
    say ""
    say "The anchor key. On the other machine, in ~hbp-anchor/.ssh/authorized_keys (deploy/anchor-authorized_keys.example):"
    say "  restrict,command=\"/home/hbp-anchor/anchor-append.sh\" $(cat "$RECORD_HOME/.ssh/hbp-anchor.pub")"
fi

# ------------------------------------------------------------------ units
if [ "$INSTALL_UNITS" = 1 ]; then
    for unit in "$HERE"/systemd/system/*.service "$HERE"/systemd/system/*.timer "$HERE"/systemd/system/*.path; do
        name="$(basename "$unit")"
        if [ "$DRY" = 1 ]; then say "+ install $UNITS/$name (paths under $HBP_DIR)"; continue; fi
        sed "s#/srv/hbp#$HBP_DIR#g" "$unit" > "$UNITS/$name.new"
        chmod 0644 "$UNITS/$name.new"
        mv -f "$UNITS/$name.new" "$UNITS/$name"
    done
    if [ "$DRY" = 1 ] || [ -d /run/systemd/system ]; then
        run systemctl daemon-reload
    else
        say "NOTE: systemd is not running on this machine: the units are in $UNITS, and nothing loads them"
    fi
fi

cat <<EOF

Done. Next (docs/setup-without-containers.md, step 5: the life's own account):
  sudoedit $ETC/life.env $ETC/record.env                  # WORLD, LIFE_ARGS; ANCHOR_TARGETS
  sudo systemctl enable --now hbp-record.service           # the record's writer
  sudo systemctl enable --now hbp-selfchange.service       # the self-change gate's own process
  sudo systemctl enable --now hbp-coordinator.service hbp-life.service hbp-research-page.service \\
      hbp-battery.timer hbp-anchor.timer hbp-verify.timer
  sudo systemctl start hbp-anchor.service                  # the first anchor, now (walks every row once)
  sudo deploy/searxng/install.sh                           # its computer's search (docs/computer.md)
  sudo systemctl enable --now hbp-searxng.service hbp-web-names.path hbp-web-names.service \\
      hbp-web-gateway.service                              # its computer's read-only gateway
  cd $CODE && .venv/bin/python system_check.py --role spark ...   # the accounts, the writer, the anchor
If your own user units ran the life before: systemctl --user disable --now hbp-life.service
hbp-research-page.service hbp-battery.timer hbp-night.timer hbp-coordinator.service
(log out and in once: your account joined the group hbp-research, which reads the record).
EOF
