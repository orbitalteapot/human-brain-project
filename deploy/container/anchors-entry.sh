#!/bin/sh
# The anchors' sshd (deploy/container/Dockerfile.anchors). As root, once at start: its host
# key (kept in its volume), the Spark's key as the one authorized key with the forced
# command (HBP_ANCHOR_KEY, from ./hbp setup anchors), the log append-only; then sshd.
set -eu
KEYS=/etc/ssh/keys
HOME_DIR=/home/hbp-anchor
LOG="$HOME_DIR/anchors.jsonl"

[ -s "$KEYS/ssh_host_ed25519_key" ] || ssh-keygen -q -t ed25519 -N "" -C "hbp-anchors" -f "$KEYS/ssh_host_ed25519_key"
chown root:root "$KEYS" "$KEYS/ssh_host_ed25519_key"
chmod 0755 "$KEYS"
chmod 0600 "$KEYS/ssh_host_ed25519_key"

# The one key, and what it may do. Root's file: the account that keeps the log cannot
# change what its key may run.
key="$(printf '%s' "${HBP_ANCHOR_KEY:-}" | tr -d '\r\n')"
case "$key" in
ssh-ed25519\ *|ssh-rsa\ *|ecdsa-sha2-*) ;;
*) echo "[anchors] no key yet: ./hbp setup anchors --key 'ssh-ed25519 AAAA... hbp-record@spark anchors' (the Spark printed it)" >&2; exit 1 ;;
esac
from=""
[ -n "${HBP_ANCHOR_FROM:-}" ] && from=",from=\"$HBP_ANCHOR_FROM\""
printf 'restrict%s,command="/usr/local/bin/anchor-append.sh" %s\n' "$from" "$key" > "$KEYS/authorized_keys.new"
chmod 0644 "$KEYS/authorized_keys.new"
mv -f "$KEYS/authorized_keys.new" "$KEYS/authorized_keys"

# The log: the account's own, append-only even for it.
chown root:root "$HOME_DIR"
chmod 0755 "$HOME_DIR"
if [ ! -e "$LOG" ]; then
    : > "$LOG"
    chown hbp-anchor:hbp-anchor "$LOG"
    chmod 0600 "$LOG"
fi
if chattr +a "$LOG" 2>/tmp/chattr.err; then
    echo "[anchors] $LOG: append-only ($(lsattr "$LOG" 2>/dev/null | cut -d' ' -f1))" >&2
else
    echo "[anchors] WARNING: $LOG could not be made append-only ($(cat /tmp/chattr.err)): its volume's" \
         "file system does not keep the attribute; the forced command still only appends" >&2
fi
mkdir -p /run/sshd
chmod 0755 /run/sshd
echo "[anchors] host key: $(ssh-keygen -l -f "$KEYS/ssh_host_ed25519_key.pub")" >&2
exec /usr/sbin/sshd -D -e -f /etc/ssh/hbp_sshd_config
