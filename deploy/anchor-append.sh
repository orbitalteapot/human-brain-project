#!/bin/sh
# The one command the Spark's anchor key may run on the other machine (brain/research/anchor.py).
# Install as the account that keeps the log (e.g. hbp-anchor):
#   sudo useradd --create-home --shell /bin/sh hbp-anchor
#   sudo install -o root -g root -m 0755 anchor-append.sh /home/hbp-anchor/anchor-append.sh
#   sudo -u hbp-anchor sh -c 'umask 077; touch ~/anchors.jsonl; mkdir -p ~/.ssh'
#   sudo chattr +a /home/hbp-anchor/anchors.jsonl     # append-only, even for its owner
# and the key in ~hbp-anchor/.ssh/authorized_keys as deploy/anchor-authorized_keys.example
# (made with umask 077 too: sshd refuses a group-writable ~/.ssh; docs/setup-without-containers.md, step 5).
#
#   append   one anchor line on standard input: checked, then appended under a lock — an
#            anchor (with "verified": the hash of the record's verified prefix, the closed days
#            already walked; brain/research/verified.py), or a re-baseline (a "rebase" reason:
#            the owner restored the record from a backup to that row; anchor.py rebase)
#   read     the whole log
# Anything else is refused. It never truncates, rewrites or deletes.
set -eu
export LC_ALL=C                 # byte ranges in the pattern below, whatever the locale
LOG="${HBP_ANCHOR_LOG:-$HOME/anchors.jsonl}"
ANCHOR='^\{"day":"[0-9]{4}-[0-9]{2}-[0-9]{2}","hash":"[0-9a-f]{64}",("rebase":"[] !#-[^-~]{1,200}",)?"seq":[0-9]{1,15},"t":[0-9]{1,12}(\.[0-9]{1,6})?(,"verified":"[0-9a-f]{64}")?\}$'

case "${SSH_ORIGINAL_COMMAND:-}" in
    append)
        line="$(head -c 512 | head -n 1)"
        if ! printf '%s\n' "$line" | grep -Eq "$ANCHOR"; then
            echo "refused: not an anchor line" >&2
            exit 1
        fi
        (
            flock 9
            printf '%s\n' "$line" >&9
        ) 9>>"$LOG"
        echo ok
        ;;
    read)
        if [ -f "$LOG" ]; then cat "$LOG"; fi
        ;;
    *)
        echo "refused: this key may only append an anchor or read the anchors" >&2
        exit 1
        ;;
esac
