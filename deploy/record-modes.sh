#!/bin/sh
# The research record's modes, as its own account sets them (deploy/accounts.sh runs this as
# hbp-record, after giving it the record; the script is read from standard input, so the
# record's account never needs to read the owner's checkout):
#
#   sh deploy/record-modes.sh /srv/hbp/research
#
#   every folder        2750   setgid: the readers' group (hbp-research) reads what the writer
#                              writes (brain/research/record.py, shared_with_group)
#   every file          0640
#   join/               0700   the visitors' join tokens (brain/research/participants.py):
#   join/*              0600   for the person they were made for, never for the group
#
# It never follows a link (find -P; only folders and regular files are changed), and changes
# nothing outside the folder it is given.
set -eu
RECORD="${1:?which record? sh record-modes.sh /srv/hbp/research}"
JOIN="$RECORD/join"

find -P "$RECORD" -path "$JOIN" -prune -o -type d -exec chmod 2750 {} +
find -P "$RECORD" -path "$JOIN" -prune -o -type f -exec chmod 0640 {} +
if [ -d "$JOIN" ] && [ ! -L "$JOIN" ]; then
    # Symbolic modes: GNU chmod keeps a folder's setgid bit under a plain 0700.
    find -P "$JOIN" -type d -exec chmod u=rwx,g=,o=,g-s {} +
    find -P "$JOIN" -type f -exec chmod 0600 {} +
fi
