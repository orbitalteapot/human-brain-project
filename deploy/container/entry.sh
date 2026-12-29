#!/bin/sh
# What each container runs (deploy/compose.yaml names the role as its command). Every role
# but `provision` and `web-net` starts as its own account (compose's `user:`); nothing here
# changes who it is. The life runs its own clone of the code (the self-change gate's account's
# to write, not the life's); everything else runs this image's code (/opt/hbp/code), which no
# role can change.
set -eu
CODE=/opt/hbp/code
role="${1:-help}"
[ $# -gt 0 ] && shift

say() { printf '%s\n' "$*" >&2; }
# A host's join code (./hbp writes it to ~/.config/hbp/joins/NAME, mounted read-only here): read by the
# host from the file, never put in its environment or on its command line, where ps shows it.
JOIN=/run/hbp-join/join
joined() {
    [ -s "$JOIN" ] || { say "[$1] no join code at $JOIN: $2"; exit 1; }
}
# The folders of the caches its environment names (deploy/caches.env): torch, CUDA, Triton, ...
. "$CODE/deploy/container/caches.sh"

case "$role" in
life)
    # The life (docs/security-review.md, H1): its own clone of the code, which provisioning made
    # from this image's code as the self-change gate's account. It cannot write it: only the gate's
    # own process (service selfchange) commits its self-changes there, and the owner's later
    # changes come in as merges (./hbp update). The folders in it that it writes (checkpoints,
    # workspace, corpora, research, experiments) are its own; so are .config, .brain, .cache,
    # day-frames and logs in its home, which is root's. Its research record goes to the writer's socket.
    umask 077
    home=/srv/hbp/life
    repo="$home/human-brain-project"
    for need in "$repo/.git" "$repo/checkpoints" "$repo/workspace" "$repo/corpora" "$repo/research" \
                "$repo/experiments" "$home/.config/hbp" "$home/.brain"; do
        if [ ! -d "$need" ]; then
            say "[life] $need is not there: ./hbp up provisions the life's home and its code"
            exit 1
        fi
    done
    caches
    cd "$repo"
    if [ "${1:-}" = "--" ]; then shift; fi
    if [ $# -gt 0 ]; then exec "$@"; fi
    # The daily battery at 05:30 by the house's clock, after the night: the standard measures
    # on a fork of the newest checkpoint, on the CPU at the lowest priority, its rows into the
    # record through the life's research API (docs/research/protocols.md). It runs beside the
    # life, in the life's own container, as hbp-battery.timer ran it beside hbp-life.
    # Both keep their output for good (deploy/container/keep_log.py: a file a day in
    # $home/logs, compressed once the day is over), beside Docker's capped log.
    keep="python $CODE/deploy/container/keep_log.py --to $home/logs"
    if [ "${HBP_BATTERY:-on}" != off ]; then
        # shellcheck disable=SC2086 # keep is words
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $keep --name battery -- python "$CODE/deploy/container/clock.py" --at "${HBP_BATTERY_AT:-05:30}" \
            --nice 19 --idle-io --name battery -- \
            sh -c 'exec python -m brain.research.protocol battery --checkpoint "${CHECKPOINT:-checkpoints/life.pt}" --corpora "${CORPORA:-corpora}" --device cpu --threads 4 --until 00:30 $BATTERY_ARGS' &
    fi
    # shellcheck disable=SC2086 # LIFE_ARGS is words, as in life.env; keep is words
    exec $keep --name life -- python run_life.py --world "${WORLD:?WORLD: the world server}" --checkpoint "${CHECKPOINT:-checkpoints/life.pt}" $LIFE_ARGS
    ;;
as-life)
    # A command as the life, in a fresh container of the life's own (./hbp as-life, when the
    # life is not running): its clone, its account, its network and mounts.
    umask 077
    cd /srv/hbp/life/human-brain-project 2>/dev/null || cd /srv/hbp/life
    if [ "${1:-}" = "--cwd" ]; then cd "$2"; shift 2; fi
    exec "$@"
    ;;
writer)
    # The record's writer (brain/research/recorder.py): the only writer of the record, no
    # network at all; who may write is read from the socket itself (SO_PEERCRED).
    umask 0027
    welfare=/etc/hbp/welfare.toml
    [ -s "$welfare" ] || welfare=/srv/hbp/research/welfare.toml
    # The code relay's account writes its code_writer rows, and nothing else (world/code_relay.py).
    exec python -m brain.research.recorder --root /srv/hbp/research --socket /run/hbp-record/record.sock \
        --life-user "${HBP_LIFE_UID:-10001}" --admin-user "${HBP_OWNER_UID:?the owner's uid}" \
        --relay-user "${HBP_CODE_RELAY_UID:-10006}" --welfare-config "$welfare" "$@"
    ;;
robot)
    # The robot role (deploy/compose.robot.yaml, world/robot/serve.py): the body's bridge and its
    # hard safety layer, the owner's, from this image's code, with the owner's driver configuration
    # and safety file (read-only). Refused without a configured e-stop; the safety layer starts
    # before its socket opens, and the socket answers the life's account alone.
    umask 022
    exec python -m world.robot.serve --config /etc/hbp/robot/robot.toml --socket /run/hbp-robot/robot.sock \
        --status /run/hbp-robot/status.json --allow-uid "${HBP_ROBOT_LIFE_UID:-10001}" "$@"
    ;;
selfchange)
    # The self-change gate's own process (brain/guard/gatekeeper.py): the one account that may
    # write the life's clone of the code. Run by its path, isolated, from this image's code:
    # brain/guard/ alone, never the package brain and never the tree it guards. It answers the
    # life's account and the owner's (SO_PEERCRED); a change's tests run in the gate container.
    # umask 022: what it commits stays readable to the life.
    umask 022
    exec python -I "$CODE/brain/guard/gatekeeper.py" serve --repo /srv/hbp/life/human-brain-project \
        --state /var/lib/hbp-selfchange --socket /run/hbp-selfchange/selfchange.sock \
        --life-uid "${HBP_SELFCHANGE_LIFE_UID:-10001}" --owner-uid "${HBP_OWNER_UID:?the owner's uid}" \
        --mode "${HBP_SELF_CHANGE:-auto}" "$@"
    ;;
gate)
    # The gate container (brain/guard/sidecar.py): the self-change gate's contained runs (no GPU
    # here, so its sandbox holds). This image's code (root's, read-only), its own account, no
    # network; it answers the self-change gate's own account alone (hbp-selfchange).
    umask 077
    exec python -m brain.guard.sidecar serve --socket /run/hbp-gate/gate.sock --stage /srv/hbp/gate-stage \
        --work /srv/hbp/gate/work --allow-uid "${HBP_GATE_CLIENT_UID:-10008}" "$@"
    ;;
page)
    # The research page: reads the record (its group), writes nothing.
    umask 077
    exec python -m brain.research.page --root /srv/hbp/research --host 0.0.0.0 --port 8090 \
        --allow-identified --token-file /srv/hbp/research/.token "$@"
    ;;
web-net)
    # Root, once: the second wall of its computer's web gateway (and its SearXNG), in the
    # network namespace they share: the public internet only, never the house. Then it only
    # keeps the namespace (deploy/container/fence.py).
    exec python "$CODE/deploy/container/fence.py" --apply
    ;;
gateway)
    # Its computer's read-only web gateway (world/web_gateway.py): it starts only behind the
    # wall above (a home address must be refused by the kernel), so a fence that is not
    # there yet keeps it from starting rather than letting it out.
    umask 0027
    python "$CODE/deploy/container/fence.py" --check
    exec python -m world.web_gateway serve --config /etc/hbp/web-gateway.toml "$@"
    ;;
web-relay)
    # On the Spark, when its computer's gateway runs on another PC (world/web_remote.py): the
    # gateway's own socket for the life and the owner, the names stripped here, the look-ups
    # asked of the gateway PC over TLS with the pre-shared key, through the door. No firewall to
    # check: its network is internal, and the door's one port for it leads to the gateway PC.
    umask 0027
    exec python -m world.web_gateway serve --config /etc/hbp/web-gateway.toml "$@"
    ;;
web-names)
    # The names the gateway strips (docs/computer.md), written again whenever the
    # participants registry or the household changes; and the registry's people alone (not the
    # household's models), whom the code relay refuses a request for (world/code_relay.py).
    umask 0027
    exec python "$CODE/deploy/container/clock.py" --watch /srv/hbp/research/participants.json \
        --watch "$CODE/world/household.json" --every 10 -- \
        sh -c 'python -m world.web_privacy names --from /srv/hbp/research/participants.json --from "$1" --out /run/hbp-web-names/names.txt && exec python -m world.code_relay people --from /srv/hbp/research/participants.json --out /run/hbp-web-names/participants.txt' \
        sh "$CODE/world/household.json"
    ;;
code-writer)
    # The writer of its code changes (world/code_writer.py): beside the gateway, behind the same
    # wall (a home address must be refused by the kernel, or it does not start), as its own
    # account; the owner's API key is a file in its own settings, its alone.
    umask 0077
    python "$CODE/deploy/container/fence.py" --check
    exec python -m world.code_writer serve --config /etc/hbp/code-writer.toml "$@"
    ;;
code-relay)
    # On the Spark: the night's narrow way to the code writer (world/code_relay.py): by night,
    # the two request shapes, the owner's budget, names stripped, every exchange in the record.
    umask 0077
    exec python -m world.code_relay serve --config /etc/hbp/code-relay.toml "$@"
    ;;
clock)
    # A schedule kept by the house's clock (world/locale.json: Oslo): the battery, the daily
    # anchor, the weekly walk (deploy/container/clock.py).
    exec python "$CODE/deploy/container/clock.py" "$@"
    ;;
provision)
    # Root, once per ./hbp up: folders, owners and modes, tokens and keys into the volumes
    # (what deploy/accounts.sh did for the accounts).
    exec python "$CODE/deploy/container/provision.py" "$@"
    ;;
features)
    caches
    # Its copy of the video corpus, if ./hbp setup gpu --media DIR gave one (read-only).
    if [ -n "$(ls -A /srv/hbp/media 2>/dev/null | grep -v '^.keep$')" ]; then set -- --media /srv/hbp/media "$@"; fi
    joined features "the feature host's join code (./hbp setup gpu --join CODE)"
    exec python -m brain.regionparallel host --join "file:$JOIN" \
        --device "${HBP_DEVICE:-cuda}" "$@"
    ;;
core-shard)
    caches
    # A core shard (deploy/compose.core-shard.yaml): it waits at the Spark's core door on the
    # core link, serves its nights there and waits again (brain/regionparallel/lifecore.py);
    # its status for ./hbp check, and its stage on the way into the Spark's checkpoint, pass
    # through the GPU hosts' own folder.
    umask 077
    mkdir -p /srv/hbp/host/core/spool
    joined core-shard "the core shard's join code (./hbp add --join CODE --roles core)"
    exec python -m brain.regionparallel shard --join "file:$JOIN" --spark "${HBP_CORE_SPARK:?the Spark's address on the core link}" \
        --link "${HBP_CORE_ADDRESS:?this machine's address on the core link}" --core-link "${HBP_CORE_LINK:?the core link's network}" \
        --forever --status /srv/hbp/host/core/status.json --spool /srv/hbp/host/core/spool "$@"
    ;;
teacher)
    caches
    # shellcheck disable=SC2086
    joined teacher "the teacher host's join code (./hbp setup gpu --join CODE)"
    exec python -m brain.distributed worker --join "file:$JOIN" \
        ${HBP_TEACHER_ARGS:---gpu --models Qwen/Qwen3.5-9B --cpu 0.5} "$@"
    ;;
asr)
    caches
    # shellcheck disable=SC2086 # HBP_ASR_ARGS is words
    exec python -m world.asr_host --host 0.0.0.0 --port 8300 --device "${HBP_DEVICE:-cuda}" ${HBP_ASR_ARGS:-} "$@"
    ;;
library)
    exec python -m world.library serve --root /srv/hbp/library --host 0.0.0.0 --port 8810 "$@"
    ;;
voices)
    # The household's voices (world/voices.py): Piper and its voices from the models volume, read-only,
    # every file checked before it serves; until ./hbp fetch has made them it waits rather than failing.
    root=/srv/hbp/models/voices
    until python -m world.voices status --root "$root" >/dev/null 2>&1; do
        say "[voices] not fetched yet, or a file does not match its SHA-256: ./hbp fetch makes them (waiting)"
        sleep 300
    done
    exec python -m world.voices serve --root "$root" --port 8320 --threads "${HBP_VOICES_THREADS:-2}" "$@"
    ;;
people)
    # The person-runner hosts the people with the world's admin token (its own copy, read into
    # its environment, never onto its command line) and the owner's household file.
    cd /srv/hbp/people
    export PYTHONPATH=/opt/hbp/code   # local test: python -m finds the image's code from this folder
    WORLD_ADMIN_TOKEN="$(cat /srv/hbp/people/admin-token)"
    export WORLD_ADMIN_TOKEN
    if [ -s /srv/hbp/people/household.json ]; then set -- --household /srv/hbp/people/household.json "$@"; fi
    exec python -m world.people_host --world "${HBP_PEOPLE_WORLD:-ws://world:8800/ws}" "$@"
    ;;
reference-world)
    # The fast reference world (world/server.py): tests, and a machine with no display. Its
    # tokens, visitors file and household are the world's volume's, as the Godot world's.
    umask 077
    home=/srv/hbp/world
    if [ -s "$home/household.json" ]; then set -- --household "$home/household.json" "$@"; fi
    # shellcheck disable=SC2086 # WORLD_ARGS is words
    exec python -m world.server --host 0.0.0.0 --port 8800 --admin-token-file "$home/admin-token" \
        --being-token-file "$home/being-token" --visitors-file "$home/visitors.json" ${WORLD_ARGS:-} "$@"
    ;;
world)
    exec "$CODE/deploy/container/world.sh" "$@"
    ;;
run)
    exec "$@"
    ;;
help|*)
    cat <<EOF
This image is run by ./hbp (deploy/compose.yaml); its roles: life, as-life, selfchange, gate, writer, page,
web-net, gateway, web-relay, web-names, code-writer, code-relay, clock, provision, features,
teacher, asr, library, voices, people, reference-world, world, core-shard, run COMMAND. See docs/setup.md.
EOF
    [ "$role" = help ] || exit 2
    ;;
esac
