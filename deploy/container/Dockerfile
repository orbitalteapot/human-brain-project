# syntax=docker/dockerfile:1.7
# The one image every Python part of the life runs from (docs/setup.md): the life, the
# record's writer, the research page, its computer's web gateway, the schedules, the
# owner's tools, and on the other machines the feature, teacher and ASR hosts, the
# person-runner and the library. Built on each machine by `./hbp build` (no registry): the
# Spark builds arm64 itself, a PC amd64.
#
#   ./hbp build                         # GPU (the default), or CPU when setup said so
#   ./hbp build --cpu                   # a CPU image: tests, or a machine without a GPU
#
# The build context is a folder ./hbp makes: requirements.txt and code.bundle (a git bundle
# of the owner's commit, with its history, so the life's own clone can take the owner's
# later changes as merges: docs/operations.md, "Updating the code").
#
# BASE (build argument): any image with Python 3.13 or newer and apt. Python 3.13 is needed:
# the device links use TLS-PSK (ssl's PSK callbacks are new in 3.13).
#   python:3.13-slim-trixie         the default, CPU and GPU, amd64 and arm64. On Linux PyPI's
#                                   torch wheels are CUDA builds for both architectures and
#                                   bring CUDA's own libraries; the driver comes from the host
#                                   through the NVIDIA Container Toolkit.
#   nvcr.io/nvidia/pytorch:YY.MM-py3  NVIDIA's own PyTorch for the Spark: used as it is (its
#                                   torch kept) when its Python is 3.13 or newer; the build
#                                   stops and says so when it is older (25.xx tags ship 3.12).
# TORCH_INDEX: where torch comes from when the base has none. Empty: PyPI (CUDA build).
# The CPU variant's default is PyTorch's CPU index (a much smaller image).
ARG BASE=python:3.13-slim-trixie
# deps: the system, Python, torch, the requirements and the accounts, without the code. A new
# commit changes only the stage below; the world's image is built on this one (./hbp tags it
# hbp-deps:VARIANT), so its X, VirtualGL and Godot are not fetched again for a commit.
FROM ${BASE} AS deps

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HBP_CONTAINER=1 \
    HBP_CODE=/opt/hbp/code \
    PATH=/opt/hbp/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HOME=/srv/hbp/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TZ=Europe/Oslo

# What the roles need besides Python: git (the life's own clone, its self-changes), ssh (the
# daily anchor), nftables and setpriv (the web gateway's second wall), tzdata (the house's
# clock), procps (status), ca-certificates.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git openssh-client nftables util-linux procps tzdata \
        ca-certificates libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Python 3.13+, in a venv of its own that sees the base's packages (NGC's torch).
RUN set -eu; \
    python3 -c 'import sys; v = sys.version_info; sys.exit(0 if v >= (3, 13) else "This base image has Python %d.%d; the life needs 3.13 or newer (TLS-PSK for the device links). Use --base python:3.13-slim-trixie, or a newer NGC tag." % v[:2])'; \
    python3 -m venv --system-site-packages /opt/hbp/venv; \
    python -c 'import ssl; ssl.SSLContext.set_psk_client_callback'

# torch, unless the base has it (NGC). An extra CA for a proxy that inspects TLS can be
# given as a build secret (./hbp build --ca-file): used for these downloads only, never kept.
# (Each argument is declared where it is first used: a step above it is cached whatever it is.)
ARG TORCH_INDEX=""
ARG TORCH_SPEC=torch
RUN --mount=type=secret,id=ca,required=false set -eu; \
    if [ -s /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca SSL_CERT_FILE=/run/secrets/ca; fi; \
    if python -c 'import torch' 2>/dev/null; then \
        echo "torch from the base image: $(python -c 'import torch; print(torch.__version__)')"; \
    elif [ -n "$TORCH_INDEX" ]; then \
        pip install --index-url "$TORCH_INDEX" "$TORCH_SPEC"; \
    else \
        pip install "$TORCH_SPEC"; \
    fi

ARG VARIANT=gpu
ENV HBP_VARIANT=${VARIANT}
COPY requirements.txt /tmp/requirements.txt
# The rest of requirements.txt. bitsandbytes publishes arm64 wheels too (0.51.0: CUDA 13
# kernels for the Spark's sm_121); where none installs, torchao (pure Python) is the second
# 8-bit optimizer, and without either the optimizer keeps bf16 moments and says so
# (requirements.txt; brain.hardware.life_plan sizes the Spark both ways).
RUN --mount=type=secret,id=ca,required=false set -eu; \
    if [ -s /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca SSL_CERT_FILE=/run/secrets/ca; fi; \
    grep -v -E '^[[:space:]]*(torch|bitsandbytes)([[:space:]]|#|$)' /tmp/requirements.txt > /tmp/rest.txt; \
    pip install -r /tmp/rest.txt cryptography; \
    if [ "$VARIANT" != cpu ]; then pip install bitsandbytes || { echo "no bitsandbytes for $(uname -m): torchao instead"; \
        pip install torchao || echo "no 8-bit optimizer for $(uname -m): bf16 moments"; }; fi; \
    rm -f /tmp/rest.txt /tmp/requirements.txt

# Accounts: one per role, distinct ids, no logins. The record's readers are a group. The
# owner's own tools run as the owner's own uid (./hbp passes it), in hbp-research. hbp-gate:
# the gate container (the self-change gate's contained runs; brain/guard/sidecar.py).
# hbp-code-relay and hbp-code-writer: the writer of its code changes and the Spark's way to it
# (world/code_relay.py, world/code_writer.py).
RUN set -eu; \
    groupadd --system --gid 10100 hbp-research; \
    for spec in hbp-life:10001 hbp-web:10003 hbp-gate:10005 hbp-code-relay:10006 hbp-code-writer:10007 hbp-world:10010 hbp-host:10011 hbp-people:10012 hbp-library:10013; do \
        name="${spec%%:*}"; id="${spec##*:}"; \
        groupadd --system --gid "$id" "$name"; \
        useradd --system --uid "$id" --gid "$id" --home-dir "/srv/hbp/${name#hbp-}" --no-create-home \
            --shell /usr/sbin/nologin --comment "Human Brain Project ($name)" "$name"; \
    done; \
    useradd --system --uid 10002 --gid hbp-research --home-dir /srv/hbp/record --no-create-home \
        --shell /usr/sbin/nologin --comment "Human Brain Project (the record's writer)" hbp-record; \
    useradd --system --uid 10004 --gid hbp-research --home-dir /var/cache/hbp-page --no-create-home \
        --shell /usr/sbin/nologin --comment "Human Brain Project (the research page)" hbp-page; \
    groupadd --system --gid 977 hbp-searxng; \
    usermod -a -G hbp-searxng hbp-web; \
    mkdir -p /srv/hbp /var/cache/hbp-page; \
    # Where the volumes are mounted, with the owner and mode provision.py gives them: Docker
    # copies a mount point's owner and mode from the image into a volume that is still empty
    # (a socket's folder is, until its server starts), over what provision.py set.
    for spec in /srv/hbp/life:10001:10001:0750 /srv/hbp/research:10002:10100:2750 \
                /srv/hbp/record:10002:10100:0750 /run/hbp-record:10002:10100:0755 /run/hbp-web:10003:10003:0755 \
                /var/lib/hbp-web:10003:10003:0750 /etc/hbp-web:0:10003:0750 /etc/hbp-searxng:0:977:0750 \
                /run/hbp-web-names:10002:10003:0750 /run/hbp-searxng:977:977:0750 /srv/hbp/models:0:0:0755 \
                /srv/hbp/host:10011:10011:0700 /srv/hbp/gate-stage:10001:10005:2750 /run/hbp-gate:10005:10005:0755 \
                /srv/hbp/gate/work:10005:10005:0700 /run/hbp-code:10006:10006:0755 \
                /var/lib/hbp-code-relay:10006:10006:0750 /etc/hbp-code-relay:0:10006:0750 \
                /var/lib/hbp-code-writer:10007:10007:0750 /etc/hbp-code-writer:0:10007:0750 \
                /run/hbp-code-link:10007:10006:0750; do \
        set -- $(echo "$spec" | tr ':' ' '); \
        mkdir -p "$1"; chown "$2:$3" "$1"; chmod "$4" "$1"; \
    done

# The code: the owner's commit, with its history, read-only to every role (root's). The
# life runs its own clone of it (a volume, made from this at its first start); everything
# else runs this. git reads it for the life's clone and pulls only if it trusts it.
# (A stage of its own, so that a new commit rebuilds only what follows.)
FROM deps
ARG HBP_SOURCE=unknown
# Which commit is in it, for ./hbp to compare with the owner's checkout (metadata only).
LABEL org.hbp.source="${HBP_SOURCE}"
COPY code.bundle /tmp/code.bundle
RUN set -eu; \
    git init --quiet -b main /opt/hbp/code; \
    commit="$(git -C /opt/hbp/code bundle unbundle /tmp/code.bundle | head -1 | cut -d' ' -f1)"; \
    git -C /opt/hbp/code -c advice.detachedHead=false checkout --quiet -B main "$commit"; \
    rm -f /tmp/code.bundle; \
    printf '%s\n' "$HBP_SOURCE" > /opt/hbp/source; \
    git config --system --add safe.directory /opt/hbp/code; \
    git config --system --add safe.directory /opt/hbp/code/.git; \
    chmod -R go-w /opt/hbp/code; \
    python -m compileall -q /opt/hbp/code/brain /opt/hbp/code/world >/dev/null || true

WORKDIR /opt/hbp/code
ENTRYPOINT ["/opt/hbp/code/deploy/container/entry.sh"]
CMD ["help"]
