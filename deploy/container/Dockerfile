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
# Three images come from it, by VARIANT (./hbp names each hbp:VARIANT):
#   gpu     the main image: PyPI's newest torch (CUDA 13.2: code for Turing, 7.5, and newer only)
#   cpu     tests, and machines without an NVIDIA GPU
#   pascal  the helpers' image, for a GPU PC whose card is older than Turing (a GeForce GTX 1080,
#           Pascal, 6.1), which the main image's torch has no code for: TORCH_SPEC=torch==2.7.1
#           from PyPI, PyTorch's CUDA 12.6 build, which carries code for sm_50 to sm_90 (its own
#           CUDAConfig.h says so; brain/machines.py IMAGES has the evidence). Inference only: the
#           senses' frozen encoders and the speech recogniser, in fp32; no bitsandbytes (the
#           teacher and the 8-bit optimizer never run there). Its machine needs an NVIDIA driver
#           of 525.60.13 or newer, within the 580 branch (NVIDIA's last with Pascal). The build
#           stops, saying why, if its torch has no Pascal code or transformers turns it off.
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
# daily anchor), rsync (the nightly backup, brain/backup.py), nftables and setpriv (the web
# gateway's second wall), tzdata (the house's clock), procps (status), ca-certificates.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git openssh-client rsync nftables util-linux procps tzdata \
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
    fi; \
    # The torch chosen here stays: a requirement below that wants another one fails the build
    # rather than swap it (for the Pascal image, a newer torch would have no code for its card).
    python -c 'import torch; print("torch==" + torch.__version__.split("+")[0])' > /opt/hbp/torch-constraint.txt

ARG VARIANT=gpu
ENV HBP_VARIANT=${VARIANT}
# The Pascal image's pinned versions (deploy/container/pascal-pins.txt, given by ./hbp build): added to
# the constraints below, so that none of them can ask for a newer torch than the one it keeps.
ARG PINS=""
COPY requirements.txt /tmp/requirements.txt
# The rest of requirements.txt. bitsandbytes publishes arm64 wheels too (0.51.0: CUDA 13
# kernels for the Spark's sm_121); where none installs, torchao (pure Python) is the second
# 8-bit optimizer, and without either the optimizer keeps bf16 moments and says so
# (requirements.txt; brain.hardware.life_plan sizes the Spark both ways).
# The Pascal helpers' image (VARIANT=pascal) runs no teacher and no optimizer: no bitsandbytes,
# and two checks that it can do what it is for (see the top of this file).
RUN --mount=type=secret,id=ca,required=false set -eu; \
    if [ -s /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca SSL_CERT_FILE=/run/secrets/ca; fi; \
    grep -v -E '^[[:space:]]*(torch|bitsandbytes)([[:space:]]|#|$)' /tmp/requirements.txt > /tmp/rest.txt; \
    if [ -n "$PINS" ]; then printf '%s\n' $PINS >> /opt/hbp/torch-constraint.txt; fi; \
    pip install -c /opt/hbp/torch-constraint.txt -r /tmp/rest.txt cryptography; \
    if [ "$VARIANT" = gpu ]; then pip install -c /opt/hbp/torch-constraint.txt bitsandbytes || { \
        echo "no bitsandbytes for $(uname -m): torchao instead"; \
        pip install -c /opt/hbp/torch-constraint.txt torchao || echo "no 8-bit optimizer for $(uname -m): bf16 moments"; }; fi; \
    if [ "$VARIANT" = pascal ]; then \
        python -c 'import sys, torch; flags = torch._C._cuda_getArchFlags().split(); sys.exit(0 if any(f.startswith("sm_6") for f in flags) else "This torch (%s) has no code for Pascal (6.x): it carries %s. The Pascal image needs torch==2.7.1 from PyPI (TORCH_SPEC), on a base without a torch of its own." % (torch.__version__, " ".join(flags)))'; \
        python -c 'import sys, torch, transformers; from transformers.utils import is_torch_available; sys.exit(0 if is_torch_available() else "transformers %s turns off torch %s (it needs a newer one): pin transformers for the Pascal image." % (transformers.__version__, torch.__version__))'; \
    fi; \
    rm -f /tmp/rest.txt /tmp/requirements.txt

# Accounts: one per role, distinct ids, no logins. The record's readers are a group. The
# owner's own tools run as the owner's own uid (./hbp passes it), in hbp-research. hbp-gate:
# the gate container (the self-change gate's contained runs; brain/guard/sidecar.py).
# hbp-code-relay and hbp-code-writer: the writer of its code changes and the Spark's way to it
# (world/code_relay.py, world/code_writer.py). hbp-selfchange: the self-change gate's own
# process (brain/guard/gatekeeper.py), the one account that may write the life's code.
RUN set -eu; \
    groupadd --system --gid 10100 hbp-research; \
    for spec in hbp-life:10001 hbp-web:10003 hbp-gate:10005 hbp-code-relay:10006 hbp-code-writer:10007 hbp-selfchange:10008 hbp-world:10010 hbp-host:10011 hbp-people:10012 hbp-library:10013 hbp-voices:10015; do \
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
    # The life's home is root's (0751): the life cannot rename or replace its clone of the code in it
    # (hbp-selfchange's), and the gate's process may pass through it to that clone, and no further.
    for spec in /srv/hbp/life:0:10001:0751 /srv/hbp/research:10002:10100:2750 \
                /srv/hbp/record:10002:10100:0750 /run/hbp-record:10002:10100:0755 /run/hbp-web:10003:10003:0755 \
                /var/lib/hbp-web:10003:10003:0750 /etc/hbp-web:0:10003:0750 /etc/hbp-searxng:0:977:0750 \
                /run/hbp-web-names:10002:10003:0750 /run/hbp-searxng:977:977:0750 /srv/hbp/models:0:0:0755 \
                /srv/hbp/host:10011:10011:0700 /srv/hbp/gate-stage:10008:10005:2750 /run/hbp-gate:10005:10005:0755 \
                /var/lib/hbp-selfchange:10008:10008:0700 /run/hbp-selfchange:10008:10008:0755 \
                /srv/hbp/asr-cache:10011:10011:0700 \
                /srv/hbp/gate/work:10005:10005:0700 /run/hbp-code:10006:10006:0755 \
                /var/lib/hbp-code-relay:10006:10006:0750 /etc/hbp-code-relay:0:10006:0750 \
                /var/lib/hbp-code-writer:10007:10007:0750 /etc/hbp-code-writer:0:10007:0750 \
                /run/hbp-code-link:10007:10006:0750; do \
        set -- $(echo "$spec" | tr ':' ' '); \
        mkdir -p "$1"; chown "$2:$3" "$1"; chmod "$4" "$1"; \
    done

# The code: the owner's commit, with its history, read-only to every role (root's). The
# life runs its own clone of it (in its home's volume, made from this by provisioning as the
# self-change gate's account, which alone may write it); everything else runs this. git reads it for the life's clone and pulls only if it trusts it.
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
    # The life reads its clone of the code, which is the self-change gate's account's (hbp-selfchange)
    # and not the life's to write: git reads it for the life (its history, what it may change) only
    # if it trusts it.
    git config --system --add safe.directory /srv/hbp/life/human-brain-project; \
    chmod -R go-w /opt/hbp/code; \
    python -m compileall -q /opt/hbp/code/brain /opt/hbp/code/world >/dev/null || true

WORKDIR /opt/hbp/code
ENTRYPOINT ["/opt/hbp/code/deploy/container/entry.sh"]
CMD ["help"]
