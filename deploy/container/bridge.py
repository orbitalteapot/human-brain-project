"""The life pass of a withdrawal, from the owner's container to a life container.

Forgetting someone runs in two passes, each by the account that owns what it changes
(docs/research/governance.md, "Two passes, one plan"): the record pass inside the writer,
which only the owner may ask, and the life pass as the life's account, in the life's own
sandbox. On the accounts' Spark the owner's ``withdraw`` started the life pass through
``deploy/as_life.py``. In containers the owner's command runs in the owner's container,
which cannot start containers (it has no Docker socket, as it should not). So ./hbp, on
the host, holds a Unix socket for the length of the one ``withdraw`` and gives it to the
owner's container; ``brain/research/governance.py`` (``HBP_AS_LIFE``) asks through it,
and ./hbp runs the life pass in a fresh life container (its account, volumes and network,
this image's code, never the life's clone) and answers with its output.

    bridge.py ask SOCKET --account A --cwd DIR -- env HOME=... PYTHONDONTWRITEBYTECODE=1 \\
        PYTHON -m brain.research.governance life STEP ARG...      (the owner's container)

Only the life pass is ever asked for: ``allowed`` refuses anything else. The plan comes on
standard input, the pass's one answer goes back on standard output; its log lines go to
the owner's terminal. The protocol is the record writer's: a 4-byte big-endian length,
then UTF-8 JSON.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
from typing import Callable, List, Optional, Sequence, Tuple

_HEADER = struct.Struct(">I")
MAX = 256 << 20
LIFE_HOME = "/srv/hbp/life"
MODULE = "brain.research.governance"


def send(conn: socket.socket, message: dict) -> None:
    """Sends ``message`` as one frame: the length of its UTF-8 JSON (4 bytes, big-endian), then the JSON."""
    data = json.dumps(message, ensure_ascii=False).encode("utf-8")
    conn.sendall(_HEADER.pack(len(data)) + data)


def receive(conn: socket.socket) -> Optional[dict]:
    """The next frame's message, or None when the peer closed before one began. A frame over
    ``MAX`` bytes, or one cut short, raises ValueError."""
    header = b""
    while len(header) < _HEADER.size:
        part = conn.recv(_HEADER.size - len(header))
        if not part:
            return None
        header += part
    (size,) = _HEADER.unpack(header)
    if size > MAX:
        raise ValueError(f"a message of {size} bytes is over the limit")
    data = bytearray()
    while len(data) < size:
        part = conn.recv(min(1 << 20, size - len(data)))
        if not part:
            raise ValueError("the message ended early")
        data += part
    return json.loads(data.decode("utf-8"))


def allowed(argv: Sequence[str]) -> Tuple[bool, str]:
    """Whether ``argv`` is the life pass and nothing else: ``env HOME=/srv/hbp/life
    PYTHONDONTWRITEBYTECODE=1 PYTHON -m brain.research.governance life STEP ...``."""
    words = list(argv)
    if len(words) < 8 or words[0] != "env":
        return False, "only the life pass of a withdrawal is run this way"
    if words[1] != f"HOME={LIFE_HOME}" or words[2] != "PYTHONDONTWRITEBYTECODE=1":
        return False, "the life pass runs with the life's home only"
    python = words[3].rsplit("/", 1)[-1]
    if not python.startswith("python") or words[4:7] != ["-m", MODULE, "life"]:
        return False, "only python -m brain.research.governance life is run this way"
    if not words[7].replace("-", "").isalnum() or words[7].startswith("-"):
        return False, f"{words[7]!r} is not a step of the life pass"
    for word in words[8:]:
        if "\x00" in word or "\n" in word:
            return False, "an argument with a control character"
    return True, ""


def life_command(argv: Sequence[str]) -> List[str]:
    """The command a life container runs for an allowed ``argv``: this image's Python and
    code (``--cwd /opt/hbp/code``), the life's account and home."""
    words = list(argv)
    return ["as-life", "--cwd", "/opt/hbp/code", "env", words[1], words[2], "python", *words[4:]]


def serve_one(server: socket.socket, run: Callable[[List[str], str], Tuple[int, str]],
              log: Callable[[str], None] = print) -> bool:
    """Answer one request on ``server`` (a listening socket); False when it was closed."""
    try:
        conn, _ = server.accept()
    except OSError:
        return False
    with conn:
        try:
            request = receive(conn)
        except (ValueError, OSError) as error:
            log(f"[bridge] a request that could not be read: {error}")
            return True
        if not isinstance(request, dict):
            return True
        argv, payload = request.get("argv") or [], request.get("stdin") or ""
        ok, why = allowed(argv)
        if not ok:
            send(conn, {"code": 3, "stdout": "", "refused": why})
            return True
        code, output = run(life_command(argv), payload)
        send(conn, {"code": code, "stdout": output})
    return True


def ask(path: str, argv: Sequence[str], stdin_text: str) -> Tuple[int, str, str]:
    """The client: (exit code, standard output, refusal) of the life pass."""
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(path)
    with conn:
        send(conn, {"argv": list(argv), "stdin": stdin_text})
        answer = receive(conn) or {}
    return int(answer.get("code", 1)), str(answer.get("stdout") or ""), str(answer.get("refused") or "")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``bridge.py ask SOCKET [--account A] [--cwd DIR] -- COMMAND...``, in the owner's container: the
    life pass asked for through ./hbp's socket, the plan from standard input, its answer written to
    standard output. Returns the pass's exit code; 3 when it could not be asked for, 2 for a call it
    does not understand. --account and --cwd are taken and not used: ./hbp's life container sets both."""
    words = list(sys.argv[1:] if argv is None else argv)
    if len(words) < 2 or words[0] != "ask":
        print(__doc__, file=sys.stderr)
        return 2
    path = words[1]
    rest = words[2:]
    if "--" not in rest:
        print("bridge.py ask SOCKET [--account A] [--cwd DIR] -- COMMAND...", file=sys.stderr)
        return 2
    command = rest[rest.index("--") + 1:]
    try:
        code, output, refused = ask(path, command, sys.stdin.read())
    except OSError as error:
        print(f"the life pass could not be asked for ({error}): run withdraw through ./hbp "
              f"participants withdraw, which holds the way to a life container", file=sys.stderr)
        return 3
    if refused:
        print(f"refused: {refused}", file=sys.stderr)
    sys.stdout.write(output)
    sys.stdout.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
