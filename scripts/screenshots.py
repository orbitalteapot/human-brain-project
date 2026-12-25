"""Pictures of the life in the realistic world, rendered by Godot.

    python scripts/screenshots.py --out docs           # GODOT_BIN, or world/realistic/bin
    python scripts/screenshots.py --out docs --xvfb    # no display: render under Xvfb (CPU)

Two pictures:

* ``life-owner-view.png`` — the owner's view (the visit client, 1280x720): standing in the
  hall behind the being, which stands before the hall mirror; its reflection, with the red
  spot on its forehead, looks back. The being has the look in ``world/being.json`` (fair
  skin, blond hair, blue eyes: the owner's choice).
* ``life-eye-mirror.png`` — the being's own eyes at that moment (its rendered view, 512x512,
  what borrowed vision sends to DINOv2): itself in the glass, the mark on its forehead.

Rendered with whatever assets are present: on a machine without ``fetch_assets.py``'s
downloads that is the placeholder geometry (say so where the pictures are shown); with
the fetched CC0 materials, sky and models on the world PC, the same script shows those.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "world" / "realistic"

BEING = (6.0, 6.75, 1.5708)          # in the hall, facing the mirror on its north wall
OWNER = (5.55, 3.1, 1.48, -0.06)     # behind it, looking up the hall at it and the glass


def godot_binary() -> str:
    sys.path.insert(0, str(PROJECT))
    try:
        import get_godot
        found = os.environ.get("GODOT_BIN") or shutil.which("godot") or shutil.which("godot4") \
            or (str(get_godot.find_binary()) if get_godot.find_binary() else None)
    finally:
        sys.path.remove(str(PROJECT))
    if not found:
        raise SystemExit("no Godot binary: set GODOT_BIN or run world/realistic/get_godot.py")
    return found


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(godot: str, args, xvfb: bool, log: Path) -> subprocess.Popen:
    command = [godot, "--path", str(PROJECT)]
    if xvfb:
        command = (["xvfb-run", "-a", "-s", "-screen 0 1280x720x24"] + command
                   + ["--rendering-driver", "opengl3"])
    # Its own process group: under xvfb-run, Godot and Xvfb are its children, and stopping
    # it must stop them too (stop()).
    return subprocess.Popen(command + ["--"] + list(args), stdout=log.open("w"),
                            stderr=subprocess.STDOUT, start_new_session=True)


def stop(process: subprocess.Popen) -> None:
    """Stop a launched process and everything in its group (xvfb-run's Godot and Xvfb)."""
    import signal

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)          # whatever of the group is still there
    except (ProcessLookupError, PermissionError):
        pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    parser.add_argument("--xvfb", action="store_true", help="render under Xvfb (no display)")
    parser.add_argument("--name", default="Nova", help="the being in the pictures")
    parser.add_argument("--eye-size", type=int, default=512)
    args = parser.parse_args(argv)

    from world.api import Action
    from world.realistic_client import RealisticWorld

    import numpy as np
    from PIL import Image

    godot = godot_binary()
    args.out = args.out.resolve()            # the visit client works in the Godot project's folder
    args.out.mkdir(parents=True, exist_ok=True)
    port = free_port()
    logs = Path(os.environ.get("TMPDIR", "/tmp"))
    import secrets

    token = secrets.token_urlsafe(16)                # this world's admin token, for this run
    server = launch(godot, ["--server", "--clock", "sim", "--start", "10:30", "--pace", "lockstep",
                            "--port", str(port), "--no-people", "--quit-after", "600",
                            "--admin-token", token],
                    args.xvfb, logs / "screenshot-world.log")
    visit = None
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                if time.monotonic() > deadline or server.poll() is not None:
                    raise SystemExit("the world did not start: see " + str(logs / "screenshot-world.log"))
                time.sleep(0.3)
        world = RealisticWorld(f"ws://127.0.0.1:{port}/ws", view_size=args.eye_size, timeout=120,
                               admin_token=token)
        world.join(args.name)
        world.place(args.name, *BEING)
        world.mark(args.name, "red spot", "forehead", True)
        obs = world.act(args.name, Action())
        # The owner walks in with the visit client and takes a picture after a few seconds;
        # the being keeps acting (lockstep: the world steps as it acts).
        shot = args.out / "life-owner-view.png"
        shot.unlink(missing_ok=True)                    # "saved" only for a picture taken now
        key = logs / f"screenshot-owner-{port}.token"          # the owner joins with this run's admin token
        key.touch(mode=0o600)
        key.chmod(0o600)
        key.write_text(token + "\n")
        visit = launch(godot, ["--visit", f"127.0.0.1:{port}", "--name", "Owner", "--join-token-file", str(key),
                               "--at", ",".join(map(str, OWNER)), "--screenshot", str(shot),
                               "--screenshot-after", "30", "--quit-after", "60"],
                       args.xvfb, logs / "screenshot-visit.log")
        began = time.monotonic()
        while visit.poll() is None and time.monotonic() - began < 180:
            obs = world.act(args.name, Action())
            time.sleep(0.1)
        eye = np.frombuffer(obs.view, dtype=np.uint8).reshape(obs.view_size, obs.view_size, 3)
        Image.fromarray(eye).save(args.out / "life-eye-mirror.png")
        seen = [s for s in obs.seen if s.reflection or s.kind == "mirror"]
        print(f"the being sees: {[(s.kind, s.name, s.marks) for s in seen]}")
        print(f"saved {args.out / 'life-eye-mirror.png'} ({obs.view_size}x{obs.view_size})")
        print(f"saved {shot}" if shot.exists() else f"no owner's view: see {logs / 'screenshot-visit.log'}")
        world.close()
    finally:
        for process in (visit, server):
            if process is not None:
                stop(process)
    return 0


if __name__ == "__main__":
    sys.exit(main())
