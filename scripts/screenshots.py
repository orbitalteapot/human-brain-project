"""Pictures of the life in the realistic world, rendered by Godot.

    python scripts/screenshots.py --out docs           # GODOT_BIN, or world/realistic/bin
    python scripts/screenshots.py --out docs --xvfb    # no display: render under Xvfb
    python scripts/screenshots.py --renderer opengl3   # the simpler OpenGL renderer instead

Four pictures (``--scene mirror``, ``household``, or ``all``):

* ``life-owner-view.png`` — the owner's view (the visit client, 1280x720): standing in the
  hall behind the being, which stands before the hall mirror; its reflection, with the red
  spot on its forehead, looks back. The being has the look in ``world/being.json`` (fair
  skin, blond hair, blue eyes: the owner's choice).
* ``life-eye-mirror.png`` — the being's own eyes at that moment (its rendered view, 512x512,
  what borrowed vision sends to DINOv2): itself in the glass, the mark on its forehead.
* ``life-household.png`` — the owner's view in the living room on a winter evening (the
  stove lit, the lamp on, snow outside): the being with the household, Marit, Tobias,
  Ingrid and Nora, each saying a line of their own small talk, their names in the client's log.
* ``life-eye-household.png`` — the being's own eyes at that moment.

The house is drawn as the project draws it (``--placeholders``: files of the owner's own
are not used here). ``--renderer``: ``vulkan`` is Godot's full renderer (Forward+: global
illumination, ambient occlusion, soft shadows), the one a world PC draws with on its GPU
from a desktop; ``opengl3`` the simpler compatibility renderer; ``auto`` (the default)
takes Vulkan where a Vulkan driver works, a GPU's or Mesa's software one (lavapipe, on a
CPU under Xvfb). The script says which renderer and device drew the pictures: say so
where they are shown.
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
OWNER = (5.55, 3.55, 1.48, -0.06)    # behind it, looking up the hall at it and the glass

# The household on a winter evening, in the living room (plan metres; heading 0 is +x, east).
HOUSEHOLD_DATE = "2027-01-21"
HOUSEHOLD_CLOCK = 17.8                                # 17:48: the stove lit, the lamp on
HOUSEHOLD_BEING = (2.78, 1.63, -0.58)                 # in the middle of the room, facing the owner
HOUSEHOLD_PEOPLE = {"Ingrid": (1.62, 0.6, 0.75), "Marit": (1.48, 1.43, -0.25),
                    "Tobias": (2.69, 2.58, -0.84), "Nora": (3.32, 3.12, -1.92)}
HOUSEHOLD_OWNER = (4.7, 0.62, 2.5, -0.2)              # in the corner by the television, looking in
HOUSEHOLD_EYES = 2.62                                 # then the being turns to them: its own view
#: Which of each person's small-talk lines they say (world/household.json).
HOUSEHOLD_LINES = {"Marit": 2, "Tobias": 0, "Ingrid": 3, "Nora": 1}


#: The docs' pictures stay lean (tests/test_readme_links.py holds the README's to this).
LEAN_BYTES = 400_000


def save_lean(image, path: Path) -> None:
    """A PNG of the picture; over ``LEAN_BYTES``, in 256 colours, dithered."""
    from PIL import Image

    image.save(path, optimize=True)
    if path.stat().st_size >= LEAN_BYTES:
        palette = image.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
        image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)


def godot_binary() -> str:
    """The Godot binary: ``$GODOT_BIN``, ``godot`` or ``godot4`` on the PATH, else the one
    ``get_godot.py`` put in ``world/realistic/bin``; exits when there is none."""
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
    """A TCP port on this machine that nothing listens on now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


#: Each scene's pictures (kept under LEAN_BYTES).
SCENE_PICTURES = {"mirror": ("life-owner-view.png", "life-eye-mirror.png"),
                  "household": ("life-household.png", "life-eye-household.png")}
#: Software rasterisers: a picture drawn by one of these was rendered on a CPU.
CPU_DEVICES = ("llvmpipe", "lavapipe", "softpipe", "swiftshader")


def godot_command(godot: str, driver: str, xvfb: bool) -> list:
    """Godot in the realistic world's project with this rendering driver, under Xvfb if asked."""
    command = [godot, "--path", str(PROJECT), "--rendering-driver", driver]
    return (["xvfb-run", "-a", "-s", "-screen 0 1280x720x24"] + command) if xvfb else command


def renderer_line(output: str) -> str:
    """The line Godot prints when its renderer starts ("Vulkan 1.4 - Forward+ - Using Device
    ...", "OpenGL API 4.5 ... - Compatibility - Using Device ..."), or ""."""
    for line in output.splitlines():
        if " - Using Device" in line and ("Forward+" in line or "Compatibility" in line or "Mobile" in line):
            return line.strip()
    return ""


def rendered_with(output: str) -> str:
    """What drew the pictures, in words for their captions."""
    line = renderer_line(output)
    if not line:
        return "unknown (Godot printed no renderer line)"
    device = line.split("Using Device", 1)[1].lstrip(" #0123456789:").strip()
    device = device[len("Unknown - "):] if device.startswith("Unknown - ") else device
    where = " (on a CPU)" if any(name in line.lower() for name in CPU_DEVICES) else ""
    if "Forward+" in line:
        return f"Godot's full renderer, Forward+ on Vulkan{where}: {device}"
    if "Compatibility" in line:
        return f"Godot's simpler OpenGL renderer (compatibility){where}: {device}"
    return f"{line}{where}"


def choose_driver(godot: str, renderer: str, xvfb: bool) -> str:
    """``vulkan`` or ``opengl3``: ``auto`` starts Godot once with Vulkan and keeps it if
    Godot's full renderer came up (Godot falls back to OpenGL where Vulkan does not work)."""
    if renderer != "auto":
        return renderer
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        probe = Path(folder) / "probe.gd"
        probe.write_text("extends SceneTree\n\nfunc _initialize() -> void:\n\tquit(0)\n")
        try:
            done = subprocess.run(godot_command(godot, "vulkan", xvfb) + ["--script", str(probe)],
                                  capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            return "opengl3"
    return "vulkan" if "Forward+" in renderer_line(done.stdout + done.stderr) else "opengl3"


def seconds(args, base: float) -> str:
    """A client's or the world's time limit, scaled for a slower renderer (``--time-scale``)."""
    return str(round(base * args.time_scale))


def launch(godot: str, args, xvfb: bool, log: Path, driver: str = "vulkan") -> subprocess.Popen:
    """Start Godot in the realistic world's project with ``args`` after ``--``, its output into ``log``,
    in a process group of its own (so ``stop`` ends Xvfb with it)."""
    command = godot_command(godot, driver, xvfb)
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


def wait_for(port: int, server: subprocess.Popen, log: Path, seconds: float = 120) -> None:
    """Wait until the world listens on ``port``; exits, pointing at ``log``, when the server stops first
    or ``seconds`` pass."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            if time.monotonic() > deadline or server.poll() is not None:
                raise SystemExit("the world did not start: see " + str(log)) from None
            time.sleep(0.3)


def owner_key(logs: Path, port: int, token: str) -> Path:
    """The owner joins with this run's admin token, from a file only the owner reads."""
    key = logs / f"screenshot-owner-{port}.token"
    key.touch(mode=0o600)
    key.chmod(0o600)
    key.write_text(token + "\n")
    return key


def mirror(args, godot: str, logs: Path) -> None:
    """The being before the hall mirror with a red spot on its forehead: the owner's view
    and its own eyes (``life-owner-view.png``, ``life-eye-mirror.png``)."""
    import secrets

    import numpy as np
    from PIL import Image

    from world.api import Action
    from world.realistic_client import RealisticWorld

    port = free_port()
    token = secrets.token_urlsafe(16)                # this world's admin token, for this run
    server = launch(godot, ["--server", "--clock", "sim", "--start", "10:30", "--pace", "lockstep",
                            "--port", str(port), "--no-people", "--quit-after", seconds(args, 600),
                            "--admin-token", token, "--placeholders"],
                    args.xvfb, logs / "screenshot-world.log", args.driver)
    visit = None
    try:
        wait_for(port, server, logs / "screenshot-world.log")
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
        visit = launch(godot, ["--visit", f"127.0.0.1:{port}", "--name", "Owner",
                               "--join-token-file", str(owner_key(logs, port, token)),
                               "--at", ",".join(map(str, OWNER)), "--screenshot", str(shot),
                               "--screenshot-after", seconds(args, 30), "--quit-after", seconds(args, 60),
                               "--placeholders"],
                       args.xvfb, logs / "screenshot-visit.log", args.driver)
        began = time.monotonic()
        while visit.poll() is None and time.monotonic() - began < 180 * args.time_scale:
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


def household(args, godot: str, logs: Path) -> None:
    """The being at home with the household on a winter evening: 21 January, a little before
    six, dark outside, the living room's lamp on and the stove lit (Marit lights it at 16:45).
    Marit and Tobias are in the living room by their day; Ingrid (coffee in the kitchen) and
    Nora (home at 17:30, cooking) are asked in for the picture, and each says a line of their
    own small talk (``world/household.json``), which the owner's client shows with their
    names (``life-household.png``; the being's own eyes, ``life-eye-household.png``)."""
    import json
    import secrets

    import numpy as np
    from PIL import Image

    from world.api import Action
    from world.realistic_client import RealisticWorld

    port = free_port()
    token = secrets.token_urlsafe(16)
    server = launch(godot, ["--server", "--clock", "sim", "--date", HOUSEHOLD_DATE, "--start", "16:40",
                            "--pace", "lockstep", "--port", str(port), "--quit-after", seconds(args, 900),
                            "--admin-token", token, "--placeholders"],
                    args.xvfb, logs / "screenshot-household-world.log", args.driver)
    visit = None
    try:
        wait_for(port, server, logs / "screenshot-household-world.log")
        world = RealisticWorld(f"ws://127.0.0.1:{port}/ws", view_size=args.eye_size, timeout=600,
                               admin_token=token)
        world.join(args.name, unnamed=True)              # it has no name until its owner gives it one
        world.place(args.name, *HOUSEHOLD_BEING)
        while world.snapshot()["clock"] < HOUSEHOLD_CLOCK:   # the evening comes: the fire, the lamps
            world.advance(300)
        for name, (x, y, heading) in HOUSEHOLD_PEOPLE.items():
            world.place(name, x, y, heading)
        world.place(args.name, *HOUSEHOLD_BEING)
        obs = world.act(args.name, Action())
        shot = args.out / "life-household.png"
        shot.unlink(missing_ok=True)
        visit = launch(godot, ["--visit", f"127.0.0.1:{port}", "--name", "Owner",
                               "--join-token-file", str(owner_key(logs, port, token)),
                               "--at", ",".join(map(str, HOUSEHOLD_OWNER)), "--screenshot", str(shot),
                               "--screenshot-after", seconds(args, 45), "--quit-after", seconds(args, 75),
                               "--placeholders"],
                       args.xvfb, logs / "screenshot-household-visit.log", args.driver)
        began = time.monotonic()
        while visit.poll() is None and not any(a.get("name") == "Owner" for a in world.snapshot()["agents"]):
            if time.monotonic() - began > 120 * args.time_scale:
                raise SystemExit("the owner's client did not join: see "
                                 + str(logs / "screenshot-household-visit.log"))
            time.sleep(0.5)
        time.sleep(8.0 * args.time_scale)                # the client draws the house first
        lines = json.loads((ROOT / "world" / "household.json").read_text(encoding="utf-8"))["household"]
        said = {p["name"]: p["small_talk"][HOUSEHOLD_LINES[p["name"]]] for p in lines if p["name"] in HOUSEHOLD_LINES}
        for _ in range(3):                               # their greetings first
            obs = world.act(args.name, Action())
            time.sleep(0.3)
        for name, text in said.items():                  # a few ticks apart: the client logs each
            world.say_as(name, text)
            for _ in range(3):
                obs = world.act(args.name, Action())
                time.sleep(0.3)
        for name, (x, y, heading) in HOUSEHOLD_PEOPLE.items():   # back where the picture has them
            world.place(name, x, y, heading)
        for _ in range(2):
            obs = world.act(args.name, Action())
            time.sleep(0.2)
        while visit.poll() is None and time.monotonic() - began < 240 * args.time_scale:   # the world waits
            time.sleep(0.5)
        world.place(args.name, HOUSEHOLD_BEING[0], HOUSEHOLD_BEING[1], HOUSEHOLD_EYES)
        obs = world.act(args.name, Action())
        eye = np.frombuffer(obs.view, dtype=np.uint8).reshape(obs.view_size, obs.view_size, 3)
        Image.fromarray(eye).save(args.out / "life-eye-household.png")
        print(f"the being sees: {[(s.kind, s.name) for s in obs.seen if s.kind == 'person']}")
        print(f"saved {args.out / 'life-eye-household.png'} ({obs.view_size}x{obs.view_size})")
        print(f"saved {shot}" if shot.exists() else f"no owner's view: see {logs / 'screenshot-household-visit.log'}")
        world.close()
    finally:
        for process in (visit, server):
            if process is not None:
                stop(process)


def main(argv=None) -> int:
    """The command line (the module docstring): render the scenes asked for and keep each picture under
    ``LEAN_BYTES``, saying which renderer drew them."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    parser.add_argument("--xvfb", action="store_true", help="render under Xvfb (no display)")
    parser.add_argument("--name", default="Nova", help="the being in the pictures")
    parser.add_argument("--eye-size", type=int, default=512)
    parser.add_argument("--scene", choices=["mirror", "household", "all"], default="all")
    parser.add_argument("--renderer", choices=["auto", "vulkan", "opengl3"], default="auto",
                        help="vulkan: Godot's full renderer (Forward+); opengl3: the simpler one; "
                             "auto: vulkan where it works")
    parser.add_argument("--time-scale", type=float, default=0.0,
                        help="how many times longer the clients take before their pictures (default: 1 "
                             "with opengl3, 4 with vulkan, whose first frames compile its shaders)")
    args = parser.parse_args(argv)

    godot = godot_binary()
    args.out = args.out.resolve()            # the visit client works in the Godot project's folder
    args.out.mkdir(parents=True, exist_ok=True)
    logs = Path(os.environ.get("TMPDIR", "/tmp"))
    args.driver = choose_driver(godot, args.renderer, args.xvfb)
    args.time_scale = args.time_scale or (4.0 if args.driver == "vulkan" else 1.0)
    print(f"rendering driver: {args.driver}")
    scenes = [("mirror", mirror, "screenshot-visit.log"), ("household", household, "screenshot-household-visit.log")]
    for name, scene, log in scenes:
        if args.scene in (name, "all"):
            scene(args, godot, logs)
            print(f"rendered with: {rendered_with((logs / log).read_text(errors='replace'))}")
            for picture in SCENE_PICTURES[name]:
                if (args.out / picture).exists():
                    from PIL import Image

                    save_lean(Image.open(args.out / picture).convert("RGB"), args.out / picture)
    return 0


if __name__ == "__main__":
    sys.exit(main())
