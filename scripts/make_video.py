"""The capabilities film: a few minutes of the system as it is, from real footage, captioned.

    python scripts/make_video.py --xvfb                       # everything, into outputs/video/
    python scripts/make_video.py --xvfb --quality medium      # lighter on a CPU (no global illumination)
    python scripts/make_video.py --only godot winter-outside  # one stage (and, for godot, some shots)
    python scripts/make_video.py --only assemble              # the film again from what is made

It makes ``OUT/hbp-capabilities.mp4`` (1280x720, H.264, captions burned in, no sound) and
``OUT/contact-sheet.png`` (a frame of each scene), in stages that keep what they made
(``--force`` makes it again):

* ``godot``: the house filmed in Godot (``scripts/video_scenes.gd``): dated worlds from
  slowly moving cameras, one winter day in time-lapse and a Midsummer evening, the
  household as the owner's visit client sees it (a world served by a headless Godot that
  this script stages and steps in lockstep with the client's frames), and the being with
  its own eyes before the hall mirror (two passes: the camera's view, then its eyes). One
  rendering Godot at a time (the household's world beside it is headless). ``--renderer
  vulkan`` is Godot's full renderer (Forward+), ``opengl3`` the simpler one; ``--quality``
  is the world's own (``high`` by default, as the world PC draws on its GPU). The captions
  say what drew the shots, as the shots record it.
* ``mind``: a tiny untrained brain (``--preset cpu``) living in the reference world
  (``live_in_world.py --world inprocess``), its ``/mind`` page recorded by a browser while
  a line is said to it there (``scripts/video_pages.cjs``, Node and Playwright).
* ``pages``: the README's illustrations (``docs/img/*-dark.svg``) and the research reports
  of a made-up life (``brain/research/synthetic*.py``: demo data, not measurements).
* ``assemble``: the scenes with their captions, title and end cards, cross-faded (ffmpeg).

Nothing is staged as more than it is: where the being moves in a shot, the film's script
moves it, and the captions say so; the report pages say "demo data"; the end card says what
has run and what has not.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PROJECT = ROOT / "world" / "realistic"
SCENES_GD = ROOT / "scripts" / "video_scenes.gd"
PAGES_JS = ROOT / "scripts" / "video_pages.cjs"

W, H = 1280, 720
FPS = 24                    # the film's
SHOT_FPS = 12               # Godot's frames (a CPU draws seconds per frame)
NAVY = (14, 23, 38)
REPOSITORY = "github.com/orbitalteapot/human-brain-project"

#: The Godot shots (scripts/video_scenes.gd's names): camera shots, the being's (two passes)
#: and the household's (a visit). winter-day makes day-outside and day-inside.
CAMERA_SHOTS = ["winter-outside", "summer-outside", "living-evening", "hall-mirror", "winter-day", "midsummer-evening"]
BEING_SHOTS = ["being-look", "mirror"]
VISIT_SHOT = "household"

#: The household on a winter evening, as scripts/screenshots.py stages it: 21 January, the
#: stove lit by Marit at 16:45, dark outside; everyone in the living room (plan metres, heading).
HOUSEHOLD = {"date": "2027-01-21", "start": "16:40", "until": 17.8, "being": (2.78, 1.63, -0.58),
             "people": {"Ingrid": (1.62, 0.6, 0.75), "Marit": (1.48, 1.43, -0.25), "Tobias": (2.69, 2.58, -0.84),
                        "Nora": (3.32, 3.12, -1.92)},
             # [second of the film, who, their own small talk (world/household.json)], cued
             "lines": [(3.0, "Marit", "I like the house when it's quiet."), (6.0, "Tobias", "Do you want to play ball?"),
                       (9.0, "Ingrid", "Shall we have coffee and waffles?"), (12.0, "Nora", "Shall we put a film on later?")]}


# ------------------------------------------------------------------------ helpers --
def font(name: str, size: int):
    """A font by its Inter name (``Inter-Medium``...), else DejaVu (its mono for a ``Mono`` name), else
    Pillow's own."""
    from PIL import ImageFont

    candidates = [f"/usr/share/fonts/opentype/inter/{name}.otf"]
    if "Mono" in name:
        candidates = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
    candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if "Bold" in name
                      else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def log(text: str) -> None:
    """Print a line at once."""
    print(text, flush=True)


def free_port() -> int:
    """A TCP port on this machine that nothing listens on now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop(process) -> None:
    """Stop a process this script started, and its group (xvfb-run's Godot and Xvfb)."""
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(15)
    except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def nice(command: list) -> list:
    """``command`` run ``--nice`` nicer (as it is with ``--nice 0``)."""
    return ["nice", "-n", str(ARGS.nice)] + command if ARGS.nice else command


# ------------------------------------------------------------------- stage: godot --
def godot_command(extra: list, headless: bool = False) -> list:
    """Godot in the realistic world's project with ``extra`` arguments: headless (the household's
    world), or drawing with ``--renderer`` at ``SHOT_FPS`` without sound, under Xvfb with ``--xvfb``."""
    from screenshots import godot_binary

    godot = ARGS.godot or godot_binary()
    if headless:
        return nice([godot, "--headless", "--path", str(PROJECT)] + extra)
    command = [godot, "--path", str(PROJECT), "--rendering-driver", ARGS.renderer, "--audio-driver", "Dummy",
               "--fixed-fps", str(SHOT_FPS)] + extra
    if ARGS.xvfb:
        command = ["xvfb-run", "-a", "-s", f"-screen 0 {W}x{H}x24"] + command
    return nice(command)


def film(shots_dir: Path, names: list, *more: str, log_name: str) -> subprocess.Popen:
    """Start ``video_scenes.gd`` filming the named shots into ``shots_dir`` (with the ``more`` options),
    its output into ``<log_name>.log``."""
    command = godot_command(["--script", str(SCENES_GD), "--", str(shots_dir), f"quality={ARGS.quality}",
                             f"fps={SHOT_FPS}", f"length={ARGS.length}"] + list(more) + names)
    out = (shots_dir / f"{log_name}.log").open("w")
    return subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def made(folder: Path) -> bool:
    """Whether a shot is finished (its ``shot.json`` written) and ``--force`` does not ask for it again."""
    return (folder / "shot.json").exists() and not ARGS.force


def wait(process: subprocess.Popen, what: str) -> None:
    """Wait for a filming Godot to end (stopping it on Ctrl-C); an exit status other than 0 is said, not
    raised."""
    try:
        code = process.wait()
    except KeyboardInterrupt:
        stop(process)
        raise
    if code != 0:
        log(f"  {what}: Godot ended with {code}; see the log in {ARGS.out / 'shots'}")


def render_godot(chosen: list) -> None:
    """The ``godot`` stage: each camera shot, the being's shots in two passes (the camera's view, then
    its eyes) and the household's visit, skipping what is made already; ``chosen`` names the shots to
    make (empty: all)."""
    shots = ARGS.out / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    produces = {"winter-day": ["day-outside", "day-inside"]}
    for name in CAMERA_SHOTS:
        if chosen and name not in chosen:
            continue
        if all(made(shots / part) for part in produces.get(name, [name])):
            log(f"godot {name}: made already")
            continue
        log(f"godot {name} ...")
        began = time.monotonic()
        wait(film(shots, [name], log_name=name), name)
        log(f"godot {name}: {time.monotonic() - began:.0f} s")
    for name in BEING_SHOTS:
        if chosen and name not in chosen:
            continue
        if made(shots / name) and (shots / name / "e00000.png").exists():
            log(f"godot {name}: made already")
            continue
        # Two passes over the same scripted moments: the camera's view, then its own eyes
        # (together they hold more memory than a CPU's renderer should).
        for view in ("owner", "eyes"):
            log(f"godot {name} ({view}) ...")
            began = time.monotonic()
            wait(film(shots, [name], f"view={view}", log_name=f"{name}-{view}"), name)
            log(f"godot {name} ({view}): {time.monotonic() - began:.0f} s")
    if (not chosen or VISIT_SHOT in chosen) and not made(shots / VISIT_SHOT):
        log(f"godot {VISIT_SHOT} ...")
        began = time.monotonic()
        visit_shot(shots)
        log(f"godot {VISIT_SHOT}: {time.monotonic() - began:.0f} s")


def visit_shot(shots: Path) -> None:
    """The owner's visit client in the living room on a winter evening: a headless world
    staged as scripts/screenshots.py stages it, stepped a tick for every 0.2 s of film as the
    client writes its frames (lockstep), the people's cued lines said at their moments."""
    from world.api import Action, TICK_SECONDS
    from world.realistic_client import RealisticWorld

    folder = shots / VISIT_SHOT
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    port = free_port()
    token = secrets.token_urlsafe(24)
    key = folder / ".owner-token"            # the owner joins with this run's admin token
    key.touch(mode=0o600)
    key.write_text(token + "\n")
    server = subprocess.Popen(godot_command(["--", "--server", "--clock", "sim", "--date", HOUSEHOLD["date"],
                                             "--start", HOUSEHOLD["start"], "--pace", "lockstep", "--port", str(port),
                                             "--bind", "127.0.0.1", "--admin-token", token, "--being-token-file",
                                             str(folder / ".being-token"), "--placeholders", "--quit-after", "14400"],
                                            headless=True),
                              stdout=(folder / "world.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    client = None
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                if time.monotonic() > deadline or server.poll() is not None:
                    raise SystemExit(f"the world did not start: see {folder / 'world.log'}")
                time.sleep(0.5)
        world = RealisticWorld(f"ws://127.0.0.1:{port}/ws", view_size=0, timeout=600, admin_token=token)
        being = "Nova"
        world.join(being, unnamed=True)                   # no name until its owner gives it one
        world.place(being, *HOUSEHOLD["being"])
        while world.snapshot()["clock"] < HOUSEHOLD["until"]:   # the evening comes: the fire, the lamps
            world.advance(300)
        for name, (x, y, heading) in HOUSEHOLD["people"].items():
            world.place(name, x, y, heading)
        world.place(being, *HOUSEHOLD["being"])
        client = film(shots, [VISIT_SHOT], f"server=127.0.0.1:{port}", f"token={key}", log_name=VISIT_SHOT)
        while not (folder / "joined").exists():        # the owner is in: a few ticks send everyone
            if client.poll() is not None:
                raise SystemExit(f"the visit client ended: see {shots / (VISIT_SHOT + '.log')}")
            time.sleep(1.0)
        world.act(being, Action())                     # one tick: the client is sent everyone
        while not (folder / "rolling").exists() and client.poll() is None:
            time.sleep(1.0)
        ticks, lines = 0, list(HOUSEHOLD["lines"])
        per_tick = TICK_SECONDS / ARGS.length if ARGS.length > 0 else TICK_SECONDS
        while client.poll() is None:
            film_seconds = len(list(folder.glob("f*.png"))) / SHOT_FPS
            while ticks * per_tick < film_seconds:
                while lines and lines[0][0] <= ticks * per_tick:
                    _, who, text = lines.pop(0)
                    world.say_as(who, text)
                world.act(being, Action())
                ticks += 1
            time.sleep(0.3)
        world.close()
        if client.returncode != 0:
            log(f"  the visit client ended with {client.returncode}")
    finally:
        stop(client)
        stop(server)
        for secret in (key, folder / ".being-token"):
            secret.unlink(missing_ok=True)


# -------------------------------------------------------------------- stage: mind --
def node_command(*args: str) -> list:
    """``video_pages.cjs`` run by Node with ``args``."""
    return nice(["node", str(PAGES_JS)] + list(args))


def node_env() -> dict:
    """The environment for Node, with ``--node-path`` as ``NODE_PATH`` (where Playwright is)."""
    env = dict(os.environ)
    if ARGS.node_path:
        env["NODE_PATH"] = ARGS.node_path
    return env


def record_mind() -> None:
    """The ``mind`` stage: a tiny untrained brain lives in the reference world while a browser records
    its ``/mind`` page as a line is said to it; its life's folder (its record and page token) is removed
    afterwards."""
    folder = ARGS.out / "mind"
    if (folder / "mind.json").exists() and not ARGS.force:
        log("mind: made already")
        return
    if folder.exists():
        shutil.rmtree(folder)
    life_dir = folder / "life"
    life_dir.mkdir(parents=True)
    port = free_port()
    log("mind: a tiny brain lives in the reference world ...")
    # Untrained, and with no teacher where the life would otherwise be given its preset's.
    usage = subprocess.run([sys.executable, str(ROOT / "live_in_world.py"), "--help"], capture_output=True,
                           text=True, cwd=ROOT).stdout
    untaught = ["--teacher", "none"] if "--teacher" in usage else []
    life = subprocess.Popen(nice([sys.executable, str(ROOT / "live_in_world.py"), "--world", "inprocess",
                                  "--checkpoint", str(life_dir / "checkpoints" / "life.pt"), "--preset", "cpu",
                                  "--modalities", "text,scene", "--port", str(port),
                                  "--research-root", str(life_dir / "research")] + untaught),
                            cwd=life_dir, stdout=(folder / "life.log").open("w"), stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        token = life_dir / "research" / ".page-token"
        deadline = time.monotonic() + 600
        while "Interface: http" not in (folder / "life.log").read_text(errors="replace") or not token.exists():
            if time.monotonic() > deadline or life.poll() is not None:
                raise SystemExit(f"the life did not start: see {folder / 'life.log'}")
            time.sleep(2)
        time.sleep(20)                                    # it lives a little first
        done = subprocess.run(node_command("mind", f"http://127.0.0.1:{port}/mind", str(token), str(folder), "26"),
                              env=node_env(), capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise SystemExit(f"recording /mind failed: {done.stderr[-2000:]}")
        log("mind: recorded")
    finally:
        stop(life)
        shutil.rmtree(life_dir, ignore_errors=True)       # its record and token: not kept


# ------------------------------------------------------------------- stage: pages --
ILLUSTRATIONS = ["day", "how-it-works", "growing-up", "where-it-runs", "safety"]


def render_pages() -> None:
    """The ``pages`` stage: the README's illustrations as pictures, and two research reports of a
    made-up life (a visit's report, the milestones)."""
    folder = ARGS.out / "pages"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ILLUSTRATIONS:
        out = folder / f"{name}.png"
        if out.exists() and not ARGS.force:
            continue
        subprocess.run(node_command("picture", str(ROOT / "docs" / "img" / f"{name}-dark.svg"), str(out), "960", "2",
                                    "dark"), env=node_env(), check=True, timeout=300)
        log(f"pages: {out.name}")
    session, milestones = folder / "report-session.png", folder / "report-milestones.png"
    if (session.exists() and milestones.exists()) and not ARGS.force:
        return
    from brain.research import analysis as an
    from brain.research import report as rp
    from brain.research import synthetic, synthetic_development

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "research"
        made_ = synthetic.make_record(root, days=3, forget="Ben")   # demo data: a made-up life
        first = made_["sessions"][0]
        html = Path(tmp) / "session.html"
        html.write_text(rp.session_report(an.load(root, session=first), first), encoding="utf-8")
        subprocess.run(node_command("picture", str(html), str(session), "1280", "1", "light"), env=node_env(),
                       check=True, timeout=300)
        log(f"pages: {session.name}")
        root2 = Path(tmp) / "development"
        synthetic_development.make_development(root2)
        html2 = Path(tmp) / "milestones.html"
        subprocess.run([sys.executable, "-m", "brain.research.report", "--milestones", "--root", str(root2),
                        "--out", str(html2)], cwd=ROOT, check=True, timeout=600, capture_output=True)
        subprocess.run(node_command("picture", str(html2), str(milestones), "1280", "1", "light"), env=node_env(),
                       check=True, timeout=300)
        log(f"pages: {milestones.name}")


# ---------------------------------------------------------------- stage: assemble --
class Captions:
    """Words on the picture: a soft dark band at the foot with a white line (and a smaller
    grey one under it), a chapter tag at the top left, a clock at the top right."""

    def __init__(self):
        self.cache = {}

    def band(self, text: str, note: str = "", top_band: bool = False):
        """The caption layer: ``text`` in white and ``note`` in grey under it, centred on a dark band
        that fades in at the foot (``top_band``: at the top); cached."""
        from PIL import Image, ImageDraw

        key = ("band", text, note, top_band)
        if key in self.cache:
            return self.cache[key]
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        main, small = font("Inter-Medium", 29), font("Inter-Regular", 20)
        lines = wrap(text, main, 1120)
        notes = wrap(note, small, 1120) if note else []
        height = 30 + 38 * len(lines) + (8 + 27 * len(notes) if notes else 0) + 24
        top = 0 if top_band else H - height
        grad = Image.new("RGBA", (W, height + 70), (0, 0, 0, 0))
        g = ImageDraw.Draw(grad)
        for y in range(height + 70):
            a = min(1.0, (height + 70 - y if top_band else y) / 70.0)
            g.line([(0, y), (W, y)], fill=NAVY + (int(222 * a ** 1.3),))
        layer.alpha_composite(grad, (0, 0 if top_band else top - 70))
        d = ImageDraw.Draw(layer)
        y = top + (22 if top_band else 28)
        for line in lines:
            w = d.textlength(line, font=main)
            d.text(((W - w) / 2, y), line, font=main, fill=(255, 255, 255))
            y += 38
        y += 8
        for line in notes:
            w = d.textlength(line, font=small)
            d.text(((W - w) / 2, y), line, font=small, fill=(176, 192, 214))
            y += 27
        self.cache[key] = layer
        return layer

    def tag(self, text: str, right: bool = False, warn: bool = False):
        """A rounded tag layer at the top left (``right``: the top right; ``warn``: amber); cached."""
        from PIL import Image, ImageDraw

        key = ("tag", text, right, warn)
        if key in self.cache:
            return self.cache[key]
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        f = font("Inter-SemiBold", 20)
        w = d.textlength(text, font=f)
        x = W - 24 - w - 32 if right else 24
        d.rounded_rectangle((x, 20, x + w + 32, 58), radius=19, fill=(154, 103, 0, 235) if warn else NAVY + (190,))
        d.text((x + 16, 27), text, font=f, fill=(255, 255, 255) if warn else (235, 241, 250))
        self.cache[key] = layer
        return layer


def wrap(text: str, f, width: int) -> list:
    """``text`` broken into lines no wider than ``width`` pixels in the font ``f``."""
    from PIL import Image, ImageDraw

    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if d.textlength(trial, font=f) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


CAP = Captions()


def faded(layer, alpha: float):
    """A layer with its opacity scaled by ``alpha`` (the layer itself at 1)."""
    if alpha >= 0.999:
        return layer
    out = layer.copy()
    out.putalpha(layer.getchannel("A").point(lambda v: int(v * max(0.0, alpha))))
    return out


#: Words keep this far from a piece's ends, so that they are gone before the next piece
#: fades in over it (the cross-fades are 0.5 to 0.8 s).
CLEAR = 0.8


def dress(frame, t: float, duration: float, chapter: str, captions: list, clock: str = "", stamp: str = "",
          top: bool = False, tag_until: float = 0.0):
    """The frame with its chapter tag (until tag_until, if given), its clock (or a stamp such
    as "Demo data") and the captions due at t: [(from, to, text, note)], in a band at the foot
    (top: at the top)."""
    frame = frame.convert("RGBA")
    if chapter:
        until = tag_until or duration - CLEAR
        alpha = min(1.0, t / 0.6, (until - t) / 0.4)
        if alpha > 0:
            frame.alpha_composite(faded(CAP.tag(chapter), alpha))
    if clock:
        frame.alpha_composite(CAP.tag(clock, right=True))
    if stamp:
        frame.alpha_composite(CAP.tag(stamp, right=True, warn=True))
    for start, end, text, note in captions:
        start = max(start, CLEAR)
        end = duration - CLEAR if end is None else min(end, duration - CLEAR)
        if start <= t < end:
            alpha = min(1.0, (t - start) / 0.35, (end - t) / 0.35)
            frame.alpha_composite(faded(CAP.band(text, note, top), alpha))
    return frame.convert("RGB")


class Segment:
    """One piece of the film: frames made by a function of the second, written by ffmpeg."""

    def __init__(self, name: str, duration: float, draw, scene: str):
        self.name, self.duration, self.draw, self.scene = name, duration, draw, scene
        self.peek = duration * 0.5             # its moment on the contact sheet

    def write(self, path: Path) -> None:
        """Draw every frame at ``FPS`` and encode them with ffmpeg into ``path``."""
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "15",
                   "-pix_fmt", "yuv420p", str(path)]
        ff = subprocess.Popen(command, stdin=subprocess.PIPE)
        n = int(round(self.duration * FPS))
        for i in range(n):
            frame = self.draw(i / FPS)
            if frame.size != (W, H):
                frame = frame.resize((W, H))
            ff.stdin.write(frame.convert("RGB").tobytes())
        ff.stdin.close()
        if ff.wait() != 0:
            raise SystemExit(f"ffmpeg could not write {path}")


def load(path: Path):
    """A picture file, as RGB."""
    from PIL import Image

    return Image.open(path).convert("RGB")


def shot_frames(name: str):
    """A Godot shot's folder, its frames in order, and its ``shot.json`` record (empty when missing)."""
    folder = ARGS.out / "shots" / name
    frames = sorted(folder.glob("f*.png"))
    meta = json.loads((folder / "shot.json").read_text()) if (folder / "shot.json").exists() else {}
    return folder, frames, meta


def drawn_by() -> tuple:
    """What drew the Godot shots, in words for the captions: (the renderer, where), as the
    shots' own records say (shot.json: the adapter and the rendering method)."""
    adapter, method = "", ""
    for shot in sorted((ARGS.out / "shots").glob("*/shot.json")):
        meta = json.loads(shot.read_text())
        adapter, method = str(meta.get("adapter", "")), str(meta.get("method", ""))
        break
    renderer = "Godot's full renderer" if method == "forward_plus" else "Godot's simpler OpenGL renderer"
    cpu = any(name in adapter.lower() for name in ("llvmpipe", "lavapipe", "softpipe", "swiftshader"))
    return renderer, "on a CPU here" if cpu or not adapter else f"on {adapter.split('(')[0].strip()}"


def clock_text(hours: float) -> str:
    """Hours of the day as ``HH:MM``."""
    minutes = int(round(hours * 60)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def godot_segment(name: str, chapter: str, captions: list, date_words: str = "", scene: str = "",
                  first: int = 0, tag: bool = True, top: bool = False) -> Segment:
    """A Godot shot's frames from the first'th, captioned (with the clock, given date_words;
    tag: the chapter's name on it; top: the captions at the top)."""
    folder, frames, meta = shot_frames(name)
    if not frames:
        raise SystemExit(f"no frames for {name}: run the godot stage")
    frames = frames[first:]
    duration = len(frames) / SHOT_FPS
    clocks = meta.get("clock", [])[first:]
    cache = {}

    def draw(t: float):
        k = min(len(frames) - 1, int(t * SHOT_FPS))
        if k not in cache:
            cache.clear()
            cache[k] = load(frames[k])
        clock = f"{date_words} · {clock_text(clocks[k])}" if date_words and k < len(clocks) else ""
        return dress(cache[k], t, duration, chapter if tag else "", captions, clock, top=top)

    return Segment(name, duration, draw, scene or chapter)


def split_segment(name: str, chapter: str, captions: list, left_label: str, right_label: str,
                  zoom: float = 1.0, centre=(0.5, 0.5)) -> Segment:
    """The camera's view beside the being's own eyes (512x512), on a dark ground (zoom: the
    camera's view cropped to 1/zoom of its size around centre, 0..1)."""
    from PIL import Image, ImageDraw

    folder, frames, meta = shot_frames(name)
    eyes = sorted(folder.glob("e*.png"))
    n = min(len(frames), len(eyes))
    duration = n / SHOT_FPS
    ground = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(ground)
    label = font("Inter-SemiBold", 21)
    ow, oh = 784, 441
    ex, ey, es = 28 + ow + 24, 112, 416
    d.text((28, 76), left_label, font=label, fill=(214, 225, 240))
    d.text((ex, 76), right_label, font=label, fill=(214, 225, 240))
    cache = {}

    def draw(t: float):
        k = min(n - 1, int(t * SHOT_FPS))
        if k not in cache:
            cache.clear()
            frame = ground.copy()
            view = load(frames[k])
            cw, ch = view.width / zoom, view.height / zoom
            x0 = min(max(0.0, view.width * centre[0] - cw / 2), view.width - cw)
            y0 = min(max(0.0, view.height * centre[1] - ch / 2), view.height - ch)
            frame.paste(view.resize((ow, oh), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch)), (28, 112))
            frame.paste(load(eyes[k]).resize((es, es), Image.LANCZOS), (ex, ey))
            cache[k] = frame
        return dress(cache[k], t, duration, chapter, captions)

    return Segment(name, duration, draw, chapter)


def still_segment(name: str, image, duration: float, chapter: str, captions: list, zoom=(1.0, 1.05),
                  pan=(0.5, 0.5, 0.5, 0.5)) -> Segment:
    """A picture, slowly zoomed and panned (from (x, y) to (x, y), 0..1 of the room to move)."""
    from PIL import Image

    base = image.convert("RGB")

    def draw(t: float):
        u = t / duration
        e = u * u * (3 - 2 * u)
        z = zoom[0] + (zoom[1] - zoom[0]) * e
        cw, ch = W / z, H / z
        scale = max(cw / base.width, ch / base.height)
        if scale > 1:
            cw, ch = cw / scale, ch / scale
        px = pan[0] + (pan[2] - pan[0]) * e
        py = pan[1] + (pan[3] - pan[1]) * e
        x = (base.width - cw) * px
        y = (base.height - ch) * py
        frame = base.resize((W, H), Image.LANCZOS, box=(x, y, x + cw, y + ch))
        return dress(frame, t, duration, chapter, captions)

    return Segment(name, duration, draw, chapter)


def page_on_ground(page, width: int, top: int = 84, bottom: int = 150, crop: int = 0):
    """A page or picture fitted to the film's width on the dark ground, as one tall picture
    (crop: only its first so many pixels)."""
    from PIL import Image

    if crop and page.height > crop:
        page = page.crop((0, 0, page.width, crop))
    scale = width / page.width
    page = page.resize((width, round(page.height * scale)), Image.LANCZOS)
    tall = Image.new("RGB", (W, max(H, page.height + top + bottom)), NAVY)
    tall.paste(page, ((W - width) // 2, top))
    return tall


def scroll_segment(name: str, tall, duration: float, chapter: str, captions: list, hold: float = 1.2,
                   stamp: str = "") -> Segment:
    """A tall picture scrolled from its top to its foot, held a moment at each end."""
    reach = tall.height - H

    def draw(t: float):
        u = min(1.0, max(0.0, (t - hold) / max(0.1, duration - 2 * hold)))
        e = u * u * (3 - 2 * u)
        y = round(reach * e)
        return dress(tall.crop((0, y, W, y + H)), t, duration, chapter, captions, stamp=stamp,
                     tag_until=hold + 0.4)            # the page scrolls under where it was

    return Segment(name, duration, draw, chapter)


def video_segment(name: str, source: Path, ranges: list, chapter: str, captions: list, tag: bool = True) -> Segment:
    """Parts of a recording ([from, to] seconds), one after another, at the film's rate."""
    import numpy as np
    from PIL import Image

    frames = []
    for a, b in ranges:
        done = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(a), "-t", str(b - a), "-i", str(source),
                               "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              capture_output=True, check=True)
        data = np.frombuffer(done.stdout, dtype=np.uint8)
        count = data.size // (W * H * 3)
        frames += [data[i * W * H * 3:(i + 1) * W * H * 3] for i in range(count)]
    duration = len(frames) / FPS

    def draw(t: float):
        k = min(len(frames) - 1, int(round(t * FPS)))
        return dress(Image.frombuffer("RGB", (W, H), frames[k].tobytes()), t, duration, chapter if tag else "",
                     captions)

    return Segment(name, duration, draw, chapter)


def title_segment() -> Segment:
    """The title card: the hero picture, zooming slowly, over the film's two title lines."""
    from PIL import Image, ImageDraw

    hero = load(ROOT / "docs" / "img" / "hero.png")
    hero = hero.resize((W, round(hero.height * W / hero.width)), Image.LANCZOS)   # 1280x448
    ground = Image.new("RGB", (W, H), NAVY)
    top = 92
    d = ImageDraw.Draw(ground)
    lines = [("A tour of what it does, in real footage of the system", font("Inter-SemiBold", 30), (235, 241, 250)),
             ("The house as the project draws it, rendered by Godot %s · a tiny brain, on a CPU" % drawn_by()[1],
              font("Inter-Regular", 20), (160, 178, 204))]
    y = top + hero.height + 52
    for text, f, fill in lines:
        w = d.textlength(text, font=f)
        d.text(((W - w) / 2, y), text, font=f, fill=fill)
        y += 50
    duration = 7.0

    def draw(t: float):
        u = t / duration
        z = 1.0 + 0.04 * u
        frame = ground.copy()
        hw, hh = round(W * z), round(hero.height * z)
        big = hero.resize((hw, hh), Image.LANCZOS)
        frame.paste(big.crop(((hw - W) // 2, 0, (hw - W) // 2 + W, hh)), (0, top - (hh - hero.height) // 2))
        return frame

    return Segment("title", duration, draw, "title")


def terminal_segment(chapter: str) -> Segment:
    """The deployment, as a terminal would show it: the commands typed one after another."""
    from PIL import Image, ImageDraw

    commands = [("./hbp setup spark", "on the DGX Spark; world, gpu or anchors on the others"),
                ("./hbp fetch", "the models, once"),
                ("./hbp up", "the life, its record's writer, its pages, its gateway"),
                ("./hbp check", "until it is green on each machine"),
                ("./hbp enrol --voice me.wav", "so it knows you from its first moment"),
                ("./hbp visit worldpc", "the visit client: walk up to it and say hello")]
    mono, note_f = font("Mono", 24), font("Inter-Regular", 19)
    box = (110, 96, W - 110, 548)
    base = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(base)
    d.rounded_rectangle((box[0] + 6, box[1] + 10, box[2] + 6, box[3] + 10), radius=14, fill=(8, 12, 20))
    d.rounded_rectangle(box, radius=14, fill=(13, 17, 23), outline=(61, 68, 77), width=1)
    d.rounded_rectangle((box[0], box[1], box[2], box[1] + 40), radius=14, fill=(22, 27, 34))
    d.rectangle((box[0], box[1] + 26, box[2], box[1] + 40), fill=(22, 27, 34))
    for k, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse((box[0] + 18 + 22 * k, box[1] + 14, box[0] + 30 + 22 * k, box[1] + 26), fill=color)
    head = font("Inter-Regular", 17)
    w = d.textlength("each machine, from the repository's folder", font=head)
    d.text(((box[0] + box[2] - w) / 2, box[1] + 10), "each machine, from the repository's folder", font=head,
           fill=(145, 152, 161))
    duration = 10.0
    per = (duration - 2.5) / len(commands)

    def draw(t: float):
        frame = base.copy()
        dd = ImageDraw.Draw(frame)
        y = box[1] + 66
        for k, (cmd, note) in enumerate(commands):
            start = 0.6 + k * per
            if t < start:
                break
            typed = cmd[:max(0, int((t - start) / (per * 0.55) * len(cmd)))]
            dd.text((box[0] + 30, y), "$", font=mono, fill=(63, 185, 80))
            dd.text((box[0] + 58, y), typed, font=mono, fill=(230, 237, 243))
            if len(typed) == len(cmd):
                dd.text((box[0] + 58 + dd.textlength(cmd + "  ", font=mono), y + 4), "# " + note, font=note_f,
                        fill=(125, 133, 144))
            elif int(t * 2.5) % 2 == 0:
                cx = box[0] + 58 + dd.textlength(typed, font=mono)
                dd.rectangle((cx + 2, y + 2, cx + 14, y + 28), fill=(230, 237, 243))
            y += 66
        return dress(frame, t, duration, chapter,
                     [(0.4, None, "Deploying it: on each machine, set it up, fetch the models and start it; "
                                  "check it is green; then visit it.",
                       "Docker on each machine; docs/setup.md has the first-day checklist. Not yet run on that hardware.")])

    return Segment("deploy", duration, draw, chapter)


def end_segment() -> Segment:
    """The end card: what has run, what has not, what is not claimed and what the film shows, with the
    repository's address."""
    from PIL import Image, ImageDraw

    frame = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(frame)
    d.text((96, 70), "Where it stands, honestly", font=font("InterDisplay-Bold", 46), fill=(255, 255, 255))
    rows = [((63, 185, 80), "Has run",
             "End to end on a tiny brain (17M parameters) on a 4-core CPU: a life in the Godot world. It saw, "
             "walked, was fed, heard its owner and answered aloud, took the name its owner gave, went to bed at a "
             "faked 01:00, and its night ran."),
            ((210, 153, 34), "Not yet",
             "Nothing has run on the real hardware (the DGX Spark, the world PC, the GPU PC). No self-awareness "
             "test has passed: young brains are at chance, and a newborn brain does not pass the mirror test."),
            ((248, 81, 73), "Not claimed", "That it is conscious, or feels. Every measure is behavioural or "
                                          "representational."),
            ((121, 192, 255), "In this film", "The house as the project draws it, rendered by Godot %s; the "
                                              "being moved by the film's script; report pages from demo data."
             % drawn_by()[1])]
    label, body = font("Inter-SemiBold", 24), font("Inter-Regular", 22)
    y = 160
    for color, head, text in rows:
        d.ellipse((98, y + 8, 112, y + 22), fill=color)
        d.text((128, y), head, font=label, fill=(235, 241, 250))
        lines = wrap(text, body, 880)
        for k, line in enumerate(lines):
            d.text((300, y + 1 + 31 * k), line, font=body, fill=(196, 208, 226))
        y += max(1, len(lines)) * 31 + 30
    repo = font("Inter-SemiBold", 26)
    w = d.textlength(REPOSITORY, font=repo)
    d.text(((W - w) / 2, H - 80), REPOSITORY, font=repo, fill=(255, 255, 255))
    duration = 12.0
    return Segment("end", duration, lambda t: frame, "end")


def scenes() -> list:
    """The film, scene by scene: (chapter, segments)."""
    pages = ARGS.out / "pages"
    out = [title_segment()]
    note_home = "The house as the project draws it, rendered by %s %s." % drawn_by()
    c = "Its home in Norway"
    out += [godot_segment("winter-outside", c, [(0.5, None, "Its home: a red wooden house in Oslo. 21 January, a flag day, "
                                                 "snow lying.", note_home)]),
            godot_segment("summer-outside", c, [(0.3, None, "The same house on 15 July. With a date, the house keeps "
                                                 "Oslo's sun, cold and snow, and Norway's flag days.", "")]),
            godot_segment("living-evening", c, [(0.3, None, "A winter evening: the wood-burning stove lit, the lamp on.",
                                                 "")]),
            godot_segment("hall-mirror", c, [(0.3, None, "The hall, and the mirror where it is tested.", "")])]
    c = "A day passing"
    out += [godot_segment("day-outside", c, [(0.4, None, "One dated winter day, its clock run fast: the sun rises after "
                                              "nine and stays low.", "A time-lapse: about 40 minutes a second.")],
                          date_words="21 January"),
            godot_segment("day-inside", c, [(0.3, None, "Dark by four. Whoever is in a dark room lights its lamp; Marit "
                                             "lights the stove; the household's evening.",
                                             "The household's days: world/household.json")], date_words="21 January"),
            godot_segment("midsummer-evening", c, [(0.3, None, "Midsummer Eve, for contrast: the bonfire at nine in "
                                                    "broad daylight, then a slow dusk toward midnight.", "")],
                          date_words="23 June")]
    c = "Meet the household"
    # From its 58th frame: before it, the being is drawn black for a moment on a CPU's renderer.
    out += [godot_segment(VISIT_SHOT, c, [
        (0.4, 5.6, "The owner's view, through the Godot visit client: Marit, Tobias, Ingrid and Nora.",
         "Four small AI people, each playing a role card. They never claim to be human."),
        (5.6, None, "Their words appear in the client's log, by name. The being, blond and in blue, stands among them.",
         "Their greetings are their own; four of their small-talk lines were cued for the film.")], first=57,
        tag=False, top=True)]
    c = "The being and its own eyes"
    out += [split_segment("being-look", c, [
        (0.4, None, "Your view, and its own eyes: the 512×512 view its borrowed vision sees.",
         "In these shots the film's script turns it; no brain is driving it.")],
              "Your view: a camera in the living room", "Its own eyes, 512×512"),
            split_segment("mirror", c, [
                (0.3, 3.6, "The mirror test. While it sleeps, a red mark is put on its forehead.", ""),
                (3.6, 7.6, "In the morning it turns round to the hall mirror.", "Turned by the film's script here."),
                (7.6, None, "Its own eyes: itself in the glass, the mark on its forehead. Does it touch the mark?",
                 "Scored against a covered mirror and an unseen mark. A newborn brain does not pass.")],
                "Your view: the hall", "Its own eyes, 512×512", zoom=1.4, centre=(0.5, 0.46))]
    c = "Its mind, live"
    mind = json.loads((ARGS.out / "mind" / "mind.json").read_text())
    at = mind["at"]
    asked = at["asked"]
    ranges = [(at["brain"], at["scroll"]), (at["scroll"], asked + 7.0), (at["back"], at["end"])]
    first = ranges[0][1] - ranges[0][0]
    second = ranges[1][1] - ranges[1][0]
    out += [video_segment("mind", Path(mind["video"]), ranges, c, [
        (0.4, first, "/mind: a tiny untrained brain (17M parameters) living in the reference world, on a CPU.",
         "Regions lit by their measured activity; a hollow circle is a region absent or not running."),
        (first, first + second, "A line said to it on the page: the policy weighs its eight actions and chooses.",
         "Untrained: its choices are still near chance and its words are noise. The page shows that."),
        (first + second, None, "Every value on the page is a measurement.", "")], tag=False)]
    c = "How it works"
    words = {"day": ("Its day is whatever it does; from 01:00 to 05:00 it sleeps, and its night learns from the day.",
                     "Every change made in the night is measured, and kept or undone before 05:00."),
             "how-it-works": ("Borrowed frozen senses, a grown brain with a measured self, and a policy that "
                              "decides each turn.", "The self is master; models are instruments it may consult."),
             "growing-up": ("Two accelerated days of infancy, then real time in the realistic house.",
                            "The milestones it is measured for are predictions: none has been reached."),
             "where-it-runs": ("One life across machines at home: a DGX Spark, a world PC, a GPU PC, phones.",
                               "The plan for the real hardware: not yet run there."),
             "safety": ("No internet but one read-only door; a record it cannot rewrite; consent and forgetting; "
                        "a gate it cannot change.", "")}
    for name in ILLUSTRATIONS:
        tall = page_on_ground(load(pages / f"{name}.png"), 1040, top=78, bottom=170)
        text, note = words[name]
        if tall.height > H + 40:
            out.append(scroll_segment(name, tall, 7.5, c, [(0.3, None, text, note)], hold=1.0))
        else:
            out.append(still_segment(name, tall, 6.5, c, [(0.3, None, text, note)], zoom=(1.0, 1.03)))
    c = "For researchers"
    demo = "Demo data: a made-up life (brain/research/synthetic.py), not a measurement."
    out += [scroll_segment("report-session", page_on_ground(load(pages / "report-session.png"), 1200, 78, 160, 2150),
                           10.0, c, [(0.3, None, "A visit's report: participants by pseudonym, the timeline and its markers, "
                                                 "the transcript, its inside over the session.", demo)], hold=1.2,
                           stamp="Demo data"),
            scroll_segment("report-milestones", page_on_ground(load(pages / "report-milestones.png"), 1200, 78, 160, 1700),
                           9.0, c, [(0.3, None, "Milestones over its life: where each held, the day it was reached, and "
                                                "the glimpses that did not count.",
                                     "Demo data: milestones planted on known days in a made-up life. None has been "
                                     "reached by the real being.")], hold=1.2, stamp="Demo data")]
    out += [terminal_segment("Deploying it"), end_segment()]
    for seg in out:                                   # the contact sheet's moments: words fully in
        seg.peek = {"title": 5.0, "household": 7.5, "mirror": 11.5, "mind": 15.0, "deploy": 8.5,
                    "end": 6.0}.get(seg.name, seg.peek)
    return out


def assemble() -> None:
    """The ``assemble`` stage: write each scene's segment, cross-fade them into ``hbp-capabilities.mp4``
    (a longer fade between scenes than within one) and make the contact sheet."""
    from PIL import Image

    work = ARGS.out / "segments"
    work.mkdir(parents=True, exist_ok=True)
    pieces = scenes()
    files, sheet = [], []
    for k, seg in enumerate(pieces):
        path = work / f"{k:02d}-{seg.name}.mp4"
        log(f"assemble: {path.name} ({seg.duration:.1f} s)")
        seg.write(path)
        files.append((path, seg))
        sheet.append((seg, seg.draw(min(seg.peek, seg.duration - 0.05))))
    # cross-faded, a longer fade between scenes
    inputs, filters, last, offset = [], [], "[0:v]", 0.0
    for k, (path, seg) in enumerate(files):
        inputs += ["-i", str(path)]
        filters.append(f"[{k}:v]settb=AVTB,fps={FPS},format=yuv420p[s{k}]")
    # Each piece starts ``fade`` seconds before the film so far ends: ``offset`` is that end.
    last = "[s0]"
    offset = files[0][1].duration
    for k in range(1, len(files)):
        fade = 0.8 if files[k][1].scene != files[k - 1][1].scene else 0.5
        offset -= fade
        filters.append(f"{last}[s{k}]xfade=transition=fade:duration={fade}:offset={offset:.3f}[x{k}]")
        last = f"[x{k}]"
        offset += files[k][1].duration
    filters.append(f"{last}fade=t=in:st=0:d=0.6,fade=t=out:st={offset - 1.2:.3f}:d=1.2[film]")
    film_path = ARGS.out / "hbp-capabilities.mp4"
    command = (["ffmpeg", "-loglevel", "error", "-y"] + inputs +
               ["-filter_complex", ";".join(filters), "-map", "[film]", "-c:v", "libx264", "-preset", "medium",
                "-crf", str(ARGS.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(film_path)])
    subprocess.run(nice(command), check=True)
    log(f"film: {film_path} ({offset:.1f} s, {film_path.stat().st_size / 1e6:.1f} MB)")
    # a frame of each scene
    chosen, seen = [], set()
    for seg, frame in sheet:
        if seg.scene not in seen or seg.name in ("mirror", "day-inside", "summer-outside"):
            seen.add(seg.scene)
            chosen.append((seg, frame))
    cols, tw = 4, 400
    th = round(tw * H / W)
    rows = math.ceil(len(chosen) / cols)
    contact = Image.new("RGB", (cols * tw + (cols + 1) * 12, rows * (th + 34) + 12), NAVY)
    from PIL import ImageDraw

    d = ImageDraw.Draw(contact)
    for k, (seg, frame) in enumerate(chosen):
        x, y = 12 + (k % cols) * (tw + 12), 12 + (k // cols) * (th + 34)
        contact.paste(frame.resize((tw, th), Image.LANCZOS), (x, y))
        d.text((x, y + th + 6), f"{seg.scene}: {seg.name}", font=font("Inter-Medium", 16), fill=(214, 225, 240))
    contact.save(ARGS.out / "contact-sheet.png")
    log(f"contact sheet: {ARGS.out / 'contact-sheet.png'}")


# ------------------------------------------------------------------------- main --
ARGS = None


def main(argv=None) -> int:
    """The command line (the module docstring): run the stages asked for, in order."""
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "video")
    parser.add_argument("--only", nargs="+", default=None, metavar="STAGE",
                        help="godot [shots], mind, pages or assemble (default: all, in that order)")
    parser.add_argument("--xvfb", action="store_true", help="render under Xvfb (no display)")
    parser.add_argument("--renderer", choices=["vulkan", "opengl3"], default="vulkan",
                        help="vulkan: Godot's full renderer (Forward+); opengl3: the simpler one")
    parser.add_argument("--quality", choices=["low", "medium", "high", "ultra"], default="high",
                        help="the world's quality (medium: no global illumination, lighter on a CPU)")
    parser.add_argument("--length", type=float, default=1.0, help="every Godot shot this many times as long (a quick look: 0.1)")
    parser.add_argument("--godot", default="", help="the Godot binary (default: GODOT_BIN, godot, or world/realistic/bin)")
    parser.add_argument("--node-path", default=os.environ.get("NODE_PATH", ""),
                        help="where Node finds Playwright (NODE_PATH)")
    parser.add_argument("--nice", type=int, default=10, help="run the renderers this much nicer (0: not)")
    parser.add_argument("--crf", type=int, default=23, help="H.264 quality: lower is better and larger")
    parser.add_argument("--force", action="store_true", help="make again what is made already")
    ARGS = parser.parse_args(argv)
    ARGS.out = ARGS.out.resolve()
    ARGS.out.mkdir(parents=True, exist_ok=True)
    stages = ARGS.only or ["godot", "mind", "pages", "assemble"]
    shots = [s for s in stages if s not in ("godot", "mind", "pages", "assemble")]
    if "godot" in stages:
        render_godot(shots)
    if "mind" in stages:
        record_mind()
    if "pages" in stages:
        render_pages()
    if "assemble" in stages:
        assemble()
    return 0


if __name__ == "__main__":
    sys.exit(main())
