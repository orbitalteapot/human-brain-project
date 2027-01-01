"""The being's eyes: a first-person RGB view, rendered on the CPU with numpy.

A column raycaster over the same geometry the world simulates (walls with their height
bands, closed doors, window glass, furniture boxes as solid blocks), with a floor and a
ceiling (or sky) behind, and billboards for things and bodies on top, all through one
depth buffer. Field of view: ``world.FIELD_OF_VIEW`` horizontally and vertically (a
square image), looking along ``heading + gaze yaw``; gaze pitch shears the image
up or down. Light is the world's light (sun through windows, the rooms' lamps, the bedside
lamp, the fire), so a dark room is dark until someone switches its lamp on.

**The mirror** is rendered by a second pass from the eye reflected in the mirror's
plane, with each column's ray mirrored and starting where the real ray met the glass;
that pass, and only that pass, draws the being's own body. What the being sees in the
glass is therefore the same geometry the world's ``Seen(reflection=True)`` describes.

**Bodies** are clothes below and a head on top. A body with a look (the being's,
``world/being.py``: fair skin, blond hair, blue eyes by the owner's choice; or the
look-alike's copy of it) has its skin, a cap of its hair, and its eyes when it faces the
eye, as the realistic world draws it. So does everyone else's, in their own look: each
person of the house's from the household file, anyone else's by their name
(``being.Looks``: the same palette and the same mixed hash of the name as Godot's), so
everyone has the same face in both worlds (``tests/looks.json``).
A robot body (its body file's ``"look": "robot"``) is its white shell, over the crown and
the back of the head too, with its black face plate towards whoever faces it, as the
realistic world draws it (``humanoid.gd``).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .being import ROBOT_FACE, ROBOT_SHELL
from .being import drawn as drawn_look
from .being import robot as robot_body
from .place import DOOR_HEIGHT, WALL_HEIGHT

SKIN = (0.86, 0.7, 0.56)                      # a head with no look (every human body has one now)
CEILING = (0.93, 0.92, 0.88)
SNOW = (0.96, 0.975, 1.0)          # snow lying in the garden (world/seasons.py); Godot's is the same
SNOW_COVER_CM = 5.0                # it covers the ground at this depth, in patches below it
GLASS = 0.01                     # how far the mirror's glass stands off its wall


class Eyes:
    """A body's view of one world. The house's fixed geometry is read once, when the eyes are
    made; ``render`` draws what a body sees from it each time it is asked."""

    def __init__(self, world):
        self.world = world
        self._static_segments()

    def _static_segments(self) -> None:
        """Read the fixed geometry the raycaster meets, once: every wall's solid bands (kind
        0), each door (kind 1, left out while it stands open) and the wall above it (kind 0),
        the mirror's glass standing ``GLASS`` off its wall (kind 2), and the four sides of
        every furniture box (kind 3), with their colours, ids and normals; and the rooms'
        rectangles, floors and daylight, for the floor and the light."""
        world = self.world
        rows, colors, tags, kinds = [], [], [], []
        for wall in world.place.walls:
            for z0, z1 in wall.bands():
                rows.append((wall.a[0], wall.a[1], wall.b[0], wall.b[1], z0, z1))
                colors.append(wall.color)
                tags.append(wall.id)
                kinds.append(0)                 # a window's glass is see-through: not drawn
        for door in world.place.doors:
            rows.append((door.a[0], door.a[1], door.b[0], door.b[1], 0.0, DOOR_HEIGHT))
            colors.append(door.color)
            tags.append(door.id)
            kinds.append(1)
            rows.append((door.a[0], door.a[1], door.b[0], door.b[1], DOOR_HEIGHT, WALL_HEIGHT))
            colors.append((0.86, 0.82, 0.74))
            tags.append("")
            kinds.append(0)
        for mirror in world.place.mirrors:
            nx, ny = mirror.front
            off = GLASS
            rows.append((mirror.a[0] + off * nx, mirror.a[1] + off * ny, mirror.b[0] + off * nx,
                         mirror.b[1] + off * ny, mirror.z0, mirror.z1))
            colors.append((0.78, 0.8, 0.82))
            tags.append(mirror.id)
            kinds.append(2)
        for furn in world.place.furniture:
            for x0, y0, x1, y1, top in furn.boxes:
                for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                    rows.append((a[0], a[1], b[0], b[1], 0.0, top))
                    colors.append(furn.color)
                    tags.append(furn.id)
                    kinds.append(3)
        self.seg = np.array(rows, dtype=np.float64)
        self.seg_color = np.array(colors, dtype=np.float64)
        self.seg_tag = tags
        self.seg_kind = np.array(kinds)
        normals = np.stack([-(self.seg[:, 3] - self.seg[:, 1]), self.seg[:, 2] - self.seg[:, 0]], axis=1)
        self.seg_normal = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        zones = world.place.zones
        self.zone_rect = np.array([z.rect for z in zones], dtype=np.float64)
        self.zone_floor = np.array([z.floor for z in zones] + [(0.27, 0.42, 0.22)], dtype=np.float64)
        self.zone_indoor = np.array([z.indoor for z in zones] + [False])
        self.zone_daylight = np.array([z.daylight if z.indoor else 1.0 for z in zones] + [1.0])
        names = [z.name for z in zones]
        self.zone_room = np.array([names.index(n) for n in names] + [-1])   # a room drawn as several rects is one

    # ---------------------------------------------------------------- light --
    def _zone_index(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        index = np.full(x.shape, len(self.zone_rect), dtype=np.int64)
        for k in range(len(self.zone_rect) - 1, -1, -1):
            x0, y0, x1, y1 = self.zone_rect[k]
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            index[inside] = k
        return index

    def _sources(self) -> List[Tuple[float, float, float, int, bool]]:
        """(x, y, brightness, zone index, spills): what lights the house besides the sun. A
        lamp or the fire spills 1.5 m round it into the next room; a room's lamp lights only
        its own room (``World.light_at``)."""
        world = self.world
        out = []
        for thing in world.things.values():
            if thing.light > 0 and thing.lit:
                x, y, _ = world.thing_position(thing)
                out.append((x, y, thing.light, int(self._zone_index(np.array([x]), np.array([y]))[0]), True))
        for furn in world.furniture.values():
            if furn.fire and furn.lit:
                x, y = furn.center
                out.append((x, y, 0.6, int(self._zone_index(np.array([x]), np.array([y]))[0]), True))
        names = [z.name for z in world.place.zones]
        for light in getattr(world, "lights", {}).values():
            if light.lit and light.room in names:
                out.append((light.at[0], light.at[1], light.light, names.index(light.room), False))
        return out

    def _light(self, x: np.ndarray, y: np.ndarray, zone: Optional[np.ndarray] = None) -> np.ndarray:
        sun = self.world.sun()
        if zone is None:
            zone = self._zone_index(x, y)
        level = np.where(self.zone_indoor[zone], self.zone_daylight[zone] * sun, 0.06 + 0.94 * sun)
        for sx, sy, power, szone, spills in self._lights:
            d = np.hypot(x - sx, y - sy)
            near = ((zone == szone) | (d < 1.5)) if spills else (self.zone_room[zone] == szone)
            level = level + np.where(near, power * np.clip(1.0 - d / 5.0, 0.0, None), 0.0)
        return level

    @staticmethod
    def _shade(level: np.ndarray) -> np.ndarray:
        return np.clip(0.03 + 1.05 * level, 0.0, 1.15)

    # --------------------------------------------------------------- render --
    def render(self, agent, size: int = 224, fov: Optional[float] = None, extras: bool = False):
        """The view (``[size, size, 3]`` uint8). ``fov``: the square field of view
        (radians; the world's ``FIELD_OF_VIEW`` by default). ``extras`` (API 3, for a
        depth sensor): also the z-depth along the optical axis (metres, ``inf`` where
        only sky is), and masks of the pixels whose ray crossed window glass or met a
        mirror — ``(image, depth, glass, mirror)``."""
        from .world import FIELD_OF_VIEW

        self._lights = self._sources()
        fov = FIELD_OF_VIEW if fov is None else float(fov)
        f = (size / 2.0) / math.tan(fov / 2.0)
        offsets = (size / 2.0 - (np.arange(size) + 0.5)) / f
        theta = np.arctan(offsets)                       # left positive
        yaw = agent.eye_yaw                              # lying: from its head toward its feet
        horizon = size / 2.0 + f * math.tan(agent.gaze_pitch)
        image = np.zeros((size, size, 3), dtype=np.float64)
        depth = np.full((size, size), np.inf)
        ex, ey, ez = agent.eye_point                     # lying: at its head, not its middle
        mirror_hit = self._pass(image, depth, (ex, ey, ez), yaw, 1.0, theta, f, horizon,
                                np.zeros(size), np.ones(size, dtype=bool), skip=agent.id)
        for mirror, mask, near in mirror_hit:
            if mirror.covered:
                continue
            (ax, ay), (bx, by) = mirror.a, mirror.b
            nx, ny = mirror.front
            ax, ay = ax + GLASS * nx, ay + GLASS * ny          # the glass stands just off the wall
            side = (ex - ax) * nx + (ey - ay) * ny
            if side <= 0:
                continue
            vx, vy = ex - 2 * side * nx, ey - 2 * side * ny
            line = math.atan2(by - ay, bx - ax)
            vyaw = 2.0 * line - yaw
            columns = mask.any(axis=0)
            sub_image = np.zeros_like(image)
            sub_depth = np.full_like(depth, np.inf)
            self._pass(sub_image, sub_depth, (vx, vy, ez), vyaw, -1.0, theta, f, horizon, near, columns,
                       skip=None, mirror_skip=mirror.id)
            tint = np.array([0.92, 0.95, 1.0])
            image[mask] = sub_image[mask] * tint
        pixels = (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if not extras:
            return pixels
        mirror = np.zeros((size, size), dtype=bool)
        for found, mask, _ in mirror_hit:
            if not found.covered:
                mirror |= mask
        glass = self._glass(depth, (ex, ey, ez), yaw, theta, f, horizon)
        return pixels, np.where(depth >= 1e5, np.inf, depth), glass, mirror

    def _glass(self, depth, eye, yaw, theta, f, horizon) -> np.ndarray:
        """Pixels whose ray passes through a window's glass before what it shows."""
        from .place import WINDOW_SILL, WINDOW_TOP

        size = depth.shape[0]
        out = np.zeros((size, size), dtype=bool)
        windows = [w for w in self.world.place.walls if w.kind == "window"]
        if not windows:
            return out
        ex, ey, ez = eye
        angles = yaw + theta
        rx, ry = np.cos(angles)[:, None], np.sin(angles)[:, None]
        seg = np.array([(w.a[0], w.a[1], w.b[0], w.b[1]) for w in windows], dtype=np.float64)
        sx, sy = (seg[:, 2] - seg[:, 0])[None, :], (seg[:, 3] - seg[:, 1])[None, :]
        denom = rx * sy - ry * sx
        safe = np.where(np.abs(denom) < 1e-12, np.inf, denom)
        qx, qy = seg[:, 0][None, :] - ex, seg[:, 1][None, :] - ey
        t = (qx * sy - qy * sx) / safe
        u = (qx * ry - qy * rx) / safe
        t = np.where((t > 0.02) & (u >= 0.0) & (u <= 1.0), t, np.inf).min(axis=1)
        perp = t * np.cos(theta)
        rows = np.arange(size) + 0.5
        ok = np.isfinite(perp)
        top = horizon - f * (WINDOW_TOP - ez) / np.where(ok, perp, 1.0)
        bottom = horizon - f * (WINDOW_SILL - ez) / np.where(ok, perp, 1.0)
        band = (rows[:, None] >= top[None, :]) & (rows[:, None] < bottom[None, :]) & ok[None, :]
        return band & (depth > perp[None, :] + 1e-6)

    def _pass(self, image, depth, eye, yaw, flip, theta, f, horizon, near, columns, skip=None,
              mirror_skip=None):
        """Draw the world from ``eye`` into ``image``/``depth`` for the given columns.

        ``flip`` -1 draws a mirrored camera (the view in a mirror); ``near`` is, per
        column, the distance along the ray before which nothing is drawn.
        """
        world = self.world
        size = image.shape[0]
        ex, ey, ez = eye
        cos_t = np.cos(theta)
        angles = yaw + flip * theta
        dx, dy = np.cos(angles), np.sin(angles)
        cols = np.nonzero(columns)[0]
        if len(cols) == 0:
            return []
        rows = np.arange(size) + 0.5
        # Floor, ceiling and sky.
        below = rows > horizon
        dist = np.full(size, np.inf)
        dist[below] = f * ez / (rows[below] - horizon)
        above = ~below
        cdist = np.full(size, np.inf)
        cdist[above] = f * max(WALL_HEIGHT - ez, 0.05) / (horizon - rows[above])
        plane = np.where(below, dist, cdist)              # perpendicular depth per row
        t = plane[:, None] / cos_t[None, cols]            # distance along each column's ray
        px = ex + t * dx[None, cols]
        py = ey + t * dy[None, cols]
        zone = self._zone_index(px, py)
        light = self._shade(self._light(px, py, zone))
        # The rows below the horizon are floor, the rest ceiling or sky (``below`` is the
        # bottom rows), so each is coloured only where it shows: the same colours, computed
        # for the rows that use them.
        first = int(np.count_nonzero(~below))
        low = slice(first, size)
        floor = self.zone_floor[zone[low]]
        snow = getattr(world, "snow_cm", None)
        cover = min(max(snow() / SNOW_COVER_CM, 0.0), 1.0) if snow is not None else 0.0
        if cover > 0.0:                                   # snow lying outdoors (world/seasons.py)
            outdoor = ~self.zone_indoor[zone[low]]
            floor = np.where(outdoor[..., None], floor * (1.0 - cover) + np.array(SNOW) * cover, floor)
        checker = ((np.floor(px[low] * 2.0) + np.floor(py[low] * 2.0)) % 2.0)[..., None] * 0.05
        floor = floor * (0.95 + checker)
        sun = world.sun()
        sky_top = np.array([0.35, 0.55, 0.85]) * (0.08 + 0.92 * sun) + np.array([0.01, 0.01, 0.04])
        indoor_ceiling = self.zone_indoor[zone]
        color = np.empty((size, len(cols), 3))
        color[low] = floor * light[low][..., None]
        color[:first] = np.where(indoor_ceiling[:first][..., None], np.array(CEILING) * light[:first][..., None],
                                 sky_top[None, None, :])
        far = np.where(np.isfinite(plane), plane, 1e6)[:, None] * np.ones((1, len(cols)))
        sky = (~below)[:, None] & ~indoor_ceiling
        far = np.where(sky, 1e6, far)
        if np.any(near):
            sub = image[:, cols]
            sub_depth = depth[:, cols]
            paint = t > near[None, cols]
            sub[paint] = color[paint]
            sub_depth[paint] = far[paint]
            image[:, cols] = sub
            depth[:, cols] = sub_depth
        elif len(cols) == size:                           # every column, all of it painted
            image[:] = color
            depth[:] = far
        else:
            image[:, cols] = color
            depth[:, cols] = far
        # Walls, doors, window frames, the mirror, furniture.
        active = np.ones(len(self.seg), dtype=bool)
        for k, tag in enumerate(self.seg_tag):
            if self.seg_kind[k] == 1 and world.doors[tag].open:
                active[k] = False
            if mirror_skip is not None and tag == mirror_skip:
                active[k] = False
        seg = self.seg[active]
        seg_color = self.seg_color[active]
        seg_kind = self.seg_kind[active]
        seg_normal = self.seg_normal[active]
        seg_tags = [tag for tag, on in zip(self.seg_tag, active) if on]
        rx, ry = dx[cols][:, None], dy[cols][:, None]
        ax, ay = seg[:, 0][None, :], seg[:, 1][None, :]
        sx, sy = (seg[:, 2] - seg[:, 0])[None, :], (seg[:, 3] - seg[:, 1])[None, :]
        denom = rx * sy - ry * sx
        safe = np.where(np.abs(denom) < 1e-12, np.inf, denom)
        qpx, qpy = ax - ex, ay - ey
        hit_t = (qpx * sy - qpy * sx) / safe
        hit_u = (qpx * ry - qpy * rx) / safe
        hit = (hit_t > 0.02) & (hit_u >= 0.0) & (hit_u <= 1.0) & (hit_t > near[cols][:, None])
        mirrors = []
        for k in np.nonzero(hit.any(axis=0))[0]:
            ck = np.nonzero(hit[:, k])[0]
            c = cols[ck]
            tk = hit_t[ck, k]
            perp = tk * cos_t[c]
            z0, z1 = seg[k, 4], seg[k, 5]
            top = horizon - f * (z1 - ez) / perp
            bottom = horizon - f * (z0 - ez) / perp
            # Only the rows it can cover (a row r is covered where top <= r + 0.5 < bottom),
            # widened by a row each way: the same mask, tested on fewer rows.
            r0 = max(int(math.floor(top.min())) - 1, 0)
            r1 = min(int(math.ceil(bottom.max())) + 1, size)
            if r0 >= r1:
                continue
            band = rows[r0:r1, None]
            # Its columns are in order; when they run unbroken (nearly always) the image is
            # painted in place through a view, else gathered and put back.
            run = slice(int(c[0]), int(c[-1]) + 1) if int(c[-1]) - int(c[0]) + 1 == len(c) else None
            sub_depth = depth[r0:r1, run] if run is not None else depth[r0:r1, c]
            mask = (band >= top[None, :]) & (band < bottom[None, :]) & (perp[None, :] < sub_depth)
            if not mask.any():
                continue
            hx, hy = ex + tk * dx[c], ey + tk * dy[c]
            facing = 0.65 + 0.35 * np.abs(dx[c] * seg_normal[k, 0] + dy[c] * seg_normal[k, 1])
            level = self._shade(self._light(hx - 0.05 * dx[c], hy - 0.05 * dy[c])) * facing
            colr = seg_color[k][None, :] * level[:, None]
            if run is not None:
                np.copyto(image[r0:r1, run], colr[None, :, :], where=mask[..., None])
                np.copyto(sub_depth, perp[None, :], where=mask)
            else:
                image[r0:r1, c] = np.where(mask[..., None], colr[None, :, :], image[r0:r1, c])
                depth[r0:r1, c] = np.where(mask, perp[None, :], sub_depth)
            if seg_kind[k] == 2:
                full = np.zeros((size, size), dtype=bool)
                full[r0:r1, c] = mask
                near_cols = np.zeros(size)
                near_cols[c] = tk
                mirrors.append((world.mirrors[seg_tags[k]], full, near_cols))
        # Things and bodies, as billboards.
        self._sprites(image, depth, eye, yaw, flip, f, horizon, near, columns, skip)
        # A mirror painted earlier may since be covered by something nearer.
        out = []
        for mirror, full, near_cols in mirrors:
            still = full & (depth <= np.where(np.isfinite(near_cols), near_cols * cos_t, np.inf)[None, :] + 1e-6)
            out.append((mirror, still, near_cols))
        return out

    def _sprites(self, image, depth, eye, yaw, flip, f, horizon, near, columns, skip) -> None:
        """Draw the things, the fire, the rooms' lamps and every body present but ``skip`` as
        billboards facing the eye, wherever they are nearer than ``depth``: a thing as a disc;
        a body as its clothes, its head (its skin, or a robot's face plate), its hair or
        shell, its eyes and the marks on its face when it faces the eye; a lying body as one
        low block. The arguments are ``_pass``'s."""
        world = self.world
        looks = getattr(world, "looks", None)            # how everyone is drawn (world/being.py)
        size = image.shape[0]
        ex, ey, ez = eye
        items = []
        for thing in world.things.values():
            if world.shut_away(thing):                 # in a shut box or a shut fridge
                continue
            x, y, z = world.thing_position(thing)
            color = thing.color
            if thing.light > 0 and thing.lit:
                color = (1.0, 0.95, 0.6)
            items.append((x, y, z, z + thing.size, thing.size, color, thing.light > 0 and thing.lit, None))
        for furn in world.furniture.values():
            if furn.fire and furn.lit:
                cx, cy = furn.center
                items.append((cx, cy, furn.top, furn.top + 0.45, 0.45, (1.0, 0.55, 0.15), True, None))
        for light in getattr(world, "lights", {}).values():      # a room's lamp: its shade, glowing when lit
            color = (1.0, 0.95, 0.7) if light.lit else light.color
            items.append((light.at[0], light.at[1], light.z - 0.12, light.z + 0.08, 0.4, color, light.lit, None))
        for agent in world.agents.values():
            if not agent.present or agent.id == skip:
                continue
            # Hair (or a robot's shell) stands a little above the head (world/being.py).
            capped = drawn_look(agent, looks) is not None or robot_body(agent)
            top = agent.eye_z + (0.16 if capped else 0.12)
            color = ROBOT_SHELL if robot_body(agent) else agent.color
            items.append((agent.x, agent.y, agent._seat_z, top, 0.46, color, False, agent))
        for x, y, z0, z1, width, color, glow, agent in items:
            vx, vy = x - ex, y - ey
            angle = math.atan2(vy, vx)
            rel = (angle - yaw + math.pi) % (2 * math.pi) - math.pi
            rel *= flip
            if abs(rel) > 1.2:
                continue
            distance = math.hypot(vx, vy)
            perp = distance * math.cos(rel)
            if perp < 0.1:
                continue
            column = size / 2.0 - f * math.tan(rel)
            half = 0.5 * f * width / perp
            lying = agent is not None and agent.posture in ("lying", "fallen")
            if lying:
                half = 0.5 * f * 1.6 / perp
                z1 = z0 + 0.35
            c0, c1 = int(max(column - half, 0)), int(min(column + half, size))
            r0 = int(max(horizon - f * (z1 - ez) / perp, 0))
            r1 = int(min(horizon - f * (z0 - ez) / perp, size))
            if c0 >= c1 or r0 >= r1:
                continue
            cs = np.arange(c0, c1)
            ok = columns[cs]
            if not ok.any():
                continue
            if np.any(near):
                ok &= distance > near[cs]
            rr = np.arange(r0, r1)
            mask = (perp < depth[r0:r1, c0:c1]) & ok[None, :]
            level = 1.0 if glow else float(self._shade(self._light(np.array([x]), np.array([y])))[0])
            if agent is None:
                cy = 0.5 * (r0 + r1)
                cx = column
                ry = max(0.5 * (r1 - r0), 0.5)
                rx = max(half, 0.5)
                shape = (((rr[:, None] + 0.5 - cy) / ry) ** 2 + ((cs[None, :] + 0.5 - cx) / rx) ** 2) <= 1.0
                mask &= shape
                patch = np.array(color) * level
                image[r0:r1, c0:c1][mask] = patch
                depth[r0:r1, c0:c1][mask] = perp
                continue
            # A body: clothes below, a head on top, marks on the face if it faces us.
            head_z = agent.eye_z + 0.02
            if lying:
                body = mask
                image[r0:r1, c0:c1][body] = np.array(color) * level
                depth[r0:r1, c0:c1][body] = perp
                continue
            neck = horizon - f * (head_z - 0.14 - ez) / perp
            body_mask = mask & (rr[:, None] >= neck)
            body_mask &= np.abs(cs[None, :] + 0.5 - column) <= half
            image[r0:r1, c0:c1][body_mask] = np.array(color) * level
            depth[r0:r1, c0:c1][body_mask] = perp
            head_r = 0.11 * f / perp
            head_row = horizon - f * (head_z - ez) / perp
            look = drawn_look(agent, looks)           # its look, its own, or its name's
            shell = robot_body(agent) and look is None    # a robot's head with no one's face: its plate
            head = mask & ((((rr[:, None] + 0.5 - head_row) ** 2) + ((cs[None, :] + 0.5 - column) ** 2))
                           <= head_r ** 2)
            face = ROBOT_FACE if shell else look.skin_color if look is not None else SKIN
            image[r0:r1, c0:c1][head] = np.array(face) * level
            depth[r0:r1, c0:c1][head] = perp - 0.01
            # The camera is real geometry even in the mirror pass (only the image is
            # flipped), so the face shows when the body faces this camera.
            facing = (agent.heading - math.atan2(ey - y, ex - x) + math.pi) % (2 * math.pi) - math.pi
            if look is not None or shell:
                # Its hair, or a robot's shell: over the crown down to the forehead, the whole
                # back of the head from behind.
                crown = head_row - 0.015 * f / perp
                line = head_row - (0.07 if abs(facing) < math.pi / 2 else -0.06) * f / perp
                hair = mask & ((((rr[:, None] + 0.5 - crown) ** 2) + ((cs[None, :] + 0.5 - column) ** 2))
                               <= (0.12 * f / perp) ** 2) & (rr[:, None] + 0.5 < line)
                image[r0:r1, c0:c1][hair] = np.array(ROBOT_SHELL if shell else look.hair_color) * level
                depth[r0:r1, c0:c1][hair] = perp - 0.012
            if look is not None:
                # Its eyes, at eye height, when it faces this camera and they are big enough
                # to make out.
                eye_r = 0.013 * f / perp
                if abs(facing) < math.pi / 3 and eye_r >= 0.5:
                    eye_row = horizon - f * (agent.eye_z - ez) / perp
                    for side in (-1.0, 1.0):
                        eye_col = column + side * 0.032 * f / perp
                        dot = mask & ((((rr[:, None] + 0.5 - eye_row) ** 2)
                                       + ((cs[None, :] + 0.5 - eye_col) ** 2)) <= eye_r ** 2)
                        image[r0:r1, c0:c1][dot] = np.array(look.eye_color) * level
            if abs(facing) < math.pi / 2:
                spot_r = max(0.035 * f / perp, 0.8)
                for mark in agent.marks:
                    if not mark.visible or not mark.front:
                        continue
                    mark_row = head_row - 0.06 * f / perp
                    spot = mask & ((((rr[:, None] + 0.5 - mark_row) ** 2) + ((cs[None, :] + 0.5 - column) ** 2))
                                   <= spot_r ** 2)
                    image[r0:r1, c0:c1][spot] = np.array([0.85, 0.05, 0.08]) * level
