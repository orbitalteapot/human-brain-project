"""A small synthetic home scanned four ways, for the house tests (tests/test_houses.py).

Two rooms — a living room (a sofa, a table, a fridge, a window) and a bedroom (a bed) —
with a door between them, as Apple RoomPlan would report them: walls, a door, a window and
categorised objects, each an oriented box. The scan is turned 20 degrees and moved off the
origin, as a phone scan is, so the import has to straighten it.

The four formats: RoomPlan's JSON (CapturedRoom as RoomPlan-based apps export it), its
USDZ (written with usd-core), a glTF converted from RoomPlan that keeps the element names,
and a plain mesh (one merged mesh and a separate sofa node, like a Polycam scan) with a
hand-written labels file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from world.realistic.scan_formats import box_mesh, write_glb

TURN = math.radians(20.0)          # how the phone held the scan
SHIFT = (3.0, -2.0)
HEIGHT = 2.5

# The home as it really is (plan: metres, x east, y north): living room 0..5 x 0..4, bedroom 5..8 x 0..4.
WALLS = [((0.0, 0.0), (5.0, 0.0)), ((5.0, 0.0), (8.0, 0.0)), ((0.0, 4.0), (5.0, 4.0)), ((5.0, 4.0), (8.0, 4.0)),
         ((0.0, 0.0), (0.0, 4.0)), ((8.0, 0.0), (8.0, 4.0)), ((5.0, 0.0), (5.0, 4.0))]
DOOR = {"at": (5.0, 1.45), "width": 0.9, "height": 2.03, "yaw": math.pi / 2.0}
WINDOW = {"at": (2.5, 0.0), "width": 1.2, "height": 1.2, "z": 1.5, "yaw": 0.0}
# category, centre, (width across its front, height, depth), the heading its front faces
OBJECTS = [("sofa", (2.5, 3.5), (2.2, 0.85, 0.9), -math.pi / 2.0),
           ("table", (2.5, 1.8), (1.2, 0.75, 0.8), -math.pi / 2.0),
           ("refrigerator", (0.4, 0.6), (0.7, 1.8, 0.7), 0.0),
           ("bed", (6.5, 2.95), (1.6, 0.55, 2.0), -math.pi / 2.0)]
SECTIONS = [("livingRoom", (2.5, 2.0)), ("bedroom", (6.5, 2.0))]


def raw(p: Tuple[float, float]) -> Tuple[float, float]:
    """Where a point of the home is in the scan's own plan coordinates (x = X, y = -Z)."""
    c, s = math.cos(TURN), math.sin(TURN)
    return (c * p[0] - s * p[1] + SHIFT[0], s * p[0] + c * p[1] + SHIFT[1])


def matrix(centre: Tuple[float, float], z: float, yaw: float) -> np.ndarray:
    """A RoomPlan transform (Y up): local x along ``yaw`` in the plan, y up, z = x cross y."""
    cx, cy = raw(centre)
    a = yaw + TURN
    m = np.eye(4)
    m[:3, 0] = (math.cos(a), 0.0, -math.sin(a))
    m[:3, 1] = (0.0, 1.0, 0.0)
    m[:3, 2] = (math.sin(a), 0.0, math.cos(a))
    m[:3, 3] = (cx, z, -cy)
    return m


def elements() -> List[Dict[str, object]]:
    """Every element as RoomPlan has it: kind, category, transform, dimensions."""
    out = []
    for k, (a, b) in enumerate(WALLS):
        centre = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        out.append({"kind": "wall", "name": f"Wall{k}", "id": f"W{k}", "category": "wall",
                    "m": matrix(centre, HEIGHT / 2.0, yaw), "dims": (math.dist(a, b), HEIGHT, 0.0)})
    out.append({"kind": "door", "name": "Door0", "id": "D0", "category": "door", "parent": "W6",
                "m": matrix(DOOR["at"], DOOR["height"] / 2.0, DOOR["yaw"]),
                "dims": (DOOR["width"], DOOR["height"], 0.0)})
    out.append({"kind": "window", "name": "Window0", "id": "N0", "category": "window", "parent": "W0",
                "m": matrix(WINDOW["at"], WINDOW["z"], WINDOW["yaw"]), "dims": (WINDOW["width"], WINDOW["height"], 0.0)})
    for k, (cat, centre, (w, h, d), front) in enumerate(OBJECTS):
        name = {"refrigerator": "Refrigerator"}.get(cat, cat.capitalize()) + "0"
        out.append({"kind": "object", "name": name, "id": f"O{k}", "category": cat,
                    "m": matrix(centre, h / 2.0, front + math.pi / 2.0), "dims": (w, h, d)})
    return out


# ------------------------------------------------------------------ formats --
def roomplan_json(folder: Path) -> Path:
    """CapturedRoom encoded as JSON (Swift's Codable: transforms as 16 numbers, column after column)."""
    room = {"identifier": "6F1A", "version": 2, "story": 0, "walls": [], "doors": [], "windows": [], "openings": [],
            "objects": [], "floors": [], "sections": []}
    for e in elements():
        item = {"identifier": e["id"], "dimensions": list(e["dims"]),
                "transform": [float(v) for v in e["m"].T.reshape(-1)], "confidence": {"high": {}}, "story": 0}
        if e["kind"] == "object":
            item["category"] = {e["category"]: {}}
            room["objects"].append(item)
        else:
            item["category"] = {e["kind"]: {"isOpen": False}} if e["kind"] == "door" else {e["kind"]: {}}
            item["completedEdges"] = []
            item["polygonCorners"] = []
            if e.get("parent"):
                item["parentIdentifier"] = e["parent"]
            room[e["kind"] + "s"].append(item)
    for label, centre in SECTIONS:
        x, y = raw(centre)
        room["sections"].append({"label": label, "center": [x, 0.0, -y], "story": 0})
    path = folder / "room.json"
    path.write_text(json.dumps(room))
    return path


def roomplan_usdz(folder: Path) -> Path:
    """RoomPlan's USDZ layout: /Room/Parametric_grp/{Arch_grp,Object_grp}/<Kind>_<n>_grp/<Kind><n>."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils

    usdc = folder / "Room.usdc"
    stage = Usd.Stage.CreateNew(str(usdc))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Room")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/Room/Parametric_grp")
    UsdGeom.Xform.Define(stage, "/Room/Parametric_grp/Arch_grp")
    UsdGeom.Xform.Define(stage, "/Room/Parametric_grp/Object_grp")
    for e in elements():
        group = "Arch_grp" if e["kind"] != "object" else "Object_grp"
        stem = e["name"].rstrip("0123456789")
        index = e["name"][len(stem):]
        path = f"/Room/Parametric_grp/{group}/{stem}_{index}_grp"
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTransformOp().Set(Gf.Matrix4d(*[float(v) for v in e["m"].T.reshape(-1)]))
        mesh = UsdGeom.Mesh.Define(stage, path + "/" + e["name"])
        verts, faces = box_mesh(e["dims"])
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in verts])
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.reshape(-1)])
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
        if e["kind"] == "door":
            xf.GetPrim().CreateAttribute("isOpen", Sdf.ValueTypeNames.Bool).Set(False)
    stage.GetRootLayer().Save()
    out = folder / "Room.usdz"
    assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(usdc)), str(out))
    usdc.unlink()
    return out


def roomplan_glb(folder: Path) -> Path:
    """A RoomPlan scan converted to glTF (its element names kept): one box node per element."""
    meshes = []
    for e in elements():
        verts, faces = box_mesh(e["dims"])
        meshes.append({"name": e["name"], "positions": verts, "indices": faces, "matrix": e["m"],
                       "color": (0.8, 0.8, 0.8, 1.0)})
    path = folder / "room.glb"
    write_glb(path, meshes)
    return path


def mesh_scan(folder: Path) -> Tuple[Path, Path]:
    """A plain mesh (everything merged, the sofa its own node, nothing named for what it is)
    and the labels file its owner writes, in the scan's own plan coordinates."""
    parts_v, parts_f = [], []

    def add(dims, m):
        v, f = box_mesh(dims)
        homo = np.hstack([v, np.ones((len(v), 1))]) @ m.T
        parts_f.append(f + sum(len(p) for p in parts_v))
        parts_v.append(homo[:, :3])

    add((8.0, 0.02, 4.0), matrix((4.0, 2.0), 0.0, 0.0))              # the floor
    for e in elements():
        if e["kind"] == "wall":
            add((e["dims"][0], HEIGHT, 0.1), e["m"])
        elif e["kind"] == "object" and e["category"] != "sofa":
            add(e["dims"], e["m"])
    sofa = next(e for e in elements() if e["category"] == "sofa")
    sv, sf = box_mesh(sofa["dims"])
    meshes = [{"name": "Mesh_0", "positions": np.vstack(parts_v), "indices": np.vstack(parts_f),
               "color": (0.75, 0.72, 0.68, 1.0)},
              {"name": "Mesh_017", "positions": sv, "indices": sf, "matrix": sofa["m"], "color": (0.6, 0.25, 0.2, 1.0)}]
    path = folder / "scan.glb"
    write_glb(path, meshes)

    def poly(x0, y0, x1, y1):
        return [list(raw(p)) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]

    labels = {
        "rooms": [{"name": "living room", "polygon": poly(0.0, 0.0, 5.0, 4.0)},
                  {"name": "bedroom", "polygon": poly(5.0, 0.0, 8.0, 4.0)}],
        "doors": [{"at": list(raw(DOOR["at"])), "width": DOOR["width"]}],
        "windows": [{"at": list(raw(WINDOW["at"])), "width": WINDOW["width"]}],
        "things": [{"mesh": "Mesh_017", "kind": "sofa"}],
    }
    for cat, centre, (w, h, d), front in OBJECTS:
        if cat == "sofa":
            continue
        labels["things"].append({"kind": {"refrigerator": "fridge"}.get(cat, cat), "at": list(raw(centre)),
                                 "size": [w, d, h], "facing": round(math.degrees(front + TURN), 3)})
    labels_path = folder / "labels.json"
    labels_path.write_text(json.dumps(labels, indent=1))
    return path, labels_path
