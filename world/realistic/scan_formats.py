"""Reading a phone scan of a home: Apple RoomPlan (USDZ, or the JSON RoomPlan-based apps
export), a glTF/GLB that keeps RoomPlan's element names, or a plain glTF/GLB mesh (Polycam
and others) with a hand-written labels file. Everything becomes one ``Scan``: elements
(walls, doors, windows, openings, floors, objects) as oriented boxes in *scan plan*
coordinates — metres, x = the scan's X, y = -Z, z = up (the floor-plan coordinates a
Y-up scan has seen from above; Blender's top view shows the same x and y) — plus the room
labels the scan carries. ``import_home.py`` turns that into a house.

Only the standard library and numpy; the USD reader needs ``usd-core`` (``pip install
usd-core``; imported only when a USD file is read). Nothing here touches the network.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# RoomPlan's categories (CapturedRoom.Object.Category, Surface.Category) and the names its
# USDZ export and converted glTFs give their elements ("Wall0", "Door_1_grp", "Sofa2"...).
OBJECT_CATEGORIES = ("storage", "refrigerator", "stove", "bed", "sink", "washerdryer", "washer", "dryer", "toilet",
                     "bathtub", "oven", "dishwasher", "table", "sofa", "chair", "fireplace", "television", "tv",
                     "stairs")
SURFACE_CATEGORIES = ("wall", "door", "window", "opening", "floor")
SECTION_LABELS = {"livingroom": "living room", "bedroom": "bedroom", "bathroom": "bathroom", "kitchen": "kitchen",
                  "diningroom": "dining room", "unidentified": ""}


@dataclass
class Element:
    """One element of a scan as an oriented box in scan plan coordinates (the module docstring): a wall,
    door, window, opening, floor or object."""
    kind: str                                  # wall | door | window | opening | floor | object
    category: str                              # an object's category ("sofa"...), else the kind
    centre: Tuple[float, float, float]         # scan plan: x, y, z (z up), metres
    yaw: float                                 # plan heading of the element's own x axis
    size: Tuple[float, float, float]           # along its x, up, along its depth
    front: Optional[float] = None              # plan heading its front faces (objects), if known
    open: Optional[bool] = None                # a door scanned open
    ident: str = ""
    parent: str = ""
    polygon: List[Tuple[float, float]] = field(default_factory=list)   # a floor's outline (scan plan)
    name: str = ""                             # its node's name in the file


@dataclass
class Scan:
    """Everything read from one scan file: its elements, its room labels with a plan point in each,
    where it came from (``source``: format and file), a glTF's named nodes, and the mesh to show in the
    realistic world, if any."""
    elements: List[Element]
    sections: List[Tuple[str, Tuple[float, float]]] = field(default_factory=list)  # room label, plan point
    source: Dict[str, object] = field(default_factory=dict)
    nodes: Dict[str, "Node"] = field(default_factory=dict)   # a glTF's named nodes (labels may name them)
    mesh_file: Optional[Path] = None           # a mesh to show in the realistic world, if any

    def of(self, kind: str) -> List[Element]:
        """The elements of one kind."""
        return [e for e in self.elements if e.kind == kind]


def category_of(name: str) -> Tuple[str, str]:
    """(kind, category) for an element's node name, or ("", "") if it is not one."""
    text = re.sub(r"[^a-z]", "", name.lower().replace("grp", ""))
    if not text:
        return "", ""
    for cat in SURFACE_CATEGORIES:
        if text.startswith(cat):
            return cat, cat
    for cat in OBJECT_CATEGORIES:
        if text.startswith(cat):
            return "object", {"tv": "television", "washer": "washerdryer", "dryer": "washerdryer"}.get(cat, cat)
    return "", ""


def _from_columns(matrix: np.ndarray, size: Sequence[float], up: str = "y") -> Tuple[Tuple[float, float, float], float, Optional[float], Tuple[float, float, float]]:
    """Centre, yaw, front heading and size (scaled by the matrix) in scan plan coordinates
    from a 4x4 local-to-world matrix (columns are the local axes; column 3 the origin)."""
    m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    x_axis, y_axis, z_axis, origin = m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3]
    sx, sy, sz = (float(np.linalg.norm(a)) or 1.0 for a in (x_axis, y_axis, z_axis))
    to_plan = _plan_of(up)
    cx, cy, cz = to_plan(origin)
    xp = to_plan(x_axis)
    zp = to_plan(z_axis)
    yaw = math.atan2(xp[1], xp[0])
    front = math.atan2(zp[1], zp[0]) if math.hypot(zp[0], zp[1]) > 1e-6 else None
    w, h, d = float(size[0]) * sx, float(size[1]) * sy, float(size[2]) * sz
    return (cx, cy, cz), yaw, front, (w, h, d)


def _plan_of(up: str):
    if up.lower() == "z":
        return lambda v: (float(v[0]), float(v[1]), float(v[2]))
    return lambda v: (float(v[0]), -float(v[2]), float(v[1]))


# ------------------------------------------------------------- RoomPlan JSON --
def _matrix(value) -> np.ndarray:
    """RoomPlan's simd_float4x4 as JSON: 16 numbers (column after column) or 4 columns."""
    flat = np.asarray(value, dtype=np.float64).reshape(-1)
    if flat.size != 16:
        raise ValueError(f"a transform has {flat.size} numbers, not 16")
    return flat.reshape(4, 4).T                  # rows of the file are columns of the matrix


def _category(value) -> Tuple[str, Optional[bool]]:
    """RoomPlan's category: {"door": {"isOpen": true}}, {"sofa": {}}, or "sofa"."""
    if isinstance(value, dict) and value:
        key = next(iter(value))
        inner = value[key] if isinstance(value[key], dict) else {}
        is_open = inner.get("isOpen")
        return str(key), (bool(is_open) if is_open is not None else None)
    return str(value or ""), None


def read_roomplan_json(path: Path) -> Scan:
    """A CapturedRoom (or CapturedStructure, or a list of rooms) encoded as JSON, as
    RoomPlan-based apps export it."""
    data = json.loads(Path(path).read_text())
    rooms = data.get("rooms") if isinstance(data, dict) else data
    if isinstance(data, dict) and not rooms:
        rooms = [data]
    if isinstance(data, dict) and data.get("rooms") and any(k in data for k in ("walls", "objects")):
        rooms = [data] + [r for r in data["rooms"] if isinstance(r, dict)]     # a structure's own lists too
    elements: List[Element] = []
    sections: List[Tuple[str, Tuple[float, float]]] = []
    seen = set()
    for room in rooms or []:
        for key, kind in (("walls", "wall"), ("doors", "door"), ("windows", "window"), ("openings", "opening"),
                          ("floors", "floor"), ("objects", "object")):
            for item in room.get(key, []) or []:
                ident = str(item.get("identifier", ""))
                if ident and ident in seen:
                    continue
                seen.add(ident)
                cat, is_open = _category(item.get("category", kind))
                if kind == "object":
                    cat = re.sub(r"[^a-z]", "", cat.lower())
                    cat = {"tv": "television", "washer": "washerdryer", "dryer": "washerdryer"}.get(cat, cat)
                dims = item.get("dimensions", [0.0, 0.0, 0.0])
                centre, yaw, front, size = _from_columns(_matrix(item["transform"]), dims)
                polygon = []
                if item.get("polygonCorners"):
                    m = _matrix(item["transform"])
                    to_plan = _plan_of("y")
                    for corner in item["polygonCorners"]:
                        local = np.array([float(corner[0]), float(corner[1]), float(corner[2]) if len(corner) > 2 else 0.0, 1.0])
                        world = m @ local
                        px, py, _ = to_plan(world[:3])
                        polygon.append((px, py))
                elements.append(Element(kind, cat if kind == "object" else kind, centre, yaw, size,
                                        front if kind == "object" else None, is_open, ident,
                                        str(item.get("parentIdentifier") or ""), polygon))
        for section in room.get("sections", []) or []:
            label = SECTION_LABELS.get(re.sub(r"[^a-z]", "", str(section.get("label", "")).lower()), "")
            if label and section.get("center") is not None:
                c = section["center"]
                sections.append((label, (float(c[0]), -float(c[2]))))
    return Scan(elements, sections, {"format": "roomplan-json", "file": Path(path).name})


# ------------------------------------------------------------------- USD/USDZ --
def read_usd(path: Path) -> Scan:
    """RoomPlan's USDZ (or any USD with its element names), with usd-core."""
    try:
        from pxr import Usd, UsdGeom
    except ImportError as error:              # pragma: no cover - depends on the machine
        raise SystemExit(f"reading {Path(path).name} needs a USD reader: pip install usd-core "
                         f"(or export the room as JSON from your scanning app) ({error})") from error
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise SystemExit(f"cannot open {path} as USD")
    up = str(UsdGeom.GetStageUpAxis(stage)).lower()
    metres = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                              useExtentsHint=True)
    named = []
    for prim in stage.Traverse():
        kind, cat = category_of(prim.GetName())
        if kind and prim.IsA(UsdGeom.Imageable):
            named.append((prim, kind, cat))
    paths = {str(p.GetPath()) for p, _, _ in named}
    elements = []
    for prim, kind, cat in named:
        here = str(prim.GetPath())
        if any(other != here and other.startswith(here + "/") for other in paths):
            continue                               # a group: its element below is the one
        bound = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if bound.IsEmpty():
            continue
        lo, hi = np.array(bound.GetMin()), np.array(bound.GetMax())
        xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        matrix = xf.T.copy()                       # Gf matrices are row vectors: transpose to columns
        centre_local = np.append((lo + hi) * 0.5, 1.0)
        matrix[:3, 3] = (matrix @ centre_local)[:3]
        matrix[:3, :] *= metres
        matrix[:3, :3] /= metres                   # axes keep their own scale; positions are metres
        size = (hi - lo) * metres
        centre, yaw, front, dims = _from_columns(matrix, size, up)
        is_open = None
        if kind == "door":
            attr = prim.GetAttribute("isOpen") or prim.GetAttribute("roomplan:isOpen")
            is_open = bool(attr.Get()) if attr and attr.HasValue() else None
        elements.append(Element(kind, cat, centre, yaw, dims, front if kind == "object" else None, is_open,
                                here, "", [], prim.GetName()))
    sections = []
    for prim in stage.Traverse():
        label = prim.GetCustomDataByKey("roomplan:section") if prim else None
        if label:
            xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            p = _plan_of(up)(xf[3, :3] * metres)
            text = SECTION_LABELS.get(re.sub(r"[^a-z]", "", str(label).lower()), "")
            if text:
                sections.append((text, (p[0], p[1])))
    return Scan(elements, sections, {"format": "roomplan-usd", "file": Path(path).name})


# -------------------------------------------------------------------- glTF --
# glTF's accessor component types (BYTE .. FLOAT) as struct formats and byte sizes, and its
# accessor types' numbers of components.
COMPONENTS = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class Node:
    """A glTF node with a mesh: its world matrix, its mesh's local bounds and its vertices in world
    space."""
    name: str
    matrix: np.ndarray                         # local-to-world, 4x4, glTF space (Y up)
    lo: Optional[np.ndarray] = None            # its mesh's local bounds
    hi: Optional[np.ndarray] = None
    points: Optional[np.ndarray] = None        # its mesh's vertices in world space (glTF)


def _trs(node: dict) -> np.ndarray:
    """A glTF node's local matrix: its ``matrix`` (stored column after column), or its translation,
    rotation (a quaternion x, y, z, w) and scale composed as T R S."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.asarray(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = t
    return m


def read_gltf_nodes(path: Path) -> Dict[str, Node]:
    """Every node with a mesh: its name, world matrix, local bounds and world vertices."""
    path = Path(path)
    raw = path.read_bytes()
    blob = b""
    if raw[:4] == b"glTF":
        _, _, length = struct.unpack_from("<III", raw, 0)
        offset = 12
        doc = None
        while offset < length:
            chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
            chunk = raw[offset + 8: offset + 8 + chunk_len]
            if chunk_type == 0x4E4F534A:                 # "JSON"
                doc = json.loads(chunk.decode("utf-8"))
            elif chunk_type == 0x004E4942:               # "BIN\0"
                blob = chunk
            offset += 8 + chunk_len
    else:
        doc = json.loads(raw.decode("utf-8"))
    buffers = []
    for i, buf in enumerate(doc.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            buffers.append(blob)
        elif uri.startswith("data:"):
            import base64
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / uri).read_bytes())

    def accessor(index: int) -> np.ndarray:
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        fmt, size = COMPONENTS[acc["componentType"]]
        width = WIDTH[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", size * width)
        data = buffers[view["buffer"]]
        out = np.empty((acc["count"], width), dtype=np.float64)
        for k in range(acc["count"]):
            out[k] = struct.unpack_from("<" + fmt * width, data, start + k * stride)
        return out

    nodes: Dict[str, Node] = {}
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)] if doc.get("scenes") else {"nodes": list(range(len(doc.get("nodes", []))))}
    counter = 0

    def walk(index: int, parent: np.ndarray) -> None:
        nonlocal counter
        node = doc["nodes"][index]
        world = parent @ _trs(node)
        if "mesh" in node:
            pts = []
            for prim in doc["meshes"][node["mesh"]].get("primitives", []):
                if "POSITION" in prim.get("attributes", {}):
                    pts.append(accessor(prim["attributes"]["POSITION"]))
            if pts:
                local = np.vstack(pts)
                homo = np.hstack([local, np.ones((len(local), 1))])
                name = node.get("name") or doc["meshes"][node["mesh"]].get("name") or f"mesh{counter}"
                counter += 1
                while name in nodes:
                    name += "_"
                nodes[name] = Node(name, world, local.min(axis=0), local.max(axis=0), (homo @ world.T)[:, :3])
        for child in node.get("children", []):
            walk(child, world)

    for root in scene.get("nodes", []):
        walk(root, np.eye(4))
    return nodes


def read_gltf(path: Path) -> Scan:
    """A glTF/GLB: RoomPlan's elements when its nodes keep their names (a RoomPlan USDZ
    converted to glTF), else a plain mesh, for a labels file to describe."""
    nodes = read_gltf_nodes(path)
    elements = []
    for name, node in nodes.items():
        kind, cat = category_of(name)
        if not kind:
            continue
        matrix = node.matrix.copy()
        matrix[:3, 3] = (matrix @ np.append((node.lo + node.hi) * 0.5, 1.0))[:3]
        centre, yaw, front, size = _from_columns(matrix, node.hi - node.lo)
        elements.append(Element(kind, cat, centre, yaw, size, front if kind == "object" else None, None, name,
                                "", [], name))
    fmt = "roomplan-gltf" if len([e for e in elements if e.kind == "wall"]) >= 3 else "mesh-gltf"
    if fmt == "mesh-gltf":
        elements = []
    return Scan(elements, [], {"format": fmt, "file": Path(path).name}, nodes, Path(path))


def read_scan(path: Path) -> Scan:
    """The ``Scan`` in a file, read by its ending: RoomPlan JSON, USD/USDZ, or glTF/GLB. Exits with a
    message for any other file."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return read_roomplan_json(path)
    if suffix in (".usdz", ".usd", ".usda", ".usdc"):
        return read_usd(path)
    if suffix in (".glb", ".gltf"):
        return read_gltf(path)
    raise SystemExit(f"{path}: not a scan this tool reads (RoomPlan .usdz or .json, or a .glb/.gltf mesh)")


# ------------------------------------------------------------ writing GLB --
def write_glb(path: Path, meshes: Sequence[Dict[str, object]]) -> None:
    """A small GLB: each mesh {"name", "positions" (n x 3, glTF space), "indices" (m x 3),
    "color" (rgba), optional "matrix" (4x4 local-to-parent)} becomes a named node."""
    doc: Dict[str, object] = {"asset": {"version": "2.0", "generator": "hbp import_home"}, "scene": 0,
                              "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
                              "accessors": [], "bufferViews": [], "buffers": []}
    blob = bytearray()

    def add_view(data: bytes, target: int) -> int:
        while len(blob) % 4:
            blob.append(0)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob.extend(data)
        return len(doc["bufferViews"]) - 1

    for mesh in meshes:
        # Flat-shaded: every triangle its own three corners, with its normal.
        tri = np.asarray(mesh["indices"], dtype=np.int64).reshape(-1, 3)
        corners = np.asarray(mesh["positions"], dtype=np.float64).reshape(-1, 3)[tri]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        pos = corners.reshape(-1, 3).astype(np.float32)
        nrm = np.repeat(normal, 3, axis=0).astype(np.float32)
        idx = np.arange(len(pos), dtype=np.uint32)
        pv = add_view(pos.tobytes(), 34962)                 # ARRAY_BUFFER (34963: ELEMENT_ARRAY_BUFFER)
        doc["accessors"].append({"bufferView": pv, "componentType": 5126, "count": int(len(pos)), "type": "VEC3",
                                 "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()})
        pa = len(doc["accessors"]) - 1
        nv = add_view(nrm.tobytes(), 34962)
        doc["accessors"].append({"bufferView": nv, "componentType": 5126, "count": int(len(nrm)), "type": "VEC3"})
        na = len(doc["accessors"]) - 1
        iv = add_view(idx.tobytes(), 34963)
        doc["accessors"].append({"bufferView": iv, "componentType": 5125, "count": int(len(idx)), "type": "SCALAR"})
        ia = len(doc["accessors"]) - 1
        doc["materials"].append({"pbrMetallicRoughness": {"baseColorFactor": list(mesh.get("color", (0.8, 0.8, 0.8, 1.0))),
                                                          "metallicFactor": 0.0, "roughnessFactor": 0.8}})
        doc["meshes"].append({"name": str(mesh["name"]), "primitives": [
            {"attributes": {"POSITION": pa, "NORMAL": na}, "indices": ia, "material": len(doc["materials"]) - 1}]})
        node = {"name": str(mesh["name"]), "mesh": len(doc["meshes"]) - 1}
        if mesh.get("matrix") is not None:
            node["matrix"] = np.asarray(mesh["matrix"], dtype=np.float64).T.reshape(-1).tolist()
        doc["nodes"].append(node)
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"].append({"byteLength": len(blob)})
    text = json.dumps(doc).encode("utf-8")
    while len(text) % 4:
        text += b" "
    out = bytearray(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(text) + 8 + len(blob)))
    out += struct.pack("<II", len(text), 0x4E4F534A) + text
    out += struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    Path(path).write_bytes(bytes(out))


def box_mesh(size: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """A box centred on its origin: (8 vertices, 12 triangles), outward winding."""
    w, h, d = (float(v) * 0.5 for v in size)
    v = np.array([[-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d],
                  [-w, -h, d], [w, -h, d], [w, h, d], [-w, h, d]], dtype=np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [3, 6, 2], [3, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]], dtype=np.uint32)
    return v, f
