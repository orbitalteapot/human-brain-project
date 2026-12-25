"""Fetch the realistic world's assets on the world PC: photoscanned CC0 materials, a night
sky, furniture and props, and (guided) realistic human figures.

    python world/realistic/fetch_assets.py                  # everything, 2K textures
    python world/realistic/fetch_assets.py --dry-run        # what it would fetch, nothing written
    python world/realistic/fetch_assets.py --only materials,hdri --res 4k
    python world/realistic/fetch_assets.py --humans mpfb    # how to make CC0 people (and register them)
    python world/realistic/fetch_assets.py --scan           # register files you put in assets/ yourself

Everything goes to ``world/realistic/assets/`` (git-ignored) with ``manifest.json`` (what
the Godot project loads) and ``LICENSES.md`` (every file's source, author page and
licence). The project runs without any of it, on clean placeholders; whatever is fetched
replaces the matching placeholder the next time the world starts.

Sources and licences (checked into docs/realistic-world.md):

* Poly Haven (https://polyhaven.com) — textures, HDRIs, models. All CC0 1.0. Public API at
  https://api.polyhaven.com (they ask API users to send a descriptive User-Agent).
* ambientCG (https://ambientcg.com) — PBR materials. All CC0 1.0. API v2 at
  https://ambientcg.com/api/v2/full_json.
* Human figures: MakeHuman / MPFB2 for Blender — figures made from the official assets
  are CC0 (the software itself is GPL/AGPL; what you export is yours, CC0 assets).
  Microsoft Rocketbox avatars — MIT licence (attribution in LICENSES.md), optional.
  Mixamo characters and animations need your own Adobe account and may not be
  redistributed: this script never downloads them; put your own exports in assets/humans.

Only the Python standard library is used. Downloads are checked (size, and the md5 the
API publishes where it does) and written atomically; re-running skips what is there.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
USER_AGENT = "hbp-realistic-world-asset-fetch/1.0 (CC0 assets for a local Godot world)"
POLYHAVEN_API = "https://api.polyhaven.com"
AMBIENTCG_API = "https://ambientcg.com/api/v2/full_json"

# Material roles the world uses -> candidates, tried in order, then a keyword search.
# (source, asset id). Tile size is the real-world width one texture repeat covers.
MATERIALS: Dict[str, dict] = {
    "floor_wood":    {"try": [("ambientcg", "WoodFloor051"), ("ambientcg", "WoodFloor041"), ("polyhaven", "wood_floor")], "search": "wood floor", "tile_m": 2.0},
    "floor_tiles":   {"try": [("ambientcg", "Tiles101"), ("ambientcg", "Tiles074")], "search": "tiles", "tile_m": 1.2},
    "wall_plaster":  {"try": [("ambientcg", "PaintedPlaster017"), ("ambientcg", "Plaster001")], "search": "plaster", "tile_m": 2.5},
    "wall_exterior": {"try": [("ambientcg", "Plaster003"), ("ambientcg", "PaintedPlaster012"), ("polyhaven", "white_plaster_02")], "search": "plaster", "tile_m": 3.0},
    "ceiling":       {"try": [("ambientcg", "Plaster001"), ("ambientcg", "PaintedPlaster017")], "search": "plaster", "tile_m": 2.5},
    "grass":         {"try": [("ambientcg", "Grass004"), ("ambientcg", "Grass001"), ("polyhaven", "aerial_grass_rock")], "search": "grass", "tile_m": 3.0},
    "ground":        {"try": [("ambientcg", "Ground037"), ("ambientcg", "Ground054")], "search": "ground", "tile_m": 3.0},
    "path":          {"try": [("ambientcg", "Gravel023"), ("ambientcg", "Gravel040")], "search": "gravel", "tile_m": 1.5},
    "roof":          {"try": [("ambientcg", "RoofingTiles006"), ("ambientcg", "RoofingTiles013")], "search": "roofing tiles", "tile_m": 2.0},
    "fence":         {"try": [("ambientcg", "Planks021"), ("ambientcg", "WoodSiding008")], "search": "planks", "tile_m": 1.5},
    "wood":          {"try": [("ambientcg", "Wood049"), ("ambientcg", "Wood066")], "search": "wood", "tile_m": 1.0},
    "wood_dark":     {"try": [("ambientcg", "Wood066"), ("ambientcg", "Wood051")], "search": "wood", "tile_m": 1.0},
    "fabric":        {"try": [("ambientcg", "Fabric048"), ("ambientcg", "Fabric062")], "search": "fabric", "tile_m": 0.6},
    "linen":         {"try": [("ambientcg", "Fabric030"), ("ambientcg", "Fabric026")], "search": "fabric", "tile_m": 0.6},
    "countertop":    {"try": [("ambientcg", "Marble012"), ("ambientcg", "Marble006")], "search": "marble", "tile_m": 1.5},
    "metal":         {"try": [("ambientcg", "Metal032"), ("ambientcg", "Metal009")], "search": "metal", "tile_m": 1.0},
    "stone":         {"try": [("ambientcg", "Rock035"), ("ambientcg", "PavingStones070")], "search": "rock", "tile_m": 1.2},
    "bark":          {"try": [("ambientcg", "Bark007"), ("ambientcg", "Bark012")], "search": "bark", "tile_m": 1.0},
    "leaves":        {"try": [("polyhaven", "forest_leaves_02"), ("ambientcg", "Moss002")], "search": "leaves", "tile_m": 1.0},
    # Alternatives the house's variation swaps in, day by day (variation.json, docs/houses.md).
    "floor_wood_dark":  {"try": [("ambientcg", "WoodFloor043"), ("ambientcg", "WoodFloor064")], "search": "dark wood floor", "tile_m": 2.0},
    "floor_oak":        {"try": [("ambientcg", "WoodFloor007"), ("ambientcg", "WoodFloor040")], "search": "oak floor", "tile_m": 2.0},
    "floor_carpet":     {"try": [("ambientcg", "Carpet012"), ("ambientcg", "Carpet016")], "search": "carpet", "tile_m": 1.0},
    "floor_tiles_dark": {"try": [("ambientcg", "Tiles107"), ("ambientcg", "Tiles087")], "search": "tiles", "tile_m": 1.2},
    "wall_paint":       {"try": [("ambientcg", "PaintedPlaster013"), ("ambientcg", "Plaster002")], "search": "painted plaster", "tile_m": 2.5},
    "wall_paint_warm":  {"try": [("ambientcg", "PaintedPlaster010"), ("ambientcg", "Plaster006")], "search": "painted plaster", "tile_m": 2.5},
    "wall_wallpaper":   {"try": [("ambientcg", "Fabric045"), ("ambientcg", "Fabric037")], "search": "wallpaper", "tile_m": 1.0},
    "wall_exterior_brick": {"try": [("ambientcg", "Bricks059"), ("ambientcg", "Bricks076")], "search": "bricks", "tile_m": 2.0},
    "wall_exterior_wood":  {"try": [("ambientcg", "WoodSiding009"), ("ambientcg", "WoodSiding011")], "search": "wood siding", "tile_m": 2.0},
    "fabric_wool":      {"try": [("ambientcg", "Fabric060"), ("ambientcg", "Fabric051")], "search": "fabric", "tile_m": 0.6},
    "fabric_velvet":    {"try": [("ambientcg", "Fabric063"), ("ambientcg", "Fabric039")], "search": "velvet", "tile_m": 0.6},
    "fabric_linen":     {"try": [("ambientcg", "Fabric031"), ("ambientcg", "Fabric027")], "search": "linen", "tile_m": 0.6},
    "wood_oak":         {"try": [("ambientcg", "Wood067"), ("ambientcg", "Wood048")], "search": "oak", "tile_m": 1.0},
    "wood_walnut":      {"try": [("ambientcg", "Wood062"), ("ambientcg", "Wood060")], "search": "walnut", "tile_m": 1.0},
    # A Norwegian house (house.json "look": the designed house is drawn with these; docs/houses.md).
    # Each has a placeholder that already reads as boards (assets.gd PATTERNS) when none is fetched.
    "wall_panel":       {"try": [("ambientcg", "PaintedWood005"), ("ambientcg", "PaintedWood007")], "search": "painted wood planks", "tile_m": 2.0},
    "floor_pine":       {"try": [("ambientcg", "WoodFloor062"), ("ambientcg", "WoodFloor054"), ("polyhaven", "wood_floor_deck")], "search": "pine floor", "tile_m": 2.4},
    "wall_cladding":    {"try": [("ambientcg", "WoodSiding008"), ("ambientcg", "WoodSiding009")], "search": "wood siding", "tile_m": 2.0},
    "trim":             {"try": [("ambientcg", "Wood049"), ("ambientcg", "Wood066")], "search": "wood", "tile_m": 1.0},
    "trim_white":       {"try": [("ambientcg", "PaintedWood001"), ("ambientcg", "PaintedPlaster017")], "search": "white painted wood", "tile_m": 1.0},
    "fence_white":      {"try": [("ambientcg", "PaintedWood001"), ("ambientcg", "Planks021")], "search": "white painted wood", "tile_m": 1.5},
    "roof_dark":        {"try": [("ambientcg", "RoofingTiles010"), ("ambientcg", "RoofingTiles014")], "search": "roofing tiles", "tile_m": 2.0},
    "snow":             {"try": [("ambientcg", "Snow006"), ("ambientcg", "Snow004"), ("polyhaven", "snow_02")], "search": "snow", "tile_m": 3.0},
}

# Model roles (house.json "model" fields) -> Poly Haven model ids to try, then a search.
MODELS: Dict[str, dict] = {
    "sofa":     {"try": ["sofa_02", "Sofa_01", "sofa_03"], "search": "sofa"},
    "bed":      {"try": ["GothicBed_01"], "search": "bed"},
    "bedside":  {"try": ["ClassicNightstand_01", "drawer_cabinet"], "search": "nightstand"},
    "table":    {"try": ["wooden_table_02", "WoodenTable_01", "round_wooden_table_01"], "search": "table"},
    "desk":     {"try": ["wooden_table_02", "WoodenTable_02"], "search": "desk"},
    "shelf":    {"try": ["steel_frame_shelves_01", "wooden_bookshelf_worn"], "search": "shelf"},
    "tree":     {"try": ["island_tree_01", "tree_small_02"], "search": "tree"},
    "bench":    {"try": ["park_bench", "wooden_bench"], "search": "bench"},
    "cup":      {"try": ["ceramic_mug", "coffee_mug"], "search": "mug"},
    "apple":    {"try": ["food_apple_01"], "search": "apple"},
    "bread":    {"try": ["bread_loaf"], "search": "bread"},
    "ball":     {"try": ["football", "tennis_ball"], "search": "ball"},
    "book":     {"try": ["book_encyclopedia_set_01"], "search": "book"},
    "lamp":     {"try": ["desk_lamp_arm_01", "industrial_table_lamp"], "search": "lamp"},
    "box":      {"try": ["wooden_box_01", "treasure_chest"], "search": "box"},
    "basket":   {"try": ["wicker_basket_01", "wicker_basket_02"], "search": "basket"},
}

HDRIS: Dict[str, dict] = {
    "night": {"try": ["rogland_clear_night", "dikhololo_night", "satara_night"], "search": "night"},
    "day":   {"try": ["kloofendal_48d_partly_cloudy_puresky", "qwantani_puresky"], "search": "sky"},
}

HUMAN_NAMES = ("being", "visitor", "Marit", "Tobias", "Ingrid", "Nora", "default")

LICENCE_PAGES = (
    ("Poly Haven (CC0)", "https://polyhaven.com/license"),
    ("ambientCG (CC0)", "https://docs.ambientcg.com/license/"),
    ("MakeHuman / MPFB assets (CC0)", "https://static.makehumancommunity.org/about/license.html"),
    ("Microsoft Rocketbox (MIT)", "https://github.com/microsoft/Microsoft-Rocketbox/blob/master/LICENSE"),
)

# Microsoft Rocketbox avatars (MIT): a few adults and a child, optional.
ROCKETBOX = {
    "being": "Adults/Female_Adult_01",
    "visitor": "Adults/Male_Adult_02",
    "Marit": "Adults/Female_Adult_05",
    "Ingrid": "Adults/Female_Adult_09",
    "Nora": "Adults/Female_Adult_03",
    "Tobias": "Children/Child_Male_01",
}
ROCKETBOX_RAW = "https://github.com/microsoft/Microsoft-Rocketbox/raw/master/Assets/Avatars/{path}/Export/{name}.fbx"


class Fetcher:
    def __init__(self, root: Path, res: str, dry_run: bool, force: bool, quiet: bool = False):
        self.root = root
        self.res = res
        self.dry = dry_run
        self.force = force
        self.quiet = quiet
        self.manifest = self._load_manifest()
        self.licences: Dict[str, dict] = {k: v for k, v in self.manifest.get("_licences", {}).items()}
        self._ph_lists: Dict[str, dict] = {}

    # ------------------------------------------------------------------ http --
    def say(self, *parts) -> None:
        if not self.quiet:
            print(*parts, flush=True)

    def get(self, url: str, tries: int = 3) -> bytes:
        last: Optional[Exception] = None
        for attempt in range(tries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=60) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code in (403, 404, 410):
                    raise
                last = error
            except Exception as error:               # network hiccup: back off and retry
                last = error
            time.sleep(1.5 * (attempt + 1))
        raise last if last else RuntimeError(url)

    def get_json(self, url: str):
        return json.loads(self.get(url).decode("utf-8"))

    def save(self, url: str, path: Path, md5: Optional[str] = None, size: Optional[int] = None) -> bool:
        if path.exists() and not self.force:
            return True
        if self.dry:
            self.say("  would fetch", url, "->", path.relative_to(self.root))
            return True
        data = self.get(url)
        if size and len(data) != int(size):
            raise IOError(f"{url}: {len(data)} bytes, expected {size}")
        if md5 and hashlib.md5(data).hexdigest() != md5:
            raise IOError(f"{url}: checksum mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return True

    # -------------------------------------------------------------- manifest --
    def _load_manifest(self) -> dict:
        path = self.root / "manifest.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except ValueError:
                pass
        return {"materials": {}, "models": {}, "hdri": {}, "humans": {}}

    def write(self) -> None:
        if self.dry:
            return
        self.manifest["_licences"] = self.licences
        self.manifest["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (self.root / "manifest.json").write_text(json.dumps(self.manifest, indent=2, sort_keys=True))
        lines = ["# Licences of the fetched assets", "",
                 "Written by fetch_assets.py. Every asset below is used unmodified by the realistic world.", "",
                 "| File(s) | Asset | Source | Licence |", "|---|---|---|---|"]
        for key, info in sorted(self.licences.items()):
            lines.append(f"| `{key}` | {info.get('name', '')} | {info.get('url', '')} | {info.get('licence', '')} |")
        lines += ["", "CC0 1.0: https://creativecommons.org/publicdomain/zero/1.0/",
                  "MIT (Microsoft Rocketbox): https://github.com/microsoft/Microsoft-Rocketbox/blob/master/LICENSE", ""]
        (self.root / "LICENSES.md").write_text("\n".join(lines))

    # ------------------------------------------------------------- Poly Haven --
    def ph_list(self, kind: str) -> dict:
        if kind not in self._ph_lists:
            self._ph_lists[kind] = self.get_json(f"{POLYHAVEN_API}/assets?t={kind}")
        return self._ph_lists[kind]

    def ph_search(self, kind: str, keyword: str) -> Optional[str]:
        words = keyword.lower().split()
        best, best_score = None, -1.0
        for asset_id, info in self.ph_list(kind).items():
            hay = " ".join([asset_id.lower(), str(info.get("name", "")).lower()] +
                           [str(t).lower() for t in info.get("tags", [])] +
                           [str(c).lower() for c in info.get("categories", [])])
            score = sum(1 for w in words if w in hay)
            if score == len(words):
                score += float(info.get("download_count", 0)) / 1e7
                if score > best_score:
                    best, best_score = asset_id, score
        return best

    def ph_exists(self, kind: str, asset_id: str) -> bool:
        try:
            return asset_id in self.ph_list(kind)
        except Exception:
            return False

    # -------------------------------------------------------------- materials --
    def material(self, role: str, spec: dict) -> bool:
        res = self.res.upper()
        for source, asset_id in spec["try"]:
            try:
                if source == "ambientcg" and self._acg_material(role, asset_id, res, spec):
                    return True
                if source == "polyhaven" and self.ph_exists("textures", asset_id) and self._ph_material(role, asset_id, spec):
                    return True
            except Exception as error:
                self.say(f"  {role}: {source} {asset_id} failed ({error})")
        try:
            found = self._acg_search(spec["search"])
            if found and self._acg_material(role, found, res, spec):
                return True
            found = self.ph_search("textures", spec["search"])
            if found and self._ph_material(role, found, spec):
                return True
        except Exception as error:
            self.say(f"  {role}: search failed ({error})")
        self.say(f"  {role}: nothing found; the placeholder stays")
        return False

    def _acg_search(self, keyword: str) -> Optional[str]:
        query = urllib.parse.urlencode({"q": keyword, "type": "Material", "sort": "Popular", "limit": 1})
        data = self.get_json(f"{AMBIENTCG_API}?{query}")
        assets = data.get("foundAssets", [])
        return assets[0].get("assetId") if assets else None

    def _acg_material(self, role: str, asset_id: str, res: str, spec: dict) -> bool:
        query = urllib.parse.urlencode({"id": asset_id, "include": "downloadData"})
        data = self.get_json(f"{AMBIENTCG_API}?{query}")
        assets = data.get("foundAssets", [])
        if not assets:
            return False
        link, size = None, None
        try:
            downloads = assets[0]["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]
            for d in downloads:
                if d.get("attribute") == f"{res}-JPG":
                    link, size = d.get("fullDownloadPath") or d.get("downloadLink"), d.get("size")
        except (KeyError, TypeError):
            pass
        link = link or f"https://ambientcg.com/get?file={asset_id}_{res}-JPG.zip"
        folder = self.root / "materials" / role
        self.say(f"  {role}: ambientCG {asset_id} ({res})")
        if self.dry:
            self.say("  would fetch", link)
        elif not (folder / "albedo.jpg").exists() or self.force:
            blob = self.get(link)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                names = {n.lower(): n for n in z.namelist()}
                pick = {"albedo": "_color.jpg", "normal": "_normalgl.jpg", "roughness": "_roughness.jpg",
                        "ao": "_ambientocclusion.jpg", "height": "_displacement.jpg"}
                folder.mkdir(parents=True, exist_ok=True)
                for out, suffix in pick.items():
                    for low, real in names.items():
                        if low.endswith(suffix):
                            (folder / f"{out}.jpg").write_bytes(z.read(real))
                            break
            if not (folder / "albedo.jpg").exists():
                return False
        self._register_material(role, spec, "ambientCG", asset_id, f"https://ambientcg.com/view?id={asset_id}")
        return True

    def _ph_material(self, role: str, asset_id: str, spec: dict) -> bool:
        files = self.get_json(f"{POLYHAVEN_API}/files/{asset_id}")
        res = self.res.lower()
        maps = {"albedo": ["Diffuse", "diff"], "normal": ["nor_gl"], "roughness": ["Rough", "rough"],
                "ao": ["AO", "ao"], "height": ["Displacement", "disp"]}
        folder = self.root / "materials" / role
        self.say(f"  {role}: Poly Haven {asset_id} ({res})")
        got = False
        for out, keys in maps.items():
            for key in keys:
                entry = files.get(key, {}).get(res, {}).get("jpg") or files.get(key, {}).get(res, {}).get("png")
                if entry:
                    ext = ".jpg" if entry["url"].lower().endswith(".jpg") else ".png"
                    self.save(entry["url"], folder / f"{out}{ext}", entry.get("md5"), entry.get("size"))
                    got = got or out == "albedo"
                    break
        if not got:
            return False
        self._register_material(role, spec, "Poly Haven", asset_id, f"https://polyhaven.com/a/{asset_id}")
        return True

    def _register_material(self, role: str, spec: dict, source: str, asset_id: str, url: str) -> None:
        folder = self.root / "materials" / role
        entry = {"dir": f"materials/{role}", "tile_m": spec.get("tile_m", 2.0), "source": source, "id": asset_id,
                 "url": url, "licence": "CC0-1.0"}
        for out in ("albedo", "normal", "roughness", "ao", "height"):
            for ext in (".jpg", ".png"):
                if (folder / f"{out}{ext}").exists() or self.dry:
                    entry[out] = f"{out}{ext}"
                    break
        self.manifest.setdefault("materials", {})[role] = entry
        self.licences[f"materials/{role}/"] = {"name": f"{source} {asset_id}", "url": url, "licence": "CC0 1.0"}

    # ------------------------------------------------------------------ hdri --
    def hdri(self, role: str, spec: dict) -> bool:
        candidates = [i for i in spec["try"] if self.ph_exists("hdris", i)]
        if not candidates:
            found = self.ph_search("hdris", spec["search"])
            candidates = [found] if found else []
        for asset_id in candidates:
            try:
                files = self.get_json(f"{POLYHAVEN_API}/files/{asset_id}")
                res = "2k" if self.res in ("1k", "2k") else "4k"
                hdr = files.get("hdri", {}).get(res, {}).get("hdr")
                folder = self.root / "hdri"
                entry = {"source": "Poly Haven", "id": asset_id, "url": f"https://polyhaven.com/a/{asset_id}", "licence": "CC0-1.0"}
                if hdr:
                    self.save(hdr["url"], folder / f"{role}.hdr", hdr.get("md5"), hdr.get("size"))
                    entry["file"] = f"hdri/{role}.hdr"
                ldr_url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/{asset_id}.jpg"
                try:
                    self.save(ldr_url, folder / f"{role}.jpg")
                    entry["ldr"] = f"hdri/{role}.jpg"
                except Exception as error:
                    self.say(f"  hdri {role}: no tonemapped preview ({error})")
                self.say(f"  hdri {role}: Poly Haven {asset_id}")
                self.manifest.setdefault("hdri", {})[role] = entry
                self.licences[f"hdri/{role}.*"] = {"name": f"Poly Haven {asset_id}", "url": entry["url"], "licence": "CC0 1.0"}
                return True
            except Exception as error:
                self.say(f"  hdri {role}: {asset_id} failed ({error})")
        return False

    # ---------------------------------------------------------------- models --
    def model(self, role: str, spec: dict) -> bool:
        candidates = [i for i in spec["try"] if self.ph_exists("models", i)]
        if not candidates:
            found = self.ph_search("models", spec["search"])
            candidates = [found] if found else []
        for asset_id in candidates:
            try:
                files = self.get_json(f"{POLYHAVEN_API}/files/{asset_id}")
                gltf = files.get("gltf", {})
                res = self.res if self.res in gltf else ("1k" if "1k" in gltf else next(iter(gltf), None))
                if res is None:
                    continue
                main = gltf[res]["gltf"]
                folder = self.root / "models" / role
                name = Path(urllib.parse.urlparse(main["url"]).path).name
                self.save(main["url"], folder / name, main.get("md5"), main.get("size"))
                for rel, inc in main.get("include", {}).items():
                    self.save(inc["url"], folder / rel, inc.get("md5"), inc.get("size"))
                self.say(f"  model {role}: Poly Haven {asset_id} ({res})")
                url = f"https://polyhaven.com/a/{asset_id}"
                self.manifest.setdefault("models", {})[role] = {"file": f"models/{role}/{name}", "source": "Poly Haven",
                                                                "id": asset_id, "url": url, "licence": "CC0-1.0"}
                self.licences[f"models/{role}/"] = {"name": f"Poly Haven {asset_id}", "url": url, "licence": "CC0 1.0"}
                return True
            except Exception as error:
                self.say(f"  model {role}: {asset_id} failed ({error})")
        self.say(f"  model {role}: nothing found; the placeholder stays")
        return False

    # ---------------------------------------------------------------- humans --
    def scan(self) -> None:
        """Register files the owner put in assets/ by hand (humans, models)."""
        humans = self.root / "humans"
        for path in sorted(humans.glob("*")) if humans.exists() else []:
            if path.suffix.lower() in (".glb", ".gltf", ".fbx") and path.stem in HUMAN_NAMES:
                self.manifest.setdefault("humans", {})[path.stem] = {"file": f"humans/{path.name}", "source": "local",
                                                                      "licence": "your own export (CC0 if made from MakeHuman/MPFB assets)"}
                self.say(f"  human {path.stem}: {path.name}")
                self.licences.setdefault(f"humans/{path.name}", {"name": "your export", "url": "local",
                                                                  "licence": "see your source (MPFB/MakeHuman: CC0)"})
        materials = self.root / "materials"
        for folder in sorted(materials.glob("*")) if materials.exists() else []:
            if folder.name in self.manifest.get("materials", {}):
                continue
            entry = {"dir": f"materials/{folder.name}", "tile_m": MATERIALS.get(folder.name, {}).get("tile_m", 2.0),
                     "source": "local", "licence": "your own"}
            for out in ("albedo", "normal", "roughness", "ao", "height"):
                for ext in (".jpg", ".png"):
                    if (folder / f"{out}{ext}").exists():
                        entry[out] = f"{out}{ext}"
                        break
            if "albedo" in entry:
                self.manifest.setdefault("materials", {})[folder.name] = entry
                self.say(f"  material {folder.name}: local")
        models = self.root / "models"
        for folder in sorted(models.glob("*")) if models.exists() else []:
            if folder.name in self.manifest.get("models", {}):
                continue
            for path in sorted(folder.glob("*")):
                if path.suffix.lower() in (".glb", ".gltf", ".fbx"):
                    self.manifest.setdefault("models", {})[folder.name] = {"file": f"models/{folder.name}/{path.name}",
                                                                           "source": "local", "licence": "your own"}
                    self.say(f"  model {folder.name}: {path.name} (local)")
                    break

    def rocketbox(self) -> None:
        for who, path in ROCKETBOX.items():
            name = path.split("/")[-1]
            url = ROCKETBOX_RAW.format(path=path, name=name)
            target = self.root / "humans" / f"{who}.fbx"
            try:
                self.save(url, target)
                self.say(f"  human {who}: Rocketbox {name}")
                self.manifest.setdefault("humans", {})[who] = {"file": f"humans/{who}.fbx", "source": "Microsoft Rocketbox",
                                                                "id": name, "licence": "MIT"}
                self.licences[f"humans/{who}.fbx"] = {"name": f"Microsoft Rocketbox {name}",
                                                      "url": "https://github.com/microsoft/Microsoft-Rocketbox", "licence": "MIT"}
            except Exception as error:
                self.say(f"  human {who}: Rocketbox {name} failed ({error}); textures may also need the repo's Textures folder")


MPFB_GUIDE = """\
Realistic CC0 people with MakeHuman's MPFB2 (Blender), about 10 minutes per person:

  1. Install Blender (blender.org, 4.x) and the MPFB2 extension (static.makehumancommunity.org/mpfb.html);
     in MPFB's asset library settings, download the system assets pack (CC0).
  2. New human -> adjust age, gender, proportions; pick skin (a 'young/middle/old' CC0 skin), eyes,
     eyebrows, hair and clothes from the CC0 system assets. Heights: being 1.70, visitor 1.75,
     Marit 1.68, Tobias 1.30 (a child), Ingrid 1.60, Nora 1.72.
  3. Rig: Add rig -> 'Game engine' (or 'Default'), then apply the rig modifier settings MPFB suggests.
  4. File -> Export -> glTF 2.0 (.glb), 'Include: selected', 'Apply modifiers', skinning on, +Y up.
  5. Save as world/realistic/assets/humans/<name>.glb, name one of: being visitor Marit Tobias Ingrid Nora default
     ('default' is used for anyone without their own figure; give the look-alike scenario the 'being' one).
  6. Run:  python world/realistic/fetch_assets.py --scan

The world drives the figure's skeleton from its own posed joints (limb directions), so any
humanoid rig with recognisable bone names works (MPFB game_engine, Mixamo-style, Rocketbox
'Bip01', Godot's humanoid profile). Mixamo exports from your own Adobe account work too,
for your own use only: they may not be redistributed, so never commit them.
"""


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="materials,hdri,models",
                        help="comma list of: materials, hdri, models (humans are separate)")
    parser.add_argument("--res", default="2k", choices=("1k", "2k", "4k"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="fetch again what is already there")
    parser.add_argument("--humans", choices=("none", "mpfb", "rocketbox"), default="none")
    parser.add_argument("--scan", action="store_true", help="only register files already in assets/")
    parser.add_argument("--dir", default=str(ASSETS))
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    fetcher = Fetcher(root, args.res, args.dry_run, args.force)
    wanted = {w.strip() for w in args.only.split(",") if w.strip()}
    if not args.scan:
        print("Sources and their licences (check them today):")
        for source, page in LICENCE_PAGES:
            print(f"  {source}: {page}")
        if "materials" in wanted:
            print("Materials (CC0):")
            for role, spec in MATERIALS.items():
                fetcher.material(role, spec)
        if "hdri" in wanted:
            print("Skies (CC0):")
            for role, spec in HDRIS.items():
                fetcher.hdri(role, spec)
        if "models" in wanted:
            print("Furniture and things (CC0):")
            for role, spec in MODELS.items():
                fetcher.model(role, spec)
        if args.humans == "mpfb":
            print(MPFB_GUIDE)
        elif args.humans == "rocketbox":
            print("Human figures (Microsoft Rocketbox, MIT):")
            fetcher.rocketbox()
    print("Registering what is in", root)
    fetcher.scan()
    fetcher.write()
    n = {k: len(fetcher.manifest.get(k, {})) for k in ("materials", "hdri", "models", "humans")}
    print(f"Done: {n['materials']} materials, {n['hdri']} skies, {n['models']} models, {n['humans']} human figures"
          + (" (dry run: nothing written)" if args.dry_run else f"; see {root / 'LICENSES.md'}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
