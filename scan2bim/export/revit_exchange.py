"""Revit exchange package consumed by the Scan2BIM Revit add-in.

``revit/model.revit.json`` is a flattened, Revit-oriented view of the BuildingModel:
levels, and per element the Revit category, the creation method the add-in should
use (Wall.Create, Floor.Create, FootPrintRoof / DirectShape, FamilyInstance ...),
and metric geometry in *original* coordinates (offset applied) so the add-in can
place elements in shared coordinates.  The package zip also carries the IFC as an
alternative import path.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from ..bim.model import BuildingModel

METHOD = {
    "wall": "Wall.Create", "slab": "Floor.Create", "floor": "Floor.Create", "ceiling": "Ceiling.Create",
    "roof": "DirectShape", "door": "FamilyInstance.Door", "window": "FamilyInstance.Window",
    "column": "FamilyInstance.StructuralColumn", "beam": "FamilyInstance.StructuralFraming",
    "stair": "DirectShape", "space": "Room", "furniture": "DirectShape", "equipment": "DirectShape",
    "pipe": "DirectShape", "duct": "DirectShape", "cable_tray": "DirectShape", "unclassified": "DirectShape",
    "railing": "DirectShape", "terrain": "DirectShape", "water": "DirectShape", "vegetation": "DirectShape", "chimney": "DirectShape", "floor_finish": "Floor.Create", "paving": "Floor.Create",
}


# geometry kinds each native creation method can consume; anything else becomes a DirectShape
NATIVE_KINDS = {"Wall.Create": {"wall"}, "Floor.Create": {"polygon"}, "Ceiling.Create": {"polygon"},
                "FamilyInstance.Door": {"opening"}, "FamilyInstance.Window": {"opening"},
                "FamilyInstance.StructuralColumn": {"column"}, "FamilyInstance.StructuralFraming": {"linear"},
                "Room": {"polygon"}}


def creation_method(category: str, kind: str | None) -> str:
    m = METHOD.get(category, "DirectShape")
    return m if m == "DirectShape" or kind in NATIVE_KINDS.get(m, set()) else "DirectShape"


def _shift(geom: dict, off: np.ndarray) -> dict:
    g = json.loads(json.dumps(geom))
    def s2(p):
        return [p[0] + off[0], p[1] + off[1]]
    def s3(p):
        return [p[0] + off[0], p[1] + off[1], p[2] + off[2]]
    for k in ("start", "end"):
        if k in g and g[k] is not None:
            g[k] = s3(g[k]) if len(g[k]) == 3 else s2(g[k])
    if "center" in g:
        g["center"] = s3(g["center"]) if len(g["center"]) == 3 else s2(g["center"])
    if isinstance(g.get("curve"), dict) and "center" in g["curve"]:
        g["curve"]["center"] = s2(g["curve"]["center"])
    if g.get("kind") == "tree":
        return {"kind": "mesh", **tree_mesh(geom, off)}   # already in original coordinates
    if "outline" in g:
        g["outline"] = [s2(p) for p in g["outline"]]
    if "vertices" in g:
        g["vertices"] = [s3(p) for p in g["vertices"]]
    for k in ("z", "base_z"):
        if k in g and g[k] is not None:
            g[k] = g[k] + off[2]
    if "d" in g and "normal" in g:
        n = np.asarray(g["normal"])
        g["d"] = float(g["d"] - n @ off)
    return g


def tree_mesh(g: dict, off) -> dict:
    """Tree as one closed mesh (trunk prism + crown ellipsoid) in original coordinates."""
    x, y = g["position"][0] + off[0], g["position"][1] + off[1]
    z0, h, cb = g["base_z"] + off[2], g["height"], g["crown_base"]
    rxy, rz = max(g["crown_diameter"] / 2, 0.3), max((h - cb) / 2, 0.25)
    cz = z0 + cb + rz
    V, F = [], []
    tr, nt = g.get("trunk_diameter", 0.25) / 2, 8
    for k in range(nt):        # trunk prism
        a = 2 * np.pi * k / nt
        V += [[x + tr * np.cos(a), y + tr * np.sin(a), z0], [x + tr * np.cos(a), y + tr * np.sin(a), z0 + cb]]
    for k in range(nt):
        a, b, c, d = 2 * k, 2 * k + 1, 2 * ((k + 1) % nt), 2 * ((k + 1) % nt) + 1
        F += [[a, c, b], [b, c, d]]
    nu, nv = 12, 7
    top = len(V)
    V.append([x, y, cz + rz])
    for i in range(1, nv):
        th = np.pi * i / nv
        for j in range(nu):
            ph = 2 * np.pi * j / nu
            V.append([x + rxy * np.sin(th) * np.cos(ph), y + rxy * np.sin(th) * np.sin(ph), cz + rz * np.cos(th)])
    bot = len(V)
    V.append([x, y, cz - rz])
    ring = lambda i, j: top + 1 + i * nu + (j % nu)
    for j in range(nu):
        F.append([top, ring(0, j), ring(0, j + 1)])
        F.append([ring(nv - 2, j), bot, ring(nv - 2, j + 1)])
    for i in range(nv - 2):
        for j in range(nu):
            F += [[ring(i, j), ring(i + 1, j), ring(i, j + 1)], [ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)]]
    return {"vertices": [[float(v) for v in p] for p in V], "faces": F}


def write_revit_package(model: BuildingModel, job_dir: Path, export_unclassified: bool = False) -> dict:
    out = job_dir / "revit"
    out.mkdir(exist_ok=True)
    off = np.asarray(model.offset, float)
    levels = [{"id": lv.id, "name": lv.name, "elevation": lv.elevation + off[2], "height": lv.height}
              for lv in model.levels]
    elems = []
    for e in model.elements:
        if e.status == "rejected" or e.category not in METHOD:
            continue
        if e.category == "unclassified" and not export_unclassified:
            continue
        elems.append({"id": e.id, "category": e.category, "revit_category": e.revit_category,
                      "method": creation_method(e.category, e.geometry.get("kind")),
                      "level_id": e.level_id, "name": e.name,
                      "status": e.status, "confidence": e.confidence,
                      "classification_confidence": e.classification_confidence,
                      "material": e.material, "geometry": _shift(e.geometry, off),
                      "properties": {k: v for k, v in (e.properties or {}).items()
                                     if isinstance(v, (str, int, float, bool)) or v is None},
                      "relations": e.relations, "quality": {k: v for k, v in (e.quality or {}).items()
                                                            if isinstance(v, (int, float, bool, str))}})
    payload = {"schema": "scan2bim.revit/1", "units": "metre", "project_name": model.project_name,
               "building_name": model.building_name, "crs_epsg": model.crs_epsg, "offset": model.offset,
               "levels": levels, "elements": elems,
               "creation_order": ["level", "terrain", "water", "paving", "wall", "slab", "floor", "floor_finish", "ceiling", "roof", "column", "beam",
                                  "door", "window", "stair", "space", "furniture", "equipment", "pipe",
                                  "duct", "cable_tray", "railing", "unclassified"]}
    data = json.dumps(payload, indent=1, default=float).encode()
    (out / "model.revit.json").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    manifest = {"schema": payload["schema"], "sha256": digest, "elements": len(elems), "levels": len(levels)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    zpath = job_dir / "revit_package.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "model.revit.json", "model.revit.json")
        z.write(out / "manifest.json", "manifest.json")
        if (job_dir / "model.ifc").exists():
            z.write(job_dir / "model.ifc", "model.ifc")
    return {**manifest, "package": str(zpath), "package_bytes": zpath.stat().st_size}
