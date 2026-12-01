"""Binary assets for the web 3D viewer.

points_overview.bin : float32 xyz (relative to ``center``) + uint8 rgb + uint8 class, interleaved 16 B/pt
elements.bin        : float32 positions (relative to ``center``) followed by uint32 indices
elements.json       : per element {id, category, status, confidence, v0, vn, i0, in}
Element meshes are tessellated from the exported IFC, so the viewer shows exactly
the geometry that is downloaded.  Region detail clouds are served on demand by the API.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bim.model import BuildingModel
from .store.pointstore import PointStore

POINT_REC = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("c", "u1")])
MAX_OVERVIEW = 4_000_000


def encode_points(pts: np.ndarray, center: np.ndarray, cls: np.ndarray | None = None) -> bytes:
    rec = np.empty(len(pts), POINT_REC)
    rec["x"] = pts["x"] - center[0]
    rec["y"] = pts["y"] - center[1]
    rec["z"] = pts["z"] - center[2]
    rec["r"], rec["g"], rec["b"] = pts["r"], pts["g"], pts["b"]
    rec["c"] = cls if cls is not None else 255
    return rec.tobytes()


def viewer_center(store: PointStore) -> np.ndarray:
    lo, hi = np.asarray(store.index["bounds_min"]), np.asarray(store.index["bounds_max"])
    return np.round((lo + hi) / 2, 3)


def region_points(store: PointStore, lo, hi, max_points: int = 2_500_000, voxel: float = 0.02) -> bytes:
    center = viewer_center(store)
    pts = store.query_box(np.r_[lo[:2], -1e9], np.r_[hi[:2], 1e9], voxel=voxel)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    return encode_points(pts, center)


def build_viewer_assets(store: PointStore, model: BuildingModel, out: Path, progress=lambda f, m: None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    center = viewer_center(store)
    lod_points = store.index["lod_points"]
    voxel = 0.05 if lod_points["50"] <= MAX_OVERVIEW else 0.10
    parts, classes = [], []
    for i, leaf in enumerate(store.leaves):
        pts, _ = store.read_lod(voxel, leaf["key"])
        cls = None
        if voxel == 0.05:
            cp = store.root / "classes" / "50" / f"{leaf['key']}.npy"
            if cp.exists():
                cls = np.load(cp)
        parts.append(pts)
        classes.append(cls if cls is not None else np.full(len(pts), 255, np.uint8))
        if i % 50 == 0:
            progress(0.5 * i / len(store.leaves), "overview point cloud")
    pts = np.concatenate(parts)
    cls = np.concatenate(classes)
    if len(pts) > MAX_OVERVIEW:
        sel = np.random.default_rng(0).choice(len(pts), MAX_OVERVIEW, replace=False)
        pts, cls = pts[sel], cls[sel]
    (out / "points_overview.bin").write_bytes(encode_points(pts, center, cls))
    lo, hi = np.asarray(store.index["bounds_min"]), np.asarray(store.index["bounds_max"])
    meta = {"center": center.tolist(), "offset": store.index["offset"], "count": int(len(pts)),
            "stride": POINT_REC.itemsize, "voxel": voxel, "bounds_min": (lo - center).tolist(),
            "bounds_max": (hi - center).tolist(),
            "class_names": ["unknown", "ground", "vegetation", "vertical", "upward", "downward", "sloped", "clutter"]}
    progress(0.55, "tessellating BIM elements")
    meta["elements"] = _element_meshes(model, out, center)
    (out / "viewer.json").write_text(json.dumps(meta, indent=1))
    progress(1.0, "viewer assets ready")
    return {"overview_points": meta["count"], "elements": meta["elements"]}


def _element_meshes(model: BuildingModel, out: Path, center: np.ndarray) -> int:
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.util.element

    ifc_path = out.parent / "model.ifc"
    if not ifc_path.exists():
        return 0
    f = ifcopenshell.open(str(ifc_path))
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    off = np.asarray(model.offset, float)
    by_id = {e.id: e for e in model.elements}
    verts, faces, index = [], [], []
    v0 = i0 = 0
    products = [p for p in f.by_type("IfcProduct") if p.Representation is not None
                and not p.is_a("IfcOpeningElement")]
    it = ifcopenshell.geom.iterator(s, f, include=products)
    georef = bool(f.by_type("IfcMapConversion"))
    if it.initialize():
        while True:
            sh = it.get()
            p = f.by_id(sh.id)
            ps = ifcopenshell.util.element.get_pset(p, "Scan2BIM_Reconstruction") or {}
            eid = ps.get("Scan2BIM_Id")
            el = by_id.get(eid)
            v = np.asarray(sh.geometry.verts, float).reshape(-1, 3)
            fa = np.asarray(sh.geometry.faces, np.uint32).reshape(-1, 3)
            if len(v) and len(fa):
                local = v if georef else v - off
                verts.append((local - center).astype(np.float32))
                faces.append(fa + v0)
                index.append({"id": eid or p.GlobalId, "ifc_class": p.is_a(), "guid": p.GlobalId,
                              "category": el.category if el else p.is_a(), "status": el.status if el else "",
                              "confidence": el.confidence if el else None, "level": el.level_id if el else None,
                              "v0": v0, "vn": len(v), "i0": i0, "in": int(fa.size)})
                v0 += len(v)
                i0 += int(fa.size)
            if not it.next():
                break
    V = np.concatenate(verts) if verts else np.zeros((0, 3), np.float32)
    F = np.concatenate(faces).ravel() if faces else np.zeros(0, np.uint32)
    with open(out / "elements.bin", "wb") as fh:
        fh.write(V.astype("<f4").tobytes())
        fh.write(F.astype("<u4").tobytes())
    (out / "elements.json").write_text(json.dumps({"vertex_count": int(len(V)), "index_count": int(len(F)),
                                                   "items": index}))
    return len(index)
