"""BIM relationship graph: build, derive and validate element relationships before export.

Graph (nodes = elements + buildings + storeys; edges typed):
  building -contains-> storey -contains-> space / slab / wall ...
  space -bounded_by-> wall          (from room segmentation)
  wall -hosts-> door / window       (opening voids the wall, filled by the door/window)
  space -contains-> furniture/equipment (derived: object centre inside the room outline)
  column -supports-> beam           (derived: beam end over a column top)
  wall / column -supports-> roof    (derived: wall top attached to roof planes; post under roof)
Validation reports dangling references, openings without a host, inconsistent host links,
duplicate walls, rooms without bounding walls.  Derived relations are written back to the
elements (``relations``) so the IFC / Revit exports carry them.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

from .model import BuildingModel


def relationship_graph(model: BuildingModel) -> dict:
    els = [e for e in model.elements if e.status != "rejected"]
    by_id = {e.id: e for e in els}
    edges: list[tuple[str, str, str]] = []
    issues: list[dict] = []
    level_ids = {lv.id for lv in model.levels}

    def b_of(e):
        return (e.properties or {}).get("building") or "SITE"

    # containment
    for e in els:
        if e.level_id and e.level_id not in level_ids:
            issues.append({"element": e.id, "issue": "level does not exist", "level": e.level_id})
        edges.append((f"storey:{b_of(e)}:{e.level_id}", "contains", e.id))
    for key in {(b_of(e), e.level_id) for e in els}:
        edges.append((f"building:{key[0]}", "contains", f"storey:{key[0]}:{key[1]}"))
    # hosting
    for e in els:
        if e.category in ("door", "window"):
            host = (e.geometry or {}).get("host")
            w = by_id.get(host)
            if w is None or w.category != "wall":
                issues.append({"element": e.id, "issue": "opening without a valid host wall", "host": host})
                continue
            if e.id not in ((w.relations or {}).get("openings") or []):
                (w.relations or {}).setdefault("openings", []).append(e.id)
            edges.append((w.id, "hosts", e.id))
            g, hg = e.geometry, w.geometry
            L = float(np.linalg.norm(np.subtract(hg["end"], hg["start"])))
            if g["offset"] < -0.05 or g["offset"] + g["width"] > L + 0.05:
                issues.append({"element": e.id, "issue": "opening extends beyond its host wall",
                               "offset": round(g["offset"], 3), "width": round(g["width"], 3), "wall_length": round(L, 3)})
    # rooms
    spaces = [e for e in els if e.category == "space"]
    for sp in spaces:
        bound = (sp.relations or {}).get("bounded_by") or []
        missing = [w for w in bound if w not in by_id]
        if missing:
            issues.append({"element": sp.id, "issue": "room references missing walls", "walls": missing[:5]})
        if not bound:
            issues.append({"element": sp.id, "issue": "room without bounding walls"})
        for w in bound:
            if w in by_id:
                edges.append((sp.id, "bounded_by", w))
    # furniture / equipment in rooms
    room_polys = defaultdict(list)
    for sp in spaces:
        try:
            room_polys[sp.level_id].append((sp, Polygon(sp.geometry["outline"]).buffer(0)))
        except Exception:  # noqa: BLE001
            continue
    in_room = 0
    for e in els:
        if e.category not in ("furniture", "equipment", "unclassified") or (e.geometry or {}).get("kind") != "box":
            continue
        c = e.geometry["center"]
        for sp, poly in room_polys.get(e.level_id, []):
            if contains_xy(poly, c[0], c[1]):
                e.relations = {**(e.relations or {}), "room": sp.id}
                sp.relations = {**(sp.relations or {}),
                                "contains": sorted(set((sp.relations or {}).get("contains", [])) | {e.id})}
                edges.append((sp.id, "contains", e.id))
                in_room += 1
                break
    # structure: column supports beam
    cols = [e for e in els if e.category == "column" and (e.geometry or {}).get("kind") == "column"]
    for bm in (e for e in els if e.category == "beam" and (e.geometry or {}).get("kind") == "linear"):
        g = bm.geometry
        for end in (g["start"], g["end"]):
            for c in cols:
                cg = c.geometry
                top = cg["base_z"] + cg["height"]
                if np.hypot(end[0] - cg["center"][0], end[1] - cg["center"][1]) < 0.4 and abs(end[2] - top) < 0.5:
                    edges.append((c.id, "supports", bm.id))
                    bm.relations = {**(bm.relations or {}),
                                    "supported_by": sorted(set((bm.relations or {}).get("supported_by", [])) | {c.id})}
    # roof support: walls attached to roofs and porch posts carry the roof of their building
    roofs_by_b = defaultdict(list)
    for e in els:
        if e.category == "roof":
            roofs_by_b[b_of(e)].append(e.id)
    for e in els:
        if roofs_by_b.get(b_of(e)) and ((e.category == "wall" and (e.geometry or {}).get("top_source") == "roof planes")
                                        or (e.category == "column" and (e.properties or {}).get("carries"))):
            for r in roofs_by_b[b_of(e)]:
                edges.append((e.id, "supports", r))
            e.relations = {**(e.relations or {}), "supports_roof_of": b_of(e)}
    # duplicate walls (same centreline within 2 cm)
    seen = {}
    for e in els:
        if e.category != "wall":
            continue
        g = e.geometry
        a, b = tuple(np.round(g["start"], 2)), tuple(np.round(g["end"], 2))
        key = (min(a, b), max(a, b), round(g["base_z"], 1))
        if key in seen:
            issues.append({"element": e.id, "issue": "duplicate wall", "duplicate_of": seen[key]})
        else:
            seen[key] = e.id
    kinds = defaultdict(int)
    for _, k, _ in edges:
        kinds[k] += 1
    summary = {"nodes": len(els), "edges": len(edges), "edges_by_type": dict(kinds),
               "objects_in_rooms": in_room, "issues": len(issues),
               "issues_by_type": {k: sum(1 for i in issues if i["issue"] == k) for k in {i["issue"] for i in issues}}}
    return {"summary": summary, "issues": issues, "edges": edges}
