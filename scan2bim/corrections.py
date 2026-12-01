"""User corrections: an append-only operation log replayed on every (re)assembly.

Operations: reclassify, update_geometry, update_properties, delete, approve, add, merge, split,
transform (move dx/dy/dz + rotate about the element centre), set_material, add_level,
roof_edit (raise/lower a roof plane, change its pitch about its eave).
``approve`` stores a full snapshot of the element; after a re-run that regenerated
ids, the approved snapshot is re-inserted and overlapping new detections of the
same category are rejected, so approved work is never silently overwritten.
Every operation is also appended to ``training_feedback.jsonl`` (before/after) for
future model improvement.
"""
from __future__ import annotations

import copy
import json
import time
import uuid
from pathlib import Path

import numpy as np

from .bim.model import BuildingModel, Element, new_id

OPS = {"reclassify", "update_geometry", "update_properties", "delete", "approve", "add", "merge", "split",
       "transform", "set_material", "add_level", "roof_edit"}


def load_ops(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def record(job_dir: Path, op: dict, model: BuildingModel | None = None) -> dict:
    if op.get("op") not in OPS:
        raise ValueError(f"unknown correction op {op.get('op')!r}; expected one of {sorted(OPS)}")
    op = {**op, "id": uuid.uuid4().hex[:12], "time": time.time()}
    path = job_dir / "corrections.json"
    ops = load_ops(path)
    before = None
    if model is not None and op.get("element_id"):
        el = model.get(op["element_id"])
        if el is None and op["op"] not in ("add",):
            raise KeyError(f"element {op['element_id']} not found")
        if el is not None and el.locked and op["op"] not in ("approve",) and not op.get("unlock"):
            raise PermissionError(f"element {el.id} is approved/locked; pass unlock=true to modify it")
        before = el.to_dict() if el else None
        if op["op"] == "approve" and el is not None:
            snap = el.to_dict()
            snap["status"], snap["locked"] = "approved", True
            op["snapshot"] = snap
    ops.append(op)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ops, indent=1))
    tmp.replace(path)
    after = None
    if model is not None:
        _apply(model, op)
        el = model.get(op.get("element_id") or op.get("result_id") or "")
        after = el.to_dict() if el else None
    with open(job_dir / "training_feedback.jsonl", "a") as f:
        f.write(json.dumps({"op": op, "before": before, "after": after}, default=float) + "\n")
    return op


def apply_corrections(model: BuildingModel, path: Path) -> int:
    n = 0
    for op in load_ops(path):
        try:
            _apply(model, op)
            n += 1
        except (KeyError, ValueError):
            # target no longer exists after a re-run (approved snapshots are handled in _apply)
            continue
    return n


def _centroid(el: Element):
    g = el.geometry
    if "start" in g and "end" in g:
        return (np.asarray(g["start"][:2]) + np.asarray(g["end"][:2])) / 2
    if "center" in g:
        return np.asarray(g["center"][:2])
    if "outline" in g:
        return np.asarray(g["outline"]).mean(axis=0)
    if "vertices" in g:
        return np.asarray(g["vertices"])[:, :2].mean(axis=0)
    return None


def _transform(el: Element, dx: float, dy: float, dz: float, ang: float) -> None:
    """Move / rotate an element in plan about its centroid (all geometry kinds)."""
    g = el.geometry
    c = _centroid(el)
    c = np.zeros(2) if c is None else np.asarray(c, float)[:2]
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])

    def p2(p):
        q = R @ (np.asarray(p[:2], float) - c) + c + [dx, dy]
        return [float(q[0]), float(q[1])] + ([float(p[2]) + dz] if len(p) > 2 else [])
    for k in ("start", "end", "center", "position"):
        if g.get(k) is not None:
            g[k] = p2(g[k])
    if g.get("outline"):
        g["outline"] = [p2(p) for p in g["outline"]]
    if g.get("vertices"):
        g["vertices"] = [p2(p) for p in g["vertices"]]
    for k in ("base_z", "z"):
        if g.get(k) is not None:
            g[k] = float(g[k]) + dz
    if g.get("rotation") is not None:
        g["rotation"] = float(g["rotation"]) + ang
    if isinstance(g.get("curve"), dict):
        g["curve"]["center"] = p2(g["curve"]["center"])
        g["curve"]["a0"] += ang
        g["curve"]["a1"] += ang
    if g.get("normal") is not None and g.get("vertices"):
        n = np.asarray(g["normal"], float)
        n[:2] = R @ n[:2]
        g["normal"] = n.tolist()
        g["d"] = -float(n @ np.asarray(g["vertices"][0], float))


def _roof_edit(el: Element, dz: float, pitch_delta_deg: float) -> None:
    """Raise/lower a roof plane, or change its pitch rotating about its eave (lowest corner)."""
    g = el.geometry
    V = np.asarray(g["vertices"], float)
    n = np.asarray(g["normal"], float)
    n /= np.linalg.norm(n)
    V[:, 2] += dz
    slope = np.arccos(np.clip(n[2], -1, 1))
    if pitch_delta_deg and np.linalg.norm(n[:2]) > 1e-6:
        u = n[:2] / np.linalg.norm(n[:2])                 # downhill direction
        p0 = V[np.argmin(V[:, 2])]
        new = np.clip(slope + np.radians(pitch_delta_deg), 0.0, np.radians(80))
        up = -(V[:, :2] - p0[:2]) @ u                     # distance uphill from the eave
        V[:, 2] = p0[2] + up * np.tan(new)
        n = np.r_[np.sin(new) * u, np.cos(new)]
        slope = new
    g["vertices"] = V.round(5).tolist()
    g["normal"] = n.tolist()
    g["d"] = -float(n @ V[0])
    el.properties = {**(el.properties or {}), "slope_deg": round(float(np.degrees(slope)), 2)}


def _apply(model: BuildingModel, op: dict) -> None:
    kind = op["op"]
    fields = set(Element.__dataclass_fields__)
    if kind == "approve":
        snap = op["snapshot"]
        el = model.get(snap["id"])
        new = Element(**{k: v for k, v in snap.items() if k in fields})
        if el is None:
            c = _centroid(new)
            for other in model.elements:
                oc = _centroid(other)
                if other.category == new.category and c is not None and oc is not None and \
                        np.linalg.norm(oc - c) < 0.3 and not other.locked:
                    other.status = "rejected"
                    other.properties = {**(other.properties or {}), "rejected_by": f"approved {new.id}"}
            model.add(new)
        else:
            model.elements[model.elements.index(el)] = new
        return
    if kind == "add":
        data = op["element"]
        el = Element(id=data.get("id") or new_id(data["category"].upper()[:5]),
                     category=data["category"], level_id=data.get("level_id"), geometry=data["geometry"],
                     confidence=1.0, classification_confidence=1.0, status="user_added",
                     name=data.get("name", data["category"].capitalize()),
                     properties=data.get("properties", {}), relations=data.get("relations", {}),
                     source={"method": "user"}, lod=data.get("lod", 300))
        if model.get(el.id) is None:
            model.add(el)
        op["result_id"] = el.id
        return
    if kind == "merge":
        ids = op["element_ids"]
        els = [model.get(i) for i in ids]
        if any(e is None for e in els):
            raise KeyError("merge target missing")
        if any(e.category != "wall" for e in els):
            raise ValueError("only walls can be merged")
        pts = np.array([e.geometry["start"] for e in els] + [e.geometry["end"] for e in els], float)
        d = pts[1] - pts[0] if len(pts) > 1 else np.array([1.0, 0])
        c = pts.mean(axis=0)
        u, s, vt = np.linalg.svd(pts - c)
        axis = vt[0]
        proj = (pts - c) @ axis
        base = copy.deepcopy(els[0])
        base.id = op.get("result_id") or new_id("WALL")
        op["result_id"] = base.id
        base.geometry["start"] = (c + axis * proj.min()).tolist()
        base.geometry["end"] = (c + axis * proj.max()).tolist()
        base.geometry["thickness"] = float(np.mean([e.geometry["thickness"] for e in els]))
        base.geometry["height"] = float(max(e.geometry["height"] for e in els))
        base.geometry["top_profile"] = None
        base.status = "user_modified"
        base.relations = {"openings": [o for e in els for o in (e.relations or {}).get("openings", [])],
                          "merged_from": ids}
        for e in els:
            e.status = "rejected"
        if model.get(base.id) is None:
            model.add(base)
        for oid in base.relations["openings"]:
            o = model.get(oid)
            if o is not None:
                host = model.get(o.geometry["host"])
                a = np.asarray(host.geometry["start"]) if host else np.asarray(base.geometry["start"])
                t = (np.asarray(host.geometry["end"]) - a) if host else axis
                t = t / (np.linalg.norm(t) or 1)
                pos = a + t * o.geometry["offset"]
                o.geometry["offset"] = float((pos - np.asarray(base.geometry["start"])) @
                                             ((np.asarray(base.geometry["end"]) - np.asarray(base.geometry["start"])) /
                                              max(np.linalg.norm(np.asarray(base.geometry["end"]) -
                                                                 np.asarray(base.geometry["start"])), 1e-9)))
                o.geometry["host"] = base.id
                o.relations["host"] = base.id
        return
    if kind == "add_level":
        from .bim.model import Level
        lid = op.get("level_id") or new_id("LEVEL")
        if all(lv.id != lid for lv in model.levels):
            z = float(op["elevation"])
            model.levels.append(Level(id=lid, name=op.get("name") or f"Level {z:.2f}", elevation=z,
                                      height=float(op.get("height", 3.0)), floor_z=z, ceiling_z=None,
                                      confidence=1.0, evidence={"source": "user"}))
            model.levels.sort(key=lambda lv: lv.elevation)
        op["result_id"] = lid
        return
    el = model.get(op["element_id"])
    if el is None:
        raise KeyError(op["element_id"])
    if kind == "transform":
        _transform(el, float(op.get("dx", 0)), float(op.get("dy", 0)), float(op.get("dz", 0)),
                   np.radians(float(op.get("rotate_deg", 0))))
        el.status = "user_modified"
        return
    if kind == "set_material":
        el.material = str(op["material"])
        el.properties = {**(el.properties or {}), "material_class": op.get("material_class", "user"),
                         "material_confidence": 1.0, "material_source": "user"}
        el.status = "user_modified"
        return
    if kind == "roof_edit":
        if el.category != "roof":
            raise ValueError("roof_edit applies to roof planes")
        _roof_edit(el, float(op.get("dz", 0)), float(op.get("pitch_delta_deg", 0)))
        el.status = "user_modified"
        return
    if kind == "reclassify":
        el.category = op["category"]
        el.classification_confidence = 1.0
        el.status = "user_modified"
    elif kind == "update_geometry":
        el.geometry = {**el.geometry, **op["geometry"]}
        el.status = "user_modified"
    elif kind == "update_properties":
        el.properties = {**(el.properties or {}), **op["properties"]}
        if "name" in op:
            el.name = op["name"]
    elif kind == "delete":
        el.status = "rejected"
        for oid in (el.relations or {}).get("openings", []):
            o = model.get(oid)
            if o is not None:
                o.status = "rejected"
    elif kind == "split":
        if el.category != "wall":
            raise ValueError("only walls can be split")
        g = el.geometry
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = np.linalg.norm(b - a)
        at = float(op["at"])
        if not (0.05 < at < L - 0.05):
            raise ValueError("split position must lie inside the wall")
        t = (b - a) / L
        p = a + t * at
        second = copy.deepcopy(el)
        second.id = op.get("result_id") or new_id("WALL")
        op["result_id"] = second.id
        el.geometry["end"] = p.tolist()
        second.geometry["start"] = p.tolist()
        for w in (el, second):
            w.geometry["top_profile"] = None
            w.status = "user_modified"
        keep, move = [], []
        for oid in (el.relations or {}).get("openings", []):
            o = model.get(oid)
            if o is None:
                continue
            if o.geometry["offset"] >= at:
                o.geometry["offset"] -= at
                o.geometry["host"] = second.id
                o.relations["host"] = second.id
                move.append(oid)
            else:
                keep.append(oid)
        el.relations["openings"] = keep
        second.relations = {"openings": move, "split_from": el.id}
        if model.get(second.id) is None:
            model.add(second)
