"""Point-cloud-to-BIM validation against the original-resolution scan.

Every element is decomposed into analytic planar faces (origin, axes, 2-D extent).
For each element we compute on original-resolution points (never a working LOD):
  * point->surface distances of the scan points that belong to the element
    (mean, median, p95, rms, max = one-sided Hausdorff scan->model)
  * surface->point distances of a regular sample of the element surfaces
    (coverage = observed fraction within tolerance, one-sided Hausdorff model->scan)
  * Chamfer distance = mean(p->s) + mean(s->p)
Consistency checks run on the model alone (thickness outliers, opening alignment,
overlaps, roof intersections).  A global point-to-plane ICP between model surface
samples and the scan reports any residual misregistration of the whole model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from ..bim.model import BuildingModel, Element
from ..store.pointstore import PointStore


@dataclass
class Face:
    origin: np.ndarray   # (3,)
    u: np.ndarray        # unit in-plane axis
    v: np.ndarray        # unit in-plane axis
    poly: np.ndarray     # (k,2) extent in (u,v) coordinates
    observable: bool = True

    @property
    def normal(self):
        return np.cross(self.u, self.v)


def _rect(origin, u, v, w, h, observable=True):
    return Face(np.asarray(origin, float), np.asarray(u, float), np.asarray(v, float),
                np.array([[0, 0], [w, 0], [w, h], [0, h]], float), observable)


def element_faces(el: Element, model: BuildingModel) -> list[Face]:
    g = el.geometry
    k = g.get("kind")
    ez = np.array([0, 0, 1.0])
    if k == "wall" and g.get("curve"):
        # curved wall: its two faces as 2-degree chord facets (sagitta <= r * 1.5e-4)
        from ..reconstruct.curved import arc_points
        cv, th, h = g["curve"], g["thickness"], g["height"]
        obs = (el.properties or {}).get("observed_faces")
        faces = []
        for off in (th / 2, -th / 2):
            seen = obs is None or any(abs(o - off) < max(0.03, th / 4) for o in obs)
            P = arc_points(cv, cv["radius"] + off)
            for p, q in zip(P[:-1], P[1:]):
                L = float(np.linalg.norm(q - p))
                if L < 1e-6:
                    continue
                faces.append(Face(np.r_[p, g["base_z"]], np.r_[(q - p) / L, 0.0], ez,
                                  np.array([[0, 0], [L, 0], [L, h], [0, h]]), seen))
        return faces
    if k == "wall":
        a, b = np.r_[g["start"], 0.0], np.r_[g["end"], 0.0]
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            return []
        t = (b - a) / L
        n = np.cross(ez, t)
        base = np.r_[a[:2], g["base_z"]]
        h = g["height"]
        prof = g.get("top_profile")
        poly = np.array([[0, 0], [L, 0]] + ([[s, z] for s, z in reversed(prof)] if prof else [[L, h], [0, h]]))
        th = g["thickness"]
        obs = (el.properties or {}).get("observed_faces")
        def seen(off):
            return obs is None or any(abs(o - off) < max(0.03, th / 4) for o in obs)
        return [Face(base + n * th / 2, t, ez, poly, seen(th / 2)), Face(base - n * th / 2, t, ez, poly, seen(-th / 2))]
    if k == "opening":
        return []
    if k == "polygon":
        outline = np.asarray(g["outline"], float)
        z = g["z"]
        if el.category == "space":
            return []
        z_face = z if el.category in ("slab", "floor", "ceiling", "floor_finish") else z
        return [Face(np.array([0, 0, z_face]), np.array([1, 0, 0.0]), np.array([0, 1, 0.0]), outline)]
    if k == "plane_polygon":
        V = np.asarray(g["vertices"], float)
        n = np.asarray(g["normal"], float)
        n /= np.linalg.norm(n)
        u = V[1] - V[0]
        u -= n * (u @ n)
        u /= np.linalg.norm(u) or 1
        v = np.cross(n, u)
        return [Face(V[0], u, v, np.array([[(p - V[0]) @ u, (p - V[0]) @ v] for p in V]))]
    if k == "column":
        c = np.r_[g["center"], g["base_z"]]
        r = g.get("rotation", 0.0)
        if g.get("profile") == "circle" and g.get("diameter"):
            return []  # handled by cylinder distance
        ux = np.array([np.cos(r), np.sin(r), 0])
        uy = np.cross(ez, ux)
        wd, dp, h = g["width"], g["depth"], g["height"]
        faces = []
        for sgn, ax, other, ext in ((1, uy, ux, wd), (-1, uy, ux, wd), (1, ux, uy, dp), (-1, ux, uy, dp)):
            half = (dp if ax is uy else wd) / 2
            o = c + sgn * ax * half - other * ext / 2
            faces.append(_rect(o, other, ez, ext, h))
        return faces
    if k == "box":
        cx, cy, cz = g["center"]
        sx, sy, sz = g["size"]
        r = g.get("rotation", 0.0)
        ux = np.array([np.cos(r), np.sin(r), 0])
        uy = np.cross(ez, ux)
        c0 = np.array([cx, cy, cz - sz / 2])
        faces = [Face(c0 + ez * sz - ux * sx / 2 - uy * sy / 2, ux, uy, np.array([[0, 0], [sx, 0], [sx, sy], [0, sy]]))]
        for sgn in (1, -1):
            faces.append(_rect(c0 + sgn * uy * sy / 2 - ux * sx / 2, ux, ez, sx, sz))
            faces.append(_rect(c0 + sgn * ux * sx / 2 - uy * sy / 2, uy, ez, sy, sz))
        return faces
    if k == "linear":
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-6 or g.get("profile") == "circle":
            return []
        d = (b - a) / L
        side = np.cross(ez, d)
        side = side / (np.linalg.norm(side) or 1)
        up = np.cross(d, side)
        wd, ht = g.get("width") or 0.2, g.get("height") or 0.3
        return [_rect(a - side * wd / 2 - up * ht / 2, d, side, L, wd),                  # bottom
                _rect(a + side * wd / 2 - up * ht / 2, d, up, L, ht),
                _rect(a - side * wd / 2 - up * ht / 2, d, up, L, ht)]
    if k == "stair":
        return []
    return []


def _openings_uv(el: Element, model: BuildingModel) -> list:
    out = []
    for oid in (el.relations or {}).get("openings", []):
        o = model.get(oid)
        if o is not None and o.status != "rejected":
            g = o.geometry
            out.append((g["offset"], g["offset"] + g["width"], g["sill"], g["sill"] + g["height"]))
    return out


def point_face_distance(pts: np.ndarray, f: Face):
    rel = pts - f.origin
    pu, pv = rel @ f.u, rel @ f.v
    dn = rel @ f.normal
    inside = MplPath(f.poly).contains_points(np.column_stack((pu, pv)))
    return dn, inside


def sample_face(f: Face, spacing: float, holes=None) -> np.ndarray:
    lo, hi = f.poly.min(axis=0), f.poly.max(axis=0)
    gu = np.arange(lo[0] + spacing / 2, hi[0], spacing)
    gv = np.arange(lo[1] + spacing / 2, hi[1], spacing)
    if len(gu) == 0 or len(gv) == 0:
        return np.zeros((0, 3))
    U, V = np.meshgrid(gu, gv)
    uv = np.column_stack((U.ravel(), V.ravel()))
    uv = uv[MplPath(f.poly).contains_points(uv)]
    for (s0, s1, z0, z1) in holes or []:
        uv = uv[~((uv[:, 0] > s0) & (uv[:, 0] < s1) & (uv[:, 1] > z0) & (uv[:, 1] < z1))]
    return f.origin + np.outer(uv[:, 0], f.u) + np.outer(uv[:, 1], f.v)


def element_bbox(faces: list[Face], margin: float):
    pts = np.vstack([f.origin + np.outer(f.poly[:, 0], f.u) + np.outer(f.poly[:, 1], f.v) for f in faces])
    return pts.min(axis=0) - margin, pts.max(axis=0) + margin


def element_distances(el: Element, model: BuildingModel, pts: np.ndarray,
                      normals: np.ndarray | None = None) -> np.ndarray:
    """Unsigned distance of each point to the element's faces (inf where not associable).

    When the scan carries per-point normals a point is only associable with a face whose
    normal is (anti)parallel to its own (|cos| > 0.85), so clutter in front of a wall
    (frames, skirting, furniture edges) is not counted as wall deviation.
    """
    faces = element_faces(el, model)
    best = np.full(len(pts), np.inf)
    use_n = normals is not None and len(normals) and np.mean(np.linalg.norm(normals, axis=1) > 0.5) > 0.9
    for f in faces:
        dn, inside = point_face_distance(pts, f)
        ok = inside
        if use_n:
            ok = ok & (np.abs(normals @ f.normal) > 0.85)
        best = np.minimum(best, np.where(ok, np.abs(dn), np.inf))
    return best


def validate_element(el: Element, model: BuildingModel, pts: np.ndarray, tol: float,
                     assoc: float = 0.08, spacing: float = 0.05, max_points: int = 400_000,
                     rng=None, normals: np.ndarray | None = None,
                     dist: np.ndarray | None = None, owned: np.ndarray | None = None) -> dict:
    """Deviation metrics of one element against original-resolution points ``pts``.

    ``dist``/``owned`` come from the exclusive association pass of ``validate_model``:
    a scan point counts only for the element surface it is closest to, so e.g. the
    foot of a wall is not also scored as slab deviation.
    """
    rng = rng or np.random.default_rng(0)
    faces = element_faces(el, model)
    if el.geometry.get("kind") == "column" and el.geometry.get("profile") == "circle":
        return _validate_cylinder(el, pts, tol, assoc)
    if not faces or len(pts) == 0:
        return {"evaluated": False, "reason": "no analytic surface" if not faces else "no scan points"}
    if dist is None:
        dist = element_distances(el, model, pts, normals)
    if owned is None:
        owned = np.ones(len(pts), bool)
    if len(pts) > max_points:
        sel = rng.choice(len(pts), max_points, replace=False)
        pts, dist, owned = pts[sel], dist[sel], owned[sel]
    near = (dist <= assoc) & owned
    holes = _openings_uv(el, model) if el.category == "wall" else None
    samples = np.vstack([sample_face(f, spacing, holes) for f in faces if f.observable] or [np.zeros((0, 3))])
    res = {"evaluated": True, "scan_points_used": int(len(pts)), "associated_points": int(near.sum()),
           "shared_points_excluded": int(((dist <= assoc) & ~owned).sum()),
           "surface_samples": int(len(samples)), "normal_filtered": normals is not None, "association_m": assoc}
    if near.sum() >= 5:
        d = dist[near]
        res.update({"p2s_mean": float(d.mean()), "p2s_median": float(np.median(d)),
                    "p2s_p95": float(np.percentile(d, 95)), "p2s_rms": float(np.sqrt(np.mean(d ** 2))),
                    "hausdorff_scan_to_model": float(d.max())})
    if len(samples):
        tree = cKDTree(pts)
        ds, _ = tree.query(samples, k=1, distance_upper_bound=1.0)
        finite = np.isfinite(ds)
        cov_tol = max(tol * 2, 0.03)
        res.update({"coverage": float(np.mean(ds <= cov_tol)), "coverage_tolerance": cov_tol,
                    "s2p_mean": float(np.mean(np.where(finite, ds, 1.0))),
                    "hausdorff_model_to_scan": float(np.max(np.where(finite, ds, 1.0))),
                    "missing_area_m2": float(np.mean(ds > cov_tol) * len(samples) * spacing * spacing)})
        if "p2s_mean" in res:
            res["chamfer"] = res["p2s_mean"] + res["s2p_mean"]
    res["within_tolerance"] = bool(res.get("p2s_p95", np.inf) <= tol * 2.5) if "p2s_p95" in res else None
    return res


def _validate_cylinder(el, pts, tol, assoc):
    g = el.geometry
    c = np.asarray(g["center"], float)
    r = g["diameter"] / 2
    z0, z1 = g["base_z"], g["base_z"] + g["height"]
    m = (pts[:, 2] >= z0) & (pts[:, 2] <= z1)
    d = np.abs(np.linalg.norm(pts[m, :2] - c, axis=1) - r)
    d = d[d <= assoc]
    if len(d) < 5:
        return {"evaluated": False, "reason": "no scan points"}
    return {"evaluated": True, "associated_points": int(len(d)), "p2s_mean": float(d.mean()),
            "p2s_median": float(np.median(d)), "p2s_p95": float(np.percentile(d, 95)),
            "p2s_rms": float(np.sqrt(np.mean(d ** 2))), "hausdorff_scan_to_model": float(d.max()),
            "within_tolerance": bool(np.percentile(d, 95) <= tol * 2.5)}


# ----------------------------------------------------------------- consistency

def consistency_checks(model: BuildingModel) -> list[dict]:
    issues = []
    walls = model.by_category("wall")
    by_b: dict = {}
    for w in walls:
        by_b.setdefault((w.properties or {}).get("building"), []).append(w)
    for b, ws in by_b.items():
        th = np.array([w.geometry["thickness"] for w in ws if (w.properties or {}).get("thickness_source") == "measured"])
        if len(th) >= 4:
            med = np.median(th)
            mad = np.median(np.abs(th - med)) * 1.4826 + 0.005
            for w in ws:
                t = w.geometry["thickness"]
                if (w.properties or {}).get("thickness_source") == "measured" and abs(t - med) > 4 * mad and abs(t - med) > 0.04:
                    issues.append({"type": "wall_thickness_outlier", "element": w.id, "building": b,
                                   "thickness": t, "building_median": float(med)})
        # overlaps between wall bodies (excluding the junction zones at the ends)
        polys = []
        for w in ws:
            g = w.geometry
            a, bb = np.asarray(g["start"]), np.asarray(g["end"])
            L = np.linalg.norm(bb - a)
            if L < 0.2:
                continue
            t = (bb - a) / L
            n = np.array([-t[1], t[0]]) * g["thickness"] / 2
            shrink = t * min(g["thickness"] + 0.05, L / 3)
            polys.append((w.id, Polygon([a + shrink + n, bb - shrink + n, bb - shrink - n, a + shrink - n])))
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                inter = polys[i][1].intersection(polys[j][1]).area
                if inter > 0.02:
                    issues.append({"type": "element_overlap", "elements": [polys[i][0], polys[j][0]],
                                   "area_m2": float(inter)})
    for o in model.elements:
        if o.category not in ("door", "window") or o.status == "rejected":
            continue
        host = model.get(o.geometry.get("host"))
        if host is None:
            issues.append({"type": "opening_without_host", "element": o.id})
            continue
        g, hg = o.geometry, host.geometry
        L = float(np.linalg.norm(np.asarray(hg["end"]) - np.asarray(hg["start"])))
        if g["offset"] < -0.01 or g["offset"] + g["width"] > L + 0.01 or g["sill"] + g["height"] > hg["height"] + 0.05:
            issues.append({"type": "opening_outside_host", "element": o.id, "host": host.id})
    roofs = model.by_category("roof")
    for r in roofs:
        for e in (r.properties or {}).get("edges", []):
            if e.get("kind") == "valley":
                issues.append({"type": "roof_valley", "element": r.id, "note": "concave plane intersection; verify"})
    for e in model.elements:
        q = e.quality or {}
        if q.get("coverage") is not None and q["coverage"] < 0.3 and e.category in ("wall", "slab", "ceiling", "roof"):
            issues.append({"type": "missing_geometry", "element": e.id, "coverage": q["coverage"],
                           "missing_area_m2": q.get("missing_area_m2")})
    return issues


# ----------------------------------------------------------------- global ICP

def global_alignment(model: BuildingModel, store: PointStore, voxel: float = 0.05, max_samples: int = 300_000) -> dict:
    import open3d as o3d

    samples = []
    for el in model.elements:
        if el.category in ("wall", "slab", "ceiling") and el.status != "rejected":
            if (el.properties or {}).get("thickness_source", "").startswith("assumed"):
                continue
            for f in element_faces(el, model):
                if f.observable:
                    samples.append(sample_face(f, 0.1))
    if not samples:
        return {"evaluated": False}
    S = np.vstack(samples)
    if len(S) > max_samples:
        S = S[np.random.default_rng(1).choice(len(S), max_samples, replace=False)]
    lo, hi = S.min(axis=0) - 0.5, S.max(axis=0) + 0.5
    P = store.xyz(store.query_box(lo, hi, voxel=voxel))
    if len(P) > 3 * max_samples:
        P = P[np.random.default_rng(2).choice(len(P), 3 * max_samples, replace=False)]
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(S))
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.2, max_nn=30))
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, 0.05, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane())
    T = reg.transformation
    ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    return {"evaluated": True, "fitness": float(reg.fitness), "inlier_rmse": float(reg.inlier_rmse),
            "residual_translation_m": float(np.linalg.norm(T[:3, 3])), "residual_rotation_deg": ang,
            "model_samples": int(len(S)), "scan_points": int(len(P))}


# ----------------------------------------------------------------- driver

def validate_model(model: BuildingModel, store: PointStore, tol: float, progress=lambda f, m: None) -> dict:
    """Validate all elements, grouping them spatially so each scan region is read once."""
    regions = {}
    for el in model.elements:
        b = (el.properties or {}).get("building") or "site"
        regions.setdefault(b, []).append(el)
    done = 0
    total = len(model.elements) or 1
    for rid, els in regions.items():
        face_sets = [(el, element_faces(el, model)) for el in els]
        boxes = [element_bbox(fs, 0.12) for _, fs in face_sets if fs]
        if not boxes:
            done += len(els)
            continue
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        raw = store.query_box(lo, hi, voxel=None)  # original resolution
        P = store.xyz(raw)
        N = store.file_normals(raw)
        has_n = len(N) and np.mean(np.linalg.norm(N, axis=1) > 0.5) > 0.9
        tree_idx = np.argsort(P[:, 0])
        Px = P[tree_idx, 0]
        owner_best = np.full(len(P), np.inf)
        pending = []
        # pass 1: distances of every element; each point remembers its closest surface
        for el, fs in face_sets:
            if el.category == "space":
                done += 1
                continue
            circ = el.geometry.get("kind") == "column" and el.geometry.get("profile") == "circle"
            if not fs and not circ:
                el.quality = {"evaluated": False, "reason": "no analytic surface"}
                done += 1
                continue
            if fs:
                blo, bhi = element_bbox(fs, 0.12)
            else:
                g = el.geometry
                blo = np.array([g["center"][0] - 1, g["center"][1] - 1, g["base_z"]])
                bhi = np.array([g["center"][0] + 1, g["center"][1] + 1, g["base_z"] + g["height"]])
            a_, b_ = np.searchsorted(Px, blo[0]), np.searchsorted(Px, bhi[0])
            sel = tree_idx[a_:b_]
            m = np.all((P[sel] >= blo) & (P[sel] <= bhi), axis=1)
            idx = sel[m]
            d = None
            if fs:
                d = element_distances(el, model, P[idx], N[idx] if has_n else None)
                np.minimum.at(owner_best, idx, d)
            pending.append((el, idx, d))
        # pass 2: metrics on the points each element owns
        for el, idx, d in pending:
            owned = None if d is None else d <= owner_best[idx] + 1e-9
            el.quality = validate_element(el, model, P[idx], tol, normals=N[idx] if has_n else None,
                                          dist=d, owned=owned)
            q = el.quality
            if q.get("evaluated"):
                flags = []
                if q.get("within_tolerance") is False:
                    flags.append("deviation_above_tolerance")
                if q.get("coverage") is not None and q["coverage"] < 0.3:
                    flags.append("low_coverage")
                if flags and not el.locked and el.status == "detected":
                    el.status = "uncertain"
                q["flags"] = flags
            done += 1
        progress(done / total, f"validated {done}/{total} elements")
    return summarize(model, tol)


def summarize(model: BuildingModel, tol: float) -> dict:
    cats = {}
    all_d = []
    for el in model.elements:
        c = cats.setdefault(el.category, {"count": 0, "uncertain": 0, "evaluated": 0, "within_tolerance": 0,
                                          "p2s_mean": [], "p2s_p95": [], "coverage": [], "confidence": []})
        c["count"] += 1
        c["uncertain"] += el.status == "uncertain"
        c["confidence"].append(el.confidence)
        q = el.quality or {}
        if q.get("evaluated") and "p2s_mean" in q:
            c["evaluated"] += 1
            c["within_tolerance"] += bool(q.get("within_tolerance"))
            c["p2s_mean"].append(q["p2s_mean"])
            c["p2s_p95"].append(q["p2s_p95"])
            all_d.append((q["p2s_mean"], q["p2s_median"], q["p2s_p95"], q.get("associated_points", 0)))
            if q.get("coverage") is not None:
                c["coverage"].append(q["coverage"])
    out = {}
    for k, c in cats.items():
        out[k] = {"count": c["count"], "uncertain": c["uncertain"], "evaluated": c["evaluated"],
                  "within_tolerance": c["within_tolerance"],
                  "mean_deviation_m": float(np.mean(c["p2s_mean"])) if c["p2s_mean"] else None,
                  "median_of_p95_m": float(np.median(c["p2s_p95"])) if c["p2s_p95"] else None,
                  "mean_coverage": float(np.mean(c["coverage"])) if c["coverage"] else None,
                  "mean_confidence": float(np.mean(c["confidence"])) if c["confidence"] else None}
    overall = {}
    if all_d:
        a = np.array(all_d)
        w = a[:, 3] / max(a[:, 3].sum(), 1)
        overall = {"weighted_mean_deviation_m": float((a[:, 0] * w).sum()),
                   "weighted_median_deviation_m": float((a[:, 1] * w).sum()),
                   "weighted_p95_deviation_m": float((a[:, 2] * w).sum()),
                   "elements_evaluated": int(len(a))}
    return {"tolerance_m": tol, "by_category": out, "overall": overall}


def roof_floor_checks(model: BuildingModel, store: PointStore | None = None, sample: int = 300_000) -> dict:
    """Geometry checks of the roof and floor deliverables (before IFC export).

    Roofs, per building: invalid / self-intersecting outlines, fragments (< 1 m2), plan
    overlap between roof planes of one building (double layers), connected roof parts,
    elevation range.  Site floor: closed-mesh checks (duplicate faces, non-manifold /
    boundary edges, degenerate triangles), area, elevation range and - with ``store`` - the
    deviation of the scanned ground points from its top surface."""
    from collections import Counter

    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    out = {"roofs": {}, "site_floor": None}
    by_b: dict = {}
    for e in model.elements:
        if e.category == "roof" and e.status != "rejected" and (e.geometry or {}).get("vertices"):
            by_b.setdefault((e.properties or {}).get("building"), []).append(e)
    tot = Counter()
    for b, els in by_b.items():
        polys, invalid, frag, zs = [], 0, 0, []
        for e in els:
            V = np.asarray(e.geometry["vertices"], float)
            p = Polygon(V[:, :2])
            if not p.is_valid:
                invalid += 1
                p = p.buffer(0)
            if p.area < 1.0:
                frag += 1
            polys.append(p)
            zs += list(V[:, 2])
        ov = 0.0
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                ov += polys[i].intersection(polys[j]).area
        u = unary_union(polys)
        parts = len(getattr(u, "geoms", [u]))
        area = float(sum(p.area for p in polys))
        out["roofs"][b] = {"planes": len(els), "invalid_outlines": invalid, "fragments_lt_1m2": frag,
                           "plan_overlap_m2": round(ov, 2), "plan_overlap_share": round(ov / max(area, 1e-9), 3),
                           "connected_parts": parts, "z_range_m": round(float(np.ptp(zs)), 2) if zs else None}
        tot.update(planes=len(els), invalid_outlines=invalid, fragments_lt_1m2=frag)
        tot["plan_overlap_m2"] += ov
        tot["roof_area_m2"] += area
    out["roofs_total"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tot.items()}
    sf = [e for e in model.elements if e.category == "slab" and (e.properties or {}).get("site_floor")]
    if sf:
        rep = []
        for e in sf:
            V = np.asarray(e.geometry["vertices"], float)
            F = np.asarray(e.geometry["faces"], int)
            key = Counter(tuple(sorted(f)) for f in F.tolist())
            ec = Counter(tuple(sorted(x)) for f in F.tolist() for x in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])))
            A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
            rep.append({"id": e.id, "triangles": int(len(F)), "duplicate_faces": int(sum(v - 1 for v in key.values() if v > 1)),
                        "open_edges": int(sum(1 for v in ec.values() if v == 1)),
                        "non_manifold_edges": int(sum(1 for v in ec.values() if v > 2)),
                        "degenerate_triangles": int((A < 1e-6).sum()),
                        "area_m2": (e.properties or {}).get("area"), "z_range_m": (e.properties or {}).get("z_range_m")})
        if store is not None:
            try:
                import open3d as o3d

                from ..processing.features import load_dtm
                from ..segmentation.road import ground_points
                X, _ = ground_points(store, load_dtm(store.root / "dtm.npz"), band=(-0.1, 0.15))
                if len(X) > sample:
                    X = X[np.random.default_rng(0).choice(len(X), sample, replace=False)]
                sc = o3d.t.geometry.RaycastingScene()
                for e in sf:
                    V = np.asarray(e.geometry["vertices"], np.float32)
                    sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(np.asarray(e.geometry["faces"], np.uint32)))
                d = sc.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
                near = d[d < 0.5]
                rep.append({"ground_points_checked": int(len(X)), "ground_points_on_floor_share": round(float(len(near) / max(len(X), 1)), 3),
                            "deviation_median_mm": round(float(np.median(near)) * 1000, 1) if len(near) else None,
                            "within_2cm": round(float(np.mean(near < 0.02)), 3) if len(near) else None,
                            "within_5cm": round(float(np.mean(near < 0.05)), 3) if len(near) else None})
            except Exception as exc:  # noqa: BLE001 - a check, never fatal
                rep.append({"ground_check_error": f"{type(exc).__name__}: {exc}"[:200]})
        out["site_floor"] = rep
    return out
