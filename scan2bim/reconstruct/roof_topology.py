"""Roof topology graph: ridges, hips, valleys, eaves; watertight plane junctions; chimneys.

For every pair of adjacent roof planes of a building (plan polygons touching within
``touch``), the 3-D intersection line of the two planes is the junction:

  * convex junction, horizontal line  -> ridge
  * convex junction, sloped line      -> hip
  * concave junction                  -> valley
Convexity: at plane A's centroid, plane B (extended) lies above A for a convex pair (the roof
is the lower envelope of its planes there); below for a concave pair.  Polygon vertices within ``snap`` of the junction are
moved onto it - the line lies in both planes, so each vertex stays on its own plane and the
junction closes without gaps or overlaps.  Unshared edges at a plane's lowest elevation are
eaves.  The roof type is classified from the graph.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from ..processing.scene import VEGETATION


def _z(q, x, y):
    n, d = q.normal, q.d
    return -(n[0] * x + n[1] * y + d) / n[2]


def _plane_line(q1, q2):
    n1, n2 = np.asarray(q1.normal), np.asarray(q2.normal)
    d = np.cross(n1, n2)
    if np.linalg.norm(d) < 1e-6:
        return None
    d /= np.linalg.norm(d)
    A = np.array([n1, n2, d])
    p = np.linalg.solve(A, np.array([-q1.d, -q2.d, 0.0]))
    return p, d


def roof_topology(quads: list, touch: float = 0.15, snap: float = 0.2, min_shared: float = 1.0) -> dict:
    polys = [Polygon([v[:2] for v in q.vertices]).buffer(0) for q in quads]
    ridges, hips, valleys = [], [], []
    adj = []
    snapped = 0
    for i in range(len(quads)):
        for j in range(i + 1, len(quads)):
            if polys[i].is_empty or polys[j].is_empty or polys[i].distance(polys[j]) > touch:
                continue
            ln = _plane_line(quads[i], quads[j])
            if ln is None:
                continue
            p, d = ln
            shared = polys[i].buffer(touch).intersection(polys[j].buffer(touch))
            if shared.is_empty:
                continue
            # extent of the junction along its direction, inside the shared zone
            cs = np.asarray(shared.exterior.coords) if hasattr(shared, "exterior") else \
                np.vstack([np.asarray(g.exterior.coords) for g in shared.geoms if hasattr(g, "exterior")])
            dh = d[:2] / max(np.linalg.norm(d[:2]), 1e-9)
            s = (cs - p[:2]) @ dh
            if np.linalg.norm(d[:2]) < 1e-6 or np.ptp(s) < min_shared:
                continue                 # planes touching at a corner are not a junction
            a3 = p + d * (s.min() / max(np.linalg.norm(d[:2]), 1e-9))
            b3 = p + d * (s.max() / max(np.linalg.norm(d[:2]), 1e-9))
            ci = np.asarray(polys[i].centroid.coords[0])
            # convex (ridge / hip): the neighbour plane, extended over this plane's centre,
            # lies ABOVE it (the roof is the lower envelope); concave (valley): below
            convex = _z(quads[j], *ci) > _z(quads[i], *ci)
            seg = [a3.round(4).tolist(), b3.round(4).tolist()]
            kind = ("ridge" if abs(d[2]) < 0.05 else "hip") if convex else "valley"
            {"ridge": ridges, "hip": hips, "valley": valleys}[kind].append(seg)
            adj.append((i, j, kind))
            # watertight junction: vertices near the line move onto it
            line2 = LineString([a3[:2], b3[:2]])
            for k in (i, j):
                q = quads[k]
                V = [list(v) for v in q.vertices]
                for vi, v in enumerate(V):
                    if line2.distance(Point(v[0], v[1])) < snap:
                        t = (np.asarray(v[:3]) - p) @ d
                        on = p + d * t
                        if np.linalg.norm(on[:2] - np.asarray(v[:2])) < snap:
                            V[vi] = [float(on[0]), float(on[1]), float(_z(q, on[0], on[1]))]
                            snapped += 1
                q.vertices = V
    # eaves: unshared low edges
    eaves = []
    shared_planes = {i for i, j, _ in adj} | {j for i, j, _ in adj}
    for k, q in enumerate(quads):
        V = np.asarray(q.vertices, float)
        zmin = V[:, 2].min()
        for a, b in zip(V, np.roll(V, -1, axis=0)):
            if abs(a[2] - zmin) < 0.05 and abs(b[2] - zmin) < 0.05 and np.linalg.norm(b[:2] - a[:2]) > 0.3:
                eaves.append([a.round(4).tolist(), b.round(4).tolist()])
    n = len(quads)
    slopes = [q.slope_deg for q in quads]
    if n == 0:
        rtype = "none"
    elif n == 1:
        rtype = "flat" if slopes[0] < 3 else "shed"
    elif valleys:
        rtype = "complex (intersecting)"
    elif hips and ridges:
        rtype = "hip"
    elif hips and not ridges:
        rtype = "pyramid / hip"
    elif ridges and len(ridges) * 2 >= n - 1:
        rtype = "gable" if len(ridges) == 1 else "multi-gable"
    else:
        rtype = "multi-plane"
    return {"roof_type": rtype, "planes": n, "ridges": ridges, "hips": hips, "valleys": valleys,
            "eaves": eaves, "isolated_planes": n - len(shared_planes) if adj else n,
            "ridge_z": round(float(max(r[0][2] for r in ridges)), 3) if ridges else None,
            "eave_z": round(float(min(e[0][2] for e in eaves)), 3) if eaves else None,
            "snapped_vertices": snapped}


def detect_chimneys(xyz: np.ndarray, cls: np.ndarray | None, quads: list, footprint: Polygon,
                    min_h: float = 0.5, max_h: float = 4.0, cell: float = 0.1) -> list[dict]:
    """Chimneys / roof-top stacks: compact clusters standing above the roof surface."""
    from shapely import contains_xy
    from scipy import ndimage

    from .roof_model import roof_height_at
    if not quads or len(xyz) == 0:
        return []
    m = contains_xy(footprint.buffer(0.2), xyz[:, 0], xyz[:, 1])
    if cls is not None:
        m &= cls != VEGETATION
    P = xyz[m]
    if len(P) < 20:
        return []
    rz = roof_height_at(quads, P[:, :2], underside=0.0)
    above = np.isfinite(rz) & (P[:, 2] > rz + 0.25) & (P[:, 2] < rz + max_h)
    Q = P[above]
    rq = rz[above]
    if len(Q) < 20:
        return []
    lo = Q[:, :2].min(axis=0) - cell
    ij = np.floor((Q[:, :2] - lo) / cell).astype(np.int64)
    W, H = ij.max(axis=0) + 2
    occ = np.zeros((H, W), bool)
    occ[ij[:, 1], ij[:, 0]] = True
    lab, n = ndimage.label(ndimage.binary_closing(occ), structure=np.ones((3, 3)))
    pl = lab[ij[:, 1], ij[:, 0]]
    out = []
    for k in range(1, n + 1):
        C, base = Q[pl == k], rq[pl == k]
        if len(C) < 25:
            continue
        ext = np.ptp(C[:, :2], axis=0)
        h = float(np.percentile(C[:, 2], 98) - np.percentile(base, 50))
        if not (0.25 <= ext.min() and ext.max() <= 2.0 and min_h <= h <= max_h):
            continue
        if np.percentile(C[:, 2], 98) - np.percentile(C[:, 2], 2) < 0.6 * h:
            continue      # a thin layer floating above the roof is not a stack
        import cv2
        (cx, cy), (sx, sy), ang = cv2.minAreaRect(C[:, :2].astype(np.float32))
        out.append({"center": [float(cx), float(cy)], "width": float(max(sx, 0.2)), "depth": float(max(sy, 0.2)),
                    "rotation": float(np.radians(ang)), "base_z": float(np.percentile(base, 10)),
                    "top_z": float(np.percentile(C[:, 2], 98)), "points": int(len(C))})
    return out
