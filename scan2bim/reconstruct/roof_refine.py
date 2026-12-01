"""Full-resolution robust roof planes and two-surface (outer + underside) roof thickness.

Roof planes come from RANSAC on the 5 cm analysis points.  Each plane is refined on the
1 cm points inside its polygon:

  1. residuals along the plane normal, histogram in 5 mm bins (-0.5 .. +0.5 m)
  2. the significant layers are the roof's outer surface and, where scanned from inside,
     its underside / soffit; the outer surface is the uppermost layer
  3. the outer surface is re-fitted with an IRLS (Huber) plane; the change is accepted only
     within 2 deg / 5 cm of the original (a refinement, not a new hypothesis)
  4. two layers separated by 4-45 cm -> measured roof thickness (perpendicular distance)
Vertices keep their plan position and are lifted onto the refined plane; ridge / valley
junctions are re-closed afterwards by the roof topology step.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _irls_plane(P: np.ndarray, c: float = 0.008, iters: int = 6):
    cen = P.mean(axis=0)
    Q = P - cen
    w = np.ones(len(P))
    n = None
    for _ in range(iters):
        C = (Q * w[:, None]).T @ Q / max(w.sum(), 1e-9)
        evals, evecs = np.linalg.eigh(C)
        n = evecs[:, 0]
        r = Q @ n
        u = np.abs(r) / c
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-9))
    if n[2] < 0:
        n = -n
    d = -float(n @ cen)
    r = P @ n + d
    inl = np.abs(r) < 3 * c
    return n, d, float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else 0.0


def _layers(r: np.ndarray, min_frac: float = 0.12):
    hist, e = np.histogram(r, bins=np.arange(-0.5, 0.5051, 0.005))
    hs = ndimage.uniform_filter1d(hist.astype(float), 3)
    pk = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] >= min_frac * hs.max()]
    pk = sorted(pk, key=lambda i: -hs[i])[:3]
    return sorted([((e[i] + e[i + 1]) / 2, float(hs[i])) for i in pk], key=lambda t: -t[0])  # top first


def refine_quads(quads: list, xyz_fine: np.ndarray, max_ang_deg: float = 2.0, max_shift: float = 0.05,
                 min_pts: int = 300) -> dict:
    from matplotlib.path import Path as MplPath
    from shapely.geometry import Polygon

    stats = {"refined": 0, "thickness_measured": 0, "kept": 0}
    for q in quads:
        if q.evidence.get("fitted_surface", "").startswith("underside"):
            stats["kept"] += 1      # parametric / gap-fill planes: already placed on the observed underside
            continue
        V = np.asarray(q.vertices, float)
        poly = Polygon(V[:, :2]).buffer(-0.15)
        if poly.is_empty or not hasattr(poly, "exterior"):
            stats["kept"] += 1
            continue
        n0 = np.asarray(q.normal, float)
        n0 = n0 / np.linalg.norm(n0)
        lo, hi = V[:, :2].min(axis=0), V[:, :2].max(axis=0)
        m = (xyz_fine[:, 0] >= lo[0]) & (xyz_fine[:, 0] <= hi[0]) & (xyz_fine[:, 1] >= lo[1]) & (xyz_fine[:, 1] <= hi[1])
        P = xyz_fine[m]
        if len(P) < min_pts:
            stats["kept"] += 1
            continue
        P = P[MplPath(np.asarray(poly.exterior.coords)).contains_points(P[:, :2])]
        r = P @ n0 + q.d
        band = np.abs(r) < 0.5
        P, r = P[band], r[band]
        if len(P) < min_pts:
            stats["kept"] += 1
            continue
        layers = _layers(r)
        if not layers:
            stats["kept"] += 1
            continue
        top = layers[0][0]
        S = P[np.abs(r - top) < 0.025]
        if len(S) < min_pts:
            stats["kept"] += 1
            continue
        n, d, rms = _irls_plane(S)
        ang = float(np.degrees(np.arccos(np.clip(abs(n @ n0), -1, 1))))
        c = V.mean(axis=0)
        z_old = -(n0[0] * c[0] + n0[1] * c[1] + q.d) / n0[2]
        z_new = -(n[0] * c[0] + n[1] * c[1] + d) / n[2]
        if ang > max_ang_deg or abs(z_new - z_old) > max_shift / max(n0[2], 0.3):
            stats["kept"] += 1
            continue
        q.normal, q.d = n, d
        q.vertices = [[float(x), float(y), float(-(n[0] * x + n[1] * y + d) / n[2])] for x, y in V[:, :2]]
        q.slope_deg = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
        q.rms = rms
        ev = {"refined_on": "1 cm points (IRLS)", "refine_shift_mm": round((z_new - z_old) * 1000, 1),
              "refine_angle_deg": round(ang, 3), "plane_rms_fine_mm": round(rms * 1000, 2)}
        below = [l for l in layers[1:] if 0.04 <= top - l[0] <= 0.45]
        if below:
            th = float(top - below[0][0])
            ev.update(measured_thickness_m=round(th, 3), thickness_source="measured (outer surface to underside)")
            stats["thickness_measured"] += 1
        q.evidence = {**q.evidence, **ev}
        stats["refined"] += 1
    return stats


def extend_outlines(quads: list, xyz: np.ndarray, max_ext: float = 1.5, band: float = 0.04, step: float = 0.05,
                    min_fill: float = 0.3, cell: float = 0.1, parametric: bool = False) -> dict:
    """Eave and rake edges of rectangular roof planes extended to the scanned roof edge.

    In the plane's own frame (u: downhill, r: along the ridge) the scan points lying on the
    plane beyond an edge are binned in ``step`` strips; the edge moves outward while each strip
    is covered over >= ``min_fill`` of its length (a contiguous scanned roof surface).  The
    ridge side is never moved (it is the junction with the other side); edges are never
    trimmed (missing roof points mean occlusion, not a shorter roof)."""
    stats = {"extended_edges": 0, "planes": 0}
    for q in quads:
        ev = q.evidence or {}
        if ev.get("gap_fill") or (ev.get("parametric_model") and not parametric) or len(q.vertices) != 4:
            continue
        n = np.asarray(q.normal, float)
        if np.linalg.norm(n[:2]) < 1e-3:
            continue
        u = n[:2] / np.linalg.norm(n[:2])      # downhill
        r = np.array([-u[1], u[0]])
        V = np.asarray(q.vertices, float)
        U, R = V[:, :2] @ u, V[:, :2] @ r
        u0, u1, r0, r1 = U.min(), U.max(), R.min(), R.max()
        # must be a rectangle in this frame (gable / shed quads are)
        if np.max(np.minimum(np.abs(U - u0), np.abs(U - u1))) > 0.02 or \
                np.max(np.minimum(np.abs(R - r0), np.abs(R - r1))) > 0.02:
            continue
        on = np.abs(xyz @ n + q.d) < band
        P = xyz[on]
        if len(P) < 50:
            continue
        pu, pr = P[:, :2] @ u, P[:, :2] @ r

        def grow(coord, along, a0, a1, edge, sign):
            sel = (along >= a0) & (along <= a1) & ((coord - edge) * sign > 0) & ((coord - edge) * sign <= max_ext)
            c, al = coord[sel], along[sel]
            new = edge
            nbins = int(max_ext / step)
            width = max(a1 - a0, 1e-6)
            for k in range(nbins):
                lo_, hi_ = edge + sign * k * step, edge + sign * (k + 1) * step
                m = ((c - lo_) * sign >= 0) & ((c - hi_) * sign < 0)
                if not m.any():
                    break
                fill = np.unique(np.floor((al[m] - a0) / cell)).size * cell / width
                if fill < min_fill:
                    break
                new = hi_
            return new
        # which u side is the ridge (higher z)?
        z_at = lambda uu: -(n[0] * (uu * u[0]) + n[1] * (uu * u[1]) + q.d) / n[2]  # noqa: E731
        eave_hi = z_at(u1) < z_at(u0)             # u1 is the low (eave) side
        nu1 = grow(pu, pr, r0, r1, u1, 1) if eave_hi else u1
        nu0 = u0 if eave_hi else grow(pu, pr, r0, r1, u0, -1)
        nr0 = grow(pr, pu, u0, u1, r0, -1)
        nr1 = grow(pr, pu, u0, u1, r1, 1)
        moved = sum(abs(a_ - b_) > 1e-6 for a_, b_ in ((nu0, u0), (nu1, u1), (nr0, r0), (nr1, r1)))
        if not moved:
            continue
        corners = [(nu0, nr0), (nu1, nr0), (nu1, nr1), (nu0, nr1)]
        plan = [a_ * u + b_ * r for a_, b_ in corners]
        newV = [[float(p[0]), float(p[1]), float(-(n[0] * p[0] + n[1] * p[1] + q.d) / n[2])] for p in plan]
        # keep the original winding
        from shapely.geometry import Polygon as _P
        if _P([v[:2] for v in newV]).exterior.is_ccw != _P(V[:, :2]).exterior.is_ccw:
            newV = newV[::-1]
        q.vertices = newV
        q.evidence = {**ev, "outline_from_scan": True,
                      "eave_extension_m": round(float((nu1 - u1) if eave_hi else (u0 - nu0)), 3),
                      "rake_extension_m": [round(float(r0 - nr0), 3), round(float(nr1 - r1), 3)]}
        stats["extended_edges"] += moved
        stats["planes"] += 1
    return stats


def sloped_ceilings(quads: list, xyz_fine: np.ndarray, footprint=None, min_cover: float = 0.3, cell: float = 0.25,
                    depth: tuple = (0.04, 1.2), max_ang_deg: float = 3.0, min_pts: int = 400) -> list[dict]:
    """Ceilings that follow the roof slope (attic / cathedral ceilings, roof linings).

    Under each roof plane the scan points between ``depth`` below the outer surface are
    histogrammed along the roof normal; the dominant layer parallel to the roof that is
    scanned over >= ``min_cover`` of the plane's plan area (inside the footprint) is the
    sloped ceiling.  Its plane is an IRLS fit of that layer (accepted within
    ``max_ang_deg`` of the roof slope); the outline is the roof plane's plan outline clipped
    to the building footprint.  Surfaces are only placed where the scan saw them."""
    from matplotlib.path import Path as MplPath
    from shapely.geometry import Polygon

    out = []
    for q in quads:
        n0 = np.asarray(q.normal, float)
        n0 = n0 / np.linalg.norm(n0)
        if n0[2] > np.cos(np.radians(5.0)):      # flat roofs: the flat ceiling detector handles them
            continue
        V = np.asarray(q.vertices, float)
        plan = Polygon(V[:, :2]).buffer(0)
        if footprint is not None and not footprint.is_empty:
            plan = plan.intersection(footprint.buffer(-0.05))
        if plan.is_empty or plan.area < 1.0:
            continue
        if plan.geom_type != "Polygon":
            plan = max(plan.geoms, key=lambda g: g.area) if hasattr(plan, "geoms") else plan
            if plan.geom_type != "Polygon" or plan.area < 1.0:
                continue
        inner = plan.buffer(-0.15)
        if inner.is_empty or inner.geom_type != "Polygon":
            continue
        lo, hi = np.asarray(plan.bounds[:2]), np.asarray(plan.bounds[2:])
        m = (xyz_fine[:, 0] >= lo[0]) & (xyz_fine[:, 0] <= hi[0]) & (xyz_fine[:, 1] >= lo[1]) & (xyz_fine[:, 1] <= hi[1])
        P = xyz_fine[m]
        if len(P) < min_pts:
            continue
        P = P[MplPath(np.asarray(inner.exterior.coords)).contains_points(P[:, :2])]
        r = P @ n0 + q.d
        sel = (r <= -depth[0]) & (r >= -depth[1])
        P, r = P[sel], r[sel]
        if len(P) < min_pts:
            continue
        hist, e = np.histogram(r, bins=np.arange(-depth[1], -depth[0] + 1e-9, 0.01))
        hs = ndimage.uniform_filter1d(hist.astype(float), 3)
        k = int(np.argmax(hs))
        z0 = (e[k] + e[k + 1]) / 2
        S = P[np.abs(r - z0) < 0.025]
        if len(S) < min_pts:
            continue
        ij = np.unique(np.floor(S[:, :2] / cell).astype(np.int64), axis=0)
        cover = len(ij) * cell * cell / max(inner.area, 1e-6)
        if cover < min_cover:
            continue
        n, d, rms = _irls_plane(S)
        if float(np.degrees(np.arccos(np.clip(abs(n @ n0), -1, 1)))) > max_ang_deg:
            continue
        nd = -n if n[2] > 0 else n                 # normal into the room (down): the lining is extruded upward
        dd = -d if n[2] > 0 else d
        ring = np.asarray(plan.exterior.coords)[:-1]
        verts = [[float(x), float(y), float(-(n[0] * x + n[1] * y + d) / n[2])] for x, y in ring]
        out.append({"vertices": verts, "normal": nd.tolist(), "d": float(dd), "rms": rms, "points": int(len(S)),
                    "coverage": round(float(min(cover, 1.0)), 3), "depth_below_roof_m": round(float(-z0), 3),
                    "area": round(float(plan.area), 3), "roof_unit": int(getattr(q, "unit", 0))})
    return out


def learned_roof_check(quads: list, ref_semantic: dict, max_lift: float = 0.6, min_pts: int = 150,
                       max_ang_deg: float = 3.0, drop_wall_share: float = 0.6, under_share: float = 0.5) -> dict:
    """Roof planes checked against the reference-trained point labels.

    A terrestrial scan often sees only the roof's underside: RANSAC then puts the "roof"
    on the ceiling / rafter soffit, 8-20 cm below the true roof (measured against the
    reference model).  For each plane the labels of the points lying on it decide:
      * mostly ``wall`` (>= ``drop_wall_share``): not a roof plane -> dropped
      * mostly ``ceiling`` / ``floor`` and little ``roof``: the plane is the underside;
        the roof-labelled points 3 cm .. ``max_lift`` above it (along the normal) are
        re-fitted (IRLS, within ``max_ang_deg``) and the plane moves there.  Without such
        points the plane stays (no guessed offset).
    Returns stats; ``quads`` is filtered in place."""
    from matplotlib.path import Path as MplPath
    from shapely.geometry import Polygon

    names = ref_semantic["classes"]
    X, L, C = ref_semantic["xyz"].astype(np.float64), ref_semantic["label"], ref_semantic["conf"]
    idx = {k: names.index(k) for k in ("wall", "roof", "ceiling", "floor", "beam") if k in names}
    stats = {"dropped_wall": 0, "lifted": 0, "kept": 0}
    keep = []
    for q in quads:
        ev = q.evidence or {}
        V = np.asarray(q.vertices, float)
        poly = Polygon(V[:, :2]).buffer(-0.3)
        n = np.asarray(q.normal, float)
        n = n / np.linalg.norm(n)
        if poly.is_empty or poly.geom_type != "Polygon" or n[2] < 0.3:
            keep.append(q)
            continue
        lo, hi = np.asarray(poly.bounds[:2]), np.asarray(poly.bounds[2:])
        m = (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & (X[:, 1] >= lo[1]) & (X[:, 1] <= hi[1])
        sub = np.flatnonzero(m)
        if len(sub) < min_pts:
            keep.append(q)
            continue
        sub = sub[MplPath(np.asarray(poly.exterior.coords)).contains_points(X[sub, :2])]
        r = X[sub] @ n + q.d
        on = sub[np.abs(r) < 0.03]
        if len(on) < min_pts:
            keep.append(q)
            continue
        h = np.bincount(L[on].astype(int), minlength=len(names)) / len(on)
        share = {k: float(h[i]) for k, i in idx.items()}
        if share.get("wall", 0) >= drop_wall_share:
            stats["dropped_wall"] += 1
            continue
        under = share.get("ceiling", 0) + share.get("floor", 0)
        if under >= under_share and share.get("roof", 0) < 0.3:
            rr = X[sub] @ n + q.d
            cand = sub[(rr > 0.03) & (rr < max_lift) & (L[sub] == idx.get("roof", -1)) & (C[sub] >= 0.5)]
            if len(cand) >= min_pts:
                rc = X[cand] @ n + q.d
                hist, e = np.histogram(rc, bins=np.arange(0.03, max_lift + 1e-9, 0.01))
                k = int(np.argmax(ndimage.uniform_filter1d(hist.astype(float), 3)))
                z0 = (e[k] + e[k + 1]) / 2
                S = X[cand][np.abs(rc - z0) < 0.03]
                if len(S) >= min_pts:
                    n2, d2, rms = _irls_plane(S)
                    if float(np.degrees(np.arccos(np.clip(abs(n2 @ n), -1, 1)))) <= max_ang_deg:
                        q.normal, q.d = n2, d2
                        q.vertices = [[float(x), float(y), float(-(n2[0] * x + n2[1] * y + d2) / n2[2])]
                                      for x, y in V[:, :2]]
                        q.slope_deg = float(np.degrees(np.arccos(np.clip(n2[2], -1, 1))))
                        q.rms = rms
                        q.evidence = {**ev, "lifted_from_underside_m": round(float(z0), 3),
                                      "position_source": "learned roof points above the scanned underside"}
                        stats["lifted"] += 1
                        keep.append(q)
                        continue
        stats["kept"] += 1
        keep.append(q)
    quads[:] = keep
    return stats


def fill_roof_outline(quads: list, footprint, ref_semantic: dict | None, overhang: float = 0.6, cell: float = 0.1,
                      reach: float = 4.0, min_part: float = 3.0, learned_area: bool = False, smooth: float = 0.8,
                      simplify: float = 0.3, merge_deg: float = 3.0, merge_dz: float = 0.10) -> dict:
    """Clean, gap-free roof: the roof planes share one outline that covers the building.

    Outline = footprint grown by ``overhang`` (mitred) united with the plan area of the
    points the reference-trained classifier labels ``roof`` / ``beam`` (eaves, verandas)
    within ``reach`` of the footprint.  The outline is rasterised (``cell``); each cell goes
    to the plane whose current plan polygon is nearest (inside several: the highest plane
    there, i.e. the visible roof surface); each plane's cells become its new outline
    (largest part, simplified), vertices lifted onto the plane.  Fragments under
    ``min_part`` m2 are dropped.  Plane equations do not change."""
    from matplotlib.path import Path as MplPath
    from shapely.geometry import MultiPoint, Polygon, box
    from shapely.ops import unary_union

    stats = {"planes_in": len(quads), "planes_out": 0, "outline_area": 0.0}
    if not quads or footprint is None or footprint.is_empty:
        return stats
    # one plane per roof face: near-duplicate planes (< ``merge_deg``, < ``merge_dz`` apart
    # over the building) collapse to the best-supported one before the outline is shared
    def _z(q_, xy):
        n_ = np.asarray(q_.normal, float)
        return -(n_[0] * xy[0] + n_[1] * xy[1] + q_.d) / n_[2]
    # geometric planes (fitted on the full-resolution points) win over learned-point planes
    order_ = sorted(range(len(quads)), key=lambda i: (
        "learned" in str((getattr(quads[i], "evidence", None) or {}).get("roof_source", "")),
        -float(getattr(quads[i], "npts", 0) or 0)))
    kept_ = []
    for i in order_:
        qi = quads[i]
        ni = np.asarray(qi.normal, float) / np.linalg.norm(qi.normal)
        ci = np.asarray(qi.vertices, float)[:, :2].mean(axis=0)
        dup = False
        for qj in kept_:
            nj = np.asarray(qj.normal, float) / np.linalg.norm(qj.normal)
            if np.degrees(np.arccos(np.clip(abs(ni @ nj), -1, 1))) > merge_deg:
                continue
            if abs(_z(qi, ci) - _z(qj, ci)) < merge_dz:
                dup = True
                break
        if not dup:
            kept_.append(qi)
    stats["merged_duplicates"] = len(quads) - len(kept_)
    quads[:] = kept_
    from shapely.geometry import Polygon as _Poly
    # straight-edged outline: footprint + mitred overhang united with the (rectangular)
    # roof / canopy planes themselves; the learned roof area (raster, irregular) is only
    # used for plane ownership unless ``learned_area``
    target = unary_union([footprint.buffer(overhang, join_style=2)] +
                         [_Poly(np.asarray(q.vertices, float)[:, :2]).buffer(0) for q in quads])
    target = target.buffer(0.05, join_style=2).buffer(-0.05, join_style=2)
    zcell = None
    if ref_semantic is not None:
        names = ref_semantic["classes"]
        X, L, C = ref_semantic["xyz"], ref_semantic["label"], ref_semantic["conf"]
        sel = np.isin(L, [names.index(k) for k in ("roof", "beam") if k in names]) & (C >= 0.5)
        P = X[sel]
        zmin = min(min(v[2] for v in q.vertices) for q in quads) - 1.0
        P = P[P[:, 2] >= zmin]
        if len(P):
            lo, hi = np.asarray(footprint.bounds[:2]) - reach, np.asarray(footprint.bounds[2:]) + reach
            P = P[(P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])]
            if len(P):
                # measured roof height per 25 cm cell (median of the learned roof points)
                key = np.floor(P[:, :2] / 0.25).astype(np.int64)
                order = np.lexsort((P[:, 2], key[:, 1], key[:, 0]))
                ks, zs = key[order], P[order, 2]
                brk = np.flatnonzero(np.any(np.diff(ks, axis=0) != 0, axis=1)) + 1
                starts = np.r_[0, brk]
                ends = np.r_[brk, len(ks)]
                zcell = {(int(ks[a, 0]), int(ks[a, 1])): float(np.median(zs[a:b])) for a, b in zip(starts, ends)}
                ij = np.unique(np.floor(P[:, :2] / 0.25).astype(np.int64), axis=0)
                cells = unary_union([box(i * 0.25, j * 0.25, (i + 1) * 0.25, (j + 1) * 0.25) for i, j in ij])
                cells = cells.buffer(0.35, join_style=2).buffer(-0.35, join_style=2)
                cells = cells.intersection(footprint.buffer(reach, join_style=2))
                if learned_area:
                    target = unary_union([target, cells]).buffer(0)
    target = target.simplify(0.05)
    if target.is_empty:
        return stats
    # ownership grid in the building's own axes: plane borders come out straight and
    # square to the walls (a world-axis grid gave staircase / rounded borders)
    from shapely import affinity
    rr = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)
    e0 = rr[1] - rr[0]
    ang = float(np.degrees(np.arctan2(e0[1], e0[0])))
    org = footprint.centroid
    tf = affinity.rotate(target, -ang, origin=org)
    x0, y0, x1, y1 = tf.bounds
    xs = np.arange(x0 + cell / 2, x1, cell)
    ys = np.arange(y0 + cell / 2, y1, cell)
    gx, gy = np.meshgrid(xs, ys)
    loc = np.column_stack([gx.ravel(), gy.ravel()])
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ox, oy = org.x, org.y
    pts = np.column_stack([ox + ca * (loc[:, 0] - ox) - sa * (loc[:, 1] - oy),
                           oy + sa * (loc[:, 0] - ox) + ca * (loc[:, 1] - oy)])
    geoms = [target] if target.geom_type == "Polygon" else list(target.geoms)
    inside = np.zeros(len(pts), bool)
    for g in geoms:
        p = MplPath(np.asarray(g.exterior.coords)).contains_points(pts)
        for h in g.interiors:
            p &= ~MplPath(np.asarray(h.coords)).contains_points(pts)
        inside |= p
    pts, loc = pts[inside], loc[inside]
    if not len(pts):
        return stats
    from shapely import points as spoints, distance as sdist
    sp = spoints(pts)
    D = np.zeros((len(quads), len(pts)))
    Z = np.zeros((len(quads), len(pts)))
    for k, q in enumerate(quads):
        V = np.asarray(q.vertices, float)
        D[k] = sdist(Polygon(V[:, :2]).buffer(0), sp)
        n = np.asarray(q.normal, float)
        Z[k] = -(n[0] * pts[:, 0] + n[1] * pts[:, 1] + q.d) / n[2]
    dmin = D.min(axis=0)
    cand = D <= dmin + 1e-6
    owner = np.where(cand, Z, -np.inf).argmax(axis=0)
    if zcell:
        # where the roof was scanned: the plane nearest in height to the measured roof
        # (a lower veranda roof under an extended main plane keeps its own plane)
        kk = np.floor(pts / 0.25).astype(np.int64)
        zm = np.array([zcell.get((int(a), int(b)), np.nan) for a, b in kk])
        has = np.isfinite(zm)
        if has.any():
            near = D[:, has] <= 1.0                       # planes within 1 m in plan
            err = np.where(near, np.abs(Z[:, has] - zm[has]), np.inf)
            best = err.argmin(axis=0)
            ok = err[best, np.arange(has.sum())] < 0.3
            idx = np.flatnonzero(has)
            owner[idx[ok]] = best[ok]
    # --- clean regions: majority-smoothed ownership, no slivers, no holes, straight edges
    import cv2
    from scipy import ndimage as nd
    H, W = gy.shape
    lab = np.full(H * W, -1, np.int64)
    lab[np.flatnonzero(inside)] = owner
    lab = lab.reshape(H, W)
    ins = lab >= 0
    K = len(quads)
    k_s = max(int(round(smooth / cell)), 1) | 1
    S = np.stack([nd.uniform_filter((lab == k).astype(np.float32), k_s) for k in range(K)])
    lab = np.where(ins, S.argmax(axis=0), -1)
    for _ in range(3):           # planes too small to be a roof face give their area to neighbours
        areas = np.bincount(lab[ins], minlength=K) * cell * cell
        small = [k for k in range(K) if 0 < areas[k] < min_part]
        if not small:
            break
        lab[np.isin(lab, small)] = -2
        hole = (lab == -2)
        if (ins & ~hole).any():
            _, (ri, ci) = nd.distance_transform_edt(~(ins & ~hole), return_indices=True)
            lab[hole] = lab[ri[hole], ci[hole]]
    keep = []
    eps = max(simplify / cell, 1.0)
    for k, q in enumerate(quads):
        m = (lab == k)
        if m.sum() * cell * cell < min_part:
            continue
        cc, nc = nd.label(m)
        if nc > 1:
            sizes = nd.sum(m, cc, range(1, nc + 1))
            m = cc == (int(np.argmax(sizes)) + 1)
        m = nd.binary_fill_holes(m)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(float)
        if len(c) < 3:
            continue
        # pixel corners -> frame coordinates (cell edges, not centres)
        fx = x0 + c[:, 0] * cell + cell / 2
        fy = y0 + c[:, 1] * cell + cell / 2
        part = Polygon(np.column_stack([fx, fy])).buffer(cell / 2, join_style=2).buffer(0)
        if part.geom_type != "Polygon" or part.area < min_part:
            continue
        part = affinity.rotate(part.simplify(cell), ang, origin=org)
        if part.geom_type != "Polygon" or len(part.exterior.coords) < 4:
            continue
        n = np.asarray(q.normal, float)
        ring = np.asarray(part.exterior.coords)[:-1]
        q.vertices = [[float(x), float(y), float(-(n[0] * x + n[1] * y + q.d) / n[2])] for x, y in ring]
        q.evidence = {**(q.evidence or {}), "outline": "shared roof outline (footprint + overhang), smoothed ownership"}
        keep.append(q)
    quads[:] = keep
    stats.update(planes_out=len(keep), outline_area=round(float(target.area), 1))
    return stats
