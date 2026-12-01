"""Roof completion guided by the reference-trained point classifier.

The geometric roof chain works on the building's tight neighbourhood and misses separate
lower roofs: porch / veranda roofs, canopies, lean-tos.  Here the points the network
labels ``roof`` (confident) that no reconstructed roof plane explains are clustered and
fitted with planes:

  1. roof points (conf >= ``min_conf``) not within ``covered_tol`` of an existing roof plane
     (inside its plan outline) and above ``min_height`` over the ground
  2. 5 cm voxel downsample, DBSCAN clusters
  3. per cluster up to 3 RANSAC planes (3 cm), each re-fitted with IRLS; accepted when the
     plane is a roof (slope <= ``max_slope_deg``, upward normal) and its scanned area
     (10 cm cells) >= ``min_area``
  4. outline: minimum rotated rectangle of the inliers when they fill >= 60 % of it,
     otherwise their concave hull; vertices lifted onto the plane
Geometry stays measured: the network only selects which points to fit.
"""
from __future__ import annotations

import numpy as np

from .roof_refine import _irls_plane


def complete_roofs(xyz: np.ndarray, label: np.ndarray, conf: np.ndarray, classes: list, quads: list,
                   ground_z: float, min_conf: float = 0.6, covered_tol: float = 0.25, min_height: float = 1.8,
                   min_area: float = 2.0, max_slope_deg: float = 50.0, cell: float = 0.1) -> list[dict]:
    import open3d as o3d
    from matplotlib.path import Path as MplPath
    from shapely import concave_hull
    from shapely.geometry import MultiPoint, Polygon

    if "roof" not in classes:
        return []
    o3d.utility.random.seed(0)
    m = (label == classes.index("roof")) & (conf >= min_conf) & (xyz[:, 2] >= ground_z + min_height)
    P = xyz[m].astype(np.float64)
    if len(P) < 200:
        return []
    keep = np.ones(len(P), bool)
    for q in quads:
        V = np.asarray(q.vertices, float)
        poly = Polygon(V[:, :2]).buffer(0.3)
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        n = np.asarray(q.normal, float)
        n = n / np.linalg.norm(n)
        inside = MplPath(np.asarray(poly.exterior.coords)).contains_points(P[:, :2])
        keep &= ~(inside & (np.abs(P @ n + q.d) < covered_tol))
    P = P[keep]
    if len(P) < 200:
        return []
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.05)
    labels = np.asarray(pc.cluster_dbscan(eps=0.3, min_points=20))
    Q = np.asarray(pc.points)
    out = []
    for c in range(labels.max() + 1 if len(labels) else 0):
        C = Q[labels == c]
        if len(C) < 300:
            continue
        rest = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(C))
        for _ in range(3):
            if len(rest.points) < 300:
                break
            (a, b, cc, d), inl = rest.segment_plane(0.03, 3, 500)
            I = np.asarray(rest.points)[inl]
            rest = rest.select_by_index(inl, invert=True)
            n, d, rms = _irls_plane(I)
            if n[2] < np.cos(np.radians(max_slope_deg)):
                continue
            I = I[np.abs(I @ n + d) < 0.05]
            cells = np.unique(np.floor(I[:, :2] / cell).astype(np.int64), axis=0)
            area = len(cells) * cell * cell
            if area < min_area:
                continue
            mp = MultiPoint([tuple(p) for p in I[:, :2]])
            rect = mp.minimum_rotated_rectangle
            # clean architectural outline: a rectangle only, and only when the scanned roof
            # fills it (irregular point hulls made blob-shaped canopies)
            if rect.geom_type != "Polygon" or rect.area <= 0 or area / rect.area < 0.5 or rect.area < min_area:
                continue
            shape = rect
            ring = np.asarray(shape.exterior.coords)[:-1]
            verts = [[float(x), float(y), float(-(n[0] * x + n[1] * y + d) / n[2])] for x, y in ring]
            out.append({"vertices": verts, "normal": n.tolist(), "d": float(d), "rms": float(rms),
                        "points": int(len(I)), "area": round(float(shape.area), 3),
                        "scan_area": round(float(area), 3),
                        "slope_deg": round(float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), 2)})
    return out


def complete_floors(xyz: np.ndarray, label: np.ndarray, conf: np.ndarray, classes: list, slabs: list,
                    min_conf: float = 0.6, min_area: float = 1.5, cell: float = 0.1, tol: float = 0.03) -> list[dict]:
    """Floors the level slabs do not cover (porch / veranda decks, steps, plinths), from the
    points the reference-trained classifier labels ``floor``.

    ``slabs``: [(shapely polygon, z_top)] already reconstructed.  Floor points not on one
    of them are clustered (5 cm voxels, DBSCAN 0.25 m); each cluster is split into
    horizontal layers (2 cm z histogram); a layer is a floor when it is flat (>= 70 % of its
    points within ``tol`` of the robust height) and scanned over >= ``min_area``.  Outline:
    rotated rectangle when the cells fill >= 60 % of it, else the concave hull."""
    import open3d as o3d
    from matplotlib.path import Path as MplPath
    from shapely import concave_hull
    from shapely.geometry import MultiPoint
    from scipy import ndimage as nd

    if "floor" not in classes:
        return []
    P = xyz[(label == classes.index("floor")) & (conf >= min_conf)].astype(np.float64)
    if len(P) < 200:
        return []
    keep = np.ones(len(P), bool)
    for poly, z in slabs:
        pb = poly.buffer(0.1)
        if pb.is_empty or pb.geom_type != "Polygon":
            continue
        ins = MplPath(np.asarray(pb.exterior.coords)).contains_points(P[:, :2])
        keep &= ~(ins & (np.abs(P[:, 2] - z) < 0.06))
    P = P[keep]
    if len(P) < 200:
        return []
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.05)
    Q = np.asarray(pc.points)
    lab = np.asarray(pc.cluster_dbscan(eps=0.25, min_points=15))
    out = []
    for c in range(lab.max() + 1 if len(lab) else 0):
        C = Q[lab == c]
        if len(C) < 300:
            continue
        hist, e = np.histogram(C[:, 2], bins=np.arange(C[:, 2].min() - 0.01, C[:, 2].max() + 0.03, 0.02))
        hs = nd.uniform_filter1d(hist.astype(float), 3)
        peaks = [i for i in range(len(hs)) if hs[i] >= 0.15 * hs.max() and (i == 0 or hs[i] >= hs[i - 1]) and
                 (i == len(hs) - 1 or hs[i] > hs[i + 1])]
        for i in peaks:
            z0 = (e[i] + e[i + 1]) / 2
            L = C[np.abs(C[:, 2] - z0) < 0.05]
            if len(L) < 300:
                continue
            z = float(np.median(L[:, 2]))
            if np.mean(np.abs(L[:, 2] - z) < tol) < 0.7:
                continue
            L = L[np.abs(L[:, 2] - z) < tol]
            cells = np.unique(np.floor(L[:, :2] / cell).astype(np.int64), axis=0)
            area = len(cells) * cell * cell
            if area < min_area:
                continue
            mp = MultiPoint([tuple(p) for p in L[:, :2]])
            rect = mp.minimum_rotated_rectangle
            shape = rect if rect.area > 0 and area / rect.area >= 0.6 else concave_hull(mp, ratio=0.3).buffer(0)
            if shape.geom_type != "Polygon" or shape.area < min_area:
                continue
            shape = shape.simplify(0.03)
            out.append({"outline": [list(map(float, p)) for p in np.asarray(shape.exterior.coords)[:-1]], "z": z,
                        "area": round(float(shape.area), 3), "scan_area": round(float(area), 3), "points": int(len(L)),
                        "flatness_mm": round(float(np.median(np.abs(L[:, 2] - z))) * 1000, 1)})
    return out


def ndimage_uniform(a, k):
    from scipy import ndimage
    return ndimage.uniform_filter1d(a, k)


def learned_roof_planes(ref_semantic: dict, footprint, floor_z: float, margin: float = 2.5, min_conf: float = 0.5,
                        dist: float = 0.03, max_planes: int = 14, min_area: float = 2.0, cell: float = 0.1,
                        min_height: float = 1.8, regularise: bool = True, height: str = "p92") -> list:
    """Roof planes of one building fitted to the points the reference-trained classifier
    labels ``roof`` (walls, ceilings, soffits and vegetation are already excluded by the
    labels, so RANSAC sees only roof surface).

      1. roof points (conf >= ``min_conf``) within ``margin`` of the footprint, >= ``min_height``
         above the floor; 5 cm voxels
      2. iterative RANSAC (``dist``), IRLS refit; slopes 0-60 deg
      3. inliers split into spatially separate pieces (DBSCAN 0.4 m in plan): one quad per
         piece (a plane recurring on two wings is two roof faces)
      4. outline: rectangle in the building frame (2-98 % extents of the piece's cells) when
         the piece fills >= 45 % of it, else its frame-aligned staircase hull simplified
      5. the reference roof is a 100 mm slab whose top and underside both carry the label:
         of two parallel planes < 0.3 m apart over the same area only the upper is kept
      6. near-identical planes (< 2 deg, < 4 cm) on touching pieces are merged
    Returns RoofQuad objects (kind "learned")."""
    import open3d as o3d
    from shapely import affinity
    from shapely.geometry import MultiPoint, Polygon, box
    from shapely.ops import unary_union

    from .roof_model import RoofQuad
    from .roof_refine import _irls_plane

    names = ref_semantic["classes"]
    if "roof" not in names or footprint is None or footprint.is_empty:
        return []
    X, L, C = ref_semantic["xyz"].astype(np.float64), ref_semantic["label"], ref_semantic["conf"]
    zone = footprint.buffer(margin, join_style=2)
    lo, hi = np.asarray(zone.bounds[:2]), np.asarray(zone.bounds[2:])
    m = (L == names.index("roof")) & (C >= min_conf) & (X[:, 2] >= floor_z + min_height) & \
        (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & (X[:, 1] >= lo[1]) & (X[:, 1] <= hi[1])
    P = X[m]
    if len(P) < 300:
        return []
    from matplotlib.path import Path as MplPath
    P = P[MplPath(np.asarray(zone.exterior.coords)).contains_points(P[:, :2])]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(0.05)
    Q = np.asarray(pc.points)
    if len(Q) < 300:
        return []
    o3d.utility.random.seed(0)
    rr = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)
    e0 = rr[1] - rr[0]
    ang = float(np.degrees(np.arctan2(e0[1], e0[0])))
    org = footprint.centroid
    ca, sa = np.cos(np.radians(-ang)), np.sin(np.radians(-ang))

    def to_frame(xy):
        d = xy - np.array([org.x, org.y])
        return np.column_stack([ca * d[:, 0] - sa * d[:, 1], sa * d[:, 0] + ca * d[:, 1]])

    cands = []
    rest = np.arange(len(Q))
    for _ in range(max_planes):
        if len(rest) < 150:
            break
        sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q[rest]))
        model, inl = sub.segment_plane(dist, 3, 2000)
        inl = np.asarray(inl)
        if len(inl) < 150:
            break
        idx = rest[inl]
        rest = np.setdiff1d(rest, idx, assume_unique=True)
        n, d, rms = _irls_plane(Q[idx])
        if n[2] < np.cos(np.radians(60)):
            continue
        I = Q[idx][np.abs(Q[idx] @ n + d) < 0.05]
        lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(
            np.column_stack([I[:, :2], np.zeros(len(I))]))).cluster_dbscan(eps=0.4, min_points=10))
        for c in range(lab.max() + 1 if len(lab) else 0):
            J = I[lab == c]
            if len(J) < 100:
                continue
            F = to_frame(J[:, :2])
            cells = np.unique(np.floor(F / cell).astype(np.int64), axis=0)
            area = len(cells) * cell * cell
            if area < min_area:
                continue
            (a0, b0), (a1, b1) = np.percentile(F, 2, axis=0), np.percentile(F, 98, axis=0)
            rect = box(a0, b0, a1, b1)
            if rect.area > 0 and area / rect.area >= 0.45:
                shp = rect
            else:
                shp = unary_union([box(i * cell, j * cell, (i + 1) * cell, (j + 1) * cell) for i, j in cells])
                shp = shp.buffer(0.2, join_style=2).buffer(-0.2, join_style=2).simplify(0.1)
                if shp.geom_type != "Polygon":
                    shp = max(getattr(shp, "geoms", [shp]), key=lambda g: g.area)
            world = affinity.translate(affinity.rotate(shp, ang, origin=(0, 0)), org.x, org.y)
            if world.geom_type != "Polygon" or world.area < min_area:
                continue
            cands.append({"n": n, "d": d, "rms": rms, "poly": world, "npts": int(len(J)), "area": area,
                          "z": float(np.median(J[:, 2])), "pts": J})
    # 5. upper of two parallel layers (roof slab top / underside)
    keep = []
    for i, a in enumerate(cands):
        drop = False
        for j, b in enumerate(cands):
            if i == j:
                continue
            if np.degrees(np.arccos(np.clip(abs(a["n"] @ b["n"]), -1, 1))) > 5:
                continue
            ov = a["poly"].intersection(b["poly"]).area
            if ov < 0.5 * min(a["poly"].area, b["poly"].area):
                continue
            c = np.array(a["poly"].centroid.coords[0])
            za = -(a["n"][0] * c[0] + a["n"][1] * c[1] + a["d"]) / a["n"][2]
            zb = -(b["n"][0] * c[0] + b["n"][1] * c[1] + b["d"]) / b["n"][2]
            if 0.0 < zb - za < 0.3:
                drop = True
                break
        if not drop:
            keep.append(a)
    # 6. merge near-identical planes on touching pieces
    merged = True
    while merged:
        merged = False
        for i in range(len(keep)):
            for j in range(i + 1, len(keep)):
                a, b = keep[i], keep[j]
                if np.degrees(np.arccos(np.clip(abs(a["n"] @ b["n"]), -1, 1))) > 2 or a["poly"].distance(b["poly"]) > 0.3:
                    continue
                c = np.array(b["poly"].centroid.coords[0])
                if abs((a["n"][:2] @ c + a["d"]) / a["n"][2] - (b["n"][:2] @ c + b["d"]) / b["n"][2]) > 0.04:
                    continue
                u = unary_union([a["poly"], b["poly"]]).buffer(0.3, join_style=2).buffer(-0.3, join_style=2)
                if u.geom_type != "Polygon":
                    continue
                w = a["npts"] / (a["npts"] + b["npts"])
                keep[i] = {**a, "poly": u, "npts": a["npts"] + b["npts"], "area": a["area"] + b["area"],
                           "pts": np.vstack([a["pts"], b["pts"]])}
                keep.pop(j)
                merged = True
                break
            if merged:
                break
    # 7. architectural regularisation (modelled roofs): downhill direction square to the
    #    building's walls, one pitch per building for the main roof faces; height refitted
    if regularise and keep:
        sl = np.array([np.degrees(np.arccos(np.clip(c["n"][2], -1, 1))) for c in keep])
        ar = np.array([c["area"] for c in keep])
        main = (sl >= 12) & (sl <= 30)
        dom = None
        if main.any():
            o = np.argsort(sl[main])
            cw = np.cumsum(ar[main][o])
            dom = round(float(sl[main][o][np.searchsorted(cw, cw[-1] / 2)]) * 2) / 2
        for c in keep:
            n = c["n"]
            s_ = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
            if s_ < 3:
                n2 = np.array([0, 0, 1.0])
            else:
                az = float(np.degrees(np.arctan2(n[1], n[0])))
                k90 = round((az - ang) / 90.0)
                az2 = ang + 90.0 * k90 if abs(az - (ang + 90.0 * k90)) <= 6 else az
                s2 = dom if dom is not None and abs(s_ - dom) <= 2.5 else s_
                n2 = np.array([np.sin(np.radians(s2)) * np.cos(np.radians(az2)),
                               np.sin(np.radians(s2)) * np.sin(np.radians(az2)), np.cos(np.radians(s2))])
            c["n"] = n2
            r_ = c["pts"] @ n2
            if height == "median":
                c["d"] = -float(np.median(r_))
            elif height.startswith("p"):
                c["d"] = -float(np.percentile(r_, float(height[1:])))
            else:
                # upper layer: a 100 mm slab's top and underside both carry the roof label;
                # the roof surface is the top (the upper of two layers 4-20 cm apart)
                h_, e_ = np.histogram(r_ - np.median(r_), bins=np.arange(-0.25, 0.2501, 0.01))
                hs_ = ndimage_uniform(h_.astype(float), 3)
                pk = [i for i in range(1, len(hs_) - 1) if hs_[i] >= hs_[i - 1] and hs_[i] > hs_[i + 1]
                      and hs_[i] >= 0.25 * hs_.max()]
                zz = sorted([(e_[i] + e_[i + 1]) / 2 for i in pk])
                top = zz[-1] if zz else 0.0
                c["d"] = -float(np.median(r_) + top)
            c["rms"] = float(np.sqrt(np.mean((c["pts"] @ n2 + c["d"]) ** 2)))
    out = []
    for k, c in enumerate(keep):
        n, d = c["n"], c["d"]
        ring = np.asarray(c["poly"].exterior.coords)[:-1]
        V = [[float(x), float(y), float(-(n[0] * x + n[1] * y + d) / n[2])] for x, y in ring]
        slope = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
        out.append(RoofQuad(V, n, float(d), slope, c["npts"], float(c["rms"]), "learned", k,
                            {"roof_source": "learned roof points (PTv3 reference-trained) -> RANSAC + IRLS",
                             "scan_area": round(float(c["area"]), 2), "thickness_source": "assumed"}))
    return out


def learned_parametric_roof(ref_semantic: dict, footprint, floor_z: float, min_rect: float = 0.8,
                            min_conf: float = 0.5, margin: float = 1.5, default_thickness: float = 0.10,
                            max_overhang: float = 1.5):
    """Whole-building parametric roof (flat / shed / gable / hip, ``roof_fit``) fitted to the
    learned roof points, for near-rectangular footprints (area >= ``min_rect`` of the
    minimum rectangle).  The fitter uses the first surface from below (the underside); the
    roof slab thickness is measured from cells where both the top and the underside carry
    the roof label (0.04-0.25 m apart), else ``default_thickness`` (reference roofs: 100 mm).
    Returns (quads, info)."""
    from .roof_fit import fit_parametric_roof

    names = ref_semantic["classes"]
    if "roof" not in names or footprint is None or footprint.is_empty:
        return [], {"applied": False, "reason": "no labels"}
    rect = footprint.minimum_rotated_rectangle
    rr = footprint.area / max(rect.area, 1e-9)
    if rr < min_rect:
        return [], {"applied": False, "reason": f"footprint not rectangular ({rr:.2f})"}
    X, L, C = ref_semantic["xyz"].astype(np.float64), ref_semantic["label"], ref_semantic["conf"]
    zone = footprint.buffer(margin + max_overhang, join_style=2)
    lo, hi = np.asarray(zone.bounds[:2]), np.asarray(zone.bounds[2:])
    m = (L == names.index("roof")) & (C >= min_conf) & (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & \
        (X[:, 1] >= lo[1]) & (X[:, 1] <= hi[1])
    P = X[m]
    if len(P) < 200:
        return [], {"applied": False, "reason": "too few learned roof points"}
    # measured slab thickness: per 25 cm cell, highest - lowest roof-labelled return
    key = np.floor(P[:, :2] / 0.25).astype(np.int64)
    order = np.lexsort((P[:, 2], key[:, 1], key[:, 0]))
    ks, zs = key[order], P[order, 2]
    brk = np.flatnonzero(np.any(np.diff(ks, axis=0) != 0, axis=1)) + 1
    st, en = np.r_[0, brk], np.r_[brk, len(ks)]
    span = zs[en - 1] - zs[st]
    two = span[(span > 0.04) & (span < 0.25)]
    th = float(np.median(two)) if len(two) >= 20 else default_thickness
    e0 = np.asarray(rect.exterior.coords)[1] - np.asarray(rect.exterior.coords)[0]
    frame = float(np.arctan2(e0[1], e0[0]) % (np.pi / 2))
    # fit_parametric_roof lifts the fitted underside by roof_thickness (d = -n.c - t)
    quads, info = fit_parametric_roof(P, None, footprint, frame, floor_z, roof_thickness=th,
                                      max_overhang=max_overhang, min_cover=0.10, max_rms=0.08)
    info["thickness_m"] = round(th, 3)
    info["footprint_rectangularity"] = round(rr, 3)
    for q in quads:
        q.evidence = {**q.evidence, "roof_source": "parametric fit to learned roof points",
                      "measured_thickness_m": round(th, 3),
                      "fitted_surface": "underside of learned roof points, raised by the slab thickness"}
    return quads, info


def _rect_decompose(footprint, ang_deg: float, cell: float = 0.25, min_area: float = 6.0, cover: float = 0.92,
                    max_rects: int = 4):
    """Orthogonal footprint -> a few rectangles (building frame), greedy maximal rectangles
    on a ``cell`` raster until ``cover`` of the footprint is explained."""
    from shapely import affinity
    from shapely.geometry import box
    from matplotlib.path import Path as MplPath

    org = footprint.centroid
    f = affinity.rotate(footprint, -ang_deg, origin=org)
    x0, y0, x1, y1 = f.bounds
    xs = np.arange(x0 + cell / 2, x1, cell)
    ys = np.arange(y0 + cell / 2, y1, cell)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    geoms = [f] if f.geom_type == "Polygon" else list(f.geoms)
    occ = np.zeros(len(pts), bool)
    for g in geoms:
        occ |= MplPath(np.asarray(g.exterior.coords)).contains_points(pts)
    occ = occ.reshape(gx.shape)
    total = occ.sum()
    free = occ.copy()
    rects = []
    while free.sum() > (1 - cover) * total and len(rects) < max_rects:
        # maximal rectangle of ones in ``occ`` that covers the most still-free cells
        H, W = occ.shape
        h = np.zeros(W, int)
        best = (0, None)
        for i in range(H):
            h = np.where(occ[i], h + 1, 0)
            stack = []
            for j in range(W + 1):
                cur = h[j] if j < W else 0
                start = j
                while stack and stack[-1][1] >= cur:
                    s0, hh = stack.pop()
                    if hh > 0:
                        r0, r1, c0, c1 = i - hh + 1, i + 1, s0, j
                        gain = free[r0:r1, c0:c1].sum()
                        if gain > best[0]:
                            best = (gain, (r0, r1, c0, c1))
                    start = s0
                stack.append((start, cur))
        if best[1] is None:
            break
        r0, r1, c0, c1 = best[1]
        if (r1 - r0) * (c1 - c0) * cell * cell < min_area:
            break
        free[r0:r1, c0:c1] = False
        rb = box(x0 + c0 * cell, y0 + r0 * cell, x0 + c1 * cell, y0 + r1 * cell)
        rects.append(affinity.rotate(rb, ang_deg, origin=org))
    return rects


def learned_wing_roofs(ref_semantic: dict, footprint, floor_z: float, overhang: float = 0.6):
    """Cross-gable / hip roofs of L, T and U shaped buildings: the footprint is split into
    wing rectangles; each wing gets the parametric roof (``learned_parametric_roof``) fitted
    to the learned roof points over it; the wing roofs are combined by the upper envelope
    (inside their union the roof surface is the highest wing surface - intersecting gables
    meet in valleys / ridges as in a modelled roof).  Returns (quads, info)."""
    from shapely import affinity
    from shapely.ops import unary_union

    from .roof_refine import fill_roof_outline

    rect = footprint.minimum_rotated_rectangle
    e0 = np.asarray(rect.exterior.coords)[1] - np.asarray(rect.exterior.coords)[0]
    ang = float(np.degrees(np.arctan2(e0[1], e0[0])))
    rr = footprint.area / max(rect.area, 1e-9)
    rects = [rect] if rr >= 0.8 else _rect_decompose(footprint, ang)
    if not rects:
        return [], {"applied": False, "reason": "no wing rectangles"}
    quads, wings = [], []
    for k, w in enumerate(rects):
        q, inf = learned_parametric_roof(ref_semantic, w, floor_z, min_rect=0.0)
        wings.append({"wing": k, "area": round(w.area, 1), **{kk: inf.get(kk) for kk in ("applied", "model", "reason", "rms")}})
        for x in q:
            x.unit = k
        quads += q
    if not quads:
        return [], {"applied": False, "reason": "no wing fitted", "wings": wings}
    covered = unary_union([affinity.scale(w, 1.0, 1.0) for w, wi in zip(rects, wings) if wi.get("applied")])
    if covered.intersection(footprint).area < 0.7 * footprint.area:
        return [], {"applied": False, "reason": "wing roofs cover < 70 % of the footprint", "wings": wings}
    if len(rects) > 1:
        # upper envelope: highest surface wins where wing roofs overlap (no measured-height rule)
        fill_roof_outline(quads, footprint, None, overhang=overhang)
    return quads, {"applied": True, "wings": wings, "planes": len(quads)}


def roof_support(quads: list, ref_semantic: dict, footprint, margin: float = 1.5, tol: float = 0.06,
                 min_conf: float = 0.5) -> float:
    """Share of the learned roof points (over the building) lying within ``tol`` of a roof
    face whose plan outline contains them - scan-only score to choose between roof models."""
    from matplotlib.path import Path as MplPath
    from shapely.geometry import Polygon

    names = ref_semantic["classes"]
    X, L, C = ref_semantic["xyz"].astype(np.float64), ref_semantic["label"], ref_semantic["conf"]
    zone = footprint.buffer(margin, join_style=2)
    lo, hi = np.asarray(zone.bounds[:2]), np.asarray(zone.bounds[2:])
    m = (L == names.index("roof")) & (C >= min_conf) & (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & \
        (X[:, 1] >= lo[1]) & (X[:, 1] <= hi[1])
    P = X[m]
    if not len(P) or not quads:
        return 0.0
    ok = np.zeros(len(P), bool)
    for q in quads:
        V = np.asarray(q.vertices, float)
        poly = Polygon(V[:, :2]).buffer(0.05)
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        ins = MplPath(np.asarray(poly.exterior.coords)).contains_points(P[:, :2])
        n = np.asarray(q.normal, float)
        n = n / np.linalg.norm(n)
        ok |= ins & (np.abs(P @ n + q.d) < tol)
    return float(ok.mean())
