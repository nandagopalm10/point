"""Curved (circular-arc) walls.

Straight-wall detection works on face histograms per direction group, so a curved wall
is missed or broken into short chords.  Here the vertical points that no straight wall
explains are grouped into connected components and each component is tested against a
circular arc:

  1. algebraic circle fit (Kasa) initialisation
  2. geometric fit with a robust loss (scipy least_squares, soft-L1): radial residuals
  3. accepted only if the arc explains the points (rms <= ``max_rms``) much better than a
     straight line (line rms >= ``curve_gain`` x arc rms) and spans a real arc
  4. thickness from the radial residual histogram: two faces -> measured, one face ->
     estimated (wall placed on the far side of the observed face from the scanner points)
Output is a WallFit whose ``curve`` = {center, radius, a0, a1} (radians, counter-clockwise
from a0 to a1); start/end are the arc end points on the centreline.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from ..processing.scene import VERTICAL
from .walls import WallFit


def _kasa(xy: np.ndarray):
    A = np.column_stack((2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))))
    b = (xy ** 2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([cx, cy]), float(np.sqrt(max(c + cx * cx + cy * cy, 1e-9)))


def fit_arc(xy: np.ndarray, f_scale: float = 0.02):
    """Robust circle fit -> (center, radius, residuals)."""
    c0, r0 = _kasa(xy)

    def res(p):
        return np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]) - p[2]

    sol = least_squares(res, np.r_[c0, r0], loss="soft_l1", f_scale=f_scale, max_nfev=200)
    c, r = sol.x[:2], float(sol.x[2])
    return c, r, res(sol.x)


def _line_rms(xy: np.ndarray) -> float:
    P = xy - xy.mean(axis=0)
    _, s, _ = np.linalg.svd(P, full_matrices=False)
    return float(s[-1] / np.sqrt(len(xy)))


def _arc_span(ang: np.ndarray, min_cover: float = 0.6, bin_deg: float = 2.0):
    """Contiguous angular interval covered by the points (handles wrap-around)."""
    a = np.sort(np.mod(ang, 2 * np.pi))
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    k = int(np.argmax(gaps))                       # the largest empty gap is outside the arc
    a0 = a[(k + 1) % len(a)]
    span = 2 * np.pi - gaps[k]
    rel = np.mod(a - a0, 2 * np.pi)
    nb = max(int(np.degrees(span) / bin_deg), 1)
    cover = np.unique(np.minimum((rel / max(span, 1e-9) * nb).astype(int), nb - 1)).size / nb
    return float(a0), float(a0 + span), float(cover)


def detect_curved_walls(xyz5: np.ndarray, cls5: np.ndarray, fine_xyz: np.ndarray, floor_z: float,
                        straight_mask: np.ndarray | None, default_thickness: float, cell: float = 0.05,
                        min_pts: int = 150, min_len: float = 2.0, max_rms: float = 0.03, curve_gain: float = 3.0,
                        r_range=(1.5, 80.0), band=(0.3, 2.6)) -> list[WallFit]:
    z = xyz5[:, 2] - floor_z
    m = (cls5 == VERTICAL) & (z > band[0]) & (z < band[1])
    if straight_mask is not None:
        m &= ~straight_mask
    P = xyz5[m]
    if len(P) < min_pts:
        return []
    lo = P[:, :2].min(axis=0) - cell
    ij = np.floor((P[:, :2] - lo) / cell).astype(np.int64)
    W, H = ij.max(axis=0) + 2
    occ = np.zeros((H, W), bool)
    occ[ij[:, 1], ij[:, 0]] = True
    occ = ndimage.binary_dilation(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    plab = lab[ij[:, 1], ij[:, 0]]
    out = []
    for k in range(1, n + 1):
        C = P[plab == k]
        if len(C) < min_pts:
            continue
        ext = np.ptp(C[:, :2], axis=0)
        if np.hypot(*ext) < min_len:
            continue
        xy = C[:, :2]
        try:
            c, r, res = fit_arc(xy)
        except Exception:  # noqa: BLE001 - degenerate component
            continue
        if not (r_range[0] <= r <= r_range[1]):
            continue
        inl = np.abs(res) < 0.06
        if inl.mean() < 0.7:
            continue
        rms = float(np.sqrt(np.mean(res[inl] ** 2)))
        lrms = _line_rms(xy[inl])
        if rms > max_rms or lrms < curve_gain * rms or lrms < 0.04:
            continue
        ang = np.arctan2(xy[inl, 1] - c[1], xy[inl, 0] - c[0])
        a0, a1, cover = _arc_span(ang)
        if cover < 0.6 or (a1 - a0) * r < min_len or np.degrees(a1 - a0) < 15:
            continue
        w = arc_wall(fine_xyz, c, r, a0, a1, floor_z, default_thickness, band)
        if w is None:
            continue
        w.arc_stats.update(arc_rms_m=round(rms, 4), line_rms_m=round(lrms, 4), arc_cover=round(cover, 3))
        out.append(w)
    return _merge_concentric(out)


def _merge_concentric(walls: list[WallFit], tol_c: float = 0.15, max_t: float = 0.8) -> list[WallFit]:
    """The two faces of one curved wall can come out as two components: keep one arc wall
    (the measured / better supported one)."""
    keep: list[WallFit] = []
    for w in sorted(walls, key=lambda w: (not w.measured_thickness, -w.npts)):
        dup = False
        for k in keep:
            if np.linalg.norm(np.subtract(w.curve["center"], k.curve["center"])) < tol_c and \
                    abs(w.curve["radius"] - k.curve["radius"]) < max_t / 2 and \
                    min(w.curve["a1"], k.curve["a1"]) - max(w.curve["a0"], k.curve["a0"]) > 0:
                dup = True
                break
        if not dup:
            keep.append(w)
    return keep


def arc_wall(fine_xyz: np.ndarray, c: np.ndarray, r: float, a0: float, a1: float, floor_z: float,
             default_thickness: float, band=(0.3, 2.6)) -> WallFit | None:
    """Arc (centre, radius, angular span) + fine scan points -> curved WallFit with the
    thickness measured from the radial residual histogram (two faces) or estimated."""
    F = fine_xyz[(np.abs(np.hypot(fine_xyz[:, 0] - c[0], fine_xyz[:, 1] - c[1]) - r) < 0.45) &
                 (fine_xyz[:, 2] > floor_z + band[0]) & (fine_xyz[:, 2] < floor_z + band[1] + 2.0)]
    fa = np.mod(np.arctan2(F[:, 1] - c[1], F[:, 0] - c[0]) - a0, 2 * np.pi)
    F = F[fa <= (a1 - a0)]
    if len(F) < 50:
        return None
    # refine the arc on the fine points, then measure the faces
    try:
        # refine on the dominant face only: fitting both faces of a partial arc at once trades
        # centre position against radius
        d0 = np.hypot(F[:, 0] - c[0], F[:, 1] - c[1]) - r
        one = np.abs(d0) < 0.04
        if one.sum() >= 50:
            c2, r2, res = fit_arc(F[one, :2], f_scale=0.005)
            if np.linalg.norm(c2 - c) < 0.5 and abs(r2 - r) < 0.3:
                c, r = c2, r2
    except Exception:  # noqa: BLE001
        pass
    dr = np.hypot(F[:, 0] - c[0], F[:, 1] - c[1]) - r
    measured, th, rc = False, default_thickness, r
    hist, e = np.histogram(dr, bins=np.arange(-0.45, 0.451, 0.005))
    hs = ndimage.uniform_filter1d(hist.astype(float), 3)
    pk = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0.15 * hs.max()]
    pk = sorted(pk, key=lambda i: -hs[i])[:2]
    if len(pk) == 2:
        d1, d2 = sorted((e[pk[0]] + 0.0025, e[pk[1]] + 0.0025))
        if 0.05 <= d2 - d1 <= 0.8:
            measured, th, rc = True, float(d2 - d1), float(r + (d1 + d2) / 2)
    if not measured:
        face = float(e[int(np.argmax(hs))] + 0.0025)
        # the material lies on the side away from where the scanner points are
        side = 1.0 if np.mean(dr > face + 0.05) < np.mean(dr < face - 0.05) else -1.0
        rc = float(r + face + side * th / 2)
    z1 = float(np.percentile(F[:, 2], 99))
    sa, ea = c + rc * np.array([np.cos(a0), np.sin(a0)]), c + rc * np.array([np.cos(a1), np.sin(a1)])
    t = (ea - sa) / max(np.linalg.norm(ea - sa), 1e-9)
    phi = float(np.arctan2(-t[0], t[1]))
    nvec = np.array([np.cos(phi), np.sin(phi)])
    w = WallFit(phi=phi, u_center=float(sa @ nvec), v0=float(sa @ t), v1=float(ea @ t), thickness=th,
                z0=floor_z, z1=z1, measured_thickness=measured, faces=[], npts=int(len(F)),
                rms=float(np.sqrt(np.mean(np.minimum(np.abs(dr - (rc - r) - (0 if measured else 0)), 0.45) ** 2))),
                curve={"center": [float(c[0]), float(c[1])], "radius": float(rc), "a0": float(a0), "a1": float(a1)})
    w.compute_endpoints()
    w.curved = True
    w.arc_stats = {"arc_deg": round(float(np.degrees(a1 - a0)), 1), "radius_m": round(rc, 3)}
    return w


def arc_points(curve: dict, radius: float | None = None, max_step_deg: float = 2.0) -> np.ndarray:
    """Polyline of an arc (chord error at 2 deg: r * 1.5e-4, e.g. 1.5 mm at r = 10 m)."""
    r = curve["radius"] if radius is None else radius
    a0, a1 = curve["a0"], curve["a1"]
    n = max(int(np.ceil(np.degrees(a1 - a0) / max_step_deg)), 1)
    a = np.linspace(a0, a1, n + 1)
    c = np.asarray(curve["center"], float)
    return np.column_stack((c[0] + r * np.cos(a), c[1] + r * np.sin(a)))


def ransac_arcs(xy: np.ndarray, iters: int = 6000, window: float = 12.0, tol: float = 0.1,
                r_range=(1.5, 40.0), min_len: float = 3.0, min_deg: float = 25.0, curve_gain: float = 3.0,
                max_arcs: int = 20, seed: int = 0) -> list[dict]:
    """Sequential RANSAC of circular arcs in 2D wall evidence (site scale).

    Hypotheses come from point triples within ``window``; a hypothesis is scored by its
    inliers (|d - r| < tol) that form one contiguous arc.  Accepted arcs must be explained
    clearly better by the circle than by a line (straight walls are not arcs) and are
    refined with the robust geometric fit; their inliers are removed before the next arc."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    alive = np.ones(len(xy), bool)
    tree = cKDTree(xy)
    arcs = []
    for _ in range(max_arcs):
        best = None
        idx_alive = np.flatnonzero(alive)
        if len(idx_alive) < 30:
            break
        for _ in range(iters // max_arcs):
            i = idx_alive[rng.integers(len(idx_alive))]
            nb = [j for j in tree.query_ball_point(xy[i], window) if alive[j]]
            if len(nb) < 30:
                continue
            j, k = rng.choice(nb, 2, replace=False)
            A = np.array([xy[j] - xy[i], xy[k] - xy[i]]) * 2
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            bvec = np.array([xy[j] @ xy[j] - xy[i] @ xy[i], xy[k] @ xy[k] - xy[i] @ xy[i]])
            c = np.linalg.solve(A, bvec)
            r = float(np.linalg.norm(xy[i] - c))
            if not (r_range[0] <= r <= r_range[1]):
                continue
            cand = [q for q in tree.query_ball_point(c, r + tol) if alive[q]]
            if len(cand) < 30:
                continue
            P = xy[cand]
            d = np.abs(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - r)
            inl = np.asarray(cand)[d < tol]
            if len(inl) < 30:
                continue
            a0, a1, cover = _arc_span(np.arctan2(xy[inl, 1] - c[1], xy[inl, 0] - c[0]))
            length = (a1 - a0) * r
            score = len(inl) * cover
            if length >= min_len and np.degrees(a1 - a0) >= min_deg and cover >= 0.5 and \
                    (best is None or score > best[0]):
                best = (score, c, r, inl)
        if best is None:
            break
        _, c, r, inl = best
        c, r, res = fit_arc(xy[inl], f_scale=0.05)
        rms = float(np.sqrt(np.mean(res ** 2)))
        lrms = _line_rms(xy[inl])
        alive[inl] = False
        if lrms < curve_gain * rms:
            continue                     # explained as well by a line: a straight wall
        a0, a1, cover = _arc_span(np.arctan2(xy[inl, 1] - c[1], xy[inl, 0] - c[0]))
        arcs.append({"center": c, "radius": r, "a0": a0, "a1": a1, "cover": cover, "rms": rms,
                     "line_rms": lrms, "pixels": int(len(inl))})
    return arcs
