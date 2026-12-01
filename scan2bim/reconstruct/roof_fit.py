"""Model-based roof for a whole building footprint (small buildings, occluded roofs).

When plane segmentation does not cover the building (few points per plane, canopy
occlusion, pavilions without walls), the roof is fitted as one parametric primitive to
the observed top surface over the footprint:

    flat | shed (along either axis) | gable (ridge along either axis) | hip

Each candidate is a linear least-squares problem in the building frame; the model with
the lowest BIC wins (complexity penalised, so a flat roof is not "explained" by a hip).
The overhang on each side is measured from roof points beyond the footprint.  No roof is
produced without top-surface evidence.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from ..processing.scene import DOWNWARD, SLOPED, UPWARD
from .roof_model import RoofQuad


def _frame_rect(footprint: Polygon, frame: float):
    c, s = np.cos(frame), np.sin(frame)
    R = np.array([[c, -s], [s, c]])          # frame -> world
    pts = np.asarray(footprint.exterior.coords) @ R  # world -> frame (row vectors)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return R, lo, hi


def _top_surface(xyz: np.ndarray, cell: float) -> np.ndarray:
    """First roof surface per cell from below: the lowest return above door height.  Tree
    canopy overhanging a small roof lies above it, so the highest return would be foliage."""
    ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.lexsort((xyz[:, 2], key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    return xyz[order][first]


def _models(u, v, um, vm, hu, hv):
    """name -> (design matrix builder, parameter count).  z = A @ p."""
    one = np.ones_like(u)
    out = {"flat": (np.column_stack([one]), 1),
           "shed_u": (np.column_stack([one, u - um]), 2),
           "shed_v": (np.column_stack([one, v - vm]), 2),
           "gable_u": (np.column_stack([one, -np.abs(v - vm)]), 2),   # ridge along u
           "gable_v": (np.column_stack([one, -np.abs(u - um)]), 2)}
    if hu >= hv:
        out["hip"] = (np.column_stack([one, -np.maximum(np.abs(v - vm), np.abs(u - um) - (hu - hv))]), 2)
    else:
        out["hip"] = (np.column_stack([one, -np.maximum(np.abs(u - um), np.abs(v - vm) - (hv - hu))]), 2)
    return out


def _robust_lstsq(A, z, tol: float = 0.06, iters: int = 300, seed: int = 0):
    """RANSAC over minimal samples, then least squares on the consensus set.

    Roof evidence mixes layers (outer surface, underside, ceiling, fittings); RANSAC locks
    onto the dominant surface instead of averaging the layers."""
    rng = np.random.default_rng(seed)
    k = A.shape[1]
    best_keep, best_n = None, -1
    for _ in range(iters):
        idx = rng.choice(len(z), k, replace=False)
        try:
            p = np.linalg.solve(A[idx], z[idx]) if k > 1 else np.array([z[idx[0]]])
        except np.linalg.LinAlgError:
            continue
        keep = np.abs(z - A @ p) < tol
        nk = int(keep.sum())
        if nk > best_n:
            best_n, best_keep = nk, keep
    keep = best_keep
    p = None
    for _ in range(3):
        p, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        new = np.abs(z - A @ p) < tol
        if new.sum() < k + 2 or (new == keep).all():
            break
        keep = new
    r = (z - A @ p)[keep]
    return p, keep, float(np.sqrt(np.mean(r ** 2)))


def fit_parametric_roof(xyz: np.ndarray, cls: np.ndarray | None, footprint: Polygon, frame: float,
                        floor_z: float, unit0: int = 100, min_height: float = 2.0, max_height: float = 7.0,
                        cell: float = 0.25, roof_thickness: float = 0.15,
                        max_overhang: float = 1.0, min_cover: float = 0.15, max_rms: float = 0.10):
    """Returns (list of RoofQuad, info) or ([], info)."""
    info = {"applied": False}
    if footprint.is_empty or len(xyz) == 0:
        return [], {**info, "reason": "no data"}
    R, lo, hi = _frame_rect(footprint, frame)
    m = (xyz[:, 2] > floor_z + min_height) & (xyz[:, 2] < floor_z + max_height)
    if cls is not None:
        m &= np.isin(cls, (UPWARD, DOWNWARD, SLOPED))
    P = xyz[m]
    if len(P) < 20:
        return [], {**info, "reason": "no top-surface evidence"}
    F = P[:, :2] @ R
    inside = (F[:, 0] > lo[0] - max_overhang) & (F[:, 0] < hi[0] + max_overhang) & \
             (F[:, 1] > lo[1] - max_overhang) & (F[:, 1] < hi[1] + max_overhang)
    P, F = P[inside], F[inside]
    if len(P) < 20:
        return [], {**info, "reason": "no top-surface evidence over the footprint"}
    T = _top_surface(np.column_stack([F, P[:, 2]]), cell)
    area = (hi[0] - lo[0]) * (hi[1] - lo[1])
    cover = len(T) * cell * cell / max(area, 1e-6)
    if cover < min_cover:
        return [], {**info, "reason": f"top-surface cover {cover:.2f} < {min_cover}"}
    u, v, z = T[:, 0], T[:, 1], T[:, 2]
    um, vm = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    hu, hv = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
    best = None
    n = len(z)
    scores = {}
    for name, (A, k) in _models(u, v, um, vm, hu, hv).items():
        p, keep, rms = _robust_lstsq(A, z)
        if name.startswith(("gable", "hip")) and p[1] <= 0.02:      # must slope down from the ridge
            continue
        # score: consensus size, each extra parameter must win >= 3% of the points
        score = keep.mean() - 0.03 * (k - 1)
        scores[name] = (round(float(rms), 4), round(float(keep.mean()), 3))
        if best is None or score > best[0]:
            best = (score, name, p, rms, keep.mean())
    if best is None:
        return [], {**info, "reason": "no model fits"}
    _, name, p, rms, inl = best
    if inl < 0.35:
        return [], {**info, "reason": f"best model {name} explains only {inl:.0%} of the evidence", "scores": scores}
    if rms > max_rms:
        return [], {**info, "reason": f"best model {name} rms {rms:.3f} too high", "scores": scores}
    # overhang per side: roof evidence beyond the footprint rectangle, clipped
    def oh(vals, edge, sgn):
        beyond = (vals - edge) * sgn
        b = beyond[beyond > 0]
        return float(np.clip(np.percentile(b, 95), 0, max_overhang)) if len(b) >= 5 else 0.0
    e_u0, e_u1 = lo[0] - oh(u, lo[0], -1), hi[0] + oh(u, hi[0], 1)
    e_v0, e_v1 = lo[1] - oh(v, lo[1], -1), hi[1] + oh(v, hi[1], 1)

    def zf(uu, vv):
        uu, vv = np.atleast_1d(uu), np.atleast_1d(vv)
        A, _ = _models(uu, vv, um, vm, hu, hv)[name]
        return A @ p

    polys = []
    if name in ("flat", "shed_u", "shed_v"):
        polys.append([(e_u0, e_v0), (e_u1, e_v0), (e_u1, e_v1), (e_u0, e_v1)])
    elif name == "gable_u":
        polys += [[(e_u0, e_v0), (e_u1, e_v0), (e_u1, vm), (e_u0, vm)],
                  [(e_u0, vm), (e_u1, vm), (e_u1, e_v1), (e_u0, e_v1)]]
    elif name == "gable_v":
        polys += [[(e_u0, e_v0), (um, e_v0), (um, e_v1), (e_u0, e_v1)],
                  [(um, e_v0), (e_u1, e_v0), (e_u1, e_v1), (um, e_v1)]]
    else:  # hip: ridge along the longer axis, equal pitch on all sides
        if hu >= hv:
            r0, r1 = um - (hu - hv), um + (hu - hv)
            polys += [[(e_u0, e_v0), (e_u1, e_v0), (r1, vm), (r0, vm)],
                      [(r0, vm), (r1, vm), (e_u1, e_v1), (e_u0, e_v1)],
                      [(e_u0, e_v0), (r0, vm), (e_u0, e_v1)],
                      [(e_u1, e_v0), (e_u1, e_v1), (r1, vm)]]
        else:
            r0, r1 = vm - (hv - hu), vm + (hv - hu)
            polys += [[(e_u0, e_v0), (um, r0), (um, r1), (e_u0, e_v1)],
                      [(um, r0), (e_u1, e_v0), (e_u1, e_v1), (um, r1)],
                      [(e_u0, e_v0), (e_u1, e_v0), (um, r0)],
                      [(um, r1), (e_u1, e_v1), (e_u0, e_v1)]]
    quads = []
    kind = "gable" if name.startswith("gable") else name.split("_")[0]
    for poly in polys:
        # shift eave vertices slightly inside to evaluate the plane of this face (|.| kinks)
        cu = np.mean([q[0] for q in poly])
        cv = np.mean([q[1] for q in poly])
        V2 = np.asarray(poly, float)
        # plane of this face from its centroid neighbourhood (exact for the piecewise-linear model)
        eps = 0.05
        pts3 = np.array([[cu, cv, zf(cu, cv)[0]], [cu + eps, cv, zf(cu + eps, cv)[0]],
                         [cu, cv + eps, zf(cu, cv + eps)[0]]])
        nrm = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0])
        nrm /= np.linalg.norm(nrm)
        if nrm[2] < 0:
            nrm = -nrm
        # world coordinates
        W2 = V2 @ R.T
        n_w = np.r_[R @ nrm[:2], nrm[2]]
        c_w = np.r_[R @ pts3[0, :2], pts3[0, 2]]
        # the first surface seen from below is the roof underside: the slab sits on it
        d = -float(n_w @ c_w) - roof_thickness
        verts = [[float(x), float(y), float(-(n_w[0] * x + n_w[1] * y + d) / n_w[2])] for x, y in W2]
        slope = float(np.degrees(np.arccos(np.clip(n_w[2], -1, 1))))
        quads.append(RoofQuad(verts, n_w, d, slope, int(n * inl), rms, kind, unit0,
                              {"parametric_model": name, "model_scores": scores,
                               "top_surface_cover": round(cover, 3), "eave_source": "scan overhang",
                               "fitted_surface": "underside (slab raised by assumed 0.15 m)",
                               "snapped_to_frame": True}))
    return quads, {"applied": True, "model": name, "rms": round(rms, 4), "cover": round(cover, 3),
                   "planes": len(quads), "scores": scores}
