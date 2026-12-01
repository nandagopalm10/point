"""Levels, floor slabs and ceilings from oriented horizontal planar evidence."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..processing.scene import DOWNWARD, GROUND, UPWARD
from .regionpts import RegionPoints


@dataclass
class LevelFit:
    floor_z: float
    ceiling_z: float | None
    floor_coverage: float
    ceiling_coverage: float
    floor_points: int


def _coverage(xy: np.ndarray, footprint_area: float, cell: float = 0.25) -> float:
    if len(xy) == 0 or footprint_area <= 0:
        return 0.0
    k = np.unique(np.floor(xy / cell).astype(np.int64), axis=0)
    return float(min(len(k) * cell * cell / footprint_area, 1.0))


def _refine_plane_z(z: np.ndarray, z0: float) -> float:
    m = np.abs(z - z0) < 0.04
    if m.sum() < 10:
        return z0
    est = float(np.median(z[m]))
    m = np.abs(z - est) < 0.015
    return float(np.mean(z[m])) if m.sum() >= 10 else est


def _horizontal_layers(pts: RegionPoints, footprint_area: float):
    """Peaks of horizontal planar points, labelled floor/ceiling by wall evidence.

    Normal signs are not trusted: a floor has vertical structure rising above it,
    a ceiling has vertical structure hanging below it.
    """
    from ..processing.scene import VERTICAL

    hor = np.isin(pts.cls, (UPWARD, DOWNWARD, GROUND))
    zh = pts.xyz[hor, 2]
    if len(zh) < 50:
        return [], hor
    zv = np.sort(pts.xyz[pts.cls == VERTICAL, 2])
    # pad the range so surfaces at the extremes (lowest floor, top ceiling) can be peaks
    bins = np.arange(np.floor(zh.min() * 50) / 50 - 0.2, zh.max() + 0.24, 0.02)
    h, e = np.histogram(zh, bins=bins)
    hs = ndimage.gaussian_filter1d(h.astype(float), 1)
    pk, _ = find_peaks(hs, height=max(30, 0.01 * h.sum()), distance=8)
    layers = []
    for p in pk:
        zc = (e[p] + e[p + 1]) / 2
        m = hor & (np.abs(pts.xyz[:, 2] - zc) < 0.05)
        cov = _coverage(pts.xyz[m, :2], footprint_area)
        if cov < 0.08:
            continue
        z = _refine_plane_z(pts.xyz[m, 2], zc)
        above = np.searchsorted(zv, z + 0.6) - np.searchsorted(zv, z + 0.05)
        below = np.searchsorted(zv, z - 0.05) - np.searchsorted(zv, z - 0.6)
        if above > 1.5 * below:
            kind = "floor"
        elif below > 1.5 * above:
            kind = "ceiling"
        else:
            kind = "ambiguous"
        layers.append({"z": z, "coverage": cov, "points": int(m.sum()), "kind": kind,
                       "above": int(above), "below": int(below)})
    return sorted(layers, key=lambda l: l["z"]), hor


def detect_levels(pts: RegionPoints, footprint_area: float, min_storey: float = 2.2) -> list[LevelFit]:
    """Storey levels; also relabels horizontal points as UPWARD (floor) / DOWNWARD (ceiling) in place."""
    layers, hor = _horizontal_layers(pts, footprint_area)
    if not layers:
        return []
    floors = []
    for l in layers:
        is_floor = l["kind"] == "floor" or (l["kind"] == "ambiguous" and not floors)
        if not is_floor or l["coverage"] < 0.2:
            continue
        if floors and l["z"] - floors[-1]["z"] < min_storey:
            if l["coverage"] > floors[-1]["coverage"]:
                floors[-1] = l
            continue
        floors.append(l)
    if not floors:
        floors = [max(layers, key=lambda l: (l["kind"] != "ceiling", l["coverage"]))]
    levels = []
    for i, f in enumerate(floors):
        ztop = floors[i + 1]["z"] if i + 1 < len(floors) else np.inf
        ceil = [l for l in layers if l["kind"] == "ceiling" and f["z"] + 1.8 < l["z"] < ztop]
        best = max(ceil, key=lambda l: l["coverage"]) if ceil else None
        levels.append(LevelFit(f["z"], best["z"] if best else None, f["coverage"],
                               best["coverage"] if best else 0.0, f["points"]))
    for l in layers:
        m = hor & (np.abs(pts.xyz[:, 2] - l["z"]) < 0.05)
        if l["kind"] == "ceiling":
            pts.cls[m] = DOWNWARD
        elif l["kind"] == "floor":
            pts.cls[m & (pts.cls == DOWNWARD)] = UPWARD
    return levels


def footprint_from_walls(walls, fallback_outline) -> Polygon:
    polys = []
    for w in walls:
        a, b = np.asarray(w.start), np.asarray(w.end)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        t = (b - a) / L
        n = np.array([-t[1], t[0]]) * w.thickness / 2
        ext = t * (w.thickness / 2)
        polys.append(Polygon([a - ext + n, b + ext + n, b + ext - n, a - ext - n]))
    fb = Polygon(fallback_outline).buffer(0)
    if not polys:
        return fb
    u = unary_union([p.buffer(0.02, join_style=2) for p in polys])
    geoms = list(u.geoms) if hasattr(u, "geoms") else [u]
    shells = [Polygon(g.exterior) for g in geoms if g.area > 0.5]
    if not shells:
        return fb
    shell = max(shells, key=lambda p: p.area)
    # if walls do not close, the region outline is the better footprint
    if shell.area < 0.5 * fb.area:
        return fb.intersection(shell.convex_hull.buffer(0.3)).buffer(0) if fb.is_valid else shell
    return shell.simplify(0.02, preserve_topology=True)


def ceiling_patches(pts: RegionPoints, footprint: Polygon, ceiling_z: float, cell: float = 0.1,
                    min_area: float = 1.0) -> list[dict]:
    m = (pts.cls == DOWNWARD) & (np.abs(pts.xyz[:, 2] - ceiling_z) < 0.06)
    if m.sum() < 30:
        return []
    xy = pts.xyz[m, :2]
    lo = xy.min(axis=0) - cell
    idx = np.floor((xy - lo) / cell).astype(int)
    W, H = idx.max(axis=0) + 2
    img = np.zeros((H, W), np.uint8)
    img[idx[:, 1], idx[:, 0]] = 1
    img = ndimage.binary_closing(img, structure=np.ones((3, 3)), iterations=3).astype(np.uint8)
    img = ndimage.binary_fill_holes(img).astype(np.uint8)
    cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) * cell * cell < min_area:
            continue
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        # contour runs through boundary cell centres: grow by half a cell to the true edge
        poly = Polygon([(lo[0] + (p[0] + 0.5) * cell, lo[1] + (p[1] + 0.5) * cell) for p in c]).buffer(0)
        poly = poly.buffer(cell / 2, join_style=2)
        poly = poly.intersection(footprint.buffer(0.05))
        if poly.is_empty or poly.area < min_area:
            continue
        geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        for g in geoms:
            if g.area >= min_area:
                out.append({"outline": [list(map(float, p)) for p in g.exterior.coords[:-1]],
                            "z": float(ceiling_z), "area": float(g.area),
                            "points": int(m.sum())})
    return out


def robust_plane_z(xyz: np.ndarray, iters: int = 5, c: float = 0.01):
    """IRLS (Huber) fit z = a x + b y + d; returns (a, b, d, inlier rms, weights)."""
    A = np.column_stack((xyz[:, 0] - xyz[:, 0].mean(), xyz[:, 1] - xyz[:, 1].mean(), np.ones(len(xyz))))
    w = np.ones(len(xyz))
    p = np.zeros(3)
    for _ in range(iters):
        sw = np.sqrt(w)
        p, *_ = np.linalg.lstsq(A * sw[:, None], xyz[:, 2] * sw, rcond=None)
        r = xyz[:, 2] - A @ p
        s = 1.4826 * np.median(np.abs(r)) + 1e-4
        u = np.abs(r) / (c if c else s)
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-9))
    r = xyz[:, 2] - A @ p
    inl = np.abs(r) < 3 * c
    return float(p[0]), float(p[1]), float(p[2]), float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else 0.0, inl


def room_floor(xyz_fine: np.ndarray, outline, z0: float, band: float = 0.12, inset: float = 0.10,
               cell: float = 0.1, min_cover: float = 0.3, min_pts: int = 400) -> dict | None:
    """Measured floor of one room: robust plane through the fine points near the level
    height inside the room (inset from the walls, furniture tops excluded by the band)."""
    from shapely import contains_xy
    from shapely.geometry import Polygon
    poly = Polygon(outline).buffer(-inset)
    if poly.is_empty or poly.area < 0.5:
        return None
    m = np.abs(xyz_fine[:, 2] - z0) < band
    P = xyz_fine[m]
    if len(P) < min_pts:
        return None
    P = P[contains_xy(poly, P[:, 0], P[:, 1])]
    if len(P) < min_pts:
        return None
    cells = np.unique(np.floor(P[:, :2] / cell).astype(np.int64), axis=0).shape[0] * cell * cell
    cover = cells / poly.area
    if cover < min_cover:
        return None
    # the floor is the lowest dense horizontal layer in the band (rugs / furniture feet sit above)
    hist, e = np.histogram(P[:, 2], bins=np.arange(z0 - band, z0 + band + 0.005, 0.005))
    k = int(np.argmax(hist))
    zc = (e[k] + e[k + 1]) / 2
    P = P[np.abs(P[:, 2] - zc) < 0.03]
    if len(P) < min_pts // 2:
        return None
    a, b, d, rms, inl = robust_plane_z(P)
    slope = float(np.degrees(np.arctan(np.hypot(a, b))))
    return {"z": float(np.median(P[inl, 2])) if inl.any() else d, "slope_deg": slope, "rms": rms,
            "cover": float(min(cover, 1.0)), "points": int(len(P))}
