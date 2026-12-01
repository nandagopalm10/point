"""Porch / veranda posts: the columns that carry roof overhangs outside the walls.

A post is a slender vertical cluster in the roofed zone outside the footprint that runs
continuously from the floor or ground up to the roof underside.  Tree trunks pass through
the roof line, furniture and railings stop low, so both fail the continuity test.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..processing.scene import VEGETATION
from .roof_model import roof_height_at


def detect_porch_posts(xyz: np.ndarray, cls: np.ndarray | None, quads: list, footprint: Polygon, floor_z: float,
                       frame: float, cell: float = 0.05, band: tuple = (1.2, 2.0), max_size: float = 0.6,
                       min_size: float = 0.06, continuity: float = 0.7) -> list[dict]:
    if not quads or footprint.is_empty or len(xyz) == 0:
        return []
    roofed = unary_union([Polygon([v[:2] for v in q.vertices]).buffer(0) for q in quads])
    zone = roofed.buffer(-0.05).difference(footprint.buffer(0.15, join_style=2))
    if zone.is_empty or zone.area < 0.5:
        return []
    keep = contains_xy(zone, xyz[:, 0], xyz[:, 1])
    if cls is not None:
        keep &= cls != VEGETATION
    P = xyz[keep]
    if len(P) < 30:
        return []
    mid = P[(P[:, 2] > floor_z + band[0]) & (P[:, 2] < floor_z + band[1])]
    if len(mid) < 20:
        return []
    lo = mid[:, :2].min(axis=0) - cell
    ij = np.floor((mid[:, :2] - lo) / cell).astype(np.int64)
    W, H = ij.max(axis=0) + 2
    occ = np.zeros((H, W), bool)
    occ[ij[:, 1], ij[:, 0]] = True
    occ = ndimage.binary_closing(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    c, s = np.cos(frame), np.sin(frame)
    R = np.array([[c, -s], [s, c]])
    posts = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        ext = np.array([(sl[1].stop - sl[1].start) * cell, (sl[0].stop - sl[0].start) * cell])
        if ext.max() > max_size + 2 * cell or ext.min() < min_size:
            continue
        x0, y0 = lo + np.array([sl[1].start, sl[0].start]) * cell
        x1, y1 = lo + np.array([sl[1].stop, sl[0].stop]) * cell
        sel = (P[:, 0] >= x0 - cell) & (P[:, 0] <= x1 + cell) & (P[:, 1] >= y0 - cell) & (P[:, 1] <= y1 + cell)
        Q = P[sel]
        if len(Q) < 30:
            continue
        cxy = np.median(Q[:, :2], axis=0)
        top = roof_height_at(quads, cxy[None, :], underside=None)[0]
        if not np.isfinite(top):
            continue
        base = float(np.percentile(Q[:, 2], 1))
        if base > floor_z + 0.6 or top - base < 1.8:
            continue
        # continuity from base to the roof underside, and nothing continuing above the roof
        bins = np.arange(base + 0.1, top - 0.1, 0.1)
        if len(bins) < 5:
            continue
        hit = np.histogram(Q[:, 2], bins=np.r_[bins, top - 0.1])[0] > 0
        if hit.mean() < continuity:
            continue
        above = xyz[(np.abs(xyz[:, 0] - cxy[0]) < 0.15) & (np.abs(xyz[:, 1] - cxy[1]) < 0.15) &
                    (xyz[:, 2] > top + 0.4)]
        if len(above) > 10:
            continue                                 # passes through the roof: a tree, not a post
        F = Q[:, :2] @ R
        w = np.percentile(F[:, 0], 97) - np.percentile(F[:, 0], 3)
        d = np.percentile(F[:, 1], 97) - np.percentile(F[:, 1], 3)
        ctr_f = np.array([(np.percentile(F[:, 0], 97) + np.percentile(F[:, 0], 3)) / 2,
                          (np.percentile(F[:, 1], 97) + np.percentile(F[:, 1], 3)) / 2])
        ctr = R @ ctr_f
        posts.append({"center": [float(ctr[0]), float(ctr[1])], "base_z": base, "height": float(top - base),
                      "width": float(max(w, 0.06)), "depth": float(max(d, 0.06)), "rotation": float(frame),
                      "points": int(len(Q)), "continuity": float(hit.mean())})
    return posts
