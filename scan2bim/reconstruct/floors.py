"""Exterior floor surfaces of a building: verandas, terraces, porches, entrance platforms.

Horizontal upward-facing surfaces just outside the regularised footprint that are raised
above the terrain (or sit at the building's floor level) are built surfaces, not ground.
They are segmented by height (one slab per distinct elevation, e.g. a terrace and its
entrance step), cleaned morphologically, and given a rectilinear outline in the building
frame so they come out as editable floor slabs.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon

from ..processing.features import dtm_height
from ..processing.scene import UPWARD
from .shell import _collapse_steps, _edges_from_vertices, _outward, _rot, _trace_rectilinear, _unrot, \
    _vertices_from_edges


def rectilinear_outline(mask: np.ndarray, cell: float, lo: np.ndarray, frame: float,
                        min_edge: float = 0.3) -> Polygon | None:
    """Mask on a frame-aligned grid -> frame-aligned polygon in world coordinates."""
    v = _trace_rectilinear(mask)
    if len(v) < 4:
        return None
    v = v * cell + lo
    edges = _edges_from_vertices(v)
    if len(edges) % 2:
        return None
    ccw = Polygon(v).exterior.is_ccw
    for e in edges:
        e["out"] = _outward(e, ccw)
        e["c"] += e["out"] * cell / 2
    edges = _collapse_steps(edges, min_edge)
    if len(edges) < 4:
        return None
    poly = Polygon(_unrot(_vertices_from_edges(edges), frame)).buffer(0)
    if poly.is_empty or hasattr(poly, "geoms") or not poly.is_valid:
        return None
    return poly


def exterior_floor_patches(xyz: np.ndarray, cls: np.ndarray | None, footprint: Polygon, floor_z: float,
                           dtm: dict, frame: float, cell: float = 0.1, min_area: float = 1.5,
                           reach: float = 4.0, above_ground: float = 0.06, max_above_floor: float = 0.25):
    if cls is None or len(xyz) == 0 or footprint.is_empty:
        return []
    from shapely import contains_xy

    zone = footprint.buffer(reach, join_style=2).difference(footprint.buffer(0.05, join_style=2))
    m = cls == UPWARD
    P = xyz[m]
    if len(P) < 50:
        return []
    P = P[contains_xy(zone, P[:, 0], P[:, 1])]
    if len(P) < 50:
        return []
    g = dtm_height(dtm, P[:, :2])
    keep = (P[:, 2] > g + above_ground) & (P[:, 2] < floor_z + max_above_floor)
    P = P[keep]
    if len(P) < 50:
        return []
    # distinct elevations: 1 cm histogram peaks supported by >= min_area of cells
    F = _rot(P[:, :2], frame)
    lo = F.min(axis=0) - 1.0
    ij = np.floor((F - lo) / cell).astype(np.int64)
    W, H = ij.max(axis=0) + 2
    lin = ij[:, 1] * W + ij[:, 0]
    order = np.argsort(lin)
    lin_s, z_s = lin[order], P[order, 2]
    uniq, start = np.unique(lin_s, return_index=True)
    zc = np.array([np.median(z_s[a:b]) for a, b in zip(start, np.r_[start[1:], len(z_s)])])
    bins = np.arange(zc.min() - 0.02, zc.max() + 0.03, 0.01)
    hist, edges = np.histogram(zc, bins=bins)
    hs = ndimage.uniform_filter1d(hist.astype(float), 3)
    min_cells = min_area / cell ** 2 * 0.5
    peaks = []
    for k in np.argsort(-hs):
        if hs[k] * 3 < min_cells:
            break
        z0 = (edges[k] + edges[k + 1]) / 2
        if all(abs(z0 - p) > 0.06 for p in peaks):
            peaks.append(float(z0))
    out = []
    for z0 in peaks:
        sel = np.abs(zc - z0) < 0.03
        if sel.sum() < min_cells:
            continue
        mask = np.zeros((H, W), bool)
        u = uniq[sel]
        mask[u // W, u % W] = True
        mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)))
        mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
        lab, n = ndimage.label(mask)
        for k in range(1, n + 1):
            comp = lab == k
            if comp.sum() * cell ** 2 < min_area:
                continue
            poly = rectilinear_outline(comp, cell, lo, frame)
            if poly is None or poly.area < min_area:
                continue
            poly = poly.difference(footprint).buffer(0)
            if hasattr(poly, "geoms"):
                poly = max(poly.geoms, key=lambda q: q.area) if len(poly.geoms) else Polygon()
            if poly.is_empty or poly.area < min_area:
                continue
            inside = sel.copy()
            zz = zc[inside]
            ground = float(np.median(dtm_height(dtm, np.asarray(poly.exterior.coords)[:, :2])))
            out.append({"outline": [list(map(float, p)) for p in poly.exterior.coords[:-1]],
                        "z": float(np.median(zz[np.abs(zz - z0) < 0.03])), "area": float(poly.area),
                        "cells": int(comp.sum()), "height_above_ground": float(z0 - ground),
                        "attached": bool(poly.distance(footprint) < 0.3)})
    return out
