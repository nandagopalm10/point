"""Scene understanding: geometric point classes and building region detection.

Point classes (uint8) at the analysis resolution:
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from ..store.pointstore import PointStore, sparse_add
from .features import read_features

UNKNOWN, GROUND, VEGETATION, VERTICAL, UPWARD, DOWNWARD, SLOPED, CLUTTER = range(8)
CLASS_NAMES = ["unknown", "ground", "vegetation", "vertical", "upward", "downward", "sloped", "clutter"]


def classify(feat: dict, rgb: np.ndarray | None = None) -> np.ndarray:
    n = feat["normal"].astype(np.float32)
    pla = feat["planarity"].astype(np.float32)
    sca = feat["scattering"].astype(np.float32)
    hag = feat["hag"]
    nz = n[:, 2]
    cls = np.full(len(hag), CLUTTER, np.uint8)
    planar = (pla > 0.45) & (sca < 0.08)
    vertical = planar & (np.abs(nz) < 0.22)
    up = planar & (nz > 0.92)
    down = planar & (nz < -0.92)
    sloped = planar & (np.abs(nz) >= 0.22) & (np.abs(nz) <= 0.92)
    cls[vertical] = VERTICAL
    cls[up] = UPWARD
    cls[down] = DOWNWARD
    cls[sloped] = SLOPED
    cls[up & (np.abs(hag) < 0.20)] = GROUND
    veg = (~planar) & (sca > 0.12) & (hag > 0.25)
    if rgb is not None:
        r, g, b = (rgb[:, k].astype(np.float32) for k in range(3))
        green = (g > r * 1.04) & (g > b * 1.04)
        veg |= (~planar | (pla < 0.6)) & green & (hag > 0.25)
    cls[veg] = VEGETATION
    if "noise" in feat:   # isolated returns (adaptive density test in the feature stage)
        cls[np.asarray(feat["noise"], bool)] = UNKNOWN
    return cls


@dataclass
class Region:
    id: str
    kind: str                # building | freestanding_wall
    outline: list            # [[x,y],...] local coords (raster contour, simplified)
    bbox_min: list
    bbox_max: list
    area: float
    wall_pixels: int
    orientation: float = 0.0  # dominant wall direction (radians, [0, pi/2))
    ground_z: float = 0.0
    top_z: float = 0.0
    evidence: dict = field(default_factory=dict)


def dominant_orientation(normals_xy: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    """Manhattan frame azimuth in [0, pi/2) from wall normals, plus peak sharpness (0..1)."""
    if len(normals_xy) == 0:
        return 0.0, 0.0
    ang = np.mod(np.arctan2(normals_xy[:, 1], normals_xy[:, 0]), np.pi / 2)
    w = np.ones(len(ang)) if weights is None else weights
    bins = 360
    h, e = np.histogram(ang, bins=bins, range=(0, np.pi / 2), weights=w)
    # circular smoothing
    hs = ndimage.gaussian_filter1d(h.astype(float), 2, mode="wrap")
    k = int(np.argmax(hs))
    # refine by weighted circular mean in the +-2 deg window
    win = np.deg2rad(2.0)
    c = e[k] + (e[1] - e[0]) / 2
    d = np.angle(np.exp(1j * 4 * (ang - c))) / 4
    m = np.abs(d) < win
    if m.any():
        c = c + np.average(d[m], weights=w[m])
    sharp = float(w[m].sum() / max(w.sum(), 1e-9)) if m.any() else 0.0
    return float(np.mod(c, np.pi / 2)), sharp


def scene_rasters(store: PointStore, voxel: float = 0.05, cell: float = 0.10, band=(0.3, 2.6)):
    """Stream all leaves once: per-point classes + wall-evidence raster + class histogram."""
    lo = np.asarray(store.index["bounds_min"])
    hi = np.asarray(store.index["bounds_max"])
    W = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
    H = int(np.ceil((hi[1] - lo[1]) / cell)) + 1
    wall = np.zeros(H * W, np.uint32)
    occ = np.zeros(H * W, np.uint32)
    veg = np.zeros(H * W, np.uint32)
    counts = np.zeros(len(CLASS_NAMES), np.int64)
    cls_dir = store.root / "classes" / str(int(round(voxel * 1000)))
    cls_dir.mkdir(parents=True, exist_ok=True)
    for leaf in store.leaves:
        pts, _ = store.read_lod(voxel, leaf["key"])
        feat = read_features(store, voxel, leaf["key"])
        cls = classify(feat, store.rgb(pts))
        np.save(cls_dir / f"{leaf['key']}.npy", cls)
        counts += np.bincount(cls, minlength=len(CLASS_NAMES))
        ix = ((pts["x"] - lo[0]) / cell).astype(np.int64)
        iy = ((pts["y"] - lo[1]) / cell).astype(np.int64)
        lin = iy * W + ix
        hag = feat["hag"]
        m = (cls == VERTICAL) & (hag > band[0]) & (hag < band[1])
        sparse_add(wall, lin[m])
        sparse_add(occ, lin)
        sparse_add(veg, lin[cls == VEGETATION])
    return {"origin": lo[:2].tolist(), "cell": cell, "shape": [H, W],
            "wall": wall.reshape(H, W), "occ": occ.reshape(H, W), "veg": veg.reshape(H, W),
            "class_counts": {CLASS_NAMES[i]: int(c) for i, c in enumerate(counts)}}


def _disk(r_px: int) -> np.ndarray:
    y, x = np.ogrid[-r_px:r_px + 1, -r_px:r_px + 1]
    return (x * x + y * y) <= r_px * r_px


def _outline(comp: np.ndarray, ox: float, oy: float, cell: float, eps_px: float = 1.0) -> list:
    cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    cnt = cv2.approxPolyDP(cnt, eps_px, True)[:, 0, :]
    return [[ox + (p[0] + 0.5) * cell, oy + (p[1] + 0.5) * cell] for p in cnt]


def detect_regions(rasters: dict, store: PointStore | None = None, voxel: float = 0.05,
                   min_building_area: float = 8.0) -> list[Region]:
    """Buildings = wall evidence that encloses space; everything else = free-standing walls.

    Enclosed space survives a morphological opening with a ~0.8 m disk while thin
    linear structures (site walls, fences) do not, which separates compound walls
    from the buildings they touch.
    """
    cell = rasters["cell"]
    ox, oy = rasters["origin"]
    wall = rasters["wall"]
    mask = wall >= 6
    mask = ndimage.binary_opening(mask, iterations=1) | (wall >= 20)
    joined = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=int(round(1.0 / cell)))
    filled = ndimage.binary_fill_holes(joined)
    core = ndimage.binary_opening(filled, structure=_disk(int(round(0.8 / cell))))
    lab, _ = ndimage.label(core)
    regions: list[Region] = []
    claimed = np.zeros_like(mask)
    margin = _disk(int(round(0.35 / cell)))
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        pad = int(round(0.5 / cell)) + 2
        ys = slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, mask.shape[0]))
        xs = slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, mask.shape[1]))
        comp = ndimage.binary_dilation(lab[ys, xs] == i, structure=margin)
        area = float(comp.sum() * cell * cell)
        wpx = int((mask[ys, xs] & comp).sum())
        if area < min_building_area or wpx * cell < 4.0:
            continue
        claimed[ys, xs] |= comp
        outline = _outline(comp, ox + xs.start * cell, oy + ys.start * cell, cell)
        pts = np.asarray(outline)
        regions.append(Region(id=f"B{len(regions)+1:03d}", kind="building", outline=outline,
                              bbox_min=pts.min(axis=0).tolist(), bbox_max=pts.max(axis=0).tolist(),
                              area=area, wall_pixels=wpx,
                              evidence={"fill_ratio": area / max(wpx * cell * cell, 1e-9)}))
    rest = mask & ~claimed
    rest = ndimage.binary_closing(rest, structure=np.ones((3, 3)), iterations=3)
    lab2, _ = ndimage.label(rest, structure=np.ones((3, 3)))
    nfw = 0
    for i, sl in enumerate(ndimage.find_objects(lab2), start=1):
        if sl is None:
            continue
        comp = lab2[sl] == i
        ys, xs = np.nonzero(comp)
        length = float(np.hypot(np.ptp(xs) + 1, np.ptp(ys) + 1) * cell)
        if length < 2.0:
            continue
        nfw += 1
        outline = _outline(comp, ox + sl[1].start * cell, oy + sl[0].start * cell, cell)
        pts = np.asarray(outline)
        regions.append(Region(id=f"F{nfw:03d}", kind="freestanding_wall", outline=outline,
                              bbox_min=pts.min(axis=0).tolist(), bbox_max=pts.max(axis=0).tolist(),
                              area=float(comp.sum() * cell * cell), wall_pixels=int(comp.sum()),
                              evidence={"extent": length}))
    return regions


def save_regions(regions: list[Region], path: Path) -> None:
    path.write_text(json.dumps([r.__dict__ for r in regions], indent=1))


def load_regions(path: Path) -> list[Region]:
    return [Region(**r) for r in json.loads(path.read_text())]
