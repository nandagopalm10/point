"""Gather points (+features, classes) for a region from the out-of-core store."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path as MplPath

from ..processing.features import read_features
from ..store.pointstore import PointStore


@dataclass
class RegionPoints:
    xyz: np.ndarray
    normal: np.ndarray | None
    cls: np.ndarray | None
    hag: np.ndarray | None
    rgb: np.ndarray
    planarity: np.ndarray | None = None
    scattering: np.ndarray | None = None

    def __len__(self):
        return len(self.xyz)

    def subset(self, m: np.ndarray) -> "RegionPoints":
        def s(a):
            return None if a is None else a[m]
        return RegionPoints(self.xyz[m], s(self.normal), s(self.cls), s(self.hag), self.rgb[m],
                            s(self.planarity), s(self.scattering))


def polygon_mask(xy: np.ndarray, outline, margin: float = 0.0) -> np.ndarray:
    poly = np.asarray(outline, dtype=np.float64)
    path = MplPath(poly)
    return path.contains_points(xy, radius=margin * (1 if _ccw(poly) else -1))


def _ccw(poly: np.ndarray) -> bool:
    x, y = poly[:, 0], poly[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0


def load_region(store: PointStore, bbox_min, bbox_max, voxel: float, outline=None, margin: float = 0.3,
                with_features: bool = True, zlim=None) -> RegionPoints:
    lo = np.array([bbox_min[0] - margin, bbox_min[1] - margin, -1e9])
    hi = np.array([bbox_max[0] + margin, bbox_max[1] + margin, 1e9])
    if zlim is not None:
        lo[2], hi[2] = zlim
    parts = {k: [] for k in ("xyz", "normal", "cls", "hag", "rgb", "pla", "sca")}
    for leaf in store.leaves_in_box(lo, hi):
        pts, _ = store.read_lod(voxel, leaf["key"])
        m = ((pts["x"] >= lo[0]) & (pts["x"] <= hi[0]) & (pts["y"] >= lo[1]) & (pts["y"] <= hi[1])
             & (pts["z"] >= lo[2]) & (pts["z"] <= hi[2]))
        if not m.any():
            continue
        parts["xyz"].append(store.xyz(pts[m]))
        parts["rgb"].append(store.rgb(pts[m]))
        if with_features:
            f = read_features(store, voxel, leaf["key"])
            parts["normal"].append(f["normal"][m].astype(np.float32))
            parts["hag"].append(f["hag"][m])
            parts["pla"].append(f["planarity"][m].astype(np.float32))
            parts["sca"].append(f["scattering"][m].astype(np.float32))
            cp = store.root / "classes" / str(int(round(voxel * 1000))) / f"{leaf['key']}.npy"
            if cp.exists():
                parts["cls"].append(np.load(cp)[m])

    def cat(k, shape):
        return np.concatenate(parts[k]) if parts[k] else np.zeros(shape)

    rp = RegionPoints(cat("xyz", (0, 3)),
                      cat("normal", (0, 3)) if with_features else None,
                      cat("cls", (0,)).astype(np.uint8) if parts["cls"] else None,
                      cat("hag", (0,)) if with_features else None,
                      cat("rgb", (0, 3)).astype(np.uint8),
                      cat("pla", (0,)) if with_features else None,
                      cat("sca", (0,)) if with_features else None)
    if outline is not None and len(rp):
        rp = rp.subset(polygon_mask(rp.xyz[:, :2], outline, margin))
    return rp
