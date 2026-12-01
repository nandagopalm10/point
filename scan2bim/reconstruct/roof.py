"""Roof plane reconstruction: sequential RANSAC on non-vertical planar evidence above the walls."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon

from ..processing.scene import DOWNWARD, SLOPED, UPWARD
from .regionpts import RegionPoints, polygon_mask


@dataclass
class RoofPlane:
    normal: np.ndarray      # unit, nz > 0
    d: float                # n.x + d = 0
    outline_xy: list        # [[x,y],...]
    vertices: list          # [[x,y,z],...] on the plane
    npts: int
    rms: float
    slope_deg: float
    seen_from: str          # above | below
    ridges: list = field(default_factory=list)
    inliers: np.ndarray | None = None

    def z_at(self, xy: np.ndarray) -> np.ndarray:
        n = self.normal
        return -(n[0] * xy[:, 0] + n[1] * xy[:, 1] + self.d) / n[2]


def _plane_outline(xy: np.ndarray, cell: float = 0.1, min_area: float = 0.8):
    lo = xy.min(axis=0) - cell
    idx = np.floor((xy - lo) / cell).astype(int)
    W, H = idx.max(axis=0) + 2
    img = np.zeros((H, W), np.uint8)
    img[idx[:, 1], idx[:, 0]] = 1
    img = ndimage.binary_closing(img, structure=np.ones((3, 3)), iterations=2)
    img = ndimage.binary_fill_holes(img).astype(np.uint8)
    lab, n = ndimage.label(img)
    if n == 0:
        return None
    sizes = ndimage.sum(img, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    comp = (lab == k).astype(np.uint8)
    if comp.sum() * cell * cell < min_area:
        return None
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.5, True)[:, 0, :]
    if len(c) < 3:  # a thin sliver collapses to a line: not a roof outline
        return None
    return [[float(lo[0] + (p[0] + 0.5) * cell), float(lo[1] + (p[1] + 0.5) * cell)] for p in c]


def reconstruct_roof(pts: RegionPoints, footprint: Polygon, wall_top: float, eaves: float = 1.2,
                     max_planes: int = 40, min_pts: int = 120, dist: float = 0.03,
                     denoise: bool = False, normal_check: bool = False) -> list[RoofPlane]:
    import open3d as o3d
    try:  # reproducible plane detection: same scan -> same model
        o3d.utility.random.seed(0)
    except AttributeError:
        pass

    outline = list(footprint.buffer(eaves).exterior.coords)
    inside = polygon_mask(pts.xyz[:, :2], outline)
    cand = inside & np.isin(pts.cls, (SLOPED, UPWARD, DOWNWARD)) & (pts.xyz[:, 2] > wall_top - 1.0)
    xyz = pts.xyz[cand]
    nrm = pts.normal[cand]
    # roof noise (optional, off by default: on the reference comparison it removed the
    # underside points the sloped-ceiling step needs - ceiling agreement 0.79 -> 0.52): isolated returns (birds, wires, vegetation edges, mixed pixels) removed by
    # statistical (20 neighbours, 2.5 sigma) and radius (>= 5 neighbours in 15 cm) filters
    if denoise and len(xyz) > 200:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        _, i1 = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
        pc = pc.select_by_index(i1)
        _, i2 = pc.remove_radius_outlier(nb_points=5, radius=0.15)
        keep = np.asarray(i1)[np.asarray(i2)]
        xyz, nrm = xyz[keep], nrm[keep]
    planes: list[RoofPlane] = []
    rest = np.arange(len(xyz))
    for _ in range(max_planes):
        if len(rest) < min_pts:
            break
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz[rest]))
        model, inl = pcd.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=1500)
        inl = np.asarray(inl)
        if len(inl) < min_pts:
            break
        n = np.asarray(model[:3], float)
        d = float(model[3])
        nn = np.linalg.norm(n)
        n, d = n / nn, d / nn
        if n[2] < 0:
            n, d = -n, -d
        members = rest[inl]
        # normal consistency (optional, off by default - see denoise): inliers whose surface normal disagrees with the plane (> 25 deg:
        # wall / edge / clutter points that happen to lie on it) are not members; they stay
        # available for other planes
        agree = np.abs(nrm[members] @ n) > np.cos(np.radians(25.0))
        if normal_check and agree.sum() >= min_pts:
            members = members[agree]
        rest = np.setdiff1d(rest, members, assume_unique=True)
        if n[2] < 0.15:  # near-vertical: a wall or gable, not roof
            continue
        # keep the largest spatially connected part only
        p = xyz[members]
        outline_xy = _plane_outline(p[:, :2])
        if outline_xy is None:
            continue
        poly = np.asarray(outline_xy)
        zz = -(n[0] * poly[:, 0] + n[1] * poly[:, 1] + d) / n[2]
        res = p @ n + d
        seen = "below" if np.mean(nrm[members] @ n < 0) > 0.5 else "above"
        planes.append(RoofPlane(n, d, outline_xy, np.column_stack((poly, zz)).tolist(), int(len(members)),
                                float(np.sqrt(np.mean(res ** 2))), float(np.degrees(np.arccos(min(n[2], 1.0)))),
                                seen, inliers=p))
    _ridges(planes)
    return planes


def _ridges(planes: list[RoofPlane], max_gap: float = 0.4) -> None:
    """Intersection lines of adjacent roof planes -> ridge (convex) or valley (concave)."""
    for i, a in enumerate(planes):
        pa = Polygon(a.outline_xy).buffer(0)
        for j in range(i + 1, len(planes)):
            b = planes[j]
            pb = Polygon(b.outline_xy).buffer(0)
            if pa.distance(pb) > max_gap:
                continue
            direction = np.cross(a.normal, b.normal)
            if np.linalg.norm(direction) < 0.05:
                continue
            seg = pa.buffer(max_gap).intersection(pb.buffer(max_gap))
            if seg.is_empty:
                continue
            c = np.asarray(seg.centroid.coords[0])
            # point on both planes near the shared region
            A = np.array([a.normal, b.normal, direction])
            rhs = np.array([-a.d, -b.d, direction @ np.r_[c, 0.0]])
            try:
                p0 = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                continue
            dvec = direction / np.linalg.norm(direction)
            # convex (ridge) if the line is above both planes' centroids
            za = np.mean(np.asarray(a.vertices)[:, 2])
            zb = np.mean(np.asarray(b.vertices)[:, 2])
            kind = "ridge" if p0[2] >= max(za, zb) - 0.05 else "valley"
            ext = seg.minimum_rotated_rectangle.length / 2 if hasattr(seg, "length") else 1.0
            line = {"with": j, "kind": kind, "point": p0.tolist(), "direction": dvec.tolist(),
                    "half_length": float(ext)}
            a.ridges.append(line)
            b.ridges.append({**line, "with": i})
