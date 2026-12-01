"""Room / space segmentation: free space inside the footprint bounded by walls (doors closed)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import Polygon
from shapely.ops import unary_union


def segment_rooms(walls, openings_by_wall: dict, footprint: Polygon, cell: float = 0.05,
                  min_area: float = 1.0) -> list[dict]:
    minx, miny, maxx, maxy = footprint.bounds
    lo = np.array([minx - 0.2, miny - 0.2])
    W = int(np.ceil((maxx - minx + 0.4) / cell)) + 1
    H = int(np.ceil((maxy - miny + 0.4) / cell)) + 1
    inside = np.zeros((H, W), np.uint8)
    ext = np.asarray(footprint.exterior.coords)
    cv2.fillPoly(inside, [np.round((ext - lo) / cell).astype(np.int32)], 1)
    blocked = np.zeros((H, W), np.uint8)
    wall_polys = []
    for w in walls:
        a, b = np.asarray(w.start), np.asarray(w.end)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        t = (b - a) / L
        n = np.array([-t[1], t[0]]) * max(w.thickness / 2, cell)
        e = t * max(w.thickness / 2, 0.05)
        quad = np.array([a - e + n, b + e + n, b + e - n, a - e - n])
        wall_polys.append(Polygon(quad))
        cv2.fillPoly(blocked, [np.round((quad - lo) / cell).astype(np.int32)], 1)
    # thin walls must still separate rooms after rasterisation
    blocked = ndimage.binary_dilation(blocked, iterations=1).astype(np.uint8)
    free = (inside == 1) & (blocked == 0)
    free = ndimage.binary_opening(free, iterations=2)
    lab, n = ndimage.label(free)
    rooms = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = (lab[sl] == k)
        area = comp.sum() * cell * cell
        if area < min_area:
            continue
        # grow back the opening/thin-wall margin removed above
        comp = ndimage.binary_dilation(comp, iterations=2) & (blocked[sl] == 0)
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.2, True)[:, 0, :]
        if len(c) < 3:
            continue
        pts = [[float(lo[0] + (sl[1].start + p[0] + 0.5) * cell), float(lo[1] + (sl[0].start + p[1] + 0.5) * cell)]
               for p in c]
        poly = Polygon(pts).buffer(0)
        if poly.is_empty:
            continue
        # undo raster erosion: grow to the wall faces, never through them
        walls_u = unary_union(wall_polys) if wall_polys else None
        grown = poly.buffer(cell * 3, join_style=2)
        if walls_u is not None:
            grown = grown.difference(walls_u)
        grown = grown.intersection(footprint)
        if not grown.is_empty:
            if hasattr(grown, "geoms"):
                grown = max(grown.geoms, key=lambda g: g.intersection(poly).area)
            poly = grown.simplify(0.01, preserve_topology=True)
        if hasattr(poly, "geoms"):
            poly = max(poly.geoms, key=lambda g: g.area)
        rooms.append({"outline": [list(map(float, p)) for p in poly.exterior.coords[:-1]],
                      "area": float(poly.area), "perimeter": float(poly.length)})
    return rooms
