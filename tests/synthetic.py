"""Synthetic scan of a building with known ground truth, for measurable accuracy tests.

The building: exterior walls 0.25 m, an interior partition 0.12 m, one door and two
windows, floor slab and ceiling.  Surfaces are sampled like a terrestrial scanner
(observed faces only, ~1 cm spacing, Gaussian range noise) with normals facing the
observer.  Ground truth is returned alongside the cloud.
"""
from __future__ import annotations

import numpy as np

TRUTH = {
    "floor_z": 0.0,
    "ceiling_z": 2.8,
    "ext_thickness": 0.25,
    "int_thickness": 0.12,
    # outer footprint 10 x 7 m, origin at (100, 200)
    "origin": (100.0, 200.0),
    "size": (10.0, 7.0),
    "partition_x": 6.0,  # interior wall centreline (local x)
    "door": {"wall": "partition", "offset": 2.5, "width": 0.9, "height": 2.1},
    "windows": [{"wall": "south", "offset": 2.0, "width": 1.2, "height": 1.2, "sill": 0.9},
                {"wall": "south", "offset": 6.8, "width": 1.5, "height": 1.2, "sill": 0.9}],
}


def _plane(origin, u, v, w, h, step, rng, noise, normal, holes=()):
    us = np.arange(0, w, step) + step / 2
    vs = np.arange(0, h, step) + step / 2
    U, V = np.meshgrid(us, vs)
    U, V = U.ravel(), V.ravel()
    keep = np.ones(len(U), bool)
    for (a0, a1, b0, b1) in holes:
        keep &= ~((U > a0) & (U < a1) & (V > b0) & (V < b1))
    U, V = U[keep], V[keep]
    U += rng.uniform(-step / 2, step / 2, len(U))
    V += rng.uniform(-step / 2, step / 2, len(V))
    p = np.asarray(origin) + np.outer(U, u) + np.outer(V, v)
    p += np.outer(rng.normal(0, noise, len(p)), normal)
    n = np.tile(normal, (len(p), 1))
    return p, n


def make_building(step: float = 0.01, noise: float = 0.002, seed: int = 0):
    rng = np.random.default_rng(seed)
    T = TRUTH
    ox, oy = T["origin"]
    W, D = T["size"]
    te, ti = T["ext_thickness"], T["int_thickness"]
    H = T["ceiling_z"]
    ex, ey, ez = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    P, N, C = [], [], []

    def add(p, n, color):
        P.append(p)
        N.append(n)
        C.append(np.tile(color, (len(p), 1)))

    win_holes = [(w["offset"], w["offset"] + w["width"], w["sill"], w["sill"] + w["height"]) for w in T["windows"]]
    # exterior faces (seen from outside)
    add(*_plane((ox, oy, 0), ex, ez, W, H, step, rng, noise, -ey, win_holes), (200, 190, 170))      # south outer
    add(*_plane((ox, oy + D, 0), ex, ez, W, H, step, rng, noise, ey), (200, 190, 170))              # north outer
    add(*_plane((ox, oy, 0), ey, ez, D, H, step, rng, noise, -ex), (200, 190, 170))                 # west outer
    add(*_plane((ox + W, oy, 0), ey, ez, D, H, step, rng, noise, ex), (200, 190, 170))              # east outer
    # interior faces (seen from inside)
    iw, idp = W - 2 * te, D - 2 * te
    inner_holes = [(a - te, b - te, c, d) for (a, b, c, d) in win_holes]
    add(*_plane((ox + te, oy + te, 0), ex, ez, iw, H, step, rng, noise, ey, inner_holes), (230, 230, 225))
    add(*_plane((ox + te, oy + D - te, 0), ex, ez, iw, H, step, rng, noise, -ey), (230, 230, 225))
    add(*_plane((ox + te, oy + te, 0), ey, ez, idp, H, step, rng, noise, ex), (230, 230, 225))
    add(*_plane((ox + W - te, oy + te, 0), ey, ez, idp, H, step, rng, noise, -ex), (230, 230, 225))
    # window reveals (jambs/sill/head inside the wall thickness)
    for w in T["windows"]:
        x0, x1, z0, z1 = ox + w["offset"], ox + w["offset"] + w["width"], w["sill"], w["sill"] + w["height"]
        add(*_plane((x0, oy, z0), ey, ez, te, z1 - z0, step, rng, noise, ex), (210, 210, 210))
        add(*_plane((x1, oy, z0), ey, ez, te, z1 - z0, step, rng, noise, -ex), (210, 210, 210))
        add(*_plane((x0, oy, z0), ex, ey, x1 - x0, te, step, rng, noise, ez), (210, 210, 210))
        add(*_plane((x0, oy, z1), ex, ey, x1 - x0, te, step, rng, noise, -ez), (210, 210, 210))
    # partition wall (both faces seen) with door
    px = ox + T["partition_x"]
    d = T["door"]
    door_hole = [(d["offset"] - te, d["offset"] - te + d["width"], -1, d["height"])]
    add(*_plane((px - ti / 2, oy + te, 0), ey, ez, idp, H, step, rng, noise, -ex, door_hole), (235, 235, 230))
    add(*_plane((px + ti / 2, oy + te, 0), ey, ez, idp, H, step, rng, noise, ex, door_hole), (235, 235, 230))
    y0 = oy + d["offset"]
    add(*_plane((px - ti / 2, y0, 0), ex, ez, ti, d["height"], step, rng, noise, ey), (180, 150, 120))
    add(*_plane((px - ti / 2, y0 + d["width"], 0), ex, ez, ti, d["height"], step, rng, noise, -ey), (180, 150, 120))
    add(*_plane((px - ti / 2, y0, d["height"]), ex, ey, ti, d["width"], step, rng, noise, -ez), (180, 150, 120))
    # floor and ceiling inside (minus partition footprint)
    for (xa, xb) in ((ox + te, px - ti / 2), (px + ti / 2, ox + W - te)):
        add(*_plane((xa, oy + te, 0), ex, ey, xb - xa, idp, step * 1.5, rng, noise, ez), (150, 140, 130))
        add(*_plane((xa, oy + te, H), ex, ey, xb - xa, idp, step * 1.5, rng, noise, -ez), (245, 245, 245))
    # door threshold floor strip
    add(*_plane((px - ti / 2, y0, 0), ex, ey, ti, d["width"], step, rng, noise, ez), (150, 140, 130))
    # ground around the building (terrain)
    g, gn = _plane((ox - 4, oy - 4, -0.0), ex, ey, W + 8, D + 8, step * 4, rng, noise, ez)
    out = ~((g[:, 0] > ox) & (g[:, 0] < ox + W) & (g[:, 1] > oy) & (g[:, 1] < oy + D))
    add(g[out], gn[out], (110, 130, 90))
    # a table inside room 1: top + legs (interior object)
    tx, ty = ox + 2.0, oy + 3.5
    add(*_plane((tx, ty, 0.75), ex, ey, 1.2, 0.8, step, rng, noise, ez), (120, 80, 50))
    for lx, ly in ((0.05, 0.05), (1.1, 0.05), (0.05, 0.7), (1.1, 0.7)):
        add(*_plane((tx + lx, ty + ly, 0), ex, ez, 0.05, 0.75, step, rng, noise, -ey), (120, 80, 50))
    xyz = np.concatenate(P)
    nrm = np.concatenate(N)
    rgb = np.concatenate(C).astype(np.uint8)
    return xyz, rgb, nrm


def write_las(path, xyz, rgb, compressed=False):
    import laspy

    hdr = laspy.LasHeader(point_format=3, version="1.4")
    hdr.scales = np.array([0.0005, 0.0005, 0.0005])
    hdr.offsets = np.floor(xyz.min(axis=0))
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.red, las.green, las.blue = (rgb[:, k].astype(np.uint16) * 257 for k in range(3))
    las.intensity = np.full(len(xyz), 30000, np.uint16)
    las.write(str(path))


def write_e57(path, xyz, rgb):
    import pye57

    e = pye57.E57(str(path), mode="w")
    e.write_scan_raw({"cartesianX": xyz[:, 0], "cartesianY": xyz[:, 1], "cartesianZ": xyz[:, 2],
                      "colorRed": rgb[:, 0], "colorGreen": rgb[:, 1], "colorBlue": rgb[:, 2],
                      "intensity": np.full(len(xyz), 0.5)}, name="synthetic")
    e.close()


if __name__ == "__main__":
    import sys
    x, c, n = make_building()
    write_las(sys.argv[1] if len(sys.argv) > 1 else "synthetic.las", x, c)
    print(len(x), "points")
