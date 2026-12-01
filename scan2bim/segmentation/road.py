"""Learned road / paving classifier for the ground around the buildings.

Labels (no reference model contains roads here, so they come from the scan itself):
the land-cover rule (``reconstruct.site.classify_cover``: micro-roughness + colour contrast)
labels 25 cm ground cells; only *confident* cells are kept - paved areas and lawn / bare
ground each eroded by ``erode_m`` so class borders, shadows and mixed cells are ignored.
PTv3 (S3DIS backbone) is then trained on the 5 cm ground points with two classes,
``road`` (roads, drives, paths, paved yards) and ``ground``; spatial tiles are held out.
At inference every ground point is classified (also the cells the rule left uncertain)
and the per-cell majority gives the road mask the paving elements are built from.

  build_road_labels(job)    -> job/finetune/labels_road/T###.npz (+ _tiles.json)
  train via finetune(..., classes=ROAD_CLASSES, labels_dir="labels_road", block=8, step=6)
  road_mask(job, model)     -> (mask, cell, origin) on the ground-cell grid
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .finetune import IGNORE

ROAD_CLASSES = ["road", "ground"]


def _site_grids(store):
    from ..processing.features import load_dtm
    from ..reconstruct.site import _observed_ground, classify_cover, fill_heights, ground_cells
    dtm = load_dtm(store.root / "dtm.npz")
    observed, _ = _observed_ground(store, dtm)
    obs = ndimage.binary_fill_holes(ndimage.binary_dilation(observed > 0, iterations=2))
    g = ground_cells(store, dtm)
    f = int(round(dtm["cell"] / g["cell"]))
    g["n"] = np.where(np.kron(observed > 0, np.ones((f, f), bool)), g["n"], 0)
    g["z"] = fill_heights(g, np.kron(obs, np.ones((f, f), bool)))
    return dtm, g, classify_cover(g)


def _footprint_mask(job: Path, g: dict, pad: float = 0.3) -> np.ndarray:
    from matplotlib.path import Path as MplPath
    from shapely.geometry import Polygon
    H, W = g["shape"]
    ox, oy = g["origin"]
    c = g["cell"]
    yy, xx = np.mgrid[0:H, 0:W]
    pts = np.column_stack([ox + (xx.ravel() + 0.5) * c, oy + (yy.ravel() + 0.5) * c])
    m = np.zeros(H * W, bool)
    for r in json.load(open(job / "regions.json")):
        if r["kind"] != "building":
            continue
        p = Polygon(r["outline"]).buffer(pad)
        lo, hi = np.asarray(p.bounds[:2]), np.asarray(p.bounds[2:])
        sel = (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
        idx = np.flatnonzero(sel)
        m[idx[MplPath(np.asarray(p.exterior.coords)).contains_points(pts[idx])]] = True
    return m.reshape(H, W)


def ground_points(store, dtm: dict, voxel: float = 0.05, band=(-0.1, 0.3)):
    """All points within ``band`` of the DTM (ground, kerbs, low paving edges) at ``voxel``."""
    H, W = dtm["shape"]
    c0 = dtm["cell"]
    ox, oy = dtm["origin"]
    zd = np.asarray(dtm["z"], float)
    X, RGB = [], []
    for leaf in store.leaves:
        try:
            pts, _ = store.read_lod(voxel, leaf["key"])
        except FileNotFoundError:
            continue
        if len(pts) == 0:
            continue
        x, y, z = pts["x"].astype(float), pts["y"].astype(float), pts["z"].astype(float)
        zb = ndimage.map_coordinates(zd, [np.clip((y - oy) / c0 - 0.5, 0, H - 1), np.clip((x - ox) / c0 - 0.5, 0, W - 1)],
                                     order=1, mode="nearest")
        m = (z - zb > band[0]) & (z - zb < band[1])
        if m.any():
            X.append(np.column_stack([x[m], y[m], z[m]]))
            RGB.append(np.column_stack([pts["r"][m], pts["g"][m], pts["b"][m]]).astype(np.uint8))
    return (np.vstack(X), np.vstack(RGB)) if X else (np.zeros((0, 3)), np.zeros((0, 3), np.uint8))


def build_road_labels(job: Path, tile: float = 20.0, erode_m: float = 0.5, holdout_every: int = 6,
                      progress=print) -> dict:
    from ..reconstruct.site import BARE, LAWN, PAVED
    from ..store.pointstore import PointStore
    from .semantic import _normals

    store = PointStore(job / "store")
    dtm, g, cover = _site_grids(store)
    fp = _footprint_mask(job, g)
    k = max(int(round(erode_m / g["cell"])), 1)
    road = ndimage.binary_erosion(cover == PAVED, iterations=k) & ~fp
    grd = ndimage.binary_erosion((cover == LAWN) | (cover == BARE), iterations=k) & ~fp
    cell_lab = np.full(cover.shape, IGNORE, np.uint8)
    cell_lab[road] = 0
    cell_lab[grd] = 1
    X, RGB = ground_points(store, dtm)
    ox, oy = g["origin"]
    H, W = g["shape"]
    ix = np.clip(((X[:, 0] - ox) / g["cell"]).astype(int), 0, W - 1)
    iy = np.clip(((X[:, 1] - oy) / g["cell"]).astype(int), 0, H - 1)
    keep = ~fp[iy, ix]
    X, RGB, ix, iy = X[keep], RGB[keep], ix[keep], iy[keep]
    lab = cell_lab[iy, ix]
    out = job / "finetune" / "labels_road"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("T*.npz"):
        f.unlink()
    tx = np.floor((X[:, 0] - X[:, 0].min()) / tile).astype(int)
    ty = np.floor((X[:, 1] - X[:, 1].min()) / tile).astype(int)
    tiles, holdout = [], []
    n = 0
    for key in sorted(set(zip(tx.tolist(), ty.tolist()))):
        m = (tx == key[0]) & (ty == key[1])
        y_ = lab[m]
        nr, ng = int((y_ == 0).sum()), int((y_ == 1).sum())
        if m.sum() < 2000 or nr + ng < 1000:
            continue
        tid = f"T{n:03d}"
        n += 1
        xyz = X[m]
        vp = np.array([xyz[:, 0].mean(), xyz[:, 1].mean(), xyz[:, 2].max() + 5.0])
        np.savez_compressed(out / f"{tid}.npz", xyz=xyz.astype(np.float32), rgb=RGB[m],
                            normal=_normals(xyz, vp).astype(np.float16), label=y_)
        tiles.append({"tile": tid, "points": int(m.sum()), "road": nr, "ground": ng})
        if nr > 500 and ng > 500 and len([t for t in tiles if t["road"] > 500 and t["ground"] > 500]) % holdout_every == 0:
            holdout.append(tid)
        progress(f"road labels {tid}: {m.sum()} pts, road {nr}, ground {ng}")
    info = {"tiles": tiles, "holdout": holdout, "cell": g["cell"], "erode_m": erode_m,
            "rule": "classify_cover (micro-roughness + colour contrast), confident cells only"}
    (out / "_tiles.json").write_text(json.dumps(info, indent=1))
    return info


def road_mask(job: Path, model: str = "road_site", min_votes: int = 3, progress=print):
    """Per ground cell: majority of the learned per-point road / ground labels."""
    from ..store.pointstore import PointStore
    from .ptv3_runner import PTv3Segmenter
    from .semantic import segment_region

    store = PointStore(job / "store")
    dtm, g, cover = _site_grids(store)
    fp = _footprint_mask(job, g)
    X, RGB = ground_points(store, dtm)
    seg = PTv3Segmenter(model)
    ox, oy = g["origin"]
    H, W = g["shape"]
    votes = np.zeros((2, H, W), np.int32)
    # 30 m tiles keep memory bounded on large sites
    tx = np.floor((X[:, 0] - X[:, 0].min()) / 30.0).astype(int)
    ty = np.floor((X[:, 1] - X[:, 1].min()) / 30.0).astype(int)
    keys = sorted(set(zip(tx.tolist(), ty.tolist())))
    for i, key in enumerate(keys):
        m = (tx == key[0]) & (ty == key[1])
        if m.sum() < 500:
            continue
        lab, conf = segment_region(seg, X[m].astype(np.float64), RGB[m].astype(np.float32))
        ix = np.clip(((X[m, 0] - ox) / g["cell"]).astype(int), 0, W - 1)
        iy = np.clip(((X[m, 1] - oy) / g["cell"]).astype(int), 0, H - 1)
        for c in (0, 1):
            s = lab == c
            np.add.at(votes[c], (iy[s], ix[s]), 1)
        progress(f"road inference tile {i + 1}/{len(keys)}")
    del seg
    tot = votes.sum(axis=0)
    mask = (votes[0] > votes[1]) & (tot >= min_votes) & ~fp
    return {"mask": mask, "g": g, "cover": cover, "votes": votes}


if __name__ == "__main__":
    import sys
    job = Path(sys.argv[1])
    print(json.dumps({k: v for k, v in build_road_labels(job, progress=lambda m: print(m, flush=True)).items()
                      if k != "tiles"}, indent=1))
