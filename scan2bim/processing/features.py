"""Per-point geometric features computed out-of-core, leaf by leaf with a halo.

For a working resolution (e.g. 5 cm) every leaf gets ``features/<mm>/<leaf>.npz``:
  normal (n,3) f2, planarity/linearity/scattering (n,) f2, hag (n,) f4 (height above ground)
Ground (DTM) is estimated globally on a coarse raster first (it is small).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..store.pointstore import PointStore

HALO = 0.30


# ------------------------------------------------------------------ terrain
def build_dtm(store: PointStore, cell: float = 0.5, out: Path | None = None) -> dict:
    """Digital terrain model: low-percentile z per cell -> morphological opening -> hole fill.

    Opening with a window larger than buildings removes roofs/canopies; cells under
    large buildings are filled by interpolation from surrounding ground.
    """
    lo = np.asarray(store.index["bounds_min"])
    hi = np.asarray(store.index["bounds_max"])
    W = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
    H = int(np.ceil((hi[1] - lo[1]) / cell)) + 1
    zmin = np.full(H * W, np.inf)
    for leaf in store.leaves:
        pts, _ = store.read_lod(0.05, leaf["key"])
        ix = ((pts["x"] - lo[0]) / cell).astype(np.int64)
        iy = ((pts["y"] - lo[1]) / cell).astype(np.int64)
        np.minimum.at(zmin, iy * W + ix, pts["z"].astype(np.float64))
    zmin = zmin.reshape(H, W)
    valid = np.isfinite(zmin)
    z = np.where(valid, zmin, np.nan)
    # grey opening on valid cells (fill nan with +inf for erosion behaviour)
    big = np.where(valid, z, np.nanmax(z[valid]) if valid.any() else 0)
    win = max(3, int(round(12.0 / cell)) | 1)
    opened = ndimage.grey_opening(big, size=(win, win))
    # cells far above the opened surface are objects, not ground
    ground = valid & (z - opened < 0.35)
    gz = np.where(ground, z, np.nan)
    # fill gaps (building footprints, occlusions) by nearest ground value then smooth
    if ground.any():
        idx = ndimage.distance_transform_edt(~ground, return_distances=False, return_indices=True)
        filled = gz[idx[0], idx[1]]
    else:
        filled = np.zeros_like(z)
    filled = ndimage.median_filter(filled, size=5)
    dtm = {"origin": lo[:2].tolist(), "cell": cell, "shape": [H, W], "z": filled.astype(np.float32),
           "ground_mask": ground}
    if out is not None:
        np.savez_compressed(out, z=dtm["z"], ground_mask=ground, origin=lo[:2], cell=cell)
    return dtm


def load_dtm(path: Path) -> dict:
    d = np.load(path)
    return {"origin": d["origin"].tolist(), "cell": float(d["cell"]), "shape": list(d["z"].shape),
            "z": d["z"], "ground_mask": d["ground_mask"]}


def dtm_height(dtm: dict, xy: np.ndarray) -> np.ndarray:
    H, W = dtm["shape"]
    ix = np.clip(((xy[:, 0] - dtm["origin"][0]) / dtm["cell"]).astype(np.int64), 0, W - 1)
    iy = np.clip(((xy[:, 1] - dtm["origin"][1]) / dtm["cell"]).astype(np.int64), 0, H - 1)
    return dtm["z"][iy, ix]


# ------------------------------------------------------------------ features
def _eigen_features(xyz: np.ndarray, query_idx: np.ndarray, radius: float, max_nn: int = 30):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    cov = np.asarray(pcd.covariances)[query_idx]
    w, v = np.linalg.eigh(cov)  # ascending
    w = np.clip(w, 1e-12, None)
    l1, l2, l3 = w[:, 2], w[:, 1], w[:, 0]
    normal = v[:, :, 0]
    lin = (l1 - l2) / l1
    pla = (l2 - l3) / l1
    sca = l3 / l1
    _eigen_features.sigma = np.sqrt(l3).astype(np.float32)   # local plane residual (noise) per point
    return normal.astype(np.float32), pla.astype(np.float32), lin.astype(np.float32), sca.astype(np.float32)


def _leaf_features(root: str, key: str, voxel: float, radius: float, dtm_path: str,
                   neighbour_keys: list[str]) -> str:
    store = PointStore(root)
    out = Path(root) / "features" / str(int(round(voxel * 1000))) / f"{key}.npz"
    if out.exists():
        return key
    pts, _ = store.read_lod(voxel, key)
    xyz = store.xyz(pts)
    lo, hi = xyz.min(axis=0) - HALO, xyz.max(axis=0) + HALO
    halo = [xyz]
    for nk in neighbour_keys:
        q, _ = store.read_lod(voxel, nk)
        m = ((q["x"] >= lo[0]) & (q["x"] <= hi[0]) & (q["y"] >= lo[1]) & (q["y"] <= hi[1])
             & (q["z"] >= lo[2]) & (q["z"] <= hi[2]))
        if m.any():
            halo.append(store.xyz(q[m]))
    allxyz = np.concatenate(halo)
    normal, pla, lin, sca = _eigen_features(allxyz, np.arange(len(xyz)), radius)
    sigma = _eigen_features.sigma
    # adaptive isolation test: a point is noise only when it has far fewer neighbours than
    # is typical for this leaf (thin frames / rails / pipes keep neighbours along their length)
    from scipy.spatial import cKDTree
    nb_count = cKDTree(allxyz).query_ball_point(xyz, r=radius, return_length=True).astype(np.int32)
    typical = float(np.median(nb_count)) if len(nb_count) else 0.0
    noise = nb_count < max(3.0, 0.1 * typical)
    fnorm = store.file_normals(pts)
    has_file = np.linalg.norm(fnorm, axis=1) > 0.5
    # prefer the scanner-supplied normal direction sign (it faces the sensor)
    dot = np.einsum("ij,ij->i", normal, fnorm)
    normal[has_file & (dot < 0)] *= -1
    # otherwise orient horizontal-ish normals up, which is correct for floors/roofs seen from above
    up_flip = ~has_file & (normal[:, 2] < 0)
    normal[up_flip] *= -1
    dtm = load_dtm(Path(dtm_path))
    hag = (xyz[:, 2] - dtm_height(dtm, xyz[:, :2])).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, normal=normal.astype(np.float16), planarity=pla.astype(np.float16),
             linearity=lin.astype(np.float16), scattering=sca.astype(np.float16), hag=hag,
             noise=noise, neighbours=np.minimum(nb_count, 65535).astype(np.uint16))
    os.replace(tmp, out)
    planar = (pla > 0.6) & ~noise
    stats = {"points": int(len(xyz)), "noise_points": int(noise.sum()), "median_neighbours": typical,
             "plane_sigma_m": float(np.median(sigma[planar])) if planar.sum() > 50 else None,
             "planar_share": float(planar.mean()) if len(planar) else 0.0}
    out.with_suffix(".json").write_text(json.dumps(stats))
    return key


def neighbour_map(store: PointStore, margin: float = HALO) -> dict[str, list[str]]:
    leaves = store.leaves
    lo = np.array([l["bounds_min"] for l in leaves]) - margin
    hi = np.array([l["bounds_max"] for l in leaves]) + margin
    nb = {}
    for i, l in enumerate(leaves):
        over = np.all(hi >= lo[i], axis=1) & np.all(lo <= hi[i], axis=1)
        over[i] = False
        nb[l["key"]] = [leaves[j]["key"] for j in np.flatnonzero(over)]
    return nb


def compute_features(store: PointStore, voxel: float = 0.05, radius: float | None = None,
                     progress=lambda f, m: None, workers: int | None = None) -> None:
    root = store.root
    dtm_path = root / "dtm.npz"
    if not dtm_path.exists():
        build_dtm(store, out=dtm_path)
    # < half of the thinnest partition (~0.1 m) so the two faces of a wall never share a neighbourhood
    radius = radius or max(0.085, voxel * 1.7)
    nb = neighbour_map(store)
    workers = workers or max(1, min(os.cpu_count() or 2, 10))
    keys = [l["key"] for l in store.leaves]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_leaf_features, str(root), k, voxel, radius, str(dtm_path), nb[k]) for k in keys]
        for f in as_completed(futs):
            f.result()
            done += 1
            progress(done / len(keys), f"features {int(voxel*1000)} mm: {done}/{len(keys)} leaves")
    (root / "features" / str(int(round(voxel * 1000))) / "_complete.json").write_text(
        json.dumps({"leaves": len(keys), "radius": radius}))


def read_features(store: PointStore, voxel: float, key: str) -> dict:
    d = np.load(store.root / "features" / str(int(round(voxel * 1000))) / f"{key}.npz")
    return {k: d[k] for k in d.files}


def point_cloud_analysis(store: PointStore, voxel: float = 0.05) -> dict:
    """Measured characteristics of the input + recommended reconstruction settings.

    * density: raw points per m^2 of covered plan area (covered = 0.5 m cells with data)
    * noise: median local plane residual (sqrt of the smallest covariance eigenvalue) of
      planar points at the analysis resolution - an upper bound of sensor noise
    * isolated returns: share flagged by the adaptive neighbour test
    Recommendations follow from the noise: validation tolerance >= 3 sigma, minimum wall
    thickness >= 4 sigma (two faces must be separable)."""
    root = store.root / "features" / str(int(round(voxel * 1000)))
    stats = [d for d in (json.loads(p.read_text()) for p in root.glob("*.json")) if "points" in d]
    if not stats:
        return {"available": False}
    pts = sum(s["points"] for s in stats)
    noise = sum(s["noise_points"] for s in stats)
    sig = [s["plane_sigma_m"] for s in stats if s.get("plane_sigma_m") is not None]
    w = [s["points"] for s in stats if s.get("plane_sigma_m") is not None]
    sigma = float(np.average(sig, weights=w)) if sig else None
    idx = store.index
    lo, hi = np.asarray(idx["bounds_min"]), np.asarray(idx["bounds_max"])
    cells = set()
    for leaf in store.leaves:
        a, b = np.asarray(leaf["bounds_min"]), np.asarray(leaf["bounds_max"])
        for i in range(int(a[0] // 0.5), int(b[0] // 0.5) + 1):
            for j in range(int(a[1] // 0.5), int(b[1] // 0.5) + 1):
                cells.add((i, j))
    covered = len(cells) * 0.25
    rec = {}
    if sigma is not None:
        rec = {"tolerance_mm": round(max(10.0, 3000 * sigma), 1),
               "min_wall_thickness_m": round(max(0.04, 4 * sigma), 3)}
    return {"available": True, "raw_points": int(idx["points"]), "analysis_points": int(pts),
            "bbox_m": (hi - lo).round(2).tolist(), "covered_plan_area_m2": round(covered, 1),
            "raw_density_pts_per_m2": round(idx["points"] / max(covered, 1e-6), 1),
            "plane_noise_sigma_mm": round(sigma * 1000, 2) if sigma is not None else None,
            "isolated_return_share": round(noise / max(pts, 1), 5),
            "planar_share": round(float(np.average([s["planar_share"] for s in stats], weights=[s["points"] for s in stats])), 3),
            "leaves": len(stats), "recommended": rec}
