"""Semantic segmentation stage: PTv3 (S3DIS) per building region, block-wise with overlap voting."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..processing.scene import load_regions
from ..reconstruct.regionpts import load_region
from ..store.pointstore import PointStore

BLOCK = 6.0
OVERLAP = 1.0


def _normals(xyz: np.ndarray, viewpoint: np.ndarray) -> np.ndarray:
    import open3d as o3d

    from .ptv3_runner import orient_normals

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
    return orient_normals(xyz, np.asarray(pcd.normals), viewpoint).astype(np.float32)


def segment_region(seg, xyz: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    probs = np.zeros((len(xyz), seg.num_classes), np.float32)
    cnt = np.zeros(len(xyz), np.float32)
    xs = np.arange(lo[0], max(hi[0] - OVERLAP, lo[0]) + 1e-6, BLOCK - OVERLAP)
    ys = np.arange(lo[1], max(hi[1] - OVERLAP, lo[1]) + 1e-6, BLOCK - OVERLAP)
    for x0 in xs:
        for y0 in ys:
            m = (xyz[:, 0] >= x0) & (xyz[:, 0] < x0 + BLOCK) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y0 + BLOCK)
            if m.sum() < 200:
                continue
            bx = xyz[m]
            vp = np.array([bx[:, 0].mean(), bx[:, 1].mean(), np.percentile(bx[:, 2], 5) + 1.5])
            nrm = _normals(bx, vp)
            probs[m] += seg.infer_block(bx, rgb[m].astype(np.float32), nrm)
            cnt[m] += 1
    seen = cnt > 0
    probs[seen] /= cnt[seen, None]
    label = np.where(seen, probs.argmax(axis=1), 255).astype(np.uint8)
    conf = np.where(seen, probs.max(axis=1), 0).astype(np.float16)
    return label, conf


def run_semantic(store: PointStore, job_dir: Path, cfg, progress=lambda f, m: None) -> dict:
    from .ptv3_runner import PTv3Segmenter

    seg = PTv3Segmenter(cfg.segmentation_model, device=None if cfg.use_gpu else "cpu")
    out = job_dir / "semantic"
    out.mkdir(exist_ok=True)
    regions = [g for g in load_regions(job_dir / "regions.json") if g.kind == "building"]
    hist = np.zeros(seg.num_classes, np.int64)
    t0 = time.time()
    total = 0
    for i, g in enumerate(regions):
        path = out / f"{g.id}.npz"
        if not path.exists():
            rp = load_region(store, g.bbox_min, g.bbox_max, cfg.seg_voxel, g.outline, 0.3, with_features=False)
            if len(rp) == 0:
                continue
            label, conf = segment_region(seg, rp.xyz, rp.rgb)
            np.savez_compressed(path, xyz=rp.xyz.astype(np.float32), label=label, conf=conf,
                                classes=np.array(seg.classes))
        d = np.load(path)
        lab = d["label"]
        hist += np.bincount(lab[lab < seg.num_classes], minlength=seg.num_classes)
        total += len(lab)
        progress((i + 1) / len(regions), f"PTv3 segmentation {i + 1}/{len(regions)} buildings")
    device, classes = seg.device, list(seg.classes)
    del seg
    _free_gpu()
    result = {"device": device, "points_labelled": int(total), "seconds": time.time() - t0,
              "label_histogram": {c: int(n) for c, n in zip(classes, hist)}}
    fm = getattr(cfg, "furniture_model", "none")
    if fm and fm != "none":
        result["furniture_model"] = _run_fine(store, job_dir, cfg, fm, regions, progress)
    road = getattr(cfg, "road_model", "none")
    if getattr(cfg, "exterior", True) and getattr(cfg, "site_paving", False) and road and road != "none":
        result["road_model"] = _run_road(job_dir, road, progress)
    rm = getattr(cfg, "reference_model", "none")
    if rm and rm != "none":
        result["reference_model"] = _run_reference(store, job_dir, cfg, rm, regions, progress)
    return result


def _run_road(job_dir: Path, model: str, progress) -> dict:
    """Learned road / paving mask on the ground-cell grid -> semantic_ref/_road_mask.npz."""
    from .ptv3_runner import available
    from .road import road_mask

    ok, why = available(model)
    if not ok:
        return {"model": model, "ran": False, "reason": why}
    t0 = time.time()
    try:
        r = road_mask(job_dir, model, progress=lambda m: progress(0.99, m))
        out = job_dir / "semantic_ref"
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / "_road_mask.npz", mask=r["mask"])
        _free_gpu()
        return {"model": model, "ran": True, "road_cells": int(r["mask"].sum()),
                "road_area_m2": round(float(r["mask"].sum() * r["g"]["cell"] ** 2), 1), "seconds": time.time() - t0}
    except Exception as exc:  # noqa: BLE001
        _free_gpu()
        return {"model": model, "ran": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}


def _run_reference(store, job_dir: Path, cfg, model: str, regions, progress, margin: float = 2.0) -> dict:
    """Pass of the reference-trained building classifier (12 building classes) with a wide
    margin, so porch roofs / canopies are labelled too -> job/semantic_ref/<id>.npz; used by
    roof completion and learned openings.  A failure never fails the stage."""
    from .ptv3_runner import PTv3Segmenter, available

    ok, why = available(model)
    if not ok:
        return {"model": model, "ran": False, "reason": why}
    t0 = time.time()
    try:
        seg = PTv3Segmenter(model, device=None if cfg.use_gpu else "cpu")
        out = job_dir / "semantic_ref"
        out.mkdir(exist_ok=True)
        for i, g in enumerate(regions):
            path = out / f"{g.id}.npz"
            if not path.exists():
                rp = load_region(store, g.bbox_min, g.bbox_max, 0.02, g.outline, margin, with_features=False)
                if len(rp) == 0:
                    continue
                label, conf = segment_region(seg, rp.xyz, rp.rgb)
                np.savez_compressed(path, xyz=rp.xyz.astype(np.float32), label=label, conf=conf,
                                    classes=np.array(seg.classes))
            progress((i + 1) / len(regions), f"PTv3 {model} building pass {i + 1}/{len(regions)} buildings")
        device = seg.device
        del seg
        _free_gpu()
        return {"model": model, "ran": True, "device": device, "seconds": time.time() - t0}
    except Exception as exc:  # noqa: BLE001
        _free_gpu()
        return {"model": model, "ran": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}


def _free_gpu():
    try:
        import torch
        torch.cuda.empty_cache()  # release GPU memory before CPU-bound reconstruction
    except Exception:
        pass


def _run_fine(store, job_dir: Path, cfg, model: str, regions, progress) -> dict:
    """Second PTv3 pass with a fine-class checkpoint (e.g. ScanNet200) for furniture naming.
    A failure here never fails the stage: the primary labels remain and the reason is kept."""
    from .ptv3_runner import PTv3Segmenter, available

    ok, why = available(model)
    if not ok:
        return {"model": model, "ran": False, "reason": why}
    t0 = time.time()
    try:
        seg = PTv3Segmenter(model, device=None if cfg.use_gpu else "cpu")
        out = job_dir / "semantic"
        hist = np.zeros(seg.num_classes, np.int64)
        for i, g in enumerate(regions):
            path = out / f"{g.id}.{model}.npz"
            if not path.exists():
                rp = load_region(store, g.bbox_min, g.bbox_max, cfg.seg_voxel, g.outline, 0.3, with_features=False)
                if len(rp) == 0:
                    continue
                label, conf = segment_region(seg, rp.xyz, rp.rgb)
                np.savez_compressed(path, xyz=rp.xyz.astype(np.float32), label=label, conf=conf,
                                    classes=np.array(seg.classes))
            lab = np.load(path)["label"]
            hist += np.bincount(lab[lab < seg.num_classes], minlength=seg.num_classes)
            progress((i + 1) / len(regions), f"PTv3 {model} furniture pass {i + 1}/{len(regions)} buildings")
        names = list(seg.classes)
        device = seg.device
        del seg
        _free_gpu()
        top = sorted(((int(n), c) for c, n in zip(names, hist) if n), reverse=True)[:25]
        return {"model": model, "ran": True, "device": device, "seconds": time.time() - t0,
                "top_classes": {c: n for n, c in top}}
    except Exception as exc:  # noqa: BLE001 - recorded, primary labels still valid
        _free_gpu()
        return {"model": model, "ran": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}


def semantic_lookup(path: Path):
    """Callback for reconstruction: labels for arbitrary query points by nearest labelled point."""
    from scipy.spatial import cKDTree

    if not path.exists():
        return None
    d = np.load(path)
    tree = cKDTree(d["xyz"])
    lab, conf = d["label"], d["conf"].astype(np.float32)
    names = [str(c) for c in d["classes"]]

    def lookup(xyz: np.ndarray):
        dist, idx = tree.query(xyz, k=1, distance_upper_bound=0.06)
        ok = np.isfinite(dist)
        # far from labelled points: S3DIS "clutter" (its last class); other label sets: none (-1)
        out_l = np.full(len(xyz), len(names) - 1 if names[-1] == "clutter" else -1, np.int64)
        out_c = np.zeros(len(xyz), np.float32)
        out_l[ok] = np.where(lab[idx[ok]] < len(names), lab[idx[ok]], len(names) - 1)
        out_c[ok] = conf[idx[ok]]
        return out_l, out_c, names
    return lookup


if __name__ == "__main__":
    import json
    import sys

    from ..config import ReconstructionConfig

    store_dir, job_dir, cfg_json = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    result = run_semantic(PointStore(store_dir), job_dir, ReconstructionConfig.from_dict(json.loads(cfg_json)),
                          progress=lambda f, m: print(f"PROGRESS {f:.4f} {m}", flush=True))
    (job_dir / "semantic" / "_result.json").write_text(json.dumps(result))
