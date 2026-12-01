"""Supervision from a reference BIM model of the same site (e.g. the hand-made Revit model
exported to IFC): alignment to the scan, true point labels for fine-tuning, and a
model-vs-reference comparison.

Revit .rvt files are proprietary and cannot be read outside Revit; export the model from
Revit (File > Export > IFC) and pass the .ifc here.

  align_reference   coarse search (rotation about z, translation) on the plan occupancy of
                    reference surfaces vs scan points, then point-to-plane ICP
  reference_labels  every scan point within ``max_dist`` of a reference surface gets that
                    element's class (closest surface wins); others are ignored by the loss
  compare_models    per class: distances from our model's surfaces to the reference surfaces
                    and back (surface samples), so the gap to the reference is measured
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .finetune import CLASSES, IGNORE

IFC_TO_CLASS = {"IfcWall": "wall", "IfcWallStandardCase": "wall", "IfcCurtainWall": "wall", "IfcRoof": "roof",
                "IfcWindow": "window", "IfcDoor": "door", "IfcColumn": "column", "IfcBeam": "beam",
                "IfcStair": "stair", "IfcStairFlight": "stair", "IfcPipeSegment": "pipe", "IfcDuctSegment": "pipe",
                "IfcChimney": "chimney", "IfcCovering": "ceiling", "IfcFurniture": "clutter",
                "IfcFurnishingElement": "clutter", "IfcBuildingElementProxy": None, "IfcRailing": None,
                "IfcMember": "window", "IfcPlate": "window", "IfcSanitaryTerminal": "clutter"}


def _slab_class(p):
    t = (getattr(p, "PredefinedType", None) or "").upper()
    if t == "ROOF":
        return "roof"
    return "floor"


def load_reference_meshes(ifc_path: str) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """class -> list of (vertices, triangles) in the IFC's world coordinates."""
    import ifcopenshell
    import ifcopenshell.geom

    f = ifcopenshell.open(str(ifc_path))
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    prods = [p for p in f.by_type("IfcProduct") if p.Representation is not None and not p.is_a("IfcSpace")
             and not p.is_a("IfcOpeningElement") and not p.is_a("IfcGeographicElement") and not p.is_a("IfcSite")]
    out: dict[str, list] = {}
    it = ifcopenshell.geom.iterator(s, f, include=prods)
    if it.initialize():
        while True:
            sh = it.get()
            p = f.by_id(sh.id)
            cls = _slab_class(p) if p.is_a("IfcSlab") else IFC_TO_CLASS.get(p.is_a())
            if p.is_a("IfcCovering") and (getattr(p, "PredefinedType", "") or "").upper() not in ("CEILING", ""):
                cls = None
            if cls:
                V = np.asarray(sh.geometry.verts, float).reshape(-1, 3)
                F = np.asarray(sh.geometry.faces, np.int32).reshape(-1, 3)
                if len(F):
                    out.setdefault(cls, []).append((V, F))
            if not it.next():
                break
    return out


def _sample(meshes, n_per_m2: float = 25.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = []
    for V, F in meshes:
        tri = V[F]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        k = rng.poisson(area * n_per_m2)
        idx = np.repeat(np.arange(len(F)), k)
        if not len(idx):
            continue
        u, v = rng.random(len(idx)), rng.random(len(idx))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        t = tri[idx]
        pts.append(t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]))
    return np.vstack(pts) if pts else np.zeros((0, 3))


def align_reference(ref: dict, scan_xyz: np.ndarray, coarse_cell: float = 0.5) -> dict:
    """4x4 transform reference -> scan.  Coarse: rotation about z (1 deg) + translation by
    plan-occupancy cross-correlation; fine: Open3D point-to-plane ICP."""
    import cv2
    import open3d as o3d

    R = _sample([m for c in ("wall", "roof", "floor") for m in ref.get(c, [])], 4.0)
    if len(R) < 100:
        raise ValueError("reference model has too little wall / roof / floor geometry to align")
    S = scan_xyz[np.random.default_rng(0).choice(len(scan_xyz), min(len(scan_xyz), 400_000), replace=False)]

    def occ(P, lo, shape):
        ij = np.floor((P[:, :2] - lo) / coarse_cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
        img = np.zeros(shape, np.float32)
        np.add.at(img, (ij[ok, 1], ij[ok, 0]), 1.0)
        return np.minimum(img, 5.0)
    s_lo = S[:, :2].min(axis=0) - 20
    shape = tuple((np.ceil((S[:, :2].max(axis=0) + 20 - s_lo) / coarse_cell).astype(int))[::-1])
    simg = occ(S, s_lo, shape)
    rc = R[:, :2].mean(axis=0)
    best = (-1, 0.0, np.zeros(2))
    for deg in np.arange(0, 360, 1.0):
        a = np.radians(deg)
        Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        P = (R[:, :2] - rc) @ Rz.T
        p_lo = P.min(axis=0)
        rimg = occ(np.column_stack((P, np.zeros(len(P)))), p_lo, tuple((np.ceil((P.max(axis=0) - p_lo) / coarse_cell).astype(int) + 1)[::-1]))
        if rimg.shape[0] >= simg.shape[0] or rimg.shape[1] >= simg.shape[1]:
            continue
        res = cv2.matchTemplate(simg, rimg, cv2.TM_CCORR_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            t = s_lo + np.array(loc) * coarse_cell - p_lo
            best = (mx, a, t)
    score, a, t = best
    T = np.eye(4)
    c, s_ = np.cos(a), np.sin(a)
    T[:2, :2] = [[c, -s_], [s_, c]]
    T[:2, 3] = t - T[:2, :2] @ rc
    T[2, 3] = float(np.percentile(S[:, 2], 2) - np.percentile(R[:, 2], 2))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(_sample([m for c in ("wall", "roof", "floor")
                                                                      for m in ref.get(c, [])], 25.0)))
    dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(S))
    dst.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    for thr in (1.0, 0.3, 0.08):
        reg = o3d.pipelines.registration.registration_icp(
            src, dst, thr, T, o3d.pipelines.registration.TransformationEstimationPointToPlane())
        T = reg.transformation
    return {"transform": np.asarray(T).tolist(), "coarse_score": float(score), "icp_fitness": float(reg.fitness),
            "icp_rmse_m": float(reg.inlier_rmse)}


def _transform(meshes, T):
    T = np.asarray(T)
    return [((V @ T[:3, :3].T) + T[:3, 3], F) for V, F in meshes]


def reference_labels(xyz: np.ndarray, ref: dict, T, max_dist: float = 0.04) -> np.ndarray:
    """Per point: class of the closest reference surface within max_dist, else IGNORE."""
    import open3d as o3d

    lab = np.full(len(xyz), IGNORE, np.uint8)
    best = np.full(len(xyz), np.inf, np.float32)
    q = o3d.core.Tensor(xyz.astype(np.float32))
    for cls, meshes in ref.items():
        if cls not in CLASSES:
            continue
        scene = o3d.t.geometry.RaycastingScene()
        for V, F in _transform(meshes, T):
            scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        d = scene.compute_distance(q).numpy()
        m = (d < max_dist) & (d < best)
        lab[m] = CLASSES.index(cls)
        best[m] = d[m]
    return lab


def build_reference_labels(job: Path, ref_ifc: str, progress=print) -> dict:
    """Writes job/finetune/labels_ref/<region>.npz (same layout as the pseudo-labels)."""
    from ..reconstruct.regionpts import load_region
    from ..store.pointstore import PointStore
    from .semantic import _normals

    ref = load_reference_meshes(ref_ifc)
    store = PointStore(job / "store")
    regions = [r for r in json.load(open(job / "regions.json")) if r["kind"] == "building"]
    # alignment on all building points (5 cm)
    pts = [load_region(store, r["bbox_min"], r["bbox_max"], 0.05, r["outline"], 1.5, with_features=False).xyz
           for r in regions]
    al = align_reference(ref, np.vstack(pts))
    progress(f"alignment: {json.dumps({k: v for k, v in al.items() if k != 'transform'})}")
    out_dir = job / "finetune" / "labels_ref"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    for r in regions:
        rp = load_region(store, r["bbox_min"], r["bbox_max"], 0.02, r["outline"], 1.5, with_features=False)
        if len(rp) < 1000:
            continue
        xyz = rp.xyz.astype(np.float64)
        lab = reference_labels(xyz, ref, al["transform"])
        vp = np.array([xyz[:, 0].mean(), xyz[:, 1].mean(), np.percentile(xyz[:, 2], 5) + 1.5])
        np.savez_compressed(out_dir / f"{r['id']}.npz", xyz=xyz.astype(np.float32), rgb=rp.rgb.astype(np.uint8),
                            normal=_normals(xyz, vp).astype(np.float16), label=lab)
        h = np.bincount(lab[lab != IGNORE], minlength=len(CLASSES))
        stats.append({"region": r["id"], "labelled": int((lab != IGNORE).sum()), "points": int(len(lab)),
                      "per_class": {CLASSES[i]: int(h[i]) for i in range(len(CLASSES)) if h[i]}})
        progress(f"reference labels {r['id']}: {stats[-1]['labelled']}/{stats[-1]['points']}")
    (out_dir / "_alignment.json").write_text(json.dumps(al, indent=1))
    return {"alignment": al, "regions": stats}


def compare_models(our_ifc: str, ref_ifc: str, T=None, n_per_m2: float = 25.0, max_d: float = 1.0) -> dict:
    """Per class: our->reference and reference->our surface distances (median / mean / p95, m)."""
    import open3d as o3d

    ours, ref = load_reference_meshes(our_ifc), load_reference_meshes(ref_ifc)
    if T is not None:
        ref = {c: _transform(m, T) for c, m in ref.items()}
    out = {}
    for cls in sorted(set(ours) & set(ref)):
        sa, sb = _sample(ours[cls], n_per_m2), _sample(ref[cls], n_per_m2)
        if not len(sa) or not len(sb):
            continue
        res = {}
        for name, P, meshes in (("ours_to_ref", sa, ref[cls]), ("ref_to_ours", sb, ours[cls])):
            scene = o3d.t.geometry.RaycastingScene()
            for V, F in meshes:
                scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            d = scene.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
            d = d[d < max_d]
            res[name] = {"median_mm": round(float(np.median(d)) * 1000, 1) if len(d) else None,
                         "mean_mm": round(float(np.mean(d)) * 1000, 1) if len(d) else None,
                         "p95_mm": round(float(np.percentile(d, 95)) * 1000, 1) if len(d) else None,
                         "matched_share": round(float(len(d) / len(P)), 3)}
        out[cls] = res
    return out


def _scene(meshes):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    for V, F in meshes:
        sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return sc


def _crop(meshes, lo, hi):
    return [(V, F) for V, F in meshes if (V[:, :2].max(axis=0) >= lo).all() and (V[:, :2].min(axis=0) <= hi).all()]


def refine_region_alignment(xyz: np.ndarray, ref: dict, T, max_rot_deg: float = 1.0, max_shift: float = 0.3,
                            seed: int = 0) -> dict:
    """Per-building rigid refinement of the global alignment (hand-made models are often placed
    a few cm differently per building).  Point-to-plane ICP of the scan onto the reference
    surfaces near this building; accepted only if the share of scan points within 5 cm of the
    reference grows and the correction is small (a refinement, not a new registration)."""
    import open3d as o3d

    T = np.asarray(T, float)
    rng = np.random.default_rng(seed)
    X = xyz[rng.choice(len(xyz), min(len(xyz), 150_000), replace=False)].astype(np.float64)
    lo, hi = X[:, :2].min(axis=0) - 2.0, X[:, :2].max(axis=0) + 2.0
    meshes = _crop(_transform([m for c in ("wall", "floor", "roof", "ceiling") for m in ref.get(c, [])], T), lo, hi)
    if not meshes:
        return {"T": T, "accepted": False, "share5_before": 0.0, "share5_after": 0.0, "reason": "no reference geometry"}
    sc = _scene(meshes)

    def share(P):
        d = sc.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
        return float(np.mean(d < 0.05)), float(np.median(d[d < 0.3]) if (d < 0.3).any() else 1.0)
    s0, m0 = share(X)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(_sample(meshes, 100.0)))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=20))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    D = np.eye(4)
    for thr in (0.3, 0.12, 0.05):
        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, thr, D, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        D = np.asarray(reg.transformation)
    # D maps scan -> reference(aligned); the reference -> scan correction is its inverse
    Dinv = np.linalg.inv(D)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))
    sh = float(np.linalg.norm(D[:3, 3]))
    Xd = X @ D[:3, :3].T + D[:3, 3]
    s1, m1 = share(Xd)
    ok = ang <= max_rot_deg and sh <= max_shift and s1 > s0 + 0.01
    return {"T": (Dinv @ T) if ok else T, "accepted": bool(ok), "rot_deg": round(ang, 3), "shift_m": round(sh, 3),
            "share5_before": round(s0, 3), "share5_after": round(s1 if ok else s0, 3),
            "median_before_mm": round(m0 * 1000, 1), "median_after_mm": round((m1 if ok else m0) * 1000, 1)}


def relabel_refined(job: Path, ref: dict, src_dir: str = "labels_ref", out_dir: str = "labels_ref_v2",
                    min_share5: float = 0.35, max_dist: float = 0.04, progress=print) -> dict:
    """Re-label the stored reference-label point sets with a per-building refined alignment;
    buildings whose scan still does not fit the reference (share within 5 cm < min_share5:
    not modelled, or modelled differently) are excluded from training."""
    src, out = job / "finetune" / src_dir, job / "finetune" / out_dir
    out.mkdir(parents=True, exist_ok=True)
    T0 = np.asarray(json.loads((src / "_alignment.json").read_text())["transform"])
    report = {}
    for f in sorted(src.glob("*.npz")):
        d = dict(np.load(f))
        xyz = d["xyz"].astype(np.float64)
        r = refine_region_alignment(xyz, ref, T0)
        keep = r["share5_after"] >= min_share5
        if keep:
            d["label"] = reference_labels(xyz, ref, r["T"], max_dist)
            np.savez_compressed(out / f.name, **d)
        elif (out / f.name).exists():
            (out / f.name).unlink()
        lab = d["label"]
        report[f.stem] = {**{k: v for k, v in r.items() if k != "T"}, "used_for_training": bool(keep),
                          "labelled_share": round(float((lab != IGNORE).mean()), 3) if keep else None,
                          "transform": np.asarray(r["T"]).tolist()}
        progress(f"{f.stem}: {json.dumps({k: v for k, v in report[f.stem].items() if k != 'transform'})}")
    (out / "_alignment.json").write_text(json.dumps({"global_transform": T0.tolist(), "regions": report}, indent=1))
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="reference-model supervision / comparison")
    ap.add_argument("job")
    ap.add_argument("reference_ifc")
    ap.add_argument("--compare", default=None, help="our IFC to compare against the reference")
    ap.add_argument("--labels", action="store_true", help="build reference labels for fine-tuning")
    a = ap.parse_args()
    job = Path(a.job)
    if a.labels:
        r = build_reference_labels(job, a.reference_ifc, progress=lambda m: print(m, flush=True))
        print(json.dumps(r["alignment"], indent=1))
    if a.compare:
        T = None
        alf = job / "finetune" / "labels_ref" / "_alignment.json"
        if alf.exists():
            T = np.asarray(json.loads(alf.read_text())["transform"])
            # our IFC carries the scan offset in its site placement; the alignment is in the store frame
            mj = job / "model.json"
            if T is not None and mj.exists():
                off = np.asarray(json.loads(mj.read_text()).get("offset") or [0, 0, 0], float)
                S = np.eye(4)
                S[:3, 3] = off
                T = S @ T
        print(json.dumps(compare_models(a.compare, a.reference_ifc, T), indent=1))
