"""A/B of reconstruction settings scored against the reference BIM model (and the scan).

usage: python scripts/ab_reference.py JOB_DIR OUT_JSON B008,B011,... '{"variant": {flag: value}}' [labels_dir]

Per variant, on the given buildings:
  scan_mm      point-weighted point-to-surface deviation (scan validation)
  truth_5cm    per class: share of the scan points the reference model labels as that class
               lying within 5 cm of our elements of that class (reference agreement)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scan2bim.bim.assemble import assemble  # noqa: E402
from scan2bim.config import ReconstructionConfig  # noqa: E402
from scan2bim.export.ifc_export import IfcExporter  # noqa: E402
from scan2bim.processing.scene import Region  # noqa: E402
from scan2bim.reconstruct.building import load_ref_semantic, reconstruct_region  # noqa: E402
from scan2bim.segmentation.finetune import CLASSES  # noqa: E402
from scan2bim.segmentation.reference import load_reference_meshes  # noqa: E402
from scan2bim.segmentation.semantic import semantic_lookup  # noqa: E402
from scan2bim.store.pointstore import PointStore  # noqa: E402
from scan2bim.validation.metrics import validate_model  # noqa: E402

TRUTH = ("wall", "roof", "floor", "ceiling", "door", "window")


def truth_coverage(ifc_path, offset, job, ids, labels_dir):
    import open3d as o3d
    ours = load_reference_meshes(ifc_path)
    off = np.asarray(offset, float)
    out = {}
    for c in TRUTH:
        meshes = ours.get(c, [])
        hits = tot = 0
        sc = None
        if meshes:
            sc = o3d.t.geometry.RaycastingScene()
            for V, F in meshes:
                sc.add_triangles(o3d.core.Tensor((V - off).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        for rid in ids:
            f = job / "finetune" / labels_dir / f"{rid}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            P = d["xyz"][d["label"] == CLASSES.index(c)]
            if len(P) > 40000:
                P = P[np.random.default_rng(0).choice(len(P), 40000, replace=False)]
            tot += len(P)
            if sc is not None and len(P):
                hits += int((sc.compute_distance(o3d.core.Tensor(P)).numpy() < 0.05).sum())
        out[c] = round(hits / tot, 3) if tot else None
    return out


def precision(ifc_path, offset, job, ids, cls=("roof", "door", "window", "ceiling", "floor")):
    """Share of our class surfaces (sampled) within 10 cm of the reference's class surfaces."""
    import pickle
    import open3d as o3d
    from scan2bim.segmentation.reference import _sample, _transform
    ref = pickle.load(open(job / "finetune" / "ref_meshes.pkl", "rb"))
    T = np.asarray(json.loads((job / "finetune" / "labels_ref" / "_alignment.json").read_text())["transform"])
    ours = load_reference_meshes(ifc_path)
    off = np.asarray(offset, float)
    out = {}
    for c in cls:
        if not ours.get(c) or not ref.get(c):
            out[c] = None
            continue
        P = _sample([(V - off, F) for V, F in ours[c]], 25.0)
        if not len(P):
            out[c] = None
            continue
        sc = o3d.t.geometry.RaycastingScene()
        for V, F in _transform(ref[c], T):
            sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        out[c] = round(float(np.mean(sc.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy() < 0.1)), 3)
    return out


def main():
    job, out, ids = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    variants = json.loads(sys.argv[4])
    labels_dir = sys.argv[5] if len(sys.argv) > 5 else "labels_ref_v2"
    store = PointStore(job / "store")
    regions = {r["id"]: r for r in json.load(open(job / "regions.json"))}
    base = json.load(open(job / "model.json"))
    results = json.loads(out.read_text()) if out.exists() else {}
    for name, flags in variants.items():
        cfg = ReconstructionConfig.from_dict({**base["metadata"]["config"], **flags})
        res = []
        for rid in ids:
            r = reconstruct_region(store, Region(**regions[rid]), cfg, None,
                                   semantic=semantic_lookup(job / "semantic" / f"{rid}.npz"),
                                   ref_semantic=load_ref_semantic(job / "semantic_ref" / f"{rid}.npz"))
            res.append(json.loads(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))))
        m = assemble(res, "ab", "ab", base["offset"])
        validate_model(m, store, cfg.tolerance)
        (out.parent / f"ab_model_{name}.json").write_text(json.dumps(m.to_dict()))
        q = np.array([(e.quality["p2s_mean"], e.quality["associated_points"]) for e in m.elements
                      if e.status != "rejected" and e.quality and "p2s_mean" in e.quality
                      and e.category in ("wall", "roof", "slab", "floor_finish", "ceiling")])
        counts = {c: sum(e.category == c and e.status != "rejected" for e in m.elements)
                  for c in ("wall", "roof", "ceiling", "door", "window", "slab")}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ab.ifc"
            IfcExporter(m, colour_scheme=cfg.colour_scheme).export(p)
            cov = truth_coverage(p, base["offset"], job, ids, labels_dir)
            prec = precision(p, base["offset"], job, ids)
        results[name] = {"scan_mm": round(float(np.average(q[:, 0], weights=q[:, 1])) * 1000, 2),
                         "scan_pts": int(q[:, 1].sum()), "truth_5cm": cov, "precision_10cm": prec, "counts": counts}
        print(name, json.dumps(results[name]), flush=True)
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
