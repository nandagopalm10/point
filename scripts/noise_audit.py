"""Per-element noise audit: how much of each exported element lies on the reference model.

For every product in our IFC, its surface is sampled and the share of samples within 10 cm
of ANY reference surface is computed (``ref_share``).  Elements far from everything in the
reference are spurious ("noise").  Only elements inside the reference's plan extent are
judged.

usage: python scripts/noise_audit.py JOB_DIR [OUR_IFC] [OUT_JSON]
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scan2bim.segmentation.reference import _sample, _transform  # noqa: E402


def element_meshes(ifc_path):
    import ifcopenshell
    import ifcopenshell.geom
    f = ifcopenshell.open(str(ifc_path))
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    prods = [p for p in f.by_type("IfcProduct") if p.Representation is not None
             and not p.is_a("IfcOpeningElement") and not p.is_a("IfcSpace") and not p.is_a("IfcSite")]
    it = ifcopenshell.geom.iterator(s, f, include=prods)
    out = []
    if it.initialize():
        while True:
            sh = it.get()
            p = f.by_id(sh.id)
            V = np.asarray(sh.geometry.verts, float).reshape(-1, 3)
            F = np.asarray(sh.geometry.faces, np.int32).reshape(-1, 3)
            if len(F):
                out.append((p.is_a(), getattr(p, "PredefinedType", None), p.Tag or p.GlobalId, V, F))
            if not it.next():
                break
    return out


def main():
    import open3d as o3d
    job = Path(sys.argv[1])
    ifc = sys.argv[2] if len(sys.argv) > 2 else str(job / "model.ifc")
    out_json = Path(sys.argv[3]) if len(sys.argv) > 3 else job / "noise_audit.json"
    model = json.load(open(job / "model.json"))
    off = np.asarray(model.get("offset") or model.get("origin_offset") or [0, 0, 0], float)
    ref = pickle.load(open(job / "finetune" / "ref_meshes.pkl", "rb"))
    T = np.asarray(json.loads((job / "finetune" / "labels_ref" / "_alignment.json").read_text())["transform"])
    sc = o3d.t.geometry.RaycastingScene()
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for c, ms in ref.items():
        for V, F in _transform(ms, T):
            sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            lo, hi = np.minimum(lo, V[:, :2].min(0)), np.maximum(hi, V[:, :2].max(0))
    rows = []
    for cls, pre, tag, V, F in element_meshes(ifc):
        V = V - off
        P = _sample([(V, F)], 100.0)
        if not len(P):
            continue
        c = P[:, :2].mean(0)
        if np.any(c < lo) or np.any(c > hi):
            continue
        d = sc.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
        tri = V[F]
        area = float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
        rows.append({"cls": cls, "pre": str(pre), "id": tag, "area": round(area, 2),
                     "ref_share": round(float(np.mean(d < 0.10)), 3), "ref_med": round(float(np.median(d)), 3),
                     "centre": [round(float(x), 2) for x in P.mean(0)]})
    out_json.write_text(json.dumps(rows, indent=0))
    by = {}
    for r in rows:
        k = r["cls"] + ("/" + r["pre"] if r["pre"] not in ("None", "NOTDEFINED") else "")
        b = by.setdefault(k, {"n": 0, "noise": 0, "area": 0.0, "noise_area": 0.0})
        b["n"] += 1
        b["area"] += r["area"]
        if r["ref_share"] < 0.2:
            b["noise"] += 1
            b["noise_area"] += r["area"]
    for k, b in sorted(by.items()):
        print(f"{k:32s} n={b['n']:4d} noise={b['noise']:4d} area={b['area']:8.1f} noise_area={b['noise_area']:7.1f}")


if __name__ == "__main__":
    main()
