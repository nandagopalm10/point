"""Fast roof-only scoring: learned roof planes (+ shared outline) per building vs the reference roofs.

usage: python scripts/roof_score.py JOB_DIR '{"param": value}' [B008,B011,...]
agreement: reference roof surface (sampled) within 5 cm of our roof planes
precision: our roof planes (sampled) within 10 cm of the reference roof surfaces
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scan2bim.reconstruct.building import load_ref_semantic  # noqa: E402
from scan2bim.reconstruct.roof_complete import (learned_parametric_roof, learned_roof_planes,  # noqa: E402
                                               learned_wing_roofs, roof_support)
from scan2bim.reconstruct.roof_refine import fill_roof_outline  # noqa: E402
from scan2bim.segmentation.reference import _sample, _transform  # noqa: E402


def tri(quads):
    out = []
    for q in quads:
        V = np.asarray(q.vertices, float)
        if len(V) < 3:
            continue
        from shapely.geometry import Polygon
        from shapely.ops import triangulate
        P = Polygon(V[:, :2]).buffer(0)
        n = np.asarray(q.normal, float)
        for t in triangulate(P):
            if not P.contains(t.representative_point()):
                continue
            xy = np.asarray(t.exterior.coords)[:3]
            z = -(n[0] * xy[:, 0] + n[1] * xy[:, 1] + q.d) / n[2]
            out.append((np.column_stack([xy, z]), np.array([[0, 1, 2]])))
    return out


def main():
    import open3d as o3d
    from shapely.geometry import Polygon
    job = Path(sys.argv[1])
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    fill = params.pop("fill", True)
    overhang = params.pop("overhang", 0.6)
    ids = sys.argv[3].split(",") if len(sys.argv) > 3 else [
        k for k, v in json.load(open(job / "finetune/labels_ref_v2/_alignment.json"))["regions"].items() if v["used_for_training"]]
    ref = pickle.load(open(job / "finetune/ref_meshes.pkl", "rb"))
    T = np.asarray(json.load(open(job / "finetune/labels_ref/_alignment.json"))["transform"])
    R = []
    for V, F in _transform(ref["roof"], T):
        # top surface only: triangles facing up (the slab's underside / edges are not the roof surface)
        nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        up = nn[:, 2] / np.maximum(np.linalg.norm(nn, axis=1), 1e-12) > 0.2
        if up.any():
            R.append((V, F[up]))
    tot = {"agree": 0, "agree_n": 0, "prec": 0, "prec_n": 0, "planes": 0}
    for rid in ids:
        r = json.load(open(job / "regions" / f"{rid}.json"))
        if not r.get("footprint"):
            continue
        fp = Polygon(r["footprint"]).buffer(0)
        fz = min(l["floor_z"] for l in r["levels"]) if r.get("levels") else float(np.min(np.asarray(r["footprint"])) * 0)
        sem = load_ref_semantic(job / "semantic_ref" / f"{rid}.npz")
        mode = params.get("mode", "planes")
        pp = {k: v for k, v in params.items() if k != "mode"}
        q = []
        if mode == "model":
            from types import SimpleNamespace
            mm = json.load(open(params.get("model_json", str(job / "model.json")))) if "mm" not in globals() else globals()["mm"]
            globals()["mm"] = mm
            q = [SimpleNamespace(vertices=e["geometry"]["vertices"], normal=np.asarray(e["geometry"]["normal"], float),
                                 d=float(e["geometry"]["d"]))
                 for e in mm["elements"] if e["category"] == "roof" and e.get("status") != "rejected"
                 and (e.get("properties") or {}).get("building") == rid]
            fill = False
        if mode == "hybrid":
            from types import SimpleNamespace
            mm = globals().get("mm") or json.load(open(str(job / "model_geo.json") if (job / "model_geo.json").exists() else str(job / "model.json")))
            globals()["mm"] = mm
            geo = [SimpleNamespace(vertices=e["geometry"]["vertices"], normal=np.asarray(e["geometry"]["normal"], float),
                                   d=float(e["geometry"]["d"]), evidence={}, unit=0)
                   for e in mm["elements"] if e["category"] == "roof" and e.get("status") != "rejected"
                   and (e.get("properties") or {}).get("building") == rid]
            lq = learned_roof_planes(sem, fp, fz)
            q = geo + lq
            if q:
                fill_roof_outline(q, fp, sem, overhang=overhang)
            fill = False
        if mode == "select":
            import copy
            a = learned_roof_planes(sem, fp, fz)
            if a:
                fill_roof_outline(a, fp, sem, overhang=overhang)
            b, _ = learned_wing_roofs(sem, fp, fz)
            sa, sb = roof_support(a, sem, fp), roof_support(b, sem, fp)
            q = b if b and sb > sa else a
            print(rid, "support planes %.2f wings %.2f -> %s" % (sa, sb, "wings" if q is b else "planes"))
            fill = False
        if mode == "wings":
            q, inf = learned_wing_roofs(sem, fp, fz)
            if not q:
                print(rid, "wings not applied:", inf.get("reason"), inf.get("wings"))
                q = learned_roof_planes(sem, fp, fz)
                if q:
                    fill_roof_outline(q, fp, sem, overhang=overhang)
            fill = False
        if mode in ("parametric", "both"):
            q, inf = learned_parametric_roof(sem, fp, fz)
            if not q and mode == "parametric":
                print(rid, "parametric not applied:", inf.get("reason"))
        if not q and mode in ("planes", "both"):
            q = learned_roof_planes(sem, fp, fz, **pp)
        if fill and q and not q[0].evidence.get("parametric_model"):
            fill_roof_outline(q, fp, sem, overhang=overhang)
        zone = fp.buffer(3.0)
        Rb = [(V, F) for V, F in R if zone.intersects(Polygon(V[:, :2]).convex_hull)]
        if not Rb:
            continue
        S_ref = _sample(Rb, 25.0)
        S_ref = S_ref[np.array([zone.contains(__import__("shapely").geometry.Point(p)) for p in S_ref[:, :2]])] if len(S_ref) else S_ref
        mine = tri(q)
        a = p = 0.0
        if mine and len(S_ref):
            sc = o3d.t.geometry.RaycastingScene()
            for V, F in mine:
                sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            a = float(np.mean(sc.compute_distance(o3d.core.Tensor(S_ref.astype(np.float32))).numpy() < 0.05))
            S_me = _sample(mine, 25.0)
            sr = o3d.t.geometry.RaycastingScene()
            for V, F in Rb:
                sr.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            p = float(np.mean(sr.compute_distance(o3d.core.Tensor(S_me.astype(np.float32))).numpy() < 0.10))
            tot["prec"] += p * len(S_me)
            tot["prec_n"] += len(S_me)
        tot["agree"] += a * len(S_ref)
        tot["agree_n"] += len(S_ref)
        tot["planes"] += len(q)
        print(f"{rid}: planes {len(q):2d} agreement {a:.2f} precision {p:.2f}", flush=True)
    print(json.dumps({"agreement": round(tot["agree"] / max(tot["agree_n"], 1), 3),
                      "precision": round(tot["prec"] / max(tot["prec_n"], 1), 3), "planes": tot["planes"]}))


if __name__ == "__main__":
    main()


def diagnose(job, rid, params=None):
    import open3d as o3d
    from shapely.geometry import Point, Polygon
    ref = pickle.load(open(job / "finetune/ref_meshes.pkl", "rb"))
    T = np.asarray(json.load(open(job / "finetune/labels_ref/_alignment.json"))["transform"])
    r = json.load(open(job / "regions" / f"{rid}.json"))
    fp = Polygon(r["footprint"]).buffer(0)
    fz = min(l["floor_z"] for l in r["levels"])
    sem = load_ref_semantic(job / "semantic_ref" / f"{rid}.npz")
    q = learned_roof_planes(sem, fp, fz, **(params or {}))
    fill_roof_outline(q, fp, sem)
    zone = fp.buffer(3.0)
    R = []
    for V, F in _transform(ref["roof"], T):
        nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        up = nn[:, 2] / np.maximum(np.linalg.norm(nn, axis=1), 1e-12) > 0.2
        if up.any() and zone.intersects(Polygon(V[:, :2]).convex_hull):
            R.append((V, F[up]))
    S = _sample(R, 25.0)
    S = S[np.array([zone.contains(Point(p)) for p in S[:, :2]])]
    from shapely.ops import unary_union
    U = unary_union([Polygon(np.asarray(x.vertices)[:, :2]).buffer(0) for x in q])
    inside = np.array([U.contains(Point(p)) for p in S[:, :2]])
    # vertical offset at inside points: ours - ref
    dz = []
    for p in S[inside][::5]:
        best = None
        for x in q:
            if Polygon(np.asarray(x.vertices)[:, :2]).contains(Point(p[:2])):
                n = np.asarray(x.normal)
                z = -(n[0] * p[0] + n[1] * p[1] + x.d) / n[2]
                if best is None or abs(z - p[2]) < abs(best):
                    best = z - p[2]
        if best is not None:
            dz.append(best)
    dz = np.array(dz)
    lab = sem["label"]; names = sem["classes"]
    X = sem["xyz"]
    mz = np.array([zone.contains(Point(p)) for p in X[::50, :2]])
    sub = lab[::50][mz]
    h = {names[i]: round(float(np.mean(sub == i)), 3) for i in range(len(names)) if np.mean(sub == i) > 0.01}
    print(rid, "ref top area in our plan %.2f" % inside.mean(), "| dz ours-ref p10/50/90", np.percentile(dz, [10, 50, 90]).round(3) if len(dz) else None,
          "| share |dz|<5cm %.2f" % (np.mean(np.abs(dz) < 0.05) if len(dz) else 0), "| label mix", h)
