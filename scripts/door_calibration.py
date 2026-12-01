"""Our doors / windows matched to the reference model's (plan distance of the opening centres):
size bias per detection method, on given buildings.
usage: python scripts/door_calibration.py JOB_DIR REF_IFC [model.json] [B008,B011,...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def ref_openings(ref_ifc, T):
    import ifcopenshell
    import ifcopenshell.util.placement as up
    f = ifcopenshell.open(ref_ifc)
    out = []
    for cls, k in (("IfcDoor", "door"), ("IfcWindow", "window")):
        for e in f.by_type(cls):
            if e.ObjectPlacement is None or not e.OverallWidth:
                continue
            M = np.asarray(up.get_local_placement(e.ObjectPlacement))
            p = T[:3, :3] @ M[:3, 3] + T[:3, 3]
            out.append({"kind": k, "xy": p[:2], "z": p[2], "w": float(e.OverallWidth) / 1000.0 if e.OverallWidth > 50 else float(e.OverallWidth),
                        "h": float(e.OverallHeight) / 1000.0 if e.OverallHeight > 50 else float(e.OverallHeight)})
    return out


def our_openings(model):
    walls = {e["id"]: e for e in model["elements"] if e["category"] == "wall"}
    out = []
    for e in model["elements"]:
        if e["category"] not in ("door", "window") or e.get("status") == "rejected":
            continue
        g = e["geometry"]
        w = walls.get(g.get("host"))
        if not w or not w["geometry"].get("start"):
            continue
        a, b = np.asarray(w["geometry"]["start"], float), np.asarray(w["geometry"]["end"], float)
        t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        c = a + t * (g["offset"] + g["width"] / 2)
        out.append({"kind": e["category"], "xy": c, "w": g["width"], "h": g["height"], "id": e["id"],
                    "building": (e.get("properties") or {}).get("building"),
                    "method": "learned" if "learned" in str((e.get("source") or {}).get("method", "")) else "hole"})
    return out


def match(ours, refs, max_d=0.6):
    rows = []
    used = set()
    for o in ours:
        best, bi = max_d, None
        for i, r in enumerate(refs):
            if r["kind"] != o["kind"] or i in used:
                continue
            d = float(np.linalg.norm(r["xy"] - o["xy"]))
            if d < best:
                best, bi = d, i
        if bi is not None:
            used.add(bi)
            rows.append({**o, "ref_w": refs[bi]["w"], "ref_h": refs[bi]["h"], "d": best})
        else:
            rows.append({**o, "ref_w": None, "ref_h": None, "d": None})
    return rows


def main():
    job, ref_ifc = Path(sys.argv[1]), sys.argv[2]
    model = json.load(open(sys.argv[3] if len(sys.argv) > 3 and sys.argv[3].endswith(".json") else job / "model.json"))
    only = set(sys.argv[-1].split(",")) if sys.argv[-1].startswith("B") else None
    T = np.asarray(json.loads((job / "finetune" / "labels_ref" / "_alignment.json").read_text())["transform"])
    refs = ref_openings(ref_ifc, T)
    ours = [o for o in our_openings(model) if only is None or o["building"] in only]
    rows = match(ours, refs)
    res = {}
    for k in ("door", "window"):
        for meth in ("learned", "hole"):
            R = [r for r in rows if r["kind"] == k and r["method"] == meth]
            M = [r for r in R if r["ref_w"] is not None]
            if not R:
                continue
            dw = np.array([r["w"] - r["ref_w"] for r in M]) if M else np.zeros(0)
            dh = np.array([r["h"] - r["ref_h"] for r in M]) if M else np.zeros(0)
            res[f"{k}_{meth}"] = {"n": len(R), "matched": len(M),
                                  "width_err_median_m": round(float(np.median(dw)), 3) if M else None,
                                  "width_abs_err_median_m": round(float(np.median(np.abs(dw))), 3) if M else None,
                                  "height_err_median_m": round(float(np.median(dh)), 3) if M else None,
                                  "height_abs_err_median_m": round(float(np.median(np.abs(dh))), 3) if M else None}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
