"""A/B test of reconstruction settings on selected buildings (same store, same validation).

usage: python scripts/ab_config.py JOB_DIR OUT_JSON B008,B011,...
Variants: baseline (new methods off), each method alone, all on.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scan2bim.bim.assemble import assemble  # noqa: E402
from scan2bim.config import ReconstructionConfig  # noqa: E402
from scan2bim.processing.scene import Region  # noqa: E402
from scan2bim.reconstruct.building import reconstruct_region  # noqa: E402
from scan2bim.segmentation.semantic import semantic_lookup  # noqa: E402
from scan2bim.store.pointstore import PointStore  # noqa: E402
from scan2bim.validation.metrics import validate_model  # noqa: E402

OFF = {"floor_finishes": False, "wall_steps": False, "roof_outline": False, "room_floors": False}
VARIANTS = {"baseline": OFF, "floor_finishes": {**OFF, "floor_finishes": True},
            "wall_steps": {**OFF, "wall_steps": True}, "roof_outline": {**OFF, "roof_outline": True},
            "all": {**OFF, "floor_finishes": True, "wall_steps": True, "roof_outline": True}}


def main():
    job, out, ids = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    store = PointStore(job / "store")
    regions = {r["id"]: r for r in json.load(open(job / "regions.json"))}
    base = json.load(open(job / "model.json"))
    results = {}
    for name, flags in VARIANTS.items():
        cfg = ReconstructionConfig.from_dict({**base["metadata"]["config"], **flags})
        res = []
        for rid in ids:
            r = reconstruct_region(store, Region(**regions[rid]), cfg, None,
                                   semantic=semantic_lookup(job / "semantic" / f"{rid}.npz"))
            res.append(json.loads(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))))
        m = assemble(res, "ab", "ab", base["offset"])
        validate_model(m, store, cfg.tolerance)
        cats = {}
        for c in ("wall", "roof", "slab", "floor_finish", "ceiling"):
            q = [(e.quality["p2s_mean"], e.quality["associated_points"], e.quality.get("coverage") or 0)
                 for e in m.elements if e.category == c and e.status != "rejected" and e.quality and "p2s_mean" in e.quality]
            if q:
                a = np.array(q)
                cats[c] = {"n": len(q), "mm": round(float(np.average(a[:, 0], weights=a[:, 1])) * 1000, 2),
                           "cov": round(float(np.average(a[:, 2], weights=a[:, 1])), 3), "pts": int(a[:, 1].sum())}
        allq = np.array([(e.quality["p2s_mean"], e.quality["associated_points"]) for e in m.elements
                         if e.status != "rejected" and e.quality and "p2s_mean" in e.quality
                         and e.category in ("wall", "roof", "slab", "floor_finish", "ceiling")])
        cats["building_total"] = {"mm": round(float(np.average(allq[:, 0], weights=allq[:, 1])) * 1000, 2),
                                  "pts": int(allq[:, 1].sum())}
        results[name] = cats
        print(name, json.dumps(cats), flush=True)
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
