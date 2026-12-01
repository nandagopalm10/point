"""A/B test: reconstruction with vs without the learned semantic filter on held-out buildings.

usage: python scripts/ab_semantic_filter.py JOB_DIR MODEL_NAME OUT_DIR B008,B011,...
Both variants are reconstructed from the same store and validated against the same scan
(point-to-surface deviation, point-weighted) - nothing else differs.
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
from scan2bim.segmentation.ptv3_runner import PTv3Segmenter  # noqa: E402
from scan2bim.segmentation.semantic import segment_region, semantic_lookup  # noqa: E402
from scan2bim.reconstruct.regionpts import load_region  # noqa: E402
from scan2bim.store.pointstore import PointStore  # noqa: E402
from scan2bim.validation.metrics import validate_model  # noqa: E402


def main():
    job, name, out, ids = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4].split(",")
    out.mkdir(parents=True, exist_ok=True)
    store = PointStore(job / "store")
    regions = {r["id"]: r for r in json.load(open(job / "regions.json"))}
    base = json.load(open(job / "model.json"))
    cfg0 = ReconstructionConfig.from_dict(base["metadata"]["config"])
    sem_dir = out / "semantic"
    sem_dir.mkdir(exist_ok=True)
    seg = None
    for rid in ids:
        p = sem_dir / f"{rid}.npz"
        if p.exists():
            continue
        seg = seg or PTv3Segmenter(name)
        g = regions[rid]
        rp = load_region(store, g["bbox_min"], g["bbox_max"], cfg0.seg_voxel, g["outline"], 1.5, with_features=False)
        lab, conf = segment_region(seg, rp.xyz, rp.rgb)
        np.savez_compressed(p, xyz=rp.xyz.astype(np.float32), label=lab, conf=conf, classes=np.array(seg.classes))
        print("segmented", rid, flush=True)
    del seg
    results = {}
    for variant in ("baseline", "semantic_filter"):
        cfg = ReconstructionConfig.from_dict({**cfg0.to_dict(), "semantic_filter": variant == "semantic_filter"})
        res = []
        for rid in ids:
            sem = semantic_lookup(sem_dir / f"{rid}.npz") if variant == "semantic_filter" else \
                semantic_lookup(job / "semantic" / f"{rid}.npz")
            r = reconstruct_region(store, Region(**regions[rid]), cfg, None, semantic=sem)
            res.append(json.loads(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))))
        m = assemble(res, "ab", "ab", base["offset"])
        validate_model(m, store, cfg.tolerance)
        cats = {}
        for c in ("wall", "roof", "slab", "ceiling"):
            q = [(e.quality["p2s_mean"], e.quality["associated_points"], e.quality.get("coverage") or 0)
                 for e in m.elements if e.category == c and e.quality and "p2s_mean" in e.quality]
            if q:
                a = np.array(q)
                cats[c] = {"count": len(q), "mean_mm": round(float(np.average(a[:, 0], weights=a[:, 1])) * 1000, 2),
                           "coverage": round(float(a[:, 2].mean()), 3), "points": int(a[:, 1].sum())}
        results[variant] = cats
        logs = [l for r in res for l in r["log"] if "semantic filter" in l]
        if logs:
            results[variant]["filter_log"] = logs
        print(variant, json.dumps(cats), flush=True)
    (out / "ab_result.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
