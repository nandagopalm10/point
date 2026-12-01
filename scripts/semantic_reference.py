"""Per-building labels from the reference-trained PTv3 (models/ptv3/<model>) -> job/semantic_ref/<id>.npz.

A 2 m margin around each outline keeps porch / veranda roofs and canopies that the
tight reconstruction neighbourhood leaves out.
usage: python scripts/semantic_reference.py JOB_DIR [model] [voxel] [margin]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scan2bim.reconstruct.regionpts import load_region  # noqa: E402
from scan2bim.segmentation.ptv3_runner import PTv3Segmenter  # noqa: E402
from scan2bim.segmentation.semantic import segment_region  # noqa: E402
from scan2bim.store.pointstore import PointStore  # noqa: E402


def main():
    job = Path(sys.argv[1])
    model = sys.argv[2] if len(sys.argv) > 2 else "site_reference_v2"
    voxel = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    margin = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    store = PointStore(job / "store")
    seg = PTv3Segmenter(model)
    out = job / "semantic_ref"
    out.mkdir(exist_ok=True)
    for r in [r for r in json.load(open(job / "regions.json")) if r["kind"] == "building"]:
        p = out / f"{r['id']}.npz"
        if p.exists():
            continue
        rp = load_region(store, r["bbox_min"], r["bbox_max"], voxel, r["outline"], margin, with_features=False)
        if len(rp) == 0:
            continue
        lab, conf = segment_region(seg, rp.xyz, rp.rgb)
        np.savez_compressed(p, xyz=rp.xyz.astype(np.float32), label=lab, conf=conf, classes=np.array(seg.classes))
        h = np.bincount(lab[lab < seg.num_classes], minlength=seg.num_classes)
        print(r["id"], len(lab), {c: int(n) for c, n in zip(seg.classes, h) if n}, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
