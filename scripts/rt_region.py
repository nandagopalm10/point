"""Re-run reconstruction for selected regions of an existing job (development / QA tool).

usage: python scripts/rt_region.py JOB_DIR OUT_DIR B011,B007[,...]
Writes OUT_DIR/regions/<id>.json and OUT_DIR/test.ifc; prints element counts and region logs.
"""
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scan2bim.bim.assemble import assemble  # noqa: E402
from scan2bim.export.ifc_export import IfcExporter  # noqa: E402
from scan2bim.reconstruct.building import run_region_job  # noqa: E402


def main():
    job, out, ids = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    (out / "regions").mkdir(parents=True, exist_ok=True)
    sem = out / "semantic"
    if not sem.exists():
        sem.symlink_to((job / "semantic").resolve())
    regions = {r["id"]: r for r in json.load(open(job / "regions.json"))}
    meta = json.load(open(job / "model.json"))
    cfg = meta["metadata"]["config"]
    res = []
    for rid in ids:
        o = out / "regions" / f"{rid}.json"
        if o.exists():
            o.unlink()
        t = time.time()
        run_region_job(str(job / "store"), regions[rid], cfg, str(o))
        r = json.load(open(o))
        res.append(r)
        print(rid, round(time.time() - t, 1), "s", dict(collections.Counter(e["category"] for e in r["elements"])))
        for line in r["log"]:
            print("   ", line[:300])
    m = assemble(res, "test", "test", meta["offset"])
    IfcExporter(m).export(out / "test.ifc")


if __name__ == "__main__":
    main()
