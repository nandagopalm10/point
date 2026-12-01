"""Assemble per-region reconstruction results into one BuildingModel with shared levels."""
from __future__ import annotations

import numpy as np

from .model import BuildingModel, Element, Level


def cluster_levels(region_results: list[dict], tol: float = 0.35) -> list[dict]:
    zs = []
    for r in region_results:
        for lv in r.get("levels", []):
            zs.append((lv["floor_z"], lv.get("ceiling_z"), r["region"]))
    zs.sort()
    clusters: list[list] = []
    for z, c, rid in zs:
        if clusters and z - clusters[-1][-1][0] <= tol:
            clusters[-1].append((z, c, rid))
        else:
            clusters.append([(z, c, rid)])
    out = []
    for i, cl in enumerate(clusters):
        z = float(np.median([x[0] for x in cl]))
        ceils = [x[1] for x in cl if x[1] is not None]
        out.append({"id": f"LEVEL-{i:02d}", "name": f"Level {i}", "elevation": z,
                    "ceiling_z": float(np.median(ceils)) if ceils else None,
                    "regions": sorted({x[2] for x in cl}), "spread": float(np.ptp([x[0] for x in cl]))})
    for i, lv in enumerate(out):
        nxt = out[i + 1]["elevation"] if i + 1 < len(out) else None
        lv["height"] = (nxt - lv["elevation"]) if nxt else ((lv["ceiling_z"] - lv["elevation"])
                                                            if lv["ceiling_z"] else 3.0)
    return out


def assemble(region_results: list[dict], project_name: str, building_name: str, offset, crs_wkt=None,
             crs_epsg=None, metadata=None) -> BuildingModel:
    levels = cluster_levels(region_results)
    model = BuildingModel(project_name, building_name, [float(v) for v in offset], crs_wkt, crs_epsg,
                          metadata=metadata or {})
    model.levels = [Level(id=lv["id"], name=lv["name"], elevation=lv["elevation"], height=lv["height"],
                          floor_z=lv["elevation"], ceiling_z=lv["ceiling_z"], confidence=1.0,
                          evidence={"regions": lv["regions"], "spread_m": lv["spread"]}) for lv in levels]
    ground = levels[0]["id"] if levels else None
    fields = set(Element.__dataclass_fields__)
    for r in region_results:
        remap = {}
        for lv in r.get("levels", []):
            best = min(levels, key=lambda g: abs(g["elevation"] - lv["floor_z"]))
            remap[lv["level_id"]] = best["id"]
        for e in r["elements"]:
            el = Element(**{k: v for k, v in e.items() if k in fields})
            el.level_id = remap.get(el.level_id, el.level_id if el.level_id in {l["id"] for l in levels} else ground)
            model.add(el)
    model.metadata.setdefault("regions", [{"id": r["region"], "kind": r.get("kind"), "seconds": r.get("seconds"),
                                            "footprint": r.get("footprint"), "log": r.get("log", [])}
                                           for r in region_results])
    return model
