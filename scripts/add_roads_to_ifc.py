"""Add our reconstructed roads / paving (and other paved flat surfaces) to a reference IFC.

The reference (the user's Revit export, e.g. out.ifc) keeps all its own elements; the road
slabs from our job (category ``paving``) are appended as IfcSlab (PredefinedType
USERDEFINED, ObjectType "Road / paving"), contained in the reference's IfcSite, with a
paving colour.

Frames: our elements are in the scan store frame.  ``labels_ref/_alignment.json`` maps the
reference IFC used for alignment (native_graph.ifc) into the store frame; ``out_to_native``
(finetune/out_to_native.json, fitted on identical doors / windows / columns of both exports)
maps the target IFC's world coordinates to native_graph's.  Units follow the target file.

usage: python scripts/add_roads_to_ifc.py JOB_DIR TARGET_IFC OUT_IFC
"""
import json
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def guid():
    import ifcopenshell.guid
    return ifcopenshell.guid.compress(uuid.uuid4().hex)


def main():
    import ifcopenshell
    import ifcopenshell.util.unit as uu

    job, target, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    model = json.load(open(job / "model.json"))
    T = np.asarray(json.loads((job / "finetune" / "labels_ref" / "_alignment.json").read_text())["transform"])
    O = np.asarray(json.loads((job / "finetune" / "out_to_native.json").read_text())["out_to_native"])
    store_to_target = np.linalg.inv(O) @ np.linalg.inv(T)          # store -> native -> target (metres)
    f = ifcopenshell.open(target)
    scale = 1.0 / uu.calculate_unit_scale(f)                       # metres -> file units (1000 for mm)
    owner = f.by_type("IfcOwnerHistory")[0] if f.by_type("IfcOwnerHistory") else None
    site = f.by_type("IfcSite")[0]
    ctx = next(c for c in f.by_type("IfcGeometricRepresentationContext")
               if c.ContextType == "Model" and not c.is_a("IfcGeometricRepresentationSubContext"))
    body = next((c for c in f.by_type("IfcGeometricRepresentationSubContext") if c.ContextIdentifier == "Body"), ctx)

    def pt(p):
        return f.createIfcCartesianPoint([float(v) for v in p])

    def d3(v):
        return f.createIfcDirection([float(x) for x in v])

    # colour (presentation palette: tan paths)
    rgb = f.createIfcColourRgb("Paving", 212 / 255, 184 / 255, 138 / 255)
    ssr = f.createIfcSurfaceStyleRendering(rgb, 0.0, None, None, None, None, None, None, "FLAT")
    style = f.createIfcSurfaceStyle("Paving", "BOTH", [ssr])
    psa = f.createIfcPresentationStyleAssignment([style]) if f.schema == "IFC2X3" else None

    R, t = store_to_target[:3, :3], store_to_target[:3, 3]
    made = []
    for e in model["elements"]:
        if e["category"] != "paving" or e.get("status") == "rejected":
            continue
        g = e["geometry"]
        th = float(g.get("thickness") or 0.05)
        if g.get("kind") == "plane_polygon":
            V = np.asarray(g["vertices"], float)
            n = np.asarray(g["normal"], float)
        else:
            V = np.array([[x, y, g["z"]] for x, y in g["outline"]], float)
            n = np.array([0, 0, 1.0])
        n = n / np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        Vt = (V @ R.T + t) * scale
        nt = R @ n
        o = Vt[0]
        x = Vt[1] - Vt[0]
        x -= nt * (x @ nt)
        if np.linalg.norm(x) < 1e-9:
            continue
        x /= np.linalg.norm(x)
        y = np.cross(nt, x)
        p2 = [((p - o) @ x, (p - o) @ y) for p in Vt]
        if len(p2) < 3:
            continue
        pl = f.createIfcPolyline([f.createIfcCartesianPoint([float(a), float(b)]) for a, b in p2 + [p2[0]]])
        prof = f.createIfcArbitraryClosedProfileDef("AREA", None, pl)
        solid = f.createIfcExtrudedAreaSolid(prof, f.createIfcAxis2Placement3D(pt((0, 0, 0)), None, None),
                                             d3((0, 0, -1)), th * scale)
        if f.schema == "IFC2X3":
            f.createIfcStyledItem(solid, [psa], None)
        else:
            f.createIfcStyledItem(solid, [style], None)
        rep = f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])
        shape = f.createIfcProductDefinitionShape(None, None, [rep])
        lp = f.createIfcLocalPlacement(site.ObjectPlacement, f.createIfcAxis2Placement3D(pt(o), d3(nt), d3(x)))
        # site placement is applied on top: express the point relative to it
        import ifcopenshell.util.placement as up
        S = np.asarray(up.get_local_placement(site.ObjectPlacement))
        Si = np.linalg.inv(S)
        lp.RelativePlacement = f.createIfcAxis2Placement3D(pt(Si[:3, :3] @ o + Si[:3, 3]), d3(Si[:3, :3] @ nt),
                                                           d3(Si[:3, :3] @ x))
        slab = f.createIfcSlab(guid(), owner, e.get("name") or "Road / paving", "reconstructed from the scan",
                               "Road / paving", lp, shape, e["id"], "USERDEFINED")
        made.append(slab)
    if made:
        f.createIfcRelContainedInSpatialStructure(guid(), owner, "Roads and paving", None, made, site)
    f.write(out)
    print(json.dumps({"added_slabs": len(made), "target": target, "written": out,
                      "units_per_m": scale}))


if __name__ == "__main__":
    main()
