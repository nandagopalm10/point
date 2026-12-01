"""Materials, relationship graph, IFC quantity sets, noise flags / point-cloud analysis,
hierarchical (fine-class) object naming."""
import json

import ifcopenshell
import ifcopenshell.util.element as ue
import numpy as np

from scan2bim.bim.materials import classify
from scan2bim.bim.model import BuildingModel, Element


def test_materials_from_colour_and_class():
    brick = Element(id="W1", category="wall", level_id=None, geometry={}, properties={"colour_rgb": [150, 70, 50]})
    plaster = Element(id="W2", category="wall", level_id=None, geometry={}, properties={"colour_rgb": [235, 230, 210]})
    tiles = Element(id="R1", category="roof", level_id=None, geometry={}, properties={"colour_rgb": [170, 80, 50]})
    bare = Element(id="W3", category="wall", level_id=None, geometry={}, properties={})
    assert classify(brick)[1] == "brick"
    assert classify(plaster)[1] == "plaster_paint"
    assert classify(tiles)[1] == "roof_tiles" and classify(tiles)[0] == "Clay roof tiles"
    name, cls, conf, src = classify(bare)
    assert src == "class default" and conf < classify(plaster)[2]   # no evidence -> lower confidence


def test_relationship_graph_on_synthetic(synthetic_job):
    m = json.loads((synthetic_job / "model.json").read_text())
    g = m["metadata"]["relationship_graph"]
    assert g["edges_by_type"].get("hosts", 0) == 3            # 1 door + 2 windows in their walls
    assert g["edges_by_type"].get("bounded_by", 0) >= 4       # rooms bounded by walls
    assert g["issues_by_type"].get("opening without a valid host wall", 0) == 0
    assert g["issues_by_type"].get("duplicate wall", 0) == 0


def test_ifc_quantities_and_materials(synthetic_job):
    f = ifcopenshell.open(str(synthetic_job / "model.ifc"))
    for w in f.by_type("IfcWall"):
        q = ue.get_psets(w, qtos_only=True)["Qto_WallBaseQuantities"]
        assert q["Length"] > 0 and q["Height"] > 0 and q["Width"] > 0
        assert q["NetSideArea"] <= q["GrossSideArea"] + 1e-9
    walls_with_openings = [w for w in f.by_type("IfcWall") if w.HasOpenings]
    assert walls_with_openings
    q = ue.get_psets(walls_with_openings[0], qtos_only=True)["Qto_WallBaseQuantities"]
    assert q["NetSideArea"] < q["GrossSideArea"]               # openings deducted
    for d in f.by_type("IfcDoor") + f.by_type("IfcWindow"):
        qs = ue.get_psets(d, qtos_only=True)
        assert any("Width" in v for v in qs.values())
    # room volumes stay in model.json but are not exported (reference style: export_exclude)
    assert not f.by_type("IfcSpace")
    props = ue.get_psets(f.by_type("IfcWall")[0])["Scan2BIM_Properties"]
    assert "material_class" in props and "material_confidence" in props


def test_noise_flags_and_analysis(synthetic_job):
    st = json.loads((synthetic_job / "state.json").read_text())
    a = st["stages"]["features"]["result"]["analysis"]
    assert a["available"] and a["plane_noise_sigma_mm"] is not None
    # the synthetic scan has 2 mm Gaussian noise: the measured plane sigma is of that order
    assert 0.5 <= a["plane_noise_sigma_mm"] <= 8.0
    assert a["isolated_return_share"] < 0.01                   # clean scan: almost nothing isolated
    assert a["recommended"]["tolerance_mm"] >= 10


def test_fine_semantic_names_furniture():
    """A cluster voted 'bed' by a fine-class model is named; S3DIS alone would say clutter."""
    from scan2bim.reconstruct.objects import detect_objects
    from scan2bim.reconstruct.regionpts import RegionPoints
    rng = np.random.default_rng(0)
    n = 4000
    xyz = np.column_stack((rng.uniform(1, 3, n), rng.uniform(1, 2.6, n), rng.uniform(0.1, 0.6, n)))
    cls = np.full(n, 7, np.uint8)  # CLUTTER
    pts = RegionPoints(xyz, np.tile([0, 0, 1.0], (n, 1)), cls, xyz[:, 2], np.zeros((n, 3), np.uint8))
    coarse_names = ["ceiling", "floor", "wall", "beam", "column", "window", "door", "table", "chair", "sofa",
                    "bookcase", "board", "clutter"]
    coarse = (np.full(n, 12), np.full(n, 0.6, np.float32), coarse_names)
    fine_names = ["wall", "chair", "floor", "bed"]
    fine = (np.full(n, 3), np.full(n, 0.8, np.float32), fine_names)
    objs = detect_objects(pts, [], 0.0, 2.7, *coarse, None, fine=fine)
    assert len(objs) == 1
    o = objs[0]
    assert o.category == "furniture" and o.subtype == "bed"
    assert o.evidence["fine_semantic_vote"]["label"] == "bed"
    objs2 = detect_objects(pts, [], 0.0, 2.7, *coarse, None)
    assert objs2[0].subtype != "bed"
