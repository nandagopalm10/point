import json
import zipfile

import ifcopenshell
import pytest

from scan2bim.bim.model import BuildingModel
from scan2bim.corrections import apply_corrections, record
from scan2bim.export.ifc_export import IfcExporter, validate_ifc


def test_ifc_is_valid_and_semantic(synthetic_job):
    v = validate_ifc(synthetic_job / "model.ifc")
    assert v["valid"], (v["schema_errors"][:3], v["geometry_failures"][:3])
    f = ifcopenshell.open(str(synthetic_job / "model.ifc"))
    assert len(f.by_type("IfcWall")) == 5
    assert len(f.by_type("IfcDoor")) == 1 and len(f.by_type("IfcWindow")) == 2
    # openings void their host walls and are filled by the door/window
    assert len(f.by_type("IfcRelVoidsElement")) == 3 and len(f.by_type("IfcRelFillsElement")) == 3
    assert not f.by_type("IfcSpace") and f.by_type("IfcBuildingStorey")   # spaces not exported (reference style)
    unit = [u for u in f.by_type("IfcSIUnit") if u.UnitType == "LENGTHUNIT"][0]
    assert unit.Name == "METRE" and unit.Prefix is None
    # no building element is a point-cloud mesh: triangulated geometry is reserved for terrain
    for p in f.by_type("IfcProduct"):
        if p.Representation is None:
            continue
        tess = [i for r in p.Representation.Representations for i in r.Items if i.is_a("IfcTriangulatedFaceSet")]
        # ...except the ground-following site floor slab (reference style, one continuous slab)
        assert not tess or p.is_a("IfcGeographicElement") or p.Name == "Site floor", p.is_a()
    # buildings + roads / paving by default: no terrain, water or trees
    assert not f.by_type("IfcGeographicElement")


def test_revit_package_has_original_coordinates(synthetic_job):
    with zipfile.ZipFile(synthetic_job / "revit_package.zip") as z:
        data = json.loads(z.read("model.revit.json"))
        assert "model.ifc" in z.namelist()
    assert data["schema"] == "scan2bim.revit/1"
    walls = [e for e in data["elements"] if e["category"] == "wall"]
    xs = [e["geometry"]["start"][0] for e in walls]
    assert min(xs) > 99.0  # synthetic building sits at x≈100..110 in source coordinates
    assert {e["method"] for e in data["elements"]} >= {"Wall.Create", "Floor.Create", "FamilyInstance.Door"}


def test_corrections_lock_and_replay(synthetic_job, tmp_path):
    job = tmp_path / "corr"
    job.mkdir()
    m = BuildingModel.load(synthetic_job / "model.json")
    wall = next(e for e in m.elements if e.category == "wall")
    record(job, {"op": "update_geometry", "element_id": wall.id, "geometry": {"thickness": 0.3}}, m)
    assert m.get(wall.id).geometry["thickness"] == 0.3
    record(job, {"op": "approve", "element_id": wall.id}, m)
    assert m.get(wall.id).locked
    with pytest.raises(PermissionError):
        record(job, {"op": "delete", "element_id": wall.id}, m)
    # re-assembled model without the approved element id: snapshot is restored, duplicates rejected
    fresh = BuildingModel.load(synthetic_job / "model.json")
    fresh_wall = fresh.get(wall.id)
    fresh_wall.id = "WALL-regenerated"
    apply_corrections(fresh, job / "corrections.json")
    restored = fresh.get(wall.id)
    assert restored is not None and restored.locked and restored.geometry["thickness"] == 0.3
    assert fresh.get("WALL-regenerated").status == "rejected"
    fb = (job / "training_feedback.jsonl").read_text().splitlines()
    assert len(fb) == 2  # the refused delete is not logged


def test_split_and_merge_walls_roundtrip(synthetic_job, tmp_path):
    m = BuildingModel.load(synthetic_job / "model.json")
    wall = max((e for e in m.elements if e.category == "wall"), key=lambda e: e.properties["length"])
    L = wall.properties["length"]
    op = record(tmp_path, {"op": "split", "element_id": wall.id, "at": L / 2}, m)
    second = m.get(op["result_id"])
    assert second is not None
    op2 = record(tmp_path, {"op": "merge", "element_ids": [wall.id, second.id]}, m)
    merged = m.get(op2["result_id"])
    a, b = merged.geometry["start"], merged.geometry["end"]
    assert abs(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 - L) < 1e-3
    out = IfcExporter(m).export(tmp_path / "corrected.ifc")
    assert not out["skipped"]
    assert validate_ifc(tmp_path / "corrected.ifc")["valid"]
