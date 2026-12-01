"""Curved walls, roof topology, instance splitting, measured furniture parts, new corrections."""
import json

import numpy as np

from scan2bim.bim.model import BuildingModel, Element
from scan2bim.corrections import _apply
from scan2bim.processing.scene import VERTICAL
from scan2bim.reconstruct.curved import detect_curved_walls
from scan2bim.reconstruct.objects import furniture_parts, split_instances
from scan2bim.reconstruct.roof_model import RoofQuad, _quad
from scan2bim.reconstruct.roof_topology import roof_topology


def test_curved_wall_from_two_faces():
    """Quarter-circle wall, centreline radius 6 m, 0.25 m thick, both faces scanned."""
    rng = np.random.default_rng(0)
    R, T = 6.0, 0.25
    pts = []
    for r in (R - T / 2, R + T / 2):
        a = rng.uniform(0, np.pi / 2, 9000)
        z = rng.uniform(0.0, 2.6, 9000)
        rr = r + rng.normal(0, 0.002, 9000)
        pts.append(np.column_stack((10 + rr * np.cos(a), 20 + rr * np.sin(a), z)))
    xyz = np.vstack(pts)
    cls = np.full(len(xyz), VERTICAL, np.uint8)
    walls = detect_curved_walls(xyz, cls, xyz, 0.0, None, 0.15)
    assert len(walls) == 1
    w = walls[0]
    cv = w.curve
    assert np.allclose(cv["center"], [10, 20], atol=0.02)
    assert abs(cv["radius"] - R) < 0.01
    assert w.measured_thickness and abs(w.thickness - T) < 0.01
    assert abs(np.degrees(cv["a1"] - cv["a0"]) - 90) < 3


def test_straight_wall_is_not_curved():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 8, 8000)
    xyz = np.column_stack((x, rng.normal(0, 0.002, 8000), rng.uniform(0, 2.6, 8000)))
    assert detect_curved_walls(xyz, np.full(8000, VERTICAL, np.uint8), xyz, 0.0, None, 0.15) == []


def _gable(cx=0.0, span=8.0, depth=10.0, pitch=20.0, ridge_z=6.0):
    t = np.tan(np.radians(pitch))
    quads = []
    for sgn in (1, -1):
        n = np.array([sgn * np.sin(np.radians(pitch)), 0.0, np.cos(np.radians(pitch))])
        d = -float(n @ np.array([cx, 0, ridge_z]))
        e = cx + sgn * span / 2
        plan = [(cx, 0), (cx, depth), (e, depth), (e, 0)]
        quads.append(RoofQuad(_quad(plan, n, d), n, d, pitch, 1000, 0.01, "gable", 0, {}))
    return quads


def test_roof_topology_gable_has_one_ridge():
    topo = roof_topology(_gable())
    assert topo["roof_type"] == "gable"
    assert len(topo["ridges"]) == 1 and not topo["valleys"]
    r = np.asarray(topo["ridges"][0])
    assert np.allclose(r[:, 2], 6.0, atol=1e-6)            # horizontal ridge at the ridge height
    assert topo["eave_z"] < topo["ridge_z"]


def test_split_touching_objects():
    rng = np.random.default_rng(2)
    a = np.column_stack((rng.uniform(0, 1.6, 3000), rng.uniform(0, 1.6, 3000), rng.uniform(0, 0.8, 3000)))
    b = a + [1.8, 0.0, 0.0]                                # two objects 0.2 m apart ...
    bridge = np.column_stack((rng.uniform(1.55, 1.85, 120), rng.uniform(0.75, 0.85, 120),
                              rng.uniform(0, 0.8, 120)))  # ... joined by a thin contact (one cluster)
    xyz = np.vstack((a, b, bridge))
    parts = split_instances(xyz, np.arange(len(xyz)))
    assert len(parts) == 2
    sizes = sorted(len(p) for p in parts)
    assert sizes[0] > 2500


def test_table_parts_measured():
    rng = np.random.default_rng(3)
    top = np.column_stack((rng.uniform(0, 1.6, 6000), rng.uniform(0, 0.9, 6000), rng.normal(0.74, 0.004, 6000)))
    legs = []
    for x, y in ((0.05, 0.05), (1.55, 0.05), (0.05, 0.85), (1.55, 0.85)):
        legs.append(np.column_stack((rng.normal(x, 0.01, 500), rng.normal(y, 0.01, 500), rng.uniform(0.02, 0.72, 500))))
    p = np.vstack([top] + legs)
    parts = furniture_parts(p, [0.8, 0.45], 0.0, 0.0, 0.76)
    kinds = [q["part"] for q in parts]
    assert kinds.count("plate") == 1 and kinds.count("leg") == 4
    plate = next(q for q in parts if q["part"] == "plate")
    assert abs(plate["center"][2] - 0.74) < 0.02 and abs(plate["size"][0] - 1.6) < 0.1


def test_new_corrections():
    m = BuildingModel("p", "b", [0, 0, 0])
    w = Element(id="W", category="wall", level_id=None,
                geometry={"kind": "wall", "start": [0, 0], "end": [4, 0], "thickness": 0.2, "base_z": 0.0,
                          "height": 2.5, "top_profile": None, "curve": None})
    roof = Element(id="R", category="roof", level_id=None, properties={},
                   geometry={"kind": "plane_polygon", "vertices": [[0, 0, 3], [4, 0, 3], [4, 3, 4], [0, 3, 4]],
                             "normal": [0, -np.sin(np.arctan(1 / 3)), np.cos(np.arctan(1 / 3))], "d": 0.0,
                             "thickness": 0.15})
    m.add(w)
    m.add(roof)
    _apply(m, {"op": "transform", "element_id": "W", "dx": 1.0, "dz": 0.5, "rotate_deg": 90})
    g = m.get("W").geometry
    assert np.allclose(g["start"], [3, -2], atol=1e-9) and np.allclose(g["end"], [3, 2], atol=1e-9)
    assert g["base_z"] == 0.5
    _apply(m, {"op": "set_material", "element_id": "W", "material": "Brick"})
    assert m.get("W").material == "Brick" and m.get("W").properties["material_source"] == "user"
    _apply(m, {"op": "roof_edit", "element_id": "R", "dz": 0.2, "pitch_delta_deg": 5})
    V = np.asarray(m.get("R").geometry["vertices"])
    n = np.asarray(m.get("R").geometry["normal"])
    assert abs(np.degrees(np.arccos(n[2])) - (np.degrees(np.arctan(1 / 3)) + 5)) < 1e-6
    assert np.allclose(V @ n + m.get("R").geometry["d"], 0, atol=1e-4)      # vertices stay on the plane
    assert abs(V[:, 2].min() - 3.2) < 1e-6                                   # eave raised by dz, kept as pivot
    _apply(m, {"op": "add_level", "name": "Mezzanine", "elevation": 3.4})
    assert any(lv.name == "Mezzanine" and lv.elevation == 3.4 for lv in m.levels)


def test_synthetic_job_has_roof_topology_and_trees_field(synthetic_job):
    m = json.loads((synthetic_job / "model.json").read_text())
    roofs = [e for e in m["elements"] if e["category"] == "roof"]
    assert roofs and all("building_roof_type" in r["properties"] for r in roofs)
