"""Ground-truth accuracy of the full pipeline on a synthetic scan with known geometry."""
import json

import numpy as np
import pytest

from synthetic import TRUTH


@pytest.fixture(scope="module")
def model(synthetic_job):
    m = json.loads((synthetic_job / "model.json").read_text())
    m["_off"] = np.asarray(m["offset"])
    return m


def _walls(m):
    out = []
    for e in m["elements"]:
        if e["category"] == "wall":
            g = e["geometry"]
            out.append((np.asarray(g["start"]) + m["_off"][:2], np.asarray(g["end"]) + m["_off"][:2], g, e))
    return out


def test_levels_floor_and_ceiling(model):
    assert len(model["levels"]) == 1
    lv = model["levels"][0]
    assert abs(lv["elevation"] + model["_off"][2] - TRUTH["floor_z"]) < 0.005
    assert abs(lv["ceiling_z"] + model["_off"][2] - TRUTH["ceiling_z"]) < 0.005


def test_exterior_walls_position_and_thickness(model):
    ox, oy = TRUTH["origin"]
    W, D = TRUTH["size"]
    te = TRUTH["ext_thickness"]
    expected = {"x": [ox + te / 2, ox + W - te / 2], "y": [oy + te / 2, oy + D - te / 2]}
    found = {"x": [], "y": []}
    for a, b, g, e in _walls(model):
        if abs(g["thickness"] - te) < 0.01:
            axis = "x" if abs(a[0] - b[0]) < 0.01 else "y"
            found[axis].append(a[0] if axis == "x" else a[1])
            assert e["properties"]["thickness_source"] == "measured"
            assert abs(g["thickness"] - te) < 0.005
            assert abs(g["height"] - TRUTH["ceiling_z"]) < 0.02
    for axis in "xy":
        for v in expected[axis]:
            assert any(abs(f - v) < 0.005 for f in found[axis]), (axis, v, found[axis])


def test_partition_and_door(model):
    walls = [w for w in _walls(model) if abs(w[2]["thickness"] - TRUTH["int_thickness"]) < 0.01]
    assert len(walls) == 1
    a, b, g, e = walls[0]
    assert abs(a[0] - (TRUTH["origin"][0] + TRUTH["partition_x"])) < 0.005
    doors = [x for x in model["elements"] if x["category"] == "door"]
    assert len(doors) == 1
    d = doors[0]["geometry"]
    assert d["host"] == e["id"]
    y0 = a[1] + d["offset"] * np.sign(b[1] - a[1]) if b[1] > a[1] else a[1] - d["offset"] - d["width"]
    assert abs(y0 - (TRUTH["origin"][1] + TRUTH["door"]["offset"])) < 0.02
    assert abs(d["width"] - TRUTH["door"]["width"]) < 0.02
    assert abs(d["height"] - TRUTH["door"]["height"]) < 0.02


def test_windows(model):
    wins = sorted((x["geometry"] for x in model["elements"] if x["category"] == "window"), key=lambda g: g["width"])
    truth = sorted(TRUTH["windows"], key=lambda w: w["width"])
    assert len(wins) == len(truth)
    for g, t in zip(wins, truth):
        assert abs(g["width"] - t["width"]) < 0.02
        assert abs(g["height"] - t["height"]) < 0.02
        assert abs(g["sill"] - t["sill"]) < 0.02


def test_rooms_areas(model):
    te, ti = TRUTH["ext_thickness"], TRUTH["int_thickness"]
    W, D = TRUTH["size"]
    inner_d = D - 2 * te
    truth = sorted([(TRUTH["partition_x"] - ti / 2 - te) * inner_d, (W - te - TRUTH["partition_x"] - ti / 2) * inner_d])
    rooms = sorted(e["properties"]["area"] for e in model["elements"] if e["category"] == "space")
    assert len(rooms) == 2
    for r, t in zip(rooms, truth):
        assert abs(r - t) / t < 0.03


def test_unknown_object_not_forced_into_a_class(model):
    objs = [e for e in model["elements"] if e["category"] in ("unclassified", "furniture")]
    assert objs, "the table should be reconstructed as an individual object"
    assert all(e["status"] == "uncertain" for e in objs if e["category"] == "unclassified")


def test_deviation_report_measured_on_original_points(synthetic_job):
    rep = json.loads((synthetic_job / "validation_report.json").read_text())
    ov = rep["summary"]["overall"]
    # sensor noise is 2 mm (sigma): median |error| of a correct model is ~1.35 mm
    assert ov["weighted_median_deviation_m"] < 0.003
    assert ov["weighted_mean_deviation_m"] < 0.006
    walls = [e for e in rep["elements"] if e["category"] == "wall"]
    assert all(e["quality"]["coverage"] > 0.85 for e in walls)
