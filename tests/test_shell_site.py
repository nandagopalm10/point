import numpy as np
from shapely.geometry import Polygon, box

from scan2bim.reconstruct.floors import rectilinear_outline
from scan2bim.reconstruct.shell import regularise_shell
from scan2bim.reconstruct.site import constrained_tin
from scan2bim.reconstruct.walls import WallFit


def _wall(a, b, t=0.2, measured=True):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    phi = float(np.arctan2(-d[0], d[1]))
    n = np.array([np.cos(phi), np.sin(phi)])
    w = WallFit(phi, float(a @ n), float(a @ d), float(b @ d), t, 0.0, 2.8, measured, [], 1000, 0.003)
    w.compute_endpoints()
    return w


def test_shell_closes_fragmented_rotated_box():
    """A 10 x 6 m building rotated 30 deg, walls broken by gaps (doors / occlusion) and one
    duplicate fragment: the shell is 4 continuous walls on the true centrelines."""
    ang = np.radians(30)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    t = 0.2
    segs = [((0.1, 0.1), (4.0, 0.1)), ((5.2, 0.1), (9.9, 0.1)),          # south, 1.2 m gap
            ((9.9, 0.1), (9.9, 5.9)),                                  # east
            ((9.9, 5.9), (6.0, 5.9)), ((4.5, 5.9), (0.1, 5.9)),          # north, 1.5 m gap
            ((0.1, 5.9), (0.1, 0.1)),                                  # west
            ((2.0, 0.1), (3.5, 0.1))]                                  # duplicate piece
    walls = [_wall(R @ np.array(a), R @ np.array(b), t) for a, b in segs]
    fallback = Polygon([R @ np.array(p) for p in [(0, 0), (10, 0), (10, 6), (0, 6)]])
    out, fp, info = regularise_shell(walls, fallback, float(ang), 0.0, 0.2)
    assert info["applied"], info
    shell = [w for w in out if getattr(w, "shell", False)]
    assert len(shell) == 4 and len(out) == 4
    assert abs(fp.area - 60.0) < 0.3
    lens = sorted(w.length for w in shell)
    assert np.allclose(lens, [5.8, 5.8, 9.8, 9.8], atol=0.01)
    for w in shell:
        assert abs(w.thickness - t) < 1e-6 and w.evidence_coverage > 0.7


def test_constrained_tin_has_exact_building_hole():
    site = box(0, 0, 40, 30)
    hole = box(10, 10, 18.5, 17.25)
    surface = site.difference(hole)
    zg = np.zeros((60, 80)) + 2.0
    V, F = constrained_tin(surface, zg, 0.5, (0.0, 0.0), spacing=1.0)
    area = 0.0
    for f in F:
        a, b, c = V[f, :2]
        area += abs(np.cross(b - a, c - a)) / 2
    assert abs(area - surface.area) < 1e-6 * surface.area + 1e-6
    assert np.allclose(V[:, 2], 2.0)
    # hole corners are vertices of the TIN (no staircase around the building)
    for cx, cy in hole.exterior.coords[:-1]:
        assert np.min(np.hypot(V[:, 0] - cx, V[:, 1] - cy)) < 1e-3


def test_rectilinear_outline_of_noisy_mask():
    mask = np.zeros((60, 80), bool)
    mask[10:40, 10:70] = True
    mask[40:50, 10:30] = True            # L-shape
    rng = np.random.default_rng(0)
    noise = rng.random(mask.shape) < 0.02
    edge = mask ^ np.roll(mask, 1, 0)
    mask = mask ^ (noise & edge)         # ragged boundary pixels
    poly = rectilinear_outline(mask, 0.1, np.zeros(2), 0.0)
    assert poly is not None
    assert len(poly.exterior.coords) - 1 == 6
    assert abs(poly.area - (3.0 * 6.0 + 1.0 * 2.0)) < 0.25


def test_thin_roof_patch_is_not_a_polygon():
    """A sliver of roof points (one cell wide) must not produce a 2-point 'polygon'."""
    from scan2bim.reconstruct.roof import _plane_outline
    x = np.linspace(0, 12, 600)
    xy = np.column_stack((x, np.zeros_like(x)))
    out = _plane_outline(xy, min_area=0.0)
    assert out is None or len(out) >= 3
