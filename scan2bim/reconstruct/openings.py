"""Door and window detection inside reconstructed walls.

A wall's points (both faces and the reveal volume between them) are projected to
wall coordinates (s along the wall, z up) and rasterised.  Openings are empty
rectangles that are
  * enclosed by wall evidence on the left, right and top (and bottom for windows),
  * empty through the whole wall thickness (both faces) -> not an occlusion shadow,
  * at least min_opening_width x min_opening_height.
Their edges are refined on 1 cm points (jamb, sill and head positions).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .walls import WallFit

CELL = 0.04


@dataclass
class OpeningFit:
    kind: str          # door | window | opening
    s0: float          # along wall from wall start
    s1: float
    z0: float          # absolute z
    z1: float
    confidence: float
    evidence: dict

    @property
    def width(self):
        return self.s1 - self.s0

    @property
    def height(self):
        return self.z1 - self.z0


def _wall_coords(w: WallFit, xyz: np.ndarray):
    a = np.asarray(w.start, dtype=float)
    b = np.asarray(w.end, dtype=float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / max(L, 1e-9)
    n = np.array([-t[1], t[0]])
    rel = xyz[:, :2] - a
    return rel @ t, rel @ n, L


def face_offsets(w: WallFit, d: np.ndarray) -> list[float]:
    """Offsets (signed, from the centreline) of the wall's observed face planes."""
    h = w.thickness / 2
    cands = [-h, h] if w.measured_thickness else []
    if not cands:
        hist, e = np.histogram(d, bins=np.arange(-h - 0.06, h + 0.06, 0.005))
        k = int(np.argmax(hist))
        cands = [float((e[k] + e[k + 1]) / 2)]
    return cands


def top_profile(w: WallFit, xyz: np.ndarray, base_z: float, step: float = 0.10) -> list:
    """Wall top as a simplified polyline [[s, z], ...] (gable / sloped tops)."""
    s, d, L = _wall_coords(w, xyz)
    m = (np.abs(d) <= w.thickness / 2 + 0.03) & (s >= 0) & (s <= L) & (xyz[:, 2] > base_z) & \
        (xyz[:, 2] <= w.z1 + 0.05)
    if m.sum() < 20:
        return [[0.0, w.z1], [L, w.z1]]
    nb = int(np.ceil(L / step)) + 1
    si = np.clip((s[m] / step).astype(int), 0, nb - 1)
    zt = np.full(nb, np.nan)
    order = np.argsort(si)
    si_s, z_s = si[order], xyz[m, 2][order]
    starts = np.flatnonzero(np.r_[True, si_s[1:] != si_s[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(si_s)]):
        zt[si_s[a]] = np.percentile(z_s[a:b], 99)
    ok = np.isfinite(zt)
    xs = np.arange(nb) * step + step / 2
    zt = np.interp(xs, xs[ok], zt[ok])
    zt = ndimage.median_filter(zt, size=5)
    # a wall top never dips towards the floor between two higher parts: a dip is an opening
    # or an unobserved strip, so fill valleys from both sides (gable peaks are preserved)
    zt = np.minimum(np.maximum.accumulate(zt), np.maximum.accumulate(zt[::-1])[::-1])
    pts = np.column_stack((np.clip(xs, 0, L), zt))
    pts = np.vstack(([0.0, zt[0]], pts, [L, zt[-1]]))
    simp = _douglas_peucker(pts, 0.03)
    return [[float(a), float(b)] for a, b in simp]


def _douglas_peucker(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    nrm = np.hypot(*ab) or 1e-9
    dist = np.abs(np.cross(ab, pts - a)) / nrm
    k = int(np.argmax(dist))
    if dist[k] > eps:
        left = _douglas_peucker(pts[:k + 1], eps)
        right = _douglas_peucker(pts[k:], eps)
        return np.vstack((left[:-1], right))
    return np.vstack((a, b))


def detect_openings(w: WallFit, xyz: np.ndarray, floor_z: float, top_z: float, cfg,
                    fine_xyz: np.ndarray | None = None, profile: list | None = None) -> list[OpeningFit]:
    s, d, L = _wall_coords(w, xyz)
    half = w.thickness / 2 + 0.04
    z = xyz[:, 2]
    m = (np.abs(d) <= half) & (s >= 0) & (s <= L) & (z >= floor_z - 0.05) & (z <= top_z + 0.05)
    if m.sum() < 50 or L < cfg.min_opening_width + 0.2:
        return []
    ss, zz, dd = s[m], z[m], d[m]
    ns = int(np.ceil(L / CELL)) + 1
    nz = int(np.ceil((top_z - floor_z) / CELL)) + 1
    si = np.clip((ss / CELL).astype(int), 0, ns - 1)
    zi = np.clip(((zz - floor_z) / CELL).astype(int), 0, nz - 1)
    offs = face_offsets(w, dd)
    face_occ = []
    on_face = np.zeros(len(dd), bool)
    for off in offs:
        fm = np.abs(dd - off) < 0.025
        on_face |= fm
        o = np.zeros((nz, ns), bool)
        o[zi[fm], si[fm]] = True
        face_occ.append(ndimage.binary_closing(o, structure=np.ones((2, 2))))
    occ = np.logical_or.reduce(face_occ)
    # recessed content (glass, frames, closed leaves) lies strictly between the faces
    inner = np.zeros((nz, ns), bool)
    if w.measured_thickness:
        im = (dd > min(offs) + 0.03) & (dd < max(offs) - 0.03)
    else:
        side = -np.sign(offs[0]) if offs[0] != 0 else 1.0
        im = ((dd - offs[0]) * side > 0.03) & ((dd - offs[0]) * side < w.thickness)
    inner[zi[im], si[im]] = True
    # the wall only exists below its top profile (gables): mask cells above it
    valid = np.ones((nz, ns), bool)
    if profile:
        pr = np.asarray(profile)
        topz = np.interp((np.arange(ns) + 0.5) * CELL, pr[:, 0], pr[:, 1])
        rows = ((topz - floor_z) / CELL).astype(int)
        valid = np.arange(nz)[:, None] < rows[None, :] - 1
    # the wall base is often unobserved (skirting, clutter): close it so door holes stay enclosed
    occ[:2, :] = True
    holes = ~occ & valid
    lab, nlab = ndimage.label(holes)
    out: list[OpeningFit] = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == k
        zsl, ssl = sl
        if ssl.start <= 1 or ssl.stop >= ns - 1:
            continue
        colfrac = comp.mean(axis=0)
        rowfrac = comp.mean(axis=1)
        cols = np.flatnonzero(colfrac > 0.6)
        rows = np.flatnonzero(rowfrac > 0.6)
        if len(cols) == 0 or len(rows) == 0:
            continue
        c0, c1 = ssl.start + cols[0], ssl.start + cols[-1] + 1
        r0, r1 = zsl.start + rows[0], zsl.start + rows[-1] + 1
        width, height = (c1 - c0) * CELL, (r1 - r0) * CELL
        if width < cfg.min_opening_width or height < cfg.min_opening_height:
            continue
        rect = holes[r0:r1, c0:c1]
        fill = float(rect.mean())
        if fill < 0.75:
            continue

        def frac(block):
            return float(block.mean()) if block.size else 0.0
        left = frac(occ[r0:r1, max(c0 - 3, 0):c0])
        right = frac(occ[r0:r1, c1:c1 + 3])
        above = frac(occ[r1:r1 + 3, c0:c1])
        head_ok = above >= 0.3 or not valid[min(r1 + 1, nz - 1), (c0 + c1) // 2]
        if min(left, right) < 0.35 or not head_ok:
            continue
        panel = float(inner[r0:r1, c0:c1].mean())
        if not w.measured_thickness and panel < 0.15:
            # one observed face only: an empty patch may be an occlusion shadow
            continue
        s0, s1 = c0 * CELL, c1 * CELL
        z0, z1 = floor_z + r0 * CELL, floor_z + r1 * CELL
        if fine_xyz is not None:
            s0, s1, z0, z1 = _refine_edges(w, fine_xyz, s0, s1, z0, z1, floor_z)
        at_floor = (z0 - floor_z) < 0.12
        if at_floor and (z1 - floor_z) >= cfg.door_min_height:
            kind = "door"
            z0 = floor_z
        elif not at_floor and (z0 - floor_z) >= 0.15:
            kind = "window"
        else:
            kind = "opening"
        conf = float(np.clip(0.3 + 0.25 * fill + 0.25 * min(left, right) + (0.2 if w.measured_thickness else 0.05), 0, 1))
        out.append(OpeningFit(kind, float(s0), float(s1), float(z0), float(z1), conf,
                              {"fill": fill, "jamb_left": left, "jamb_right": right, "head": above,
                               "panel_evidence": panel, "faces_observed": len(offs), "cell": CELL}))
    return _dedupe(out)


def _refine_edges(w: WallFit, xyz: np.ndarray, s0, s1, z0, z1, floor_z, search=0.08):
    s, d, L = _wall_coords(w, xyz)
    offs = face_offsets(w, d[(np.abs(d) < w.thickness / 2 + 0.05)])
    z = xyz[:, 2]
    band = np.zeros(len(d), bool)
    for off in offs:
        band |= np.abs(d - off) < 0.025
    # jambs: in the middle 60 % of the opening height, nearest points from either side
    zm0, zm1 = z0 + 0.2 * (z1 - z0), z0 + 0.8 * (z1 - z0)
    mid = band & (z > zm0) & (z < zm1)
    ls = s[mid & (s > s0 - search) & (s < s0 + search)]
    rs = s[mid & (s > s1 - search) & (s < s1 + search)]
    if len(ls):
        inside = ls[ls < (s0 + s1) / 2]
        if len(inside):
            s0 = float(np.percentile(inside, 98))
    if len(rs):
        inside = rs[rs > (s0 + s1) / 2]
        if len(inside):
            s1 = float(np.percentile(inside, 2))
    sm0, sm1 = s0 + 0.2 * (s1 - s0), s0 + 0.8 * (s1 - s0)
    col = band & (s > sm0) & (s < sm1)
    hz = z[col & (z > z1 - search) & (z < z1 + search)]
    if len(hz):
        above = hz[hz > (z0 + z1) / 2]
        if len(above):
            z1 = float(np.percentile(above, 2))
    if z0 - floor_z > 0.12:
        bz = z[col & (z > z0 - search) & (z < z0 + search)]
        below = bz[bz < (z0 + z1) / 2]
        if len(below):
            z0 = float(np.percentile(below, 98))
    return s0, s1, z0, z1


def _dedupe(ops: list[OpeningFit]) -> list[OpeningFit]:
    ops = sorted(ops, key=lambda o: -o.width * o.height)
    keep: list[OpeningFit] = []
    for o in ops:
        if any(min(o.s1, k.s1) - max(o.s0, k.s0) > 0.05 and min(o.z1, k.z1) - max(o.z0, k.z0) > 0.05
               for k in keep):
            continue
        keep.append(o)
    return sorted(keep, key=lambda o: o.s0)


def reveal_thickness(w: WallFit, xyz: np.ndarray, openings: list[OpeningFit], jamb: float = 0.06,
                     t_min: float = 0.07, t_max: float = 0.55, min_pts: int = 40) -> tuple[float, float] | None:
    """Wall thickness measured through its openings.

    The jambs, head and sill of an opening are reveal surfaces perpendicular to the wall:
    their points span the full wall depth from one face to the other.  This measures both
    faces of a wall that was scanned from one side only.  Returns (thickness, centre offset
    along the wall-local +n) or None."""
    if not openings or len(xyz) == 0:
        return None
    s, d, L = _wall_coords(w, xyz)
    z = xyz[:, 2]
    est = []
    for o in openings:
        zin = (z > o.z0 + 0.1) & (z < o.z1 - 0.1)
        side = ((np.abs(s - o.s0) < jamb) | (np.abs(s - o.s1) < jamb)) & zin
        # reveal points lie within a plausible wall depth of the centreline
        side &= np.abs(d) < t_max
        if side.sum() < min_pts:
            continue
        lo, hi = np.percentile(d[side], 4), np.percentile(d[side], 96)
        if t_min <= hi - lo <= t_max:
            est.append((hi - lo, (hi + lo) / 2, int(side.sum())))
    if not est:
        return None
    th = np.array([e[0] for e in est])
    if len(est) >= 2 and np.ptp(th) > 0.06:      # reveals disagree: not trustworthy
        return None
    wts = np.array([e[2] for e in est], float)
    return float(np.average(th, weights=wts)), float(np.average([e[1] for e in est], weights=wts))


def glazing_bars(w: WallFit, xyz: np.ndarray, o: OpeningFit, cell: float = 0.02, frame: float = 0.06,
                 min_pts: int = 40, max_bar: float = 0.12) -> dict:
    """Mullions (vertical) and transoms (horizontal) of a glazed opening.

    Laser returns from glass are sparse; frames and glazing bars return densely.  Inside the
    opening (frame excluded, within the wall depth) the column / row occupancy profiles show
    each bar as a narrow peak.  Returns offsets relative to the opening's lower-left corner."""
    s, d, L = _wall_coords(w, xyz)
    z = xyz[:, 2]
    m = (s > o.s0 + frame) & (s < o.s1 - frame) & (z > o.z0 + frame) & (z < o.z1 - frame) & \
        (np.abs(d) < w.thickness / 2 + 0.05)
    out = {"mullions": [], "transoms": [], "bar_points": int(m.sum())}
    if m.sum() < min_pts:
        return out
    W = max(int(np.ceil((o.s1 - o.s0 - 2 * frame) / cell)), 1)
    H = max(int(np.ceil((o.z1 - o.z0 - 2 * frame) / cell)), 1)
    if W < 6 or H < 6:
        return out
    si = np.clip(((s[m] - o.s0 - frame) / cell).astype(int), 0, W - 1)
    zi = np.clip(((z[m] - o.z0 - frame) / cell).astype(int), 0, H - 1)
    occ = np.zeros((H, W), bool)
    occ[zi, si] = True

    def bars(profile, n_other, origin):
        res = []
        base = np.median(profile)
        thr = max(0.45, 3 * base + 0.1)
        on = profile > thr
        k = 0
        edge = int(0.08 / cell)
        while k < len(on):
            if on[k]:
                j = k
                while j < len(on) and on[j]:
                    j += 1
                width = (j - k) * cell
                c = (k + j) / 2
                if width <= max_bar and edge <= c <= len(on) - edge:
                    res.append(round(origin + frame + c * cell, 3))
                k = j
            else:
                k += 1
        return res

    out["mullions"] = bars(occ.mean(axis=0), H, 0.0)
    out["transoms"] = bars(occ.mean(axis=1), W, 0.0)
    return out


def learned_openings(w: WallFit, xyz: np.ndarray, label: np.ndarray, conf: np.ndarray, classes: list,
                     floor_z: float, top_z: float, existing: list, min_conf: float = 0.5, cell: float = 0.05,
                     band: float = 0.12, min_pts: int = 60, window_conf: float | None = None,
                     window_min_pts: int | None = None, w_pct: float = 10.0, h_pct: float = 5.0,
                     fine_xyz: np.ndarray | None = None) -> list:
    """Doors / windows from the points the reference-trained classifier labels door / window.

    Closed doors, glazing and doors whose leaf stands in the opening leave no hole for the
    occupancy detector.  The labelled points inside the wall band are rasterised along the
    wall (s, z) in ``cell`` steps; a horizontal closing (up to 1 m) bridges the two jambs and
    the head of a frame; each component's bounding box is an opening when its size fits the
    kind (door: 0.6-2.6 m wide, >= 1.6 m high, at the floor; window: 0.3-4 m wide,
    0.3-2.6 m high, sill >= 0.2 m).  Openings overlapping one already found are skipped.

    Edges are robust extents of the labelled points (``w_pct`` / ``h_pct`` percentiles: the
    frame, architrave and stray labels would otherwise widen the opening - calibrated on
    the reference model's doors) and, when ``fine_xyz`` is given, snapped to the scanned
    jambs / head on the wall faces (``_refine_edges``, +-8 cm)."""
    from scipy import ndimage

    if not {"door", "window"} & set(classes):
        return []
    s, d, L = _wall_coords(w, xyz)
    m = (np.abs(d) <= w.thickness / 2 + band) & (s >= 0) & (s <= L) & (xyz[:, 2] >= floor_z - 0.05) & \
        (xyz[:, 2] <= top_z)
    out = []
    for kind in ("door", "window"):
        if kind not in classes:
            continue
        kc = window_conf if (kind == "window" and window_conf is not None) else min_conf
        k = (label == classes.index(kind)) & (conf >= kc) & m
        if k.sum() < min_pts:
            continue
        ss, zz = s[k], xyz[k, 2]
        ni, nj = int(np.ceil(L / cell)) + 1, int(np.ceil((top_z - floor_z + 0.05) / cell)) + 1
        img = np.zeros((ni, nj), bool)
        img[np.clip((ss / cell).astype(int), 0, ni - 1), np.clip(((zz - floor_z + 0.05) / cell).astype(int), 0, nj - 1)] = True
        img = ndimage.binary_closing(img, structure=np.ones((int(1.0 / cell), 3), bool))
        img = ndimage.binary_fill_holes(img)
        lab_, nc = ndimage.label(img)
        for sl in ndimage.find_objects(lab_):
            if sl is None:
                continue
            i0, i1 = sl[0].start, sl[0].stop
            j0, j1 = sl[1].start, sl[1].stop
            s0, s1 = i0 * cell, min(i1 * cell, L)
            z0, z1 = floor_z - 0.05 + j0 * cell, min(floor_z - 0.05 + j1 * cell, top_z)
            inside = (ss >= s0) & (ss <= s1) & (zz >= z0) & (zz <= z1)
            if inside.sum() < (window_min_pts if (kind == "window" and window_min_pts) else min_pts):
                continue
            si, zi = ss[inside], zz[inside]
            s0, s1 = (float(v) for v in np.percentile(si, [w_pct, 100 - w_pct]))
            z1 = float(np.percentile(zi, 100 - h_pct))
            z0 = float(np.percentile(zi, h_pct)) if kind == "window" else z0
            if fine_xyz is not None and len(fine_xyz):
                r0, r1, rz0, rz1 = _refine_edges(w, fine_xyz, s0, s1, z0 if kind == "window" else floor_z, z1, floor_z)
                if 0.5 * (s1 - s0) < r1 - r0 < 1.5 * (s1 - s0):
                    s0, s1, z1 = r0, r1, rz1
                    if kind == "window":
                        z0 = rz0
            W, H = s1 - s0, z1 - z0
            if kind == "door":
                if not (0.6 <= W <= 2.6 and H >= 1.6 and z0 - floor_z <= 0.3):
                    continue
                z0 = floor_z
            else:
                if not (0.3 <= W <= 4.0 and 0.3 <= H <= 2.6 and z0 - floor_z >= 0.2):
                    continue
            if any(min(s1, o.s1) - max(s0, o.s0) > 0.3 * min(W, o.width) and min(z1, o.z1) - max(z0, o.z0) > 0.2
                   for o in list(existing) + out):
                continue
            c = float(np.clip(np.mean(conf[k][inside]), 0, 1))
            out.append(OpeningFit(kind, float(s0), float(s1), float(z0), float(z1), round(0.5 * c + 0.3, 3),
                                  {"method": "learned (PTv3 reference-trained door / window points)",
                                   "labelled_points": int(inside.sum()), "mean_label_conf": round(c, 3)}))
    return out
