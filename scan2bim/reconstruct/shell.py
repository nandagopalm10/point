"""Building shell regularisation: fragments -> one closed, editable building envelope.

Scan-derived walls come in pieces (occlusion by vegetation, furniture, doors, single faces
seen twice).  A BIM author models a building as a closed footprint whose exterior walls
are continuous, joined at their centrelines, with one roof system covering it.  This
module recovers that structure from the measured evidence, for any building:

  1. footprint: measured walls are rasterised in the building frame, morphologically
     closed (bridges door gaps / occlusions up to ``close_m``) and hole-filled
  2. rectilinear regularisation (buildings whose walls follow the frame): the boundary is
     traced on the frame-aligned grid, steps shorter than ``min_edge`` are collapsed, and
     every edge is moved to the length-weighted outer face of the measured walls along it
  3. each footprint edge becomes one exterior wall (thickness measured from the absorbed
     walls); the fragments it absorbs are removed.  Edge length not backed by scan
     evidence is recorded per wall (``inferred`` intervals) and lowers its confidence
  4. interior walls are snapped onto the shell centrelines
  5. roof areas left uncovered by the parametric roof are filled with planes fitted to
     the observed top surfaces (no evidence -> no roof: open courtyards stay open)

Non-rectilinear buildings keep their measured walls (the footprint is still simplified).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .walls import WallFit

ALIGN_TOL_DEG = 5.0


def _rot(xy: np.ndarray, ang: float) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return np.asarray(xy, float) @ np.array([[c, -s], [s, c]])  # rotate by -ang (world -> frame)


def _unrot(xy: np.ndarray, ang: float) -> np.ndarray:
    return _rot(xy, -ang)


def _wall_rect(w: WallFit) -> np.ndarray:
    a, b = np.asarray(w.start, float), np.asarray(w.end, float)
    L = np.linalg.norm(b - a)
    t = (b - a) / max(L, 1e-9)
    n = np.array([-t[1], t[0]]) * w.thickness / 2
    e = t * w.thickness / 2
    return np.array([a - e + n, b + e + n, b + e - n, a - e - n])


def aligned_fraction(walls: list[WallFit], frame: float, tol_deg: float = ALIGN_TOL_DEG) -> float:
    tot = sum(w.length for w in walls)
    if tot <= 0:
        return 0.0
    ok = 0.0
    for w in walls:
        d = np.asarray(w.end) - np.asarray(w.start)
        ang = np.arctan2(d[1], d[0]) - frame
        dev = abs(np.degrees(np.angle(np.exp(4j * ang)))) / 4
        if dev <= tol_deg:
            ok += w.length
    return ok / tot


def _trace_rectilinear(mask: np.ndarray) -> np.ndarray:
    """Axis-aligned boundary (pixel centres) of the largest component; 8-connected diagonal
    moves are replaced by an axis step through the inside pixel."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2))
    c = max(cnts, key=cv2.contourArea)[:, 0, :]
    out = []
    H, W = mask.shape
    for i in range(len(c)):
        p, q = c[i], c[(i + 1) % len(c)]
        out.append(p)
        if p[0] != q[0] and p[1] != q[1]:
            a, b = (q[0], p[1]), (p[0], q[1])
            inside_a = 0 <= a[1] < H and 0 <= a[0] < W and mask[a[1], a[0]]
            out.append(np.array(a if inside_a else b))
    pts = np.asarray(out, float)
    # drop collinear vertices
    keep = []
    n = len(pts)
    for i in range(n):
        a, b, c2 = pts[i - 1], pts[i], pts[(i + 1) % n]
        if np.allclose(a, b):
            continue
        if (a[0] == b[0] == c2[0]) or (a[1] == b[1] == c2[1]):
            continue
        keep.append(b)
    return np.asarray(keep)


def _edges_from_vertices(v: np.ndarray) -> list[dict]:
    """Rectilinear polygon -> alternating edges {axis: 0 (horizontal: y const) | 1, c, s0, s1}."""
    edges = []
    n = len(v)
    for i in range(n):
        a, b = v[i], v[(i + 1) % n]
        if abs(a[1] - b[1]) < 1e-9:
            edges.append({"axis": 0, "c": float(a[1]), "s0": float(a[0]), "s1": float(b[0])})
        else:
            edges.append({"axis": 1, "c": float(a[0]), "s0": float(a[1]), "s1": float(b[1])})
    return edges


def _vertices_from_edges(edges: list[dict]) -> np.ndarray:
    n = len(edges)
    v = []
    for i in range(n):
        e, f = edges[i - 1], edges[i]
        # vertex where edge i-1 meets edge i (start of edge i)
        if e["axis"] == 0:
            v.append((f["c"], e["c"]))
        else:
            v.append((e["c"], f["c"]))
    return np.asarray(v, float)


def _collapse_steps(edges: list[dict], min_edge: float) -> list[dict]:
    """Remove edges shorter than ``min_edge``: their two (parallel) neighbours merge into one
    edge at the length-weighted coordinate.  Keeps the H/V alternation."""
    changed = True
    while changed and len(edges) > 4:
        changed = False
        v = _vertices_from_edges(edges)
        n = len(edges)
        lens = [float(np.linalg.norm(v[(i + 1) % n] - v[i])) for i in range(n)]
        k = int(np.argmin(lens))
        if lens[k] >= min_edge:
            break
        p, q = (k - 1) % n, (k + 1) % n
        lp, lq = max(lens[p], 1e-6), max(lens[q], 1e-6)
        merged = dict(edges[p])
        merged["c"] = (edges[p]["c"] * lp + edges[q]["c"] * lq) / (lp + lq)
        new = []
        for i in range(n):
            if i == k or i == q:
                continue
            new.append(merged if i == p else edges[i])
        # re-merge consecutive same-axis edges (possible after removals)
        fixed = []
        for e in new:
            if fixed and fixed[-1]["axis"] == e["axis"]:
                fixed[-1]["c"] = (fixed[-1]["c"] + e["c"]) / 2
                continue
            fixed.append(e)
        if len(fixed) > 1 and fixed[0]["axis"] == fixed[-1]["axis"]:
            fixed[0]["c"] = (fixed[0]["c"] + fixed[-1]["c"]) / 2
            fixed.pop()
        if len(fixed) < 4 or len(fixed) % 2:
            break
        edges = fixed
        changed = True
    return edges


def _frame_walls(walls: list[WallFit], frame: float) -> list[dict]:
    out = []
    for w in walls:
        a, b = _rot(np.asarray(w.start, float), frame), _rot(np.asarray(w.end, float), frame)
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            continue
        ang = np.degrees(np.arctan2(d[1], d[0]))
        dev0 = abs(np.angle(np.exp(2j * np.radians(ang)))) * 180 / np.pi / 2       # vs horizontal
        dev1 = abs(np.angle(np.exp(2j * np.radians(ang - 90)))) * 180 / np.pi / 2  # vs vertical
        if min(dev0, dev1) > ALIGN_TOL_DEG:
            continue
        axis = 0 if dev0 <= dev1 else 1
        c = float((a[1] + b[1]) / 2) if axis == 0 else float((a[0] + b[0]) / 2)
        s0, s1 = sorted((float(a[0]), float(b[0]))) if axis == 0 else sorted((float(a[1]), float(b[1])))
        out.append({"w": w, "axis": axis, "c": c, "s0": s0, "s1": s1, "L": L, "a": a, "b": b})
    return out


def _union_len(iv: list[tuple[float, float]]) -> float:
    tot, cur0, cur1 = 0.0, None, None
    for a, b in sorted(iv):
        if cur1 is None or a > cur1:
            if cur1 is not None:
                tot += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None:
        tot += cur1 - cur0
    return tot


def _gaps(iv: list[tuple[float, float]], lo: float, hi: float, min_gap: float = 0.3) -> list[list[float]]:
    out, cur = [], lo
    for a, b in sorted(iv):
        if a > cur + min_gap:
            out.append([cur, min(a, hi)])
        cur = max(cur, b)
    if hi > cur + min_gap:
        out.append([cur, hi])
    return out


def regularise_shell(walls: list[WallFit], fallback: Polygon, frame: float, floor_z: float,
                     default_thickness: float, **kw) -> tuple[list[WallFit], Polygon, dict]:
    """Returns (walls with the regularised shell, footprint polygon, log info)."""
    n_in = len(walls)
    out, fp, info = _regularise_shell(walls, fallback, frame, floor_z, default_thickness, **kw)
    other = info.pop("_other", [])
    if other:
        if info.get("applied"):
            # shell edges with no evidence next to the wing are its connection, not a wall
            shell = [w for w in out if getattr(w, "shell", False)]
            drop = []
            for s_ in shell:
                if s_.evidence_coverage >= 0.2:
                    continue
                mid = (np.asarray(s_.start) + np.asarray(s_.end)) / 2
                if any(_seg_dist(mid, w) < 1.0 for w in other):
                    drop.append(s_)
            out = [w for w in out if all(w is not d for d in drop)]
            info["dropped_wing_edges"] = len(drop)
        ids = {id(w) for w in out}
        out = out + [w for w in other if id(w) not in ids]
    assert len(out) <= n_in + 200
    return out, fp, info


def _seg_dist(p, w: WallFit) -> float:
    a, b = np.asarray(w.start, float), np.asarray(w.end, float)
    d = b - a
    t = np.clip((p - a) @ d / max(d @ d, 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * d)))


def _regularise_shell(walls: list[WallFit], fallback: Polygon, frame: float, floor_z: float,
                      default_thickness: float, cell: float = 0.1, close_m: float = 1.6,
                      min_edge: float = 0.35, face_tol: float = 0.35) -> tuple[list[WallFit], Polygon, dict]:
    info = {"applied": False}
    for w in walls:
        if w.start is None:
            w.compute_endpoints()
    if len(walls) < 3:
        return walls, fallback, {**info, "reason": "fewer than 3 walls"}
    align = aligned_fraction(walls, frame)
    info["aligned_fraction"] = round(align, 3)
    # a wing in a second direction (e.g. 45 deg): the shell is built from the dominant-frame
    # walls; the other walls are kept as measured
    other: list[WallFit] = []
    if 0.55 <= align < 0.8:
        def dev(w):
            d = np.asarray(w.end) - np.asarray(w.start)
            return abs(np.degrees(np.angle(np.exp(4j * (np.arctan2(d[1], d[0]) - frame))))) / 4
        other = [w for w in walls if dev(w) > ALIGN_TOL_DEG]
        walls = [w for w in walls if dev(w) <= ALIGN_TOL_DEG]
        info["second_direction_walls"] = len(other)
        info["_other"] = other
        align = 1.0
        if len(walls) < 3:
            return walls + other, fallback, {**info, "reason": "too few dominant-frame walls"}
    # --- footprint mask in the building frame -------------------------------------------
    rects = [_rot(_wall_rect(w), frame) for w in walls if w.length > 0.05]
    fb = _rot(np.asarray(fallback.exterior.coords), frame) if not fallback.is_empty else np.zeros((0, 2))
    allp = np.vstack(rects + ([fb] if len(fb) else []))
    lo = allp.min(axis=0) - close_m - 1.0
    hi = allp.max(axis=0) + close_m + 1.0
    W, H = (np.ceil((hi - lo) / cell).astype(int) + 1)
    if W * H > 25_000_000:
        return walls, fallback, {**info, "reason": "footprint raster too large"}

    def to_px(p):
        return np.round((p - lo) / cell).astype(np.int32)

    mw = np.zeros((H, W), np.uint8)
    for r in rects:
        cv2.fillPoly(mw, [to_px(r)], 1)
    k = int(round(close_m / cell)) | 1
    closed = cv2.morphologyEx(mw, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    filled = ndimage.binary_fill_holes(closed)
    mfb = np.zeros((H, W), np.uint8)
    if len(fb):
        cv2.fillPoly(mfb, [to_px(fb)], 1)
    mask = filled | (mfb > 0)
    ko = max(int(round(0.5 / cell)), 1)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8)) > 0
    lab, n = ndimage.label(mask)
    if n == 0:
        return walls, fallback, {**info, "reason": "empty footprint"}
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    mask = lab == (int(np.argmax(sizes)) + 1)

    if align < 0.8:
        # free-form building: simplified measured outline, walls unchanged
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 0.8, True)[:, 0, :].astype(float)
        poly = Polygon(_unrot(c * cell + lo, frame)).buffer(cell / 2, join_style=2)
        if poly.is_valid and poly.area > 1:
            return walls, poly, {**info, "reason": "walls not frame-aligned; outline simplified only"}
        return walls, fallback, {**info, "reason": "walls not frame-aligned"}

    v = _trace_rectilinear(mask)
    if len(v) < 4:
        return walls, fallback, {**info, "reason": "no rectilinear boundary"}
    v = v * cell + lo
    edges = _edges_from_vertices(v)
    if len(edges) % 2:
        return walls, fallback, {**info, "reason": "non-alternating boundary"}
    ccw = Polygon(v).exterior.is_ccw
    # boundary at pixel centres -> pixel edges (half a cell outward)
    for e in edges:
        e["out"] = _outward(e, ccw)
        e["c"] += e["out"] * cell / 2
    edges = _collapse_steps(edges, min_edge)
    if len(edges) < 4:
        return walls, fallback, {**info, "reason": "degenerate footprint"}
    # --- move every edge onto the measured outer wall face --------------------------------
    fw = _frame_walls(walls, frame)
    measured_t = [w.thickness for w in walls if w.measured_thickness]
    t_default = float(np.median(measured_t)) if measured_t else default_thickness
    absorbed: set[int] = set()
    v = _vertices_from_edges(edges)
    nE = len(edges)
    for e in edges:
        e["thickness"], e["measured"] = t_default, False
    for i, e in enumerate(edges):
        a, b = v[i], v[(i + 1) % nE]
        s0, s1 = sorted((a[0], b[0])) if e["axis"] == 0 else sorted((a[1], b[1]))
        cands = []
        for j, f in enumerate(fw):
            if f["axis"] != e["axis"]:
                continue
            outer = f["c"] + e["out"] * f["w"].thickness / 2
            if abs(outer - e["c"]) > face_tol:
                continue
            ov = min(s1, f["s1"]) - max(s0, f["s0"])
            if ov < min(0.3, 0.5 * f["L"]):
                continue
            cands.append((j, f, outer, ov))
        e["evidence"] = []
        e["members"] = []
        if not cands:
            e["thickness"], e["measured"] = t_default, False
            continue
        wts = np.array([ov * (2.0 if f["w"].measured_thickness else 1.0) for _, f, _, ov in cands])
        meas = [(f["w"].thickness, ov) for _, f, _, ov in cands if f["w"].measured_thickness]
        if meas:
            th = np.array([m[0] for m in meas])
            ww = np.array([m[1] for m in meas])
            order = np.argsort(th)
            cw = np.cumsum(ww[order])
            e["thickness"] = float(th[order][np.searchsorted(cw, cw[-1] / 2)])
            e["measured"] = True
        else:
            e["thickness"], e["measured"] = t_default, False
        # the edge line is refitted to the scan-observed faces of its walls: direction and
        # offset follow the walls (blocks of one building may differ by a few degrees).  A
        # face seen only from inside fixes the outer face at one wall thickness further out.
        ne = np.array([0.0, e["out"]]) if e["axis"] == 0 else np.array([e["out"], 0.0])
        nm_list, om_list = [], []
        for _, f, _, _ in cands:
            dm = (f["b"] - f["a"]) / f["L"]
            nm = np.array([-dm[1], dm[0]])
            if nm @ ne < 0:
                nm = -nm
            mid = (f["a"] + f["b"]) / 2
            w = f["w"]
            if w.measured_thickness or not getattr(w, "obs_points", None):
                outer = mid + nm * w.thickness / 2
            else:
                offs = [float((_rot(np.asarray(p), frame) - mid) @ nm) for p in w.obs_points]
                o_out = [o for o in offs if o > 0]
                if o_out:
                    outer = mid + nm * max(o_out)
                else:
                    outer = mid + nm * (max(offs) + e["thickness"])
            nm_list.append(nm)
            om_list.append(outer)
        nn = np.average(np.asarray(nm_list), axis=0, weights=wts)
        nn /= np.linalg.norm(nn)
        ov_ = np.array([p @ nn for p in om_list])
        order = np.argsort(ov_)
        cw = np.cumsum(wts[order])
        med = float(ov_[order][np.searchsorted(cw, cw[-1] / 2)])
        # faces set back from the dominant face (facade steps, recesses) are separate walls
        good = np.abs(ov_ - med) <= 0.06
        cands = [c for c, g in zip(cands, good) if g]
        wts = wts[good]
        nn = np.average(np.asarray(nm_list)[good], axis=0, weights=wts)
        nn /= np.linalg.norm(nn)
        e["n"] = nn
        e["o"] = float(np.average([p @ nn for p, g in zip(om_list, good) if g], weights=wts))
        for j, f, _, ov in cands:
            e["evidence"].append(f["w"])
            if ov >= 0.5 * f["L"]:
                absorbed.add(j)
                e["members"].append(f["w"])
    for e in edges:
        if "n" not in e:
            e["n"] = np.array([0.0, e["out"]]) if e["axis"] == 0 else np.array([e["out"], 0.0])
            e["o"] = e["c"] * e["out"]
    # --- corners: intersections of consecutive edge lines --------------------------------
    vax = _vertices_from_edges(edges)

    def corners(shift: bool):
        out = []
        for i in range(nE):
            e, f = edges[i - 1], edges[i]
            oe = e["o"] - (e["thickness"] / 2 if shift else 0.0)
            of = f["o"] - (f["thickness"] / 2 if shift else 0.0)
            M = np.array([e["n"], f["n"]])
            p0 = vax[i]
            if abs(np.linalg.det(M)) < 0.2:
                out.append(p0)
                continue
            p = np.linalg.solve(M, np.array([oe, of]))
            out.append(p if np.linalg.norm(p - p0) < 1.5 else p0)
        return np.asarray(out)

    vo = corners(False)
    vc = corners(True)
    footprint = Polygon(_unrot(vo, frame)).buffer(0)
    if not footprint.is_valid or footprint.is_empty or hasattr(footprint, "geoms"):
        return walls, fallback, {**info, "reason": "invalid regularised footprint"}
    # the footprint must stay within what the walls span (no bridging to neighbours) and
    # cover most of the measured outline
    hull = unary_union([Polygon(_wall_rect(w)) for w in walls if w.length > 0.05]).convex_hull
    r_hull = footprint.area / max(hull.area, 1e-6)
    r_fb = footprint.area / max(fallback.area, 1e-6)
    if r_hull > 1.12 or r_fb < 0.5:
        return walls, fallback, {**info, "reason": f"footprint implausible (hull ratio {r_hull:.2f}, "
                                                   f"outline ratio {r_fb:.2f})"}
    all_z1 = [w.z1 for w in walls]
    z1_default = float(np.percentile(all_z1, 75)) if all_z1 else floor_z + 2.7
    shell: list[WallFit] = []
    for i, e in enumerate(edges):
        a_f, b_f = vc[i], vc[(i + 1) % nE]
        a, b = _unrot(a_f, frame), _unrot(b_f, frame)
        L = float(np.linalg.norm(b - a))
        if L < 0.05:
            continue
        t = (b - a) / L
        phi = float(np.arctan2(-t[0], t[1]))
        nvec = np.array([np.cos(phi), np.sin(phi)])
        mem = e["members"]
        sw = WallFit(phi=phi, u_center=float(a @ nvec), v0=float(a @ t), v1=float(b @ t),
                     thickness=float(e["thickness"]),
                     z0=min([m.z0 for m in mem], default=floor_z),
                     z1=max([m.z1 for m in mem], default=z1_default),
                     measured_thickness=bool(e["measured"]),
                     faces=sorted({fi for m in mem for fi in m.faces}),
                     npts=int(sum(m.npts for m in mem)),
                     rms=float(np.average([m.rms for m in mem], weights=[max(m.length, 1e-3) for m in mem]))
                     if mem else 0.0)
        sw.compute_endpoints()
        # evidence intervals in wall coordinates (0..L from start)
        ev = []
        for m in e["evidence"]:
            p, q = sorted(((np.asarray(m.start) - a) @ t, (np.asarray(m.end) - a) @ t))
            if q > 0 and p < L:
                ev.append((max(float(p), 0.0), min(float(q), L)))
        # scan-observed faces of the absorbed fragments, as offsets from the new centreline
        if sw.measured_thickness:
            sw.observed_offsets = [sw.thickness / 2, -sw.thickness / 2]
        else:
            left = np.array([-t[1], t[0]])
            offs = [float((p - a) @ left) for m in mem for p in getattr(m, "obs_points", [])]
            if offs:
                # cluster to the distinct faces (one per side at most)
                sw.observed_offsets = sorted({round(o, 3) for o in
                                              ([float(np.median([o for o in offs if o >= 0]))] if any(o >= 0 for o in offs) else []) +
                                              ([float(np.median([o for o in offs if o < 0]))] if any(o < 0 for o in offs) else [])})
        sw.shell = True
        sw.evidence_coverage = float(min(_union_len(ev) / L, 1.0)) if ev else 0.0
        sw.inferred = _gaps(ev, 0.0, L)
        sw.absorbed = len(mem)
        shell.append(sw)
    rest = [f["w"] for j, f in enumerate(fw) if j not in absorbed]
    rest += [w for w in walls if all(w is not f["w"] for f in fw)]
    # interior walls that duplicate a shell wall (inside its band) are the same wall
    kept = []
    for w in rest:
        dup = False
        for s in shell:
            if _parallel_overlap(w, s) and _offset(w, s) < (w.thickness + s.thickness) / 2:
                dup = True
                break
        if not dup:
            kept.append(w)
    snap_to_shell(kept, shell)
    info.update(applied=True, shell_walls=len(shell), absorbed=len(absorbed),
                dropped_duplicates=len(rest) - len(kept), edges=nE,
                evidence_coverage=round(float(np.average([s.evidence_coverage for s in shell],
                                                         weights=[s.length for s in shell])), 3))
    return shell + kept, footprint, info


def _outward(e: dict, ccw: bool) -> float:
    """+1 if the outside of a (CCW / CW) polygon is on the +axis side of edge ``e``."""
    d = e["s1"] - e["s0"]
    # CCW: interior on the left of travel.  Horizontal edge travelling +x -> outside is -y.
    if e["axis"] == 0:
        out = -1.0 if d > 0 else 1.0
    else:
        out = 1.0 if d > 0 else -1.0
    return out if ccw else -out


def _dir(w: WallFit):
    a, b = np.asarray(w.start, float), np.asarray(w.end, float)
    L = np.linalg.norm(b - a)
    return a, b, (b - a) / max(L, 1e-9), L


def _parallel_overlap(w: WallFit, s: WallFit, ang_deg: float = 5.0, frac: float = 0.5) -> bool:
    a, b, t, L = _dir(w)
    sa, sb, st, sL = _dir(s)
    if abs(t @ st) < np.cos(np.radians(ang_deg)) or L < 1e-6:
        return False
    p0, p1 = sorted(((a - sa) @ st, (b - sa) @ st))
    ov = min(p1, sL) - max(p0, 0.0)
    return ov >= frac * L


def _offset(w: WallFit, s: WallFit) -> float:
    sa, _, st, _ = _dir(s)
    n = np.array([-st[1], st[0]])
    mid = (np.asarray(w.start) + np.asarray(w.end)) / 2
    return float(abs((mid - sa) @ n))


def snap_to_shell(walls: list[WallFit], shell: list[WallFit], reach: float = 0.6) -> int:
    """Extend / trim interior wall ends onto the shell centreline they abut."""
    moved = 0
    for w in walls:
        a, b, t, L = _dir(w)
        if L < 1e-6:
            continue
        for which in ("start", "end"):
            e = np.asarray(getattr(w, which), float)
            best, bd = None, None
            for s in shell:
                sa, sb, st, sL = _dir(s)
                if abs(t @ st) > np.cos(np.radians(30)):
                    continue
                m = np.array([[t[0], -st[0]], [t[1], -st[1]]])
                if abs(np.linalg.det(m)) < 1e-9:
                    continue
                k, u = np.linalg.solve(m, sa - a)
                p = a + k * t
                if not (-0.1 <= u <= sL + 0.1):
                    continue
                d = float(np.linalg.norm(p - e))
                if d <= reach + s.thickness / 2 and (bd is None or d < bd):
                    # never flip the wall
                    if which == "start" and k >= L - 0.1:
                        continue
                    if which == "end" and k <= 0.1:
                        continue
                    best, bd = p, d
            if best is not None:
                setattr(w, which, best)
                moved += 1
    return moved


# --------------------------------------------------------------------------- roof gaps
def fit_top_plane(xyz: np.ndarray, frame: float, cell: float = 0.25, flat_deg: float = 4.0):
    """Robust plane through the per-cell top surface; azimuth snapped to the building frame."""
    if len(xyz) < 10:
        return None
    ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.lexsort((-xyz[:, 2], key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    top = xyz[order][first]
    if len(top) < 8:
        return None
    keep = np.ones(len(top), bool)
    coef = None
    for _ in range(4):
        A = np.column_stack((top[keep, 0], top[keep, 1], np.ones(keep.sum())))
        coef, *_ = np.linalg.lstsq(A, top[keep, 2], rcond=None)
        r = top[:, 2] - (top[:, 0] * coef[0] + top[:, 1] * coef[1] + coef[2])
        mad = np.median(np.abs(r[keep])) * 1.4826 + 0.01
        new = np.abs(r) < 2.5 * mad
        if new.sum() < 8 or (new == keep).all():
            break
        keep = new
    gx, gy = coef[0], coef[1]
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    P = top[keep]
    if slope < flat_deg:
        z = float(np.median(P[:, 2]))
        n, d = np.array([0.0, 0.0, 1.0]), -z
    else:
        az = np.arctan2(-gy, -gx)  # downhill direction
        q = np.round((az - frame) / (np.pi / 2)) * (np.pi / 2) + frame
        if abs(np.angle(np.exp(1j * (q - az)))) < np.radians(12):
            az = q
        u = np.array([np.cos(az), np.sin(az)])
        tt = P[:, :2] @ u
        A = np.column_stack((tt, np.ones(len(tt))))
        (k, c), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)   # z = k*t + c, k < 0 downhill
        sl = np.arctan(max(-k, 0.0))
        n = np.array([np.sin(sl) * u[0], np.sin(sl) * u[1], np.cos(sl)])
        d = -float(np.median(P @ n))
    res = P @ n + d
    return {"normal": n, "d": float(d), "slope_deg": float(np.degrees(np.arccos(n[2]))), "rms": float(np.sqrt(np.mean(res ** 2))),
            "cells": int(len(top)), "inliers": int(keep.sum())}


def roof_gap_fills(quads: list, footprint: Polygon, pts_xyz: np.ndarray, pts_cls: np.ndarray | None,
                   floor_z: float, frame: float, min_area: float = 0.6, min_cover: float = 0.25,
                   cell: float = 0.25) -> list:
    """Planes for footprint parts no regularised roof covers, fitted to the observed top
    surfaces there.  Parts without top-surface evidence stay open."""
    from ..processing.scene import DOWNWARD, SLOPED, UPWARD
    from .regionpts import polygon_mask
    from .roof_model import RoofQuad, _quad

    covered = unary_union([Polygon([v[:2] for v in q.vertices]).buffer(0.03) for q in quads]) if quads else Polygon()
    gap = footprint.buffer(0).difference(covered)
    if gap.is_empty:
        return []
    gap = gap.buffer(-0.15, join_style=2).buffer(0.15, join_style=2)
    pieces = [g for g in getattr(gap, "geoms", [gap]) if hasattr(g, "exterior") and g.area >= min_area]
    if not pieces:
        return []
    high = pts_xyz[:, 2] > floor_z + 2.0
    if pts_cls is not None:
        high &= np.isin(pts_cls, (UPWARD, DOWNWARD, SLOPED))
    P = pts_xyz[high]
    out = []
    unit = max((q.unit for q in quads), default=0) + 1
    from .roof_fit import fit_parametric_roof
    for g in pieces:
        g = g.simplify(0.02)
        if g.area >= 4.0 and hasattr(g, "exterior"):
            # a whole uncovered block: parametric roof (flat / shed / gable / hip) on its own
            # footprint, clipped so it never overlaps the roofs already reconstructed
            pq, pinfo = fit_parametric_roof(pts_xyz, pts_cls, g, frame, floor_z, unit0=unit, max_overhang=0.8)
            if pinfo.get("applied"):
                limit = g.buffer(0.8, join_style=2).difference(covered)
                kept = []
                for q in pq:
                    plan = Polygon([v[:2] for v in q.vertices]).buffer(0).intersection(limit)
                    plan = max(getattr(plan, "geoms", [plan]), key=lambda x: x.area) if not plan.is_empty else plan
                    if plan.is_empty or not hasattr(plan, "exterior") or plan.area < 0.3:
                        continue
                    q.vertices = _quad(list(plan.simplify(0.02).exterior.coords)[:-1], q.normal, q.d)
                    q.evidence = {**q.evidence, "gap_fill": True}
                    kept.append(q)
                if kept:
                    out += kept
                    unit += 1
                    continue
        inside = polygon_mask(P[:, :2], list(g.exterior.coords)) if len(P) else np.zeros(0, bool)
        Q = P[inside]
        ncell = max(g.area / cell ** 2, 1)
        if len(Q) == 0:
            continue
        cells = len(np.unique(np.floor(Q[:, :2] / cell).astype(np.int64), axis=0))
        if cells / ncell < min_cover:
            continue
        pl = fit_top_plane(Q, frame, cell)
        if pl is None or pl["rms"] > 0.08:
            continue
        plan = [tuple(p) for p in np.asarray(g.exterior.coords)[:-1]]
        n, d = pl["normal"], pl["d"]
        # a terrestrial scan sees these surfaces from inside (ceiling / roof underside): the
        # fitted plane is the slab underside, the roof slab sits on it
        d = d - 0.15
        kind = "flat" if pl["slope_deg"] < 1e-6 else "shed"
        out.append(RoofQuad(_quad(plan, n, d), n, d, pl["slope_deg"], int(len(Q)), pl["rms"], kind, unit,
                            {"gap_fill": True, "evidence_cell_fraction": round(cells / ncell, 3),
                             "fitted_surface": "underside (slab raised by assumed 0.15 m)",
                             "eave_source": "footprint", "snapped_to_frame": True}))
        unit += 1
    return out


# --------------------------------------------------------------------------- interior
def _set_line(w: WallFit, a: np.ndarray, b: np.ndarray) -> None:
    L = float(np.linalg.norm(b - a))
    t = (b - a) / max(L, 1e-9)
    w.phi = float(np.arctan2(-t[0], t[1]))
    n = np.array([np.cos(w.phi), np.sin(w.phi)])
    w.u_center = float(a @ n)
    w.v0, w.v1 = float(a @ t), float(b @ t)
    w.compute_endpoints()


def regularise_interior(walls: list[WallFit], frame: float, snap_deg: float = 1.0, max_gap: float = 1.3,
                        off_tol: float = 0.05, th_tol: float = 0.06) -> dict:
    """Interior partitions as a BIM author draws them.

    1. walls within ``snap_deg`` of the building axes are rotated onto them (about their
       midpoint; at 1 deg the faces move <= 1.7 cm per metre of half-length)
    2. collinear pieces of the same partition split by a door or occlusion (gap up to
       ``max_gap``) become one wall; the gap is then found as an opening of that wall
    3. ends are joined to the wall they abut (T and L junctions)
    """
    info = {"snapped": 0, "merged": 0, "joined": 0}
    for w in walls:
        if getattr(w, "shell", False):
            continue
        a, b = np.asarray(w.start, float), np.asarray(w.end, float)
        d = b - a
        L = np.linalg.norm(d)
        if L < 0.2:
            continue
        ang = np.arctan2(d[1], d[0])
        q = np.round((ang - frame) / (np.pi / 2)) * (np.pi / 2) + frame
        dev = np.angle(np.exp(1j * (ang - q)))
        if 1e-4 < abs(dev) <= np.radians(snap_deg):
            m = (a + b) / 2
            t = np.array([np.cos(q), np.sin(q)])
            _set_line(w, m - t * L / 2, m + t * L / 2)
            info["snapped"] += 1
    # 2. merge collinear pieces across gaps
    changed = True
    while changed:
        changed = False
        free = [w for w in walls if not getattr(w, "shell", False)]
        for i, w in enumerate(free):
            a, b, t, L = _dir(w)
            n = np.array([-t[1], t[0]])
            for o in free[i + 1:]:
                oa, ob, ot, oL = _dir(o)
                if abs(t @ ot) < np.cos(np.radians(1.0)) or abs(w.thickness - o.thickness) > th_tol:
                    continue
                if abs((oa - a) @ n) > off_tol or abs((ob - a) @ n) > off_tol:
                    continue
                s = sorted([0.0, L, (oa - a) @ t, (ob - a) @ t])
                p0, p1 = sorted(((oa - a) @ t, (ob - a) @ t))
                gap = max(p0 - L, -p1, 0.0)
                if gap > max_gap:
                    continue
                lw, lo = L, oL
                off = ((oa - a) @ n + (ob - a) @ n) / 2 * lo / (lw + lo)
                a2 = a + t * s[0] + n * off
                b2 = a + t * s[-1] + n * off
                w.thickness = (w.thickness * lw + o.thickness * lo) / (lw + lo)
                w.measured_thickness = w.measured_thickness or o.measured_thickness
                w.z0, w.z1 = min(w.z0, o.z0), max(w.z1, o.z1)
                w.npts += o.npts
                w.faces = sorted(set(w.faces) | set(o.faces))
                w.obs_points = getattr(w, "obs_points", []) + getattr(o, "obs_points", [])
                _set_line(w, a2, b2)
                walls.remove(o)
                info["merged"] += 1
                changed = True
                break
            if changed:
                break
    # 3. junctions among all walls
    info["joined"] = snap_to_shell([w for w in walls if not getattr(w, "shell", False)], walls, reach=0.4)
    return info


def global_wall_constraints(walls: list[WallFit], footprint: Polygon, ext_tol: float = 0.35,
                            coax_ang_deg: float = 1.0, coax_off: float = 0.02, coax_gap: float = 3.0) -> dict:
    """Building-wide constraints for walls (GlobFit-style relations, applied conservatively).

    * type thickness: a wall observed from one side only takes the median measured
      thickness of walls of the same type (exterior / interior) in this building; its
      observed face stays where it was measured, only the unobserved face moves
    * coaxial: interior walls that are parallel within ``coax_ang_deg`` and whose centrelines
      are within ``coax_off`` are one line - their offsets are set to the point-weighted mean
    Shell walls (already regularised) and curved walls are not changed."""
    info = {"thickness_by_type": 0, "coaxial_groups": 0}
    if not walls:
        return info
    ring = footprint.exterior if hasattr(footprint, "exterior") else None

    def is_ext(w):
        if getattr(w, "shell", False):
            return True
        if ring is None:
            return False
        mid = (np.asarray(w.start) + np.asarray(w.end)) / 2
        return ring.distance(Point(*mid)) <= w.thickness / 2 + ext_tol

    meas = {True: [], False: []}
    for w in walls:
        if w.measured_thickness and not getattr(w, "curved", False):
            meas[is_ext(w)].append((w.thickness, max(w.length, 0.1)))
    med = {}
    for k, v in meas.items():
        if len(v) >= 2:
            t = np.array([a for a, _ in v])
            ww = np.array([b for _, b in v])
            o = np.argsort(t)
            cw = np.cumsum(ww[o])
            med[k] = float(t[o][np.searchsorted(cw, cw[-1] / 2)])
    for w in walls:
        if w.measured_thickness or getattr(w, "shell", False) or getattr(w, "curved", False):
            continue
        t_new = med.get(is_ext(w))
        obs = getattr(w, "obs_points", None)
        if t_new is None or not obs or abs(t_new - w.thickness) < 0.005:
            continue
        a, b, t, L = _dir(w)
        left = np.array([-t[1], t[0]])
        offs = [float((np.asarray(p) - a) @ left) for p in obs]
        o = float(np.median(offs))
        c_new = o - np.sign(o or 1.0) * t_new / 2            # observed face stays at o
        _set_line(w, a + left * c_new, b + left * c_new)
        w.obs_points = [np.asarray(p) for p in obs]
        w.thickness = t_new
        w.thickness_from_type = "exterior" if is_ext(w) else "interior"
        info["thickness_by_type"] += 1
    # coaxial interior walls
    free = [w for w in walls if not getattr(w, "shell", False) and not getattr(w, "curved", False) and w.length > 0.3]
    used = set()
    for i, w in enumerate(free):
        if i in used:
            continue
        a, b, t, L = _dir(w)
        n = np.array([-t[1], t[0]])
        grp = [i]
        for j in range(i + 1, len(free)):
            if j in used:
                continue
            o = free[j]
            oa, ob, ot, oL = _dir(o)
            if abs(t @ ot) < np.cos(np.radians(coax_ang_deg)) or abs(w.thickness - o.thickness) > 0.03:
                continue
            if abs((oa - a) @ n) > coax_off or abs((ob - a) @ n) > coax_off:
                continue
            p0, p1_ = sorted(((oa - a) @ t, (ob - a) @ t))
            if max(p0 - L, -p1_, 0.0) > coax_gap:
                continue
            grp.append(j)
        if len(grp) < 2:
            continue
        used |= set(grp)
        ws = [free[k] for k in grp]
        wt = np.array([max(x.npts, 1) for x in ws], float)
        offs = np.array([((np.asarray(x.start) + np.asarray(x.end)) / 2 - a) @ n for x in ws])
        target = float(np.average(offs, weights=wt))
        for x, off in zip(ws, offs):
            xa, xb, _, _ = _dir(x)
            _set_line(x, xa + n * (target - off), xb + n * (target - off))
        info["coaxial_groups"] += 1
    info["type_thickness_m"] = {("exterior" if k else "interior"): round(v, 3) for k, v in med.items()}
    return info


def split_on_steps(walls: list[WallFit], xyz_fine: np.ndarray, bin_len: float = 0.2, min_jump: float = 0.02,
                   min_seg: float = 0.6, gain: float = 2.5, min_bin_pts: int = 15,
                   protect=None) -> tuple[list[WallFit], int]:
    """Split straight walls whose observed face has a step along the wall (facade set-back,
    plaster thickening, two wall segments fitted as one).

    The face residual is reduced to a per-bin median along the wall; a single change point
    is accepted when the two-level model reduces the squared error by ``gain`` x, the jump
    is >= ``min_jump`` and both parts are >= ``min_seg`` long.  Each part keeps the wall's
    thickness and is shifted to its own face position.

    ``protect(w)`` -> [(s0, s1), ...] spans along the wall (openings found on the unsplit
    wall, with margin) where no split may be placed: a closed / recessed door leaf or a
    window reveal is a local face offset, not a wall step."""
    import copy
    out, n_split = [], 0
    for w in walls:
        if getattr(w, "curved", False) or w.length < 2 * min_seg:
            out.append(w)
            continue
        a, b, t, L = _dir(w)
        left = np.array([-t[1], t[0]])
        m = (xyz_fine[:, 0] > min(a[0], b[0]) - 0.5) & (xyz_fine[:, 0] < max(a[0], b[0]) + 0.5) & \
            (xyz_fine[:, 1] > min(a[1], b[1]) - 0.5) & (xyz_fine[:, 1] < max(a[1], b[1]) + 0.5) & \
            (xyz_fine[:, 2] > w.z0 + 0.2) & (xyz_fine[:, 2] < w.z1 - 0.1)
        P = xyz_fine[m]
        if len(P) < 200:
            out.append(w)
            continue
        rel = P[:, :2] - a
        s, d = rel @ t, rel @ left
        best = None
        spans = None
        for face in (w.thickness / 2, -w.thickness / 2):
            sel = (np.abs(d - face) < 0.06) & (s > 0) & (s < L)
            if sel.sum() < 200:
                continue
            nb = max(int(L / bin_len), 2)
            bi = np.minimum((s[sel] / bin_len).astype(int), nb - 1)
            med = np.full(nb, np.nan)
            for k in range(nb):
                q = d[sel][bi == k]
                if len(q) >= min_bin_pts:
                    med[k] = np.median(q) - face
            ok = np.isfinite(med)
            if ok.sum() < 2 * int(min_seg / bin_len):
                continue
            x = med[ok]
            pos = np.flatnonzero(ok)
            sse0 = float(np.sum((x - x.mean()) ** 2))
            guard = int(round(0.6 / bin_len))
            for k in range(int(min_seg / bin_len), len(x) - int(min_seg / bin_len) + 1):
                # never split at an opening: the face must be scanned continuously around the
                # split (doors / windows leave empty bins; a recessed leaf is not a wall step)
                sb = (pos[k - 1] + pos[k] + 1) // 2
                if not np.all(ok[max(sb - guard, 0):min(sb + guard, nb)]):
                    continue
                l, r = x[:k], x[k:]
                sse = float(np.sum((l - l.mean()) ** 2) + np.sum((r - r.mean()) ** 2))
                jump = r.mean() - l.mean()
                if abs(jump) >= min_jump and sse * gain < sse0 and (best is None or sse < best[0]):
                    split_s = (pos[k - 1] + pos[k] + 1) / 2 * bin_len
                    if protect is not None:
                        if spans is None:
                            spans = protect(w) or []
                        if any(a0 <= split_s <= a1 for a0, a1 in spans):
                            continue
                    best = (sse, split_s, float(np.median(l)), float(np.median(r)))
        if best is None:
            out.append(w)
            continue
        _, ss, off0, off1 = best
        if not (min_seg <= ss <= L - min_seg):
            out.append(w)
            continue
        p = a + t * ss
        for (pa, pb, off) in ((a, p, off0), (p, b, off1)):
            q = copy.copy(w)
            q.faces = list(w.faces)
            _set_line(q, pa + left * off, pb + left * off)
            q.step_split = round(abs(off1 - off0), 3)
            if getattr(w, "inferred", None):
                lo_, hi_ = (0.0, ss) if pa is a else (ss, L)
                q.inferred = [[max(x0, lo_) - lo_, min(x1, hi_) - lo_] for x0, x1 in w.inferred if x1 > lo_ and x0 < hi_]
            out.append(q)
        n_split += 1
    return out, n_split
