"""Model-driven roof regularisation: raw RANSAC patches -> parametric gable / shed roofs.

Raw roof patches follow whatever the scanner saw (often the underside, broken by the
ceiling and the canopy).  Buildings are made of simple roof primitives, so:

  1. coplanar patches are merged and refitted
  2. plane azimuths are snapped to the building frame (walls), slopes kept as measured
  3. opposite-facing planes sharing a ridge become a gable with one symmetric pitch;
     the ridge is the exact intersection line
  4. every roof side becomes a clean quad: along-ridge extent from the observed points,
     eave at the wall line or further only where overhang points prove it
  5. unpaired planes (porches, lean-tos) become frame-aligned rectangles

Everything that is not measured is flagged in the output (``assumed`` fields) and the
result is still validated against the scan downstream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.affinity import rotate

SNAP_DEG = 10.0


@dataclass
class RoofPart:
    normal: np.ndarray
    d: float
    inliers: np.ndarray          # (n,3)
    slope_deg: float = 0.0
    azimuth: float = 0.0         # radians, horizontal direction the plane faces (downhill)
    snapped: bool = False


@dataclass
class RoofQuad:
    vertices: list               # 4 x [x,y,z], counter-clockwise from above
    normal: np.ndarray
    d: float
    slope_deg: float
    npts: int
    rms: float
    kind: str                    # gable | shed
    unit: int
    evidence: dict = field(default_factory=dict)


def _fit(normal_dir: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    n = normal_dir / np.linalg.norm(normal_dir)
    d = -float(np.median(pts @ n))
    r = pts @ n + d
    inl = np.abs(r) < 0.04
    d = -float(np.mean(pts[inl] @ n)) if inl.sum() > 10 else d
    rms = float(np.sqrt(np.mean((pts @ n + d)[inl] ** 2))) if inl.any() else 0.0
    return n, d, rms


def _svd_plane(pts: np.ndarray):
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2]
    if n[2] < 0:
        n = -n
    return n, -float(n @ c)


def _normal_from(azimuth: float, slope: float) -> np.ndarray:
    s = np.sin(slope)
    return np.array([s * np.cos(azimuth), s * np.sin(azimuth), np.cos(slope)])


def _part(n, d, pts) -> RoofPart:
    az = float(np.arctan2(n[1], n[0]))
    return RoofPart(n, d, pts, float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), az)


def split_components(parts: list[RoofPart], cell: float = 0.25, min_pts: int = 80) -> list[RoofPart]:
    """Coplanar is not the same surface: neighbouring roof units share planes. Keep each
    spatially connected piece (in plan) as its own part."""
    from scipy import ndimage

    out = []
    for p in parts:
        xy = p.inliers[:, :2]
        lo = xy.min(axis=0)
        ij = np.floor((xy - lo) / cell).astype(int)
        img = np.zeros(tuple(ij.max(axis=0) + 1), bool)
        img[ij[:, 0], ij[:, 1]] = True
        img = ndimage.binary_closing(img, iterations=1) | img
        lab, n = ndimage.label(img, structure=np.ones((3, 3)))
        pl = lab[ij[:, 0], ij[:, 1]]
        for k in range(1, n + 1):
            m = pl == k
            if m.sum() >= min_pts:
                q = p.inliers[m]
                nn, d = _svd_plane(q)
                out.append(_part(nn, d, q))
    return out


def _touching(a: np.ndarray, b: np.ndarray, gap: float) -> bool:
    from scipy.spatial import cKDTree

    sa = a[:: max(1, len(a) // 3000), :2]
    sb = b[:: max(1, len(b) // 3000), :2]
    d, _ = cKDTree(sa).query(sb, k=1, distance_upper_bound=gap)
    return bool(np.isfinite(d).any())


def merge_coplanar(parts: list[RoofPart], ang_deg: float = 2.5, off: float = 0.05, gap: float = 0.5) -> list[RoofPart]:
    parts = sorted(parts, key=lambda p: -len(p.inliers))
    out: list[RoofPart] = []
    for p in parts:
        for q in out:
            if np.degrees(np.arccos(np.clip(abs(p.normal @ q.normal), -1, 1))) < ang_deg and \
                    abs(np.mean(p.inliers @ q.normal) + q.d) < off and _touching(p.inliers, q.inliers, gap):
                pts = np.vstack((q.inliers, p.inliers))
                n, d = _svd_plane(pts)
                # truly one surface only if the joint plane fits as well as the parts do
                def rms(P, nn, dd):
                    return float(np.sqrt(np.mean((P @ nn + dd) ** 2)))
                n_p, d_p = _svd_plane(p.inliers)
                n_q, d_q = _svd_plane(q.inliers)
                if rms(pts, n, d) > 1.3 * max(rms(p.inliers, n_p, d_p), rms(q.inliers, n_q, d_q)) + 0.003:
                    continue
                merged = _part(n, d, pts)
                q.normal, q.d, q.inliers, q.slope_deg, q.azimuth = (merged.normal, merged.d, merged.inliers,
                                                                    merged.slope_deg, merged.azimuth)
                break
        else:
            out.append(p)
    return out


def snap_to_frame(parts: list[RoofPart], frame: float) -> None:
    """Azimuth to the nearest building axis (frame + k*90deg); slope stays as measured."""
    for p in parts:
        k = np.round((p.azimuth - frame) / (np.pi / 2))
        target = frame + k * np.pi / 2
        if abs(np.degrees(np.angle(np.exp(1j * (p.azimuth - target))))) <= SNAP_DEG and 2.0 < p.slope_deg < 70:
            n, d, _ = _fit(_normal_from(target, np.radians(p.slope_deg)), p.inliers)
            p.normal, p.d, p.azimuth, p.snapped = n, d, float(target), True


def _ridge_frame(az: float):
    """u: horizontal across-ridge (downhill of the +az plane), r: along the ridge."""
    u = np.array([np.cos(az), np.sin(az)])
    r = np.array([-u[1], u[0]])
    return u, r


def _robust_extent(v: np.ndarray, lo=1.0, hi=99.0):
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def pair_gables(parts: list[RoofPart], max_slope_diff: float = 4.0) -> list[tuple[int, int, dict]]:
    cands = []
    for i, a in enumerate(parts):
        for j, b in enumerate(parts):
            if j <= i:
                continue
            dang = abs(np.degrees(np.angle(np.exp(1j * (a.azimuth - b.azimuth)))))
            if abs(dang - 180) > 6 or abs(a.slope_deg - b.slope_deg) > max_slope_diff:
                continue
            u, r = _ridge_frame(a.azimuth)
            # ridge: points where both planes have equal height; across-coordinate t along u
            ta = np.tan(np.radians(a.slope_deg))
            tb = np.tan(np.radians(b.slope_deg))
            # z_a(t) = za0 - ta*t ; z_b(t) = zb0 + tb*t   (b faces -u)
            pa = a.inliers
            pb = b.inliers
            t_a = pa[:, :2] @ u
            t_b = pb[:, :2] @ u
            za0 = np.median(pa[:, 2] + ta * t_a)
            zb0 = np.median(pb[:, 2] - tb * t_b)
            t_ridge = (za0 - zb0) / (ta + tb)
            # a lies downhill (+u) of the ridge, b uphill side mirrored (-u)
            sa = np.mean(t_a > t_ridge - 0.3)
            sb = np.mean(t_b < t_ridge + 0.3)
            if sa < 0.8 or sb < 0.8:
                continue
            # both must reach the ridge (an adjacent pair, not two parallel roofs)
            gap_a = np.percentile(t_a - t_ridge, 3)
            gap_b = np.percentile(t_ridge - t_b, 3)
            if gap_a > 1.2 or gap_b > 1.2:
                continue
            ra, rb = pa[:, :2] @ r, pb[:, :2] @ r
            a0, a1 = _robust_extent(ra)
            b0, b1 = _robust_extent(rb)
            ov = min(a1, b1) - max(a0, b0)
            if ov <= 0.3:
                continue
            cands.append((ov / max(min(a1 - a0, b1 - b0), 1e-6), i, j,
                          {"t_ridge": float(t_ridge), "z_ridge": float(za0 - ta * t_ridge), "u": u, "r": r}))
    cands.sort(key=lambda c: -c[0])
    used, out = set(), []
    for score, i, j, info in cands:
        if i in used or j in used or score < 0.3:
            continue
        used |= {i, j}
        out.append((i, j, info))
    return out


def _quad(pts_plan: list, n: np.ndarray, d: float) -> list:
    return [[float(x), float(y), float(-(n[0] * x + n[1] * y + d) / n[2])] for x, y in pts_plan]


def _footprint_reach(footprint: Polygon, origin: np.ndarray, u: np.ndarray, r: np.ndarray,
                     s0: float, s1: float, side: int) -> float:
    """How far (along side*u from the ridge line) the footprint extends within the strip s0..s1."""
    big = 200.0
    strip = Polygon([origin + r * s0, origin + r * s1, origin + r * s1 + side * u * big, origin + r * s0 + side * u * big])
    inter = footprint.intersection(strip)
    if inter.is_empty:
        return 0.0
    coords = []
    geoms = getattr(inter, "geoms", [inter])
    for g in geoms:
        if hasattr(g, "exterior"):
            coords.extend(g.exterior.coords)
    if not coords:
        return 0.0
    c = np.asarray(coords)
    return float(np.max((c - origin) @ u * side))


def regularise(raw_parts: list[RoofPart], frame: float, footprint: Polygon, wall_top: float,
               max_overhang: float = 1.5) -> list[RoofQuad]:
    parts = split_components([p for p in raw_parts if 2.0 < p.slope_deg < 70 and len(p.inliers) >= 80])
    parts = merge_coplanar(parts)
    snap_to_frame(parts, frame)
    parts = merge_coplanar(parts, ang_deg=1.0, off=0.06)
    quads: list[RoofQuad] = []
    used = set()
    for unit, (i, j, info) in enumerate(pair_gables(parts)):
        a, b = parts[i], parts[j]
        used |= {i, j}
        slope = np.radians((a.slope_deg * len(a.inliers) + b.slope_deg * len(b.inliers)) / (len(a.inliers) + len(b.inliers)))
        u, r = info["u"], info["r"]
        allp = np.vstack((a.inliers, b.inliers))
        # symmetric gable: one pitch, ridge refitted jointly (z = z0 - tan(slope)*|t - t0|)
        t = allp[:, :2] @ u
        side = np.r_[np.ones(len(a.inliers)), -np.ones(len(b.inliers))]
        tan = np.tan(slope)
        # least squares for z0, t0 with fixed slope: z = z0 - tan*side*(t - t0) = (z0 - tan*side*... )
        A = np.column_stack((np.ones(len(t)), tan * side))
        rhs = allp[:, 2] + tan * side * t
        (z0, t0), *_ = np.linalg.lstsq(A, rhs, rcond=None)
        # convert to plane equations
        na = _normal_from(a.azimuth if a.snapped else np.arctan2(u[1], u[0]), slope)
        nb = _normal_from(np.arctan2(-u[1], -u[0]), slope)
        ridge_pt = u * t0
        da = -float(na @ np.r_[ridge_pt, z0])
        db = -float(nb @ np.r_[ridge_pt, z0])
        ra = allp[:, :2] @ r
        s0, s1 = _robust_extent(ra, 0.5, 99.5)
        origin = ridge_pt - r * (ridge_pt @ r)  # point on ridge line with r-coordinate 0
        ridge0 = origin + u * t0 - u * (origin @ u)
        sides = []
        for part, n, d, sgn in ((a, na, da, 1), (b, nb, db, -1)):
            tt = (part.inliers[:, :2] @ u - t0) * sgn
            seen = float(np.percentile(tt, 99.5))
            reach = _footprint_reach(footprint, ridge0, u, r, s0, s1, sgn)
            # the eave reaches the wall line only when that wall is just beyond the observed
            # points (underside hidden by the ceiling); never across to another roof unit
            eave = reach if seen < reach <= seen + 0.6 else seen
            sides.append([part, n, d, sgn, eave, seen > reach + 0.05, reach, "scan" if seen > reach + 0.05
                          else "wall line"])
        # symmetric gable: a side seen only near the ridge (occluded, grazing angle) mirrors
        # the complete side when the footprint is symmetric about the ridge
        for k in (0, 1):
            me, other = sides[k], sides[1 - k]
            complete = other[4] >= other[6] - 0.05
            if me[4] < me[6] - 0.6 and complete and abs(me[6] - other[6]) < 0.6:
                me[4] = me[6] + max(other[4] - other[6], 0.0)
                me[7] = "symmetric gable (inferred)"
        # along the ridge the same rule closes the roof onto the gable walls
        strip = Polygon([ridge0 - u * sides[1][4] + r * -500, ridge0 + u * sides[0][4] + r * -500,
                         ridge0 + u * sides[0][4] + r * 500, ridge0 - u * sides[1][4] + r * 500])
        fpr = footprint.buffer(0).intersection(strip)
        if not fpr.is_empty:
            cc = np.asarray([c for g in getattr(fpr, "geoms", [fpr]) if hasattr(g, "exterior")
                             for c in g.exterior.coords])
            if len(cc):
                ro = (cc - ridge0) @ r
                f0, f1 = float(ro.min()), float(ro.max())
                if 0 < s0 - f0 <= 0.8:
                    s0 = f0
                if 0 < f1 - s1 <= 0.8:
                    s1 = f1
        for part, n, d, sgn, eave, overhang_measured, _reach, eave_src in sides:
            ridge_a = origin + u * t0 - u * (origin @ u) + r * s0
            ridge_b = origin + u * t0 - u * (origin @ u) + r * s1
            e_a = ridge_a + sgn * u * eave
            e_b = ridge_b + sgn * u * eave
            plan = [ridge_a, ridge_b, e_b, e_a] if sgn > 0 else [ridge_b, ridge_a, e_a, e_b]
            res = part.inliers @ n + d
            inl = np.abs(res) < 0.05
            quads.append(RoofQuad(_quad(plan, n, d), n, d, float(np.degrees(slope)), int(len(part.inliers)),
                                  float(np.sqrt(np.mean(res[inl] ** 2))) if inl.any() else 0.0, "gable", unit,
                                  {"eave_from_ridge_m": round(eave, 3), "overhang_measured": overhang_measured,
                                   "eave_source": eave_src,
                                   "ridge_z": round(float(z0), 3), "snapped_to_frame": bool(part.snapped)}))
    unit = len(quads) // 2
    for k, p in enumerate(parts):
        if k in used or len(p.inliers) < 150 or not p.snapped:
            # planes off the building axes are kept by the caller as measured outlines
            continue
        unit += 1
        u = np.array([np.cos(p.azimuth), np.sin(p.azimuth)])
        r = np.array([-u[1], u[0]])
        tu = p.inliers[:, :2] @ u
        tr = p.inliers[:, :2] @ r
        u0, u1 = _robust_extent(tu)
        r0, r1 = _robust_extent(tr)
        if (u1 - u0) < 0.5 or (r1 - r0) < 0.5:
            continue
        plan = [u * u0 + r * r0, u * u1 + r * r0, u * u1 + r * r1, u * u0 + r * r1]
        res = p.inliers @ p.normal + p.d
        inl = np.abs(res) < 0.05
        quads.append(RoofQuad(_quad(plan, p.normal, p.d), p.normal, p.d, p.slope_deg, int(len(p.inliers)),
                              float(np.sqrt(np.mean(res[inl] ** 2))) if inl.any() else 0.0, "shed", unit,
                              {"snapped_to_frame": bool(p.snapped), "eave_source": "scan"}))
    regularise.unused = [p for k, p in enumerate(parts) if k not in used and not p.snapped and len(p.inliers) >= 150]
    quads = [q for q in quads if q.kind != "shed" or q.slope_deg <= 50]
    quads = _dedupe_units(quads)
    return [q for q in (_clip(q, footprint, max_overhang) for q in _drop_contained(quads)) if q is not None]


def _unit_plan(qs: list[RoofQuad]) -> Polygon:
    from shapely.ops import unary_union
    return unary_union([Polygon([v[:2] for v in q.vertices]).buffer(0) for q in qs])


def _dedupe_units(quads: list[RoofQuad], overlap: float = 0.5, dz: float = 0.45) -> list[RoofQuad]:
    """Two gable units covering the same plan area with the same orientation and nearly the
    same ridge height are one roof found twice: its outer surface (seen from outside,
    includes the overhangs) and its underside / sloped ceiling (seen from inside).  The outer
    (higher) surface is the roof; their vertical gap gives the measured roof thickness."""
    units: dict[int, list[RoofQuad]] = {}
    for q in quads:
        units.setdefault(q.unit, []).append(q)
    gables = {u: qs for u, qs in units.items() if qs[0].kind == "gable"}
    npts = {u: sum(q.npts for q in qs) for u, qs in gables.items()}
    zr = {u: qs[0].evidence.get("ridge_z", -1e9) for u, qs in gables.items()}
    groups: list[list[int]] = []
    for u in sorted(gables, key=lambda u: -npts[u]):
        pu = _unit_plan(gables[u])
        placed = False
        for g in groups:
            k = g[0]
            n1, n2 = gables[u][0].normal[:2], gables[k][0].normal[:2]
            if abs(n1 @ n2) / max(np.linalg.norm(n1) * np.linalg.norm(n2), 1e-9) < np.cos(np.radians(6)):
                continue
            pk = _unit_plan(gables[k])
            if pu.intersection(pk).area / max(min(pu.area, pk.area), 1e-6) < overlap:
                continue
            if abs(zr[u] - zr[k]) > dz:
                continue
            g.append(u)
            placed = True
            break
        if not placed:
            groups.append([u])
    dropped = set()
    for g in groups:
        if len(g) == 1:
            continue
        strongest = max(npts[u] for u in g)
        # outer surface: the highest unit that is reasonably supported
        cands = [u for u in g if npts[u] >= 0.15 * strongest]
        top = max(cands, key=lambda u: zr[u])
        below = [u for u in g if u != top]
        gaps = [zr[top] - zr[u] for u in below if zr[top] - zr[u] > 0.04]
        if gaps:
            slope = np.radians(gables[top][0].slope_deg)
            th = float(min(gaps) * np.cos(slope))
            if 0.04 <= th <= 0.5:
                for q in gables[top]:
                    q.evidence = {**q.evidence, "measured_thickness_m": round(th, 3),
                                  "thickness_source": "measured (outer surface to underside)"}
        dropped |= set(below)
    return [q for q in quads if q.unit not in dropped]


def _clip(q: RoofQuad, footprint: Polygon, max_overhang: float) -> RoofQuad | None:
    """A roof never extends further than the building plus a plausible eave overhang."""
    limit = footprint.buffer(max_overhang, join_style=2)
    plan = Polygon([v[:2] for v in q.vertices]).buffer(0)
    clipped = plan.intersection(limit)
    if clipped.is_empty or clipped.area < 0.5:
        return None
    if hasattr(clipped, "geoms"):
        clipped = max(clipped.geoms, key=lambda g: g.area)
    if clipped.area > plan.area - 1e-3:
        return q
    simp = clipped.simplify(0.02)
    if simp.is_empty or not hasattr(simp, "exterior") or len(simp.exterior.coords) < 4 or simp.area < 0.5:
        return None
    pts = list(simp.exterior.coords)[:-1]
    q.vertices = _quad(pts, q.normal, q.d)
    q.evidence = {**q.evidence, "clipped_to_footprint": True, "max_overhang_m": max_overhang}
    return q


def _drop_contained(quads: list[RoofQuad]) -> list[RoofQuad]:
    """A shed quad lying inside a gable side of the same orientation is the same surface."""
    keep = []
    for q in quads:
        pq = Polygon([v[:2] for v in q.vertices]).buffer(0)
        dup = False
        for o in quads:
            if o is q or o.kind != "gable" or q.kind == "gable":
                continue
            po = Polygon([v[:2] for v in o.vertices]).buffer(0)
            if abs(q.normal @ o.normal) > 0.99 and pq.area > 0 and pq.intersection(po).area / pq.area > 0.6:
                dup = True
                break
        if not dup:
            keep.append(q)
    return keep


def building_frame(walls) -> float:
    """Dominant wall direction (radians, mod 90deg) weighted by wall length."""
    if not walls:
        return 0.0
    z = sum((w.v1 - w.v0) * np.exp(4j * w.phi) for w in walls)
    return float(np.angle(z) / 4)


def roof_height_at(quads: list[RoofQuad], xy: np.ndarray, underside: float | None = 0.0) -> np.ndarray:
    """Lowest roof plane height above each plan point (nan where no roof covers it).

    ``underside`` > 0 returns the underside of a roof slab of that (normal) thickness;
    None uses each plane's own (measured or default) thickness."""
    from matplotlib.path import Path as MplPath

    out = np.full(len(xy), np.nan)
    for q in quads:
        V = np.asarray(q.vertices)
        inside = MplPath(V[:, :2]).contains_points(xy, radius=0.02)
        if not inside.any():
            continue
        n, d = q.normal, q.d
        th = underside if underside is not None else float(q.evidence.get("measured_thickness_m", 0.15))
        z = -(n[0] * xy[inside, 0] + n[1] * xy[inside, 1] + d) / n[2] - th / max(abs(n[2]), 0.2)
        cur = out[inside]
        out[inside] = np.where(np.isnan(cur), z, np.minimum(cur, z))
    return out


def clip_wall_to_roofs(geom: dict, quads: list[RoofQuad], step: float = 0.1, tol: float = 0.5,
                       roof_thickness: float | None = None) -> dict | None:
    """New wall geometry whose top follows the roof planes where the wall reaches the roof."""
    from .openings import _douglas_peucker

    a, b = np.asarray(geom["start"], float), np.asarray(geom["end"], float)
    L = float(np.linalg.norm(b - a))
    if L < 0.1 or not quads:
        return None
    t = (b - a) / L
    s = np.linspace(0, L, max(int(L / step), 2) + 1)
    # walls attach to the roof underside (Revit "attach top"), not its top surface
    roof_z = roof_height_at(quads, a + np.outer(s, t), underside=roof_thickness)
    covered = np.isfinite(roof_z)
    if covered.mean() < 0.5:
        return None
    base = geom["base_z"]
    prof = geom.get("top_profile")
    meas = np.interp(s, [p[0] for p in prof], [p[1] for p in prof]) + base if prof else np.full(len(s), base + geom["height"])
    reaches = covered & (meas > roof_z - tol)
    if reaches.mean() < 0.5:
        return None  # interior partition under a ceiling: keep its measured top
    # under a roof nothing rises through it: tops above the underside are cut to it
    top = np.where(reaches, roof_z, meas)
    pts = _douglas_peucker(np.column_stack((s, top - base)), 0.01)
    g = dict(geom)
    g["top_profile"] = [[float(x), float(z)] for x, z in pts]
    g["height"] = float(np.max(top) - base)
    g["top_source"] = "roof planes"
    return g
