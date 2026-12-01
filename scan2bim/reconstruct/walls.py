"""Wall reconstruction from oriented vertical planar evidence.

Pipeline per building region:
  1. dominant wall directions = peaks of normal azimuths (mod pi), any number of them
  2. per direction: face planes = peaks of the 1-D histogram of signed offsets
  3. faces are split into along-wall extents; face planes are refined on 1 cm points
  4. opposite faces (normals pointing away from each other) are paired -> measured thickness;
     unpaired faces become single-sided walls with estimated thickness (flagged uncertain)
  5. centrelines are snapped at junctions
Scanner-supplied normals face the sensor, i.e. away from wall material; that sign is
what allows faces of the same wall to be paired and corridor faces to be rejected.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from .regionpts import RegionPoints


@dataclass
class Face:
    dir_idx: int
    phi: float           # normal azimuth of the direction group
    u: float             # offset along the group normal
    sign: int            # +1: face normal along +n, -1: along -n
    v0: float
    v1: float
    z0: float
    z1: float
    npts: int
    rms: float = 0.0
    remaining: list = field(default_factory=list)  # unpaired [v0, v1] intervals


@dataclass
class WallFit:
    phi: float
    u_center: float
    v0: float
    v1: float
    thickness: float
    z0: float
    z1: float
    measured_thickness: bool
    faces: list
    npts: int
    rms: float
    start: np.ndarray = None
    end: np.ndarray = None
    curve: dict | None = None

    def frame(self):
        n = np.array([np.cos(self.phi), np.sin(self.phi)])
        t = np.array([-np.sin(self.phi), np.cos(self.phi)])
        return n, t

    def compute_endpoints(self):
        n, t = self.frame()
        self.start = self.u_center * n + self.v0 * t
        self.end = self.u_center * n + self.v1 * t

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.asarray(self.end) - np.asarray(self.start)))


def direction_groups(normals_xy: np.ndarray, min_frac: float = 0.04, tol_deg: float = 8.0):
    """Peaks of normal azimuth mod pi -> list of (phi, member mask)."""
    if len(normals_xy) < 50:
        return []
    nn = normals_xy / np.maximum(np.linalg.norm(normals_xy, axis=1, keepdims=True), 1e-9)
    ang = np.mod(np.arctan2(nn[:, 1], nn[:, 0]), np.pi)
    h, e = np.histogram(ang, bins=180, range=(0, np.pi))
    hs = ndimage.gaussian_filter1d(h.astype(float), 1.5, mode="wrap")
    ext = np.r_[hs[-10:], hs, hs[:10]]
    pk, _ = find_peaks(ext, height=min_frac * len(ang) / 180 * 6, distance=10)
    pk = sorted({int(p - 10) % 180 for p in pk})
    groups = []
    tol = np.deg2rad(tol_deg)
    for p in pk:
        c = (e[p] + e[p + 1]) / 2
        d = np.angle(np.exp(2j * (ang - c))) / 2
        m = np.abs(d) < tol
        if m.sum() < min_frac * len(ang):
            continue
        c = c + float(np.mean(d[m]))
        groups.append((float(np.mod(c, np.pi)), m))
    # keep groups distinct
    out = []
    for phi, m in sorted(groups, key=lambda g: -g[1].sum()):
        if all(abs(np.angle(np.exp(2j * (phi - q))) / 2) > np.deg2rad(10) for q, _ in out):
            out.append((phi, m))
    return out


def _intervals(occ: np.ndarray, bin_size: float, origin: float, close_bins: int, min_len: float):
    if close_bins > 0:
        occ = ndimage.binary_closing(occ, structure=np.ones(close_bins * 2 + 1, bool))
    lab, n = ndimage.label(occ)
    out = []
    for sl in ndimage.find_objects(lab):
        a, b = sl[0].start, sl[0].stop
        if (b - a) * bin_size >= min_len:
            out.append([origin + a * bin_size, origin + b * bin_size])
    return out


def detect_faces(pts: RegionPoints, floor_z: float, min_len: float = 0.3, min_height: float = 1.0,
                 min_face_pts: int = 45) -> list[Face]:
    from ..processing.scene import VERTICAL

    m = pts.cls == VERTICAL
    xyz = pts.xyz[m]
    nrm = pts.normal[m]
    groups = direction_groups(nrm[:, :2])
    faces: list[Face] = []
    for gi, (phi, gm) in enumerate(groups):
        n = np.array([np.cos(phi), np.sin(phi)])
        t = np.array([-np.sin(phi), np.cos(phi)])
        gx = xyz[gm]
        u = gx[:, :2] @ n
        v = gx[:, :2] @ t
        sgn = np.sign(nrm[gm, :2] @ n).astype(int)
        if len(u) < min_face_pts:
            continue
        # padded so the outermost faces (building envelope) can be histogram peaks
        lo = np.floor(u.min() * 100) / 100 - 0.1
        bins = np.arange(lo, u.max() + 0.11, 0.01)
        h, e = np.histogram(u, bins=bins)
        hs = ndimage.gaussian_filter1d(h.astype(float), 1.0)
        pk, _ = find_peaks(hs, height=min_face_pts / 4, distance=4)
        if len(pk) == 0:
            continue
        centers = (e[pk] + e[pk + 1]) / 2
        d = np.abs(u[:, None] - centers[None, :])
        nearest = np.argmin(d, axis=1)
        ok = d[np.arange(len(u)), nearest] < 0.025
        zs = gx[:, 2]
        for k, c in enumerate(centers):
            fm = ok & (nearest == k)
            if fm.sum() < min_face_pts:
                continue
            fv, fz, fu = v[fm], zs[fm], u[fm]
            vlo = np.floor(fv.min() / 0.05) * 0.05
            nb = int(np.ceil((fv.max() - vlo) / 0.05)) + 1
            vb = ((fv - vlo) / 0.05).astype(int)
            cnt = np.bincount(vb, minlength=nb)
            zmax = np.full(nb, -np.inf)
            zmin = np.full(nb, np.inf)
            np.maximum.at(zmax, vb, fz)
            np.minimum.at(zmin, vb, fz)
            occ = (cnt >= 2) & ((zmax - zmin) > 0.25)
            for a_, b_ in _intervals(occ, 0.05, vlo, close_bins=5, min_len=min_len):
                im = (fv >= a_) & (fv <= b_)
                if im.sum() < min_face_pts:
                    continue
                z0, z1 = np.percentile(fz[im], [0.5, 99.5])
                if z1 - z0 < min_height:
                    continue
                uc = float(np.median(fu[im]))
                maj = int(np.sign(sgn[fm][im].sum()) or 1)
                faces.append(Face(gi, phi, uc, maj, float(a_), float(b_), float(z0), float(z1),
                                  int(im.sum()), float(np.std(fu[im] - uc)), [[float(a_), float(b_)]]))
    return faces


def refine_faces(faces: list[Face], fine_xyz: np.ndarray, window: float = 0.035) -> None:
    """Re-estimate face offsets on 1 cm points with iterative trimming (robust LSQ)."""
    if fine_xyz is None or len(fine_xyz) == 0:
        return
    for f in faces:
        n = np.array([np.cos(f.phi), np.sin(f.phi)])
        t = np.array([-np.sin(f.phi), np.cos(f.phi)])
        u = fine_xyz[:, :2] @ n
        m = (np.abs(u - f.u) < window)
        if not m.any():
            continue
        v = fine_xyz[m, :2] @ t
        z = fine_xyz[m, 2]
        sel = (v >= f.v0) & (v <= f.v1) & (z >= f.z0) & (z <= f.z1)
        uu = u[m][sel]
        if len(uu) < 30:
            continue
        est = float(np.median(uu))
        for tol in (0.025, 0.015, 0.01):
            inl = np.abs(uu - est) < tol
            if inl.sum() < 20:
                break
            est = float(np.mean(uu[inl]))
        inl = np.abs(uu - est) < 0.01
        f.u = est
        f.rms = float(np.sqrt(np.mean((uu[inl] - est) ** 2))) if inl.any() else f.rms
        f.npts = max(f.npts, int(inl.sum()))


def _subtract(intervals, a, b):
    out = []
    for x, y in intervals:
        if y <= a or x >= b:
            out.append([x, y])
            continue
        if x < a:
            out.append([x, a])
        if y > b:
            out.append([b, y])
    return out


def pair_faces(faces: list[Face], tmin: float, tmax: float, min_overlap: float = 0.3,
               check_xyz: np.ndarray | None = None, floor_z: float | None = None) -> list[WallFit]:
    """Pair parallel faces into solid walls.

    Normal signs are not trusted (many registered clouds carry unoriented normals).
    Two parallel faces form one wall when the space between them is not observed
    floor: between the faces of a solid wall the scanner cannot see the floor,
    whereas between two walls of a narrow gap it can.
    """
    walls: list[WallFit] = []
    cands = []
    for i, a in enumerate(faces):
        for j, b in enumerate(faces):
            if b.dir_idx != a.dir_idx or b.u <= a.u:
                continue
            th = b.u - a.u
            if not (tmin <= th <= tmax):
                continue
            ov = min(a.v1, b.v1) - max(a.v0, b.v0)
            if ov < min_overlap:
                continue
            cands.append((th, i, j))
    cands.sort()
    for th, i, j in cands:
        a, b = faces[i], faces[j]
        for ia in list(a.remaining):
            for ib in list(b.remaining):
                lo, hi = max(ia[0], ib[0]), min(ia[1], ib[1])
                if hi - lo < min_overlap:
                    continue
                if check_xyz is not None and not _solid_between(check_xyz, a, b, lo, hi, floor_z):
                    continue
                walls.append(WallFit(a.phi, (a.u + b.u) / 2, lo, hi, b.u - a.u,
                                     min(a.z0, b.z0), max(a.z1, b.z1), True, [i, j],
                                     a.npts + b.npts, float(np.hypot(a.rms, b.rms))))
                a.remaining = _subtract(a.remaining, lo, hi)
                b.remaining = _subtract(b.remaining, lo, hi)
    return walls


def _solid_between(xyz: np.ndarray, a: Face, b: Face, lo: float, hi: float, floor_z) -> bool:
    n = np.array([np.cos(a.phi), np.sin(a.phi)])
    t = np.array([-np.sin(a.phi), np.cos(a.phi)])
    gap = b.u - a.u
    if gap < 0.07:
        return True
    zlo, zhi = max(a.z0, b.z0), min(a.z1, b.z1)
    u = xyz[:, :2] @ n
    m = (u > a.u + 0.025) & (u < b.u - 0.025) & (xyz[:, 2] > zlo - 0.15) & (xyz[:, 2] < zhi - 0.05)
    if not m.any():
        return True
    v = xyz[m, :2] @ t
    z = xyz[m, 2]
    m2 = (v > lo) & (v < hi)
    v, z = v[m2], z[m2]
    nb = max(int(np.ceil((hi - lo) / 0.1)), 1)
    vb = np.clip(((v - lo) / 0.1).astype(int), 0, nb - 1)
    zf = floor_z if floor_z is not None else min(a.z0, b.z0)
    floor_bins = np.zeros(nb, bool)
    fl = np.abs(z - zf) < 0.08
    floor_bins[np.unique(vb[fl])] = True
    # a continuous vertical surface between the faces (e.g. a wall core seen through a gap)
    zr = np.zeros(nb)
    if len(z):
        zmax = np.full(nb, -np.inf); zmin = np.full(nb, np.inf)
        np.maximum.at(zmax, vb, z); np.minimum.at(zmin, vb, z)
        zr = np.where(np.isfinite(zmax), zmax - zmin, 0)
    full = zr > 0.8 * (zhi - zlo)
    return floor_bins.mean() < 0.5 and full.mean() < 0.5


def _material_side(f: Face, xyz: np.ndarray) -> int:
    """+1 if the wall material lies on the +n side of the face (fewer observations there)."""
    n = np.array([np.cos(f.phi), np.sin(f.phi)])
    t = np.array([-np.sin(f.phi), np.cos(f.phi)])
    u = xyz[:, :2] @ n - f.u
    v = xyz[:, :2] @ t
    m = (v > f.v0) & (v < f.v1) & (xyz[:, 2] > f.z0) & (xyz[:, 2] < f.z1)
    # immediately behind a face lies wall material (never observed); in front lies open space
    # where floor/ceiling/adjacent surfaces are observed right up to the face
    plus = int(((u > 0.03) & (u < 0.12) & m).sum())
    minus = int(((u < -0.03) & (u > -0.12) & m).sum())
    if plus == minus:
        return -f.sign
    return 1 if plus < minus else -1


def single_face_walls(faces: list[Face], thickness: float, min_len: float,
                      xyz: np.ndarray | None = None) -> list[WallFit]:
    out = []
    for i, f in enumerate(faces):
        side = _material_side(f, xyz) if xyz is not None else -f.sign
        for a, b in f.remaining:
            if b - a < min_len:
                continue
            uc = f.u + side * thickness / 2
            out.append(WallFit(f.phi, uc, a, b, thickness, f.z0, f.z1, False, [i], f.npts, f.rms))
    return out


def merge_coplanar_faces(faces: list[Face], tol: float = 0.02, gap: float = 0.25) -> list[Face]:
    """Faces on the same plane (within tol) whose extents touch become one face."""
    faces = sorted(faces, key=lambda f: (f.dir_idx, f.u, f.v0))
    out: list[Face] = []
    for f in faces:
        merged = False
        for g in out:
            if g.dir_idx == f.dir_idx and abs(g.u - f.u) < tol and f.v0 <= g.v1 + gap and f.v1 >= g.v0 - gap:
                tot = g.npts + f.npts
                g.u = (g.u * g.npts + f.u * f.npts) / tot
                g.v0, g.v1 = min(g.v0, f.v0), max(g.v1, f.v1)
                g.z0, g.z1 = min(g.z0, f.z0), max(g.z1, f.z1)
                g.npts = tot
                g.rms = max(g.rms, f.rms)
                g.remaining = [[g.v0, g.v1]]
                merged = True
                break
        if not merged:
            out.append(f)
    return out


def merge_collinear(walls: list[WallFit], max_gap: float = 0.12, tol: float = 0.03) -> list[WallFit]:
    walls = sorted(walls, key=lambda w: (round(w.phi, 3), round(w.u_center, 2), w.v0))
    out: list[WallFit] = []
    for w in walls:
        if out:
            p = out[-1]
            same_dir = abs(np.angle(np.exp(2j * (p.phi - w.phi)))) < np.deg2rad(1.0)
            if same_dir and abs(p.u_center - w.u_center) < tol and abs(p.thickness - w.thickness) < 0.04 \
                    and w.v0 - p.v1 < max_gap and p.measured_thickness == w.measured_thickness:
                tot = p.npts + w.npts
                p.u_center = (p.u_center * p.npts + w.u_center * w.npts) / tot
                p.thickness = (p.thickness * p.npts + w.thickness * w.npts) / tot
                p.v1 = max(p.v1, w.v1)
                p.z0, p.z1 = min(p.z0, w.z0), max(p.z1, w.z1)
                p.faces = sorted(set(p.faces) | set(w.faces))
                p.npts = tot
                continue
        out.append(w)
    return out


def _line_intersect(p, d, q, e):
    m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
    if abs(np.linalg.det(m)) < 1e-9:
        return None
    s, _ = np.linalg.solve(m, q - p)
    return p + s * d


def snap_junctions(walls: list[WallFit], extra: float = 0.3) -> None:
    for w in walls:
        w.compute_endpoints()
    for a in walls:
        da = (a.end - a.start) / max(a.length, 1e-9)
        for which in ("start", "end"):
            e = getattr(a, which)
            best, best_d = None, None
            for b in walls:
                if b is a:
                    continue
                db = (b.end - b.start) / max(b.length, 1e-9)
                if abs(np.dot(da, db)) > np.cos(np.deg2rad(20)):
                    continue
                p = _line_intersect(a.start, da, b.start, db)
                if p is None:
                    continue
                reach = b.thickness / 2 + a.thickness / 2 + extra
                dist = np.linalg.norm(p - e)
                # p must lie on b's segment (extended by its half thickness + margin)
                sb = np.dot(p - b.start, db)
                if dist <= reach and -reach <= sb <= b.length + reach:
                    # never flip the wall direction
                    sa = np.dot(p - a.start, da)
                    if which == "start" and sa >= a.length - 0.05:
                        continue
                    if which == "end" and sa <= 0.05:
                        continue
                    if best_d is None or dist < best_d:
                        best, best_d = p, dist
            if best is not None:
                setattr(a, which, best)


def reconstruct_walls(pts: RegionPoints, fine_xyz: np.ndarray | None, floor_z: float, cfg) -> tuple[list[WallFit], list[Face]]:
    faces = detect_faces(pts, floor_z, min_len=cfg.min_wall_length, min_height=cfg.min_wall_height)
    refine_faces(faces, fine_xyz)
    faces = merge_coplanar_faces(faces)
    paired = pair_faces(faces, cfg.min_wall_thickness, cfg.max_wall_thickness,
                        check_xyz=pts.xyz, floor_z=floor_z)
    if paired:
        th = float(np.median([w.thickness for w in paired]))
    else:
        th = cfg.default_wall_thickness
    single = single_face_walls(faces, th, cfg.min_wall_length, pts.xyz)
    walls = merge_collinear(paired) + merge_collinear(single)
    walls = [w for w in walls if (w.v1 - w.v0) >= cfg.min_wall_length]
    snap_junctions(walls)
    return walls, faces


def clean_walls(walls: list[WallFit], min_single: float = 1.0) -> list[WallFit]:
    """Remove fragments that are not walls of the model.

    * a single-face wall that duplicates one face of a measured wall (parallel, overlapping,
      within the two half-thicknesses) is the same wall seen twice
    * a single-face piece shorter than ``min_single`` is kept only when it joins another wall
      (door returns, short stubs); otherwise it is a jamb, a cabinet side or noise
    """
    for w in walls:
        if w.start is None:
            w.compute_endpoints()
    measured = [w for w in walls if w.measured_thickness]
    keep = []
    for w in walls:
        if w.measured_thickness:
            keep.append(w)
            continue
        dup = False
        for m in measured:
            if abs(np.angle(np.exp(2j * (w.phi - m.phi)))) > np.deg2rad(3):
                continue
            ov = min(w.v1, m.v1) - max(w.v0, m.v0)
            same_frame = abs(np.angle(np.exp(1j * (w.phi - m.phi)))) < np.pi / 2
            du = abs(w.u_center - m.u_center) if same_frame else abs(w.u_center + m.u_center)
            if ov > 0.5 * (w.v1 - w.v0) and du < (w.thickness + m.thickness) / 2 + 0.08:
                dup = True
                break
        if dup:
            continue
        if (w.v1 - w.v0) < min_single and not _joins(w, walls):
            continue
        keep.append(w)
    return keep


def _joins(w: WallFit, walls: list[WallFit], tol: float = 0.2) -> bool:
    for o in walls:
        if o is w:
            continue
        a, b = np.asarray(o.start), np.asarray(o.end)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        t = (b - a) / L
        n = np.array([-t[1], t[0]])
        for e in (np.asarray(w.start), np.asarray(w.end)):
            s = (e - a) @ t
            if -tol <= s <= L + tol and abs((e - a) @ n) <= o.thickness / 2 + tol:
                return True
    return False
