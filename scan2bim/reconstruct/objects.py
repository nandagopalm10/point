"""Instance-level interior objects, structural members and stairs from residual points.

Residual = points of a building that are not explained by walls, floor or ceiling.
Each spatially connected residual cluster becomes exactly one element.  Geometry
rules decide only structural shapes (column / beam / pipe) where the shape itself
is the evidence; furniture types are only named when the semantic network labels
the cluster, otherwise the element stays ``unclassified`` for review.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..processing.scene import DOWNWARD, GROUND, UPWARD, VEGETATION
from .regionpts import RegionPoints

S3DIS_TO_CATEGORY = {"table": ("furniture", "table"), "chair": ("furniture", "chair"),
                     "sofa": ("furniture", "sofa"), "bookcase": ("furniture", "bookcase"),
                     "board": ("equipment", "board"), "column": ("column", None),
                     "beam": ("beam", None)}


# ScanNet200 fine classes -> (BIM category, subtype).  Architecture classes (wall, floor,
# door, window, ceiling, column ...) are deliberately absent: geometry reconstructs those.
_F, _E = "furniture", "equipment"
SCANNET200_TO_CATEGORY = {
    **{k: (_F, k.replace(" ", "_")) for k in (
        "chair", "table", "couch", "cabinet", "shelf", "desk", "office chair", "bed", "dresser", "bookshelf",
        "armchair", "nightstand", "coffee table", "end table", "dining table", "kitchen cabinets",
        "kitchen counter", "counter", "wardrobe", "closet", "stool", "bench", "ottoman", "sofa chair",
        "file cabinet", "storage shelf", "kitchen cabinet", "tv stand", "cabinets", "furniture",
        "seat", "folded chair", "piano", "mattress", "crib", "bunk bed", "rack", "stand", "chest")},
    **{k: (_E, k.replace(" ", "_")) for k in (
        "toilet", "sink", "bathtub", "shower", "refrigerator", "stove", "microwave", "oven",
        "washing machine", "dishwasher", "tv", "monitor", "lamp", "ceiling light", "light", "fan",
        "radiator", "heater", "water cooler", "vending machine", "printer", "copier", "machine",
        "mini fridge", "water heater", "toaster oven", "coffee maker", "projector", "computer tower",
        "bathroom vanity", "bathroom counter", "shower head", "fire extinguisher", "range hood",
        "kitchen counter", "bathroom stall", "urinal", "toilet paper dispenser", "soap dispenser")},
}
SCANNET200_TO_CATEGORY["couch"] = (_F, "sofa")


# a class name is applied only when the network is confident and the object's size is
# plausible for that class (domain gap: indoor-trained models mislabel unfamiliar scenes)
MIN_SHARE, MIN_PROB = 0.5, 0.5
SIZE_RULES = {  # subtype: (min height, max height, min footprint m2, max footprint m2)
    "chair": (0.4, 1.3, 0.1, 1.2), "office_chair": (0.6, 1.4, 0.15, 1.2), "armchair": (0.5, 1.3, 0.3, 2.0),
    "table": (0.4, 1.2, 0.2, 8.0), "desk": (0.6, 1.2, 0.4, 4.0), "coffee_table": (0.25, 0.7, 0.2, 2.5),
    "dining_table": (0.6, 1.0, 0.6, 6.0), "sofa": (0.5, 1.3, 0.8, 6.0), "bed": (0.3, 1.5, 1.4, 6.0),
    "bookcase": (0.8, 2.6, 0.08, 3.0), "bookshelf": (0.8, 2.6, 0.08, 3.0), "shelf": (0.3, 2.6, 0.05, 3.0),
    "cabinet": (0.4, 2.6, 0.1, 4.0), "kitchen_cabinets": (0.4, 2.6, 0.2, 8.0), "wardrobe": (1.4, 2.6, 0.4, 4.0),
    "closet": (1.4, 2.8, 0.4, 6.0), "dresser": (0.6, 1.6, 0.3, 2.5), "nightstand": (0.35, 0.9, 0.08, 0.6),
    "toilet": (0.3, 1.0, 0.15, 0.9), "sink": (0.1, 1.2, 0.08, 1.5), "bathtub": (0.35, 0.9, 1.0, 3.5),
    "refrigerator": (1.0, 2.2, 0.3, 1.5), "stove": (0.6, 1.2, 0.2, 1.5), "board": (0.3, 2.5, 0.02, 3.0),
}


def _plausible(sub: str | None, h: float, lx: float, ly: float) -> bool:
    if sub is None:
        return True
    r = SIZE_RULES.get(sub)
    if r is None:
        return 0.15 <= h <= 2.8          # generic furnishing envelope
    return r[0] <= h <= r[1] and r[2] <= lx * ly <= r[3]


@dataclass
class ObjectFit:
    category: str
    subtype: str | None
    center: list
    size: list
    rotation: float
    z0: float
    z1: float
    npts: int
    confidence: float
    classification_confidence: float | None
    evidence: dict
    geometry: dict | None = None


def voxel_clusters(xyz: np.ndarray, cell: float = 0.05, bridge: int = 1) -> np.ndarray:
    """Connected components of occupied voxels (labels per point, -1 = none).

    Equivalent to single-linkage clustering with eps ~ (bridge + 1) * cell, but
    single-threaded and linear in the number of points, so many workers can run it
    side by side without oversubscribing the CPU.
    """
    from scipy import ndimage

    if len(xyz) == 0:
        return np.zeros(0, np.int64)
    lo = xyz.min(axis=0)
    ijk = np.floor((xyz - lo) / cell).astype(np.int64)
    shape = tuple(ijk.max(axis=0) + 1)
    if np.prod(shape) > 400_000_000:  # pathological extent: coarsen instead of exhausting memory
        return voxel_clusters(xyz, cell * 2, bridge)
    occ = np.zeros(shape, bool)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    grown = ndimage.binary_dilation(occ, iterations=bridge) if bridge else occ
    lab, _ = ndimage.label(grown, structure=np.ones((3, 3, 3), bool))
    return lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.int64) - 1


def wall_mask(xyz: np.ndarray, walls, margin: float = 0.06) -> np.ndarray:
    m = np.zeros(len(xyz), bool)
    for w in walls:
        cv = getattr(w, "curve", None)
        if cv:
            c = np.asarray(cv["center"], float)
            dr = np.hypot(xyz[:, 0] - c[0], xyz[:, 1] - c[1]) - cv["radius"]
            ang = np.mod(np.arctan2(xyz[:, 1] - c[1], xyz[:, 0] - c[0]) - cv["a0"], 2 * np.pi)
            m |= (np.abs(dr) < w.thickness / 2 + margin) & (ang <= cv["a1"] - cv["a0"] + margin / cv["radius"])
            continue
        a, b = np.asarray(w.start), np.asarray(w.end)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        t = (b - a) / L
        n = np.array([-t[1], t[0]])
        rel = xyz[:, :2] - a
        s = rel @ t
        d = rel @ n
        m |= (s > -margin - w.thickness / 2) & (s < L + margin + w.thickness / 2) & \
             (np.abs(d) < w.thickness / 2 + margin)
    return m


def _circle_fit(xy: np.ndarray):
    A = np.column_stack((2 * xy, np.ones(len(xy))))
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0)))
    res = float(np.std(np.linalg.norm(xy - c, axis=1) - r))
    return c, r, res


def detect_objects(pts: RegionPoints, walls, floor_z: float, ceiling_z: float | None,
                   labels: np.ndarray | None = None, label_conf: np.ndarray | None = None,
                   class_names: list | None = None, inside: np.ndarray | None = None,
                   fine: tuple | None = None) -> list[ObjectFit]:
    top = ceiling_z if ceiling_z is not None else floor_z + 3.0
    keep = (pts.xyz[:, 2] > floor_z + 0.03) & (pts.xyz[:, 2] < top - 0.04)
    keep &= ~np.isin(pts.cls, (GROUND, VEGETATION))
    keep &= ~((pts.cls == UPWARD) & (np.abs(pts.xyz[:, 2] - floor_z) < 0.05))
    keep &= ~((pts.cls == DOWNWARD) & (np.abs(pts.xyz[:, 2] - top) < 0.06))
    if inside is not None:
        keep &= inside
    keep &= ~wall_mask(pts.xyz, walls)
    idx = np.flatnonzero(keep)
    if len(idx) < 30:
        return []
    lab = voxel_clusters(pts.xyz[idx], 0.05, 1)
    out: list[ObjectFit] = []
    storey_h = top - floor_z
    groups = []
    for k in range(lab.max() + 1 if len(lab) else 0):
        cm = idx[lab == k]
        if len(cm) >= 40:
            groups += split_instances(pts.xyz, cm)
    for cm in groups:
        if len(cm) < 40:
            continue
        p = pts.xyz[cm]
        z0, z1 = float(np.percentile(p[:, 2], 0.5)), float(np.percentile(p[:, 2], 99.5))
        h = z1 - z0
        rect = cv2.minAreaRect(p[:, :2].astype(np.float32))
        (cx, cy), (sx, sy), ang = rect
        lx, ly = max(sx, sy), min(sx, sy)
        rot = np.deg2rad(ang if sx >= sy else ang + 90)
        ev = {"points": int(len(cm)), "height": h, "length": float(lx), "width": float(ly)}
        cat, sub, ccls = "unclassified", None, None
        conf = float(np.clip(0.3 + 0.1 * np.log10(len(cm)), 0.2, 0.7))
        if labels is not None and class_names is not None:
            lv = labels[cm]
            if len(lv):
                bc = np.bincount(lv, minlength=len(class_names))
                top_k = int(np.argmax(bc))
                share = bc[top_k] / len(lv)
                name = class_names[top_k]
                mean_conf = float(np.mean(label_conf[cm][lv == top_k])) if label_conf is not None else share
                if name in S3DIS_TO_CATEGORY and share >= MIN_SHARE and mean_conf >= MIN_PROB:
                    c_, s_ = S3DIS_TO_CATEGORY[name]
                    if c_ in ("column", "beam") or _plausible(s_, h, lx, ly):
                        cat, sub = c_, s_
                        ccls = float(share * mean_conf)
                    else:
                        ev["semantic_rejected"] = "size implausible for class"
                ev["semantic_vote"] = {"label": name, "share": float(share), "mean_prob": mean_conf}
        # hierarchical naming: a fine-class model (ScanNet200) names furniture / fixtures that
        # the coarse model can only call "clutter" or generic furniture
        if fine is not None and cat in ("unclassified", "furniture", "equipment"):
            f_lab, f_conf, f_names = fine
            sel = cm[f_lab[cm] >= 0]
            lv = f_lab[sel]
            if len(lv) >= 0.5 * len(cm):
                bc = np.bincount(lv, minlength=len(f_names))
                kk = int(np.argmax(bc))
                share = bc[kk] / len(lv)
                fname = f_names[kk]
                mconf = float(np.mean(f_conf[sel][lv == kk])) if f_conf is not None else share
                ev["fine_semantic_vote"] = {"label": fname, "share": float(share), "mean_prob": mconf}
                if fname in SCANNET200_TO_CATEGORY and share >= MIN_SHARE and mconf >= MIN_PROB:
                    c_, s_ = SCANNET200_TO_CATEGORY[fname]
                    if _plausible(s_, h, lx, ly):
                        cat, sub = c_, s_
                        ccls = float(share * mconf)
                    else:
                        ev["fine_semantic_rejected"] = "size implausible for class"
                elif fname in SCANNET200_TO_CATEGORY:
                    ev["fine_semantic_rejected"] = "low confidence"
        geometry = None
        # shape-evidenced structural members
        c, r, res = _circle_fit(p[:, :2]) if len(p) > 20 else (None, 0, 1)
        if h >= 0.85 * storey_h and lx <= 0.9 and ly >= 0.08:
            cat = "column"
            circ = r > 0 and res < 0.15 * r and abs(2 * r - lx) < 0.25 * lx
            geometry = {"kind": "column", "center": [float(cx), float(cy)] if not circ else c.tolist(),
                        "base_z": floor_z, "height": float(top - floor_z),
                        "profile": "circle" if circ else "rect", "width": float(lx), "depth": float(ly),
                        "diameter": float(2 * r) if circ else None, "rotation": float(rot)}
            ccls = ccls or 0.6
        elif z1 >= top - 0.15 and z0 >= top - 0.9 and lx >= 1.2 and ly <= 0.6 and h <= 0.9:
            cat = "beam"
            t = np.array([np.cos(rot), np.sin(rot)])
            ctr = np.array([cx, cy])
            zc = (z0 + z1) / 2
            geometry = {"kind": "linear", "start": [*(ctr - t * lx / 2), zc], "end": [*(ctr + t * lx / 2), zc],
                        "profile": "rect", "width": float(ly), "height": float(h)}
            ccls = ccls or 0.5
        else:
            cov = np.cov((p - p.mean(axis=0)).T)
            w_, v_ = np.linalg.eigh(cov)
            elong = w_[2] / max(w_[1], 1e-9)
            axis = v_[:, 2]
            proj = (p - p.mean(axis=0)) @ axis
            span = float(np.ptp(proj))
            vertical_axis = abs(axis[2]) > 0.9
            pipe_like = elong > 40 and np.sqrt(w_[1]) * 4 < 0.4 and span >= 1.5 and len(cm) >= 100 and \
                (not vertical_axis or span >= 0.8 * storey_h)
            if pipe_like:
                a, b = p.mean(axis=0) + axis * proj.min(), p.mean(axis=0) + axis * proj.max()
                perp = p - p.mean(axis=0) - np.outer(proj, axis)
                dia = float(2 * np.median(np.linalg.norm(perp, axis=1)))
                cat, sub = "pipe", None
                geometry = {"kind": "linear", "start": a.tolist(), "end": b.tolist(), "profile": "circle",
                            "diameter": max(dia, 0.02)}
                ccls = 0.4
            elif cat == "unclassified" and 0.25 <= h <= 2.4 and 0.05 <= lx * ly <= 8.0:
                # plausible furnishing envelope; type stays unknown without semantic evidence
                sub = "furnishing_candidate"
        if geometry is None:
            geometry = {"kind": "box", "center": [float(cx), float(cy), (z0 + z1) / 2],
                        "size": [float(lx), float(ly), float(h)], "rotation": float(rot)}
            if cat in ("furniture", "equipment"):
                parts = furniture_parts(p, [cx, cy], rot, z0, z1)
                if parts:
                    geometry["parts"] = parts
                    ev["parts"] = {k_: sum(1 for q in parts if q["part"] == k_) for k_ in {q["part"] for q in parts}}
        out.append(ObjectFit(cat, sub, [float(cx), float(cy), (z0 + z1) / 2], [float(lx), float(ly), float(h)],
                             float(rot), z0, z1, int(len(cm)), conf, ccls, ev, geometry))
    return out


def detect_stairs(pts: RegionPoints, floor_z: float, next_floor_z: float | None) -> list[dict]:
    zmax = (next_floor_z - 0.08) if next_floor_z is not None else floor_z + 4.0
    m = (pts.cls == UPWARD) & (pts.xyz[:, 2] > floor_z + 0.08) & (pts.xyz[:, 2] < zmax)
    idx = np.flatnonzero(m)
    if len(idx) < 30:
        return []
    q = pts.xyz[idx] * np.array([1, 1, 4.0])  # separate steps vertically
    lab = voxel_clusters(q, 0.06, 1)
    patches = []
    for k in range(lab.max() + 1 if len(lab) else 0):
        p = pts.xyz[idx[lab == k]]
        if len(p) < 12:
            continue
        rect = cv2.minAreaRect(p[:, :2].astype(np.float32))
        (cx, cy), (sx, sy), ang = rect
        if not (0.12 <= sx * sy <= 4.0) or min(sx, sy) < 0.18 or np.std(p[:, 2]) > 0.02:
            continue
        patches.append({"c": np.array([cx, cy]), "z": float(np.median(p[:, 2])), "w": float(max(sx, sy)),
                        "d": float(min(sx, sy)), "n": len(p)})
    patches.sort(key=lambda s: s["z"])
    stairs, used = [], set()
    for i in range(len(patches)):
        if i in used:
            continue
        chain = [i]
        for j in range(i + 1, len(patches)):
            if j in used:
                continue
            a, b = patches[chain[-1]], patches[j]
            dz = b["z"] - a["z"]
            dh = np.linalg.norm(b["c"] - a["c"])
            if 0.12 <= dz <= 0.22 and 0.18 <= dh <= 0.45:
                if len(chain) >= 2:
                    d0 = patches[chain[1]]["c"] - patches[chain[0]]["c"]
                    if np.dot(d0 / np.linalg.norm(d0), (b["c"] - a["c"]) / dh) < 0.9:
                        continue
                chain.append(j)
        if len(chain) >= 3:
            used.update(chain)
            ps = [patches[k] for k in chain]
            d = ps[-1]["c"] - ps[0]["c"]
            d = d / np.linalg.norm(d)
            rises = np.diff([floor_z] + [s["z"] for s in ps])
            treads = [np.linalg.norm(ps[k + 1]["c"] - ps[k]["c"]) for k in range(len(ps) - 1)]
            riser = float(np.median(np.diff([s["z"] for s in ps])))
            stairs.append({"start": (ps[0]["c"] - d * np.median(treads) / 2).tolist(), "direction": d.tolist(),
                           "width": float(np.median([s["w"] for s in ps])), "base_z": float(ps[0]["z"] - riser),
                           "riser_count": len(ps) + 1, "riser": riser, "tread": float(np.median(treads)),
                           "steps_observed": len(ps), "rise_std": float(np.std(rises[1:])) if len(rises) > 2 else 0.0})
    return stairs


def split_instances(xyz: np.ndarray, cm: np.ndarray, cell: float = 0.05, min_area: float = 2.5,
                    min_pts: int = 40) -> list[np.ndarray]:
    """Split a connected cluster that holds several touching objects (chairs at a table,
    furniture against each other): marker-controlled watershed on the top-view distance
    transform of the cluster's occupancy.  Clusters smaller than ``min_area`` stay whole."""
    p = xyz[cm]
    rect = cv2.minAreaRect(p[:, :2].astype(np.float32))
    if rect[1][0] * rect[1][1] < min_area or len(cm) < 4 * min_pts:
        return [cm]
    from scipy import ndimage
    from skimage.segmentation import watershed
    lo = p[:, :2].min(axis=0) - cell
    ij = np.floor((p[:, :2] - lo) / cell).astype(np.int64)
    W, H = ij.max(axis=0) + 2
    occ = np.zeros((H, W), bool)
    occ[ij[:, 1], ij[:, 0]] = True
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    dist = ndimage.distance_transform_edt(occ)
    from skimage.morphology import h_maxima
    # only peaks that rise >= 0.1 m above their saddle: one object = one peak
    peaks = h_maxima(dist, max(0.1 / cell, 1.0)).astype(bool) & (dist >= 0.12 / cell)
    markers, n = ndimage.label(peaks)
    if n < 2:
        return [cm]
    seg = watershed(-dist, markers, mask=occ)
    lab = seg[ij[:, 1], ij[:, 0]]
    parts = [cm[lab == i] for i in range(1, n + 1)]
    parts = [q for q in parts if len(q) >= min_pts]
    if len(parts) < 2:
        return [cm]
    rest = cm[lab == 0]
    if len(rest):
        parts[0] = np.concatenate([parts[0], rest])
    return parts


def furniture_parts(p: np.ndarray, center, rot: float, z0: float, z1: float) -> list[dict]:
    """Measured component boxes of a furniture object (template-free, data-driven):
      * plates: horizontal layers covering >= 40 % of the object's plan (table / desk tops,
        seats, shelves, bed / sofa tops)
      * legs: slender vertical clusters under the lowest plate
      * back: a vertical slab rising above the seat along one long side
    All parts are measured from the object's points; nothing is drawn from a catalogue."""
    if len(p) < 80:
        return []
    c, s = np.cos(rot), np.sin(rot)
    R = np.array([[c, s], [-s, c]])
    L = (p[:, :2] - np.asarray(center)) @ R.T          # object-local plan coordinates
    lx0, lx1 = np.percentile(L[:, 0], [1, 99])
    ly0, ly1 = np.percentile(L[:, 1], [1, 99])
    area = max((lx1 - lx0) * (ly1 - ly0), 1e-6)
    z = p[:, 2]
    bins = np.arange(z0, z1 + 0.03, 0.02)
    if len(bins) < 4:
        return []
    hist, e = np.histogram(z, bins=bins)
    parts = []
    used = np.zeros(len(p), bool)
    cell = 0.05

    def to_world(u0, u1, v0, v1, za, zb, kind):
        cu, cv_ = (u0 + u1) / 2, (v0 + v1) / 2
        cw = np.asarray(center) + R.T @ np.array([cu, cv_])
        return {"part": kind, "center": [float(cw[0]), float(cw[1]), float((za + zb) / 2)],
                "size": [float(max(u1 - u0, 0.02)), float(max(v1 - v0, 0.02)), float(max(zb - za, 0.015))],
                "rotation": float(rot)}
    for k in np.argsort(-hist):
        if hist[k] < 0.06 * len(p):
            break
        m = (z >= e[k] - 0.015) & (z <= e[k + 1] + 0.015) & ~used
        if m.sum() < 30:
            continue
        cov = np.unique(np.floor(L[m] / cell).astype(np.int64), axis=0).shape[0] * cell * cell / area
        if cov < 0.4:
            continue
        zz = z[m]
        za, zb = float(np.percentile(zz, 5)), float(np.percentile(zz, 95))
        u0, u1 = np.percentile(L[m, 0], [1, 99])
        v0, v1 = np.percentile(L[m, 1], [1, 99])
        parts.append(to_world(u0, u1, v0, v1, za, max(zb, za + 0.02), "plate"))
        used |= m
        if len(parts) >= 6:
            break
    if not parts:
        return []
    low = min(q["center"][2] - q["size"][2] / 2 for q in parts)
    if low - z0 > 0.25:
        m = (z < low - 0.03) & (z > z0 + 0.02)
        if m.sum() >= 20:
            ij = np.floor(L[m] / cell).astype(np.int64)
            from scipy import ndimage
            lo = ij.min(axis=0)
            occ = np.zeros(tuple((ij.max(axis=0) - lo + 1)[::-1]), bool)
            occ[ij[:, 1] - lo[1], ij[:, 0] - lo[0]] = True
            lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
            pl = lab[ij[:, 1] - lo[1], ij[:, 0] - lo[0]]
            Lm, zm = L[m], z[m]
            for i in range(1, n + 1):
                q = pl == i
                ext = np.ptp(Lm[q], axis=0)
                if q.sum() >= 5 and ext.max() <= 0.15 and np.ptp(zm[q]) >= 0.5 * (low - z0):
                    parts.append(to_world(Lm[q, 0].min(), Lm[q, 0].max(), Lm[q, 1].min(), Lm[q, 1].max(),
                                          z0, low, "leg"))
    seat = min(parts, key=lambda q: q["center"][2]) if parts else None
    if seat is not None:
        top_seat = seat["center"][2] + seat["size"][2] / 2
        m = z > top_seat + 0.15
        if m.sum() >= 30 and z1 - top_seat > 0.25:
            for side, sel in (("v0", L[:, 1] < ly0 + 0.25 * (ly1 - ly0)), ("v1", L[:, 1] > ly1 - 0.25 * (ly1 - ly0))):
                q = m & sel
                if q.sum() >= 0.6 * m.sum():
                    v0, v1 = np.percentile(L[q, 1], [2, 98])
                    parts.append(to_world(lx0, lx1, v0, v1, top_seat, float(np.percentile(z[q], 98)), "back"))
                    break
    return parts
