"""Site reconstruction: terrain TIN, paved surfaces and continuous site walls."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..bim.model import Element, new_id
from ..processing.features import load_dtm
from ..processing.scene import GROUND, UPWARD
from ..store.pointstore import PointStore, sparse_add


def _observed_ground(store: PointStore, dtm: dict, voxel: float = 0.05):
    """Per DTM cell: ground point count and mean colour (streams all leaves once)."""
    H, W = dtm["shape"]
    cell = dtm["cell"]
    ox, oy = dtm["origin"]
    cnt = np.zeros(H * W)
    rgb = np.zeros((H * W, 3))
    for leaf in store.leaves:
        cp = store.root / "classes" / str(int(round(voxel * 1000))) / f"{leaf['key']}.npy"
        if not cp.exists():
            continue
        cls = np.load(cp)
        pts, _ = store.read_lod(voxel, leaf["key"])
        z_ground = dtm["z"]
        ix = np.clip(((pts["x"] - ox) / cell).astype(int), 0, W - 1)
        iy = np.clip(((pts["y"] - oy) / cell).astype(int), 0, H - 1)
        near = np.abs(pts["z"] - z_ground[iy, ix]) < 0.12
        m = near & np.isin(cls, (GROUND, UPWARD))
        lin = iy[m] * W + ix[m]
        sparse_add(cnt, lin)
        for k, ch in enumerate("rgb"):
            sparse_add(rgb[:, k], lin, pts[ch][m].astype(float))
    rgb /= np.maximum(cnt, 1)[:, None]
    return cnt.reshape(H, W), rgb.reshape(H, W, 3)


def terrain_element(dtm: dict, observed: np.ndarray, footprints: list[Polygon], step: int = 2) -> Element | None:
    """Regular TIN over observed ground (``step`` DTM cells), holes at building footprints."""
    H, W = dtm["shape"]
    cell = dtm["cell"]
    ox, oy = dtm["origin"]
    obs0 = ndimage.binary_dilation(observed > 0, iterations=2)
    # enclosed unobserved patches (canopy shadows, parked objects, water) are part of the
    # site surface: the TIN spans them, interpolated from the surrounding observed ground
    obs = ndimage.binary_fill_holes(obs0)
    filled_cells = int((obs & ~obs0).sum())
    zg = np.asarray(dtm["z"], float).copy()
    seen = observed > 0
    if seen.any() and (~seen).any():
        idx = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        near = zg[idx[0], idx[1]]
        zi = near
        try:
            from scipy.interpolate import griddata
            sr, sc = np.nonzero(seen)
            # thin the observed cells for speed; linear interpolation is smooth, nearest terraces
            stride = max(1, int(np.sqrt(len(sr) / 60000)))
            keep = (sr % stride == 0) & (sc % stride == 0)
            ur, uc = np.nonzero(~seen & obs)
            if len(ur):
                lin = griddata(np.column_stack((sr[keep], sc[keep])), zg[sr[keep], sc[keep]],
                               np.column_stack((ur, uc)), method="linear")
                zi = near.copy()
                zi[ur, uc] = np.where(np.isfinite(lin), lin, near[ur, uc])
        except Exception:  # noqa: BLE001 - nearest-neighbour heights remain valid
            pass
        zg = np.where(seen, zg, zi)
    site = site_outline(obs, cell, (ox, oy))
    if site is None or site.is_empty:
        return None
    holes = unary_union([f.buffer(0) for f in footprints]) if footprints else Polygon()
    surface = site.difference(holes).buffer(0)
    if surface.is_empty:
        return None
    V, F = constrained_tin(surface, zg, cell, (ox, oy), spacing=cell * step)
    if not len(F):
        return None
    return Element(id=new_id("TERRAIN"), category="terrain", level_id=None,
                   geometry={"kind": "mesh", "vertices": V.round(4).tolist(), "faces": F.tolist()},
                   confidence=0.85, classification_confidence=0.9, name="Terrain",
                   properties={"site": True, "grid_m": cell * step, "triangles": int(len(F)),
                               "interpolated_area_m2": round(filled_cells * cell * cell, 1),
                               "site_area_m2": round(float(surface.area), 1),
                               "z_min": float(V[:, 2].min()), "z_max": float(V[:, 2].max())},
                   source={"method": "DTM from lowest ground returns; constrained TIN bounded by the smoothed "
                                     "site outline with building footprints as exact holes"}, lod=300)


def site_outline(obs: np.ndarray, cell: float, origin, close_m: float = 3.0, min_island_frac: float = 0.02,
                 smooth_m: float = 1.0) -> Polygon | None:
    """Smooth outer boundary of the observed site (no raster staircase, no stray islands)."""
    ox, oy = origin
    k = max(int(round(close_m / cell)), 1) | 1
    m = cv2.morphologyEx(obs.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = ndimage.binary_fill_holes(m).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if len(c) < 3:
            continue
        pts = c[:, 0, :].astype(float)
        poly = Polygon([(ox + (x + 0.5) * cell, oy + (y + 0.5) * cell) for x, y in pts]).buffer(cell / 2, join_style=2)
        if poly.is_valid and poly.area > 0:
            polys.append(poly)
    if not polys:
        return None
    big = max(p.area for p in polys)
    u = unary_union([p for p in polys if p.area >= min_island_frac * big])
    u = u.buffer(smooth_m, join_style=1).buffer(-smooth_m, join_style=1).simplify(cell * 0.5)
    return u if not u.is_empty else None


def _ring_points(geom, spacing: float) -> list:
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if not hasattr(g, "exterior"):
            continue
        for ring in [g.exterior, *g.interiors]:
            L = ring.length
            n = max(int(L / spacing), 3)
            out += [ring.interpolate(i * L / n).coords[0] for i in range(n)]
            out += list(ring.coords)[:-1]  # keep corners exactly
    return out


def constrained_tin(surface, zg: np.ndarray, cell: float, origin, spacing: float):
    """Delaunay TIN of a regular grid inside ``surface`` plus its densified boundary rings;
    triangles outside the surface (site edge, building holes) are removed."""
    from shapely import contains_xy
    from scipy.spatial import Delaunay

    ox, oy = origin
    H, W = zg.shape
    minx, miny, maxx, maxy = surface.bounds
    xs = np.arange(minx + spacing / 2, maxx, spacing)
    ys = np.arange(miny + spacing / 2, maxy, spacing)
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    inner = surface.buffer(-spacing * 0.35)
    keep = contains_xy(inner, gx, gy) if not inner.is_empty else np.zeros(len(gx), bool)
    P = np.column_stack((gx[keep], gy[keep]))
    B = np.asarray(_ring_points(surface, spacing), float)
    P = np.vstack((P, B)) if len(B) else P
    if len(P) < 3:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    P = np.unique(np.round(P, 3), axis=0)
    tri = Delaunay(P)
    T = tri.simplices
    c = P[T].mean(axis=1)
    T = T[contains_xy(surface, c[:, 0], c[:, 1])]
    # heights: bilinear on the ground grid (cell centres)
    fr = (P[:, 1] - oy) / cell - 0.5
    fc = (P[:, 0] - ox) / cell - 0.5
    z = ndimage.map_coordinates(zg, [np.clip(fr, 0, H - 1), np.clip(fc, 0, W - 1)], order=1, mode="nearest")
    used = np.unique(T)
    remap = -np.ones(len(P), np.int64)
    remap[used] = np.arange(len(used))
    V = np.column_stack((P[used], z[used]))
    return V, remap[T]


def paving_elements(dtm: dict, observed: np.ndarray, rgb: np.ndarray, footprints: list[Polygon],
                    min_area: float = 2.0) -> list[Element]:
    """Paved surfaces = observed ground that is not vegetated (colour) and locally flat."""
    cell = dtm["cell"]
    ox, oy = dtm["origin"]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright = (r + g + b) / 3
    greenish = (g > r * 1.03) & (g > b * 1.03)
    sat = (np.max(rgb, axis=2) - np.min(rgb, axis=2)) / np.maximum(np.max(rgb, axis=2), 1)
    zg = dtm["z"]
    rough = ndimage.generic_filter(zg, np.ptp, size=3)
    paved = (observed >= 3) & ~greenish & (bright > 90) & (sat < 0.35) & (rough < 0.08)
    paved = ndimage.binary_opening(paved, iterations=1)
    paved = ndimage.binary_closing(paved, iterations=2)
    if footprints:
        mask = np.zeros_like(paved, np.uint8)
        for f in footprints:
            pts = np.asarray(f.exterior.coords)
            cv2.fillPoly(mask, [np.round((pts - [ox, oy]) / cell - 0.5).astype(np.int32)], 1)
        paved &= mask == 0
    lab, n = ndimage.label(paved)
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        comp = (lab[sl] == k).astype(np.uint8)
        if comp.sum() * cell * cell < min_area:
            continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 0.6, True)[:, 0, :]
        if len(c) < 3:
            continue
        poly = Polygon([(ox + (sl[1].start + p[0] + 0.5) * cell, oy + (sl[0].start + p[1] + 0.5) * cell)
                        for p in c]).buffer(cell / 2, join_style=2)
        # raster staircase -> smooth path edge: morphological open/close in vector space
        r = max(cell, 0.4)
        poly = poly.buffer(r, join_style=1).buffer(-2 * r, join_style=1).buffer(r, join_style=1).simplify(0.08)
        if hasattr(poly, "geoms"):
            poly = max(poly.geoms, key=lambda g: g.area) if len(poly.geoms) else Polygon()
        if poly.is_empty or poly.area < min_area or not hasattr(poly, "exterior"):
            continue
        zz = zg[sl][comp.astype(bool)]
        out.append(Element(
            id=new_id("PAVE"), category="paving", level_id=None,
            geometry={"kind": "polygon", "outline": [list(map(float, p)) for p in poly.exterior.coords[:-1]],
                      "z": float(np.median(zz)) + 0.02, "thickness": 0.05},
            confidence=0.6, classification_confidence=0.55, status="uncertain" if poly.area < 6 else "detected",
            name="Paving", material="Paving",
            properties={"site": True, "area": round(float(poly.area), 2), "z_spread_m": round(float(np.ptp(zz)), 3),
                        "thickness_source": "assumed", "classified_by": "ground colour + flatness"},
            source={"method": "non-vegetated flat ground segmentation"}, lod=200))
    return out


def merge_site_walls(walls: list[Element], max_gap: float = 4.0, ang_tol_deg: float = 2.0,
                     off_tol: float = 0.12) -> list[Element]:
    """Join collinear site-wall fragments (occluded by vegetation) into continuous walls."""
    if not walls:
        return []
    items = []
    for w in walls:
        g = w.geometry
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        t = d / L
        if t[0] < -1e-9 or (abs(t[0]) < 1e-9 and t[1] < 0):
            a, b, t = b, a, -t
        items.append([w, a, b, t])
    used = set()
    out = []
    for i, (w, a, b, t) in enumerate(items):
        if i in used:
            continue
        group = [i]
        used.add(i)
        changed = True
        while changed:
            changed = False
            for j, (w2, a2, b2, t2) in enumerate(items):
                if j in used:
                    continue
                if abs(t @ t2) < np.cos(np.deg2rad(ang_tol_deg)):
                    continue
                n = np.array([-t[1], t[0]])
                if abs((a2 - a) @ n) > off_tol or abs((b2 - a) @ n) > off_tol:
                    continue
                s_all = [(items[k][1] - a) @ t for k in group] + [(items[k][2] - a) @ t for k in group]
                lo, hi = min(s_all), max(s_all)
                s2a, s2b = (a2 - a) @ t, (b2 - a) @ t
                gap = max(min(s2a, s2b) - hi, lo - max(s2a, s2b), 0.0)
                if gap <= max_gap:
                    group.append(j)
                    used.add(j)
                    changed = True
        if len(group) == 1:
            out.append(w)
            continue
        ws = [items[k] for k in group]
        pts = np.array([p for it in ws for p in (it[1], it[2])])
        s = (pts - a) @ t
        n = np.array([-t[1], t[0]])
        lens = np.array([np.linalg.norm(it[2] - it[1]) for it in ws])
        off = np.average([(it[1] - a) @ n for it in ws], weights=lens)
        start, end = a + t * s.min() + n * off, a + t * s.max() + n * off
        spans = sorted(((it[1] - a) @ t, (it[2] - a) @ t) for it in ws)
        gaps, cur = [], spans[0][1]
        for s0, s1 in spans[1:]:
            if s0 > cur:
                gaps.append([float(cur - s.min()), float(s0 - s.min())])
            cur = max(cur, s1)
        base = min(it[0].geometry["base_z"] for it in ws)
        height = float(np.average([it[0].geometry["height"] for it in ws], weights=lens))
        thick = float(np.average([it[0].geometry["thickness"] for it in ws], weights=lens))
        measured = [it[0] for it in ws if (it[0].properties or {}).get("thickness_source") == "measured"]
        first = ws[0][0]
        el = Element(
            id=new_id("WALL"), category="wall", level_id=first.level_id,
            geometry={"kind": "wall", "start": start.tolist(), "end": end.tolist(), "thickness": thick,
                      "base_z": float(base), "height": height, "top_profile": None, "curve": None},
            confidence=float(np.average([it[0].confidence for it in ws], weights=lens)),
            classification_confidence=0.85, status="detected" if measured else "uncertain",
            name="Site wall", material=first.material,
            properties={**(first.properties or {}), "site_wall": True, "IsExternal": True,
                        "merged_fragments": len(ws), "inferred_gaps_m": [[round(x, 2) for x in g] for g in gaps],
                        "inferred_length_m": round(float(sum(g[1] - g[0] for g in gaps)), 2),
                        "length": round(float(s.max() - s.min()), 3),
                        "thickness_source": "measured" if measured else "estimated"},
            source={"point_count": int(sum((it[0].source or {}).get("point_count", 0) for it in ws)),
                    "method": "collinear site-wall fragments merged across occlusion gaps"}, lod=300)
        out.append(el)
    return out


LAWN, BARE, PAVED = 1, 2, 3
COVER_NAMES = {LAWN: "Lawn", BARE: "Ground", PAVED: "Paving"}


def ground_cells(store: PointStore, dtm: dict, cell: float = 0.25, voxel: float = 0.02,
                 band: float = 0.15) -> dict:
    """Fine ground statistics per ``cell`` (streams every leaf once at ``voxel``).

    Points within ``band`` of the DTM are ground candidates.  Per cell: count, mean height,
    micro-roughness (std of the height residual to the DTM surface, slope removed), mean
    colour and intensity.  Roughness separates paved surfaces (mm-level) from grass and
    soil (cm-level) independently of colour; colour then separates lawn from bare ground.
    """
    H, W = dtm["shape"]
    c0 = dtm["cell"]
    ox, oy = dtm["origin"]
    f = int(round(c0 / cell))
    cell = c0 / f
    Hf, Wf = H * f, W * f
    zd = np.asarray(dtm["z"], float)
    acc = {k: np.zeros(Hf * Wf) for k in ("n", "r1", "r2", "r", "g", "b", "i")}
    vox = voxel
    for leaf in store.leaves:
        try:
            pts, _ = store.read_lod(vox, leaf["key"])
        except FileNotFoundError:
            continue
        if len(pts) == 0:
            continue
        x, y, z = pts["x"].astype(float), pts["y"].astype(float), pts["z"].astype(float)
        fr = (y - oy) / c0 - 0.5
        fc = (x - ox) / c0 - 0.5
        zb = ndimage.map_coordinates(zd, [np.clip(fr, 0, H - 1), np.clip(fc, 0, W - 1)], order=1, mode="nearest")
        res = z - zb
        m = (res > -0.1) & (res < band)
        if not m.any():
            continue
        ix = np.clip(((x[m] - ox) / cell).astype(np.int64), 0, Wf - 1)
        iy = np.clip(((y[m] - oy) / cell).astype(np.int64), 0, Hf - 1)
        lin = iy * Wf + ix
        rr = res[m]
        sparse_add(acc["n"], lin)
        sparse_add(acc["r1"], lin, rr)
        sparse_add(acc["r2"], lin, rr * rr)
        for k in ("r", "g", "b", "i"):
            sparse_add(acc[k], lin, pts[k][m].astype(float))
    n = np.maximum(acc["n"], 1)
    mean = acc["r1"] / n
    std = np.sqrt(np.maximum(acc["r2"] / n - mean ** 2, 0))
    up = np.kron(zd, np.ones((f, f)))
    out = {"cell": cell, "origin": (ox, oy), "shape": (Hf, Wf), "n": acc["n"].reshape(Hf, Wf),
           # grass tops raise the mean: the surface is the mean minus half the spread
           "z": (up + (mean - 0.5 * std).reshape(Hf, Wf)),
           "rough": std.reshape(Hf, Wf),
           "rgb": np.stack([(acc[k] / n).reshape(Hf, Wf) for k in "rgb"], axis=-1),
           "i": (acc["i"] / n).reshape(Hf, Wf)}
    return out


def _cover_features(g: dict, seen: np.ndarray) -> np.ndarray:
    rgb = g["rgb"][seen]
    s = rgb.sum(axis=1) + 1e-6
    mx = rgb.max(axis=1)
    inten = g["i"][seen]
    imax = max(float(np.percentile(inten, 99)), 1.0)
    return np.column_stack([np.log(g["rough"][seen] + 1e-3),          # micro-roughness
                            s / 765.0,                                  # brightness
                            (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / s,  # excess green
                            (mx - rgb.min(axis=1)) / np.maximum(mx, 1),  # saturation
                            np.clip(inten / imax, 0, 1.5)])              # return intensity


def classify_cover(g: dict, min_pts: int = 4, smooth_m: float = 1.0, contrast_m: float = 6.0,
                   exg_lawn: float = 0.08, bright_contrast: float = 0.04, sat_paved: float = 0.25,
                   rough_paved: float = 0.007) -> np.ndarray:
    """Land cover per cell: LAWN / BARE / PAVED (0 = unobserved).

    * lawn: excess-green vegetation index above ``exg_lawn``
    * paved: built surfaces are brighter and less saturated than the ground around them
      (local contrast over ``contrast_m`` - robust to shade and uneven lighting across a
      site) or mm-smooth (fine-scale roughness) without vegetation
    * everything else is bare ground / planting
    Labels are majority-smoothed over ``smooth_m``; paved areas are then gap-closed so
    paths broken by shadows or leaf litter stay continuous.
    """
    n = g["n"]
    seen = n >= min_pts
    lab = np.zeros(n.shape, np.uint8)
    if seen.sum() < 50:
        return lab
    rgb = g["rgb"]
    s = rgb.sum(axis=-1) + 1e-6
    bright = s / 765.0
    has_colour = float(np.median(bright[seen])) > 0.02
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
    mx = rgb.max(axis=-1)
    sat = (mx - rgb.min(axis=-1)) / np.maximum(mx, 1)
    w = seen.astype(float)
    k = max(int(round(contrast_m / g["cell"])), 1) | 1
    local = ndimage.uniform_filter(bright * w, k) / np.maximum(ndimage.uniform_filter(w, k), 1e-6)
    rough = g["rough"]
    lab[seen] = BARE
    if has_colour:
        lab[seen & (exg > exg_lawn)] = LAWN
        paved = seen & (exg < 0.04) & (sat < sat_paved) & ((bright - local) > bright_contrast)
        paved |= seen & (rough < rough_paved) & (exg < 0.06) & (bright > np.percentile(bright[seen], 35))
    else:
        paved = seen & (rough < rough_paved)
    lab[paved] = PAVED
    ks = max(int(round(smooth_m / g["cell"])), 1) | 1
    votes = np.stack([ndimage.uniform_filter((lab == c).astype(float), size=ks) for c in (LAWN, BARE, PAVED)])
    res = (np.argmax(votes, axis=0) + 1).astype(np.uint8)
    res[votes.max(axis=0) <= 0] = 0
    res[~seen & (votes.max(axis=0) < 0.3)] = 0
    # continuity of paths: close paved gaps up to ~1 m, drop specks narrower than 0.5 m
    it = max(int(round(0.5 / g["cell"])), 1)
    pv = ndimage.binary_closing(res == PAVED, iterations=it * 2)
    pv = ndimage.binary_opening(pv, iterations=max(it // 2, 1))
    res[pv & (res != LAWN)] = PAVED
    res[(res == PAVED) & ~pv] = BARE
    return res


def detect_water(g: dict, site: Polygon, footprints: list[Polygon], cover: np.ndarray, occupancy=None,
                 min_area: float = 6.0, rim_observed: float = 0.7, solidity: float = 0.8) -> list[Polygon]:
    """Water bodies (pools, ponds): water returns nothing to a laser scanner, so a pool is a
    compact void inside the observed site whose rim is observed ground (coping, paving)."""
    from shapely import contains_xy

    cell, (ox, oy) = g["cell"], g["origin"]
    H, W = g["n"].shape
    seen = g["n"] > 0
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = ox + (xx + 0.5) * cell, oy + (yy + 0.5) * cell
    in_site = contains_xy(site.buffer(-1.0), cx, cy)
    if footprints:
        in_site &= ~contains_xy(unary_union(footprints).buffer(0.5), cx, cy)
    empty = ~seen
    if occupancy is not None:
        # water has no returns at any height; occlusion shadows still have canopy / objects above
        occ, (qx, qy), qc = occupancy
        e = ndimage.uniform_filter((occ == 0).astype(float), size=max(int(round(cell / qc)), 1))
        qi = np.clip(((cy - qy) / qc).astype(np.int64), 0, occ.shape[0] - 1)
        qj = np.clip(((cx - qx) / qc).astype(np.int64), 0, occ.shape[1] - 1)
        empty &= e[qi, qj] > 0.8
    raw = empty & in_site
    # unobserved areas touch each other through narrow strips (shadows behind objects):
    # a 1 m opening separates them, a constrained regrowth restores each body's shape
    core = ndimage.binary_opening(raw, iterations=max(int(round(1.0 / cell)), 1))
    void = core.copy()
    for _ in range(max(int(round(1.0 / cell)), 1) + 1):
        void = ndimage.binary_dilation(void) & raw
    lab, nlab = ndimage.label(core)
    lab = np.where(void, ndimage.grey_dilation(lab, size=(2 * int(round(1.0 / cell)) + 3,) * 2), 0) * void
    lab = np.where(void & (lab == 0), 0, lab)
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        comp = lab[sl] == k
        area = comp.sum() * cell * cell
        if area < min_area:
            continue
        full = np.zeros_like(void)
        full[sl] = comp
        # enclosed: the void must not run out to the edge of the site (that is unscanned land)
        ring = ndimage.binary_dilation(full, iterations=2) & ~full
        if ring.sum() == 0 or (~in_site[ring]).mean() > 1 - rim_observed:
            continue
        polys = _mask_polygons(full, cell, (ox, oy), min_area, smooth=0.25, simplify=0.05)
        for p in polys:
            if p.area / max(p.convex_hull.area, 1e-6) < solidity:
                continue
            if occupancy is not None:
                p = _refine_void(p, occupancy) or p
            out.append(p)
    return out


def _mask_polygons(mask: np.ndarray, cell: float, origin, min_area: float, smooth: float = 0.4,
                   simplify: float = 0.08) -> list[Polygon]:
    ox, oy = origin
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    hier = hier[0]
    polys = []
    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or len(c) < 3:
            continue
        def ring(cc):
            return [(ox + (x + 0.5) * cell, oy + (y + 0.5) * cell) for x, y in cc[:, 0, :]]
        holes = [ring(cnts[j]) for j in range(len(cnts)) if hier[j][3] == i and len(cnts[j]) >= 3]
        p = Polygon(ring(c), [h for h in holes if len(h) >= 3]).buffer(cell / 2, join_style=2)
        p = p.buffer(smooth, join_style=1).buffer(-2 * smooth, join_style=1).buffer(smooth, join_style=1)
        p = p.simplify(simplify)
        for q in getattr(p, "geoms", [p]):
            if hasattr(q, "exterior") and q.area >= min_area:
                polys.append(q)
    return polys


def _refine_void(p: Polygon, occupancy, pad: float = 1.5, rect_fit: float = 0.8) -> Polygon | None:
    """Outline of a water body on the fine occupancy grid; rectangular bodies (pools) become
    exact rotated rectangles."""
    occ, (qx, qy), qc = occupancy
    x0, y0, x1, y1 = p.buffer(pad).bounds
    j0, j1 = max(int((x0 - qx) / qc), 0), min(int((x1 - qx) / qc) + 1, occ.shape[1])
    i0, i1 = max(int((y0 - qy) / qc), 0), min(int((y1 - qy) / qc) + 1, occ.shape[0])
    if j1 <= j0 or i1 <= i0:
        return None
    m = occ[i0:i1, j0:j1] == 0
    m = ndimage.binary_opening(ndimage.binary_closing(m, iterations=2), iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    # the component overlapping the coarse detection
    cx, cy = p.representative_point().coords[0]
    ci, cj = int((cy - qy) / qc) - i0, int((cx - qx) / qc) - j0
    k = lab[np.clip(ci, 0, m.shape[0] - 1), np.clip(cj, 0, m.shape[1] - 1)]
    if k == 0:
        k = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    polys = _mask_polygons(lab == k, qc, (qx + j0 * qc, qy + i0 * qc), 1.0, smooth=0.15, simplify=0.03)
    if not polys:
        return None
    q = max(polys, key=lambda a: a.area)
    if q.area < 0.5 * p.area or q.area > 4 * p.area:
        return None
    r = q.minimum_rotated_rectangle
    if q.area / max(r.area, 1e-6) >= rect_fit:
        return r
    return q


def landcover_elements(g: dict, cover: np.ndarray, site: Polygon, footprints: list[Polygon],
                       spacing: float = 0.5, min_paved: float = 2.0, occupancy=None) -> list[Element]:
    """Terrain TINs per land cover (lawn / ground) and paving slabs, all on one height field."""
    cell, origin = g["cell"], g["origin"]
    holes = unary_union([f.buffer(0) for f in footprints]) if footprints else Polygon()
    zg = g["z"]
    els = []
    # paving first: its outline is subtracted from the lawn so covers never overlap
    k = max(int(round(0.5 / cell)), 1)
    paved = cover == PAVED
    pav_polys = [p.intersection(site).difference(holes).buffer(0) for p in
                 _mask_polygons(paved, cell, origin, min_paved)]
    pav_polys = [q for p in pav_polys for q in getattr(p, "geoms", [p]) if hasattr(q, "exterior") and q.area >= min_paved]
    for p in pav_polys:
        inside = _cells_in(p, cell, origin, zg.shape)
        zz = zg[inside] if inside.any() else np.array([float(np.median(zg))])
        rgb = np.median(g["rgb"][inside], axis=0) if inside.any() else None
        rough = float(np.median(g["rough"][inside])) if inside.any() else None
        els.append(Element(
            id=new_id("PAVE"), category="paving", level_id=None,
            geometry={"kind": "polygon", "outline": [list(map(float, c)) for c in p.exterior.coords[:-1]],
                      "z": float(np.median(zz)) + 0.02, "thickness": 0.05},
            confidence=float(np.clip(0.5 + 0.4 * min(p.area / 20, 1), 0, 0.9)), classification_confidence=0.75,
            status="uncertain" if p.area < 6 else "detected", name="Paving", material="Paving",
            properties={"site": True, "area": round(float(p.area), 2), "z_spread_m": round(float(np.ptp(zz)), 3),
                        "micro_roughness_mm": round(rough * 1000, 2) if rough is not None else None,
                        "thickness_source": "assumed", "classified_by": "surface micro-roughness + colour",
                        **({"colour_rgb": [int(v) for v in rgb]} if rgb is not None and rgb.sum() > 30 else {})},
            source={"method": "smooth ground surfaces (fine-scale roughness) segmented and outline-smoothed"},
            lod=300))
    paved_u = unary_union(pav_polys) if pav_polys else Polygon()
    lawn = ndimage.binary_closing(ndimage.binary_opening(cover == LAWN, iterations=k), iterations=k)
    lawn_u = unary_union(_mask_polygons(lawn, cell, origin, 4.0)) if lawn.any() else Polygon()
    water = detect_water(g, site, footprints, cover, occupancy) if occupancy is not None else []
    for wp in water:
        rim = wp.buffer(0.6).difference(wp)
        rim_cells = _cells_in(rim, cell, origin, zg.shape) & (g["n"] >= 4)
        zr = float(np.median(zg[rim_cells])) if rim_cells.any() else float(np.median(zg))
        els.append(Element(
            id=new_id("WATER"), category="water", level_id=None,
            geometry={"kind": "polygon", "outline": [list(map(float, c)) for c in wp.exterior.coords[:-1]],
                      "z": zr - 0.10, "thickness": 0.05},
            confidence=0.6, classification_confidence=0.6, status="uncertain", name="Pool water",
            properties={"site": True, "area": round(float(wp.area), 2), "rim_z": round(zr, 3),
                        "colour_rgb": [70, 140, 200], "water_level_source": "assumed 0.10 m below rim",
                        "depth_source": "not observable (no laser returns from water)"},
            source={"method": "compact void with observed rim (laser returns absent on water)"}, lod=200))
    water_u = unary_union(water) if water else Polygon()
    surface = site.difference(holes).difference(water_u).buffer(0)
    lawn_s = lawn_u.intersection(surface).difference(paved_u).buffer(0)
    ground_s = surface.difference(lawn_s).buffer(0)
    for name, geom, cov in (("Lawn", lawn_s, LAWN), ("Ground", ground_s, BARE)):
        if geom.is_empty or geom.area < 1:
            continue
        V, F = constrained_tin(geom, zg, cell, origin, spacing=spacing)
        if not len(F):
            continue
        sel = (cover == cov) & (g["n"] >= 4)
        rgb = np.median(g["rgb"][sel], axis=0) if sel.any() else None
        els.append(Element(
            id=new_id("TERRAIN"), category="terrain", level_id=None,
            geometry={"kind": "mesh", "vertices": V.round(4).tolist(), "faces": F.tolist()},
            confidence=0.85, classification_confidence=0.8, name=name,
            properties={"site": True, "land_cover": name.lower(), "grid_m": spacing, "triangles": int(len(F)),
                        "area_m2": round(float(geom.area), 1), "z_min": float(V[:, 2].min()),
                        "z_max": float(V[:, 2].max()),
                        **({"colour_rgb": [int(v) for v in rgb]} if rgb is not None and rgb.sum() > 30 else {})},
            source={"method": "fine ground height field (2 cm points, grass-corrected) -> constrained TIN "
                              "per land cover; building footprints are exact holes"}, lod=300))
    return els


def _cells_in(poly: Polygon, cell: float, origin, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    ox, oy = origin
    for q in getattr(poly, "geoms", [poly]):
        pts = np.asarray(q.exterior.coords)
        cv2.fillPoly(m, [np.round((pts - [ox, oy]) / cell - 0.5).astype(np.int32)], 1)
    return m.astype(bool)


def fill_heights(g: dict, site_mask: np.ndarray, min_pts: int = 4) -> np.ndarray:
    """Observed fine heights; unobserved cells inside the site are linearly interpolated
    (nearest outside the convex hull of observations), then lightly median-smoothed."""
    z = g["z"].copy()
    seen = g["n"] >= min_pts
    if seen.any() and (~seen).any():
        idx = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        near = z[idx[0], idx[1]]
        z = np.where(seen, z, near)
        try:
            from scipy.interpolate import griddata
            sr, sc = np.nonzero(seen)
            stride = max(1, int(np.sqrt(len(sr) / 80000)))
            keep = (sr % stride == 0) & (sc % stride == 0)
            ur, uc = np.nonzero(~seen & site_mask)
            if len(ur):
                lin = griddata(np.column_stack((sr[keep], sc[keep])), g["z"][sr[keep], sc[keep]],
                               np.column_stack((ur, uc)), method="linear")
                z[ur, uc] = np.where(np.isfinite(lin), lin, near[ur, uc])
        except Exception:  # noqa: BLE001 - nearest heights remain valid
            pass
    return ndimage.median_filter(z, size=3)


def reconstruct_site(store: PointStore, footprints: list[Polygon], straight_walls: list[dict] | None = None) -> list[Element]:
    dtm = load_dtm(store.root / "dtm.npz")
    observed, _rgb = _observed_ground(store, dtm)
    obs = ndimage.binary_fill_holes(ndimage.binary_dilation(observed > 0, iterations=2))
    site = site_outline(obs, dtm["cell"], dtm["origin"])
    if site is None:
        return []
    g = ground_cells(store, dtm)
    f = int(round(dtm["cell"] / g["cell"]))
    # only cells whose DTM is classified ground: elsewhere the hole-filled DTM can sit on
    # roofs or canopy and "ground" points there are not terrain
    g["n"] = np.where(np.kron(observed > 0, np.ones((f, f), bool)), g["n"], 0)
    g["z"] = fill_heights(g, np.kron(obs, np.ones((f, f), bool)))
    cover = classify_cover(g)
    occupancy = None
    sr = store.root.parent / "scene_rasters.npz"
    if sr.exists():
        d = np.load(sr)
        occupancy = (d["occ"], tuple(np.asarray(d["origin"], float)), float(d["cell"]))
    els = landcover_elements(g, cover, site, footprints, occupancy=occupancy)
    try:
        els += segment_trees(store, dtm, footprints)
    except Exception as exc:  # noqa: BLE001 - trees are optional; the failure is recorded
        els.append(Element(id=new_id("NOTE"), category="unclassified", level_id=None, geometry={"kind": "none"},
                           status="rejected", name="tree segmentation failed",
                           properties={"error": f"{type(exc).__name__}: {exc}"[:300]}))
    # site-wide arc search (curved_site_walls) is not enabled: on vegetated sites the wall
    # evidence raster yields arcs on foliage / trunk edges; curved walls are reconstructed
    # per region instead (reconstruct.curved.detect_curved_walls)
    return els


def classify_site_wall_gaps(walls: list[Element], store: PointStore, voxel: float = 0.02, cell: float = 0.02,
                            min_gap: float = 0.8, open_frac: float = 0.03, solid_frac: float = 0.6):
    """Gaps of merged site walls: open entrance, gate, or (occluded) wall.

    In the wall plane across the gap (2 cm cells, 0.2 m up to gate height):
    * entrance: (almost) no returns
    * gate: see-through slots between members (bars, mesh), or a thin planar leaf
      (depth spread < 30 mm) spanning the gap of a thick masonry wall line with partial cover
    * otherwise wall (occluded by vegetation, or just undetected)  Entrances split the wall; gates
    become IfcDoor GATE elements filling an opening of the wall.  Returns (walls, gates)."""
    out_walls, gates = [], []
    for w in walls:
        g = w.geometry
        gaps = (w.properties or {}).get("inferred_gaps_m") or []
        if not gaps:
            out_walls.append(w)
            continue
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = float(np.linalg.norm(b - a))
        t = (b - a) / max(L, 1e-9)
        n = np.array([-t[1], t[0]])
        base, top = float(g["base_z"]), float(g["base_z"]) + min(float(g["height"]), 2.4)
        kinds = []
        for g0, g1 in gaps:
            if g1 - g0 < min_gap:
                kinds.append(("wall", g0, g1, 1.0, None))
                continue
            p0, p1 = a + t * g0, a + t * g1
            lo = np.minimum(p0, p1) - 0.4
            hi = np.maximum(p0, p1) + 0.4
            pts = []
            for leaf in store.leaves_in_box(np.r_[lo, base - 0.5], np.r_[hi, top + 0.5]):
                try:
                    P, _ = store.read_lod(voxel, leaf["key"])
                except FileNotFoundError:
                    continue
                xyz = np.column_stack((P["x"], P["y"], P["z"])).astype(float)
                rel = xyz[:, :2] - a
                s, d = rel @ t, rel @ n
                m = (s > g0) & (s < g1) & (np.abs(d) < g["thickness"] / 2 + 0.1) & \
                    (xyz[:, 2] > base + 0.2) & (xyz[:, 2] < top)
                if m.any():
                    pts.append(np.column_stack((s[m], xyz[m, 2], d[m])))
            P2 = np.vstack(pts) if pts else np.zeros((0, 3))
            ns = max(int((g1 - g0) / cell), 1)
            nz = max(int((top - base - 0.2) / cell), 1)
            occ = np.zeros((nz, ns), bool)
            if len(P2):
                occ[np.clip(((P2[:, 1] - base - 0.2) / cell).astype(int), 0, nz - 1),
                    np.clip(((P2[:, 0] - g0) / cell).astype(int), 0, ns - 1)] = True
            frac = float(occ.mean())
            gate_h = float(np.percentile(P2[:, 1], 98) - base) if len(P2) >= 20 else None
            col = occ.mean(axis=0)
            slots = float((col < 0.25).mean())
            bars = float((col > 0.6).mean())
            spread = float(np.percentile(P2[:, 2], 95) - np.percentile(P2[:, 2], 5)) if len(P2) >= 20 else 1.0
            thin_leaf = spread < 0.03 and g["thickness"] >= 0.1 and frac < 0.65
            see_through = slots >= 0.15 and bars >= 0.1
            if frac < open_frac:
                kind = "entrance"
            elif see_through or thin_leaf:
                kind = "gate"
            else:
                kind = "wall"
            kinds.append((kind, g0, g1, frac, gate_h))
        cuts = [(g0, g1) for k, g0, g1, _, _ in kinds if k == "entrance"]
        # split at entrances
        pieces, cur = [], 0.0
        for g0, g1 in sorted(cuts):
            pieces.append((cur, g0))
            cur = g1
        pieces.append((cur, L))
        made = []
        for s0, s1 in pieces:
            if s1 - s0 < 0.2:
                continue
            fields = set(Element.__dataclass_fields__)
            el = Element(**{k: v for k, v in {**w.to_dict(), "id": new_id("WALL") if len(pieces) > 1 else w.id}.items()
                            if k in fields})
            el.geometry = {**g, "start": (a + t * s0).tolist(), "end": (a + t * s1).tolist()}
            el.properties = {**(w.properties or {}), "length": round(s1 - s0, 3),
                             "inferred_gaps_m": [[round(x - s0, 2), round(y - s0, 2)] for _, x, y, _, _ in kinds
                                                 if s0 <= x and y <= s1],
                             "gap_classification": [{"kind": k, "from_m": round(x, 2), "to_m": round(y, 2),
                                                     "occupancy": round(f, 3)} for k, x, y, f, _ in kinds]}
            el.relations = dict(w.relations or {})
            made.append((el, s0, s1))
        for el, s0, s1 in made:
            for k, g0, g1, frac, gh in kinds:
                if k != "gate" or not (s0 <= g0 and g1 <= s1):
                    continue
                height = float(np.clip(gh if gh else 1.8, 1.0, el.geometry["height"]))
                ge = Element(
                    id=new_id("DOOR"), category="door", level_id=el.level_id,
                    geometry={"kind": "opening", "host": el.id, "offset": g0 - s0, "width": g1 - g0, "sill": 0.0,
                              "height": height, "base_z": el.geometry["base_z"], "leaves": 2 if g1 - g0 > 1.8 else 1},
                    confidence=0.6, classification_confidence=0.6, status="uncertain", name="Gate",
                    properties={"opening_kind": "gate", "site": True, "occupancy": round(frac, 3),
                                "height_source": "scan (top of gate members)" if gh else "assumed"},
                    relations={"host": el.id}, source={"method": "sparse members in a site-wall gap"}, lod=300)
                el.relations.setdefault("openings", []).append(ge.id)
                gates.append(ge)
            out_walls.append(el)
    return out_walls, gates


def curved_site_walls(store: PointStore, dtm: dict, straight: list[dict], footprints: list[Polygon],
                      min_px: int = 80, min_len: float = 3.0) -> list[Element]:
    """Curved free-standing walls anywhere on the site (outside the building regions).

    Wall evidence (vertical points 0.3-2.6 m above ground, scene raster) not explained by
    reconstructed straight walls or buildings is split into connected components; each is
    tested against a circular arc on the raster, then refined on the 2 cm scan points."""
    from .curved import _arc_span, _line_rms, arc_wall, fit_arc
    sr = store.root.parent / "scene_rasters.npz"
    if not sr.exists():
        return []
    d = np.load(sr)
    wall = d["wall"] > 3
    qx, qy = (float(v) for v in d["origin"])
    qc = float(d["cell"])
    H, W = wall.shape
    explained = np.zeros_like(wall, np.uint8)
    for g in straight:
        g = g.get("geometry", g)
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        t = (b - a) / L
        n = np.array([-t[1], t[0]]) * (g["thickness"] / 2 + 0.2)
        e = t * 0.2
        poly = np.array([a - e + n, b + e + n, b + e - n, a - e - n])
        cv2.fillPoly(explained, [np.round((poly - [qx, qy]) / qc).astype(np.int32)], 1)
    # building footprints are NOT removed: a curved wall can lie on a footprint edge
    # wall evidence explained by long straight walls is removed (they are not arcs); short
    # straight pieces may be chords of a curve and stay in the evidence
    long_expl = np.zeros_like(wall, np.uint8)
    for g in straight:
        g = g.get("geometry", g)
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = np.linalg.norm(b - a)
        if L < 4.0:
            continue
        t = (b - a) / L
        n = np.array([-t[1], t[0]]) * (g["thickness"] / 2 + 0.15)
        poly = np.array([a + n, b + n, b - n, a - n])
        cv2.fillPoly(long_expl, [np.round((poly - [qx, qy]) / qc).astype(np.int32)], 1)
    out = []
    ys, xs = np.nonzero(wall & (long_expl == 0))
    xy_all = np.column_stack((qx + (xs + 0.5) * qc, qy + (ys + 0.5) * qc))
    from .curved import ransac_arcs
    for arc in ransac_arcs(xy_all, tol=max(qc, 0.1)):
        c, r, a0, a1, cover, rms = arc["center"], arc["radius"], arc["a0"], arc["a1"], arc["cover"], arc["rms"]
        ang = np.linspace(a0, a1, 50)
        xy = np.column_stack((c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)))
        X, Y = xy[:, 0], xy[:, 1]
        # fine points around the arc (2 cm), ground-relative band
        lo = np.array([X.min() - 0.6, Y.min() - 0.6])
        hi = np.array([X.max() + 0.6, Y.max() + 0.6])
        zg = float(np.median(dtm_height_xy(dtm, xy)))
        pts = []
        for leaf in store.leaves_in_box(np.r_[lo, zg - 1.0], np.r_[hi, zg + 6.0]):
            try:
                P, _ = store.read_lod(0.02, leaf["key"])
            except FileNotFoundError:
                continue
            xyz = np.column_stack((P["x"], P["y"], P["z"])).astype(float)
            m = (xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0]) & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1])
            if m.any():
                pts.append(xyz[m])
        if not pts:
            continue
        F = np.vstack(pts)
        w = arc_wall(F, c, r, a0, a1, zg, 0.15)
        if w is None:
            continue
        cvd = w.curve
        # straight pieces lying along this arc (short chords of the curve) are superseded
        sup = []
        cc = np.asarray(cvd["center"])
        for sw in straight:
            if "id" not in sw:
                continue
            gg = sw["geometry"]
            pts3 = [np.asarray(gg["start"]), np.asarray(gg["end"]), (np.asarray(gg["start"]) + np.asarray(gg["end"])) / 2]
            dist = [abs(np.linalg.norm(p_ - cc) - cvd["radius"]) for p_ in pts3]
            ang = [np.mod(np.arctan2(p_[1] - cc[1], p_[0] - cc[0]) - cvd["a0"], 2 * np.pi) for p_ in pts3]
            if max(dist) < w.thickness / 2 + gg["thickness"] / 2 + 0.25 and \
                    all(a_ <= cvd["a1"] - cvd["a0"] + 0.5 / cvd["radius"] for a_ in ang):
                sup.append(sw["id"])
        out.append(Element(
            id=new_id("WALL"), category="wall", level_id=None,
            geometry={"kind": "wall", "start": [float(v) for v in w.start], "end": [float(v) for v in w.end],
                      "thickness": float(w.thickness), "base_z": zg, "height": float(w.z1 - zg),
                      "top_profile": None, "curve": cvd},
            confidence=float(np.clip(0.55 + 0.3 * cover, 0, 0.9)), classification_confidence=0.75,
            status="detected" if w.measured_thickness else "uncertain", name="Curved site wall",
            material="Generic wall",
            properties={"site_wall": True, "IsExternal": True, "curved": True, **w.arc_stats,
                        "arc_cover": round(cover, 3), "raster_arc_rms_m": round(rms, 3),
                        "length": round(float(cvd["radius"] * (cvd["a1"] - cvd["a0"])), 3),
                        "thickness_source": "measured" if w.measured_thickness else "estimated",
                        "observed_faces": [w.thickness / 2, -w.thickness / 2] if w.measured_thickness else None,
                        "supersedes": sup},
            source={"point_count": int(w.npts), "method": "site wall evidence -> robust circular-arc fit"}, lod=300))
    return out


def dtm_height_xy(dtm: dict, xy: np.ndarray) -> np.ndarray:
    from ..processing.features import dtm_height
    return dtm_height(dtm, xy)


def segment_trees(store: PointStore, dtm: dict, footprints: list[Polygon], cell: float = 0.5,
                  min_height: float = 2.5, min_sep: float = 2.0, voxel: float = 0.05) -> list[Element]:
    """Individual trees from vegetation points: canopy height model (CHM) -> tree tops as
    local maxima -> marker-controlled watershed -> one crown per tree.

    Per tree (all measured): top position and height above ground, crown area / equivalent
    diameter, crown base (5th percentile height of the crown's vegetation points).  Trunk
    diameter is not observable under the canopy at this resolution and is not invented: the
    exported trunk uses a nominal 0.25 m marked as assumed."""
    from ..processing.features import read_features
    from ..processing.scene import VEGETATION
    H, W = dtm["shape"]
    ox, oy = dtm["origin"]
    f = max(int(round(dtm["cell"] / cell)), 1)
    cell = dtm["cell"] / f
    Hc, Wc = H * f, W * f
    chm = np.zeros(Hc * Wc, np.float32)
    zlow = np.full(Hc * Wc, np.inf, np.float32)
    zmax = np.full(Hc * Wc, -np.inf, np.float32)
    cnt = np.zeros(Hc * Wc, np.int64)
    for leaf in store.leaves:
        cp = store.root / "classes" / str(int(round(voxel * 1000))) / f"{leaf['key']}.npy"
        if not cp.exists():
            continue
        cls = np.load(cp)
        m = cls == VEGETATION
        if not m.any():
            continue
        pts, _ = store.read_lod(voxel, leaf["key"])
        feat = read_features(store, voxel, leaf["key"])
        hag = feat["hag"][m]
        x, y, z = pts["x"][m], pts["y"][m], pts["z"][m]
        ix = np.clip(((x - ox) / cell).astype(np.int64), 0, Wc - 1)
        iy = np.clip(((y - oy) / cell).astype(np.int64), 0, Hc - 1)
        lin = iy * Wc + ix
        np.maximum.at(chm, lin, hag.astype(np.float32))
        np.maximum.at(zmax, lin, z.astype(np.float32))
        np.minimum.at(zlow, lin, z.astype(np.float32))
        sparse_add(cnt, lin)
    chm = chm.reshape(Hc, Wc)
    canopy = chm >= min_height
    if footprints:
        bm = np.zeros((Hc, Wc), np.uint8)
        for fp in footprints:
            pts = np.asarray(fp.exterior.coords)
            cv2.fillPoly(bm, [np.round((pts - [ox, oy]) / cell - 0.5).astype(np.int32)], 1)
        canopy &= bm == 0          # roofs are not canopy
    if not canopy.any():
        return []
    sm = ndimage.gaussian_filter(np.where(canopy, chm, 0), 1.0)
    k = max(int(round(min_sep / cell)), 1) * 2 + 1
    peaks = (sm == ndimage.maximum_filter(sm, size=k)) & canopy & (sm >= min_height)
    markers, n = ndimage.label(peaks)
    if n == 0:
        return []
    from skimage.segmentation import watershed
    crowns = watershed(-sm, markers, mask=canopy)
    out = []
    zlow, zmax, cnt = zlow.reshape(Hc, Wc), zmax.reshape(Hc, Wc), cnt.reshape(Hc, Wc)
    for t, sl in enumerate(ndimage.find_objects(crowns), start=1):
        if sl is None:
            continue
        reg = crowns[sl] == t
        area = reg.sum() * cell * cell
        if area < 1.0:
            continue
        sub = chm[sl]
        h = float(sub[reg].max())
        ry, rx = np.unravel_index(np.argmax(np.where(reg, sub, -1)), reg.shape)
        px, py = ox + (sl[1].start + rx + 0.5) * cell, oy + (sl[0].start + ry + 0.5) * cell
        ground = float(dtm_height_xy(dtm, np.array([[px, py]]))[0])
        lows = zlow[sl][reg]
        lows = lows[np.isfinite(lows)]
        crown_base = float(np.clip(np.percentile(lows, 5) - ground, 0.3, h - 0.5)) if len(lows) else h / 3
        diam = float(2 * np.sqrt(area / np.pi))
        out.append(Element(
            id=new_id("TREE"), category="vegetation", level_id=None,
            geometry={"kind": "tree", "position": [px, py], "base_z": ground, "height": h,
                      "crown_diameter": diam, "crown_base": crown_base, "trunk_diameter": 0.25},
            confidence=float(np.clip(0.5 + 0.08 * min(h, 5), 0.5, 0.9)), classification_confidence=0.7,
            status="detected", name="Tree", material="Vegetation",
            properties={"site": True, "subtype": "tree", "height_m": round(h, 2), "crown_diameter_m": round(diam, 2),
                        "crown_area_m2": round(area, 2), "crown_base_m": round(crown_base, 2),
                        "trunk_diameter_source": "assumed (not observable under canopy)",
                        "vegetation_points": int(cnt[sl][reg].sum())},
            source={"method": "CHM local maxima + marker watershed on vegetation-class points"}, lod=200))
    return out


def reconstruct_paving(store: PointStore, footprints: list[Polygon], road_mask: np.ndarray | None = None,
                       fit_planes: bool = True, plane_tol: float = 0.01) -> list[Element]:
    """Roads, drives, paths and paved yards only (no terrain, lawn, water or trees).

    ``road_mask`` (ground-cell grid of ``ground_cells``) comes from the learned road
    classifier (``segmentation.road``); without it the land-cover rule is used.  Paths keep
    their continuity: gaps up to ~1 m are closed and specks under 0.5 m dropped."""
    dtm = load_dtm(store.root / "dtm.npz")
    observed, _rgb = _observed_ground(store, dtm)
    obs = ndimage.binary_fill_holes(ndimage.binary_dilation(observed > 0, iterations=2))
    site = site_outline(obs, dtm["cell"], dtm["origin"])
    if site is None:
        return []
    g = ground_cells(store, dtm)
    f = int(round(dtm["cell"] / g["cell"]))
    g["n"] = np.where(np.kron(observed > 0, np.ones((f, f), bool)), g["n"], 0)
    g["z"] = fill_heights(g, np.kron(obs, np.ones((f, f), bool)))
    cover = classify_cover(g)
    learned = road_mask is not None and road_mask.shape == cover.shape
    if learned:
        it = max(int(round(0.5 / g["cell"])), 1)
        pv = ndimage.binary_closing(road_mask, iterations=it * 2)
        pv = ndimage.binary_opening(pv, iterations=max(it // 2, 1))
        cover = np.where(cover == PAVED, BARE, cover).astype(np.uint8)
        cover[pv & (g["n"] > 0) | pv & ndimage.binary_dilation(g["n"] > 0, iterations=2)] = PAVED
    els = [e for e in landcover_elements(g, cover, site, footprints) if e.category == "paving"]
    if fit_planes:
        from ..segmentation.road import ground_points
        X, _ = ground_points(store, dtm, band=(-0.1, 0.15))
        fit_paving_planes(els, X, max_rms=plane_tol)
    for e in els:
        e.name = "Road / paving"
        if learned:
            e.properties["classified_by"] = "learned road classifier (PTv3 road_site) on 5 cm ground points"
            e.source = {"method": "learned per-point road labels -> per-cell majority -> outline-smoothed"}
    return els


def fit_paving_planes(els: list[Element], xyz: np.ndarray, max_rms: float = 0.008, tile: float = 6.0,
                      min_pts: int = 60, max_slope_deg: float = 15.0) -> dict:
    """Road / paving slabs as measured planes instead of flat slabs at the median height.

    Per paving polygon the 5 cm ground points inside it are fitted with an IRLS plane
    (Huber, 8 mm); when one plane does not follow the surface (median |residual| over all
    points > ``max_rms``: crowned
    roads, ramps, changes of fall) the polygon is cut on a ``tile`` grid and each piece is
    fitted on its own.  Pieces without enough points keep the flat slab.  The slab top is
    the fitted surface (geometry ``plane_polygon``, like roof planes)."""
    from matplotlib.path import Path as MplPath
    from shapely.geometry import box

    from .roof_refine import _irls_plane
    stats = {"planes": 0, "split": 0, "flat_kept": 0}
    if not len(xyz):
        return stats
    order = np.argsort(xyz[:, 0])
    xs = xyz[order, 0]
    out = []

    def pts_in(poly):
        lo, hi = poly.bounds[:2], poly.bounds[2:]
        i, j = np.searchsorted(xs, lo[0]), np.searchsorted(xs, hi[0])
        P = xyz[order[i:j]]
        P = P[(P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])]
        if not len(P):
            return P
        return P[MplPath(np.asarray(poly.exterior.coords)).contains_points(P[:, :2])]

    def plane_el(src, poly, n, d, rms, npts, part=None):
        ring = np.asarray(poly.exterior.coords)[:-1]
        verts = [[float(x), float(y), float(-(n[0] * x + n[1] * y + d) / n[2])] for x, y in ring]
        props = {**src.properties, "area": round(float(poly.area), 2), "median_abs_dev_mm": round(rms * 1000, 2),
                 "slope_deg": round(float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), 2),
                 "surface": "fitted plane (IRLS) on 5 cm ground points"}
        if part is not None:
            props["part_of"] = src.id
        return Element(id=new_id("PAVE"), category="paving", level_id=None,
                       geometry={"kind": "plane_polygon", "vertices": verts, "normal": [float(v) for v in n],
                                 "d": float(d), "thickness": float(src.geometry.get("thickness", 0.05))},
                       confidence=src.confidence, classification_confidence=src.classification_confidence,
                       status=src.status, name=src.name, material=src.material, properties=props,
                       source={**(src.source or {}), "point_count": int(npts)}, lod=src.lod)

    def fit(poly):
        P = pts_in(poly)
        if len(P) < min_pts:
            return None
        n, d, _ = _irls_plane(P)
        if np.degrees(np.arccos(np.clip(n[2], -1, 1))) > max_slope_deg:
            return None
        # fit quality over all points (the IRLS rms only counts its inliers)
        return n, d, float(np.median(np.abs(P @ n + d))), len(P)

    def split(poly, parent, depth):
        """Quadtree: a piece whose plane does not follow the surface is quartered (down to
        ``tile`` / 2^2); pieces with too few points take their parent's plane."""
        r = fit(poly) or parent
        if r is None:
            return [None]
        x0, y0, x1, y1 = poly.bounds
        if r[2] <= max_rms or depth >= 3 or max(x1 - x0, y1 - y0) <= tile / 4 * 1.01:
            return [(poly, r)]
        if depth == 0 and max(x1 - x0, y1 - y0) > tile:
            cells = [box(gx, gy, gx + tile, gy + tile) for gx in np.arange(x0, x1, tile) for gy in np.arange(y0, y1, tile)]
        else:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            cells = [box(x0, y0, mx, my), box(mx, y0, x1, my), box(x0, my, mx, y1), box(mx, my, x1, y1)]
        res = []
        for c in cells:
            q = poly.intersection(c)
            for qq in getattr(q, "geoms", [q]):
                if qq.geom_type == "Polygon" and qq.area >= 0.25:
                    res += split(qq, r, depth + 1)
        return res or [(poly, r)]

    def merge(pieces):
        """Greedy: neighbouring pieces whose union is still one plane within ``max_rms``
        become one slab (fewer, larger editable slabs at the same accuracy)."""
        from shapely.ops import unary_union
        items = [(q, r) for q, r in pieces]
        changed = True
        while changed and len(items) > 1:
            changed = False
            items.sort(key=lambda t: -t[0].area)
            for i in range(len(items)):
                qi, ri = items[i]
                for j in range(i + 1, len(items)):
                    qj, rj = items[j]
                    if qi.distance(qj) > 0.01:
                        continue
                    if np.degrees(np.arccos(np.clip(abs(np.dot(ri[0], rj[0])), -1, 1))) > 1.0:
                        continue
                    u = unary_union([qi, qj]).buffer(0.001).buffer(-0.001)
                    if u.geom_type != "Polygon":
                        continue
                    ru = fit(u)
                    if ru is None or ru[2] > max_rms:
                        continue
                    items[i] = (u.simplify(0.02), ru)
                    items.pop(j)
                    changed = True
                    break
                if changed:
                    break
        return items

    for e in els:
        if e.category != "paving" or (e.geometry or {}).get("kind") != "polygon":
            out.append(e)
            continue
        poly = Polygon(e.geometry["outline"]).buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon":
            out.append(e)
            continue
        pieces = split(poly, None, 0)
        if len(pieces) > 1 and not any(p is None for p in pieces):
            pieces = merge(pieces)
        if any(p is None for p in pieces):
            out.append(e)
            stats["flat_kept"] += 1
            continue
        if len(pieces) > 1:
            stats["split"] += 1
        for q, r in pieces:
            out.append(plane_el(e, q, *r, part=True if len(pieces) > 1 else None))
            stats["planes"] += 1
    els[:] = out
    return stats


def site_floor_slab(store: PointStore, footprints: list[Polygon], spacing: float = 1.0, thickness: float = 0.15,
                    smooth_m: float = 0.75) -> tuple[list[Element], dict]:
    """One continuous site floor slab (as in the reference model: a single ground-following
    floor over the whole site; buildings keep their own floors and cut holes in it).

    Top surface: constrained TIN (``spacing``) of the fine ground heights (25 cm cells,
    median-smoothed over ``smooth_m``) inside the observed site outline minus the building
    footprints; the slab is closed with a bottom ``thickness`` below and side faces along
    every boundary edge (a solid, exported as a tessellated IfcSlab)."""
    dtm = load_dtm(store.root / "dtm.npz")
    observed, _rgb = _observed_ground(store, dtm)
    obs = ndimage.binary_fill_holes(ndimage.binary_dilation(observed > 0, iterations=2))
    site = site_outline(obs, dtm["cell"], dtm["origin"])
    if site is None:
        return [], {}
    g = ground_cells(store, dtm)
    f = int(round(dtm["cell"] / g["cell"]))
    g["n"] = np.where(np.kron(observed > 0, np.ones((f, f), bool)), g["n"], 0)
    zg = fill_heights(g, np.kron(obs, np.ones((f, f), bool)))
    k = max(int(round(smooth_m / g["cell"])), 1) | 1
    zg = ndimage.median_filter(zg, size=k)
    holes = unary_union([fp.buffer(0) for fp in footprints]) if footprints else Polygon()
    surface = site.difference(holes).buffer(0)
    els, info = [], {"area_m2": round(float(surface.area), 1)}
    for part in getattr(surface, "geoms", [surface]):
        if not hasattr(part, "exterior") or part.area < 20:
            continue
        V, F = constrained_tin(part, zg, g["cell"], g["origin"], spacing)
        if not len(F):
            continue
        n = len(V)
        Vb = V.copy()
        Vb[:, 2] -= thickness
        verts = np.vstack([V, Vb])
        faces = [list(t) for t in F] + [[a + n, c + n, b + n] for a, b, c in F]
        # side walls along boundary edges (edges used by one triangle)
        from collections import Counter
        ec = Counter(tuple(sorted(e)) for t in F for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
        for t in F:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                if ec[tuple(sorted((a, b)))] == 1:
                    faces += [[b, a, a + n], [b, a + n, b + n]]
        els.append(Element(
            id=new_id("SLAB"), category="slab", level_id=None,
            geometry={"kind": "mesh", "vertices": verts.round(4).tolist(), "faces": [[int(i) for i in t] for t in faces],
                      "thickness": thickness,
                      "outline": [list(map(float, c)) for c in part.exterior.coords[:-1]],
                      "z": float(np.median(V[:, 2]))},
            confidence=0.8, classification_confidence=0.8, name="Site floor", material="Concrete",
            properties={"site": True, "site_floor": True, "area": round(float(part.area), 1),
                        "z_range_m": round(float(np.ptp(V[:, 2])), 3), "thickness_source": "assumed",
                        "tin_spacing_m": spacing},
            source={"method": "ground-following constrained TIN of fine ground heights (site outline minus footprints)"},
            lod=300))
    info["slabs"] = len(els)
    return els, info
