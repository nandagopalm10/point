"""Reconstruct one building (or free-standing wall group) into BIM elements."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from ..bim.model import Element, new_id
from ..config import ReconstructionConfig
from ..processing.features import dtm_height, load_dtm
from ..processing.scene import Region
from ..store.pointstore import PointStore
from .horizontal import ceiling_patches, detect_levels, footprint_from_walls, room_floor
from .objects import detect_objects, detect_stairs, wall_mask
from .openings import detect_openings, glazing_bars, learned_openings, reveal_thickness, top_profile
from .regionpts import load_region, polygon_mask
from .roof import reconstruct_roof
from .roof_model import RoofPart, building_frame, clip_wall_to_roofs, regularise
from .rooms import segment_rooms
from .porch import detect_porch_posts
from .curved import detect_curved_walls
from .roof_fit import fit_parametric_roof
from .roof_refine import extend_outlines, fill_roof_outline, learned_roof_check, refine_quads, sloped_ceilings
from .roof_topology import detect_chimneys, roof_topology
from .shell import global_wall_constraints, split_on_steps, regularise_interior, regularise_shell, roof_gap_fills
from .floors import exterior_floor_patches
from .walls import WallFit, clean_walls, reconstruct_walls


class XIndex:
    """Points sorted by x: a wall's neighbourhood is a contiguous slice plus a y test."""

    def __init__(self, xyz: np.ndarray, rgb: np.ndarray | None = None):
        self.order = np.argsort(xyz[:, 0], kind="stable")
        self.xyz = xyz[self.order]
        self.rgb = rgb[self.order] if rgb is not None else None
        self.x = self.xyz[:, 0]

    def near_segment(self, a, b, margin: float, with_rgb: bool = False):
        x0, x1 = min(a[0], b[0]) - margin, max(a[0], b[0]) + margin
        y0, y1 = min(a[1], b[1]) - margin, max(a[1], b[1]) + margin
        i, j = np.searchsorted(self.x, x0), np.searchsorted(self.x, x1)
        sub = self.xyz[i:j]
        m = (sub[:, 1] >= y0) & (sub[:, 1] <= y1)
        if with_rgb:
            return sub[m], (self.rgb[i:j][m] if self.rgb is not None else None)
        return sub[m]


def surface_colour(xyz: np.ndarray, rgb: np.ndarray | None, w: WallFit, outside_of=None) -> list | None:
    """Median colour of the points lying on the wall's faces (scan evidence for the material).

    For exterior walls ``outside_of`` (a point inside the building) selects the outer face,
    which is the facade colour seen in the model."""
    if rgb is None or len(xyz) == 0:
        return None
    a, b = np.asarray(w.start), np.asarray(w.end)
    L = np.linalg.norm(b - a)
    if L < 1e-6:
        return None
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    rel = xyz[:, :2] - a
    d = np.abs(rel @ n)
    s = rel @ t
    sd = rel @ n
    m = (np.abs(d - w.thickness / 2) < 0.02) & (s > 0) & (s < L)
    if outside_of is not None:
        inner_sign = np.sign((np.asarray(outside_of) - a) @ n) or 1.0
        outer = m & (np.sign(sd) == -inner_sign)
        if outer.sum() >= 50:
            m = outer
    if m.sum() < 50 or rgb[m].max() == 0:
        return None
    return [int(v) for v in np.median(rgb[m], axis=0)]


def _wall_conf(w: WallFit) -> float:
    base = 0.85 if w.measured_thickness else 0.5
    rms_pen = min(w.rms / 0.02, 1.0) * 0.2
    len_bonus = min((w.v1 - w.v0) / 3.0, 1.0) * 0.1
    return float(np.clip(base - rms_pen + len_bonus, 0.05, 0.99))


def _is_external(w: WallFit, footprint: Polygon) -> bool:
    mid = (np.asarray(w.start) + np.asarray(w.end)) / 2
    return footprint.exterior.distance(Point(*mid)) <= w.thickness / 2 + 0.15


def observed_faces(w: WallFit, faces) -> list[float]:
    """Offsets (wall-local, +n is left of start->end) of faces backed by scan evidence."""
    if w.measured_thickness:
        return [w.thickness / 2, -w.thickness / 2]
    out = []
    for fi in w.faces:
        if fi < len(faces):
            # wall-local normal = -(group normal), so the local offset flips sign
            out.append(float(-(faces[fi].u - w.u_center)))
    return out


def flatten_top(el: Element) -> None:
    """Walls not closed against a roof get a flat top at a robust measured height: a sloping
    measured top on such walls is occlusion (vegetation, clutter), not wall shape."""
    g = el.geometry
    if g.get("top_source") == "roof planes" or not g.get("top_profile"):
        return
    zs = [z for _, z in g["top_profile"]]
    g["height"] = float(np.percentile(zs, 75))
    g["top_profile"] = None
    el.properties["top_source"] = "flat (robust 75th percentile of measured top)"


def wall_element(w: WallFit, level_id, base_z: float, profile, building_id: str, external: bool,
                 cfg: ReconstructionConfig, kind_note: str = "", faces=None) -> Element:
    top = max(z for _, z in profile) if profile else w.z1
    props = {"building": building_id, "IsExternal": bool(external), "LoadBearing": None,
             "thickness_source": "measured" if w.measured_thickness else "estimated_from_building_median",
             "face_rms_mm": round(w.rms * 1000, 2), "length": round(w.length, 4),
             "observed_faces": getattr(w, "observed_offsets", None) or observed_faces(w, faces or [])}
    if kind_note:
        props["note"] = kind_note
    if getattr(w, "curved", False):
        props.update(curved=True, **w.arc_stats)
        props["length"] = round(float(w.curve["radius"] * (w.curve["a1"] - w.curve["a0"])), 4)
    shell = getattr(w, "shell", False)
    if shell:
        props.update(shell_wall=True, evidence_coverage=round(w.evidence_coverage, 3),
                     inferred_intervals_m=[[round(a, 2), round(b, 2)] for a, b in w.inferred],
                     absorbed_fragments=int(w.absorbed))
    profile_rel = [[float(s), float(z - base_z)] for s, z in profile] if profile else None
    flat = profile_rel is None or (max(z for _, z in profile_rel) - min(z for _, z in profile_rel) < 0.05)
    conf = _wall_conf(w)
    method = "face-pair plane fit" if w.measured_thickness else "single-face plane fit"
    if getattr(w, "curved", False):
        method = "robust circular-arc fit (" + ("two faces" if w.measured_thickness else "one face") + ")"
    status = "detected" if w.measured_thickness else "uncertain"
    if shell:
        conf = float(np.clip(conf * (0.4 + 0.6 * w.evidence_coverage), 0.05, 0.99))
        method = f"regularised building shell ({method} of {w.absorbed} fragments)"
        if w.evidence_coverage < 0.5:
            status = "uncertain"
    return Element(
        id=new_id("WALL"), category="wall", level_id=level_id,
        geometry={"kind": "wall", "start": [float(v) for v in w.start], "end": [float(v) for v in w.end],
                  "thickness": float(w.thickness), "base_z": float(base_z), "height": float(top - base_z),
                  "top_profile": None if flat else profile_rel, "curve": w.curve},
        confidence=conf, classification_confidence=0.9 if w.measured_thickness else 0.6,
        status=status, name="Exterior wall" if shell else "Wall",
        material="Generic wall", properties=props,
        source={"point_count": int(w.npts), "method": method}, lod=300 if w.measured_thickness else 200)


def reconstruct_region(store: PointStore, region: Region, cfg: ReconstructionConfig,
                       global_levels: list | None = None, semantic=None, fine_semantic=None,
                       ref_semantic: dict | None = None) -> dict:
    t0 = time.time()
    margin = 1.5  # verandas, eaves and porch posts lie outside the wall outline
    p5 = load_region(store, region.bbox_min, region.bbox_max, cfg.analysis_voxel, region.outline, margin)
    if len(p5) < 100:
        return {"region": region.id, "elements": [], "levels": [], "log": ["too few points"]}
    p1 = load_region(store, region.bbox_min, region.bbox_max, cfg.fit_voxel, region.outline, margin,
                     with_features=False)
    # walls, levels, openings and roof planes use the tight neighbourhood of the outline
    # (clutter and overhanging vegetation stay out: measurably more accurate); porch posts and
    # exterior floors use the wide one (p5w)
    p5w = p5
    tight = Polygon(region.outline).buffer(0.3)
    tc = list(tight.exterior.coords) if hasattr(tight, "exterior") else region.outline
    p5 = p5w.subset(polygon_mask(p5w.xyz[:, :2], tc))
    p1 = p1.subset(polygon_mask(p1.xyz[:, :2], tc))
    pre_log: list[str] = []
    p5_fit = p5
    if getattr(cfg, "semantic_filter", False) and semantic is not None:
        # learned point labels clean the fitting input: foliage touching roofs / walls and
        # furniture against walls stop pulling the planes
        def drop(xyz):
            lab, conf, names = semantic(xyz)
            bad = [names.index(n) for n in ("vegetation", "clutter") if n in names]   # interior objects
            if not bad:
                return np.zeros(len(xyz), bool)
            return np.isin(lab, bad) & (conf >= 0.6)
        d5 = drop(p5.xyz)
        pre_log.append(f"semantic filter: {int(d5.sum())}/{len(d5)} points excluded from roof / level fitting")
        # selective use (measured on held-out buildings): the cleaned set improves roof and
        # floor-level fitting; walls, openings and ceilings keep every point (removing
        # "clutter" there also removed real wall surface and made walls worse)
        p5_fit = p5.subset(~d5)
    if len(p5) < 100:
        return {"region": region.id, "elements": [], "levels": [], "log": ["too few points"]}
    dtm = load_dtm(store.root / "dtm.npz")
    ground_z = float(np.median(dtm_height(dtm, np.asarray(region.outline))))
    elements: list[Element] = []
    log = list(pre_log)
    cats = cfg.categories

    if region.kind == "freestanding_wall":
        walls, faces = reconstruct_walls(p5, p1.xyz, ground_z, cfg)
        walls = [w for w in walls if not ((w.v1 - w.v0) < 1.5 and (w.z1 - w.z0) > 4 * (w.v1 - w.v0))]
        curved = detect_curved_walls(p5.xyz, p5.cls, p1.xyz, ground_z, wall_mask(p5.xyz, walls),
                                     cfg.default_wall_thickness)
        if curved:
            log.append(f"curved walls: {[w.arc_stats for w in curved]}")
        walls = walls + curved
        for w in walls:
            prof = [[0.0, w.z1], [w.length, w.z1]] if getattr(w, "curved", False) else top_profile(w, p1.xyz, ground_z)
            el = wall_element(w, None, ground_z, prof, region.id, True, cfg, "free-standing site wall", faces)
            el.properties["site_wall"] = True
            flatten_top(el)
            elements.append(el)
        return {"region": region.id, "kind": region.kind, "elements": [e.to_dict() for e in elements],
                "levels": [], "ground_z": ground_z, "log": log, "seconds": time.time() - t0}

    area = Polygon(region.outline).buffer(0).area
    levels = detect_levels(p5_fit, area)
    if not levels:
        log.append("no floor evidence; using terrain height")
        from .horizontal import LevelFit
        levels = [LevelFit(ground_z, None, 0.0, 0.0, 0)]
    level_records = []
    footprint = Polygon(region.outline).buffer(0)
    all_walls: list[WallFit] = []
    for li, lv in enumerate(levels):
        next_floor = levels[li + 1].floor_z if li + 1 < len(levels) else None
        zhi = (next_floor - 0.05) if next_floor is not None else 1e9
        in_storey5 = (p5.xyz[:, 2] > lv.floor_z - 0.3) & (p5.xyz[:, 2] < zhi)
        in_storey1 = (p1.xyz[:, 2] > lv.floor_z - 0.3) & (p1.xyz[:, 2] < zhi)
        s5, s1 = p5.subset(in_storey5), p1.xyz[in_storey1]
        s1_rgb = p1.rgb[in_storey1]
        level_id = _match_level(global_levels, lv.floor_z) if global_levels else f"{region.id}-L{li}"
        level_records.append({"floor_z": lv.floor_z, "ceiling_z": lv.ceiling_z, "coverage": lv.floor_coverage,
                              "level_id": level_id})
        walls, faces = reconstruct_walls(s5, s1, lv.floor_z, cfg)
        # short single-face pieces that neither reach floor nor ceiling are furniture sides, not walls
        storey_top = lv.ceiling_z or max((w.z1 for w in walls), default=lv.floor_z + 2.5)
        kept = []
        for w in walls:
            spans = (w.z0 - lv.floor_z < 0.3) and (w.z1 > storey_top - 0.35)
            if not w.measured_thickness and (w.v1 - w.v0) < 1.2 and not spans:
                continue
            kept.append(w)
        # posts and tree trunks look like short vertical faces: a wall is not much taller than long
        kept = [w for w in kept if not ((w.v1 - w.v0) < 1.5 and (w.z1 - w.z0) > 4 * (w.v1 - w.v0))]
        walls = clean_walls(kept)
        # curved walls: every vertical point of the storey in the wide neighbourhood (an arc
        # may run outside the outline, and straight-wall detection cuts it into chords)
        wz = (p5w.xyz[:, 2] > lv.floor_z - 0.3) & (p5w.xyz[:, 2] < zhi)
        sw = p5w.subset(wz)
        curved = detect_curved_walls(sw.xyz, sw.cls, s1, lv.floor_z, wall_mask(sw.xyz, walls),
                                     cfg.default_wall_thickness)
        if curved:
            # straight pieces lying along an accepted arc are chords of it
            def on_arc(w_, cw):
                cv_ = cw.curve
                cc = np.asarray(cv_["center"])
                pts_ = [np.asarray(w_.start), np.asarray(w_.end), (np.asarray(w_.start) + np.asarray(w_.end)) / 2]
                ok_d = all(abs(np.linalg.norm(p_ - cc) - cv_["radius"]) < cw.thickness / 2 + w_.thickness / 2 + 0.15
                           for p_ in pts_)
                ok_a = all(np.mod(np.arctan2(p_[1] - cc[1], p_[0] - cc[0]) - cv_["a0"], 2 * np.pi)
                           <= cv_["a1"] - cv_["a0"] + 0.3 / cv_["radius"] for p_ in pts_)
                return ok_d and ok_a
            chords = [w for w in walls if any(on_arc(w, cw) for cw in curved)]
            walls = [w for w in walls if all(w is not c for c in chords)]
            log.append(f"L{li} curved walls: {[w.arc_stats for w in curved]}, replaced {len(chords)} chords")
        footprint_l = footprint_from_walls(walls, region.outline)
        if cfg.regularise_shell and walls:
            # remember where each fragment was actually observed (face lines in world coords)
            for w in walls:
                a_, b_ = np.asarray(w.start, float), np.asarray(w.end, float)
                t_ = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
                left = np.array([-t_[1], t_[0]])
                w.obs_points = [(a_ + b_) / 2 + left * off for off in observed_faces(w, faces)]
            frame_l = building_frame([w for w in walls if w.measured_thickness] or walls)
            walls, footprint_l, sinfo = regularise_shell(walls, footprint_l, frame_l, lv.floor_z,
                                                         cfg.default_wall_thickness)
            log.append(f"L{li} shell: {sinfo}")
            iinfo = regularise_interior(walls, frame_l)
            log.append(f"L{li} interior: {iinfo}")
        if getattr(cfg, "wall_global", True) and walls:
            ginfo = global_wall_constraints(walls, footprint_l)
            log.append(f"L{li} wall constraints: {ginfo}")
        walls = walls + curved
        if getattr(cfg, "wall_steps", True) and walls:
            s1_idx_pre = XIndex(s1, s1_rgb)

            def _protect(w, _ix=s1_idx_pre, _lv=lv):
                # openings of the unsplit wall (0.3 m margin): splits never cut through them
                if not ({"door", "window"} & cats):
                    return []
                near = _ix.near_segment(w.start, w.end, w.thickness / 2 + 0.3)
                pr = top_profile(w, near, _lv.floor_z)
                try:
                    ops = detect_openings(w, near, _lv.floor_z, max(z for _, z in pr), cfg, near, pr)
                except Exception:
                    return []
                return [(o.s0 - 0.3, o.s0 + o.width + 0.3) for o in ops]
            walls, nsp = split_on_steps(walls, s1, protect=_protect)
            if nsp:
                log.append(f"L{li} walls split at face steps: {nsp}")
        all_walls.extend(walls)
        if li == 0:
            footprint = footprint_l
        openings_by_wall = {}
        wall_ids = {}
        s1_index = XIndex(s1, s1_rgb)
        for wi, w in enumerate(walls):
            near, near_rgb = s1_index.near_segment(w.start, w.end, w.thickness / 2 + 0.3, with_rgb=True)
            # a wall top just under the measured ceiling ends at the ceiling (the junction
            # itself is hidden in the corner); higher tops (gables, parapets) keep their profile
            if lv.ceiling_z is not None and 0 <= lv.ceiling_z - w.z1 < 0.15:
                w.z1 = float(lv.ceiling_z)
            prof = [[0.0, w.z1], [w.length, w.z1]] if getattr(w, "curved", False) else top_profile(w, near, lv.floor_z)
            if lv.ceiling_z is not None and all(abs(z - lv.ceiling_z) < 0.15 for _, z in prof):
                prof = [[0.0, float(lv.ceiling_z)], [float(w.length), float(lv.ceiling_z)]]
            ext = getattr(w, "shell", False) or _is_external(w, footprint_l)
            el = wall_element(w, level_id, lv.floor_z, prof, region.id, ext, cfg, faces=faces)
            col = surface_colour(near, near_rgb, w,
                                 outside_of=footprint_l.representative_point().coords[0] if ext else None)
            if col:
                el.properties["colour_rgb"] = col
            elements.append(el)
            wall_ids[wi] = el.id
            if not ({"door", "window"} & cats) or getattr(w, "curved", False):
                continue
            top_z = max(z for _, z in prof)
            ops = detect_openings(w, near, lv.floor_z, top_z, cfg, near, prof)
            # shell length without scan evidence is unobserved, not an opening
            inferred = getattr(w, "inferred", None) or []
            if inferred:
                ops = [o for o in ops if sum(max(0.0, min(o.s0 + o.width, b) - max(o.s0, a))
                                             for a, b in inferred) < 0.5 * o.width]
            if ref_semantic is not None and getattr(cfg, "learned_openings", True):
                rx = ref_semantic["xyz"]
                lo_ = np.minimum(w.start, w.end) - w.thickness - 0.3
                hi_ = np.maximum(w.start, w.end) + w.thickness + 0.3
                sel_ = (rx[:, 0] >= lo_[0]) & (rx[:, 0] <= hi_[0]) & (rx[:, 1] >= lo_[1]) & (rx[:, 1] <= hi_[1])
                if sel_.sum() > 50:
                    extra_ops = learned_openings(w, rx[sel_], ref_semantic["label"][sel_], ref_semantic["conf"][sel_],
                                                 ref_semantic["classes"], lv.floor_z, top_z, ops,
                                                 window_conf=getattr(cfg, "learned_window_conf", 0.5),
                                                 window_min_pts=getattr(cfg, "learned_window_min_pts", 60),
                                                 w_pct=getattr(cfg, "learned_opening_w_pct", 10.0),
                                                 h_pct=getattr(cfg, "learned_opening_h_pct", 5.0),
                                                 fine_xyz=near if getattr(cfg, "learned_opening_jambs", True) else None)
                    extra_ops = [o for o in extra_ops if o.kind in cats]
                    if extra_ops:
                        ops = sorted(ops + extra_ops, key=lambda o: o.s0)
            openings_by_wall[wi] = ops
            # one-sided walls: thickness and true centreline from the opening reveals
            if not w.measured_thickness and ops and not getattr(w, "shell", False):
                rv = reveal_thickness(w, near, ops)
                if rv is not None:
                    th, off = rv
                    a_, b_ = np.asarray(w.start, float), np.asarray(w.end, float)
                    t_ = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
                    nl = np.array([-t_[1], t_[0]])
                    el.geometry["start"] = (a_ + nl * off).tolist()
                    el.geometry["end"] = (b_ + nl * off).tolist()
                    el.geometry["thickness"] = th
                    el.properties["thickness_source"] = "measured (opening reveals)"
                    el.properties["observed_faces"] = [th / 2, -th / 2]
                    el.status = "detected"
                    el.lod = 300
            el.relations["openings"] = []
            for o in ops:
                cat = "door" if o.kind == "door" else "window" if o.kind == "window" else "door"
                if o.kind == "opening" and o.z0 - lv.floor_z > 0.12:
                    cat = "window"
                ogeom = {"kind": "opening", "host": el.id, "offset": o.s0, "width": o.width,
                         "sill": o.z0 - lv.floor_z, "height": o.height, "base_z": lv.floor_z}
                if cat == "window":
                    gb = glazing_bars(w, near, o)
                    ogeom["mullions"], ogeom["transoms"] = gb["mullions"], gb["transoms"]
                elif cat == "door":
                    # leaves: a double door shows its meeting stiles as a central bar
                    gb = glazing_bars(w, near, o)
                    mid = [m for m in gb["mullions"] if abs(m - o.width / 2) < 0.12]
                    ogeom["leaves"] = 2 if (mid and o.width > 1.1) else 1
                oe = Element(
                    id=new_id(cat.upper()), category=cat, level_id=level_id,
                    geometry=ogeom,
                    confidence=o.confidence, classification_confidence=0.8 if o.kind != "opening" else 0.5,
                    status="detected" if o.confidence >= 0.7 else "uncertain",
                    name=cat.capitalize(), properties={"building": region.id, "opening_kind": o.kind,
                                                       **{k: (round(float(v), 3) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in o.evidence.items()}},
                    relations={"host": el.id}, source={"method": o.evidence.get("method", "face-plane hole analysis")}, lod=300)
                el.relations["openings"].append(oe.id)
                elements.append(oe)
        # floor slab
        slab_th, th_src = 0.2, "assumed (underside not observable)"
        if li > 0 and levels[li - 1].ceiling_z is not None:
            slab_th, th_src = lv.floor_z - levels[li - 1].ceiling_z, "measured (ceiling below to floor above)"
        fp = footprint_l if not footprint_l.is_empty else footprint
        if hasattr(fp, "geoms"):
            fp = max(fp.geoms, key=lambda g: g.area)
        # coverage relative to the reconstructed footprint, not the padded detection region
        floor_cov = float(min(lv.floor_coverage * area / max(fp.area, 1e-6), 1.0))
        elements.append(Element(
            id=new_id("SLAB"), category="slab", level_id=level_id,
            geometry={"kind": "polygon", "outline": [list(map(float, p)) for p in fp.exterior.coords[:-1]],
                      "z": float(lv.floor_z), "thickness": float(slab_th)},
            confidence=float(np.clip(0.4 + 0.6 * floor_cov, 0, 0.98)), classification_confidence=0.9,
            status="detected" if floor_cov >= 0.4 else "uncertain", name="Floor slab",
            material="Concrete", properties={"building": region.id, "thickness_source": th_src,
                                             "floor_coverage": round(floor_cov, 3)},
            source={"point_count": lv.floor_points, "method": "oriented horizontal-plane histogram"}, lod=300))
        # exterior floors: verandas, terraces, entrance platforms around the shell
        if li == 0 and "slab" in cats and cfg.exterior:
            frame_f = building_frame([w for w in walls if w.measured_thickness] or walls) if walls else 0.0
            for fp_ in exterior_floor_patches(p5w.xyz, p5w.cls, fp, lv.floor_z, dtm, frame_f):
                hag = fp_["height_above_ground"]
                th_ext, src = (hag, "measured (top to terrain)") if 0.06 <= hag <= 1.2 else (0.15, "assumed")
                elements.append(Element(
                    id=new_id("SLAB"), category="slab", level_id=level_id,
                    geometry={"kind": "polygon", "outline": fp_["outline"], "z": fp_["z"], "thickness": float(th_ext)},
                    confidence=float(np.clip(0.45 + 0.4 * min(fp_["area"] / 8, 1), 0, 0.9)),
                    classification_confidence=0.7, status="detected" if fp_["attached"] else "uncertain",
                    name="Terrace slab" if fp_["attached"] else "Platform slab", material="Concrete",
                    properties={"building": region.id, "IsExternal": True, "floor_type": "terrace",
                                "area": round(fp_["area"], 2), "thickness_source": src,
                                "height_above_ground_m": round(hag, 3),
                                "step_to_floor_m": round(lv.floor_z - fp_["z"], 3)},
                    source={"point_count": fp_["cells"], "method": "raised horizontal surfaces outside the "
                                                                   "footprint, segmented by elevation"}, lod=300))
        # ceilings
        if lv.ceiling_z is not None and "ceiling" in cats:
            for cp in ceiling_patches(s5, fp, lv.ceiling_z):
                elements.append(Element(
                    id=new_id("CEIL"), category="ceiling", level_id=level_id,
                    geometry={"kind": "polygon", "outline": cp["outline"], "z": cp["z"], "thickness": 0.02},
                    confidence=float(np.clip(0.5 + 0.4 * min(cp["area"] / 10, 1), 0, 0.95)),
                    classification_confidence=0.85, name="Ceiling",
                    properties={"building": region.id, "area": round(cp["area"], 3)},
                    source={"point_count": cp["points"], "method": "downward plane coverage"}, lod=300))
        # rooms
        if "space" in cats and walls:
            ceil = lv.ceiling_z or storey_top
            rooms_l = segment_rooms(walls, openings_by_wall, fp)
            # floor finishes: the full level slab stays; each scanned room gets its measured
            # floor surface as a thin flooring layer (steps between rooms are modelled, the
            # structural floor stays complete)
            if getattr(cfg, "floor_finishes", True) and not getattr(cfg, "room_floors", False) and rooms_l:
                nf = 0
                for rm in rooms_l:
                    f_ = room_floor(s1, rm["outline"], lv.floor_z)
                    if f_ is None:
                        continue
                    step = f_["z"] - lv.floor_z
                    elements.append(Element(
                        id=new_id("FLOOR"), category="floor_finish", level_id=level_id,
                        geometry={"kind": "polygon", "outline": rm["outline"], "z": f_["z"],
                                  "thickness": float(max(0.01, step if step > 0 else 0.01))},
                        confidence=float(np.clip(0.5 + 0.45 * f_["cover"], 0, 0.97)), classification_confidence=0.9,
                        status="detected", name="Floor finish", material="Floor finish",
                        properties={"building": region.id, "floor_cover": round(f_["cover"], 3),
                                    "slope_deg": round(f_["slope_deg"], 3), "plane_rms_mm": round(f_["rms"] * 1000, 2),
                                    "step_from_level_m": round(step, 3), "thickness_source":
                                    "measured (finish top to structural slab top)" if step > 0.01 else "nominal 10 mm"},
                        source={"point_count": f_["points"], "method": "robust (Huber IRLS) room floor plane, 1 cm points"},
                        lod=300))
                    nf += 1
                log.append(f"L{li} floor finishes: {nf}/{len(rooms_l)} rooms")
            # per-room floors: floors step between rooms / wet areas / verandas; each scanned
            # room gets its own slab at its measured height, the rest keeps the level slab
            if getattr(cfg, "room_floors", True) and rooms_l:
                fits = [(rm, room_floor(s1, rm["outline"], lv.floor_z)) for rm in rooms_l]
                fits = [(rm, f_) for rm, f_ in fits if f_ is not None]
                level_slab = next((e for e in reversed(elements) if e.category == "slab" and e.level_id == level_id
                                   and e.name == "Floor slab"), None)
                if fits and level_slab is not None:
                    covered_ = unary_union([Polygon(rm["outline"]).buffer(0) for rm, _ in fits])
                    rest = fp.difference(covered_).buffer(0)
                    for rm, f_ in fits:
                        elements.append(Element(
                            id=new_id("SLAB"), category="slab", level_id=level_id,
                            geometry={"kind": "polygon", "outline": rm["outline"], "z": f_["z"],
                                      "thickness": float(slab_th)},
                            confidence=float(np.clip(0.5 + 0.45 * f_["cover"], 0, 0.97)), classification_confidence=0.9,
                            status="detected", name="Room floor", material="Concrete",
                            properties={"building": region.id, "thickness_source": th_src, "floor_type": "room",
                                        "floor_cover": round(f_["cover"], 3), "slope_deg": round(f_["slope_deg"], 3),
                                        "plane_rms_mm": round(f_["rms"] * 1000, 2),
                                        "step_from_level_m": round(f_["z"] - lv.floor_z, 3)},
                            source={"point_count": f_["points"], "method": "robust (Huber IRLS) room floor plane, "
                                                                        "1 cm points"}, lod=300))
                    if rest.is_empty or rest.area < 0.5:
                        level_slab.status = "rejected"
                        level_slab.properties["replaced_by"] = "room floors"
                    else:
                        parts_ = [g for g in getattr(rest, "geoms", [rest]) if hasattr(g, "exterior") and g.area >= 0.5]
                        if parts_:
                            big = max(parts_, key=lambda g: g.area)
                            level_slab.geometry["outline"] = [list(map(float, p_)) for p_ in big.simplify(0.01).exterior.coords[:-1]]
                            level_slab.name = "Floor slab (walls / unscanned rooms)"
                    log.append(f"L{li} room floors: {len(fits)}/{len(rooms_l)} rooms measured, steps "
                               f"{[round(f_['z'] - lv.floor_z, 3) for _, f_ in fits]}")
            for ri, room in enumerate(rooms_l):
                bounding = [wall_ids[wi] for wi, w in enumerate(walls)
                            if Polygon(room["outline"]).exterior.distance(
                                LineString([tuple(w.start), tuple(w.end)])) < w.thickness / 2 + 0.1]
                elements.append(Element(
                    id=new_id("SPACE"), category="space", level_id=level_id,
                    geometry={"kind": "polygon", "outline": room["outline"], "z": float(lv.floor_z),
                              "thickness": float(ceil - lv.floor_z)},
                    confidence=0.8, classification_confidence=0.8, name=f"{region.id} Room {ri + 1}",
                    properties={"building": region.id, "area": round(room["area"], 3),
                                "perimeter": round(room["perimeter"], 3),
                                "clear_height": round(ceil - lv.floor_z, 3)},
                    relations={"bounded_by": bounding}, source={"method": "free-space segmentation"}, lod=200))
        # interior objects, columns, beams, pipes
        if cats & {"furniture", "equipment", "unclassified", "column", "beam", "pipe"}:
            inside = polygon_mask(s5.xyz[:, :2], list(fp.exterior.coords))
            labels = conf = names = None
            if semantic is not None:
                labels, conf, names = semantic(s5.xyz)
            fine = fine_semantic(s5.xyz) if fine_semantic is not None else None
            for o in detect_objects(s5, walls, lv.floor_z, lv.ceiling_z, labels, conf, names, inside, fine=fine):
                if o.category not in cats:
                    if o.category in ("furniture", "equipment") and "unclassified" in cats:
                        o.category = "unclassified"
                    else:
                        continue
                el = Element(
                    id=new_id(o.category.upper()[:5]), category=o.category, level_id=level_id,
                    geometry=o.geometry, confidence=o.confidence,
                    classification_confidence=o.classification_confidence,
                    status="uncertain" if o.category == "unclassified" or (o.classification_confidence or 0) < 0.5
                    else "detected",
                    name=(o.subtype or o.category).replace("_", " ").capitalize(),
                    properties={"building": region.id, "subtype": o.subtype,
                                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.evidence.items()}},
                    source={"point_count": o.npts, "method": "residual instance clustering"}, lod=300)
                elements.append(el)
        if "stair" in cats:
            for st in detect_stairs(s5, lv.floor_z, next_floor):
                elements.append(Element(
                    id=new_id("STAIR"), category="stair", level_id=level_id,
                    geometry={"kind": "stair", **{k: st[k] for k in ("start", "direction", "width", "base_z",
                                                                      "riser_count", "riser", "tread")}},
                    confidence=float(np.clip(0.4 + 0.1 * st["steps_observed"], 0, 0.9)),
                    classification_confidence=0.7, name="Stair",
                    properties={"building": region.id, "steps_observed": st["steps_observed"],
                                "rise_std": st["rise_std"]},
                    source={"method": "stacked horizontal patch chain"}, lod=300))
    # roof over the whole building
    if "roof" in cats and not footprint.is_empty:
        raw, quads = [], []
        if all_walls:
            wall_top = float(np.percentile([w.z1 for w in all_walls], 75))
            roof_floor = wall_top - 0.5
            top_ceiling = levels[-1].ceiling_z
            if top_ceiling is not None:
                roof_floor = max(roof_floor, top_ceiling + 0.15 + 1.0)  # reconstruct_roof subtracts 1.0
            raw = reconstruct_roof(p5_fit, footprint, roof_floor, denoise=getattr(cfg, "roof_denoise", False),
                                   normal_check=getattr(cfg, "roof_normal_check", False))
            frame = building_frame([w for w in all_walls if w.measured_thickness] or all_walls)
            parts = [RoofPart(rp.normal, rp.d, rp.inliers, rp.slope_deg, float(np.arctan2(rp.normal[1], rp.normal[0])))
                     for rp in raw if rp.inliers is not None]
            quads = regularise(parts, frame, footprint, wall_top)
            if cfg.regularise_shell:
                fills = roof_gap_fills(quads, footprint, p5_fit.xyz, p5_fit.cls, levels[-1].floor_z, frame)
                if fills:
                    log.append(f"roof gap fill: {len(fills)} planes over uncovered footprint")
                quads = quads + fills
        else:
            # pavilions, kiosks: no walls measured -> frame of the footprint's minimum rectangle
            rect = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)
            e = rect[1] - rect[0]
            frame = float(np.arctan2(e[1], e[0]) % (np.pi / 2))
        # buildings whose plane segmentation leaves most of the footprint uncovered get one
        # parametric roof (flat / shed / gable / hip) fitted to the whole top surface
        covered = unary_union([Polygon([v[:2] for v in q.vertices]).buffer(0) for q in quads]) if quads \
            else Polygon()
        cover = footprint.intersection(covered).area / max(footprint.area, 1e-6)
        if cover < 0.6:
            pq, pinfo = fit_parametric_roof(p5_fit.xyz, p5_fit.cls, footprint, frame, levels[0].floor_z,
                                            unit0=max((q.unit for q in quads), default=0) + 50)
            log.append(f"parametric roof (segmented cover {cover:.2f}): "
                       f"{ {k: v for k, v in pinfo.items() if k != 'scores'} }")
            if pinfo.get("applied"):
                quads = pq
        # never emit a degenerate roof outline (fewer than 3 distinct corners)
        quads = [q for q in quads if len({(round(v[0], 3), round(v[1], 3)) for v in q.vertices}) >= 3
                 and Polygon([v[:2] for v in q.vertices]).buffer(0).area > 0.05]
        if getattr(cfg, "roof_outline", True) and quads:
            from ..processing.scene import VEGETATION as _VEG
            ro = extend_outlines(quads, p5w.xyz[p5w.cls != _VEG] if p5w.cls is not None else p5w.xyz,
                                 max_ext=getattr(cfg, "roof_outline_max_ext", 1.5),
                                 band=getattr(cfg, "roof_outline_band", 0.04),
                                 min_fill=getattr(cfg, "roof_outline_fill", 0.3),
                                 parametric=getattr(cfg, "roof_outline_parametric", False))
            log.append(f"roof outlines from scan: {ro}")
        if getattr(cfg, "roof_refine", True) and quads:
            rr = refine_quads(quads, p1.xyz)
            log.append(f"roof refine: {rr}")
        if quads and ref_semantic is not None and getattr(cfg, "learned_roof_check", True):
            lr = learned_roof_check(quads, ref_semantic)
            log.append(f"learned roof check: {lr}")
        canopies_in_quads = False
        if ref_semantic is not None and getattr(cfg, "roof_source", "hybrid") in ("learned", "hybrid") and footprint is not None \
                and "roof" in cats:
            from .roof_complete import learned_roof_planes
            g0 = min(r_["floor_z"] for r_ in level_records)
            lq = learned_roof_planes(ref_semantic, footprint, g0)
            cov = 0.0
            if lq:
                cov = unary_union([Polygon([v[:2] for v in q_.vertices]).buffer(0) for q_ in lq]) \
                    .intersection(footprint).area / max(footprint.area, 1e-9)
            log.append(f"learned roof planes: {len(lq)} planes, footprint cover {cov:.2f}")
            if lq and getattr(cfg, "roof_source", "hybrid") == "hybrid":
                # both plane sets compete; the shared-outline step gives every cell to the plane
                # nearest in height to the scanned roof there.  A learned plane duplicating a
                # geometric one (< 3 deg, < 5 cm, overlapping) is dropped (the geometric plane
                # was fitted on the full-resolution points)
                def _dup(a_, b_):
                    if np.degrees(np.arccos(np.clip(abs(np.dot(a_.normal, b_.normal) /
                                  (np.linalg.norm(a_.normal) * np.linalg.norm(b_.normal))), -1, 1))) > 3:
                        return False
                    pa, pb = Polygon([v[:2] for v in a_.vertices]).buffer(0), Polygon([v[:2] for v in b_.vertices]).buffer(0)
                    if pa.intersection(pb).area < 0.3 * min(pa.area, pb.area):
                        return False
                    c_ = np.array(pa.intersection(pb).representative_point().coords[0])
                    za = -(a_.normal[0] * c_[0] + a_.normal[1] * c_[1] + a_.d) / a_.normal[2]
                    zb = -(b_.normal[0] * c_[0] + b_.normal[1] * c_[1] + b_.d) / b_.normal[2]
                    return abs(za - zb) < 0.05
                extra_ = [q_ for q_ in lq if not any(_dup(q_, g_) for g_ in quads)]
                u0 = max((q_.unit for q_ in quads), default=0) + 1
                for q_ in extra_:
                    q_.unit = u0
                quads = quads + extra_
                canopies_in_quads = True        # porch / veranda roofs are among the learned planes
                log.append(f"hybrid roof: +{len(extra_)} learned planes")
            elif lq and cov >= getattr(cfg, "learned_roof_min_cover", 0.5):
                for q_ in lq:
                    q_.unit = 0
                quads = lq
                canopies_in_quads = True
        if ref_semantic is not None and getattr(cfg, "roof_completion", True) and "roof" in cats and quads:
            from .roof_complete import complete_roofs
            from .roof_model import RoofQuad
            g0 = min(r_["floor_z"] for r_ in level_records)
            for k_, rc in enumerate(complete_roofs(ref_semantic["xyz"], ref_semantic["label"], ref_semantic["conf"],
                                                   ref_semantic["classes"], quads, g0)):
                quads.append(RoofQuad(rc["vertices"], np.asarray(rc["normal"], float), rc["d"], rc["slope_deg"],
                                      rc["points"], rc["rms"], "canopy", 900 + k_,
                                      {"semantic_completion": "ptv3 reference-trained roof points",
                                       "scan_area": rc["scan_area"], "thickness_source": "assumed"}))
            canopies_in_quads = True
        if ref_semantic is not None and getattr(cfg, "roof_outline_fill", True) and quads and footprint is not None:
            fo = fill_roof_outline(quads, footprint, ref_semantic, overhang=getattr(cfg, "roof_min_overhang", 0.6))
            log.append(f"roof outline fill: {fo}")
        topo = roof_topology(quads) if quads else None
        if topo:
            log.append(f"roof topology: {topo['roof_type']}, ridges {len(topo['ridges'])}, hips {len(topo['hips'])}, "
                       f"valleys {len(topo['valleys'])}, eaves {len(topo['eaves'])}, snapped {topo['snapped_vertices']}")
            quads = [q for q in quads if len({(round(v[0], 3), round(v[1], 3)) for v in q.vertices}) >= 3
                     and Polygon([v[:2] for v in q.vertices]).buffer(0).area > 0.05]
        # outline repair: snapping can cross edges of the multi-vertex outlines; an invalid
        # outline becomes the largest valid part (vertices re-lifted onto its own plane)
        repaired, fixed = [], 0
        for q in quads:
            P2 = Polygon([v[:2] for v in q.vertices])
            if not P2.is_valid:
                g_ = P2.buffer(0)
                parts_ = [g_] if g_.geom_type == "Polygon" else [x for x in getattr(g_, "geoms", []) if x.geom_type == "Polygon"]
                if not parts_:
                    continue
                P2 = max(parts_, key=lambda x: x.area).simplify(0.02)
                if P2.geom_type != "Polygon" or not P2.is_valid or P2.area < 0.5:
                    continue
                n_ = np.asarray(q.normal, float)
                q.vertices = [[float(x), float(y), float(-(n_[0] * x + n_[1] * y + q.d) / n_[2])]
                              for x, y in np.asarray(P2.exterior.coords)[:-1]]
                fixed += 1
            repaired.append(q)
        if fixed:
            log.append(f"roof outlines repaired: {fixed}")
        quads = repaired
        from scipy.spatial import cKDTree
        roof_tree = cKDTree(p5w.xyz) if len(p5w) else None
        for q in quads:
            V = np.asarray(q.vertices)
            colour = None
            if roof_tree is not None:
                c = V.mean(axis=0)
                idx = roof_tree.query_ball_point(c, r=max(1.0, float(np.ptp(V[:, :2], axis=0).max()) / 2))
                if idx:
                    P = p5w.xyz[idx]
                    on = np.abs(P @ q.normal + q.d) < 0.03
                    if on.sum() > 30:
                        colour = [int(v) for v in np.median(p5w.rgb[idx][on], axis=0)]
            elements.append(Element(
                id=new_id("ROOF"), category="roof", level_id=level_records[-1]["level_id"],
                geometry={"kind": "plane_polygon", "vertices": q.vertices,
                          "thickness": float(q.evidence.get("measured_thickness_m",
                                                            getattr(cfg, "roof_default_thickness", 0.10))),
                          "normal": q.normal.tolist(), "d": q.d},
                confidence=float(np.clip(0.45 + 0.1 * np.log10(max(q.npts, 1)) - q.rms * 5, 0.1, 0.92)),
                classification_confidence=0.75, name=f"Roof {q.kind} {q.unit}",
                properties={"building": region.id, "slope_deg": round(q.slope_deg, 2), "roof_type": q.kind,
                            "roof_unit": int(q.unit), "plane_rms_mm": round(q.rms * 1000, 2),
                            **({"colour_rgb": colour} if colour else {}),
                            "thickness_source": "assumed", **q.evidence,  # evidence may override
                            **({"building_roof_type": topo["roof_type"], "ridge_z": topo["ridge_z"],
                                "eave_z": topo["eave_z"]} if topo else {})},
                source={"point_count": q.npts, "method": "RANSAC patches -> parametric gable/shed fit"}, lod=300))
        # floors the level slabs miss (porch / veranda decks, steps, plinths), from the points
        # the reference-trained classifier labels floor
        if ref_semantic is not None and getattr(cfg, "floor_completion", True) and "slab" in cats:
            from .roof_complete import complete_floors
            have = [(Polygon(el_.geometry["outline"]).buffer(0), float(el_.geometry["z"])) for el_ in elements
                    if el_.category in ("slab", "floor_finish") and (el_.geometry or {}).get("outline")]
            fl = complete_floors(ref_semantic["xyz"], ref_semantic["label"], ref_semantic["conf"],
                                 ref_semantic["classes"], have)
            for k_, fc in enumerate(fl):
                lv_ = min(level_records, key=lambda r_: abs(r_["floor_z"] - fc["z"]))
                elements.append(Element(
                    id=new_id("SLAB"), category="slab", level_id=lv_["level_id"],
                    geometry={"kind": "polygon", "outline": fc["outline"], "z": fc["z"],
                              "thickness": getattr(cfg, "floor_completion_thickness", 0.15)},
                    confidence=float(np.clip(0.5 + 0.3 * min(fc["scan_area"] / 10, 1), 0, 0.85)),
                    classification_confidence=0.8, name="Floor (porch / deck / step)",
                    properties={"building": region.id, "area": fc["area"], "scan_area": fc["scan_area"],
                                "flatness_mm": fc["flatness_mm"], "thickness_source": "assumed",
                                "semantic_completion": "ptv3 reference-trained floor points"},
                    source={"point_count": fc["points"], "method": "learned floor points -> DBSCAN -> flat layers"},
                    lod=300))
            if fl:
                log.append(f"floor completion (learned): {len(fl)} slabs")
        # roofs the geometric chain missed (porch / veranda roofs, canopies), from the points
        # the reference-trained classifier labels roof
        if ref_semantic is not None and getattr(cfg, "roof_completion", True) and "roof" in cats \
                and not canopies_in_quads:
            from .roof_complete import complete_roofs
            g0 = min(r_["floor_z"] for r_ in level_records)
            extra = complete_roofs(ref_semantic["xyz"], ref_semantic["label"], ref_semantic["conf"],
                                   ref_semantic["classes"], quads, g0)
            for k_, rc in enumerate(extra):
                elements.append(Element(
                    id=new_id("ROOF"), category="roof", level_id=level_records[-1]["level_id"],
                    geometry={"kind": "plane_polygon", "vertices": rc["vertices"], "thickness": 0.1,
                              "normal": rc["normal"], "d": rc["d"]},
                    confidence=float(np.clip(0.4 + 0.1 * np.log10(max(rc["points"], 1)) - rc["rms"] * 5, 0.1, 0.85)),
                    classification_confidence=0.8, name=f"Roof canopy {k_}",
                    properties={"building": region.id, "slope_deg": rc["slope_deg"], "roof_type": "canopy",
                                "roof_unit": 900 + k_, "plane_rms_mm": round(rc["rms"] * 1000, 2),
                                "scan_area": rc["scan_area"], "thickness_source": "assumed",
                                "semantic_completion": "ptv3 reference-trained roof points"},
                    source={"point_count": rc["points"], "method": "learned roof points -> DBSCAN -> RANSAC + IRLS"},
                    lod=300))
            if extra:
                log.append(f"roof completion (learned): {len(extra)} planes")
        # one roof unit is one material: the unit takes the median colour of its planes
        by_unit: dict = {}
        for el in elements:
            if el.category == "roof" and "colour_rgb" in el.properties:
                by_unit.setdefault(el.properties["roof_unit"], []).append(el.properties["colour_rgb"])
        for el in elements:
            if el.category == "roof" and el.properties.get("roof_unit") in by_unit:
                el.properties["colour_rgb"] = [int(v) for v in np.median(by_unit[el.properties["roof_unit"]], axis=0)]
        if quads and "ceiling" in cats and getattr(cfg, "sloped_ceilings", True):
            sc_list = sloped_ceilings(quads, p1.xyz, footprint)
            for sc in sc_list:
                elements.append(Element(
                    id=new_id("CEIL"), category="ceiling", level_id=level_records[-1]["level_id"],
                    geometry={"kind": "plane_polygon", "vertices": sc["vertices"], "normal": sc["normal"],
                              "d": sc["d"], "thickness": 0.02},
                    confidence=float(np.clip(0.5 + 0.4 * sc["coverage"], 0, 0.9)),
                    classification_confidence=0.8, name="Sloped ceiling",
                    properties={"building": region.id, "area": sc["area"], "sloped": True,
                                "depth_below_roof_m": sc["depth_below_roof_m"], "roof_unit": sc["roof_unit"],
                                "plane_rms_mm": round(sc["rms"] * 1000, 2), "scan_coverage": sc["coverage"]},
                    source={"point_count": sc["points"], "method": "roof-parallel underside layer (1 cm points, IRLS)"},
                    lod=300))
            if sc_list:
                log.append(f"sloped ceilings: {len(sc_list)}")
        if quads:
            for ch in detect_chimneys(p5.xyz, p5.cls, quads, footprint):
                h = ch["top_z"] - ch["base_z"]
                elements.append(Element(
                    id=new_id("CHIMN"), category="chimney", level_id=level_records[-1]["level_id"],
                    geometry={"kind": "box", "center": [*ch["center"], ch["base_z"] + h / 2],
                              "size": [ch["width"], ch["depth"], h], "rotation": ch["rotation"]},
                    confidence=0.6, classification_confidence=0.55, status="uncertain", name="Chimney",
                    properties={"building": region.id, "height_above_roof_m": round(h, 2)},
                    source={"point_count": ch["points"], "method": "compact cluster standing above the roof surface"},
                    lod=300))
        if "column" in cats and quads:
            posts = detect_porch_posts(p5w.xyz, p5w.cls, quads, footprint, levels[0].floor_z, frame)
            for pp in posts:
                elements.append(Element(
                    id=new_id("COLUM"), category="column", level_id=level_records[0]["level_id"],
                    geometry={"kind": "column", "center": pp["center"], "base_z": pp["base_z"],
                              "height": pp["height"], "profile": "rect", "width": pp["width"],
                              "depth": pp["depth"], "diameter": None, "rotation": pp["rotation"]},
                    confidence=float(np.clip(0.5 + 0.4 * pp["continuity"], 0, 0.92)), classification_confidence=0.7,
                    status="detected" if pp["continuity"] > 0.85 else "uncertain", name="Porch post",
                    properties={"building": region.id, "IsExternal": True, "LoadBearing": True,
                                "carries": "roof overhang", "continuity": round(pp["continuity"], 3),
                                "top_source": "roof underside"},
                    source={"point_count": pp["points"], "method": "slender vertical cluster under the roof "
                                                                   "overhang, continuous floor-to-roof"}, lod=300))
            if posts:
                log.append(f"porch posts: {len(posts)}")
        log.append(f"roof: {len(raw)} raw patches -> {len(quads)} regularised planes")
        clipped = 0
        for el in elements:
            if el.category == "wall":
                g = clip_wall_to_roofs(el.geometry, quads)
                if g is not None:
                    el.geometry = g
                    el.properties["top_source"] = "roof planes"
                    clipped += 1
        log.append(f"walls closed against roof: {clipped}")
    for el in elements:
        if el.category == "wall":
            flatten_top(el)
    return {"region": region.id, "kind": region.kind, "elements": [e.to_dict() for e in elements],
            "levels": level_records, "ground_z": ground_z,
            "footprint": [list(map(float, p)) for p in footprint.exterior.coords[:-1]],
            "log": log, "seconds": time.time() - t0}


def _match_level(global_levels: list, z: float) -> str | None:
    best = min(global_levels, key=lambda lv: abs(lv["elevation"] - z))
    return best["id"]


def load_ref_semantic(path: Path) -> dict | None:
    """Labels of the reference-trained classifier (scripts/semantic_reference.py), if present."""
    if not Path(path).exists():
        return None
    d = np.load(path)
    return {"xyz": d["xyz"], "label": d["label"], "conf": d["conf"].astype(np.float32),
            "classes": [str(c) for c in d["classes"]]}


def run_region_job(store_root: str, region_dict: dict, cfg_dict: dict, out_path: str,
                   global_levels: list | None = None) -> str:
    """Process-pool entry point; result is written to disk (checkpoint per region)."""
    from ..segmentation.semantic import semantic_lookup

    out = Path(out_path)
    if out.exists():
        return str(out)
    store = PointStore(store_root)
    cfg = ReconstructionConfig.from_dict(cfg_dict)
    region = Region(**region_dict)
    semantic = semantic_lookup(out.parent.parent / "semantic" / f"{region.id}.npz")
    fine = None
    if getattr(cfg, "furniture_model", "none") not in (None, "none"):
        fine = semantic_lookup(out.parent.parent / "semantic" / f"{region.id}.{cfg.furniture_model}.npz")
    ref_sem = load_ref_semantic(out.parent.parent / "semantic_ref" / f"{region.id}.npz")
    res = reconstruct_region(store, region, cfg, global_levels, semantic=semantic, fine_semantic=fine,
                             ref_semantic=ref_sem)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    tmp.replace(out)
    return str(out)
