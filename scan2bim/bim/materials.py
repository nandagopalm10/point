"""Material classification from the scan colour and the element class.

Each element gets a material class with a confidence and a source:
  * "rgb + class": a measured median scan colour of the element's surface is available and
    the class-specific colour rule matched
  * "class default": no usable colour evidence; the typical material of the class is used
    and the confidence is low
Colour rules work in HSV on the measured median colour.  They name broad material groups
(plaster/paint, brick, concrete, wood, clay tiles, sheet roofing ...): a scan colour cannot
distinguish e.g. paint from plaster, so the groups are named that way.
"""
from __future__ import annotations

import colorsys

from .model import BuildingModel, Element


def _hsv(rgb):
    r, g, b = (max(0, min(255, int(v))) / 255.0 for v in rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360.0, s, v


def _is_terracotta(h, s, v):
    return (h <= 30 or h >= 345) and s >= 0.35 and 0.25 <= v <= 0.85


def _is_wood(h, s, v):
    return 18 <= h <= 45 and 0.3 <= s <= 0.75 and 0.2 <= v <= 0.7


def _is_grey(s):
    return s < 0.12


def classify(el: Element) -> tuple[str, str, float, str]:
    """-> (material name, material class, confidence, source)."""
    c = el.category
    p = el.properties or {}
    rgb = p.get("colour_rgb")
    has = bool(rgb) and sum(rgb[:3]) > 30
    if c == "wall":
        if has:
            h, s, v = _hsv(rgb)
            if _is_terracotta(h, s, v) and v < 0.7:
                return "Brick", "brick", 0.55, "rgb + class"
            if _is_wood(h, s, v) and v < 0.55:
                return "Timber cladding", "wood", 0.45, "rgb + class"
            if _is_grey(s) and v < 0.55:
                return "Concrete / masonry (exposed)", "concrete", 0.45, "rgb + class"
            return "Plaster / paint finish", "plaster_paint", 0.55, "rgb + class"
        return "Plaster / paint finish", "plaster_paint", 0.3, "class default"
    if c == "roof":
        if has:
            h, s, v = _hsv(rgb)
            if _is_terracotta(h, s, v):
                return "Clay roof tiles", "roof_tiles", 0.6, "rgb + class"
            if _is_wood(h, s, v):
                return "Timber shingles", "wood", 0.4, "rgb + class"
            return "Roof sheet / tiles (grey)", "roof_tiles", 0.45, "rgb + class"
        return "Roof covering", "roof_tiles", 0.3, "class default"
    if c == "paving":
        if has:
            h, s, v = _hsv(rgb)
            if v < 0.3 and _is_grey(s):
                return "Asphalt", "asphalt", 0.5, "rgb + class"
            if _is_grey(s):
                return "Concrete paving", "concrete", 0.5, "rgb + class"
            return "Stone / sand paving", "stone", 0.45, "rgb + class"
        return "Paving", "paving", 0.3, "class default"
    if c == "terrain":
        if p.get("land_cover") == "lawn":
            return "Grass", "grass", 0.7, "land cover (rgb vegetation index)"
        return "Soil / planting", "soil", 0.5, "land cover"
    if c == "water":
        return "Water", "water", 0.6, "no laser returns (water)"
    if c in ("slab", "floor"):
        return "Concrete", "concrete", 0.35, "class default"
    if c == "ceiling":
        return "Plaster ceiling", "plaster_paint", 0.35, "class default"
    if c == "window":
        return "Glass + frame", "glass", 0.6, "class (glazing: few laser returns)"
    if c == "door":
        if p.get("opening_kind") == "gate":
            return "Metal gate", "metal", 0.4, "class default"
        return "Timber door", "wood", 0.3, "class default"
    if c in ("column", "beam"):
        if has:
            h, s, v = _hsv(rgb)
            if _is_wood(h, s, v):
                return "Timber", "wood", 0.45, "rgb + class"
        return "Concrete", "concrete", 0.3, "class default"
    if c in ("pipe", "duct", "cable_tray", "railing"):
        return "Metal", "metal", 0.35, "class default"
    if c == "furniture":
        return "Furniture (unspecified)", "furniture", 0.2, "class default"
    return el.material or "Unspecified", "unspecified", 0.1, "none"


def assign_materials(model: BuildingModel) -> dict:
    counts: dict[str, int] = {}
    for el in model.elements:
        if el.status == "rejected" or el.locked:
            continue
        name, cls, conf, src = classify(el)
        el.material = name
        el.properties = {**(el.properties or {}), "material_class": cls, "material_confidence": round(conf, 2),
                         "material_source": src}
        counts[cls] = counts.get(cls, 0) + 1
    return counts
