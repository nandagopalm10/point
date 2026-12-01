"""Evidence-based noise rejection, run after per-element validation.

Each rule keys on the scan evidence the validation stage just measured (``quality``) or on
the element's geometry relative to its building, never on the reference model.  Calibrated
against the user's reference model (``scripts/noise_audit.py``), each rule removes mostly
elements lying on no reference surface:

* unsupported shell walls: walls the outline regulariser inferred from no wall fragments
  ("0 fragments"), with no measurable coverage and almost no scan points on them.  Stubs
  from closing the footprint polygon.
* furniture-height floor patches: small learned floor layers 0.35 to 1.6 m above the
  building's main floor (table, bed and counter tops picked up as "floor").
* unsupported columns: column boxes with < 15 % surface coverage and few points on them.
* residual-cluster furniture boxes (generic clutter blobs).

Rejected elements keep their data in model.json (``status = "rejected"``,
``properties["rejected_reason"]``) and are left out of the IFC / Revit deliverables.
Locked (user-approved) elements and walls hosting openings are never touched.
"""
from __future__ import annotations

import math

def _method(e) -> str:
    return str((e.source or {}).get("method", ""))


def _wall_len(g) -> float:
    return math.hypot(g["end"][0] - g["start"][0], g["end"][1] - g["start"][1])


def _poly_area(outline) -> float:
    a = 0.0
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1]):
        a += x0 * y1 - x1 * y0
    return abs(a) / 2


def reject_noise(model, cfg=None) -> dict:
    wall_density = float(getattr(cfg, "noise_wall_min_density", 600.0))
    band = tuple(getattr(cfg, "noise_floor_band", (0.35, 1.6)))
    floor_max_area = float(getattr(cfg, "noise_floor_max_area", 20.0))
    col_cov, col_pts = 0.15, 1500

    live = [e for e in model.elements if e.status != "rejected" and not e.locked]
    hosts = {(e.relations or {}).get("host") for e in model.elements if e.category in ("door", "window")}

    # main floor height per building: largest floor slab not from the learned-patch completion
    main: dict[str, tuple[float, float]] = {}
    for e in live:
        g = e.geometry
        if e.category != "slab" or g.get("kind") != "polygon" or "z" not in g:
            continue
        m = _method(e)
        if m.startswith("learned floor") or "outside the footprint" in m:
            continue
        b = (e.properties or {}).get("building")
        a = _poly_area([tuple(p) for p in g["outline"]])
        if b and a > main.get(b, (0.0, 0.0))[1]:
            main[b] = (float(g["z"]), a)

    out: dict[str, list] = {}

    def reject(e, reason):
        e.status = "rejected"
        e.properties = dict(e.properties or {})
        e.properties["rejected_reason"] = reason
        out.setdefault(reason, []).append(e.id)

    for e in live:
        g, q = e.geometry, (e.quality or {})
        if e.category == "wall" and g.get("kind") == "wall":
            if e.id in hosts or (e.relations or {}).get("openings"):
                continue
            if "0 fragments" not in _method(e) or q.get("coverage") is not None:
                continue
            dens = (q.get("associated_points") or 0) / max(_wall_len(g) * float(g.get("height") or 0), 0.1)
            if dens < wall_density:
                reject(e, "unsupported shell wall")
        elif e.category == "slab" and _method(e).startswith("learned floor") and "z" in g:
            b = (e.properties or {}).get("building")
            if b not in main:
                continue
            dz = float(g["z"]) - main[b][0]
            if band[0] < dz < band[1] and _poly_area([tuple(p) for p in g["outline"]]) < floor_max_area:
                reject(e, "furniture-height floor patch")
        elif e.category == "column":
            cov = q.get("coverage")
            if cov is not None and cov < col_cov and (q.get("associated_points") or 0) < col_pts:
                reject(e, "unsupported column")
        elif e.category == "furniture" and _method(e).startswith("residual instance"):
            reject(e, "residual clutter box")
    return {k: len(v) for k, v in out.items()} | {"ids": out}
