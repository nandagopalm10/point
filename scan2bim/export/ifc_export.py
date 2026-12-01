"""IFC4 export of a BuildingModel with ifcopenshell.

Every element becomes an individual, typed IFC product with parametric swept-solid
geometry (no point-cloud meshes): walls carry axis + body representations and a
material layer set; doors/windows fill opening elements voiding their host wall;
spaces, coverings, roofs (IfcRoof aggregating IfcSlab ROOF planes), columns,
beams, stairs, MEP segments and proxies are contained in per-building storeys.
Original coordinates are preserved through the site placement / IfcMapConversion.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
import ifcopenshell
import ifcopenshell.api
import ifcopenshell.geom
import ifcopenshell.guid
import ifcopenshell.validate

from ..bim.model import CATEGORY_MAP, BuildingModel, Element

api = ifcopenshell.api.run


class IfcExporter:
    def __init__(self, model: BuildingModel, schema: str = "IFC4", export_unclassified: bool = False,
                 colour_scheme: str = "presentation"):
        self.m = model
        self.colour_scheme = colour_scheme
        self.export_unclassified = export_unclassified
        self.f = ifcopenshell.api.run("project.create_file", version=schema)
        self.schema = schema
        self.materials = {}
        self.storeys = {}       # (building, level_id) -> storey
        self.buildings = {}
        self.products = {}      # element id -> ifc product
        self.styles = {}        # quantised rgb -> IfcSurfaceStyle

    # ------------------------------------------------------------- helpers
    def _pt(self, xyz):
        return self.f.createIfcCartesianPoint([float(v) for v in xyz])

    def _dir(self, xyz):
        v = np.asarray(xyz, float)
        v = v / (np.linalg.norm(v) or 1.0)
        return self.f.createIfcDirection([float(x) for x in v])

    def _axis3(self, origin=(0, 0, 0), z=(0, 0, 1), x=(1, 0, 0)):
        return self.f.createIfcAxis2Placement3D(self._pt(origin), self._dir(z), self._dir(x))

    def _placement(self, origin=(0, 0, 0), z=(0, 0, 1), x=(1, 0, 0), rel=None):
        return self.f.createIfcLocalPlacement(rel, self._axis3(origin, z, x))

    def _poly_profile(self, pts2d):
        pts = [self.f.createIfcCartesianPoint([float(a), float(b)]) for a, b in pts2d]
        pts.append(pts[0])
        return self.f.createIfcArbitraryClosedProfileDef("AREA", None, self.f.createIfcPolyline(pts))

    def _extrusion(self, profile, depth, position=None, direction=(0, 0, 1)):
        return self.f.createIfcExtrudedAreaSolid(profile, position or self._axis3(), self._dir(direction),
                                                 float(depth))

    def _shape(self, items, rep_type="SweptSolid", ident="Body", ctx=None):
        rep = self.f.createIfcShapeRepresentation(ctx or self.body, ident, rep_type, items)
        return self.f.createIfcProductDefinitionShape(None, None, [rep])

    def _material(self, name: str):
        if name not in self.materials:
            self.materials[name] = api("material.add_material", self.f, name=name)
        return self.materials[name]

    def _product(self, ifc_class, name, placement, shape, predefined=None, tag=None):
        p = api("root.create_entity", self.f, ifc_class=ifc_class, name=name,
                predefined_type=predefined)
        p.ObjectPlacement = placement
        p.Representation = shape
        if tag and hasattr(p, "Tag"):
            p.Tag = tag
        return p

    DEFAULT_RGB = {"wall": (224, 214, 150), "roof": (110, 114, 124), "door": (140, 90, 45), "window": (45, 62, 170),
                   "slab": (160, 165, 172), "paving": (214, 189, 143), "terrain": (128, 148, 108),
                   "ceiling": (238, 238, 238), "column": (217, 199, 166), "beam": (200, 176, 138)}

    def _style_for(self, rgb):
        key = tuple(int(v) for v in rgb) if self.colour_scheme == "presentation" else \
            tuple(int(v) // 16 * 16 + 8 for v in rgb)
        if key not in self.styles:
            col = self.f.createIfcColourRgb(None, *(k / 255.0 for k in key))
            shading = self.f.createIfcSurfaceStyleRendering(col, 0.0, None, None, None, None, None, None, "FLAT")
            self.styles[key] = self.f.createIfcSurfaceStyle(f"Scan colour {key}", "BOTH", [shading])
        return self.styles[key]

    # architectural presentation palette (Revit-style shaded view): one material colour per
    # element type, independent of scan lighting.  (item colours for multi-part elements)
    PRESENTATION = {"wall": [(236, 232, 118)], "roof": [(86, 90, 100)], "terrain": [(98, 104, 116)], "vegetation": [(92, 112, 88)], "chimney": [(150, 120, 100)], "floor_finish": [(176, 178, 182)],
                    "paving": [(212, 184, 138)], "water": [(44, 46, 52)], "slab": [(150, 152, 156)],
                    "floor": [(150, 152, 156)], "ceiling": [(236, 236, 236)],
                    "window": [(28, 48, 168), (70, 84, 110)], "door": [(98, 66, 40), (150, 106, 64)],
                    "column": [(226, 214, 186)], "beam": [(196, 170, 130)], "stair": [(160, 160, 160)],
                    "railing": [(70, 70, 70)], "furniture": [(170, 140, 105)], "space": [(200, 220, 240)]}

    def _apply_style(self, product, el: Element):
        """Presentation palette (default) or the measured median scan colour of the element."""
        if product.Representation is None:
            return
        if self.colour_scheme == "presentation" and (el.properties or {}).get("opening_kind") == "gate":
            cols = [(46, 46, 50), (64, 64, 70)]
        elif self.colour_scheme == "presentation" and el.category in self.PRESENTATION:
            cols = self.PRESENTATION[el.category]
        else:
            rgb = (el.properties or {}).get("colour_rgb") or self.DEFAULT_RGB.get(el.category)
            if not rgb:
                return
            cols = [rgb]
        styles = [self._style_for(c) for c in cols]
        for rep in product.Representation.Representations:
            if rep.RepresentationIdentifier != "Body":
                continue
            for i, item in enumerate(rep.Items):
                # windows / doors: items after the infill are further frame members
                k = 0 if (el.category in ("window", "door") and i >= 2 and len(styles) == 2) else min(i, len(styles) - 1)
                if el.category == "door" and i >= 1:
                    k = min(1, len(styles) - 1)
                self.f.createIfcStyledItem(item, [styles[k]], None)

    def _psets(self, product, el: Element):
        q = {"Scan2BIM_Id": el.id, "Category": el.category, "Status": el.status,
             "Confidence": float(round(el.confidence, 4)), "LOD": int(el.lod),
             "Locked": bool(el.locked)}
        if el.classification_confidence is not None:
            q["ClassificationConfidence"] = float(round(el.classification_confidence, 4))
        for k, v in (el.source or {}).items():
            if isinstance(v, (int, float, str, bool)):
                q[f"Source_{k}"] = v
        for k, v in (el.quality or {}).items():
            if isinstance(v, (int, float, str, bool)) and v is not None:
                q[f"Quality_{k}"] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
        ps = api("pset.add_pset", self.f, product=product, name="Scan2BIM_Reconstruction")
        api("pset.edit_pset", self.f, pset=ps, properties=q)
        props = {k: v for k, v in (el.properties or {}).items()
                 if isinstance(v, (int, float, str, bool)) and not isinstance(v, type(None))}
        common = {}
        if el.category == "wall":
            common = {"IsExternal": bool(props.pop("IsExternal", False))}
            ps2 = api("pset.add_pset", self.f, product=product, name="Pset_WallCommon")
            api("pset.edit_pset", self.f, pset=ps2, properties=common)
        if props:
            ps3 = api("pset.add_pset", self.f, product=product, name="Scan2BIM_Properties")
            api("pset.edit_pset", self.f, pset=ps3, properties=props)
        self._quantities(product, el)

    def _quantities(self, product, el: Element):
        """IFC4 base quantity sets (Qto_*BaseQuantities) computed from the element geometry."""
        g = el.geometry or {}
        c = el.category
        q, name = {}, None
        try:
            if c == "wall":
                L = float(np.linalg.norm(np.subtract(g["end"], g["start"])))
                H, T = float(g["height"]), float(g["thickness"])
                prof = g.get("top_profile")
                gross = float(np.trapezoid([z for _, z in prof], [s for s, _ in prof])) if prof and len(prof) > 1 \
                    else L * H
                ops = sum(float(o.geometry["width"]) * float(o.geometry["height"])
                          for o in self.m.elements if o.category in ("door", "window")
                          and (o.geometry or {}).get("host") == el.id)
                name = "Qto_WallBaseQuantities"
                q = {"Length": L, "Height": H, "Width": T, "GrossSideArea": gross,
                     "NetSideArea": max(gross - ops, 0.0), "GrossVolume": gross * T, "NetVolume": max(gross - ops, 0.0) * T}
            elif c in ("ceiling", "paving") and g.get("kind") == "plane_polygon":
                V = np.asarray(g["vertices"], float)
                area = 0.5 * float(np.linalg.norm(sum(np.cross(V[i], V[(i + 1) % len(V)]) for i in range(len(V)))))
                name = "Qto_SlabBaseQuantities" if c == "paving" else "Qto_CoveringBaseQuantities"
                q = {"GrossArea": area, "NetArea": area, "Width": float(g.get("thickness") or 0.02)}
            elif c in ("slab", "floor", "paving", "ceiling", "space", "floor_finish") and g.get("outline"):
                poly = Polygon(g["outline"]).buffer(0)
                A, P, T = float(poly.area), float(poly.length), float(g.get("thickness") or 0.0)
                if c == "space":
                    name = "Qto_SpaceBaseQuantities"
                    q = {"NetFloorArea": A, "GrossFloorArea": A, "GrossPerimeter": P, "Height": T, "GrossVolume": A * T}
                elif c in ("ceiling", "floor_finish"):
                    name = "Qto_CoveringBaseQuantities"
                    q = {"GrossArea": A, "NetArea": A, "Width": T}
                else:
                    name = "Qto_SlabBaseQuantities"
                    q = {"GrossArea": A, "NetArea": A, "Perimeter": P, "Width": T, "GrossVolume": A * T, "NetVolume": A * T}
            elif c == "roof" and g.get("vertices"):
                V = np.asarray(g["vertices"], float)
                n = np.asarray(g["normal"], float)
                n /= np.linalg.norm(n)
                area = 0.5 * float(np.linalg.norm(sum(np.cross(V[i], V[(i + 1) % len(V)]) for i in range(len(V)))))
                name = "Qto_SlabBaseQuantities"
                q = {"GrossArea": area, "NetArea": area, "Width": float(g.get("thickness") or 0.15),
                     "GrossVolume": area * float(g.get("thickness") or 0.15)}
            elif c in ("door", "window"):
                W, H = float(g["width"]), float(g["height"])
                name = "Qto_DoorBaseQuantities" if c == "door" else "Qto_WindowBaseQuantities"
                q = {"Width": W, "Height": H, "Area": W * H}
            elif c == "column" and g.get("kind") == "column":
                H = float(g["height"])
                if g.get("profile") == "circle" and g.get("diameter"):
                    A = float(np.pi * (g["diameter"] / 2) ** 2)
                else:
                    A = float(g["width"]) * float(g["depth"])
                name = "Qto_ColumnBaseQuantities"
                q = {"Length": H, "CrossSectionArea": A, "GrossVolume": A * H}
            elif c == "beam" and g.get("kind") == "linear":
                L = float(np.linalg.norm(np.subtract(g["end"], g["start"])))
                A = float(g.get("width", 0.1)) * float(g.get("height", 0.1))
                name = "Qto_BeamBaseQuantities"
                q = {"Length": L, "CrossSectionArea": A, "GrossVolume": A * L}
        except (KeyError, TypeError, ValueError):
            return
        if name and q:
            qto = api("pset.add_qto", self.f, product=product, name=name)
            api("pset.edit_qto", self.f, qto=qto, properties={k: float(round(v, 6)) for k, v in q.items()})

    # ------------------------------------------------------------- spatial
    def _setup(self):
        m = self.m
        self.project = api("root.create_entity", self.f, ifc_class="IfcProject", name=m.project_name)
        units = [api("unit.add_si_unit", self.f, unit_type=t) for t in
                 ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT", "PLANEANGLEUNIT")]
        api("unit.assign_unit", self.f, units=units)
        self.model_ctx = api("context.add_context", self.f, context_type="Model")
        self.body = api("context.add_context", self.f, context_type="Model", context_identifier="Body",
                        target_view="MODEL_VIEW", parent=self.model_ctx)
        self.axis_ctx = api("context.add_context", self.f, context_type="Model", context_identifier="Axis",
                            target_view="GRAPH_VIEW", parent=self.model_ctx)
        self.site = api("root.create_entity", self.f, ifc_class="IfcSite", name="Site")
        api("aggregate.assign_object", self.f, relating_object=self.project, products=[self.site])
        off = [float(v) for v in m.offset]
        if m.crs_epsg or m.crs_wkt:
            # georeferenced: local engineering coordinates + map conversion to the source CRS
            self.site.ObjectPlacement = self._placement()
            crs = self.f.createIfcProjectedCRS(Name=f"EPSG:{m.crs_epsg}" if m.crs_epsg else "Source CRS",
                                               Description=(m.crs_wkt or "")[:250] or None)
            self.f.createIfcMapConversion(self.model_ctx, crs, off[0], off[1], off[2], None, None, None)
        else:
            # no CRS: keep the scan's original coordinates in the site placement
            self.site.ObjectPlacement = self._placement(off)
        buildings = sorted({(e.properties or {}).get("building") for e in m.elements
                            if (e.properties or {}).get("building") and not (e.properties or {}).get("site_wall")})
        for b in buildings:
            bld = api("root.create_entity", self.f, ifc_class="IfcBuilding", name=f"{m.building_name} {b}")
            bld.ObjectPlacement = self._placement(rel=self.site.ObjectPlacement)
            api("aggregate.assign_object", self.f, relating_object=self.site, products=[bld])
            self.buildings[b] = bld
        levels = {lv.id: lv for lv in m.levels}
        used = defaultdict(set)
        for e in m.elements:
            b = (e.properties or {}).get("building")
            if b in self.buildings and e.level_id:
                used[b].add(e.level_id)
        for b, lids in used.items():
            storeys = []
            for lid in sorted(lids, key=lambda x: levels[x].elevation if x in levels else 0):
                lv = levels.get(lid)
                elev = lv.elevation if lv else 0.0
                st = api("root.create_entity", self.f, ifc_class="IfcBuildingStorey",
                         name=lv.name if lv else lid)
                st.Elevation = float(elev)
                st.ObjectPlacement = self._placement((0, 0, 0), rel=self.buildings[b].ObjectPlacement)
                storeys.append(st)
                self.storeys[(b, lid)] = st
            api("aggregate.assign_object", self.f, relating_object=self.buildings[b], products=storeys)

    def _container(self, el: Element):
        b = (el.properties or {}).get("building")
        st = self.storeys.get((b, el.level_id))
        if st is not None:
            return st
        if b in self.buildings:
            return self.buildings[b]
        return self.site

    def _contain(self, product, el):
        api("spatial.assign_container", self.f, relating_structure=self._container(el), products=[product])

    def _rel_placement(self, el):
        c = self._container(el)
        return c.ObjectPlacement

    # ------------------------------------------------------------- elements
    def _tree(self, el: Element):
        """Tree: trunk cylinder + crown ellipsoid (triangulated), from the measured position,
        height, crown base and crown diameter."""
        g = el.geometry
        x, y = g["position"]
        z0, h, cb, cd = float(g["base_z"]), float(g["height"]), float(g["crown_base"]), float(g["crown_diameter"])
        pl = self._placement((x, y, z0), rel=self.site.ObjectPlacement)
        trunk = self._extrusion(self.f.createIfcCircleProfileDef("AREA", None, None, float(g["trunk_diameter"]) / 2),
                                max(cb, 0.3))
        # ellipsoid crown: centre between crown base and top
        rz = max((h - cb) / 2, 0.25)
        rxy = max(cd / 2, 0.3)
        cz = cb + rz
        nu, nv = 12, 7
        V = [[0.0, 0.0, cz + rz]]
        for i in range(1, nv):
            th = np.pi * i / nv
            for j in range(nu):
                ph = 2 * np.pi * j / nu
                V.append([rxy * np.sin(th) * np.cos(ph), rxy * np.sin(th) * np.sin(ph), cz + rz * np.cos(th)])
        V.append([0.0, 0.0, cz - rz])
        F = []
        for j in range(nu):
            F.append([1, 2 + j, 2 + (j + 1) % nu])
        for i in range(nv - 2):
            a0, b0 = 2 + i * nu, 2 + (i + 1) * nu
            for j in range(nu):
                a, b = a0 + j, a0 + (j + 1) % nu
                c, d = b0 + j, b0 + (j + 1) % nu
                F += [[a, c, b], [b, c, d]]
        last = len(V)
        base = 2 + (nv - 2) * nu
        for j in range(nu):
            F.append([base + j, last, base + (j + 1) % nu])
        pts = self.f.create_entity("IfcCartesianPointList3D", CoordList=[[float(v) for v in p] for p in V])
        crown = self.f.create_entity("IfcTriangulatedFaceSet", Coordinates=pts, Closed=True, CoordIndex=F)
        body_sweep = self.f.createIfcShapeRepresentation(self.body, "Body", "SweptSolid", [trunk])
        body_tess = self.f.createIfcShapeRepresentation(self.body, "Body", "Tessellation", [crown])
        shape = self.f.createIfcProductDefinitionShape(None, None, [body_sweep, body_tess])
        p = self._product("IfcGeographicElement", el.name or "Tree", pl, shape, "USERDEFINED", el.id)
        p.ObjectType = "TREE"
        return p

    def _curved_wall(self, el: Element):
        """Circular-arc wall: annular-sector profile extruded to the wall height, centre arc as
        the wall axis (2 deg chords: sagitta r * 1.5e-4)."""
        from ..reconstruct.curved import arc_points
        g = el.geometry
        cv, t, h = g["curve"], float(g["thickness"]), float(g["height"])
        outer = arc_points(cv, cv["radius"] + t / 2)
        inner = arc_points(cv, cv["radius"] - t / 2)[::-1]
        ring = [tuple(map(float, p)) for p in np.vstack((outer, inner))]
        pl = self._placement((0, 0, g["base_z"]), rel=self._rel_placement(el))
        axis_pts = arc_points(cv)
        axis = self.f.createIfcShapeRepresentation(self.axis_ctx, "Axis", "Curve2D", [
            self.f.createIfcPolyline([self.f.createIfcCartesianPoint([float(x), float(y)]) for x, y in axis_pts])])
        solid = self._extrusion(self._poly_profile(ring), h)
        body = self.f.createIfcShapeRepresentation(self.body, "Body", "SweptSolid", [solid])
        shape = self.f.createIfcProductDefinitionShape(None, None, [axis, body])
        w = self._product("IfcWall", el.name or "Curved wall", pl, shape, "STANDARD", el.id)
        mat = self._material(el.material or "Generic wall")
        api("material.assign_material", self.f, products=[w], material=mat)
        return w

    def _wall(self, el: Element):
        g = el.geometry
        if g.get("curve"):
            return self._curved_wall(el)
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-4:
            return None
        x = np.r_[(b - a) / L, 0]
        t = float(g["thickness"])
        h = float(g["height"])
        pl = self._placement((a[0], a[1], g["base_z"]), (0, 0, 1), x, rel=self._rel_placement(el))
        axis = self.f.createIfcShapeRepresentation(self.axis_ctx, "Axis", "Curve2D", [
            self.f.createIfcPolyline([self.f.createIfcCartesianPoint([0.0, 0.0]),
                                      self.f.createIfcCartesianPoint([L, 0.0])])])
        prof = g.get("top_profile")
        if prof:
            # elevation profile in the wall's XZ plane, extruded through the thickness
            pts = [(0.0, 0.0), (L, 0.0)] + [(min(max(s, 0.0), L), max(z, 0.05)) for s, z in reversed(prof)]
            dedup = []
            for p in pts:
                if not dedup or np.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 1e-4:
                    dedup.append(p)
            solid = self._extrusion(self._poly_profile(dedup), t,
                                    self._axis3((0, t / 2, 0), (0, -1, 0), (1, 0, 0)), (0, 0, 1))
        else:
            rect = self._poly_profile([(0, -t / 2), (L, -t / 2), (L, t / 2), (0, t / 2)])
            solid = self._extrusion(rect, h)
        body = self.f.createIfcShapeRepresentation(self.body, "Body", "SweptSolid", [solid])
        shape = self.f.createIfcProductDefinitionShape(None, None, [axis, body])
        w = self._product("IfcWall", el.name or "Wall", pl, shape, "STANDARD", el.id)
        mat = self._material(el.material or "Generic wall")
        lset = api("material.add_material_set", self.f, name=f"Wall {t*1000:.0f} mm", set_type="IfcMaterialLayerSet")
        layer = api("material.add_layer", self.f, layer_set=lset, material=mat)
        layer.LayerThickness = t
        usage = api("material.assign_material", self.f, products=[w], type="IfcMaterialLayerSetUsage",
                    material=lset)
        try:
            usage = usage[0] if isinstance(usage, (list, tuple)) else usage
            usage.OffsetFromReferenceLine = -t / 2
        except Exception:
            pass
        return w

    def _opening(self, el: Element):
        g = el.geometry
        host = self.products.get(g.get("host"))
        host_el = self.m.get(g.get("host"))
        if host is None or host_el is None:
            return None
        hg = host_el.geometry
        t = float(hg["thickness"])
        w, h = float(g["width"]), float(g["height"])
        off, sill = float(g["offset"]), float(g["sill"])
        rect = self._poly_profile([(0, -t / 2 - 0.05), (w, -t / 2 - 0.05), (w, t / 2 + 0.05), (0, t / 2 + 0.05)])
        opl = self._placement((off, 0, sill), rel=host.ObjectPlacement)
        op = self._product("IfcOpeningElement", f"Opening {el.id}", opl,
                           self._shape([self._extrusion(rect, h)]), "OPENING")
        api("feature.add_feature", self.f, feature=op, element=host)
        cls = "IfcDoor" if el.category == "door" else "IfcWindow"
        fpl = self._placement((off, 0, sill), rel=host.ObjectPlacement)
        items = self._frame_items(w, h, t, door=cls == "IfcDoor", mullions=g.get("mullions") or [],
                                  transoms=g.get("transoms") or [], leaves=int(g.get("leaves") or 1))
        kind = "GATE" if (el.properties or {}).get("opening_kind") == "gate" else "DOOR"
        fill = self._product(cls, el.name or cls[3:], fpl, self._shape(items),
                             kind if cls == "IfcDoor" else "WINDOW", el.id)
        fill.OverallWidth = w
        fill.OverallHeight = h
        api("feature.add_filling", self.f, opening=op, element=fill)
        return fill

    def _xz_solid(self, outer, depth, y_center, holes=()):
        """Profile drawn in the wall's elevation plane (s, z), extruded through the wall (y)."""
        pts = [self.f.createIfcCartesianPoint([float(a), float(b)]) for a, b in outer]
        pts.append(pts[0])
        if holes:
            voids = []
            for hole in holes:
                hp = [self.f.createIfcCartesianPoint([float(a), float(b)]) for a, b in hole]
                hp.append(hp[0])
                voids.append(self.f.createIfcPolyline(hp))
            prof = self.f.createIfcArbitraryProfileDefWithVoids("AREA", None, self.f.createIfcPolyline(pts), voids)
        else:
            prof = self.f.createIfcArbitraryClosedProfileDef("AREA", None, self.f.createIfcPolyline(pts))
        return self._extrusion(prof, depth, self._axis3((0, y_center + depth / 2, 0), (0, -1, 0), (1, 0, 0)),
                               (0, 0, 1))

    def _frame_items(self, w, h, wall_t, door=False, frame=0.06, mullions=(), transoms=(), leaves=1, bar=0.05):
        """Lining frame + glazing (window) or frame + leaf/leaves (door), sized from the measured
        opening.  Measured glazing bars (mullions, transoms) become frame members.  Item order:
        [frame, glass/leaf, extra members...] (styled frame, infill, frame)."""
        f = min(frame, w / 4, h / 4)
        depth = min(0.08, wall_t)
        outer = [(0, 0), (w, 0), (w, h), (0, h)]
        if door:
            # three-sided frame (no threshold) and 40 mm leaves set in it
            frame_solid = self._xz_solid([(0, 0), (f, 0), (f, h - f), (w - f, h - f), (w - f, 0), (w, 0),
                                          (w, h), (0, h)], depth, 0.0)
            items = [frame_solid]
            if leaves >= 2:
                mid = w / 2
                gap = 0.003
                items.append(self._xz_solid([(f, 0.0), (mid - gap, 0.0), (mid - gap, h - f), (f, h - f)],
                                            min(0.04, depth), 0.0))
                items.append(self._xz_solid([(mid + gap, 0.0), (w - f, 0.0), (w - f, h - f), (mid + gap, h - f)],
                                            min(0.04, depth), 0.0))
            else:
                items.append(self._xz_solid([(f, 0.0), (w - f, 0.0), (w - f, h - f), (f, h - f)],
                                            min(0.04, depth), 0.0))
            return items
        inner = [(f, f), (w - f, f), (w - f, h - f), (f, h - f)]
        frame_solid = self._xz_solid(outer, depth, 0.0, holes=[inner])
        glass = self._xz_solid(inner, 0.01, 0.0)
        items = [frame_solid, glass]
        bd = depth * 0.75
        for m in mullions:
            if f + bar < m < w - f - bar:
                items.append(self._xz_solid([(m - bar / 2, f), (m + bar / 2, f), (m + bar / 2, h - f),
                                             (m - bar / 2, h - f)], bd, 0.0))
        for t_ in transoms:
            if f + bar < t_ < h - f - bar:
                items.append(self._xz_solid([(f, t_ - bar / 2), (w - f, t_ - bar / 2), (w - f, t_ + bar / 2),
                                             (f, t_ + bar / 2)], bd, 0.0))
        return items

    def _polygon_extrusion(self, el: Element, ifc_class, predefined, top_at_z=True):
        g = el.geometry
        outline = g["outline"]
        if len(outline) < 3:
            return None
        th = float(g.get("thickness") or 0.02)
        z0 = float(g["z"]) - (th if top_at_z else 0.0)
        pl = self._placement((0, 0, z0), rel=self._rel_placement(el))
        solid = self._extrusion(self._poly_profile(outline), th)
        return self._product(ifc_class, el.name or ifc_class[3:], pl, self._shape([solid]), predefined, el.id)

    def _roof_plane(self, el: Element, ifc_class: str = "IfcSlab", predefined: str = "ROOF", name: str | None = None):
        g = el.geometry
        V = np.asarray(g["vertices"], float)
        if len(V) < 3:
            return None
        n = np.asarray(g["normal"], float)
        n = n / np.linalg.norm(n)
        o = V[0]
        xdir = V[1] - V[0]
        xdir -= n * (xdir @ n)
        xdir /= np.linalg.norm(xdir) or 1.0
        ydir = np.cross(n, xdir)
        pts2 = [((p - o) @ xdir, (p - o) @ ydir) for p in V]
        th = float(g.get("thickness") or 0.15)
        pl = self._placement(o, n, xdir, rel=self._rel_placement(el))
        solid = self._extrusion(self._poly_profile(pts2), th, direction=(0, 0, -1))
        return self._product(ifc_class, name or el.name or "Roof plane", pl, self._shape([solid]), predefined, el.id)

    def _mesh_slab(self, el: Element):
        g = el.geometry
        V = np.asarray(g["vertices"], float)
        F = np.asarray(g["faces"], int) + 1
        pl = self.f.create_entity("IfcCartesianPointList3D", CoordList=[[float(x) for x in v] for v in V])
        tfs = self.f.create_entity("IfcTriangulatedFaceSet", Coordinates=pl, Closed=True,
                                   CoordIndex=[[int(i) for i in f] for f in F])
        shape = self._shape([tfs], rep_type="Tessellation")
        return self._product("IfcSlab", el.name or "Site floor", self._placement(rel=self.site.ObjectPlacement),
                             shape, "FLOOR", el.id)

    def _terrain(self, el: Element):
        g = el.geometry
        V = np.asarray(g["vertices"], float)
        F = np.asarray(g["faces"], int) + 1
        pl = self.f.create_entity("IfcCartesianPointList3D", CoordList=[[float(x) for x in v] for v in V])
        tfs = self.f.create_entity("IfcTriangulatedFaceSet", Coordinates=pl, Closed=False,
                                   CoordIndex=[[int(i) for i in f] for f in F])
        shape = self._shape([tfs], rep_type="Tessellation")
        return self._product("IfcGeographicElement", el.name or "Terrain", self._placement(rel=self.site.ObjectPlacement),
                             shape, "TERRAIN", el.id)

    def _column(self, el: Element):
        g = el.geometry
        pl = self._placement((g["center"][0], g["center"][1], g["base_z"]),
                             (0, 0, 1), (math.cos(g.get("rotation", 0)), math.sin(g.get("rotation", 0)), 0),
                             rel=self._rel_placement(el))
        if g.get("profile") == "circle" and g.get("diameter"):
            prof = self.f.createIfcCircleProfileDef("AREA", None, None, float(g["diameter"]) / 2)
        else:
            wd, dp = float(g["width"]), float(g["depth"])
            prof = self.f.createIfcRectangleProfileDef("AREA", None, None, wd, dp)
        return self._product("IfcColumn", el.name or "Column", pl, self._shape([self._extrusion(prof, g["height"])]),
                             "COLUMN", el.id)

    def _linear(self, el: Element, ifc_class, predefined):
        g = el.geometry
        a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-3:
            return None
        d = (b - a) / L
        ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        x = np.cross(ref, d)
        x /= np.linalg.norm(x)
        pl = self._placement(a, d, x, rel=self._rel_placement(el))
        if g.get("profile") == "circle":
            prof = self.f.createIfcCircleProfileDef("AREA", None, None, max(float(g.get("diameter") or 0.05) / 2, 0.005))
        else:
            prof = self.f.createIfcRectangleProfileDef("AREA", None, None, float(g.get("width") or 0.2),
                                                       float(g.get("height") or 0.3))
        return self._product(ifc_class, el.name or ifc_class[3:], pl, self._shape([self._extrusion(prof, L)]),
                             predefined, el.id)

    def _box(self, el: Element, ifc_class, predefined):
        g = el.geometry
        cx, cy, cz = g["center"]
        sx, sy, sz = (max(float(v), 0.01) for v in g["size"])
        r = float(g.get("rotation", 0.0))
        pl = self._placement((cx, cy, cz - sz / 2), (0, 0, 1), (math.cos(r), math.sin(r), 0),
                             rel=self._rel_placement(el))
        parts = g.get("parts")
        if parts:
            # measured component boxes (plates, legs, back), placed relative to the object
            items = []
            for q in parts:
                qx, qy, qz = q["center"]
                ux, uy, uz = (max(float(v), 0.01) for v in q["size"])
                d = np.array([qx - cx, qy - cy])
                lx, ly = d @ [math.cos(r), math.sin(r)], d @ [-math.sin(r), math.cos(r)]
                pos = self._axis3((float(lx), float(ly), float(qz - uz / 2 - (cz - sz / 2))), (0, 0, 1), (1, 0, 0))
                prof = self.f.createIfcRectangleProfileDef("AREA", None, None, ux, uy)
                items.append(self._extrusion(prof, uz, pos))
            return self._product(ifc_class, el.name or ifc_class[3:], pl, self._shape(items), predefined, el.id)
        prof = self.f.createIfcRectangleProfileDef("AREA", None, None, sx, sy)
        return self._product(ifc_class, el.name or ifc_class[3:], pl, self._shape([self._extrusion(prof, sz)]),
                             predefined, el.id)

    def _stair(self, el: Element):
        g = el.geometry
        d = np.asarray(g["direction"], float)
        d /= np.linalg.norm(d)
        x = np.r_[d, 0]
        pl = self._placement((g["start"][0], g["start"][1], g["base_z"]), (0, 0, 1), x, rel=self._rel_placement(el))
        items = []
        w, r, t = float(g["width"]), float(g["riser"]), float(g["tread"])
        for i in range(int(g["riser_count"]) - 1):
            prof = self.f.createIfcRectangleProfileDef(
                "AREA", None, self.f.createIfcAxis2Placement2D(
                    self.f.createIfcCartesianPoint([i * t + t / 2, 0.0]), None), t, w)
            items.append(self._extrusion(prof, (i + 1) * r))
        stair = self._product("IfcStair", el.name or "Stair", pl, None, "STRAIGHT_RUN_STAIR", el.id)
        fl = self._product("IfcStairFlight", "Flight", self._placement(rel=pl), self._shape(items), "STRAIGHT", None)
        fl.NumberOfRisers = int(g["riser_count"])
        fl.NumberOfTreads = int(g["riser_count"]) - 1
        fl.RiserHeight = r
        fl.TreadLength = t
        api("aggregate.assign_object", self.f, relating_object=stair, products=[fl])
        return stair

    # ------------------------------------------------------------- driver
    def export(self, path: str | Path) -> dict:
        self._setup()
        order = ["terrain", "water", "vegetation", "paving", "wall", "slab", "floor", "ceiling", "space", "column", "beam", "stair", "railing",
                 "furniture", "equipment", "pipe", "duct", "cable_tray", "unclassified", "roof", "door", "window"]
        elems = sorted((e for e in self.m.elements if e.status != "rejected"
                        and (self.export_unclassified or e.category != "unclassified")),
                       key=lambda e: order.index(e.category) if e.category in order else 99)
        roofs_by_building = defaultdict(list)
        skipped = []
        for el in elems:
            try:
                p = self._make(el)
            except Exception as exc:  # report precisely; never silently drop
                skipped.append({"id": el.id, "category": el.category, "error": f"{type(exc).__name__}: {exc}"})
                continue
            if p is None:
                skipped.append({"id": el.id, "category": el.category, "error": "degenerate geometry"})
                continue
            self.products[el.id] = p
            if el.category == "roof":
                roofs_by_building[(el.properties or {}).get("building")].append((p, el))
            elif el.category not in ("door", "window"):
                if el.category == "space":
                    api("aggregate.assign_object", self.f, relating_object=self._container(el), products=[p])
                else:
                    self._contain(p, el)
            else:
                self._contain(p, el)
            self._psets(p, el)
            self._apply_style(p, el)
            if el.material and el.category != "wall":
                api("material.assign_material", self.f, products=[p], material=self._material(el.material))
        for b, parts in roofs_by_building.items():
            first = parts[0][1]
            roof = api("root.create_entity", self.f, ifc_class="IfcRoof", name=f"Roof {b}")
            roof.ObjectPlacement = self._placement(rel=self._rel_placement(first))
            api("aggregate.assign_object", self.f, relating_object=roof, products=[p for p, _ in parts])
            self._contain(roof, first)
        # space boundaries (room -> bounding walls)
        for el in elems:
            if el.category == "space" and el.id in self.products:
                for wid in (el.relations or {}).get("bounded_by", []):
                    if wid in self.products:
                        self.f.createIfcRelSpaceBoundary(
                            ifcopenshell.guid.new(), None, None, None, self.products[el.id],
                            self.products[wid], None, "PHYSICAL", "NOTDEFINED")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f.write(str(path))
        return {"path": str(path), "products": len(self.products), "skipped": skipped,
                "schema": self.schema}

    def _make(self, el: Element):
        c = el.category
        if c == "wall":
            return self._wall(el)
        if c in ("door", "window"):
            return self._opening(el)
        if c in ("slab", "floor"):
            if (el.geometry or {}).get("kind") == "mesh":       # ground-following site floor
                return self._mesh_slab(el)
            return self._polygon_extrusion(el, "IfcSlab", "FLOOR")
        if c == "paving":
            if (el.geometry or {}).get("kind") == "plane_polygon":       # sloped road / paving plane
                p = self._roof_plane(el, "IfcSlab", "USERDEFINED", el.name or "Road / paving")
            else:
                p = self._polygon_extrusion(el, "IfcSlab", "USERDEFINED")
            if p is not None:
                p.ObjectType = "PAVING"
            return p
        if c == "terrain":
            return self._terrain(el)
        if c == "vegetation" and (el.geometry or {}).get("kind") == "tree":
            return self._tree(el)
        if c == "water":
            p = self._polygon_extrusion(el, "IfcGeographicElement", "USERDEFINED")
            if p is not None:
                p.ObjectType = "WATER"
            return p
        if c == "ceiling":
            if (el.geometry or {}).get("kind") == "plane_polygon":     # sloped ceiling (roof lining)
                return self._roof_plane(el, "IfcCovering", "CEILING", el.name or "Sloped ceiling")
            return self._polygon_extrusion(el, "IfcCovering", "CEILING", top_at_z=False)
        if c == "floor_finish":
            return self._polygon_extrusion(el, "IfcCovering", "FLOORING")
        if c == "space":
            return self._polygon_extrusion(el, "IfcSpace", "INTERNAL", top_at_z=False)
        if c == "roof":
            return self._roof_plane(el)
        if c == "column":
            return self._column(el) if el.geometry.get("kind") == "column" else self._box(el, "IfcColumn", "COLUMN")
        if c in ("beam", "pipe", "duct", "cable_tray") and el.geometry.get("kind") == "linear":
            cls, pre = CATEGORY_MAP[c][0], CATEGORY_MAP[c][1]
            return self._linear(el, cls, pre)
        if c == "stair":
            return self._stair(el)
        cls, pre = CATEGORY_MAP.get(c, CATEGORY_MAP["unclassified"])[:2]
        if el.geometry.get("kind") == "box":
            return self._box(el, cls, pre)
        return None


def validate_ifc(path: str | Path, geometry_sample: int = 400) -> dict:
    """Schema validation (ifcopenshell.validate) + geometry kernel check on a sample of products."""
    f = ifcopenshell.open(str(path))
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(f, logger)
    errors = [s for s in logger.statements if s.get("level", "").upper() in ("ERROR", "CRITICAL")]
    settings = ifcopenshell.geom.settings()
    products = [p for p in f.by_type("IfcProduct") if p.Representation is not None]
    rng = np.random.default_rng(0)
    sample = [products[i] for i in rng.choice(len(products), min(geometry_sample, len(products)), replace=False)] \
        if products else []
    geom_fail = []
    for p in sample:
        try:
            ifcopenshell.geom.create_shape(settings, p)
        except Exception as exc:
            geom_fail.append({"guid": p.GlobalId, "class": p.is_a(), "error": str(exc)[:200]})
    counts = defaultdict(int)
    for p in f.by_type("IfcProduct"):
        counts[p.is_a()] += 1
    return {"schema": f.schema, "valid": not errors and not geom_fail, "schema_errors": errors[:50],
            "schema_error_count": len(errors), "geometry_checked": len(sample), "geometry_failures": geom_fail[:50],
            "entity_counts": dict(sorted(counts.items()))}
