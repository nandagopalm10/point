"""Depth-correct offscreen render of an IFC for visual QA (Open3D / EGL).

usage: python scripts/render_ifc.py model.ifc out.png [--skip IfcSpace,IfcCovering]
                                    [--elev 30] [--azim -40] [--bbox xmin,ymin,xmax,ymax] [--size 1600x1000]
"""
import argparse

import numpy as np
import ifcopenshell
import ifcopenshell.geom

COLORS = {"IfcWall": (0.93, 0.90, 0.55), "IfcDoor": (0.55, 0.35, 0.17), "IfcWindow": (0.17, 0.24, 0.66),
          "IfcSlab": (0.62, 0.64, 0.68), "IfcCovering": (0.93, 0.93, 0.93), "IfcColumn": (0.85, 0.78, 0.65),
          "IfcBeam": (0.78, 0.69, 0.54), "IfcGeographicElement": (0.50, 0.58, 0.42),
          "IfcFurniture": (0.77, 0.60, 0.42), "IfcStair": (0.69, 0.44, 0.25), "IfcRailing": (0.33, 0.33, 0.33),
          "ROOF": (0.38, 0.40, 0.45), "PAVING": (0.84, 0.74, 0.56), "IfcBuildingElementProxy": (0.53, 0.67, 0.53)}


def main():
    import open3d as o3d

    ap = argparse.ArgumentParser()
    ap.add_argument("ifc")
    ap.add_argument("out")
    ap.add_argument("--skip", default="IfcSpace,IfcOpeningElement")
    ap.add_argument("--elev", type=float, default=30)
    ap.add_argument("--azim", type=float, default=-40)
    ap.add_argument("--bbox", default=None, help="xmin,ymin,xmax,ymax in world coordinates")
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--fov", type=float, default=35)
    ap.add_argument("--class-colours", action="store_true", help="colour by IFC class instead of IFC styles")
    a = ap.parse_args()
    f = ifcopenshell.open(a.ifc)
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    skip = set(a.skip.split(","))
    bb = [float(x) for x in a.bbox.split(",")] if a.bbox else None
    groups: dict[str, list] = {}
    prods = [p for p in f.by_type("IfcProduct") if p.Representation and p.is_a() not in skip]
    it = ifcopenshell.geom.iterator(s, f, include=prods)
    if it.initialize():
        while True:
            sh = it.get()
            p = f.by_id(sh.id)
            v = np.asarray(sh.geometry.verts).reshape(-1, 3)
            fa = np.asarray(sh.geometry.faces).reshape(-1, 3)
            if len(fa) and bb is not None:
                c = v[fa].mean(axis=1)
                fa = fa[(c[:, 0] >= bb[0]) & (c[:, 0] <= bb[2]) & (c[:, 1] >= bb[1]) & (c[:, 1] <= bb[3])]
            if len(fa):
                key = p.is_a()
                if key == "IfcSlab" and p.PredefinedType == "ROOF":
                    key = "ROOF"
                elif key == "IfcSlab" and getattr(p, "ObjectType", None) == "PAVING":
                    key = "PAVING"
                if key in skip:          # e.g. --skip ROOF,PAVING
                    if not it.next():
                        break
                    continue
                mats = sh.geometry.materials
                if not a.class_colours and len(mats) and mats[0].diffuse is not None:
                    dif = mats[0].diffuse
                    rgb = tuple(round(float(x), 3) for x in (dif.r(), dif.g(), dif.b())) if hasattr(dif, "r") \
                        else tuple(round(float(x), 3) for x in tuple(dif)[:3])
                    key = rgb
                groups.setdefault(key, []).append(v[fa].reshape(-1, 3))
            if not it.next():
                break
    w, h = (int(x) for x in a.size.split("x"))
    r = o3d.visualization.rendering.OffscreenRenderer(w, h)
    r.scene.set_background([1, 1, 1, 1])
    r.scene.scene.set_sun_light([-0.4, 0.6, -0.7], [1, 1, 1], 90000)
    r.scene.scene.enable_sun_light(True)
    allv = []
    for k, tris in groups.items():
        V = np.vstack(tris)
        F = np.arange(len(V)).reshape(-1, 3)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        mesh.compute_triangle_normals()
        mesh.compute_vertex_normals()
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"
        mat.base_color = (*(k if isinstance(k, tuple) else COLORS.get(k, (0.8, 0.8, 0.8))), 1.0)
        mat.base_roughness = 0.9
        r.scene.add_geometry(str(k), mesh, mat)
        allv.append(V)
    V = np.vstack(allv)
    lo, hi = V.min(0), V.max(0)
    c = (lo + hi) / 2
    rad = np.linalg.norm(hi - lo) / 2
    el, az = np.radians(a.elev), np.radians(a.azim)
    dist = rad / np.tan(np.radians(a.fov) / 2) * 1.05
    eye = c + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    r.setup_camera(a.fov, c, eye, [0, 0, 1])
    o3d.io.write_image(a.out, r.render_to_image())


if __name__ == "__main__":
    main()
