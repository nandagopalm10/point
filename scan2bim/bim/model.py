"""Neutral BIM element model shared by reconstruction, IFC export, Revit exchange and the viewer.

All coordinates are metres in the *store local* frame (``offset`` subtracted); the
model carries ``offset`` so exporters can restore original coordinates.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

# category -> (IFC entity, IFC predefined type, Revit BuiltInCategory)
CATEGORY_MAP = {
    "wall": ("IfcWall", "STANDARD", "OST_Walls"),
    "curtain_wall": ("IfcCurtainWall", "NOTDEFINED", "OST_Walls"),
    "slab": ("IfcSlab", "FLOOR", "OST_Floors"),
    "floor": ("IfcSlab", "FLOOR", "OST_Floors"),
    "ceiling": ("IfcCovering", "CEILING", "OST_Ceilings"),
    "roof": ("IfcRoof", "NOTDEFINED", "OST_Roofs"),
    "door": ("IfcDoor", "DOOR", "OST_Doors"),
    "window": ("IfcWindow", "WINDOW", "OST_Windows"),
    "column": ("IfcColumn", "COLUMN", "OST_StructuralColumns"),
    "beam": ("IfcBeam", "BEAM", "OST_StructuralFraming"),
    "stair": ("IfcStair", "STRAIGHT_RUN_STAIR", "OST_Stairs"),
    "railing": ("IfcRailing", "GUARDRAIL", "OST_StairsRailing"),
    "space": ("IfcSpace", "INTERNAL", "OST_Rooms"),
    "furniture": ("IfcFurniture", "NOTDEFINED", "OST_Furniture"),
    "equipment": ("IfcBuildingElementProxy", "NOTDEFINED", "OST_GenericModel"),
    "pipe": ("IfcPipeSegment", "RIGIDSEGMENT", "OST_PipeCurves"),
    "duct": ("IfcDuctSegment", "RIGIDSEGMENT", "OST_DuctCurves"),
    "cable_tray": ("IfcCableCarrierSegment", "CABLETRAYSEGMENT", "OST_CableTray"),
    "unclassified": ("IfcBuildingElementProxy", "NOTDEFINED", "OST_GenericModel"),
    "terrain": ("IfcGeographicElement", "TERRAIN", "OST_Topography"),
    "paving": ("IfcSlab", "USERDEFINED", "OST_Floors"),
    "water": ("IfcGeographicElement", "USERDEFINED", "OST_Topography"),
    "vegetation": ("IfcGeographicElement", "USERDEFINED", "OST_Planting"),
    "chimney": ("IfcChimney", "NOTDEFINED", "OST_GenericModel"),
    "floor_finish": ("IfcCovering", "FLOORING", "OST_Floors"),
}

STATUS_VALUES = ("detected", "uncertain", "approved", "rejected", "user_added", "user_modified")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


@dataclass
class Level:
    id: str
    name: str
    elevation: float          # top of floor finish (m)
    height: float             # to next level / ceiling (m)
    floor_z: float
    ceiling_z: float | None = None
    confidence: float = 1.0
    evidence: dict = field(default_factory=dict)


@dataclass
class Element:
    id: str
    category: str
    level_id: str | None
    # geometry by kind:
    #  wall:  {"kind":"wall","start":[x,y],"end":[x,y],"thickness":t,"base_z":z,"height":h,
    #          "curve":None|{"center":[x,y],"radius":r,"start_angle":a0,"end_angle":a1}}
    #  slab/floor/ceiling/roof/space: {"kind":"polygon","outline":[[x,y],...],"z":z,"thickness":t}
    #  roof plane: {"kind":"plane_polygon","vertices":[[x,y,z],...],"thickness":t}
    #  door/window: {"kind":"opening","host":wall_id,"offset":u,"width":w,"sill":s,"height":h}
    #  column: {"kind":"column","center":[x,y],"base_z":z,"height":h,"profile":"rect"|"circle",
    #           "width":w,"depth":d,"diameter":D,"rotation":rad}
    #  beam/pipe/duct: {"kind":"linear","start":[x,y,z],"end":[x,y,z],"profile":"rect"|"circle",
    #                   "width":w,"height":h,"diameter":D}
    #  stair: {"kind":"stair","start":[x,y],"direction":[dx,dy],"width":w,"base_z":z,
    #          "riser_count":n,"riser":r,"tread":t}
    #  box: {"kind":"box","center":[x,y,z],"size":[sx,sy,sz],"rotation":rad}
    #  mesh: {"kind":"mesh","vertices":[[x,y,z],...],"faces":[[i,j,k],...]}
    geometry: dict
    confidence: float = 0.5
    classification_confidence: float | None = None
    status: str = "detected"
    name: str = ""
    material: str | None = None
    properties: dict = field(default_factory=dict)
    relations: dict = field(default_factory=dict)  # e.g. {"host": id, "openings": [...], "connected": [...]}
    source: dict = field(default_factory=dict)     # {"point_count": n, "leaves": [...], "method": "..."}
    quality: dict = field(default_factory=dict)    # filled by validation
    lod: int = 200
    locked: bool = False                           # user-approved -> never overwritten

    @property
    def ifc_class(self) -> str:
        return CATEGORY_MAP.get(self.category, CATEGORY_MAP["unclassified"])[0]

    @property
    def revit_category(self) -> str:
        return CATEGORY_MAP.get(self.category, CATEGORY_MAP["unclassified"])[2]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ifc_class"] = self.ifc_class
        d["revit_category"] = self.revit_category
        return d


@dataclass
class BuildingModel:
    project_name: str
    building_name: str
    offset: list
    crs_wkt: str | None = None
    crs_epsg: int | None = None
    levels: list[Level] = field(default_factory=list)
    elements: list[Element] = field(default_factory=list)
    grids: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    def add(self, el: Element) -> Element:
        self.elements.append(el)
        return el

    def by_category(self, cat: str) -> list[Element]:
        return [e for e in self.elements if e.category == cat and e.status != "rejected"]

    def get(self, element_id: str) -> Element | None:
        for e in self.elements:
            if e.id == element_id:
                return e
        return None

    def level(self, level_id: str | None) -> Level | None:
        for lv in self.levels:
            if lv.id == level_id:
                return lv
        return None

    def to_dict(self) -> dict:
        return {
            "schema": "scan2bim.building/1",
            "project_name": self.project_name,
            "building_name": self.building_name,
            "offset": self.offset,
            "crs_wkt": self.crs_wkt,
            "crs_epsg": self.crs_epsg,
            "units": "metre",
            "levels": [asdict(lv) for lv in self.levels],
            "elements": [e.to_dict() for e in self.elements],
            "grids": self.grids,
            "metadata": self.metadata,
            "summary": self.summary,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, default=_json_default))

    @classmethod
    def from_dict(cls, d: dict) -> "BuildingModel":
        m = cls(project_name=d["project_name"], building_name=d["building_name"], offset=d["offset"],
                crs_wkt=d.get("crs_wkt"), crs_epsg=d.get("crs_epsg"), grids=d.get("grids", []),
                metadata=d.get("metadata", {}), summary=d.get("summary", {}))
        m.levels = [Level(**lv) for lv in d.get("levels", [])]
        fields_ = set(Element.__dataclass_fields__)
        m.elements = [Element(**{k: v for k, v in e.items() if k in fields_}) for e in d.get("elements", [])]
        return m

    @classmethod
    def load(cls, path: str | Path) -> "BuildingModel":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
