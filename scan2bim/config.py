"""Runtime settings and reconstruction profiles."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import PROJECT_ROOT


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


DATA_DIR = _env_path("SCAN2BIM_DATA_DIR", PROJECT_ROOT / "data")
UPLOAD_DIR = DATA_DIR / "uploads"
JOBS_DIR = DATA_DIR / "jobs"
MODELS_DIR = _env_path("SCAN2BIM_MODELS_DIR", PROJECT_ROOT / "models")
DATABASE_URL = os.environ.get("SCAN2BIM_DATABASE_URL", f"sqlite:///{DATA_DIR / 'scan2bim.db'}")
REDIS_URL = os.environ.get("SCAN2BIM_REDIS_URL", "redis://127.0.0.1:6379/0")
# When no broker is configured the API runs jobs in a local worker thread pool.
USE_CELERY = os.environ.get("SCAN2BIM_USE_CELERY", "0") == "1"
API_TOKEN = os.environ.get("SCAN2BIM_API_TOKEN", "")

SUPPORTED_EXTENSIONS = {".e57", ".las", ".laz", ".ply", ".xyz", ".txt", ".csv", ".pts", ".obj"}


# Element categories the reconstruction can emit, grouped by LOD at which they are produced.
LOD_CATEGORIES = {
    100: {"level", "slab", "wall", "roof", "space"},
    200: {"level", "slab", "floor", "ceiling", "wall", "roof", "space", "door", "window",
          "column", "beam", "stair", "terrain", "paving", "water", "vegetation", "chimney", "floor_finish"},
    300: {"level", "slab", "floor", "ceiling", "wall", "roof", "space", "door", "window",
          "column", "beam", "stair", "railing", "furniture", "equipment", "pipe", "duct",
          "cable_tray", "unclassified", "terrain", "paving", "water", "vegetation", "chimney", "floor_finish"},
    350: {"level", "slab", "floor", "ceiling", "wall", "roof", "space", "door", "window",
          "column", "beam", "stair", "railing", "furniture", "equipment", "pipe", "duct",
          "cable_tray", "unclassified", "frame", "terrain", "paving", "water", "vegetation", "chimney", "floor_finish"},
    400: {"level", "slab", "floor", "ceiling", "wall", "roof", "space", "door", "window",
          "column", "beam", "stair", "railing", "furniture", "equipment", "pipe", "duct",
          "cable_tray", "unclassified", "frame", "terrain", "paving", "water", "vegetation", "chimney", "floor_finish"},
}


@dataclass
class ReconstructionConfig:
    """User-facing job configuration. Lengths are metres."""

    target_lod: int = 300
    scope_architecture: bool = True
    scope_structure: bool = True
    interior: bool = True
    exterior: bool = True
    object_detection: bool = True
    mep_detection: bool = True
    # geometric tolerance used to decide whether an element is supported by the scan
    tolerance: float = 0.02
    # working resolutions
    fit_voxel: float = 0.01
    seg_voxel: float = 0.02
    analysis_voxel: float = 0.05
    tile_size: float = 8.0
    # walls
    min_wall_length: float = 0.30
    min_wall_thickness: float = 0.05
    max_wall_thickness: float = 0.80
    default_wall_thickness: float = 0.15
    min_wall_height: float = 1.0
    # openings
    min_opening_width: float = 0.45
    min_opening_height: float = 0.40
    door_min_height: float = 1.70
    # coordinates
    keep_original_coordinates: bool = True
    up_axis: str = "auto"  # auto | z
    use_gpu: bool = True
    segmentation_model: str = "s3dis"  # s3dis | geometric
    # second PTv3 pass naming furniture / fixtures with fine classes: scannet200 | none
    furniture_model: str = "scannet200"
    reference_model: str = "site_reference_v2"  # building classifier trained on the reference BIM ("none": off)
    # drop points a site-aware network labels vegetation / clutter (prob >= 0.6) before wall,
    # level and roof fitting (needs a segmentation model with those classes)
    semantic_filter: bool = False
    room_floors: bool = False          # one measured slab per scanned room (off: one full slab per level, as preferred)
    floor_finishes: bool = True        # full slab + measured flooring per scanned room
    roof_refine: bool = True           # full-resolution robust roof planes + two-surface thickness
    wall_steps: bool = True            # split walls at measured face steps
    roof_outline: bool = True          # eaves / rakes extended to the scanned roof edge
    wall_global: bool = True           # building-wide wall constraints (type thickness, collinearity)
    roof_outline_band: float = 0.08    # on-plane band (m) of the scan points that extend eaves / rakes
    roof_outline_fill: float = 0.2     # min scanned share of an edge strip to keep extending
    roof_outline_max_ext: float = 2.0  # max eave / rake extension (m)
    roof_outline_parametric: bool = True  # also extend parametric-fit roof planes
    learned_openings: bool = True      # doors / windows from learned points on detected walls (needs semantic_ref/)
    learned_window_conf: float = 0.7   # min classifier confidence of learned window points
    learned_window_min_pts: int = 150  # min labelled points of a learned window
    learned_opening_w_pct: float = 10.0  # robust width percentile of learned door / window points
    learned_opening_h_pct: float = 5.0   # robust height percentile
    learned_opening_jambs: bool = False  # snap learned openings to the scanned jambs / head
    learned_roof_check: bool = True    # drop wall-labelled roof planes, lift underside planes to the roof points
    roof_default_thickness: float = 0.10  # unmeasured roof thickness (reference model: Roof_Generic-100mm)
    floor_completion: bool = True      # porch / deck / step floors from learned floor points
    floor_completion_thickness: float = 0.15
    roof_denoise: bool = False         # SOR + radius filter of roof points before RANSAC (A/B: worse on reference)
    roof_normal_check: bool = False    # drop RANSAC inliers whose normal disagrees > 25 deg (A/B: worse)
    roof_source: str = "hybrid"        # "hybrid": geometric + learned-point planes, owner per cell by measured height | "learned" | "geometric"
    learned_roof_min_cover: float = 0.5  # learned planes are used when they cover this share of the footprint
    roof_outline_fill: bool = True     # one shared, gap-free roof outline per building (footprint + overhang + learned roof area)
    roof_min_overhang: float = 0.6     # m beyond the wall footprint
    roof_completion: bool = True       # porch / canopy roofs from learned roof points (needs semantic_ref/)
    sloped_ceilings: bool = True       # ceilings following the roof slope, from the scanned roof underside
    # unknown residual objects stay in the review data; exporting them clutters the BIM model
    export_unclassified: bool = False
    # categories left out of the IFC / Revit deliverables (not in the reference model)
    export_exclude: list = field(default_factory=lambda: ["space", "chimney", "pipe"])
    # evidence-based noise rejection after validation (scan2bim/validation/noise.py)
    noise_filter: bool = True
    noise_wall_min_density: float = 600.0     # scan points / m2 below which an inferred shell wall is dropped
    noise_floor_band: tuple = (0.35, 1.6)     # height band above the main floor of furniture-top "floors"
    noise_floor_max_area: float = 20.0
    # site surfaces (terrain TIN, land cover, paving, water, trees): off - the deliverable is the
    # buildings; boundary / site walls and gates are part of the building reconstruction
    site_model: bool = False
    # roads, drives, paths and paved yards (paving only - no terrain / trees / water)
    site_paving: bool = True
    site_floor: str = "slab"           # "slab": one continuous ground-following site floor (reference style) | "paving"
    paving_plane_tol: float = 0.01     # roads / paving: split until the plane's median deviation <= this (m)
    road_model: str = "road_site"      # learned road classifier ("none": land-cover rule)
    # closed, regularised building envelope (continuous exterior walls, roof gap fill)
    regularise_shell: bool = True
    # IFC surface colours: "presentation" (architectural palette) | "measured" (scan colours)
    colour_scheme: str = "presentation"
    project_name: str = "Scan to BIM project"
    building_name: str = "Building"
    author: str = "scan2bim"
    organization: str = ""

    @property
    def categories(self) -> set[str]:
        lod = max(k for k in LOD_CATEGORIES if k <= self.target_lod)
        cats = set(LOD_CATEGORIES[lod])
        if not self.object_detection:
            cats -= {"furniture", "equipment", "unclassified"}
        if not self.mep_detection:
            cats -= {"pipe", "duct", "cable_tray"}
        if not self.scope_structure:
            cats -= {"column", "beam"}
        return cats

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "ReconstructionConfig":
        data = dict(data or {})
        known = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        if cfg.target_lod not in LOD_CATEGORIES:
            raise ValueError(f"target_lod must be one of {sorted(LOD_CATEGORIES)}")
        if not (0.001 <= cfg.tolerance <= 0.5):
            raise ValueError("tolerance must be between 1 mm and 0.5 m")
        return cfg


def ensure_dirs() -> None:
    for d in (DATA_DIR, UPLOAD_DIR, JOBS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
