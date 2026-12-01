"""Model registry: which learned and algorithmic models each reconstruction task uses.

Status is computed from the installation (weights present and loadable dependencies),
never assumed.  Models that are not integrated are listed with the reason, so reports can
state plainly what ran.
"""
from __future__ import annotations

from ..config import MODELS_DIR

# task -> ordered candidates.  kind: learned (pretrained weights) | algorithmic (no training)
REGISTRY = {
    "semantic_architecture": [
        {"name": "ptv3_s3dis", "kind": "learned", "weights": "ptv3/s3dis/model_best.pth",
         "classes": "13 indoor: ceiling floor wall beam column window door table chair sofa bookcase board clutter",
         "source": "Pointcept PTv3 (S3DIS checkpoint)",
         "use": "votes on column / beam / furniture instances; geometry stays authoritative"},
    ],
    "semantic_site": [
        {"name": "ptv3_site_finetuned", "kind": "learned", "weights": "ptv3/site_finetuned/model_best.pth",
         "classes": "12 building / infrastructure: wall roof window door column beam floor ceiling stair pipe "
                    "chimney clutter (no terrain / vegetation classes)",
         "source": "PTv3 S3DIS backbone fine-tuned on this site's geometric pseudo-labels "
                   "(scan2bim.segmentation.finetune); held-out metrics in models/ptv3/site_finetuned/finetune.json",
         "use": "optional semantic_filter (roof / level fitting); off by default - no measurable accuracy gain on "
                "the held-out buildings"},
    ],
    "semantic_reference": [
        {"name": "ptv3_site_reference_v2", "kind": "learned", "weights": "ptv3/site_reference_v2/model_best.pth",
         "classes": "12 building classes (as semantic_site)",
         "source": "PTv3 trained on true labels from the reference Revit model (native_graph.ifc, aligned to the "
                   "scan; 14 buildings that fit it, B008/B011/B013/B015 held out); metrics in "
                   "models/ptv3/site_reference_v2/finetune.json",
         "use": "roof completion (porch / canopy roofs) and learned doors / windows on detected walls; geometry "
                "is always fitted to the scan points"},
    ],
    "semantic_furniture": [
        {"name": "ptv3_scannet200", "kind": "learned", "weights": "ptv3/scannet200/model_best.pth",
         "classes": "200 indoor (ScanNet200): bed cabinet shelf desk toilet sink bathtub refrigerator ...",
         "source": "Pointcept PTv3 (ScanNet200 checkpoint)",
         "use": "names furniture / fixture instances (fine classes S3DIS does not have)"},
    ],
    "instance_segmentation": [
        {"name": "geometric_voxel_connectivity", "kind": "algorithmic",
         "use": "residual points (not wall / floor / ceiling) -> connected 5 cm voxel clusters = one instance each"},
        {"name": "pointgroup / softgroup / mask3d", "kind": "learned", "integrated": False,
         "reason": "not integrated: need compiled CUDA extensions and instance-trained weights that were not "
                   "installed or validated on this system; the geometric instance pipeline is used"},
    ],
    "architecture": [
        {"name": "geometric_architecture_detector", "kind": "algorithmic",
         "use": "walls: face histograms + pairing + regularised shell; roofs: RANSAC + gable/hip model fit; "
                "floors/ceilings: horizontal layers; openings: face-plane occupancy"},
    ],
    "terrain": [
        {"name": "dtm_landcover", "kind": "algorithmic",
         "use": "lowest-return DTM, fine ground roughness/colour cover rules, constrained Delaunay TIN"},
    ],
}


def _available(entry: dict) -> tuple[bool, str]:
    if entry.get("integrated") is False:
        return False, entry.get("reason", "not integrated")
    if entry["kind"] == "algorithmic":
        return True, "built in"
    from .ptv3_runner import available
    name = entry["weights"].split("/")[1]
    return available(name)


def status() -> dict:
    out = {}
    for task, cands in REGISTRY.items():
        rows = []
        for e in cands:
            ok, why = _available(e)
            rows.append({**{k: v for k, v in e.items() if k != "weights"},
                         "weights_path": str(MODELS_DIR / e["weights"]) if "weights" in e else None,
                         "available": ok, "status": why})
        out[task] = rows
    return out


def model_dir_name(registry_name: str) -> str:
    """ptv3_scannet200 -> scannet200 (checkpoint folder under models/ptv3)."""
    return registry_name.split("_", 1)[1] if registry_name.startswith("ptv3_") else registry_name
