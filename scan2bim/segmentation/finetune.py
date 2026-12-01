"""Site-specific PTv3 fine-tuning by self-training on the geometric reconstruction.

No hand-labelled data exists for a new site, so labels come from the reconstruction
itself (pseudo-labels), restricted to points the geometry is confident about:

  wall     points on an observed face of a wall that fits the scan (mean deviation <= 25 mm)
  roof     points on a roof plane (outer surface or underside band) inside its polygon
  window / door   points inside the opening rectangle, within the wall band
  column   points inside a column / porch post
  floor / ceiling  points on the slab / ceiling plane inside its outline
  beam / pipe / stair / chimney   points inside the reconstructed member / flight / stack
  clutter          interior objects (unclassified / furniture / equipment boxes)
Terrain and vegetation are deliberately not classes (buildings-only deliverable).
everything else -> 255 (ignored by the loss).  User corrections are part of the model the
labels are drawn from, so corrected elements label their points correctly.

The PTv3 backbone starts from the S3DIS checkpoint; a new 9-class head is trained, the
backbone is fine-tuned at a lower learning rate.  Buildings listed as ``holdout`` are never
trained on: per-class IoU against their pseudo-labels is the reported validation metric.
The resulting checkpoint is written in the Pointcept layout the runner already loads
(models/ptv3/<name>/{config.py, model_best.pth}).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before CUDA init

import json
import shutil
import time
from pathlib import Path

import numpy as np

from ..config import MODELS_DIR

# buildings and building infrastructure only: terrain and vegetation are not trained classes
# (their points carry no label and are ignored by the loss)
CLASSES = ["wall", "roof", "window", "door", "column", "beam", "floor", "ceiling", "stair", "pipe", "chimney",
           "clutter"]
C = {n: i for i, n in enumerate(CLASSES)}
IGNORE = 255


# ------------------------------------------------------------------ pseudo labels
def _wall_label(xyz, g, lab, opening_boxes, band=0.03):
    a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
    L = np.linalg.norm(b - a)
    if L < 0.2:
        return
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    rel = xyz[:, :2] - a
    s, d = rel @ t, rel @ n
    z = xyz[:, 2] - g["base_z"]
    th = g["thickness"]
    inside = (s > 0) & (s < L) & (z > 0.05) & (z < g["height"] - 0.03)
    for o in opening_boxes:
        m = inside & (np.abs(d) < th / 2 + 0.08) & (s > o["offset"]) & (s < o["offset"] + o["width"]) & \
            (z > o["sill"]) & (z < o["sill"] + o["height"])
        lab[m & (lab == IGNORE)] = C[o["cat"]]
        inside &= ~((s > o["offset"] - 0.02) & (s < o["offset"] + o["width"] + 0.02) &
                    (z > o["sill"] - 0.02) & (z < o["sill"] + o["height"] + 0.02))
    on_face = (np.abs(np.abs(d) - th / 2) < band) | (np.abs(d) < th / 2)
    lab[inside & on_face & (lab == IGNORE)] = C["wall"]


def _curved_label(xyz, g, lab, band=0.03):
    cv = g["curve"]
    c = np.asarray(cv["center"], float)
    dr = np.hypot(xyz[:, 0] - c[0], xyz[:, 1] - c[1]) - cv["radius"]
    ang = np.mod(np.arctan2(xyz[:, 1] - c[1], xyz[:, 0] - c[0]) - cv["a0"], 2 * np.pi)
    z = xyz[:, 2] - g["base_z"]
    m = (np.abs(dr) < g["thickness"] / 2 + band) & (ang <= cv["a1"] - cv["a0"]) & (z > 0.05) & (z < g["height"])
    lab[m & (lab == IGNORE)] = C["wall"]


def _roof_label(xyz, g, lab):
    from matplotlib.path import Path as MplPath
    V = np.asarray(g["vertices"], float)
    n = np.asarray(g["normal"], float)
    n /= np.linalg.norm(n)
    d = -float(n @ V[0])
    r = xyz @ n + d
    th = float(g.get("thickness") or 0.15)
    band = (r > -th - 0.06) & (r < 0.06)
    if not band.any():
        return
    idx = np.flatnonzero(band)
    inside = MplPath(V[:, :2]).contains_points(xyz[idx, :2])
    sel = idx[inside]
    lab[sel[lab[sel] == IGNORE]] = C["roof"]


def _poly_label(xyz, outline, z, lab, cls_name, band=0.03):
    from matplotlib.path import Path as MplPath
    m = np.abs(xyz[:, 2] - z) < band
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return
    inside = MplPath(np.asarray(outline)[:, :2]).contains_points(xyz[idx, :2])
    sel = idx[inside]
    lab[sel[lab[sel] == IGNORE]] = C[cls_name]


def _box_label(xyz, g, lab, cls_name, pad=0.02):
    cx, cy, cz = g["center"]
    sx, sy, sz = g["size"]
    r = g.get("rotation", 0.0)
    c, s = np.cos(r), np.sin(r)
    d = xyz[:, :2] - [cx, cy]
    u, v = d @ [c, s], d @ [-s, c]
    m = (np.abs(u) < sx / 2 + pad) & (np.abs(v) < sy / 2 + pad) & (np.abs(xyz[:, 2] - cz) < sz / 2 + pad)
    lab[m & (lab == IGNORE)] = C[cls_name]


def _column_label(xyz, g, lab, pad=0.03):
    cx, cy = g["center"][:2]
    r = g.get("rotation", 0.0)
    c, s = np.cos(r), np.sin(r)
    d = xyz[:, :2] - [cx, cy]
    u, v = d @ [c, s], d @ [-s, c]
    w = g.get("diameter") or g["width"]
    dep = g.get("diameter") or g["depth"]
    z = xyz[:, 2] - g["base_z"]
    m = (np.abs(u) < w / 2 + pad) & (np.abs(v) < dep / 2 + pad) & (z > 0) & (z < g["height"])
    lab[m & (lab == IGNORE)] = C["column"]


def _linear_label(xyz, g, lab, cls_name, pad=0.03):
    a, b = np.asarray(g["start"], float), np.asarray(g["end"], float)
    L = np.linalg.norm(b - a)
    if L < 0.1:
        return
    t = (b - a) / L
    rel = xyz - a
    s = rel @ t
    perp = rel - np.outer(s, t)
    r = (g.get("diameter") or max(g.get("width", 0.1), g.get("height", 0.1))) / 2 + pad
    m = (s > -pad) & (s < L + pad) & (np.linalg.norm(perp, axis=1) < r)
    lab[m & (lab == IGNORE)] = C[cls_name]


def _stair_label(xyz, g, lab, pad=0.05):
    d = np.asarray(g["direction"], float)[:2]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    rel = xyz[:, :2] - np.asarray(g["start"], float)[:2]
    s, w = rel @ d, rel @ n
    run = g["riser_count"] * g["tread"]
    rise = g["riser_count"] * g["riser"]
    z = xyz[:, 2] - g["base_z"]
    m = (s > -pad) & (s < run + pad) & (np.abs(w) < g["width"] / 2 + pad) & (z > -pad) & (z < rise + pad)
    lab[m & (lab == IGNORE)] = C["stair"]


def pseudo_label_region(job: Path, region: dict, elements: list[dict], quality: dict, voxel: float = 0.02,
                        max_dev: float = 0.025) -> dict | None:
    from scipy.spatial import cKDTree

    from ..reconstruct.regionpts import load_region
    from ..store.pointstore import PointStore
    from .semantic import _normals
    store = PointStore(job / "store")
    rp = load_region(store, region["bbox_min"], region["bbox_max"], voxel, region["outline"], 1.5, with_features=False)
    if len(rp) < 1000:
        return None
    p5 = load_region(store, region["bbox_min"], region["bbox_max"], 0.05, region["outline"], 1.5)
    xyz = rp.xyz.astype(np.float64)
    lab = np.full(len(xyz), IGNORE, np.uint8)
    mine = [e for e in elements if (e.get("properties") or {}).get("building") == region["id"]
            and e.get("status") != "rejected"]
    by_id = {e["id"]: e for e in elements}
    good = lambda e: (quality.get(e["id"]) is None) or quality[e["id"]] <= max_dev  # noqa: E731
    # openings first (inside wall bands), then walls, roofs, slabs, ceilings, columns, objects
    for e in mine:
        g = e["geometry"]
        if e["category"] == "wall" and good(e):
            if g.get("curve"):
                _curved_label(xyz, g, lab)
                continue
            ops = []
            for oid in (e.get("relations") or {}).get("openings", []):
                o = by_id.get(oid)
                if o and o.get("status") != "rejected":
                    og = o["geometry"]
                    ops.append({"cat": o["category"], "offset": og["offset"], "width": og["width"],
                                "sill": og["sill"], "height": og["height"]})
            _wall_label(xyz, g, lab, ops)
    for e in mine:
        g, c = e["geometry"], e["category"]
        if c == "roof" and good(e):
            _roof_label(xyz, g, lab)
        elif c in ("slab", "floor") and g.get("outline") and good(e):
            _poly_label(xyz, g["outline"], g["z"], lab, "floor")
        elif c == "ceiling" and g.get("outline"):
            _poly_label(xyz, g["outline"], g["z"], lab, "ceiling")
        elif c == "column" and g.get("kind") == "column":
            _column_label(xyz, g, lab)
    for e in mine:
        g, c = e["geometry"], e["category"]
        if c == "beam" and g.get("kind") == "linear":
            _linear_label(xyz, g, lab, "beam")
        elif c in ("pipe", "duct", "cable_tray") and g.get("kind") == "linear":
            _linear_label(xyz, g, lab, "pipe")
        elif c == "stair" and g.get("kind") == "stair":
            _stair_label(xyz, g, lab)
        elif c == "chimney" and g.get("kind") == "box":
            _box_label(xyz, g, lab, "chimney")
    for e in mine:
        if e["category"] in ("unclassified", "furniture", "equipment") and e["geometry"].get("kind") == "box":
            _box_label(xyz, e["geometry"], lab, "clutter")
    vp = np.array([xyz[:, 0].mean(), xyz[:, 1].mean(), np.percentile(xyz[:, 2], 5) + 1.5])
    nrm = _normals(xyz, vp)
    out = job / "finetune" / "labels" / f"{region['id']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, xyz=xyz.astype(np.float32), rgb=rp.rgb.astype(np.uint8), normal=nrm.astype(np.float16),
                        label=lab)
    hist = np.bincount(lab[lab != IGNORE], minlength=len(CLASSES))
    return {"region": region["id"], "points": int(len(xyz)), "labelled": int((lab != IGNORE).sum()),
            "per_class": {CLASSES[i]: int(hist[i]) for i in range(len(CLASSES))}}


def build_pseudo_labels(job: Path, progress=print) -> dict:
    regions = [r for r in json.load(open(job / "regions.json")) if r["kind"] == "building"]
    model = json.load(open(job / "model.json"))
    val = json.load(open(job / "validation_report.json")) if (job / "validation_report.json").exists() else {}
    quality = {e["id"]: e["quality"].get("p2s_mean") for e in val.get("elements", []) if "p2s_mean" in e.get("quality", {})}
    stats = []
    for i, r in enumerate(regions):
        s = pseudo_label_region(job, r, model["elements"], quality)
        if s:
            stats.append(s)
        progress(f"pseudo-labels {i + 1}/{len(regions)} {r['id']}: {s and s['labelled']} labelled")
    return {"regions": stats}


# ------------------------------------------------------------------ training
def _blocks(xyz, block=6.0, step=4.0):
    lo, hi = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    out = []
    for x0 in np.arange(lo[0], max(hi[0] - 1, lo[0]) + 1e-6, step):
        for y0 in np.arange(lo[1], max(hi[1] - 1, lo[1]) + 1e-6, step):
            m = (xyz[:, 0] >= x0) & (xyz[:, 0] < x0 + block) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y0 + block)
            if m.sum() >= 2000:
                out.append(np.flatnonzero(m))
    return out


def _prep(seg, coord, color, normal, label, rng=None, max_points=25_000):
    """Same preprocessing as inference (+ augmentation when rng is given)."""
    from .ptv3.structure import Point
    torch = seg.torch
    if rng is not None:
        a = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        sc = rng.uniform(0.9, 1.1)
        coord = (coord - coord.mean(axis=0)) @ R.T * sc + rng.normal(0, 0.003, coord.shape)
        normal = normal @ R.T
        color = np.clip(color * rng.uniform(0.85, 1.15) + rng.normal(0, 6, color.shape), 0, 255)
    c = coord - np.array([coord[:, 0].mean(), coord[:, 1].mean(), coord[:, 2].min()])
    grid = np.floor(c / seg.grid).astype(np.int64)
    grid -= grid.min(axis=0)
    key = grid[:, 0] * 73856093 ^ grid[:, 1] * 19349663 ^ grid[:, 2] * 83492791
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    if len(first) > max_points:
        keep = np.sort((rng or np.random.default_rng(0)).choice(len(first), max_points, replace=False))
        first = first[keep]
        inverse = None
    cc = c[first]
    cc[:, :2] -= cc[:, :2].mean(axis=0)
    feat = np.concatenate([color[first] / 127.5 - 1.0, normal[first]], axis=1).astype(np.float32)
    dev = seg.device
    data = Point({"coord": torch.from_numpy(cc.astype(np.float32)).to(dev),
                  "grid_coord": torch.from_numpy(grid[first]).to(dev),
                  "feat": torch.from_numpy(feat).to(dev),
                  "offset": torch.tensor([len(first)], device=dev)})
    y = torch.from_numpy(label[first].astype(np.int64)).to(dev)
    return data, y, first, inverse


def finetune(job: Path, name: str, holdout: list[str], iters: int = 1500, lr: float = 2e-4,
             base: str = "s3dis", progress=print, seed: int = 0, labels_dir: str = "labels",
             freeze: tuple = ("embedding", "enc.enc0", "enc.enc1"), classes: list | None = None,
             block: float = 3.5, step: float = 2.5) -> dict:
    import torch

    from .ptv3_runner import PTv3Segmenter
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    files = sorted((job / "finetune" / labels_dir).glob("*.npz"))
    data = {f.stem: dict(np.load(f)) for f in files}
    train_ids = [k for k in data if k not in holdout]
    val_ids = [k for k in data if k in holdout]
    # 3.5 m training blocks of <= 25k points keep the 2 cm density and fit an 8 GB GPU
    classes = list(classes or CLASSES)
    blocks = [(k, b) for k in train_ids for b in _blocks(data[k]["xyz"], block=block, step=step)
              if (data[k]["label"][b] != IGNORE).mean() > 0.2]
    if not blocks:
        raise RuntimeError("no labelled training blocks")
    seg = PTv3Segmenter(base, device="cuda" if torch.cuda.is_available() else "cpu")
    # the embedding and the first two encoder stages (generic local geometry) keep their
    # pretrained weights: no activations are stored for them, which halves training memory
    for n_, p_ in seg.backbone.named_parameters():
        if freeze and n_.startswith(tuple(freeze)):
            p_.requires_grad = False
    # warm start from a model already fine-tuned on these classes keeps its head
    if seg.num_classes != len(classes) or list(seg.classes) != classes:
        seg.head = torch.nn.Linear(seg.head.in_features, len(classes)).to(seg.device)
    else:
        progress(f"warm start from {base} (head kept)")
    seg.num_classes = len(classes)
    seg.classes = classes
    hist = np.bincount(np.concatenate([d["label"][d["label"] != IGNORE] for k, d in data.items() if k in train_ids]),
                       minlength=len(classes)).astype(float)
    w = 1.0 / np.sqrt(np.maximum(hist / hist.sum(), 1e-4))     # class-balanced loss (sqrt inverse frequency)
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=seg.device)
    crit = torch.nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
    opt = torch.optim.AdamW([{"params": [p_ for p_ in seg.backbone.parameters() if p_.requires_grad], "lr": lr * 0.2},
                             {"params": seg.head.parameters(), "lr": lr * 5}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr * 0.2, lr * 5], total_steps=iters, pct_start=0.1)
    seg.backbone.train()
    seg.head.train()
    t0, losses = time.time(), []
    done = failed = 0
    start = 0
    ckpt = job / "finetune" / f"{name}.train_state.pt"
    if ckpt.exists():   # resume an interrupted run (paused / session ended)
        st = torch.load(ckpt, map_location=seg.device, weights_only=False)
        if st.get("iters") == iters and st.get("holdout") == sorted(val_ids):
            seg.backbone.load_state_dict(st["backbone"])
            seg.head.load_state_dict(st["head"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start, done, failed = st["it"], st["done"], st["failed"]
            rng = np.random.default_rng(seed + start)
            progress(f"resumed at iteration {start}")
    for it in range(start, iters):
        k, b = blocks[rng.integers(len(blocks))]
        d = data[k]
        try:
            pt, y, _, _ = _prep(seg, d["xyz"][b].astype(np.float64), d["rgb"][b].astype(np.float32),
                                d["normal"][b].astype(np.float32), d["label"][b], rng)
            out = seg.backbone(pt)
            loss = crit(seg.head(out.feat), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_ for p_ in seg.backbone.parameters() if p_.requires_grad] +
                                           list(seg.head.parameters()), 5.0)
            opt.step()
            sched.step()
            losses.append(float(loss))
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            opt.zero_grad(set_to_none=True)
            for v in ("pt", "y", "out", "loss"):
                locals().pop(v, None)
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            failed += 1
            continue
        done += 1
        if (it + 1) % 250 == 0:
            torch.save({"it": it + 1, "iters": iters, "holdout": sorted(val_ids), "done": done, "failed": failed,
                        "backbone": seg.backbone.state_dict(), "head": seg.head.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict()}, ckpt)
        if (it + 1) % 50 == 0:
            progress(f"iter {it + 1}/{iters} loss {np.mean(losses[-50:]):.3f} done {done} oom {failed} "
                     f"({time.time() - t0:.0f}s)")
    seg.backbone.eval()
    seg.head.eval()
    if done < 0.9 * iters:
        raise RuntimeError(f"training incomplete: {done}/{iters} steps ran ({failed} out-of-memory); "
                           "no checkpoint written")
    metrics = evaluate(seg, {k: data[k] for k in val_ids}, classes)
    ckpt.unlink(missing_ok=True)
    out = save_checkpoint(seg, name, base, metrics, classes=classes, info={"holdout": val_ids, "train": train_ids, "iters": iters,
                                                     "steps_done": done, "oom_skipped": failed,
                                                     "train_seconds": round(time.time() - t0, 1)})
    return {"checkpoint": str(out), "metrics": metrics, "final_loss": float(np.mean(losses[-100:])) if losses else None}


def evaluate(seg, data: dict, classes: list | None = None) -> dict:
    """Per-class IoU against the held-out buildings' pseudo-labels (labelled points only)."""
    from .semantic import segment_region
    CL = list(classes or CLASSES)
    inter = np.zeros(len(CL))
    union = np.zeros(len(CL))
    correct = total = 0
    for k, d in data.items():
        pred, conf = segment_region(seg, d["xyz"].astype(np.float64), d["rgb"].astype(np.float32))
        lab = d["label"]
        m = lab != IGNORE
        p, g = pred[m].astype(int), lab[m].astype(int)
        correct += int((p == g).sum())
        total += int(m.sum())
        for c in range(len(CL)):
            inter[c] += np.sum((p == c) & (g == c))
            union[c] += np.sum((p == c) | (g == c))
    iou = {CL[c]: (round(float(inter[c] / union[c]), 3) if union[c] else None) for c in range(len(CL))}
    vals = [v for v in iou.values() if v is not None]
    return {"holdout_buildings": list(data), "overall_accuracy": round(correct / max(total, 1), 4),
            "mIoU": round(float(np.mean(vals)), 4) if vals else None, "IoU": iou, "points": total}


def save_checkpoint(seg, name: str, base: str, metrics: dict, info: dict, classes: list | None = None) -> Path:
    CL = list(classes or CLASSES)
    import torch
    root = MODELS_DIR / "ptv3" / name
    root.mkdir(parents=True, exist_ok=True)
    state = {**{f"backbone.{k}": v.cpu() for k, v in seg.backbone.state_dict().items()},
             **{f"seg_head.{k}": v.cpu() for k, v in seg.head.state_dict().items()}}
    torch.save({"state_dict": state}, root / "model_best.pth")
    cfg = (MODELS_DIR / "ptv3" / base / "config.py").read_text()
    import re
    cfg = re.sub(r"num_classes=\d+", f"num_classes={len(CL)}", cfg)
    cfg = re.sub(r"\n# fine-tuned on site pseudo-labels.*", "", cfg, flags=re.S)
    cfg += f"\n# fine-tuned on site pseudo-labels (scan2bim.segmentation.finetune)\nsite_names = dict(names={tuple(CL)!r})\n"
    (root / "config.py").write_text(cfg)
    (root / "finetune.json").write_text(json.dumps({"base": base, "classes": CL, "metrics": metrics, **info}, indent=1))
    return root


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--name", default="site_finetuned")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--skip-labels", action="store_true")
    ap.add_argument("--labels-dir", default="labels", help="labels (pseudo) or labels_ref (reference model)")
    ap.add_argument("--base", default="s3dis", help="starting checkpoint (models/ptv3/<base>)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--freeze", default="embedding,enc.enc0,enc.enc1", help="frozen parameter prefixes")
    ap.add_argument("--classes", default="", help="comma-separated class list (default: building classes)")
    ap.add_argument("--block", type=float, default=3.5)
    ap.add_argument("--step", type=float, default=2.5)
    a = ap.parse_args()
    job = Path(a.job)
    if not a.skip_labels:
        print(json.dumps(build_pseudo_labels(job)["regions"])[:2000], flush=True)
    res = finetune(job, a.name, [h for h in a.holdout.split(",") if h], a.iters, progress=lambda m: print(m, flush=True),
                   labels_dir=a.labels_dir, base=a.base, lr=a.lr,
                   freeze=tuple(x for x in a.freeze.split(",") if x),
                   classes=[c for c in a.classes.split(",") if c] or None, block=a.block, step=a.step)
    print(json.dumps(res, indent=1))
