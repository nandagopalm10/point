"""Point Transformer V3 semantic segmentation (pretrained Pointcept checkpoints).

Inference mirrors Pointcept's ``SemSegTester`` preprocessing for the S3DIS model:
CenterShift(z) -> NormalizeColor -> GridSample(0.02) -> CenterShift(xy) and
features = [colour, normal].  Large scenes are processed as overlapping blocks;
per-point class probabilities are averaged over all blocks that see a point.
"""
from __future__ import annotations

import ast
import json
import gc
from pathlib import Path

import numpy as np

from ..config import MODELS_DIR

S3DIS_CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
                 "table", "chair", "sofa", "bookcase", "board", "clutter"]


def _read_backbone_cfg(config_path: Path) -> dict:
    """Extract ``model.backbone`` kwargs from a Pointcept config without executing it."""
    tree = ast.parse(config_path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "model":
            call = node.value
            for kw in call.keywords:
                if kw.arg == "backbone":
                    cfg = {k.arg: ast.literal_eval(k.value) for k in kw.value.keywords}
                    cfg.pop("type", None)
                    return cfg
                if kw.arg == "backbone_out_channels":
                    pass
    raise ValueError(f"no model.backbone in {config_path}")


def _read_scalar(config_path: Path, key: str):
    tree = ast.parse(config_path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "model":
            for kw in node.value.keywords:
                if kw.arg == key:
                    return ast.literal_eval(kw.value)
    return None


def _read_names(config_path: Path) -> list[str] | None:
    """Class names declared in a Pointcept config (``names=(...)`` in the data section)."""
    tree = ast.parse(config_path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "names":
            try:
                v = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v):
                return list(v)
    return None


def available(model_name: str = "s3dis") -> tuple[bool, str]:
    ckpt = MODELS_DIR / "ptv3" / model_name / "model_best.pth"
    if not ckpt.exists():
        return False, f"checkpoint missing: {ckpt}"
    import zipfile
    if not zipfile.is_zipfile(ckpt):  # torch checkpoints are zip archives; a partial download is not
        return False, f"checkpoint incomplete or corrupt: {ckpt} ({ckpt.stat().st_size} bytes)"
    try:
        import torch  # noqa: F401
        import spconv.pytorch  # noqa: F401
        import torch_scatter  # noqa: F401
    except Exception as exc:  # dependency absent -> geometric fallback is used
        return False, f"PTv3 runtime unavailable: {exc}"
    return True, "ok"


class PTv3Segmenter:
    def __init__(self, model_name: str = "s3dis", device: str | None = None, fp16: bool = False):
        import torch

        from .ptv3 import PointTransformerV3

        self.torch = torch
        root = MODELS_DIR / "ptv3" / model_name
        cfg_path = root / "config.py"
        bb = _read_backbone_cfg(cfg_path)
        for k in ("pdnorm_bn", "pdnorm_ln", "pdnorm_decouple", "pdnorm_adaptive", "pdnorm_affine",
                  "pdnorm_conditions"):
            bb.pop(k, None)
        if "cls_mode" in bb:  # older Pointcept configs; renamed enc_mode in the model code
            bb["enc_mode"] = bb.pop("cls_mode")
        import inspect
        accepted = set(inspect.signature(PointTransformerV3.__init__).parameters)
        bb = {k: v for k, v in bb.items() if k in accepted}
        bb["enable_flash"] = False  # flash-attn kernels are not installed; math is identical
        if not bb.get("enable_rpe", False):
            # without flash attention the attention matrix is materialised: keep patches small
            bb["enc_patch_size"] = tuple(min(p, 256) for p in bb["enc_patch_size"])
            bb["dec_patch_size"] = tuple(min(p, 256) for p in bb["dec_patch_size"])
        self.num_classes = _read_scalar(cfg_path, "num_classes")
        out_ch = _read_scalar(cfg_path, "backbone_out_channels") or 64
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device == "cuda"
        self.backbone = PointTransformerV3(**bb)
        self.head = torch.nn.Linear(out_ch, self.num_classes)
        state = torch.load(root / "model_best.pth", map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        bstate, hstate = {}, {}
        for k, v in state.items():
            k = k.replace("module.", "", 1) if k.startswith("module.") else k
            if k.startswith("backbone."):
                bstate[k[len("backbone."):]] = v
            elif k.startswith("seg_head."):
                hstate[k[len("seg_head."):]] = v
        missing, unexpected = self.backbone.load_state_dict(bstate, strict=False)
        if missing:
            raise RuntimeError(f"PTv3 checkpoint mismatch, missing keys: {missing[:5]}")
        self.head.load_state_dict(hstate)
        try:
            self.backbone.to(self.device).eval()
            self.head.to(self.device).eval()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # GPU occupied by another process: run on CPU rather than fail
            self.to_cpu()
            self.backbone.eval()
            self.head.eval()
        names = _read_names(cfg_path)
        ft = root / "finetune.json"
        if ft.exists():   # site fine-tuned checkpoint: its own class list
            names = json.loads(ft.read_text())["classes"]
        if model_name == "s3dis":
            self.classes = S3DIS_CLASSES
        elif names and len(names) == self.num_classes:
            self.classes = names
        else:
            self.classes = [str(i) for i in range(self.num_classes)]
        self.grid = 0.02
        if not hasattr(self, "max_points"):
            self.max_points = 260_000 if self.device == "cuda" else 120_000

    # ----------------------------------------------------------------- one block
    def _infer_block(self, coord: np.ndarray, color: np.ndarray, normal: np.ndarray) -> np.ndarray:
        """coord (n,3) metres, color (n,3) 0..255, normal (n,3). Returns probs (n, C) float32."""
        torch = self.torch
        from .ptv3.structure import Point

        c = coord - np.array([coord[:, 0].mean(), coord[:, 1].mean(), coord[:, 2].min()])
        grid_coord = np.floor(c / self.grid).astype(np.int64)
        grid_coord -= grid_coord.min(axis=0)
        # one point per voxel (inputs are already 2 cm subsampled; this guards duplicates)
        key = grid_coord[:, 0] * 73856093 ^ grid_coord[:, 1] * 19349663 ^ grid_coord[:, 2] * 83492791
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        cc = c[first]
        cc[:, :2] -= cc[:, :2].mean(axis=0)
        feat = np.concatenate([color[first] / 127.5 - 1.0, normal[first]], axis=1).astype(np.float32)
        data = Point({
            "coord": torch.from_numpy(cc.astype(np.float32)).to(self.device),
            "grid_coord": torch.from_numpy(grid_coord[first]).to(self.device),
            "feat": torch.from_numpy(feat).to(self.device),
            "offset": torch.tensor([len(first)], device=self.device),
        })
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.fp16, dtype=torch.float16):
            point = self.backbone(data)
            logits = self.head(point.feat)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        del data, point, logits
        return probs[inverse]

    def _is_oom(self, exc: BaseException) -> bool:
        return isinstance(exc, self.torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()

    def to_cpu(self):
        self.device = "cpu"
        self.fp16 = False
        self.backbone.to("cpu")
        self.head.to("cpu")
        self.max_points = 120_000

    def infer_block(self, coord, color, normal, _depth: int = 0) -> np.ndarray:
        n = len(coord)
        if n == 0:
            return np.zeros((0, self.num_classes), np.float32)
        if n <= self.max_points:
            try:
                return self._infer_block(coord, color, normal)
            except RuntimeError as exc:
                if self._is_oom(exc):
                    self.torch.cuda.empty_cache()
                    gc.collect()
                    if n < 30_000 and self.device == "cuda":
                        # the GPU is exhausted (e.g. shared with another job): continue on CPU
                        self.to_cpu()
                        return self._infer_block(coord, color, normal)
                elif self.fp16 and "suitable algorithm" in str(exc):
                    # spconv has no fp16 implicit-GEMM kernel for some GPUs: retry in fp32
                    self.fp16 = False
                    return self._infer_block(coord, color, normal)
                else:
                    raise
        # split along the longer horizontal axis with 0.5 m overlap and average
        ax = int(np.argmax(np.ptp(coord[:, :2], axis=0)))
        mid = np.median(coord[:, ax])
        a = coord[:, ax] <= mid + 0.5
        b = coord[:, ax] >= mid - 0.5
        if a.all() or b.all():  # cannot split further: random half
            idx = np.random.default_rng(0).permutation(n)
            a = np.zeros(n, bool); a[idx[: n // 2]] = True
            b = ~a
        out = np.zeros((n, self.num_classes), np.float32)
        cnt = np.zeros(n, np.float32)
        for m in (a, b):
            out[m] += self.infer_block(coord[m], color[m], normal[m], _depth + 1)
            cnt[m] += 1
        return out / cnt[:, None]


def orient_normals(xyz: np.ndarray, normals: np.ndarray, viewpoint: np.ndarray) -> np.ndarray:
    """Flip normals to face the viewpoint (S3DIS normals face into the room)."""
    d = viewpoint[None, :] - xyz
    flip = np.einsum("ij,ij->i", d, normals) < 0
    out = normals.copy()
    out[flip] *= -1
    return out
