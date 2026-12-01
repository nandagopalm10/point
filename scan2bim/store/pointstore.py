"""Disk-backed, spatially partitioned point store.

Layout of a store directory::

    index.json                 offset, bounds, leaf table, LOD table, sources
    ingest_state.json          checkpoint for resumable ingest
    raw/<i>_<j>_<k>.bin        pass-1 tile buckets (append-only, deleted after build)
    leaves/<leaf>.npy          original-resolution points of one octree leaf (Morton ordered)
    lod/<voxel_mm>/<leaf>.npy  voxel-subsampled working resolutions (indices into leaf + point data)

Coordinates are stored as float32 relative to a float64 ``offset`` so that the
original georeferenced coordinates are preserved exactly up to float32 rounding
of the local part (sub-0.1 mm for buildings up to several hundred metres).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

POINT_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("i", "<u2"),
    ("nx", "i1"), ("ny", "i1"), ("nz", "i1"),
    ("scan", "<u2"),
    ("src", "<u4"),
])

MAX_LEAF_POINTS = 12_000_000
FLUSH_BYTES = 768 * 1024 * 1024

ProgressFn = Callable[[float, str], None]


def _noop(_f: float, _m: str) -> None:
    pass


def _morton3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    def spread(v):
        v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
        v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
        v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
        v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
        return v
    return spread(ix) | (spread(iy) << np.uint64(1)) | (spread(iz) << np.uint64(2))


def voxel_keys(xyz: np.ndarray, voxel: float) -> np.ndarray:
    """Global-grid voxel keys (int64 triplets packed) so tiles never disagree at seams."""
    q = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def voxel_subsample(xyz: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (representative indices, inverse map point->voxel, counts).

    The representative is the measured point closest to the voxel centroid, so no
    synthetic averaged coordinates enter the working resolutions.
    """
    if len(xyz) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    keys = voxel_keys(xyz, voxel)
    uniq, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n = len(uniq)
    cen = np.column_stack([np.bincount(inverse, weights=xyz[:, k], minlength=n) for k in range(3)])
    cen /= counts[:, None]
    d = np.einsum("ij,ij->i", xyz - cen[inverse], xyz - cen[inverse])
    order = np.lexsort((d, inverse))
    first = np.r_[True, inverse[order][1:] != inverse[order][:-1]]
    rep = order[first]
    return rep, inverse, counts


@dataclass
class Leaf:
    key: str
    bounds_min: list
    bounds_max: list
    count: int


class PointStore:
    LODS = (0.01, 0.02, 0.05, 0.10)

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index_path = self.root / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else None

    # ------------------------------------------------------------------ queries
    @property
    def offset(self) -> np.ndarray:
        return np.asarray(self.index["offset"], dtype=np.float64)

    @property
    def leaves(self) -> list[dict]:
        return self.index["leaves"]

    def leaf_path(self, key: str) -> Path:
        return self.root / "leaves" / f"{key}.npy"

    def lod_path(self, voxel: float, key: str) -> Path:
        return self.root / "lod" / f"{int(round(voxel * 1000))}" / f"{key}.npy"

    def read_leaf(self, key: str, mmap: bool = True) -> np.ndarray:
        return np.load(self.leaf_path(key), mmap_mode="r" if mmap else None)

    def read_lod(self, voxel: float, key: str) -> np.ndarray:
        """Structured points of a working resolution for one leaf."""
        idx = np.load(self.lod_path(voxel, key))
        return np.asarray(self.read_leaf(key)[idx]), idx

    def leaves_in_box(self, lo, hi) -> list[dict]:
        lo, hi = np.asarray(lo), np.asarray(hi)
        out = []
        for leaf in self.leaves:
            bmin, bmax = np.asarray(leaf["bounds_min"]), np.asarray(leaf["bounds_max"])
            if np.all(bmax >= lo) and np.all(bmin <= hi):
                out.append(leaf)
        return out

    def query_box(self, lo, hi, voxel: float | None = None, fields=("xyz",)) -> dict:
        """Gather points (local coordinates) inside an axis-aligned box, streaming leaves."""
        lo, hi = np.asarray(lo, dtype=np.float32), np.asarray(hi, dtype=np.float32)
        parts = []
        for leaf in self.leaves_in_box(lo, hi):
            pts = self.read_lod(voxel, leaf["key"])[0] if voxel else np.asarray(self.read_leaf(leaf["key"]))
            m = ((pts["x"] >= lo[0]) & (pts["x"] <= hi[0]) & (pts["y"] >= lo[1]) & (pts["y"] <= hi[1])
                 & (pts["z"] >= lo[2]) & (pts["z"] <= hi[2]))
            if m.any():
                parts.append(pts[m])
        pts = np.concatenate(parts) if parts else np.zeros(0, POINT_DTYPE)
        return pts

    @staticmethod
    def xyz(pts: np.ndarray) -> np.ndarray:
        return np.column_stack((pts["x"], pts["y"], pts["z"])).astype(np.float64)

    @staticmethod
    def rgb(pts: np.ndarray) -> np.ndarray:
        return np.column_stack((pts["r"], pts["g"], pts["b"]))

    @staticmethod
    def file_normals(pts: np.ndarray) -> np.ndarray:
        return np.column_stack((pts["nx"], pts["ny"], pts["nz"])).astype(np.float32) / 127.0

    def gather_lod(self, voxel: float) -> np.ndarray:
        parts = [self.read_lod(voxel, leaf["key"])[0] for leaf in self.leaves]
        return np.concatenate(parts) if parts else np.zeros(0, POINT_DTYPE)

    def total_points(self) -> int:
        return int(sum(leaf["count"] for leaf in self.leaves))


# ====================================================================== building

class StoreBuilder:
    """Two-pass out-of-core ingest: bucket into coarse tiles, then build octree leaves."""

    def __init__(self, root: str | Path, tile_size: float = 8.0, progress: ProgressFn = _noop,
                 chunk_size: int = 2_000_000):
        self.chunk_size = int(chunk_size)
        self.root = Path(root)
        self.tile_size = float(tile_size)
        self.progress = progress
        self.raw_dir = self.root / "raw"
        self.state_path = self.root / "ingest_state.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(exist_ok=True)
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "offset": None, "done_chunks": {}, "tile_sizes": {}, "sources": [], "scans": [],
            "bounds_min": None, "bounds_max": None, "points": 0, "pass1_complete": False,
        }
        self._buffers: dict[str, list[bytes]] = {}
        self._buffered = 0

    def _save_state(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.state_path)

    def _restore_checkpoint(self):
        """Truncate raw buckets to the last checkpointed size (crash recovery)."""
        sizes = self.state["tile_sizes"]
        for p in self.raw_dir.glob("*.bin"):
            want = sizes.get(p.stem, 0)
            if p.stat().st_size != want:
                with open(p, "r+b") as f:
                    f.truncate(want)
        for p in self.raw_dir.glob("*.bin"):
            if p.stat().st_size == 0 and p.stem not in sizes:
                p.unlink()

    def _flush(self):
        for key, chunks in self._buffers.items():
            with open(self.raw_dir / f"{key}.bin", "ab") as f:
                for c in chunks:
                    f.write(c)
                self.state["tile_sizes"][key] = f.tell()
        self._buffers.clear()
        self._buffered = 0

    def add_sources(self, paths: Iterable[str | Path]) -> None:
        from ..ingest.readers import open_reader

        self._restore_checkpoint()
        paths = [str(p) for p in paths]
        if self.state["pass1_complete"]:
            return
        # metadata first (cheap) so total work is known
        metas, offset_scan = [], 0
        for p in paths:
            r = open_reader(p, scan_id_offset=offset_scan)
            m = r.metadata()
            r.close()
            metas.append(m)
            offset_scan += len(m.scans)
        total = sum(m.point_count for m in metas) or 1
        self.state["sources"] = [m.to_dict() for m in metas]
        self.state["scans"] = [s.__dict__ for m in metas for s in m.scans]
        seen = 0
        t0 = time.time()
        for m in metas:
            r = open_reader(m.path, scan_id_offset=m.scans[0].scan_id)
            for si, scan in enumerate(m.scans):
                ck = f"{m.path}::{si}"
                done = self.state["done_chunks"].get(ck, -1)
                if done == -2:  # whole scan finished
                    seen += scan.point_count
                    continue
                for ci, chunk in enumerate(r.iter_scan(si, chunk_size=self.chunk_size)):
                    seen += len(chunk.xyz)
                    if ci <= done:
                        continue
                    self._ingest_chunk(chunk)
                    if self._buffered >= FLUSH_BYTES:
                        self._flush()
                        self.state["done_chunks"][ck] = ci
                        self._save_state()
                    el = time.time() - t0
                    self.progress(min(seen / total, 1.0) * 0.6,
                                  f"ingest {Path(m.path).name} scan {si}: {seen:,}/{total:,} points ({el:.0f}s)")
                self._flush()
                self.state["done_chunks"][ck] = -2
                self._save_state()
            r.close()
        self.state["pass1_complete"] = True
        self._save_state()

    def _ingest_chunk(self, chunk):
        if self.state["offset"] is None:
            self.state["offset"] = np.floor(chunk.xyz.mean(axis=0)).tolist()
        off = np.asarray(self.state["offset"])
        local = chunk.xyz - off
        lo, hi = local.min(axis=0), local.max(axis=0)
        bmin, bmax = self.state["bounds_min"], self.state["bounds_max"]
        self.state["bounds_min"] = lo.tolist() if bmin is None else np.minimum(bmin, lo).tolist()
        self.state["bounds_max"] = hi.tolist() if bmax is None else np.maximum(bmax, hi).tolist()
        self.state["points"] += len(local)
        rec = np.empty(len(local), POINT_DTYPE)
        rec["x"], rec["y"], rec["z"] = local[:, 0], local[:, 1], local[:, 2]
        if chunk.rgb is not None:
            rec["r"], rec["g"], rec["b"] = chunk.rgb[:, 0], chunk.rgb[:, 1], chunk.rgb[:, 2]
        else:
            rec["r"] = rec["g"] = rec["b"] = 0
        rec["i"] = (chunk.intensity * 65535).astype(np.uint16) if chunk.intensity is not None else 0
        if chunk.normals is not None:
            q = np.clip(np.round(chunk.normals * 127), -127, 127).astype(np.int8)
            rec["nx"], rec["ny"], rec["nz"] = q[:, 0], q[:, 1], q[:, 2]
        else:
            rec["nx"] = rec["ny"] = rec["nz"] = 0
        rec["scan"] = chunk.scan_id
        rec["src"] = chunk.source_index
        t = np.floor(local / self.tile_size).astype(np.int64)
        t += 32768
        tk = (t[:, 0] << 32) | (t[:, 1] << 16) | t[:, 2]
        order = np.argsort(tk, kind="stable")
        tk_s = tk[order]
        rec = rec[order]
        bounds = np.flatnonzero(np.r_[True, tk_s[1:] != tk_s[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = int(tk_s[a])
            ix, iy, iz = (k >> 32) - 32768, ((k >> 16) & 0xFFFF) - 32768, (k & 0xFFFF) - 32768
            key = f"{ix}_{iy}_{iz}"
            buf = rec[a:b].tobytes()
            self._buffers.setdefault(key, []).append(buf)
            self._buffered += len(buf)

    # ------------------------------------------------------------- pass 2
    def build(self, workers: int | None = None, keep_raw: bool = False) -> PointStore:
        if (self.root / "index.json").exists() and self.state.get("build_complete"):
            return PointStore(self.root)
        workers = workers or max(1, min(os.cpu_count() or 2, 8))
        raw = sorted(self.raw_dir.glob("*.bin"))
        (self.root / "leaves").mkdir(exist_ok=True)
        for v in PointStore.LODS:
            (self.root / "lod" / str(int(round(v * 1000)))).mkdir(parents=True, exist_ok=True)
        done = set(self.state.get("built_tiles", []))
        leaves = list(self.state.get("leaves", []))
        todo = [p for p in raw if p.stem not in done]
        total_bytes = sum(p.stat().st_size for p in raw) or 1
        done_bytes = sum(p.stat().st_size for p in raw if p.stem in done)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_build_tile, str(p), str(self.root), self.tile_size): p for p in todo}
            from concurrent.futures import as_completed
            for fut in as_completed(futs):
                p = futs[fut]
                leaves.extend(fut.result())
                done.add(p.stem)
                done_bytes += p.stat().st_size
                self.state["built_tiles"] = sorted(done)
                self.state["leaves"] = leaves
                self._save_state()
                self.progress(0.6 + 0.4 * done_bytes / total_bytes,
                              f"octree leaves built for {len(done)}/{len(raw)} tiles")
        index = {
            "version": 1,
            "offset": self.state["offset"],
            "bounds_min": self.state["bounds_min"],
            "bounds_max": self.state["bounds_max"],
            "points": int(sum(leaf["count"] for leaf in leaves)),
            "tile_size": self.tile_size,
            "lods": list(PointStore.LODS),
            "lod_points": {str(int(round(v * 1000))): int(sum(leaf["lod_counts"][i] for leaf in leaves))
                           for i, v in enumerate(PointStore.LODS)},
            "leaves": sorted(leaves, key=lambda l: l["key"]),
            "sources": self.state["sources"],
            "scans": self.state["scans"],
            "point_dtype": [list(t) for t in POINT_DTYPE.descr],
        }
        tmp = self.root / "index.tmp"
        tmp.write_text(json.dumps(index))
        os.replace(tmp, self.root / "index.json")
        self.state["build_complete"] = True
        self._save_state()
        if not keep_raw:
            shutil.rmtree(self.raw_dir, ignore_errors=True)
        return PointStore(self.root)


def _write_leaf(pts: np.ndarray, key: str, root: Path) -> dict:
    xyz = np.column_stack((pts["x"], pts["y"], pts["z"])).astype(np.float64)
    lo = xyz.min(axis=0)
    q = np.floor((xyz - lo) / 0.005).astype(np.int64)
    order = np.argsort(_morton3(q[:, 0], q[:, 1], q[:, 2]), kind="stable")
    pts = pts[order]
    xyz = xyz[order]
    np.save(root / "leaves" / f"{key}.npy", pts)
    lod_counts = []
    for v in PointStore.LODS:
        rep, _, _ = voxel_subsample(xyz, v)
        rep.sort()
        np.save(root / "lod" / str(int(round(v * 1000))) / f"{key}.npy", rep.astype(np.uint32))
        lod_counts.append(int(len(rep)))
    return {"key": key, "bounds_min": xyz.min(axis=0).tolist(), "bounds_max": xyz.max(axis=0).tolist(),
            "count": int(len(pts)), "lod_counts": lod_counts}


def _split(pts: np.ndarray, key: str, lo: np.ndarray, size: float, root: Path, out: list):
    if len(pts) <= MAX_LEAF_POINTS or size <= 0.5:
        out.append(_write_leaf(pts, key, root))
        return
    half = size / 2
    xyz = np.column_stack((pts["x"], pts["y"], pts["z"]))
    o = ((xyz - lo) >= half).astype(np.int8)
    code = o[:, 0] + 2 * o[:, 1] + 4 * o[:, 2]
    for c in range(8):
        m = code == c
        if m.any():
            sub_lo = lo + half * np.array([c & 1, (c >> 1) & 1, (c >> 2) & 1])
            _split(pts[m], f"{key}-{c}", sub_lo, half, root, out)


def _build_tile(raw_path: str, root: str, tile_size: float) -> list[dict]:
    raw_path = Path(raw_path)
    pts = np.fromfile(raw_path, dtype=POINT_DTYPE)
    if len(pts) == 0:
        return []
    ix, iy, iz = (int(v) for v in raw_path.stem.split("_"))
    lo = np.array([ix, iy, iz], dtype=np.float64) * tile_size
    out: list[dict] = []
    _split(pts, raw_path.stem, lo, tile_size, Path(root), out)
    return out


def build_store(paths, root, tile_size=8.0, progress: ProgressFn = _noop, workers=None) -> PointStore:
    b = StoreBuilder(root, tile_size=tile_size, progress=progress)
    b.add_sources(paths)
    return b.build(workers=workers)


def sparse_add(acc: np.ndarray, lin: np.ndarray, weights: np.ndarray | None = None) -> None:
    """acc[lin] += 1 (or += weights) without a full-size temporary: memory scales with the
    points of one leaf, not with the site area (bincount(minlength=H*W) allocates H*W)."""
    if len(lin) == 0:
        return
    u, inv = np.unique(lin, return_inverse=True)
    if weights is None:
        acc[u] += np.bincount(inv).astype(acc.dtype)
    else:
        acc[u] += np.bincount(inv, weights=weights).astype(acc.dtype)
