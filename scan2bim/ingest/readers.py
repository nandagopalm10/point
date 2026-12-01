"""Streaming point cloud readers.

Every reader yields ``PointChunk`` objects of bounded size so that no input file is
ever fully materialised in memory.  Coordinates are returned in float64 in the
file's world frame (E57 scan poses applied), together with the per-scan source index
so that every processed point can be traced back to the original record.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

DEFAULT_CHUNK = 2_000_000


@dataclass
class PointChunk:
    xyz: np.ndarray                 # (n, 3) float64 world coordinates
    rgb: np.ndarray | None          # (n, 3) uint8 or None
    intensity: np.ndarray | None    # (n,) float32 normalised 0..1 or None
    scan_id: int                    # global scan index within the job
    source_index: np.ndarray        # (n,) uint32 record index inside the scan
    scan_position: np.ndarray | None = None  # (3,) scanner origin in world frame
    normals: np.ndarray | None = None        # (n, 3) float32 if the file carries normals


@dataclass
class ScanInfo:
    scan_id: int
    file: str
    name: str
    point_count: int
    has_color: bool
    has_intensity: bool
    pose_rotation: list = field(default_factory=lambda: np.eye(3).tolist())
    pose_translation: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    extra: dict = field(default_factory=dict)


@dataclass
class SourceMetadata:
    path: str
    format: str
    size_bytes: int
    point_count: int
    scans: list[ScanInfo]
    bounds_min: list | None = None
    bounds_max: list | None = None
    crs_wkt: str | None = None
    crs_epsg: int | None = None
    units: str = "metre"
    has_color: bool = False
    has_intensity: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["scans"] = [s.__dict__ for s in self.scans]
        return d


def file_sha256(path: str | Path, block: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- E57

def _quat_to_matrix(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _e57_child(node, name):
    from pye57.utils import get_node

    try:
        if node.isDefined(name):
            return get_node(node, name)
    except Exception:  # pye57 raises on missing optional children
        return None
    return None


def _e57_float(node, name, default=None):
    child = _e57_child(node, name)
    if child is None:
        return default
    try:
        return float(child.value())
    except Exception:
        return default


def _e57_str(node, name, default=""):
    child = _e57_child(node, name)
    if child is None:
        return default
    try:
        return str(child.value())
    except Exception:
        return default


class E57Reader:
    """Chunked E57 reader on top of libE57 (pye57)."""

    def __init__(self, path: str | Path, scan_id_offset: int = 0):
        import pye57

        self.path = str(path)
        self.pye57 = pye57
        self.e57 = pye57.E57(self.path, mode="r")
        self.scan_id_offset = scan_id_offset
        self.data3d = self.e57.data3d

    @property
    def scan_count(self) -> int:
        return int(self.e57.scan_count)

    def _scan_node(self, index):
        return self.e57.get_header(index).node

    def scan_info(self, index: int) -> ScanInfo:
        scan = self._scan_node(index)
        points = _e57_child(scan, "points")
        proto = self.pye57.libe57.StructureNode(points.prototype())
        fields = [proto.get(i).elementName() for i in range(proto.childCount())]
        rot, trans = np.eye(3), np.zeros(3)
        pose = _e57_child(scan, "pose")
        if pose is not None:
            r = _e57_child(pose, "rotation")
            if r is not None:
                rot = _quat_to_matrix(_e57_float(r, "w", 1.0), _e57_float(r, "x", 0.0),
                                      _e57_float(r, "y", 0.0), _e57_float(r, "z", 0.0))
            t = _e57_child(pose, "translation")
            if t is not None:
                trans = np.array([_e57_float(t, "x", 0.0), _e57_float(t, "y", 0.0),
                                  _e57_float(t, "z", 0.0)])
        extra = {"fields": fields, "guid": _e57_str(scan, "guid"),
                 "sensor_model": _e57_str(scan, "sensorModel"),
                 "sensor_vendor": _e57_str(scan, "sensorVendor"),
                 "acquisition_start": None}
        for lim_name in ("colorLimits", "intensityLimits"):
            lim = _e57_child(scan, lim_name)
            if lim is not None:
                keys = [lim.get(i).elementName() for i in range(lim.childCount())]
                extra[lim_name] = {k: _e57_float(lim, k) for k in keys}
        return ScanInfo(
            scan_id=self.scan_id_offset + index,
            file=self.path,
            name=_e57_str(scan, "name", f"scan_{index}"),
            point_count=int(points.childCount()),
            has_color="colorRed" in fields,
            has_intensity="intensity" in fields,
            pose_rotation=rot.tolist(),
            pose_translation=trans.tolist(),
            extra=extra,
        )

    def metadata(self) -> SourceMetadata:
        scans = [self.scan_info(i) for i in range(self.scan_count)]
        root = self.e57.root
        crs = _e57_str(root, "coordinateMetadata") or None
        return SourceMetadata(
            path=self.path, format="e57", size_bytes=Path(self.path).stat().st_size,
            point_count=sum(s.point_count for s in scans), scans=scans, crs_wkt=crs,
            has_color=any(s.has_color for s in scans),
            has_intensity=any(s.has_intensity for s in scans),
            extra={"guid": _e57_str(root, "guid"), "format_name": _e57_str(root, "formatName"),
                   "library_version": _e57_str(root, "e57LibraryVersion")},
        )

    def iter_scan(self, index: int, chunk_size: int = DEFAULT_CHUNK) -> Iterator[PointChunk]:
        info = self.scan_info(index)
        fields = info.extra["fields"]
        scan = self._scan_node(index)
        points = _e57_child(scan, "points")
        cap = int(min(chunk_size, max(info.point_count, 1)))
        spherical = "cartesianX" not in fields
        wanted = (["sphericalRange", "sphericalAzimuth", "sphericalElevation"] if spherical
                  else ["cartesianX", "cartesianY", "cartesianZ"])
        for opt in ("cartesianInvalidState", "sphericalInvalidState", "colorRed", "colorGreen",
                    "colorBlue", "intensity", "nor:normalX", "nor:normalY", "nor:normalZ"):
            if opt in fields:
                wanted.append(opt)
        libe57 = self.pye57.libe57
        arrays, buffers = {}, libe57.VectorSourceDestBuffer()
        for name in wanted:
            if name.startswith("nor:"):
                arr = np.empty(cap, "f")
                buf = libe57.SourceDestBuffer(self.e57.image_file, name, arr, cap, True, True)
            elif name.startswith("color"):
                # read colours as uint16 so 16-bit scanners are not truncated
                arr = np.empty(cap, "H")
                buf = libe57.SourceDestBuffer(self.e57.image_file, name, arr, cap, True, True)
            else:
                arr, buf = self.e57.make_buffer(name, cap)
            arrays[name] = arr
            buffers.append(buf)
        has_normals = "nor:normalX" in arrays
        rot = np.asarray(info.pose_rotation)
        trans = np.asarray(info.pose_translation)
        clim = info.extra.get("colorLimits") or {}
        cmin = clim.get("colorRedMinimum") or 0.0
        cmax = clim.get("colorRedMaximum")
        ilim = info.extra.get("intensityLimits") or {}
        imin = ilim.get("intensityMinimum") or 0.0
        imax = ilim.get("intensityMaximum")
        reader = points.reader(buffers)
        offset = 0
        try:
            while True:
                n = reader.read()
                if n == 0:
                    break
                if spherical:
                    r = arrays["sphericalRange"][:n]
                    az = arrays["sphericalAzimuth"][:n]
                    el = arrays["sphericalElevation"][:n]
                    local = np.column_stack((r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az),
                                             r * np.sin(el)))
                    inv = arrays.get("sphericalInvalidState")
                else:
                    local = np.column_stack((arrays["cartesianX"][:n], arrays["cartesianY"][:n],
                                             arrays["cartesianZ"][:n])).astype(np.float64)
                    inv = arrays.get("cartesianInvalidState")
                valid = np.isfinite(local).all(axis=1)
                if inv is not None:
                    valid &= inv[:n] == 0
                src = np.arange(offset, offset + n, dtype=np.uint32)[valid]
                world = local[valid] @ rot.T + trans
                rgb = None
                if info.has_color:
                    c = np.column_stack((arrays["colorRed"][:n], arrays["colorGreen"][:n],
                                         arrays["colorBlue"][:n])).astype(np.float64)[valid]
                    if cmax is None:  # limits missing: infer 8 or 16 bit from the first chunk
                        cmax = 65535.0 if c.max(initial=0) > 255 else 255.0
                    scale = 255.0 / max(cmax - cmin, 1e-9)
                    rgb = np.clip((c - cmin) * scale, 0, 255).astype(np.uint8)
                inten = None
                if info.has_intensity:
                    v = arrays["intensity"][:n].astype(np.float64)[valid]
                    if imax is None:
                        imax = 1.0 if v.max(initial=0) <= 1.0 else (
                            255.0 if v.max() <= 255 else (65535.0 if v.max() <= 65535 else 2048.0))
                    inten = np.clip((v - imin) / max(imax - imin, 1e-9), 0, 1).astype(np.float32)
                normals = None
                if has_normals:
                    nl = np.column_stack((arrays["nor:normalX"][:n], arrays["nor:normalY"][:n],
                                          arrays["nor:normalZ"][:n])).astype(np.float32)[valid]
                    normals = nl @ rot.T.astype(np.float32)
                offset += n
                if len(world):
                    yield PointChunk(world, rgb, inten, info.scan_id, src, trans.copy(), normals)
        finally:
            reader.close()

    def close(self):
        self.e57.close()


# --------------------------------------------------------------------- LAS / LAZ

def _las_crs(header):
    wkt, epsg = None, None
    try:
        crs = header.parse_crs()
        if crs is not None:
            wkt = crs.to_wkt()
            epsg = crs.to_epsg()
    except Exception:
        pass
    if wkt is None:
        for vlr in list(header.vlrs) + list(getattr(header, "evlrs", None) or []):
            if vlr.record_id in (2112,) and hasattr(vlr, "string"):
                wkt = vlr.string
            if vlr.record_id == 34735 and hasattr(vlr, "geo_keys"):
                for key in vlr.geo_keys:
                    if key.id in (3072, 2048) and key.value_offset > 0:
                        epsg = int(key.value_offset)
    return wkt, epsg


def _units_from_wkt(wkt: str | None) -> str:
    if not wkt:
        return "metre"
    low = wkt.lower()
    if "us survey foot" in low or "foot_us" in low:
        return "us_survey_foot"
    if "foot" in low or '"ft"' in low:
        return "foot"
    return "metre"


UNIT_SCALE = {"metre": 1.0, "foot": 0.3048, "us_survey_foot": 1200.0 / 3937.0}


class LasReader:
    def __init__(self, path: str | Path, scan_id_offset: int = 0):
        import laspy

        self.laspy = laspy
        self.path = str(path)
        self.scan_id_offset = scan_id_offset
        with laspy.open(self.path) as f:
            self.header = f.header

    @property
    def scan_count(self) -> int:
        return 1

    def metadata(self) -> SourceMetadata:
        h = self.header
        dims = {d.lower() for d in h.point_format.dimension_names}
        wkt, epsg = _las_crs(h)
        has_color = {"red", "green", "blue"}.issubset(dims)
        info = ScanInfo(scan_id=self.scan_id_offset, file=self.path, name=Path(self.path).stem,
                        point_count=int(h.point_count), has_color=has_color,
                        has_intensity="intensity" in dims,
                        extra={"point_format": int(h.point_format.id),
                               "scales": list(map(float, h.scales)),
                               "offsets": list(map(float, h.offsets))})
        return SourceMetadata(
            path=self.path, format="laz" if self.path.lower().endswith(".laz") else "las",
            size_bytes=Path(self.path).stat().st_size, point_count=int(h.point_count),
            scans=[info], bounds_min=list(map(float, h.mins)), bounds_max=list(map(float, h.maxs)),
            crs_wkt=wkt, crs_epsg=epsg, units=_units_from_wkt(wkt), has_color=has_color,
            has_intensity="intensity" in dims,
            extra={"version": str(h.version), "system_identifier": h.system_identifier,
                   "generating_software": h.generating_software,
                   "creation_date": str(h.creation_date) if h.creation_date else None},
        )

    def iter_scan(self, index: int = 0, chunk_size: int = DEFAULT_CHUNK) -> Iterator[PointChunk]:
        meta = self.metadata()
        unit = UNIT_SCALE.get(meta.units, 1.0)
        offset = 0
        with self.laspy.open(self.path) as f:
            dims = {d.lower() for d in f.header.point_format.dimension_names}
            has_rgb = {"red", "green", "blue"}.issubset(dims)
            color_div = None
            for rec in f.chunk_iterator(chunk_size):
                n = len(rec)
                xyz = np.column_stack((np.asarray(rec.x), np.asarray(rec.y),
                                       np.asarray(rec.z))).astype(np.float64) * unit
                valid = np.isfinite(xyz).all(axis=1)
                rgb = None
                if has_rgb:
                    c = np.column_stack((rec.red, rec.green, rec.blue))
                    if color_div is None:
                        color_div = 257.0 if c.max(initial=0) > 255 else 1.0
                    rgb = np.clip(c[valid] / color_div, 0, 255).astype(np.uint8)
                inten = None
                if "intensity" in dims:
                    inten = (np.asarray(rec.intensity, dtype=np.float32)[valid] / 65535.0)
                src = np.arange(offset, offset + n, dtype=np.uint32)[valid]
                offset += n
                if valid.any():
                    yield PointChunk(xyz[valid], rgb, inten, self.scan_id_offset, src)

    def close(self):
        pass


def open_reader(path: str | Path, scan_id_offset: int = 0):
    ext = Path(path).suffix.lower()
    if ext == ".e57":
        return E57Reader(path, scan_id_offset)
    if ext in (".las", ".laz"):
        return LasReader(path, scan_id_offset)
    from .generic_readers import AsciiReader, ObjReader, PlyReader
    if ext == ".ply":
        return PlyReader(path, scan_id_offset)
    if ext in (".xyz", ".txt", ".csv", ".pts"):
        return AsciiReader(path, scan_id_offset)
    if ext == ".obj":
        return ObjReader(path, scan_id_offset)
    if ext in (".rcp", ".rcs"):
        raise ValueError("Autodesk ReCap RCP/RCS is a closed format without an open-source reader: "
                         "export the project from ReCap as E57 (or LAS/PTS) and upload that")
    raise ValueError(f"Unsupported point cloud format: {ext}")


def validate_file(path: str | Path) -> dict:
    """Integrity check: header parses, point count > 0, a first chunk decodes."""
    path = Path(path)
    result = {"path": str(path), "ok": False, "errors": []}
    try:
        reader = open_reader(path)
        meta = reader.metadata()
        result["metadata"] = meta.to_dict()
        if meta.point_count <= 0:
            result["errors"].append("file declares zero points")
        else:
            first = next(reader.iter_scan(0, chunk_size=10_000), None)
            if first is None:
                result["errors"].append("no valid points could be decoded")
        reader.close()
        if path.suffix.lower() in (".las", ".laz"):
            hdr = reader.header
            if hdr.point_count and path.suffix.lower() == ".las":
                expected = hdr.offset_to_point_data + hdr.point_count * hdr.point_format.size
                if path.stat().st_size < expected:
                    result["errors"].append(
                        f"file truncated: {path.stat().st_size} bytes < expected {expected}")
        result["ok"] = not result["errors"]
    except Exception as exc:  # report, do not raise: validation is a user-facing check
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result
