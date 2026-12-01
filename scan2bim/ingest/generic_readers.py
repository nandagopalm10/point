"""Streaming readers for PLY, ASCII point formats (XYZ / TXT / CSV / PTS) and OBJ vertices.

Same contract as the E57 / LAS readers: ``metadata()`` and ``iter_scan()`` yielding bounded
``PointChunk`` objects, so files larger than RAM are never loaded whole.  Metadata needs
bounds and a point count; for formats without a header these come from one streaming pass.

* PLY: ascii, binary_little_endian, binary_big_endian; vertex x/y/z, optional
  red/green/blue (or r/g/b, diffuse_*), intensity / scalar_intensity, nx/ny/nz
* XYZ/TXT/CSV: whitespace or comma separated ``x y z [r g b]`` or ``x y z i [r g b]``
* PTS (Leica): first line = point count, then ``x y z intensity [r g b]``
  (intensity in -2048..2047)
* OBJ: ``v x y z [r g b]`` vertex records (faces are ignored: the scan is the vertex set)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from .readers import DEFAULT_CHUNK, PointChunk, ScanInfo, SourceMetadata

PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def _colour(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    if c.size and c.max() <= 1.0 + 1e-6 and c.max() > 0:
        c = c * 255.0
    elif c.size and c.max() > 255:
        c = c / 257.0
    return np.clip(c, 0, 255).astype(np.uint8)


class _Base:
    format = "points"

    def __init__(self, path: str | Path, scan_id_offset: int = 0):
        self.path = str(path)
        self.scan_id_offset = scan_id_offset
        self._meta: SourceMetadata | None = None

    @property
    def scan_count(self) -> int:
        return 1

    def _chunks(self, chunk_size: int) -> Iterator[tuple]:
        raise NotImplementedError

    def metadata(self) -> SourceMetadata:
        if self._meta is not None:
            return self._meta
        n, lo, hi = 0, None, None
        has_rgb = has_int = False
        for xyz, rgb, inten, _nrm in self._chunks(DEFAULT_CHUNK):
            if len(xyz) == 0:
                continue
            n += len(xyz)
            mn, mx = xyz.min(axis=0), xyz.max(axis=0)
            lo = mn if lo is None else np.minimum(lo, mn)
            hi = mx if hi is None else np.maximum(hi, mx)
            has_rgb |= rgb is not None
            has_int |= inten is not None
        info = ScanInfo(scan_id=self.scan_id_offset, file=self.path, name=Path(self.path).stem, point_count=n,
                        has_color=has_rgb, has_intensity=has_int)
        self._meta = SourceMetadata(
            path=self.path, format=self.format, size_bytes=Path(self.path).stat().st_size, point_count=n,
            scans=[info], bounds_min=None if lo is None else lo.tolist(), bounds_max=None if hi is None else hi.tolist(),
            has_color=has_rgb, has_intensity=has_int, extra={"bounds_source": "streaming pass"})
        return self._meta

    def iter_scan(self, index: int = 0, chunk_size: int = DEFAULT_CHUNK) -> Iterator[PointChunk]:
        offset = 0
        for xyz, rgb, inten, nrm in self._chunks(chunk_size):
            n = len(xyz)
            valid = np.isfinite(xyz).all(axis=1)
            src = np.arange(offset, offset + n, dtype=np.uint32)[valid]
            offset += n
            if valid.any():
                yield PointChunk(xyz[valid].astype(np.float64), None if rgb is None else rgb[valid],
                                 None if inten is None else inten[valid].astype(np.float32), self.scan_id_offset, src,
                                 None, None if nrm is None else nrm[valid].astype(np.float32))

    def close(self):
        pass


# --------------------------------------------------------------------------- PLY
class PlyReader(_Base):
    format = "ply"

    def __init__(self, path, scan_id_offset=0):
        super().__init__(path, scan_id_offset)
        self._parse_header()

    def _parse_header(self):
        with open(self.path, "rb") as f:
            if f.readline().strip() != b"ply":
                raise ValueError("not a PLY file")
            fmt, elements, cur = None, [], None
            while True:
                line = f.readline()
                if not line:
                    raise ValueError("PLY header not terminated")
                tok = line.decode("ascii", "replace").split()
                if not tok:
                    continue
                if tok[0] == "format":
                    fmt = tok[1]
                elif tok[0] == "element":
                    cur = {"name": tok[1], "count": int(tok[2]), "props": []}
                    elements.append(cur)
                elif tok[0] == "property" and cur is not None:
                    if tok[1] == "list":
                        cur["props"].append(("list", tok[2], tok[3], tok[4]))
                    else:
                        cur["props"].append((tok[2], tok[1]))
                elif tok[0] == "end_header":
                    break
            self.data_offset = f.tell()
        self.fmt = fmt
        self.elements = elements
        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError(f"unsupported PLY format {fmt}")
        names = [e["name"] for e in elements]
        if "vertex" not in names:
            raise ValueError("PLY has no vertex element")
        self.vertex = elements[names.index("vertex")]
        if any(p[0] == "list" for p in self.vertex["props"]):
            raise ValueError("PLY vertex element with list properties is not supported")
        # elements before the vertices (rare) must be skipped
        self.before = elements[:names.index("vertex")]

    def _fields(self, cols: dict):
        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            return None
        xyz = np.column_stack([cols["x"], cols["y"], cols["z"]]).astype(np.float64)
        r, g, b = pick("red", "r", "diffuse_red"), pick("green", "g", "diffuse_green"), pick("blue", "b", "diffuse_blue")
        rgb = _colour(np.column_stack([r, g, b])) if r is not None and g is not None and b is not None else None
        it = pick("intensity", "scalar_intensity", "scalar_Intensity", "reflectance")
        inten = None
        if it is not None:
            it = np.asarray(it, np.float64)
            span = max(float(np.nanmax(it)) - float(np.nanmin(it)), 1e-9)
            inten = ((it - np.nanmin(it)) / span) if np.nanmax(it) > 1.0 else it
        nx, ny, nz = pick("nx", "normal_x"), pick("ny", "normal_y"), pick("nz", "normal_z")
        nrm = np.column_stack([nx, ny, nz]) if nx is not None and ny is not None and nz is not None else None
        return xyz, rgb, inten, nrm

    def _chunks(self, chunk_size):
        props = self.vertex["props"]
        count = self.vertex["count"]
        if self.fmt == "ascii":
            import pandas as pd
            skip = sum(e["count"] for e in self.before)
            names = [p[0] for p in props]
            with open(self.path, "rb") as f:
                f.seek(self.data_offset)
                for _ in range(skip):
                    f.readline()
                remaining = count
                reader = pd.read_csv(f, sep=r"\s+", header=None, names=names, usecols=range(len(names)),
                                     chunksize=chunk_size, nrows=count, engine="c")
                for df in reader:
                    remaining -= len(df)
                    yield self._fields({k: df[k].to_numpy() for k in names})
            return
        if self.before:
            raise ValueError("binary PLY with elements before the vertices is not supported")
        endian = "<" if self.fmt == "binary_little_endian" else ">"
        dt = np.dtype([(n, endian + PLY_TYPES[t]) for n, t in props])
        mm = np.memmap(self.path, dtype=dt, mode="r", offset=self.data_offset, shape=(count,))
        for i in range(0, count, chunk_size):
            blk = np.asarray(mm[i:i + chunk_size])
            yield self._fields({n: blk[n] for n in dt.names})


# --------------------------------------------------------------------------- ASCII
class AsciiReader(_Base):
    """XYZ / TXT / CSV / PTS.  Column layout is inferred from the first data row."""

    def __init__(self, path, scan_id_offset=0):
        super().__init__(path, scan_id_offset)
        ext = Path(path).suffix.lower()
        self.format = ext.lstrip(".") or "xyz"
        self.skip = 0
        with open(self.path, "r", errors="replace") as f:
            first = f.readline()
            tok = first.replace(",", " ").split()
            if ext == ".pts" and len(tok) == 1:
                self.skip = 1
                first = f.readline()
            else:
                # header row of names (e.g. "X Y Z R G B" / "//X,Y,Z")
                try:
                    [float(t) for t in tok]
                except ValueError:
                    self.skip = 1
                    first = f.readline()
        tok = first.replace(",", " ").split()
        self.sep = "," if "," in first else r"\s+"
        self.ncol = len(tok)
        if self.ncol < 3:
            raise ValueError(f"{path}: fewer than 3 columns in data rows")
        vals = [float(t) for t in tok]
        self.layout = self._layout(vals, ext)

    @staticmethod
    def _layout(v, ext):
        n = len(v)
        if n == 3:
            return {"xyz": (0, 1, 2)}
        if n == 4:
            return {"xyz": (0, 1, 2), "i": 3}
        if n == 6:
            # x y z r g b  vs  x y z nx ny nz
            if all(float(x).is_integer() and 0 <= x <= 255 for x in v[3:6]):
                return {"xyz": (0, 1, 2), "rgb": (3, 4, 5)}
            return {"xyz": (0, 1, 2), "nrm": (3, 4, 5)}
        if n >= 7:
            if ext == ".pts" or not all(float(x).is_integer() for x in v[3:6]):
                return {"xyz": (0, 1, 2), "i": 3, "rgb": (4, 5, 6)}
            return {"xyz": (0, 1, 2), "rgb": (3, 4, 5), "i": 6}
        return {"xyz": (0, 1, 2)}

    def _chunks(self, chunk_size):
        import pandas as pd
        L = self.layout
        reader = pd.read_csv(self.path, sep=self.sep, header=None, skiprows=self.skip, usecols=range(self.ncol),
                             chunksize=chunk_size, engine="c" if self.sep == "," else "c", comment="#")
        for df in reader:
            a = df.to_numpy(dtype=np.float64, na_value=np.nan)
            xyz = a[:, list(L["xyz"])]
            rgb = _colour(a[:, list(L["rgb"])]) if "rgb" in L else None
            inten = None
            if "i" in L:
                it = a[:, L["i"]]
                inten = (it + 2048.0) / 4095.0 if self.format == "pts" else np.clip(it / max(np.nanmax(it), 1.0), 0, 1) \
                    if np.nanmax(it) > 1 else it
            nrm = a[:, list(L["nrm"])] if "nrm" in L else None
            yield xyz, rgb, inten, nrm


# --------------------------------------------------------------------------- OBJ
class ObjReader(_Base):
    format = "obj"

    def _chunks(self, chunk_size):
        buf = []
        with open(self.path, "r", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    buf.append(line[2:])
                    if len(buf) >= chunk_size:
                        yield self._parse(buf)
                        buf = []
        if buf:
            yield self._parse(buf)

    @staticmethod
    def _parse(lines):
        rows = [ln.split() for ln in lines]
        ncol = min(len(r) for r in rows)
        a = np.array([r[:ncol] for r in rows], dtype=np.float64)
        rgb = _colour(a[:, 3:6]) if ncol >= 6 else None
        return a[:, :3], rgb, None, None
