"""PLY / XYZ / PTS / OBJ readers: every point and colour survives, read in bounded chunks."""
import numpy as np
import pytest

from scan2bim.ingest.readers import open_reader, validate_file


@pytest.fixture(scope="module")
def cloud(synthetic_cloud):
    xyz, rgb, _ = synthetic_cloud
    # a manageable subset with exact values to compare against
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xyz), 20000, replace=False)
    return np.round(xyz[idx], 4), rgb[idx]


def _write_ply_binary(p, xyz, rgb):
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a = np.empty(len(xyz), dt)
    a["x"], a["y"], a["z"] = xyz.T
    a["red"], a["green"], a["blue"] = rgb.T
    with open(p, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\nproperty double x\n"
                f"property double y\nproperty double z\nproperty uchar red\nproperty uchar green\n"
                f"property uchar blue\nend_header\n".encode())
        f.write(a.tobytes())


def _write_ply_ascii(p, xyz, rgb):
    with open(p, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"element face 0\nproperty list uchar int vertex_indices\nend_header\n")
        np.savetxt(f, np.column_stack((xyz, rgb)), fmt="%.4f %.4f %.4f %d %d %d")


def _write_xyz(p, xyz, rgb):
    np.savetxt(p, np.column_stack((xyz, rgb)), fmt="%.4f %.4f %.4f %d %d %d")


def _write_pts(p, xyz, rgb):
    inten = np.full(len(xyz), 100)
    with open(p, "w") as f:
        f.write(f"{len(xyz)}\n")
        np.savetxt(f, np.column_stack((xyz, inten, rgb)), fmt="%.4f %.4f %.4f %d %d %d %d")


def _write_obj(p, xyz, rgb):
    with open(p, "w") as f:
        f.write("# scan vertices\n")
        np.savetxt(f, np.column_stack((xyz, rgb / 255.0)), fmt="v %.4f %.4f %.4f %.6f %.6f %.6f")
        f.write("f 1 2 3\n")


@pytest.mark.parametrize("ext,writer", [(".ply", _write_ply_binary), ("_a.ply", _write_ply_ascii),
                                        (".xyz", _write_xyz), (".pts", _write_pts), (".obj", _write_obj)])
def test_generic_reader_roundtrip(tmp_path, cloud, ext, writer):
    xyz, rgb = cloud
    p = tmp_path / f"scan{ext}"
    writer(p, xyz, rgb)
    v = validate_file(p)
    assert v["ok"], v["errors"]
    r = open_reader(p)
    m = r.metadata()
    assert m.point_count == len(xyz)
    assert np.allclose(m.bounds_min, xyz.min(axis=0), atol=1e-3)
    chunks = list(r.iter_scan(0, chunk_size=3000))   # bounded chunks
    assert len(chunks) >= len(xyz) // 3000
    got = np.vstack([c.xyz for c in chunks])
    col = np.vstack([c.rgb for c in chunks])
    assert len(got) == len(xyz)
    assert np.abs(got - xyz).max() < 2e-4
    assert np.abs(col.astype(int) - rgb.astype(int)).max() <= 1


def test_rcp_is_reported_not_faked(tmp_path):
    p = tmp_path / "project.rcp"
    p.write_bytes(b"\x00" * 16)
    v = validate_file(p)
    assert not v["ok"] and "E57" in v["errors"][0]


def test_ply_store_build(tmp_path, cloud):
    """A PLY goes through the out-of-core store like E57 / LAS."""
    from scan2bim.store.pointstore import build_store
    xyz, rgb = cloud
    p = tmp_path / "scan.ply"
    _write_ply_binary(p, xyz, rgb)
    store = build_store([str(p)], tmp_path / "store", tile_size=8.0)
    assert store.index["points"] == len(xyz)
