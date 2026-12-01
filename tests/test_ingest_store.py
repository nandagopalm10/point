import numpy as np
import pytest

from scan2bim.ingest.readers import open_reader, validate_file
from scan2bim.store import pointstore
from scan2bim.store.pointstore import PointStore, StoreBuilder, build_store, voxel_subsample


@pytest.mark.parametrize("fmt", ["las", "laz", "e57"])
def test_reader_streams_all_points_in_chunks(synthetic_files, synthetic_cloud, fmt):
    xyz, rgb, _ = synthetic_cloud
    r = open_reader(synthetic_files[fmt])
    meta = r.metadata()
    assert meta.point_count == len(xyz)
    assert meta.has_color
    n, chunks, lo = 0, 0, np.full(3, np.inf)
    for c in r.iter_scan(0, chunk_size=200_000):
        assert len(c.xyz) <= 200_000
        n += len(c.xyz)
        chunks += 1
        lo = np.minimum(lo, c.xyz.min(axis=0))
        assert c.rgb is not None and c.rgb.dtype == np.uint8
    assert n == len(xyz) and chunks > 1
    tol = 1e-3 if fmt != "e57" else 1e-6
    assert np.allclose(lo, xyz.min(axis=0), atol=tol)  # original coordinates preserved


def test_validate_file_detects_truncation(synthetic_files, tmp_path):
    ok = validate_file(synthetic_files["las"])
    assert ok["ok"], ok["errors"]
    bad = tmp_path / "trunc.las"
    bad.write_bytes(synthetic_files["las"].read_bytes()[:-50_000])
    res = validate_file(bad)
    assert not res["ok"]


def test_voxel_subsample_keeps_real_points():
    rng = np.random.default_rng(0)
    x = rng.random((50_000, 3)) * 2
    rep, inv, counts = voxel_subsample(x, 0.1)
    assert counts.sum() == len(x)
    assert np.all(inv[rep] == np.arange(len(rep)))  # each representative lies in its own voxel


def test_store_preserves_every_point_and_traceability(tmp_path, synthetic_files, synthetic_cloud):
    st = build_store([synthetic_files["laz"]], tmp_path / "s", tile_size=4.0)
    assert st.total_points() == len(synthetic_cloud[0])
    src = np.concatenate([np.asarray(st.read_leaf(l["key"])["src"]) for l in st.leaves])
    assert np.array_equal(np.sort(src), np.arange(len(src)))  # 1:1 trace to source records
    for v in PointStore.LODS:
        assert sum(l["lod_counts"][PointStore.LODS.index(v)] for l in st.leaves) <= st.total_points()


def test_ingest_resumes_after_crash(tmp_path, synthetic_files, synthetic_cloud, monkeypatch):
    """Kill the ingest after the first checkpoint, restart it, and get exactly the same store."""
    monkeypatch.setattr(pointstore, "FLUSH_BYTES", 2_000_000)
    root = tmp_path / "crash"
    b = StoreBuilder(root, tile_size=4.0, chunk_size=100_000)
    calls = {"n": 0}
    orig = b._ingest_chunk

    def boom(chunk):
        calls["n"] += 1
        if calls["n"] == 6:
            raise KeyboardInterrupt("simulated crash")
        orig(chunk)

    b._ingest_chunk = boom
    with pytest.raises(KeyboardInterrupt):
        b.add_sources([synthetic_files["las"]])
    assert (root / "ingest_state.json").exists()
    st = StoreBuilder(root, tile_size=4.0, chunk_size=100_000)
    st.add_sources([synthetic_files["las"]])
    store = st.build()
    assert store.total_points() == len(synthetic_cloud[0])
    src = np.concatenate([np.asarray(store.read_leaf(l["key"])["src"]) for l in store.leaves])
    assert len(np.unique(src)) == len(src)  # no duplicates after recovery
