import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(scope="session")
def synthetic_cloud():
    from synthetic import make_building
    return make_building(step=0.012, noise=0.002, seed=1)


@pytest.fixture(scope="session")
def synthetic_files(tmp_path_factory, synthetic_cloud):
    from synthetic import write_e57, write_las
    xyz, rgb, _ = synthetic_cloud
    d = tmp_path_factory.mktemp("clouds")
    paths = {"las": d / "b.las", "laz": d / "b.laz", "e57": d / "b.e57"}
    write_las(paths["las"], xyz, rgb)
    write_las(paths["laz"], xyz, rgb)
    write_e57(paths["e57"], xyz, rgb)
    return paths


@pytest.fixture(scope="session")
def synthetic_job(tmp_path_factory, synthetic_files):
    """Full pipeline on the synthetic E57 (shared by accuracy / IFC / correction tests)."""
    from scan2bim.pipeline import Job
    d = tmp_path_factory.mktemp("job")
    job = Job(d, [str(synthetic_files["e57"])], {"segmentation_model": "geometric", "project_name": "pytest"})
    state = job.run()
    assert state["status"] == "completed", state.get("error")
    return d
