"""API tests with an in-process client (uploads, resume semantics, validation errors)."""
import hashlib
import importlib
import os
import time

import pytest


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("apidata")
    os.environ["SCAN2BIM_DATA_DIR"] = str(d)
    import scan2bim.config as cfg
    importlib.reload(cfg)
    import scan2bim.api.db as db
    importlib.reload(db)
    import scan2bim.api.app as app_mod
    importlib.reload(app_mod)
    from fastapi.testclient import TestClient
    with TestClient(app_mod.app) as c:
        yield c


def _upload(client, pid, path, chunk=1 << 20):
    data = path.read_bytes()
    up = client.post("/api/uploads", json={"project_id": pid, "filename": path.name, "size": len(data),
                                           "sha256": hashlib.sha256(data).hexdigest()}).json()
    off = 0
    while off < len(data):
        r = client.put(f"/api/uploads/{up['id']}", params={"offset": off}, content=data[off:off + chunk])
        assert r.status_code == 200, r.text
        off = r.json()["offset"]
    st = client.post(f"/api/uploads/{up['id']}/complete").json()
    for _ in range(100):
        if st["status"] != "verifying":
            break
        time.sleep(0.2)
        st = client.get(f"/api/uploads/{up['id']}").json()
    return up, st


def test_reject_unsupported_format(client):
    pid = client.post("/api/projects", json={"name": "p"}).json()["id"]
    r = client.post("/api/uploads", json={"project_id": pid, "filename": "x.rcp", "size": 10})
    assert r.status_code == 415


def test_resumable_upload_and_offset_conflict(client, synthetic_files):
    pid = client.post("/api/projects", json={"name": "resume"}).json()["id"]
    data = synthetic_files["laz"].read_bytes()
    up = client.post("/api/uploads", json={"project_id": pid, "filename": "b.laz", "size": len(data)}).json()
    r = client.put(f"/api/uploads/{up['id']}", params={"offset": 0}, content=data[:1000])
    assert r.json()["offset"] == 1000
    r = client.put(f"/api/uploads/{up['id']}", params={"offset": 0}, content=data[:1000])
    assert r.status_code == 409 and r.json()["offset"] == 1000
    # same file announced again resumes the unfinished upload
    again = client.post("/api/uploads", json={"project_id": pid, "filename": "b.laz", "size": len(data)}).json()
    assert again["id"] == up["id"] and again["offset"] == 1000 and again["resumed"]
    r = client.post(f"/api/uploads/{up['id']}/complete")
    assert r.status_code == 409  # incomplete
    client.put(f"/api/uploads/{up['id']}", params={"offset": 1000}, content=data[1000:])
    st = client.post(f"/api/uploads/{up['id']}/complete").json()
    for _ in range(100):
        if st["status"] != "verifying":
            break
        time.sleep(0.2)
        st = client.get(f"/api/uploads/{up['id']}").json()
    assert st["status"] == "ready" and st["metadata"]["point_count"] > 1_000_000


def test_checksum_mismatch_fails(client, synthetic_files):
    pid = client.post("/api/projects", json={"name": "sha"}).json()["id"]
    data = synthetic_files["laz"].read_bytes()
    up = client.post("/api/uploads", json={"project_id": pid, "filename": "c.laz", "size": len(data),
                                           "sha256": "0" * 64}).json()
    client.put(f"/api/uploads/{up['id']}", params={"offset": 0}, content=data)
    st = client.post(f"/api/uploads/{up['id']}/complete").json()
    for _ in range(100):
        if st["status"] != "verifying":
            break
        time.sleep(0.2)
        st = client.get(f"/api/uploads/{up['id']}").json()
    assert st["status"] == "failed" and "sha256 mismatch" in st["error"]


def test_job_requires_verified_uploads_and_valid_config(client, synthetic_files):
    pid = client.post("/api/projects", json={"name": "cfg"}).json()["id"]
    up, st = _upload(client, pid, synthetic_files["laz"])
    assert st["status"] == "ready"
    r = client.post(f"/api/projects/{pid}/jobs", json={"upload_ids": [up["id"]], "config": {"target_lod": 250}})
    assert r.status_code == 422
    r = client.post(f"/api/projects/{pid}/jobs", json={"upload_ids": ["nope"]})
    assert r.status_code == 422
    r = client.get("/api/jobs/does-not-exist")
    assert r.status_code == 404
