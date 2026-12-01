"""End-to-end API flow against a running server (used by tests and for large-file stress runs).

usage: python tests/api_client_flow.py http://127.0.0.1:8800 path/to/scan.e57 [--interrupt-at 0.3] [--chunk-mb 64]
Uploads in chunks, simulates a dropped connection at the given fraction, resumes
from the server-reported offset, verifies, runs the job to completion and checks
that every result file is downloadable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("file")
    ap.add_argument("--interrupt-at", type=float, default=0.3)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--config", default='{"target_lod": 300}')
    ap.add_argument("--timeout-min", type=float, default=120)
    a = ap.parse_args(argv)
    c = httpx.Client(base_url=a.base, timeout=600)
    path = Path(a.file)
    size = path.stat().st_size
    t0 = time.time()
    proj = c.post("/api/projects", json={"name": f"API flow {path.name}"}).raise_for_status().json()
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            sha.update(b)
    up = c.post("/api/uploads", json={"project_id": proj["id"], "filename": path.name, "size": size,
                                      "sha256": sha.hexdigest()}).raise_for_status().json()
    chunk = a.chunk_mb << 20
    offset, interrupted = up["offset"], False
    with open(path, "rb") as f:
        while offset < size:
            f.seek(offset)
            data = f.read(chunk)
            if not interrupted and offset / size >= a.interrupt_at:
                # simulate a dropped connection: send half a chunk, then "lose" the client
                interrupted = True
                half = data[: len(data) // 2]
                c.put(f"/api/uploads/{up['id']}", params={"offset": offset}, content=half).raise_for_status()
                c.close()
                c = httpx.Client(base_url=a.base, timeout=600)
                # a stale client retrying the old offset must be rejected with the true offset
                r = c.put(f"/api/uploads/{up['id']}", params={"offset": offset}, content=data)
                assert r.status_code == 409, r.text
                offset = r.json()["offset"]
                print(f"interrupted at {offset/size:.0%}; server offset {offset:,} -> resuming", flush=True)
                continue
            r = c.put(f"/api/uploads/{up['id']}", params={"offset": offset}, content=data).raise_for_status()
            offset = r.json()["offset"]
    print(f"uploaded {size/1e9:.2f} GB in {time.time()-t0:.0f}s", flush=True)
    st = c.post(f"/api/uploads/{up['id']}/complete").raise_for_status().json()
    while st["status"] == "verifying":
        time.sleep(2)
        st = c.get(f"/api/uploads/{up['id']}").raise_for_status().json()
    assert st["status"] == "ready", st
    print(f"verified sha256 {st['sha256'][:16]}…, {st['metadata'].get('point_count'):,} points", flush=True)
    job = c.post(f"/api/projects/{proj['id']}/jobs", json={"upload_ids": [up["id"]],
                                                           "config": json.loads(a.config)}).raise_for_status().json()
    last = None
    deadline = time.time() + a.timeout_min * 60
    while True:
        j = c.get(f"/api/jobs/{job['id']}").raise_for_status().json()
        line = f"{j['status']} {j['current_stage']} {j['progress']*100:.0f}% {j['message']}"
        if line != last:
            print(time.strftime("%H:%M:%S"), line, flush=True)
            last = line
        if j["status"] not in ("running", "queued"):
            break
        if time.time() > deadline:
            raise TimeoutError("job did not finish in time")
        time.sleep(3)
    assert j["status"] == "completed", j.get("error")
    for kind in ("ifc", "model", "validation", "report", "revit_package", "revit_json"):
        r = c.get(f"/api/jobs/{job['id']}/files/{kind}")
        assert r.status_code == 200 and len(r.content) > 0, (kind, r.status_code)
    rj = c.get("/api/revit/jobs").raise_for_status().json()
    assert any(x["job_id"] == job["id"] for x in rj)
    print(json.dumps({"job": job["id"], "seconds": round(time.time() - t0), "elements": j["stage_results"]["assembly"],
                      "validation": j["stage_results"]["validation"]["overall"],
                      "ifc": {k: j["stage_results"]["ifc_export"][k] for k in ("products", "valid", "schema_errors")}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
