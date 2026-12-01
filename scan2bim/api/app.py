"""FastAPI application: projects, resumable uploads, jobs, results, viewer data, corrections, Revit exchange."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from ..config import API_TOKEN, DATA_DIR, JOBS_DIR, SUPPORTED_EXTENSIONS, UPLOAD_DIR, ReconstructionConfig
from ..pipeline import STAGES
from .db import CorrectionRow, JobRow, Project, SessionLocal, Upload, init_db
from .runner import get_runner

MAX_CHUNK = 256 * 1024 * 1024
RESULT_FILES = {
    "ifc": ("model.ifc", "application/x-step"),
    "model": ("model.json", "application/json"),
    "validation": ("validation_report.json", "application/json"),
    "report": ("report.html", "text/html"),
    "report_json": ("report.json", "application/json"),
    "revit_package": ("revit_package.zip", "application/zip"),
    "revit_json": ("revit/model.revit.json", "application/json"),
    "ifc_validation": ("ifc_validation.json", "application/json"),
    "metadata": ("source_metadata.json", "application/json"),
    "log": ("job.log", "text/plain"),
}

app = FastAPI(title="Scan2BIM API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["Upload-Offset", "Content-Length"])
runner = get_runner()
_lock = threading.Lock()


def auth(authorization: str | None = Header(default=None), token: str | None = Query(default=None)):
    if not API_TOKEN:
        return
    supplied = (authorization or "").removeprefix("Bearer ").strip() or token
    if supplied != API_TOKEN:
        raise HTTPException(401, "invalid or missing API token")


def db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


# ------------------------------------------------------------------ helpers
def job_state(row: JobRow) -> dict:
    p = Path(row.dir) / "state.json"
    if not p.exists():
        return {"status": row.status, "stages": {s: {"status": "pending"} for s in STAGES}}
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:  # being replaced atomically; retry once
        time.sleep(0.05)
        return json.loads(p.read_text())


def sync_status(s, row: JobRow) -> dict:
    st = job_state(row)
    status = st.get("status", row.status)
    alive = runner.alive(row.pid, row.celery_id)
    if alive:
        # a (re)started process may not have rewritten state.json yet: the previous run's
        # "completed" must not be reported while new outputs are being produced
        status = "running"
    elif status == "running":
        status = "interrupted"
    if status != row.status:
        row.status = status
        row.error = st.get("error")
        row.updated = time.time()
        s.commit()
    return st


def job_summary(s, row: JobRow, full: bool = False) -> dict:
    st = sync_status(s, row)
    stages = st.get("stages", {})
    current = next((k for k in STAGES if stages.get(k, {}).get("status") == "running"), None)
    done = sum(1 for k in STAGES if stages.get(k, {}).get("status") == "done")
    prog = (done + (stages.get(current, {}).get("progress", 0) if current else 0)) / len(STAGES)
    out = {"id": row.id, "project_id": row.project_id, "status": row.status, "created": row.created,
           "updated": row.updated, "error": row.error, "current_stage": current, "progress": prog,
           "message": stages.get(current, {}).get("message") if current else None,
           "stages": {k: {kk: vv for kk, vv in v.items() if kk in ("status", "progress", "message", "seconds", "error")}
                      for k, v in stages.items()},
           "config": row.config, "upload_ids": row.upload_ids,
           "results": {k: (Path(row.dir) / f).exists() for k, (f, _) in RESULT_FILES.items()}}
    if full:
        out["stage_results"] = {k: v.get("result") for k, v in stages.items() if v.get("result") is not None}
        out["log"] = st.get("log", [])[-80:]
    return out


def get_job(s, job_id) -> JobRow:
    row = s.get(JobRow, job_id)
    if row is None:
        raise HTTPException(404, "job not found")
    return row


def dir_size(p: Path) -> int:
    total = 0
    for root, _, files in os.walk(p, followlinks=False):
        for f in files:
            try:
                fp = os.path.join(root, f)
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


@app.on_event("startup")
def startup():
    init_db()
    # checkpoint recovery: jobs that were running when the service stopped are resumed
    s = SessionLocal()
    try:
        for row in s.query(JobRow).filter(JobRow.status.in_(["running", "queued"])).all():
            if not runner.alive(row.pid, row.celery_id):
                st = job_state(row)
                if st.get("status") in ("completed", "failed", "cancelled"):
                    row.status = st["status"]
                else:
                    info = runner.start(Path(row.dir), None, None)
                    row.pid, row.celery_id = info.get("pid"), info.get("celery_id")
                    row.status = "running"
        s.commit()
    finally:
        s.close()


# ------------------------------------------------------------------ dashboard / projects
class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    config: dict = {}


@app.get("/api/models")
def models():
    """Model registry: learned and algorithmic models per task, with installation status."""
    from ..segmentation.registry import status
    return status()


@app.get("/api/health")
def health():
    import psutil
    info = {"ok": True, "time": time.time(), "runner": type(runner).__name__,
            "memory_available_gb": round(psutil.virtual_memory().available / 1e9, 2)}
    from ..segmentation.ptv3_runner import available
    ok, why = available("s3dis")
    info["semantic_model"] = {"available": ok, "detail": why}
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["gpu"] = None
    return info


@app.get("/api/dashboard", dependencies=[Depends(auth)])
def dashboard(s=Depends(db)):
    projects = s.query(Project).order_by(Project.created.desc()).all()
    jobs = s.query(JobRow).order_by(JobRow.created.desc()).limit(20).all()
    js = [job_summary(s, j) for j in jobs]
    usage = shutil.disk_usage(DATA_DIR)
    return {"projects": [{"id": p.id, "name": p.name, "created": p.created,
                          "jobs": s.query(JobRow).filter_by(project_id=p.id).count(),
                          "uploads": s.query(Upload).filter_by(project_id=p.id).count()} for p in projects],
            "recent_jobs": js,
            "storage": {"data_bytes": dir_size(DATA_DIR), "disk_free_bytes": usage.free, "disk_total_bytes": usage.total},
            "counts": {"completed": sum(j["status"] == "completed" for j in js),
                       "running": sum(j["status"] == "running" for j in js),
                       "failed": sum(j["status"] == "failed" for j in js)}}


@app.post("/api/projects", dependencies=[Depends(auth)])
def create_project(p: ProjectIn, s=Depends(db)):
    if p.config:
        ReconstructionConfig.from_dict(p.config)
    row = Project(name=p.name, description=p.description, config=p.config)
    s.add(row)
    s.commit()
    return {"id": row.id, "name": row.name}


@app.get("/api/projects", dependencies=[Depends(auth)])
def list_projects(s=Depends(db)):
    return [{"id": p.id, "name": p.name, "description": p.description, "created": p.created, "config": p.config}
            for p in s.query(Project).order_by(Project.created.desc())]


@app.get("/api/projects/{pid}", dependencies=[Depends(auth)])
def get_project(pid: str, s=Depends(db)):
    p = s.get(Project, pid)
    if p is None:
        raise HTTPException(404, "project not found")
    ups = s.query(Upload).filter_by(project_id=pid).order_by(Upload.created.desc()).all()
    jobs = s.query(JobRow).filter_by(project_id=pid).order_by(JobRow.created.desc()).all()
    return {"id": p.id, "name": p.name, "description": p.description, "config": p.config, "created": p.created,
            "uploads": [upload_out(u) for u in ups], "jobs": [job_summary(s, j) for j in jobs]}


@app.put("/api/projects/{pid}/config", dependencies=[Depends(auth)])
def set_project_config(pid: str, cfg: dict, s=Depends(db)):
    p = s.get(Project, pid)
    if p is None:
        raise HTTPException(404, "project not found")
    try:
        p.config = ReconstructionConfig.from_dict(cfg).to_dict()
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    s.commit()
    return p.config


@app.get("/api/config/defaults")
def config_defaults():
    from ..config import LOD_CATEGORIES
    return {"defaults": ReconstructionConfig().to_dict(),
            "lod_categories": {k: sorted(v) for k, v in LOD_CATEGORIES.items()}}


# ------------------------------------------------------------------ resumable uploads
class UploadIn(BaseModel):
    project_id: str
    filename: str
    size: int = Field(gt=0)
    sha256: str | None = None


def upload_out(u: Upload) -> dict:
    return {"id": u.id, "project_id": u.project_id, "filename": u.filename, "size": u.size, "offset": u.received,
            "status": u.status, "sha256": u.sha256_verified, "error": u.error, "metadata": u.meta,
            "created": u.created}


@app.post("/api/uploads", dependencies=[Depends(auth)])
def create_upload(u: UploadIn, s=Depends(db)):
    if s.get(Project, u.project_id) is None:
        raise HTTPException(404, "project not found")
    ext = Path(u.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"unsupported format {ext}; expected one of {sorted(SUPPORTED_EXTENSIONS)}")
    free = shutil.disk_usage(UPLOAD_DIR).free
    if u.size * 2.2 > free:
        raise HTTPException(507, f"insufficient storage: need ~{u.size*2.2/1e9:.1f} GB, {free/1e9:.1f} GB free")
    # resume an identical unfinished upload instead of starting over
    existing = s.query(Upload).filter_by(project_id=u.project_id, filename=u.filename, size=u.size,
                                         status="uploading").first()
    if existing is not None:
        return {**upload_out(existing), "chunk_size": 64 * 1024 * 1024, "resumed": True}
    row = Upload(project_id=u.project_id, filename=u.filename, size=u.size, sha256=u.sha256, path="")
    s.add(row)
    s.flush()
    d = UPLOAD_DIR / row.id
    d.mkdir(parents=True, exist_ok=True)
    row.path = str(d / f"source{ext}")
    Path(row.path + ".part").touch()
    s.commit()
    return {**upload_out(row), "chunk_size": 64 * 1024 * 1024, "resumed": False}


@app.get("/api/uploads/{uid}", dependencies=[Depends(auth)])
def upload_status(uid: str, s=Depends(db)):
    u = s.get(Upload, uid)
    if u is None:
        raise HTTPException(404, "upload not found")
    part = Path(u.path + ".part")
    if u.status == "uploading" and part.exists() and part.stat().st_size != u.received:
        u.received = part.stat().st_size  # disk is the source of truth after a crash
        s.commit()
    return upload_out(u)


@app.put("/api/uploads/{uid}", dependencies=[Depends(auth)])
async def upload_chunk(uid: str, request: Request, offset: int = Query(..., ge=0)):
    s = SessionLocal()
    try:
        u = s.get(Upload, uid)
        if u is None:
            raise HTTPException(404, "upload not found")
        if u.status != "uploading":
            raise HTTPException(409, f"upload is {u.status}")
        part = Path(u.path + ".part")
        current = part.stat().st_size
        if offset != current:
            # drain the body first: replying before the upload is consumed resets the connection,
            # which a reverse proxy reports as a 500 instead of this 409
            async for _ in request.stream():
                pass
            return JSONResponse({"error": "offset mismatch", "offset": current}, status_code=409,
                                headers={"Upload-Offset": str(current)})
        written = 0
        with open(part, "ab") as f:
            async for chunk in request.stream():
                written += len(chunk)
                if written > MAX_CHUNK or current + written > u.size:
                    f.truncate(current)
                    raise HTTPException(413, "chunk too large or exceeds declared size")
                f.write(chunk)
        u.received = current + written
        u.updated = time.time()
        s.commit()
        return JSONResponse({"offset": u.received, "size": u.size}, headers={"Upload-Offset": str(u.received)})
    finally:
        s.close()


def _verify_upload(uid: str):
    from ..ingest.readers import validate_file

    s = SessionLocal()
    try:
        u = s.get(Upload, uid)
        part = Path(u.path + ".part")
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for b in iter(lambda: f.read(16 * 1024 * 1024), b""):
                h.update(b)
        digest = h.hexdigest()
        if u.sha256 and u.sha256.lower() != digest:
            u.status, u.error = "failed", f"sha256 mismatch: declared {u.sha256}, received {digest}"
            s.commit()
            return
        os.replace(part, u.path)
        v = validate_file(u.path)
        u.sha256_verified = digest
        u.meta = v.get("metadata", {})
        u.status = "ready" if v["ok"] else "failed"
        u.error = None if v["ok"] else "; ".join(v["errors"])
        s.commit()
    except Exception as exc:
        u.status, u.error = "failed", f"{type(exc).__name__}: {exc}"
        s.commit()
    finally:
        s.close()


@app.post("/api/uploads/{uid}/complete", dependencies=[Depends(auth)])
def complete_upload(uid: str, s=Depends(db)):
    u = s.get(Upload, uid)
    if u is None:
        raise HTTPException(404, "upload not found")
    if u.status in ("ready", "verifying"):
        return upload_out(u)
    part = Path(u.path + ".part")
    if not part.exists() or part.stat().st_size != u.size:
        raise HTTPException(409, f"incomplete: {part.stat().st_size if part.exists() else 0} of {u.size} bytes")
    u.status = "verifying"
    s.commit()
    threading.Thread(target=_verify_upload, args=(uid,), daemon=True).start()
    return upload_out(u)


@app.delete("/api/uploads/{uid}", dependencies=[Depends(auth)])
def delete_upload(uid: str, s=Depends(db)):
    u = s.get(Upload, uid)
    if u is None:
        raise HTTPException(404, "upload not found")
    shutil.rmtree(Path(u.path).parent, ignore_errors=True)
    s.delete(u)
    s.commit()
    return {"deleted": uid}


# ------------------------------------------------------------------ jobs
class JobIn(BaseModel):
    upload_ids: list[str]
    config: dict = {}


@app.post("/api/projects/{pid}/jobs", dependencies=[Depends(auth)])
def create_job(pid: str, j: JobIn, s=Depends(db)):
    p = s.get(Project, pid)
    if p is None:
        raise HTTPException(404, "project not found")
    ups = [s.get(Upload, i) for i in j.upload_ids]
    if not ups or any(u is None or u.project_id != pid for u in ups):
        raise HTTPException(422, "upload_ids must reference uploads of this project")
    not_ready = [u.filename for u in ups if u.status != "ready"]
    if not_ready:
        raise HTTPException(409, f"uploads not verified yet: {not_ready}")
    try:
        cfg = ReconstructionConfig.from_dict({**(p.config or {}), **j.config, "project_name": p.name}).to_dict()
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    row = JobRow(project_id=pid, upload_ids=j.upload_ids, config=cfg, dir="")
    s.add(row)
    s.flush()
    row.dir = str(JOBS_DIR / row.id)
    Path(row.dir).mkdir(parents=True, exist_ok=True)
    try:
        info = runner.start(Path(row.dir), [u.path for u in ups], cfg)
    except Exception as exc:  # e.g. broker unreachable: do not record a job that never started
        s.rollback()
        raise HTTPException(503, f"job queue unavailable: {type(exc).__name__}: {exc}")
    row.pid, row.celery_id, row.status = info.get("pid"), info.get("celery_id"), "running"
    s.commit()
    return job_summary(s, row)


@app.get("/api/jobs", dependencies=[Depends(auth)])
def list_jobs(status: str | None = None, s=Depends(db)):
    q = s.query(JobRow).order_by(JobRow.created.desc())
    rows = q.all()
    out = [job_summary(s, r) for r in rows]
    return [o for o in out if status is None or o["status"] == status]


@app.get("/api/jobs/{jid}", dependencies=[Depends(auth)])
def get_job_ep(jid: str, s=Depends(db)):
    return job_summary(s, get_job(s, jid), full=True)


@app.post("/api/jobs/{jid}/cancel", dependencies=[Depends(auth)])
def cancel_job(jid: str, s=Depends(db)):
    row = get_job(s, jid)
    stopped = runner.cancel(row.pid, row.celery_id)
    st_path = Path(row.dir) / "state.json"
    if st_path.exists():
        st = json.loads(st_path.read_text())
        if st.get("status") == "running":
            st["status"] = "cancelled"
            for v in st["stages"].values():
                if v.get("status") == "running":
                    v["status"] = "cancelled"
            st_path.write_text(json.dumps(st))
    row.status = "cancelled"
    s.commit()
    return {"cancelled": jid, "signalled": stopped}


class RerunIn(BaseModel):
    stages: list[str] = []
    regions: list[str] = []


@app.post("/api/jobs/{jid}/resume", dependencies=[Depends(auth)])
def resume_job(jid: str, body: RerunIn | None = None, s=Depends(db)):
    row = get_job(s, jid)
    if runner.alive(row.pid, row.celery_id):
        raise HTTPException(409, "job is still running")
    body = body or RerunIn()
    redo = list(body.stages)
    bad = [x for x in redo if x not in STAGES]
    if bad:
        raise HTTPException(422, f"unknown stages {bad}")
    if body.regions:
        # re-run reconstruction for selected regions only; approved corrections are re-applied
        for rid in body.regions:
            (Path(row.dir) / "regions" / f"{rid}.json").unlink(missing_ok=True)
        redo = sorted(set(redo) | set(STAGES[STAGES.index("reconstruction"):]), key=STAGES.index)
    elif redo:
        first = min(STAGES.index(x) for x in redo)
        redo = STAGES[first:]
    info = runner.start(Path(row.dir), None, None, redo=redo)
    row.pid, row.celery_id, row.status, row.error = info.get("pid"), info.get("celery_id"), "running", None
    s.commit()
    return job_summary(s, row)


@app.get("/api/jobs/{jid}/files/{kind}", dependencies=[Depends(auth)])
def job_file(jid: str, kind: str, s=Depends(db)):
    row = get_job(s, jid)
    if kind not in RESULT_FILES:
        raise HTTPException(404, f"unknown result {kind}")
    name, mime = RESULT_FILES[kind]
    p = Path(row.dir) / name
    if not p.exists():
        raise HTTPException(404, f"{kind} not produced (job status {row.status})")
    stem = (s.get(Project, row.project_id).name or "scan2bim").replace(" ", "_")
    return FileResponse(p, media_type=mime, filename=f"{stem}_{Path(name).name}")


# ------------------------------------------------------------------ viewer data
@app.get("/api/jobs/{jid}/viewer/meta", dependencies=[Depends(auth)])
def viewer_meta(jid: str, s=Depends(db)):
    p = Path(get_job(s, jid).dir) / "viewer" / "viewer.json"
    if not p.exists():
        raise HTTPException(404, "viewer assets not built yet")
    meta = json.loads(p.read_text())
    reg = Path(get_job(s, jid).dir) / "regions.json"
    meta["regions"] = json.loads(reg.read_text()) if reg.exists() else []
    return meta


@app.get("/api/jobs/{jid}/viewer/points", dependencies=[Depends(auth)])
def viewer_points(jid: str, s=Depends(db)):
    p = Path(get_job(s, jid).dir) / "viewer" / "points_overview.bin"
    if not p.exists():
        raise HTTPException(404, "viewer assets not built yet")
    return FileResponse(p, media_type="application/octet-stream")


@app.get("/api/jobs/{jid}/viewer/elements", dependencies=[Depends(auth)])
def viewer_elements(jid: str, binary: bool = False, s=Depends(db)):
    d = Path(get_job(s, jid).dir) / "viewer"
    p = d / ("elements.bin" if binary else "elements.json")
    if not p.exists():
        raise HTTPException(404, "viewer assets not built yet")
    return FileResponse(p, media_type="application/octet-stream" if binary else "application/json")


@app.get("/api/jobs/{jid}/viewer/region", dependencies=[Depends(auth)])
def viewer_region(jid: str, x0: float, y0: float, x1: float, y1: float, voxel: float = 0.02,
                  max_points: int = 2_500_000, s=Depends(db)):
    from ..store.pointstore import PointStore
    from ..viewer_assets import region_points

    row = get_job(s, jid)
    if voxel not in (0.01, 0.02, 0.05, 0.10):
        raise HTTPException(422, "voxel must be one of 0.01, 0.02, 0.05, 0.1")
    if (x1 - x0) * (y1 - y0) > 4000:
        raise HTTPException(422, "region too large for detail view (max 4000 m²)")
    store = PointStore(Path(row.dir) / "store")
    data = region_points(store, [x0, y0], [x1, y1], max_points=min(max_points, 5_000_000), voxel=voxel)
    return Response(data, media_type="application/octet-stream")


# ------------------------------------------------------------------ model & corrections
@app.get("/api/jobs/{jid}/model", dependencies=[Depends(auth)])
def get_model(jid: str, s=Depends(db)):
    p = Path(get_job(s, jid).dir) / "model.json"
    if not p.exists():
        raise HTTPException(404, "model not assembled yet")
    return FileResponse(p, media_type="application/json")


@app.get("/api/jobs/{jid}/elements/{eid}", dependencies=[Depends(auth)])
def get_element(jid: str, eid: str, s=Depends(db)):
    from ..bim.model import BuildingModel

    m = BuildingModel.load(Path(get_job(s, jid).dir) / "model.json")
    el = m.get(eid)
    if el is None:
        raise HTTPException(404, "element not found")
    return el.to_dict()


@app.get("/api/jobs/{jid}/corrections", dependencies=[Depends(auth)])
def list_corrections(jid: str, s=Depends(db)):
    from ..corrections import load_ops
    return load_ops(Path(get_job(s, jid).dir) / "corrections.json")


@app.post("/api/jobs/{jid}/corrections", dependencies=[Depends(auth)])
def add_correction(jid: str, op: dict, reexport: bool = True, s=Depends(db)):
    from ..bim.model import BuildingModel
    from ..corrections import record

    row = get_job(s, jid)
    if runner.alive(row.pid, row.celery_id):
        raise HTTPException(409, "job is running; wait until it finishes before correcting")
    mp = Path(row.dir) / "model.json"
    if not mp.exists():
        raise HTTPException(404, "model not assembled yet")
    with _lock:
        model = BuildingModel.load(mp)
        try:
            rec = record(Path(row.dir), op, model)
        except PermissionError as exc:
            raise HTTPException(423, str(exc))
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, str(exc))
        model.save(mp)
    s.add(CorrectionRow(id=rec["id"], job_id=jid, op=rec["op"], element_id=rec.get("element_id") or rec.get("result_id"),
                        payload=rec))
    s.commit()
    if reexport:
        redo = ["ifc_export", "revit_export", "viewer_assets", "report"]
        info = runner.start(Path(row.dir), None, None, redo=redo)
        row.pid, row.celery_id, row.status = info.get("pid"), info.get("celery_id"), "running"
        s.commit()
    return {"correction": rec, "reexport_started": reexport}


# ------------------------------------------------------------------ Revit exchange
@app.get("/api/revit/jobs", dependencies=[Depends(auth)])
def revit_jobs(s=Depends(db)):
    out = []
    for r in s.query(JobRow).order_by(JobRow.created.desc()).all():
        summ = job_summary(s, r)
        if summ["results"].get("revit_json"):
            p = s.get(Project, r.project_id)
            man = Path(r.dir) / "revit" / "manifest.json"
            out.append({"job_id": r.id, "project": p.name if p else "", "status": summ["status"],
                        "created": r.created, "manifest": json.loads(man.read_text()) if man.exists() else {}})
    return out


@app.get("/api/jobs/{jid}/revit/model", dependencies=[Depends(auth)])
def revit_model(jid: str, s=Depends(db)):
    p = Path(get_job(s, jid).dir) / "revit" / "model.revit.json"
    if not p.exists():
        raise HTTPException(404, "Revit exchange package not produced")
    return FileResponse(p, media_type="application/json")


@app.post("/api/jobs/{jid}/revit/report", dependencies=[Depends(auth)])
def revit_report(jid: str, report: dict, s=Depends(db)):
    row = get_job(s, jid)
    p = Path(row.dir) / "revit_import_reports.jsonl"
    with open(p, "a") as f:
        f.write(json.dumps({"received": time.time(), **report}) + "\n")
    return {"stored": True}


@app.get("/api/jobs/{jid}/revit/reports", dependencies=[Depends(auth)])
def revit_reports(jid: str, s=Depends(db)):
    p = Path(get_job(s, jid).dir) / "revit_import_reports.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
