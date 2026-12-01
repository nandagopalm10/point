"""End-to-end, resumable Scan-to-BIM job pipeline.

Each stage writes its outputs into the job directory and records completion in
``state.json``; a restarted job skips finished stages (and finished regions inside
the reconstruction stage).  Failures are recorded with the traceback and re-raised;
a job is never marked successful when a stage failed.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import psutil

from .config import ReconstructionConfig

STAGES = ["ingest", "features", "scene", "segmentation", "reconstruction", "assembly", "validation",
          "ifc_export", "revit_export", "viewer_assets", "report"]


class JobLocked(RuntimeError):
    pass


class JobCancelled(Exception):
    pass


class Job:
    def __init__(self, job_dir: str | Path, sources: list[str] | None = None, config: dict | None = None,
                 on_progress: Callable[[dict], None] | None = None, should_cancel: Callable[[], bool] | None = None):
        self.dir = Path(job_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {"status": "created", "stages": {s: {"status": "pending"} for s in STAGES},
                          "sources": sources or [], "config": ReconstructionConfig.from_dict(config).to_dict(),
                          "created": time.time(), "log": []}
            self._save()
        if sources:
            self.state["sources"] = sources
        if config:
            self.state["config"] = ReconstructionConfig.from_dict({**self.state["config"], **config}).to_dict()
        self.cfg = ReconstructionConfig.from_dict(self.state["config"])
        self.on_progress = on_progress or (lambda s: None)
        self.should_cancel = should_cancel or (lambda: False)
        self._last_emit = 0.0

    # ----------------------------------------------------------- state
    def _save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, default=str))
        os.replace(tmp, self.state_path)

    def log(self, msg: str):
        entry = {"t": time.time(), "msg": msg, "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
                 "available_gb": round(psutil.virtual_memory().available / 1e9, 2)}
        self.state["log"].append(entry)
        self.state["log"] = self.state["log"][-500:]
        with open(self.dir / "job.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [rss {entry['rss_gb']} GB] {msg}\n")

    def progress(self, stage: str, frac: float, msg: str):
        if self.should_cancel():
            raise JobCancelled()
        st = self.state["stages"][stage]
        st["progress"] = float(min(max(frac, 0), 1))
        st["message"] = msg
        now = time.time()
        if now - self._last_emit > 1.0 or frac >= 1:
            self._last_emit = now
            self._save()
            self.on_progress({"stage": stage, "progress": st["progress"], "message": msg})
        vm = psutil.virtual_memory()
        if vm.available < 1.5e9:
            self.log(f"low memory warning: {vm.available/1e9:.1f} GB available")

    def done(self, stage):
        return self.state["stages"][stage]["status"] == "done"

    @property
    def store_dir(self) -> Path:
        return self.dir / "store"

    # ----------------------------------------------------------- driver
    def _acquire_lock(self):
        """One pipeline process per job directory: a second one (e.g. the API resuming a job
        that is already running from the CLI) refuses to start instead of racing on outputs."""
        import psutil as _ps
        lock = self.dir / ".pipeline.lock"
        for _ in range(2):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return lock
            except FileExistsError:
                try:
                    pid = int(lock.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid and pid != os.getpid() and _ps.pid_exists(pid):
                    raise JobLocked(f"job already running in process {pid}")
                lock.unlink(missing_ok=True)       # stale lock of a dead process
        raise JobLocked("could not acquire the job lock")

    def run(self, stop_after: str | None = None):
        lock = self._acquire_lock()
        try:
            return self._run(stop_after)
        finally:
            lock.unlink(missing_ok=True)

    def _run(self, stop_after: str | None = None):
        self.state["status"] = "running"
        self.state["started"] = time.time()
        self._save()
        try:
            for stage in STAGES:
                if self.done(stage):
                    continue
                st = self.state["stages"][stage]
                st.update({"status": "running", "started": time.time(), "progress": 0.0})
                self._save()
                self.log(f"stage {stage} started")
                t0 = time.time()
                result = getattr(self, f"stage_{stage}")() or {}
                st.update({"status": "done", "finished": time.time(), "seconds": time.time() - t0,
                           "progress": 1.0, "result": result})
                self.log(f"stage {stage} finished in {time.time()-t0:.1f}s")
                self._save()
                self.on_progress({"stage": stage, "progress": 1.0, "message": "done"})
                if stage == stop_after:
                    break
            self.state["status"] = "completed" if all(self.done(s) for s in STAGES) else "partial"
        except JobCancelled:
            self.state["status"] = "cancelled"
            for s in STAGES:
                if self.state["stages"][s]["status"] == "running":
                    self.state["stages"][s]["status"] = "cancelled"
            self.log("job cancelled")
        except Exception as exc:
            tb = traceback.format_exc()
            self.state["status"] = "failed"
            self.state["error"] = f"{type(exc).__name__}: {exc}"
            for s in STAGES:
                if self.state["stages"][s]["status"] == "running":
                    self.state["stages"][s].update({"status": "failed", "error": self.state["error"], "traceback": tb})
            self.log(f"job failed: {exc}\n{tb}")
            self._save()
            raise
        finally:
            self.state["finished"] = time.time()
            self._save()
        return self.state

    # ----------------------------------------------------------- stages
    def stage_ingest(self):
        from .ingest.readers import validate_file
        from .store.pointstore import build_store

        checks = []
        for src in self.state["sources"]:
            v = validate_file(src)
            checks.append({k: v[k] for k in ("path", "ok", "errors")})
            if not v["ok"]:
                raise ValueError(f"input failed integrity check: {src}: {v['errors']}")
        store = build_store(self.state["sources"], self.store_dir, tile_size=self.cfg.tile_size,
                            progress=lambda f, m: self.progress("ingest", f, m))
        idx = store.index
        meta = {"points": idx["points"], "leaves": len(idx["leaves"]), "offset": idx["offset"],
                "bounds_min": idx["bounds_min"], "bounds_max": idx["bounds_max"],
                "lod_points": idx["lod_points"], "integrity": checks,
                "crs_wkt": next((s.get("crs_wkt") for s in idx["sources"] if s.get("crs_wkt")), None),
                "crs_epsg": next((s.get("crs_epsg") for s in idx["sources"] if s.get("crs_epsg")), None),
                "scans": len(idx["scans"]), "has_color": any(s.get("has_color") for s in idx["sources"])}
        (self.dir / "source_metadata.json").write_text(json.dumps({"summary": meta, "sources": idx["sources"]},
                                                                  indent=1, default=str))
        return meta

    def _store(self):
        from .store.pointstore import PointStore
        return PointStore(self.store_dir)

    def stage_features(self):
        from .processing.features import build_dtm, compute_features

        store = self._store()
        if not (store.root / "dtm.npz").exists():
            build_dtm(store, out=store.root / "dtm.npz")
        compute_features(store, self.cfg.analysis_voxel, progress=lambda f, m: self.progress("features", f, m))
        from .processing.features import point_cloud_analysis
        analysis = point_cloud_analysis(store, self.cfg.analysis_voxel)
        (self.dir / "point_cloud_analysis.json").write_text(json.dumps(analysis, indent=1))
        if analysis.get("plane_noise_sigma_mm"):
            self.log(f"point cloud: noise sigma {analysis['plane_noise_sigma_mm']} mm, isolated returns "
                     f"{analysis['isolated_return_share']:.3%}, recommended {analysis['recommended']}")
        return {"voxel": self.cfg.analysis_voxel, "analysis": analysis}

    def stage_scene(self):
        from .processing.scene import detect_regions, save_regions, scene_rasters

        store = self._store()
        self.progress("scene", 0.1, "classifying points and building wall-evidence raster")
        r = scene_rasters(store, self.cfg.analysis_voxel)
        np.savez_compressed(self.dir / "scene_rasters.npz", wall=r["wall"], occ=r["occ"], veg=r["veg"],
                            origin=np.asarray(r["origin"]), cell=r["cell"])
        regions = detect_regions(r)
        if not self.cfg.exterior:
            regions = [g for g in regions if g.kind == "building"]
        save_regions(regions, self.dir / "regions.json")
        return {"class_counts": r["class_counts"], "buildings": sum(g.kind == "building" for g in regions),
                "freestanding_walls": sum(g.kind == "freestanding_wall" for g in regions)}

    def stage_segmentation(self):
        from .segmentation.ptv3_runner import available

        if self.cfg.segmentation_model == "geometric":
            return {"model": "geometric", "note": "semantic network disabled by configuration"}
        ok, why = available(self.cfg.segmentation_model)
        if not ok:
            self.log(f"semantic segmentation unavailable ({why}); geometric classification only")
            return {"model": "geometric", "dl_available": False, "reason": why}
        import subprocess
        import sys

        # run the GPU network in its own process: the pipeline process never initialises CUDA
        # (so forked reconstruction workers are safe) and all GPU memory is freed on exit
        out = self.dir / "semantic" / "_result.json"
        out.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "scan2bim.segmentation.semantic", str(self.store_dir), str(self.dir),
               json.dumps(self.cfg.to_dict())]
        try:
            with open(self.dir / "segmentation.log", "ab") as log:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True,
                                        cwd=str(Path(__file__).resolve().parent.parent))
                for line in proc.stdout:
                    if line.startswith("PROGRESS "):
                        _, frac, msg = line.rstrip("\n").split(" ", 2)
                        self.progress("segmentation", float(frac), msg)
                code = proc.wait()
            if code != 0 or not out.exists():
                tail = (self.dir / "segmentation.log").read_text(errors="replace").strip().splitlines()[-1:]
                raise RuntimeError(f"segmentation process exited with {code}: {' '.join(tail)}")
            res = json.loads(out.read_text())
        except JobCancelled:
            proc.terminate()
            raise
        except Exception as exc:
            # the semantic network is an optional evidence source; geometry stays authoritative
            self.log(f"semantic segmentation failed, continuing geometry-only: {type(exc).__name__}: {exc}")
            return {"model": "geometric", "dl_available": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}
        return {"model": f"ptv3-{self.cfg.segmentation_model}", "dl_available": True, **res}

    def stage_reconstruction(self):
        from .processing.scene import load_regions
        from .reconstruct.building import run_region_job

        regions = load_regions(self.dir / "regions.json")
        out_dir = self.dir / "regions"
        out_dir.mkdir(exist_ok=True)
        todo = [g for g in regions if not (out_dir / f"{g.id}.json").exists()]
        workers = max(1, min(int(psutil.virtual_memory().available / 4e9), os.cpu_count() or 2, 8))
        done = len(regions) - len(todo)
        failures = []
        if todo:
            # fork is safe here: CUDA is only ever initialised in the segmentation subprocess
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(run_region_job, str(self.store_dir), g.__dict__, self.cfg.to_dict(),
                                  str(out_dir / f"{g.id}.json")): g for g in todo}
                for fut in as_completed(futs):
                    g = futs[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        failures.append({"region": g.id, "error": f"{type(exc).__name__}: {exc}"})
                        self.log(f"region {g.id} failed: {exc}")
                    done += 1
                    self.progress("reconstruction", done / len(regions), f"reconstructed {done}/{len(regions)} regions")
        if failures and len(failures) == len(regions):
            raise RuntimeError(f"all regions failed: {failures[:3]}")
        site_info = None
        site_path = out_dir / "_site.json"
        if self.cfg.exterior and self.cfg.site_model and not site_path.exists():
            from shapely.geometry import Polygon

            from .reconstruct.site import reconstruct_site
            self.progress("reconstruction", 0.97, "site: terrain and paving")
            fps, straight = [], []
            for p in out_dir.glob("*.json"):
                if p.name.startswith("_"):
                    continue
                r = json.loads(p.read_text())
                if r.get("footprint") and r.get("kind") == "building":
                    fps.append(Polygon(r["footprint"]).buffer(0))
                straight += [{"id": e["id"], "geometry": e["geometry"]} for e in r.get("elements", [])
                             if e["category"] == "wall" and not e["geometry"].get("curve")]
            els = reconstruct_site(self._store(), fps, straight)
            site_path.write_text(json.dumps({"region": "SITE", "kind": "site", "levels": [],
                                             "elements": [e.to_dict() for e in els]}))
            site_info = {e.category: sum(1 for x in els if x.category == e.category) for e in els}
        elif self.cfg.exterior and getattr(self.cfg, "site_paving", False) and not site_path.exists():
            from shapely.geometry import Polygon

            from .reconstruct.site import reconstruct_paving
            self.progress("reconstruction", 0.97, "site: roads and paving")
            fps = []
            for p in out_dir.glob("*.json"):
                if p.name.startswith("_"):
                    continue
                r = json.loads(p.read_text())
                if r.get("footprint") and r.get("kind") == "building":
                    fps.append(Polygon(r["footprint"]).buffer(0))
            if getattr(self.cfg, "site_floor", "slab") == "slab":
                from .reconstruct.site import site_floor_slab
                els, _sf = site_floor_slab(self._store(), fps)
                rmask = None
            else:
                rm_path = self.dir / "semantic_ref" / "_road_mask.npz"
                rmask = np.load(rm_path)["mask"] if rm_path.exists() else None
                els = reconstruct_paving(self._store(), fps, rmask, plane_tol=getattr(self.cfg, "paving_plane_tol", 0.01))
            site_path.write_text(json.dumps({"region": "SITE", "kind": "site", "levels": [],
                                             "elements": [e.to_dict() for e in els]}))
            site_info = {"elements": len(els), "site_floor": getattr(self.cfg, "site_floor", "slab"),
                         "road_classifier": "learned" if rmask is not None else "rule"}
        return {"regions": len(regions), "failed_regions": failures, "workers": workers, "site": site_info}

    def stage_assembly(self):
        from .bim.assemble import assemble
        from .corrections import apply_corrections

        results = []
        for p in sorted((self.dir / "regions").glob("*.json")):
            if p.name == "_site.json" and not (self.cfg.exterior and (self.cfg.site_model or
                                                                      getattr(self.cfg, "site_paving", False))):
                continue          # site surfaces (terrain, paving, water, trees) are not wanted
            results.append(json.loads(p.read_text()))
        meta = self.state["stages"]["ingest"].get("result", {})
        model = assemble(results, self.cfg.project_name, self.cfg.building_name, meta.get("offset", [0, 0, 0]),
                         meta.get("crs_wkt"), meta.get("crs_epsg"),
                         metadata={"config": self.cfg.to_dict(), "source": meta})
        superseded = {i for e in model.elements if e.category == "wall"
                      for i in ((e.properties or {}).get("supersedes") or [])}
        if superseded:
            sup_ids = superseded
            model.elements = [e for e in model.elements if e.id not in sup_ids]
            for e in model.elements:   # openings of removed chords would dangle
                if e.category in ("door", "window") and (e.geometry or {}).get("host") in sup_ids:
                    e.status = "rejected"
        from .reconstruct.site import merge_site_walls
        site_walls = [e for e in model.elements if e.category == "wall" and (e.properties or {}).get("site_wall")]
        if site_walls:
            from .reconstruct.site import classify_site_wall_gaps
            merged = merge_site_walls(site_walls)
            merged, gates = classify_site_wall_gaps(merged, self._store())
            ids = {e.id for e in site_walls}
            model.elements = [e for e in model.elements if e.id not in ids] + merged + gates
        from .bim.materials import assign_materials
        from .bim.relations import relationship_graph
        materials = assign_materials(model)
        applied = apply_corrections(model, self.dir / "corrections.json")
        graph = relationship_graph(model)
        model.metadata["relationship_graph"] = graph["summary"]
        model.metadata["relationship_issues"] = graph["issues"][:500]
        model.save(self.dir / "model.json")
        from collections import Counter
        counts = Counter(e.category for e in model.elements if e.status != "rejected")
        return {"elements": len(model.elements), "levels": len(model.levels), "by_category": dict(counts),
                "corrections_applied": applied, "materials": materials, "relationships": graph["summary"]}

    def _model(self):
        from .bim.model import BuildingModel
        return BuildingModel.load(self.dir / "model.json")

    def _export_model(self):
        """Model for the IFC / Revit deliverables: categories in ``export_exclude`` (e.g. room
        volumes, chimneys, pipes the reference model does not contain) are left out; they stay
        in model.json and the validation report."""
        m = self._model()
        ex = set(getattr(self.cfg, "export_exclude", []) or [])
        if ex:
            m.elements = [e for e in m.elements if e.category not in ex]
        return m

    def stage_validation(self):
        from .validation.metrics import consistency_checks, global_alignment, roof_floor_checks, validate_model

        model = self._model()
        store = self._store()
        summary = validate_model(model, store, self.cfg.tolerance,
                                 progress=lambda f, m: self.progress("validation", f * 0.9, m))
        noise = {}
        if getattr(self.cfg, "noise_filter", True):
            from .validation.noise import reject_noise
            self.progress("validation", 0.91, "rejecting unsupported / noise elements")
            noise = reject_noise(model, self.cfg)
        self.progress("validation", 0.92, "global ICP alignment check")
        icp = global_alignment(model, store)
        issues = consistency_checks(model)
        self.progress("validation", 0.95, "roof / floor geometry checks")
        rf = roof_floor_checks(model, store)
        uncertain = [e.id for e in model.elements if e.status == "uncertain"]
        model.summary = {"validation": summary, "icp": icp, "issue_count": len(issues),
                         "uncertain_elements": len(uncertain)}
        model.save(self.dir / "model.json")
        report = {"summary": summary, "global_alignment": icp, "issues": issues, "uncertain_elements": uncertain,
                  "roof_floor_geometry": rf, "noise_rejected": noise,
                  "elements": [{"id": e.id, "category": e.category, "status": e.status, "confidence": e.confidence,
                                "classification_confidence": e.classification_confidence,
                                "level": e.level_id, "building": (e.properties or {}).get("building"),
                                "quality": e.quality} for e in model.elements]}
        (self.dir / "validation_report.json").write_text(json.dumps(report, indent=1, default=float))
        return {"overall": summary.get("overall"), "issues": len(issues), "uncertain": len(uncertain),
                "icp": icp, "roofs": rf.get("roofs_total"), "site_floor": rf.get("site_floor"),
                "noise_rejected": {k: v for k, v in noise.items() if k != "ids"}}

    def stage_ifc_export(self):
        from .export.ifc_export import IfcExporter, validate_ifc

        model = self._model()
        self.progress("ifc_export", 0.2, "writing IFC4")
        out = IfcExporter(self._export_model(), export_unclassified=self.cfg.export_unclassified,
                          colour_scheme=self.cfg.colour_scheme).export(self.dir / "model.ifc")
        self.progress("ifc_export", 0.7, "validating IFC")
        v = validate_ifc(self.dir / "model.ifc")
        (self.dir / "ifc_validation.json").write_text(json.dumps(v, indent=1, default=str))
        if v["schema_error_count"]:
            self.log(f"IFC schema errors: {v['schema_error_count']}")
        return {"products": out["products"], "skipped": out["skipped"][:50], "skipped_count": len(out["skipped"]),
                "valid": v["valid"], "schema_errors": v["schema_error_count"],
                "geometry_failures": len(v["geometry_failures"]), "size_bytes": (self.dir / "model.ifc").stat().st_size}

    def stage_revit_export(self):
        from .export.revit_exchange import write_revit_package

        info = write_revit_package(self._export_model(), self.dir, export_unclassified=self.cfg.export_unclassified)
        return info

    def stage_viewer_assets(self):
        from .viewer_assets import build_viewer_assets

        return build_viewer_assets(self._store(), self._model(), self.dir / "viewer",
                                   progress=lambda f, m: self.progress("viewer_assets", f, m))

    def stage_report(self):
        from .report import write_report

        return write_report(self.dir, self._model(), self.state)
