"""Command line entry point: ``python -m scan2bim.cli run --job DIR --input scan.e57 [...]``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .pipeline import STAGES, Job


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scan2bim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or resume) a reconstruction job")
    r.add_argument("--job", required=True, help="job directory (created if missing; resumed if present)")
    r.add_argument("--input", nargs="*", default=None, help="E57/LAS/LAZ files of one building/site")
    r.add_argument("--config", default=None, help="JSON string or path with ReconstructionConfig fields")
    r.add_argument("--stop-after", choices=STAGES, default=None)
    r.add_argument("--redo", nargs="*", default=[], choices=STAGES, help="force re-running these stages")
    v = sub.add_parser("validate-input", help="integrity check + metadata of point cloud files")
    v.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "validate-input":
        from .ingest.readers import validate_file
        for f in a.files:
            print(json.dumps(validate_file(f), indent=1, default=str))
        return 0
    cfg = None
    if a.config:
        cfg = json.loads(open(a.config).read()) if a.config.endswith(".json") else json.loads(a.config)
    job = Job(a.job, a.input, cfg, on_progress=lambda p: print(
        f"{time.strftime('%H:%M:%S')} {p['stage']:<15} {p['progress']*100:5.1f}% {p['message']}", flush=True))
    lock = job._acquire_lock()      # before any redo deletes outputs another process may be writing
    if a.redo:  # re-running a stage invalidates everything downstream of it
        first = min(STAGES.index(s) for s in a.redo)
        for s in STAGES[first:]:
            job.state["stages"][s] = {"status": "pending"}
        import shutil
        if "features" in STAGES[first:]:
            shutil.rmtree(Path(a.job) / "store" / "features", ignore_errors=True)
        if "segmentation" in STAGES[first:]:
            shutil.rmtree(Path(a.job) / "semantic", ignore_errors=True)
            shutil.rmtree(Path(a.job) / "semantic_ref", ignore_errors=True)
        if "reconstruction" in STAGES[first:]:
            # per-region checkpoints belong to the stage being redone
            for p in (Path(a.job) / "regions").glob("*.json"):
                p.unlink()
    import signal

    from .pipeline import JobCancelled

    def _term(signum, frame):  # LocalRunner.cancel / Celery revoke send SIGTERM
        raise JobCancelled()
    signal.signal(signal.SIGTERM, _term)
    try:
        state = job._run(stop_after=a.stop_after)
    finally:
        lock.unlink(missing_ok=True)
    print(json.dumps({"status": state["status"], "stages": {k: v["status"] for k, v in state["stages"].items()}}))
    return 0 if state["status"] in ("completed", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
