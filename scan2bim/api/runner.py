"""Job execution backends.

* LocalRunner (default): each job runs as an isolated ``python -m scan2bim.cli`` process, so
  a crash or OOM never takes the API down and a job can be cancelled with SIGTERM.
* Celery (SCAN2BIM_USE_CELERY=1): jobs are queued to Redis and executed by
  ``celery -A scan2bim.api.worker worker``; any number of worker hosts may share the queue.
Progress is always read from the job's ``state.json`` (single source of truth).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from .. import PROJECT_ROOT
from ..config import USE_CELERY


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # zombie processes count as dead
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


class LocalRunner:
    def start(self, job_dir: Path, sources: list[str] | None, config: dict | None,
              redo: list[str] | None = None) -> dict:
        args = [sys.executable, "-m", "scan2bim.cli", "run", "--job", str(job_dir)]
        if sources:
            args += ["--input", *sources]
        if config:
            args += ["--config", json.dumps(config)]
        if redo:
            args += ["--redo", *redo]
        log = open(job_dir / "runner.log", "ab")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
        p = subprocess.Popen(args, cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        return {"pid": p.pid}

    def cancel(self, pid: int | None, celery_id: str | None = None) -> bool:
        if not _pid_alive(pid):
            return False
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)
        return True

    def alive(self, pid, celery_id=None) -> bool:
        return _pid_alive(pid)


class CeleryRunner:
    def start(self, job_dir, sources, config, redo=None) -> dict:
        from .worker import run_job

        r = run_job.delay(str(job_dir), sources, config, redo)
        return {"celery_id": r.id}

    def cancel(self, pid=None, celery_id=None) -> bool:
        from .worker import app

        if celery_id:
            app.control.revoke(celery_id, terminate=True, signal="SIGTERM")
            return True
        return False

    def alive(self, pid=None, celery_id=None) -> bool:
        from celery.result import AsyncResult

        from .worker import app

        return bool(celery_id) and AsyncResult(celery_id, app=app).state in ("PENDING", "STARTED", "RETRY")


def get_runner():
    return CeleryRunner() if USE_CELERY else LocalRunner()
