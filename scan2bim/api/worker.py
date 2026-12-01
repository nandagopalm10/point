"""Celery worker: ``celery -A scan2bim.api.worker worker -Q scan2bim --concurrency 1``.

The task runs the pipeline as an isolated ``python -m scan2bim.cli`` subprocess: Celery's
prefork children are daemonic (they may not own a multiprocessing pool, which the
pipeline uses for parallel tiles/regions), and a separate process also keeps a
multi-GB job's memory out of the long-lived worker.  ``revoke(terminate=True)``
sends SIGTERM to the task, which is forwarded to the job's process group.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys

from celery import Celery

from .. import PROJECT_ROOT
from ..config import REDIS_URL

app = Celery("scan2bim", broker=REDIS_URL, backend=REDIS_URL)
app.conf.update(task_default_queue="scan2bim", task_acks_late=True, worker_prefetch_multiplier=1,
                task_reject_on_worker_lost=True, broker_connection_retry_on_startup=True)


@app.task(bind=True, name="scan2bim.run_job", acks_late=True)
def run_job(self, job_dir: str, sources=None, config=None, redo=None):
    args = [sys.executable, "-m", "scan2bim.cli", "run", "--job", job_dir]
    if sources:
        args += ["--input", *sources]
    if config:
        args += ["--config", json.dumps(config)]
    if redo:
        args += ["--redo", *redo]
    with open(os.path.join(job_dir, "runner.log"), "ab") as log:
        proc = subprocess.Popen(args, cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"},
                                start_new_session=True)

        def forward(signum, _frame):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            raise SystemExit(1)

        old = signal.signal(signal.SIGTERM, forward)
        try:
            code = proc.wait()
        finally:
            signal.signal(signal.SIGTERM, old)
    state = json.load(open(os.path.join(job_dir, "state.json")))
    if code != 0 and state.get("status") not in ("completed", "partial"):
        raise RuntimeError(f"job failed: {state.get('error')}")
    return {"status": state["status"]}
