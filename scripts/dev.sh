#!/usr/bin/env bash
# Local stack without Docker: API (local process runner) on :8800 and the web UI on :3000.
# Set SCAN2BIM_USE_CELERY=1 plus SCAN2BIM_REDIS_URL / SCAN2BIM_DATABASE_URL to use the distributed queue,
# and start workers with:  .venv/bin/celery -A scan2bim.api.worker worker -Q scan2bim --concurrency 1
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
.venv/bin/uvicorn scan2bim.api.app:app --host 0.0.0.0 --port 8800 &
API=$!
trap 'kill $API 2>/dev/null' EXIT
(cd frontend && [ -d .next ] || npm run build) && (cd frontend && npx next start -p 3000)
