#!/usr/bin/env bash
# Local profile: one model endpoint (Ollama) for every role, zero or one GPU; Ollama loads models one after another and
# the in-process models follow RERANK__DEVICE / ASR__DEVICE (auto by default). Needs PostgreSQL (docker compose up -d db),
# `ollama serve` and the venv of README section 5 (active, or PYTHON=/path/to/python). Starts the API, the worker and the
# frontend dev server; Ctrl-C stops all three. Settings: ./.env (APP_ENV_FILE overrides), from config/local.env.example.
set -euo pipefail
cd "$(dirname "$0")/.."
export APP_ENV_FILE="${APP_ENV_FILE:-.env}"
PY="${PYTHON:-python}"
API_PORT="${API_PORT:-8000}"
if [ ! -f "$APP_ENV_FILE" ]; then
  echo "ERROR: no $APP_ENV_FILE. Run: cp config/local.env.example .env   (then edit it)" >&2; exit 1
fi
if grep -qE '^DEPLOYMENT_PROFILE=kaggle' "$APP_ENV_FILE"; then
  echo "ERROR: $APP_ENV_FILE is a kaggle profile; use scripts/run_kaggle.sh, or start from config/local.env.example" >&2; exit 1
fi
base_url=$("$PY" -c 'from app.config import Settings; print(Settings().llm_base_url)')   # also validates the settings
if ! curl -fsS --max-time 5 "${base_url%/}/models" >/dev/null; then
  echo "WARNING: model endpoint $base_url is not reachable: start it with 'ollama serve'. /ready stays 503 until then." >&2
fi
trap 'trap - INT TERM EXIT; kill 0 2>/dev/null' INT TERM EXIT   # stops the whole group, vite under npm included
"$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" &
"$PY" -m app.worker &
(cd frontend && API_URL="http://127.0.0.1:$API_PORT" exec npm run dev) &
echo "local profile: frontend http://localhost:5173, API http://127.0.0.1:$API_PORT (/health, /ready); Ctrl-C stops"
wait -n
