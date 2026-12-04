#!/usr/bin/env bash
# Levanta todo el sistema con un solo comando: ./run.sh
# 1. crea el venv e instala el proyecto (solo la primera vez)
# 2. prepara el índice, las agencias y sus API keys (idempotente)
# 3. arranca el worker en segundo plano y la API en http://localhost:8000 (Ctrl+C corta los dos)
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${PYTHON:-}" ]; then
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' 2>/dev/null; then PYTHON="$candidate"; break; fi
  done
fi
PYTHON="${PYTHON:?No se encontró Python: instalá Python 3.12+ o definí PYTHON}"
PORT="${PORT:-8000}"
VENV=".venv"

if [ ! -f .env ]; then
  echo "Falta el archivo .env: copiá .env.example a .env y completá las claves." >&2
  exit 1
fi

if [ ! -d "$VENV" ]; then
  "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Se necesita Python 3.12 o superior")'
  "$PYTHON" -m venv "$VENV"
fi
if [ -f "$VENV/Scripts/python.exe" ]; then PY="$VENV/Scripts/python.exe"; else PY="$VENV/bin/python"; fi

if ! "$PY" -c "import travel_intelligence" 2>/dev/null; then
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -e ".[dev]"
fi

mkdir -p logs
"$PY" scripts/bootstrap.py

"$PY" -m travel_intelligence.jobs.worker > logs/worker.log 2>&1 &
WORKER_PID=$!
trap 'kill $WORKER_PID 2>/dev/null || true' EXIT INT TERM
echo "Worker corriendo (PID $WORKER_PID, log en logs/worker.log)"
echo "API en http://localhost:$PORT  ·  documentación en http://localhost:$PORT/docs"

"$PY" -m uvicorn travel_intelligence.api.app:app --host 0.0.0.0 --port "$PORT"
